// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Planned pairwise contraction schedule produced by `einsum_path`.
#derive(Eq, @debug.Debug)
pub(all) struct ContractionPath {
  /// Sequence of `(i, j)` operand index pairs to contract at each step.
  steps : Array[(Int32, Int32)]
  /// Estimated total FLOPs (2 * product of active indices per step).
  flops : Double
  /// Maximum intermediate tensor element count encountered.
  peak_size : Double
}

///|
/// Parses an einsum subscript string into integer label arrays and dimension sizes.
fn parse_einsum_spec(
  subscripts : StringView,
  operands : Array[NDArray],
) -> (Array[Array[Int32]], Array[Int32], Map[Int32, Int32], Bool) raise Refused {
  if operands.is_empty() {
    raise Domain(message="einsum needs at least one operand")
  }
  let raw = subscripts.to_owned().replace_all(old=" ", new="")
  let mut explicit = false
  let mut lhs_part = raw
  let mut out_spec = ""
  match raw.find("->") {
    Some(idx) => {
      explicit = true
      lhs_part = raw[:idx].to_owned()
      out_spec = raw[idx + 2:].to_owned()
    }
    None => ()
  }
  let in_specs = lhs_part.split(",").collect().map(fn(s) { s.to_owned() })
  if in_specs.length() != operands.length() {
    raise ShapeMismatch(want=[in_specs.length()], got=[operands.length()])
  }
  let mut ell_ndim : Int32 = -1
  for i in 0..<in_specs.length() {
    let spec = in_specs[i]
    let ndim = operands[i].ndim()
    let (prefix, suffix, has_ell) = split_ellipsis(spec)
    if has_ell {
      let fixed = prefix.length() + suffix.length()
      if fixed > ndim {
        raise ShapeMismatch(want=[fixed], got=[ndim])
      }
      let e = ndim - fixed
      if ell_ndim >= 0 && e != ell_ndim {
        raise ShapeMismatch(want=[ell_ndim], got=[e])
      }
      ell_ndim = e
    } else if spec.length() != ndim {
      raise ShapeMismatch(want=[spec.length()], got=[ndim])
    }
  }
  if ell_ndim < 0 {
    ell_ndim = 0
  }
  let parsed_inputs : Array[Array[Int32]] = []
  let dim_sizes : Map[Int32, Int32] = Map([])
  let label_counts : Map[Int32, Int32] = Map([])
  let mut has_intra_repeat = false
  for i in 0..<in_specs.length() {
    let labels = expand_spec(in_specs[i], ell_ndim)
    let shape = operands[i].shape()
    let seen_here : Map[Int32, Bool] = Map([])
    for ax in 0..<labels.length() {
      let lbl = labels[ax]
      let sz = shape[ax]
      match dim_sizes.get(lbl) {
        Some(prev) =>
          if prev != sz {
            raise ShapeMismatch(want=[prev], got=[sz])
          }
        None => dim_sizes[lbl] = sz
      }
      if seen_here.contains(lbl) {
        has_intra_repeat = true
      }
      seen_here[lbl] = true
      label_counts[lbl] = label_counts.get_or_default(lbl, 0) + 1
    }
    parsed_inputs.push(labels)
  }
  let out_labels : Array[Int32] = if explicit {
    let expanded = expand_spec(out_spec, ell_ndim)
    let seen_out : Map[Int32, Bool] = Map([])
    for lbl in expanded {
      if !dim_sizes.contains(lbl) {
        raise Domain(message="einsum output label does not appear in inputs")
      }
      if seen_out.contains(lbl) {
        raise Domain(message="einsum output cannot repeat a label")
      }
      seen_out[lbl] = true
    }
    expanded
  } else {
    let single : Array[Int32] = []
    for k in 0..<ell_ndim {
      let lbl = 1000 + k
      if label_counts.get_or_default(lbl, 0) == 1 {
        single.push(lbl)
      }
    }
    let alpha : Array[Int32] = []
    for kv in label_counts {
      if kv.0 < 1000 && kv.1 == 1 {
        alpha.push(kv.0)
      }
    }
    alpha.sort()
    for lbl in alpha {
      single.push(lbl)
    }
    single
  }
  (parsed_inputs, out_labels, dim_sizes, has_intra_repeat)
}

///|
fn split_ellipsis(spec : String) -> (String, String, Bool) raise Refused {
  match spec.find("...") {
    Some(idx) => {
      let prefix = spec[:idx].to_owned()
      let suffix = spec[idx + 3:].to_owned()
      if suffix.contains("...") {
        raise Domain(message="einsum allows at most one ellipsis per operand")
      }
      (prefix, suffix, true)
    }
    None => (spec, "", false)
  }
}

///|
fn expand_spec(spec : String, ell_ndim : Int32) -> Array[Int32] raise Refused {
  let (prefix, suffix, has_ell) = split_ellipsis(spec)
  let out : Array[Int32] = []
  for i in 0..<prefix.length() {
    out.push(prefix.code_unit_at(i).to_int())
  }
  if has_ell {
    for k in 0..<ell_ndim {
      out.push(1000 + k)
    }
  }
  for i in 0..<suffix.length() {
    out.push(suffix.code_unit_at(i).to_int())
  }
  out
}

///|
fn pair_cost(
  la : Array[Int32],
  lb : Array[Int32],
  remaining : Array[Array[Int32]],
  i : Int32,
  j : Int32,
  out_labels : Array[Int32],
  dim_sizes : Map[Int32, Int32],
) -> (Array[Int32], Double, Double) {
  let keep : Map[Int32, Bool] = Map([])
  for lbl in out_labels {
    keep[lbl] = true
  }
  for k in 0..<remaining.length() {
    if k != i && k != j {
      for lbl in remaining[k] {
        keep[lbl] = true
      }
    }
  }
  let union : Array[Int32] = []
  let inter_out : Array[Int32] = []
  for lbl in la {
    if !union.contains(lbl) {
      union.push(lbl)
    }
    if keep.contains(lbl) && !inter_out.contains(lbl) {
      inter_out.push(lbl)
    }
  }
  for lbl in lb {
    if !union.contains(lbl) {
      union.push(lbl)
    }
    if keep.contains(lbl) && !inter_out.contains(lbl) {
      inter_out.push(lbl)
    }
  }
  let mut flops = 2.0
  for lbl in union {
    flops = flops * dim_sizes.get_or_default(lbl, 1).to_double()
  }
  let mut out_sz = 1.0
  for lbl in inter_out {
    out_sz = out_sz * dim_sizes.get_or_default(lbl, 1).to_double()
  }
  (inter_out, flops, out_sz)
}

///|
fn greedy_path(
  inputs : Array[Array[Int32]],
  out_labels : Array[Int32],
  dim_sizes : Map[Int32, Int32],
) -> ContractionPath {
  let cur = inputs.copy()
  let steps : Array[(Int32, Int32)] = []
  let mut total_flops = 0.0
  let mut peak = 0.0
  while cur.length() > 1 {
    let mut best_i = 0
    let mut best_j = 1
    let mut best_flops = 1.0e300
    let mut best_sz = 0.0
    let mut best_out : Array[Int32] = []
    for i in 0..<cur.length() {
      for j in (i + 1)..<cur.length() {
        let (inter, f, sz) = pair_cost(
          cur[i],
          cur[j],
          cur,
          i,
          j,
          out_labels,
          dim_sizes,
        )
        if f < best_flops || (f == best_flops && sz < best_sz) {
          best_i = i
          best_j = j
          best_flops = f
          best_sz = sz
          best_out = inter
        }
      }
    }
    steps.push((best_i, best_j))
    total_flops += best_flops
    if best_sz > peak {
      peak = best_sz
    }
    let hi = if best_i > best_j { best_i } else { best_j }
    let lo = if best_i > best_j { best_j } else { best_i }
    let _ = cur.remove(hi)
    let _ = cur.remove(lo)
    cur.push(best_out)
  }
  { steps, flops: total_flops, peak_size: peak, }
}

///|
fn bnb_path(
  inputs : Array[Array[Int32]],
  out_labels : Array[Int32],
  dim_sizes : Map[Int32, Int32],
) -> ContractionPath {
  let seed = greedy_path(inputs, out_labels, dim_sizes)
  let best_cost = Ref(seed.flops)
  let best_peak = Ref(seed.peak_size)
  let best_steps = Ref(seed.steps)
  fn dfs(
    cur : Array[Array[Int32]],
    acc_steps : Array[(Int32, Int32)],
    acc_flops : Double,
    acc_peak : Double,
  ) -> Unit {
    if cur.length() <= 1 {
      if acc_flops < best_cost.val ||
        (acc_flops == best_cost.val && acc_peak < best_peak.val) {
        best_cost.val = acc_flops
        best_peak.val = acc_peak
        best_steps.val = acc_steps.copy()
      }
      return
    }
    for i in 0..<cur.length() {
      for j in (i + 1)..<cur.length() {
        let (inter, f, sz) = pair_cost(
          cur[i],
          cur[j],
          cur,
          i,
          j,
          out_labels,
          dim_sizes,
        )
        let nf = acc_flops + f
        if nf > best_cost.val {
          continue
        }
        let np = if sz > acc_peak { sz } else { acc_peak }
        let next = cur.copy()
        let _ = next.remove(j)
        let _ = next.remove(i)
        next.push(inter)
        acc_steps.push((i, j))
        dfs(next, acc_steps, nf, np)
        let _ = acc_steps.pop()
      }
    }
  }
  dfs(inputs.copy(), [], 0.0, 0.0)
  { steps: best_steps.val, flops: best_cost.val, peak_size: best_peak.val, }
}

///|
fn plan_contraction(
  inputs : Array[Array[Int32]],
  out_labels : Array[Int32],
  dim_sizes : Map[Int32, Int32],
  strategy~ : PathStrategy = Greedy,
) -> ContractionPath {
  match strategy {
    BranchAndBound if inputs.length() <= 6 =>
      bnb_path(inputs, out_labels, dim_sizes)
    _ => greedy_path(inputs, out_labels, dim_sizes)
  }
}

///|
/// Computes an optimized contraction schedule (`opt_einsum` style) for the given einsum spec.
pub fn einsum_path(
  subscripts : StringView,
  operands : Array[NDArray],
  strategy~ : PathStrategy = Greedy,
) -> ContractionPath raise Refused {
  let (parsed_inputs, out_labels, dim_sizes, _) = parse_einsum_spec(
    subscripts, operands,
  )
  plan_contraction(parsed_inputs, out_labels, dim_sizes, strategy~)
}
