// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// General tensor contraction (`dot_general` in the XLA / JAX sense).
///
/// Contracts `lhs_contract` axes of `lhs` with `rhs_contract` axes of `rhs` while preserving
/// aligned `lhs_batch` / `rhs_batch` leading dimensions.
pub fn dot_general(
  lhs : NDArray,
  rhs : NDArray,
  lhs_contract~ : Array[Int32],
  rhs_contract~ : Array[Int32],
  lhs_batch~ : Array[Int32] = [],
  rhs_batch~ : Array[Int32] = [],
) -> NDArray raise Refused {
  if lhs_contract.length() != rhs_contract.length() {
    raise ShapeMismatch(want=lhs_contract, got=rhs_contract)
  }
  if lhs_batch.length() != rhs_batch.length() {
    raise ShapeMismatch(want=lhs_batch, got=rhs_batch)
  }
  let l_ndim = lhs.ndim()
  let r_ndim = rhs.ndim()
  let l_shape = lhs.shape()
  let r_shape = rhs.shape()
  let l_b = normalize_axes(lhs_batch, l_ndim)
  let r_b = normalize_axes(rhs_batch, r_ndim)
  let l_c = normalize_axes(lhs_contract, l_ndim)
  let r_c = normalize_axes(rhs_contract, r_ndim)
  let l_used = Array::make(l_ndim, false)
  let r_used = Array::make(r_ndim, false)
  for i in 0..<l_b.length() {
    let lb = l_b[i]
    let rb = r_b[i]
    if l_used[lb] || r_used[rb] {
      raise AxisOutOfRange(axis=lb, ndim=l_ndim)
    }
    if l_shape[lb] != r_shape[rb] {
      raise ShapeMismatch(want=[l_shape[lb]], got=[r_shape[rb]])
    }
    l_used[lb] = true
    r_used[rb] = true
  }
  for i in 0..<l_c.length() {
    let lc = l_c[i]
    let rc = r_c[i]
    if l_used[lc] || r_used[rc] {
      raise AxisOutOfRange(axis=lc, ndim=l_ndim)
    }
    if l_shape[lc] != r_shape[rc] {
      raise ShapeMismatch(want=[l_shape[lc]], got=[r_shape[rc]])
    }
    l_used[lc] = true
    r_used[rc] = true
  }
  let l_free : Array[Int32] = []
  for ax in 0..<l_ndim {
    if !l_used[ax] {
      l_free.push(ax)
    }
  }
  let r_free : Array[Int32] = []
  for ax in 0..<r_ndim {
    if !r_used[ax] {
      r_free.push(ax)
    }
  }
  let l_perm : Array[Int32] = []
  for ax in l_b {
    l_perm.push(ax)
  }
  for ax in l_free {
    l_perm.push(ax)
  }
  for ax in l_c {
    l_perm.push(ax)
  }
  let r_perm : Array[Int32] = []
  for ax in r_b {
    r_perm.push(ax)
  }
  for ax in r_c {
    r_perm.push(ax)
  }
  for ax in r_free {
    r_perm.push(ax)
  }
  let l_t = transpose(lhs, axes=l_perm)
  let r_t = transpose(rhs, axes=r_perm)
  let mut b_size = 1
  let out_shape : Array[Int32] = []
  for ax in l_b {
    b_size = b_size * l_shape[ax]
    out_shape.push(l_shape[ax])
  }
  let mut m_size = 1
  for ax in l_free {
    m_size = m_size * l_shape[ax]
    out_shape.push(l_shape[ax])
  }
  let mut k_size = 1
  for ax in l_c {
    k_size = k_size * l_shape[ax]
  }
  let mut n_size = 1
  for ax in r_free {
    n_size = n_size * r_shape[ax]
    out_shape.push(r_shape[ax])
  }
  let l_3d = reshape(l_t, [b_size, m_size, k_size])
  let r_3d = reshape(r_t, [b_size, k_size, n_size])
  let prod = matmul(l_3d, r_3d)
  reshape(prod, out_shape)
}

///|
fn normalize_axes(
  axes : Array[Int32],
  ndim : Int32,
) -> Array[Int32] raise Refused {
  let out : Array[Int32] = []
  for ax in axes {
    let pos = if ax < 0 { ax + ndim } else { ax }
    if pos < 0 || pos >= ndim {
      raise AxisOutOfRange(axis=ax, ndim~)
    }
    out.push(pos)
  }
  out
}

///|
/// Einstein summation over operands using NumPy-style subscripts (`"ij,jk->ik"`, `"ii->"`,
/// `"bij,bjk->bik"`, `"...ij,...jk->...ik"`, or implicit `"ij,jk"`).
pub fn einsum(
  subscripts : StringView,
  operands : Array[NDArray],
) -> NDArray raise Refused {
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
  // Parse each input spec, expanding `...` into synthetic ellipsis axis labels.
  let parsed_inputs : Array[Array[Int32]] = []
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
  // Assign integer IDs: 0..255 for ASCII char labels, 1000+k for ellipsis dims.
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
    let (p, s, has_ell) = split_ellipsis(out_spec)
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
    ignore((p, s, has_ell))
    expanded
  } else {
    // Implicit mode: ellipsis dims (if any) first, then sorted labels with count == 1.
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
  // Fast path: 2 operands without intra-operand repeated labels -> dot_general + transpose.
  if operands.length() == 2 && !has_intra_repeat {
    let l_labels = parsed_inputs[0]
    let r_labels = parsed_inputs[1]
    let out_set : Map[Int32, Bool] = Map([])
    for lbl in out_labels {
      out_set[lbl] = true
    }
    let lhs_batch : Array[Int32] = []
    let rhs_batch : Array[Int32] = []
    let lhs_contract : Array[Int32] = []
    let rhs_contract : Array[Int32] = []
    let dg_labels : Array[Int32] = []
    let r_pos : Map[Int32, Int32] = Map([])
    for i in 0..<r_labels.length() {
      r_pos[r_labels[i]] = i
    }
    for i in 0..<l_labels.length() {
      let lbl = l_labels[i]
      match r_pos.get(lbl) {
        Some(j) =>
          if out_set.contains(lbl) {
            lhs_batch.push(i)
            rhs_batch.push(j)
            dg_labels.push(lbl)
          } else {
            lhs_contract.push(i)
            rhs_contract.push(j)
          }
        None => ()
      }
    }
    for i in 0..<l_labels.length() {
      let lbl = l_labels[i]
      if !r_pos.contains(lbl) {
        if out_set.contains(lbl) {
          dg_labels.push(lbl)
        }
      }
    }
    for j in 0..<r_labels.length() {
      let lbl = r_labels[j]
      if !l_labels.contains(lbl) {
        if out_set.contains(lbl) {
          dg_labels.push(lbl)
        }
      }
    }
    if dg_labels.length() == out_labels.length() {
      let contracted = dot_general(
        operands[0],
        operands[1],
        lhs_contract~,
        rhs_contract~,
        lhs_batch~,
        rhs_batch~,
      )
      let perm : Array[Int32] = []
      let mut identity = true
      for i in 0..<out_labels.length() {
        let target = out_labels[i]
        let mut found = -1
        for k in 0..<dg_labels.length() {
          if dg_labels[k] == target {
            found = k
            break
          }
        }
        if found != i {
          identity = false
        }
        perm.push(found)
      }
      return if identity {
        contracted
      } else {
        transpose(contracted, axes=perm)
      }
    }
  }
  // General path: works for 1, 2, or N operands, traces, diagonals, and arbitrary reductions.
  let dtypes = operands.map(fn(op) { op.dtype() })
  let out_dtype = promote_all(dtypes[:])
  let out_shape = out_labels.map(fn(lbl) { dim_sizes.get_or_default(lbl, 1) })
  let out = zeros(out_shape, dtype=out_dtype)
  let all_labels : Array[Int32] = []
  for lbl in out_labels {
    all_labels.push(lbl)
  }
  for labels in parsed_inputs {
    for lbl in labels {
      if !all_labels.contains(lbl) {
        all_labels.push(lbl)
      }
    }
  }
  let all_sizes = all_labels.map(fn(lbl) { dim_sizes.get_or_default(lbl, 1) })
  let label_index : Map[Int32, Int32] = Map([])
  for i in 0..<all_labels.length() {
    label_index[all_labels[i]] = i
  }
  let op_maps = parsed_inputs.map(fn(labels) {
    labels.map(fn(lbl) { label_index.get_or_default(lbl, 0) })
  })
  let out_ndim = out_labels.length()
  let mut total_iters = 1
  for sz in all_sizes {
    if sz == 0 {
      return out
    }
    total_iters = total_iters * sz
  }
  let idx = Array::make(all_sizes.length(), 0)
  let out_strides = contiguous_strides(out_shape)
  for _ in 0..<total_iters {
    let mut prod = Number::cast(Signed(1L), out_dtype)
    for k in 0..<operands.length() {
      let map = op_maps[k]
      let mut off = operands[k].offset()
      let st = operands[k].strides()
      for ax in 0..<map.length() {
        off = off + idx[map[ax]] * st[ax]
      }
      prod = apply_binary(
        Multiply,
        out_dtype,
        prod,
        operands[k].buffer.read(off),
      )
    }
    let mut out_off = 0
    for ax in 0..<out_ndim {
      out_off = out_off + idx[ax] * out_strides[ax]
    }
    let cur = out.buffer.read(out_off)
    out.buffer.write(out_off, apply_binary(Add, out_dtype, cur, prod))
    let mut d = all_sizes.length() - 1
    while d >= 0 {
      idx[d] = idx[d] + 1
      if idx[d] < all_sizes[d] {
        break
      }
      idx[d] = 0
      d = d - 1
    }
  }
  out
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
