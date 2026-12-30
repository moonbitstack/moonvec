// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// General tensor contraction (`dot_general` in the XLA / JAX sense).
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
/// Einstein summation over operands using NumPy-style subscripts.
///
/// Uses `einsum_path` (`Greedy` or `BranchAndBound`) to reduce multi-operand networks (`N >= 3`)
/// into a sequence of pairwise `dot_general` contractions instead of a naive Cartesian loop.
pub fn einsum(
  subscripts : StringView,
  operands : Array[NDArray],
  strategy~ : PathStrategy = Greedy,
) -> NDArray raise Refused {
  let (parsed_inputs, out_labels, dim_sizes, has_intra_repeat) = parse_einsum_spec(
    subscripts, operands,
  )
  if operands.length() == 2 && !has_intra_repeat {
    return contract_pair(
      operands[0],
      operands[1],
      parsed_inputs[0],
      parsed_inputs[1],
      out_labels,
    )
  }
  if operands.length() >= 3 && !has_intra_repeat {
    let plan = plan_contraction(parsed_inputs, out_labels, dim_sizes, strategy~)
    let work_ops = operands.copy()
    let work_labels = parsed_inputs.copy()
    for step in plan.steps {
      let (i, j) = step
      let a = work_ops[i]
      let b = work_ops[j]
      let la = work_labels[i]
      let lb = work_labels[j]
      let keep : Map[Int32, Bool] = Map([])
      for lbl in out_labels {
        keep[lbl] = true
      }
      for k in 0..<work_labels.length() {
        if k != i && k != j {
          for lbl in work_labels[k] {
            keep[lbl] = true
          }
        }
      }
      let inter_out : Array[Int32] = []
      for lbl in la {
        if keep.contains(lbl) && !inter_out.contains(lbl) {
          inter_out.push(lbl)
        }
      }
      for lbl in lb {
        if keep.contains(lbl) && !inter_out.contains(lbl) {
          inter_out.push(lbl)
        }
      }
      let c = contract_pair(a, b, la, lb, inter_out)
      let hi = if i > j { i } else { j }
      let lo = if i > j { j } else { i }
      let _ = work_ops.remove(hi)
      let _ = work_ops.remove(lo)
      let _ = work_labels.remove(hi)
      let _ = work_labels.remove(lo)
      work_ops.push(c)
      work_labels.push(inter_out)
    }
    return align_labels(work_ops[0], work_labels[0], out_labels)
  }
  einsum_general_loop(operands, parsed_inputs, out_labels, dim_sizes)
}

///|
fn align_labels(
  arr : NDArray,
  cur : Array[Int32],
  want : Array[Int32],
) -> NDArray raise Refused {
  if cur.length() != want.length() {
    raise ShapeMismatch(want=cur, got=want)
  }
  let perm : Array[Int32] = []
  let mut identity = true
  for i in 0..<want.length() {
    let mut found = -1
    for k in 0..<cur.length() {
      if cur[k] == want[i] {
        found = k
        break
      }
    }
    if found < 0 {
      raise Domain(message="einsum label alignment failed")
    }
    if found != i {
      identity = false
    }
    perm.push(found)
  }
  if identity {
    arr
  } else {
    transpose(arr, axes=perm)
  }
}

///|
fn contract_pair(
  a : NDArray,
  b : NDArray,
  la : Array[Int32],
  lb : Array[Int32],
  out_labels : Array[Int32],
) -> NDArray raise Refused {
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
  for i in 0..<lb.length() {
    r_pos[lb[i]] = i
  }
  for i in 0..<la.length() {
    let lbl = la[i]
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
  for lbl in la {
    if !r_pos.contains(lbl) && out_set.contains(lbl) {
      dg_labels.push(lbl)
    }
  }
  for lbl in lb {
    if !la.contains(lbl) && out_set.contains(lbl) {
      dg_labels.push(lbl)
    }
  }
  let contracted = dot_general(
    a,
    b,
    lhs_contract~,
    rhs_contract~,
    lhs_batch~,
    rhs_batch~,
  )
  align_labels(contracted, dg_labels, out_labels)
}

///|
fn einsum_general_loop(
  operands : Array[NDArray],
  parsed_inputs : Array[Array[Int32]],
  out_labels : Array[Int32],
  dim_sizes : Map[Int32, Int32],
) -> NDArray raise Refused {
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
