// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Picks positions along one axis by an integer array, keeping the number of axes; the result is a
/// copy.
pub fn take(
  array : NDArray,
  picks : Array[Int32],
  axis? : Int32,
) -> NDArray raise Refused {
  match axis {
    None => {
      let flat = ravel(array)
      take(flat, picks, axis=0)
    }
    Some(axis) => {
      let position = axis_position(array, axis)
      let length = array.shape()[position]
      let resolved = picks.map(fn(pick) raise Refused {
        normalize_index(pick, length)
      })
      let shape = array.shape()
      shape[position] = picks.length()
      gather(array, shape, position, resolved)
    }
  }
}

///|
/// Keeps the positions where the mask is true along one axis; the mask must have the axis's length.
pub fn mask(
  array : NDArray,
  keep : Array[Bool],
  axis? : Int32,
) -> NDArray raise Refused {
  let position = match axis {
    Some(axis) => axis_position(array, axis)
    None => 0
  }
  if keep.length() != array.shape()[position] {
    raise ShapeMismatch(want=array.shape(), got=[keep.length()])
  }
  let picks : Array[Int32] = []
  for i in 0..<keep.length() {
    if keep[i] {
      picks.push(i)
    }
  }
  take(array, picks, axis=position)
}

///|
/// Copies the elements at `picks` along `position` into a new contiguous array of `shape`.
fn gather(
  array : NDArray,
  shape : Array[Int32],
  position : Int32,
  picks : Array[Int32],
) -> NDArray raise Refused {
  let out = alloc(shape, array.dtype())
  let ndim = shape.length()
  let strides = array.strides()
  let index = Array::make(ndim, 0)
  let count = element_count(shape)
  for i in 0..<count {
    let mut offset = array.offset()
    for axis in 0..<ndim {
      let coordinate = if axis == position {
        picks[index[axis]]
      } else {
        index[axis]
      }
      offset = offset + coordinate * strides[axis]
    }
    out.buffer.write(i, array.buffer.read(offset))
    let mut axis = ndim - 1
    while axis >= 0 {
      index[axis] = index[axis] + 1
      if index[axis] < shape[axis] {
        break
      }
      index[axis] = 0
      axis = axis - 1
    }
  }
  out
}

///|
/// Broadcasted elementwise selection: returns elements from `x` where `cond` is true, else `y`.
#callsite(autofill(loc))
pub fn where_(
  cond : NDArray,
  x : NDArray,
  y : NDArray,
  loc~ : SourceLoc,
) -> NDArray raise Refused {
  ignore(loc)
  let xy_shape = broadcast_shape(x.shape(), y.shape())
  let shape = broadcast_shape(cond.shape(), xy_shape)
  let dtype = promote(x.dtype(), y.dtype())
  let out = alloc(shape, dtype)
  let plan = plan_loop(
    shape,
    [
      contiguous_strides(shape),
      broadcast_strides(cond.shape(), cond.strides(), shape),
      broadcast_strides(x.shape(), x.strides(), shape),
      broadcast_strides(y.shape(), y.strides(), shape),
    ],
    [0, cond.offset(), x.offset(), y.offset()],
  )
  plan.run(fn(bases, len) raise Refused {
    for i in 0..<len {
      let flag = cond.buffer.read(bases[1] + i * plan.run_strides[1]).to_bool()
      let chosen = if flag {
        x.buffer.read(bases[2] + i * plan.run_strides[2])
      } else {
        y.buffer.read(bases[3] + i * plan.run_strides[3])
      }
      out.buffer.write(bases[0] + i * plan.run_strides[0], chosen.cast(dtype))
    }
  })
  out
}

///|
/// Writes `value` in-place into elements of `target` where `keep` is true (broadcasting `keep`).
#callsite(autofill(loc))
pub fn put_mask(
  target : NDArray,
  keep : NDArray,
  value : Number,
  loc~ : SourceLoc,
) -> Unit raise Refused {
  ignore(loc)
  let shape = target.shape()
  let mask_strides = broadcast_strides(keep.shape(), keep.strides(), shape)
  let plan = plan_loop(shape, [target.strides(), mask_strides], [
    target.offset(),
    keep.offset(),
  ])
  let cast_val = value.cast(target.dtype())
  plan.run(fn(bases, len) raise Refused {
    for i in 0..<len {
      if keep.buffer.read(bases[1] + i * plan.run_strides[1]).to_bool() {
        target.buffer.write(bases[0] + i * plan.run_strides[0], cast_val)
      }
    }
  })
}

///|
/// Multi-axis integer fancy indexing: selects `row_idx[k], col_idx[k]` pairs from a 2-D array.
#callsite(autofill(loc))
pub fn fancy_take(
  array : NDArray,
  indices : Array[Array[Int32]],
  loc~ : SourceLoc,
) -> NDArray raise Refused {
  ignore(loc)
  if indices.is_empty() {
    raise Domain(message="fancy_take needs at least one index array")
  }
  if indices.length() > array.ndim() {
    raise ShapeMismatch(want=array.shape(), got=[indices.length()])
  }
  let count = indices[0].length()
  for ax in 1..<indices.length() {
    if indices[ax].length() != count {
      raise ShapeMismatch(want=[count], got=[indices[ax].length()])
    }
  }
  let shape = array.shape()
  let strides = array.strides()
  let tail_shape : Array[Int32] = []
  let mut tail_size = 1
  for ax in indices.length()..<array.ndim() {
    tail_shape.push(shape[ax])
    tail_size = tail_size * shape[ax]
  }
  let out_shape : Array[Int32] = [count]
  for d in tail_shape {
    out_shape.push(d)
  }
  let out = alloc(out_shape, array.dtype())
  for k in 0..<count {
    let mut base = array.offset()
    for ax in 0..<indices.length() {
      let pos = normalize_index(indices[ax][k], shape[ax])
      base = base + pos * strides[ax]
    }
    if tail_shape.is_empty() {
      out.buffer.write(k, array.buffer.read(base))
    } else {
      let tail_idx = Array::make(tail_shape.length(), 0)
      for t in 0..<tail_size {
        let mut off = base
        for j in 0..<tail_shape.length() {
          off = off + tail_idx[j] * strides[indices.length() + j]
        }
        out.buffer.write(k * tail_size + t, array.buffer.read(off))
        let mut j = tail_shape.length() - 1
        while j >= 0 {
          tail_idx[j] = tail_idx[j] + 1
          if tail_idx[j] < tail_shape[j] {
            break
          }
          tail_idx[j] = 0
          j = j - 1
        }
      }
    }
  }
  out
}
