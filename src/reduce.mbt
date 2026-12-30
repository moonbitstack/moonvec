// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn reduction_dtype(dtype : DType, op : ReduceOp) -> DType {
  match op {
    Sum | Product =>
      if dtype.is_bool() || dtype == I8 || dtype == I16 || dtype == I32 {
        I64
      } else if dtype == U8 || dtype == U16 || dtype == U32 {
        U64
      } else {
        dtype
      }
    Minimum | Maximum => dtype
    Any | All => Bool
  }
}

///|
/// Sums the elements, either all of them or along one axis.
pub fn sum(
  a : NDArray,
  axis? : Int32,
  keepdims~ : Bool = false,
) -> NDArray raise Refused {
  reduce(a, Sum, axis?, keepdims)
}

///|
/// Multiplies the elements.
pub fn prod(
  a : NDArray,
  axis? : Int32,
  keepdims~ : Bool = false,
) -> NDArray raise Refused {
  reduce(a, Product, axis?, keepdims)
}

///|
/// The smallest element; an empty axis has no smallest element and is refused.
pub fn min(
  a : NDArray,
  axis? : Int32,
  keepdims~ : Bool = false,
) -> NDArray raise Refused {
  reduce(a, Minimum, axis?, keepdims)
}

///|
/// The largest element.
pub fn max(
  a : NDArray,
  axis? : Int32,
  keepdims~ : Bool = false,
) -> NDArray raise Refused {
  reduce(a, Maximum, axis?, keepdims)
}

///|
/// True where any element is true.
pub fn any(
  a : NDArray,
  axis? : Int32,
  keepdims~ : Bool = false,
) -> NDArray raise Refused {
  reduce(a, Any, axis?, keepdims)
}

///|
/// True where every element is true; a full reduction over an empty array is true.
pub fn all(
  a : NDArray,
  axis? : Int32,
  keepdims~ : Bool = false,
) -> NDArray raise Refused {
  reduce(a, All, axis?, keepdims)
}

///|
fn reduce(
  a : NDArray,
  op : ReduceOp,
  axis? : Int32,
  keepdims : Bool,
) -> NDArray raise Refused {
  let dtype = reduction_dtype(a.dtype(), op)
  let identity = reduce_identity(op, a.dtype())
  match axis {
    None => {
      let mut total = identity
      let plan = plan_loop(a.shape(), [contiguous_strides(a.shape())], [
        a.offset(),
      ])
      plan.run(fn(bases, len) raise Refused {
        total = exec_reduce(
          op,
          dtype,
          a.buffer,
          bases[0],
          plan.run_strides[0],
          len,
          total,
        )
      })
      let shape = if keepdims { Array::make(a.ndim(), 1) } else { [] }
      let out = alloc(shape, dtype)
      out.buffer.write(0, total)
      out
    }
    Some(axis) => {
      let position = check_axis(a, axis)
      let length = a.shape()[position]
      if length == 0 {
        match op {
          Minimum | Maximum => raise EmptyAxis(axis=position)
          _ => ()
        }
      }
      let out_shape = if keepdims {
        let shape = a.shape()
        shape[position] = 1
        shape
      } else {
        remove_axis(a.shape(), position)
      }
      let out = alloc(out_shape, dtype)
      let mut at = 0
      for_each_outer(a, position, fn(base, index) raise Refused {
        let value = exec_reduce(
          op,
          dtype,
          a.buffer,
          base,
          a.strides()[position],
          length,
          identity,
        )
        out.buffer.write(at, value)
        at = at + 1
        ignore(index)
      })
      out
    }
  }
}

///|
fn check_axis(a : NDArray, axis : Int32) -> Int32 raise Refused {
  let ndim = a.ndim()
  let position = if axis < 0 { axis + ndim } else { axis }
  if position < 0 || position >= ndim {
    raise AxisOutOfRange(axis~, ndim~)
  }
  position
}

///|
fn remove_axis(shape : Array[Int32], position : Int32) -> Array[Int32] {
  let out : Array[Int32] = []
  for i in 0..<shape.length() {
    if i != position {
      out.push(shape[i])
    }
  }
  out
}

///|
fn for_each_outer(
  a : NDArray,
  axis : Int32,
  body : (Int32, Int32) -> Unit raise Refused,
) -> Unit raise Refused {
  let ndim = a.ndim()
  let dims : Array[Int32] = []
  let strides : Array[Int32] = []
  for i in 0..<ndim {
    if i != axis {
      dims.push(a.shape()[i])
      strides.push(a.strides()[i])
    }
  }
  for dim in dims {
    if dim == 0 {
      return
    }
  }
  let depth = dims.length()
  let index = Array::make(depth, 0)
  let mut base = a.offset()
  let mut at = 0
  while true {
    body(base, at)
    at = at + 1
    let mut moved = false
    let mut i = depth - 1
    while i >= 0 {
      index[i] = index[i] + 1
      base = base + strides[i]
      if index[i] < dims[i] {
        moved = true
        break
      }
      base = base - strides[i] * dims[i]
      index[i] = 0
      i = i - 1
    }
    if !moved {
      break
    }
  }
}
