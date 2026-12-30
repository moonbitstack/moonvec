// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// The arithmetic mean: an integer array answers in `float64`, and an empty axis gives NaN.
pub fn mean(
  a : NDArray,
  axis? : Int32,
  keepdims~ : Bool = false,
) -> NDArray raise Refused {
  let totals = sum(a, axis?, keepdims~)
  let count = count_along(a, axis)
  let dtype = if totals.dtype().is_exact() { F64 } else { totals.dtype() }
  let out = alloc(totals.shape(), dtype)
  let mut at = 0
  for_each_offset(totals, fn(offset) raise Refused {
    out.buffer.write(
      at,
      Real(totals.buffer.read(offset).to_double() / count.to_double()),
    )
    at = at + 1
  })
  out
}

///|
/// The variance with `ddof` degrees of freedom removed from the count.
pub fn variance(
  a : NDArray,
  axis? : Int32,
  ddof~ : Int32 = 0,
  keepdims~ : Bool = false,
) -> NDArray raise Refused {
  let count = count_along(a, axis)
  if count - ddof <= 0 {
    raise Domain(
      message="variance needs more values than the degrees of freedom removed",
    )
  }
  let average = mean(a, axis?, keepdims=true)
  let spread = subtract(a, average)
  let squared = multiply(spread, spread)
  let totals = sum(squared, axis?, keepdims=true)
  let dtype = if totals.dtype().is_exact() { F64 } else { totals.dtype() }
  let values = totals.to_numbers()
  let out = alloc(reduced_shape(a, axis, keepdims), dtype)
  for i in 0..<values.length() {
    out.buffer.write(
      i,
      Real(values[i].to_double() / (count - ddof).to_double()),
    )
  }
  out
}

///|
/// The standard deviation, the square root of the variance.
pub fn std(
  a : NDArray,
  axis? : Int32,
  ddof~ : Int32 = 0,
  keepdims~ : Bool = false,
) -> NDArray raise Refused {
  let spread = variance(a, axis?, ddof~, keepdims~)
  let values = spread.to_numbers()
  let out = alloc(spread.shape(), spread.dtype())
  for i in 0..<values.length() {
    out.buffer.write(i, Real(values[i].to_double().sqrt()))
  }
  out
}

///|
/// The index of the smallest element along the axis; the first one wins a tie.
pub fn argmin(
  a : NDArray,
  axis? : Int32,
  keepdims~ : Bool = false,
) -> NDArray raise Refused {
  arg_reduce(a, axis?, keepdims, false)
}

///|
/// The index of the largest element along the axis; the first one wins a tie.
pub fn argmax(
  a : NDArray,
  axis? : Int32,
  keepdims~ : Bool = false,
) -> NDArray raise Refused {
  arg_reduce(a, axis?, keepdims, true)
}

///|
fn reduced_shape(
  a : NDArray,
  axis : Int32?,
  keepdims : Bool,
) -> Array[Int32] raise Refused {
  match axis {
    None => if keepdims { Array::make(a.ndim(), 1) } else { [] }
    Some(axis) => {
      let position = check_axis(a, axis)
      if keepdims {
        let shape = a.shape()
        shape[position] = 1
        shape
      } else {
        remove_axis(a.shape(), position)
      }
    }
  }
}

///|
fn count_along(a : NDArray, axis : Int32?) -> Int32 raise Refused {
  match axis {
    None => a.size()
    Some(axis) => a.shape()[check_axis(a, axis)]
  }
}

///|
fn arg_reduce(
  a : NDArray,
  axis? : Int32,
  keepdims : Bool,
  largest : Bool,
) -> NDArray raise Refused {
  match axis {
    None => {
      if a.size() == 0 {
        raise EmptyAxis(axis=0)
      }
      let mut best = 0
      let mut best_value = Boolean(false)
      let mut first = true
      let mut at = 0
      for_each_offset(a, fn(offset) raise Refused {
        let value = a.buffer.read(offset)
        let better = if first {
          true
        } else if largest {
          value.compare_value(best_value) > 0
        } else {
          value.compare_value(best_value) < 0
        }
        if better {
          best = at
          best_value = value
          first = false
        }
        at = at + 1
      })
      let shape = if keepdims { Array::make(a.ndim(), 1) } else { [] }
      let out = alloc(shape, I64)
      out.buffer.write(0, Signed(best.to_int64()))
      out
    }
    Some(axis) => {
      let position = check_axis(a, axis)
      let length = a.shape()[position]
      if length == 0 {
        raise EmptyAxis(axis=position)
      }
      let out_shape = if keepdims {
        let shape = a.shape()
        shape[position] = 1
        shape
      } else {
        remove_axis(a.shape(), position)
      }
      let out = alloc(out_shape, I64)
      let stride = a.strides()[position]
      let mut at = 0
      for_each_outer(a, position, fn(base, index) raise Refused {
        let mut best = 0
        let mut best_value = a.buffer.read(base)
        for i in 1..<length {
          let value = a.buffer.read(base + i * stride)
          let better = if largest {
            value.compare_value(best_value) > 0
          } else {
            value.compare_value(best_value) < 0
          }
          if better {
            best = i
            best_value = value
          }
        }
        out.buffer.write(at, Signed(best.to_int64()))
        at = at + 1
        ignore(index)
      })
      out
    }
  }
}
