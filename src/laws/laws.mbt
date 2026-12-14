// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
#proof_pure
pub fn byte_span_in_bounds(
  offset : Int32,
  count : Int32,
  capacity : Int32,
) -> Bool {
  offset >= 0 &&
  count >= 0 &&
  capacity >= 0 &&
  offset <= capacity &&
  count <= capacity - offset
}

///|
#proof_pure
pub fn ragged_row_len(
  row_start : Int32,
  row_stop : Int32,
) -> Int32 where {
  proof_require: row_start >= 0 &&
  row_stop >= row_start &&
  row_stop <= 1073741823,
  proof_ensure: result => result >= 0 && row_start + result == row_stop,
} {
  row_stop - row_start
}

///|
#proof_pure
pub fn normalize_axis_in_bounds(
  axis : Int32,
  ndim : Int32,
) -> Int32 where {
  proof_require: ndim > 0 && axis >= -ndim && axis < ndim,
  proof_ensure: result => result >= 0 && result < ndim,
} {
  if axis < 0 {
    axis + ndim
  } else {
    axis
  }
}

///|
#proof_pure
pub fn broadcast_dim_valid(
  a : Int32,
  b : Int32,
) -> Int32 where {
  proof_require: a >= 0 && b >= 0 && (a == b || a == 1 || b == 1),
  proof_ensure: result => result >= 0 && (result == a || result == b),
} {
  if a == 1 {
    b
  } else {
    a
  }
}
