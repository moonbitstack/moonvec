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

///|
pub fn broadcast_dim_commutes(
  a : Int32,
  b : Int32,
) -> Bool where {
  proof_require: a >= 0 && b >= 0 && (a == b || a == 1 || b == 1),
  proof_ensure: result => result,
} {
  let ab = if a == 1 { b } else { a }
  let ba = if b == 1 { a } else { b }
  ab == ba
}

///|
pub fn broadcast_dim_idempotent(
  a : Int32,
) -> Bool where {
  proof_require: a >= 0,
  proof_ensure: result => result,
} {
  let aa = if a == 1 { a } else { a }
  aa == a
}

///|
#proof_pure
pub fn slice_offset_in_bounds(
  base : Int32,
  index : Int32,
  stride : Int32,
  capacity : Int32,
) -> Bool {
  base >= 0 &&
  index >= 0 &&
  stride >= 0 &&
  capacity >= 0 &&
  base <= capacity &&
  (stride == 0 || index <= (capacity - base) / stride)
}

///|
pub fn arrow_align_64_bound(
  byte_len : Int32,
) -> Int32 where {
  proof_require: byte_len >= 0 && byte_len <= 1073741760,
  proof_ensure: result => {
    result >= byte_len && result - byte_len < 64 && result % 64 == 0
  },
} {
  if byte_len == 0 {
    0
  } else {
    let rem = byte_len % 64
    if rem == 0 {
      byte_len
    } else {
      byte_len + (64 - rem)
    }
  }
}

///|
pub fn arrow_validity_bytes_bound(
  len : Int32,
) -> Int32 where {
  proof_require: len >= 0 && len <= 1073741800,
  proof_ensure: result => {
    result >= 0 && result * 8 >= len && result * 8 - len < 8
  },
} {
  (len + 7) / 8
}

///|
pub fn mx_block_count_bound(
  len : Int32,
) -> Int32 where {
  proof_require: len >= 0 && len <= 1073741760,
  proof_ensure: result => {
    result >= 0 && result * 32 >= len && result * 32 - len < 32
  },
} {
  (len + 31) / 32
}

///|
#proof_pure
pub fn mx_block_slot_in_bounds(
  block_idx : Int32,
  elem_off : Int32,
  total_blocks : Int32,
) -> Bool {
  block_idx >= 0 &&
  total_blocks >= 0 &&
  block_idx < total_blocks &&
  elem_off >= 0 &&
  elem_off < 32
}

///|
pub fn pq_code_offset_in_bounds(
  subspace : Int32,
  m_sub : Int32,
  code : Int32,
  ks : Int32,
) -> Int32 where {
  proof_require: subspace >= 0 &&
  m_sub > 0 &&
  subspace < m_sub &&
  code >= 0 &&
  ks > 0 &&
  ks <= 256 &&
  m_sub <= 4096 &&
  code < ks,
  proof_ensure: result => result >= 0 && result < m_sub * ks,
} {
  subspace * ks + code
}

///|
pub fn hnsw_level_clamped(
  raw_level : Int32,
  max_level : Int32,
) -> Int32 where {
  proof_require: max_level >= 0,
  proof_ensure: result => result >= 0 && result <= max_level,
} {
  if raw_level < 0 {
    0
  } else if raw_level > max_level {
    max_level
  } else {
    raw_level
  }
}

///|
#proof_pure
pub fn reshape_element_count_ok(
  rows : Int32,
  cols : Int32,
  total : Int32,
) -> Bool {
  rows >= 0 &&
  cols >= 0 &&
  total >= 0 &&
  (rows == 0 || (cols == total / rows && total % rows == 0))
}

///|
pub fn broadcast_dim_assoc(
  a : Int32,
  b : Int32,
  c : Int32,
) -> Bool where {
  proof_require: a >= 1 &&
  b >= 1 &&
  c >= 1 &&
  (a == b || a == 1 || b == 1) &&
  (b == c || b == 1 || c == 1) &&
  (a == c || a == 1 || c == 1),
  proof_ensure: result => result,
} {
  let ab = if a == 1 { b } else { a }
  let ab_c = if ab == 1 { c } else { ab }
  let bc = if b == 1 { c } else { b }
  let a_bc = if a == 1 { bc } else { a }
  ab_c == a_bc
}

///|
pub fn mx_block_index_flat(
  block_idx : Int32,
  elem_off : Int32,
  total_blocks : Int32,
) -> Int32 where {
  proof_require: total_blocks > 0 &&
  total_blocks <= 33554431 &&
  block_idx >= 0 &&
  block_idx < total_blocks &&
  elem_off >= 0 &&
  elem_off < 32,
  proof_ensure: result => {
    result >= 0 &&
    result < total_blocks * 32 &&
    result / 32 == block_idx &&
    result % 32 == elem_off
  },
} {
  block_idx * 32 + elem_off
}

///|
pub fn pq_subspace_byte_len(
  dim : Int32,
  m_sub : Int32,
) -> Int32 where {
  proof_require: dim > 0 && m_sub > 0 && m_sub <= dim && dim % m_sub == 0,
  proof_ensure: result => result > 0 && result <= dim && result * m_sub == dim,
} {
  dim / m_sub
}
