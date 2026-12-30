// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "linear layout and axis laws" {
  assert_eq(@laws.byte_span_in_bounds(0, 16, 32), true)
  assert_eq(@laws.byte_span_in_bounds(24, 16, 32), false)
  assert_eq(@laws.ragged_row_len(3, 7), 4)
  assert_eq(@laws.normalize_axis_in_bounds(-1, 3), 2)
  assert_eq(@laws.normalize_axis_in_bounds(0, 3), 0)
  assert_eq(@laws.broadcast_dim_valid(1, 5), 5)
  assert_eq(@laws.broadcast_dim_valid(5, 1), 5)
  assert_eq(@laws.broadcast_dim_valid(4, 4), 4)
  assert_eq(@laws.broadcast_dim_assoc(1, 4, 4), true)
  assert_eq(@laws.mx_block_index_flat(2, 7, 4), 71)
  assert_eq(@laws.pq_subspace_byte_len(128, 8), 16)
  assert_eq(@laws.arrow_align_64_bound(65), 128)
  assert_eq(@laws.mx_block_count_bound(33), 2)
  assert_eq(@laws.pq_code_offset_in_bounds(3, 8, 5, 16), 53)
  assert_eq(@laws.hnsw_level_clamped(20, 16), 16)
}
