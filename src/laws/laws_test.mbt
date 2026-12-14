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
}
