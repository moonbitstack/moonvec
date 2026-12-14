// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "ragged rows, zero-copy write-through, slice_rows, sums, and padding" {
  let r = Ragged::from_rows([[1.0, 2.0], [], [3.0, 4.0, 5.0]])
  assert_eq(r.num_rows(), 3)
  assert_eq(r.total_len(), 5)
  assert_eq(r.offsets(), [0, 2, 2, 5])
  assert_eq(r.lengths(), [2, 0, 3])
  assert_eq(r.row(0).to_doubles(), [1.0, 2.0])
  assert_eq(r.row(1).to_doubles(), [])
  assert_eq(r.row(-1).to_doubles(), [3.0, 4.0, 5.0])
  // Zero-copy write-through
  r.row(0).set_at([1], @v.Real(20.0))
  assert_eq(r.values().at([1]).to_double(), 20.0)
  assert_eq(r.row_sums().to_doubles(), [21.0, 0.0, 12.0])
  let sub = r.slice_rows(1, 3)
  assert_eq(sub.num_rows(), 2)
  assert_eq(sub.offsets(), [0, 0, 3])
  assert_eq(sub.row(1).to_doubles(), [3.0, 4.0, 5.0])
  let padded = r.to_padded(fill=-1.0)
  assert_eq(padded.shape(), [3, 3])
  assert_eq(padded.to_doubles(), [
    1.0, 20.0, -1.0, -1.0, -1.0, -1.0, 3.0, 4.0, 5.0,
  ])
}

///|
test "nested ragged flatten_one and to_ragged" {
  let nr = NestedRagged::new(
    [[0, 2, 3], [0, 2, 2, 5]],
    @v.from_doubles([10.0, 20.0, 30.0, 40.0, 50.0], [5]),
  )
  assert_eq(nr.depth(), 2)
  assert_eq(nr.outer_len(), 2)
  let flat = nr.to_ragged()
  assert_eq(flat.offsets(), [0, 2, 5])
  assert_eq(flat.row(1).to_doubles(), [30.0, 40.0, 50.0])
}
