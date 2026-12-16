// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "NDArray bracket indexing, assignment, and axis-0 slicing" {
  let a = @moonvec.arange(start=0.0, stop=6.0)
  let m = @moonvec.reshape(a, [2, 3])
  assert_eq(m[[1, 2]], @moonvec.Real(5.0))
  m[[1, 2]] = @moonvec.Real(99.0)
  assert_eq(m[[1, 2]], @moonvec.Real(99.0))

  let s = a[1:4]
  assert_eq(s.shape(), [3])
  assert_eq(s[[0]], @moonvec.Real(1.0))
  assert_eq(s[[2]], @moonvec.Real(3.0))

  let bshape = @moonvec.broadcast([2, 1], [1, 3])
  assert_eq(bshape, [2, 3])
  let b = @moonvec.broadcast_to(@moonvec.array([7.0]), [2])
  assert_eq(b[[1]], @moonvec.Real(7.0))
}
