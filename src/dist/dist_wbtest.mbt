///|
test "dist metrics, cdist, and pdist" {
  let a = [1.0, 0.0, 0.0]
  let b = [0.0, 3.0, 4.0]
  assert_true((l2(a[:], [1.0, 3.0, 4.0][:]) - 5.0).abs() < 1.0e-12)
  assert_eq(l1(a[:], b[:]), 8.0)
  assert_true((cos(a[:], b[:]) - 1.0).abs() < 1.0e-12)
  assert_eq(hamming([1, 0, 1][:], [1, 1, 0][:]), 2)
  assert_true(
    (jaccard([true, false, true][:], [true, true, false][:]) - 2.0 / 3.0).abs() <
    1.0e-12,
  )
  let cd = cdist([a], [b])
  assert_true((cd[0][0] - 26.0.sqrt()).abs() < 1.0e-12)
  assert_eq(pdist([a, b]).length(), 1)
  assert_eq(chebyshev(a[:], b[:]), 4.0)
  let id2 = [[1.0, 0.0], [0.0, 4.0]]
  assert_true(
    (mahalanobis([1.0, 1.0][:], [0.0, 0.0][:], id2) - 5.0.sqrt()).abs() <
    1.0e-12,
  )
  assert_eq(hamming_bits([b'\x0F', b'\xAA'][:], [b'\xF0', b'\x55'][:]), 16)
  assert_true(cos_i8([1, 2, 3][:], [2, 4, 6][:]).abs() < 1.0e-12)
  let xa = @v.matrix([[0.0, 0.0], [1.0, 0.0]])
  let ya = @v.matrix([[0.0, 1.0], [3.0, 4.0]])
  let cdn = cdist_ndarray(xa, ya)
  assert_eq(cdn.shape(), [2, 2])
  let vals = cdn.to_doubles()
  assert_true((vals[1] - 5.0).abs() < 1.0e-12)
}
