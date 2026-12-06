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
}
