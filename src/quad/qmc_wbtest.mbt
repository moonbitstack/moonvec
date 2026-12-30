// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "sobol halton lhs and qmc_integrate" {
  let sob = Sobol::new(dim=4)
  let pts = sob.sample(64)
  assert_eq(pts.length(), 64)
  assert_eq(pts[0].length(), 4)
  let disc = star_discrepancy(pts)
  assert_true(disc < 0.4)
  let hal = Halton::new(dim=3)
  let hpts = hal.sample(16)
  assert_eq(hpts.length(), 16)
  assert_true((hpts[0][0] - 0.5).abs() < 1.0e-12)
  let lhs = LatinHypercube::new(dim=2)
  let lpts = lhs.sample(10, centered=true)
  assert_eq(lpts.length(), 10)
  // Integrate x0 * x1 * x2 over [0,1]^3 -> exact 1/8 = 0.125
  let est = qmc_integrate(
    fn(x) { x[0] * x[1] * x[2] },
    dim=3,
    n=512,
    scramble_seed=b"qmc-test-seed-v1\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"[:],
  )
  assert_true((est - 0.125).abs() < 0.01)
}
