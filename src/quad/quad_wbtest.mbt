///|
test "trapz, simpson, romberg, gauss_leg, quad, diff, grad" {
  // Integral of x^3 on [0, 2] == 4.0
  let f = fn(x : Double) { x * x * x }
  assert_true((simpson(f, 0.0, 2.0) - 4.0).abs() < 1.0e-12)
  assert_true((romberg(f, 0.0, 2.0) - 4.0).abs() < 1.0e-12)
  assert_true((gauss_leg(f, 0.0, 2.0) - 4.0).abs() < 1.0e-12)
  assert_true((quad(f, 0.0, 2.0) - 4.0).abs() < 1.0e-11)
  assert_eq(trapz([0.0, 1.0, 2.0][:], [0.0, 1.0, 2.0][:]), 2.0)
  assert_true((diff(f, 2.0) - 12.0).abs() < 1.0e-6)
  let g = grad(fn(v) { v[0] * v[0] + 2.0 * v[1] }, [3.0, 4.0][:])
  assert_true((g[0] - 6.0).abs() < 1.0e-6)
  assert_true((g[1] - 2.0).abs() < 1.0e-6)
}
