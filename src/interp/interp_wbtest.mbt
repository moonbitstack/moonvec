///|
test "linear, Spline, pchip, bary, and bilinear interpolation" {
  let xs = [0.0, 1.0, 2.0, 3.0]
  let ys = [0.0, 1.0, 4.0, 9.0]
  assert_eq(linear(xs[:], ys[:], 1.5), 2.5)
  assert_true((bary(xs[:], ys[:], 1.5) - 2.25).abs() < 1.0e-12)
  let sp = Spline::new(xs[:], ys[:])
  assert_true((sp.eval(2.0) - 4.0).abs() < 1.0e-12)
  let pc = pchip(xs[:], ys[:], 1.5)
  assert_true(pc > 1.0 && pc < 4.0)
  let gx = [0.0, 2.0]
  let gy = [0.0, 2.0]
  let gz = [[0.0, 2.0], [2.0, 4.0]]
  assert_eq(bilinear(gx[:], gy[:], gz, 1.0, 1.0), 2.0)
}
