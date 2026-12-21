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

///|
test "gk15, cubature, ode_rk45, and stiff ode_bdf2" {
  // Integral of sin(x) on [0, pi] == 2.0
  let pi = 3.141592653589793
  let qr = gk15(fn(x) { @math.sin(x) }, 0.0, pi, tol=1.0e-12)
  assert_true((qr.value - 2.0).abs() < 1.0e-11)
  assert_true(qr.evals > 0)

  // 2D cubature of x*y on [0,2]x[0,3] == 2 * 4.5 == 9.0
  let c2 = cubature(fn(p) { p[0] * p[1] }, [0.0, 0.0][:], [2.0, 3.0][:])
  assert_true((c2 - 9.0).abs() < 1.0e-12)

  // RK45 on y' = -y, y(0) = 1 -> y(2) = exp(-2)
  let sol = ode_rk45(
    fn(_t, y) { [-y[0]] },
    0.0,
    2.0,
    [1.0][:],
    rtol=1.0e-8,
    atol=1.0e-10,
  )
  assert_true(sol.success)
  let y_end = sol.y[sol.y.length() - 1][0]
  assert_true((y_end - @math.exp(-2.0)).abs() < 1.0e-7)

  // Stiff BDF2 on y' = -100 * y, y(0) = 1 -> y(0.1) = exp(-10)
  let stiff = ode_bdf2(
    fn(_t, y) { [-100.0 * y[0]] },
    0.0,
    0.1,
    [1.0][:],
    dt=0.002,
    tol=1.0e-10,
  )
  assert_true(stiff.success)
  let ys_end = stiff.y[stiff.y.length() - 1][0]
  assert_true((ys_end - @math.exp(-10.0)).abs() < 1.0e-3)
}
