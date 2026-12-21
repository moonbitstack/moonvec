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

///|
test "BSpline partition of unity, interpolation, and derivatives" {
  let knots = [0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 2.0, 2.0, 2.0]
  let mut bsum = 0.0
  for i = 0; i < 5; i = i + 1 {
    bsum += BSpline::basis(knots[:], 3, i, 0.7)
  }
  assert_true((bsum - 1.0).abs() < 1.0e-12)
  // Exact cubic polynomial x^3 on [0, 3]
  let xs = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
  let ys = xs.map(fn(x) { x * x * x })
  let bs = BSpline::interpolate(xs[:], ys[:], degree=3)
  assert_true((bs.eval(1.25) - 1.25 * 1.25 * 1.25).abs() < 1.0e-10)
  assert_true((bs.eval_deriv(1.25, order=1) - 3.0 * 1.25 * 1.25).abs() < 1.0e-9)
  assert_true((bs.eval_deriv(1.25, order=2) - 6.0 * 1.25).abs() < 1.0e-8)
}

///|
test "Chebyshev fit, Clenshaw eval, and derivative" {
  let ch = Chebyshev::fit(fn(x) { @math.sin(x) }, 16, a=0.0, b=2.0)
  assert_true((ch.eval(0.75) - @math.sin(0.75)).abs() < 1.0e-12)
  let dch = ch.derivative()
  assert_true((dch.eval(0.75) - @math.cos(0.75)).abs() < 1.0e-11)
}

///|
test "RegularGrid, RbfInterp, and akima" {
  // f(x, y) = 2x + 3y
  let xs = [0.0, 1.0, 2.0]
  let ys = [0.0, 1.0, 2.0, 3.0]
  let vals : Array[Double] = []
  for x in xs {
    for y in ys {
      vals.push(2.0 * x + 3.0 * y)
    }
  }
  let rg = RegularGrid::new([xs, ys], vals)
  assert_true((rg.eval([1.25, 2.5][:]) - 10.0).abs() < 1.0e-12)
  let rgn = RegularGrid::new([xs, ys], vals, mode=Nearest)
  assert_eq(rgn.eval([1.1, 2.9][:]), 2.0 * 1.0 + 3.0 * 3.0)

  // RBF interpolation reproduces sample points & linear field exactly
  let pts = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 0.5]]
  let fvals = pts.map(fn(p) { 2.0 * p[0] - p[1] + 1.0 })
  for kernel in [ThinPlateSpline, Multiquadric, Gaussian, Cubic, Linear] {
    let rbf = RbfInterp::fit(pts, fvals, kernel~)
    for i = 0; i < pts.length(); i = i + 1 {
      assert_true((rbf.eval(pts[i][:]) - fvals[i]).abs() < 1.0e-9)
    }
    assert_true(
      (rbf.eval([0.3, 0.7][:]) - (2.0 * 0.3 - 0.7 + 1.0)).abs() < 1.0e-8,
    )
  }

  // Akima reproduces linear & hits knots exactly
  let ax = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
  let ay = ax.map(fn(x) { 2.0 * x + 1.0 })
  assert_true((akima(ax[:], ay[:], 2.5) - 6.0).abs() < 1.0e-12)
  let step_y = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
  let mid_v = akima(ax[:], step_y[:], 2.5)
  assert_true(mid_v >= -1.0e-12 && mid_v <= 1.0 + 1.0e-12)
}
