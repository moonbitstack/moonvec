// ODE initial-value problem solvers: Dormand-Prince RK45 and implicit BDF2.

///|
/// Solution trajectory returned by `ode_rk45` and `ode_bdf2`.
pub(all) struct OdeSolution {
  t : Array[Double]
  y : Array[Array[Double]]
  nfev : Int32
  success : Bool
}

///|
/// Adaptive Dormand-Prince 5(4) Runge-Kutta solver for `y' = f(t, y)` on `[t0, t1]`.
pub fn ode_rk45(
  f : (Double, ArrayView[Double]) -> Array[Double],
  t0 : Double,
  t1 : Double,
  y0 : ArrayView[Double],
  rtol~ : Double = 1.0e-6,
  atol~ : Double = 1.0e-9,
  max_steps~ : Int32 = 10000,
) -> OdeSolution {
  let n = y0.length()
  let ts : Array[Double] = [t0]
  let ys : Array[Array[Double]] = [Array::makei(n, fn(i) { y0[i] })]
  let dir = if t1 >= t0 { 1.0 } else { -1.0 }
  let span = (t1 - t0).abs()
  if span == 0.0 {
    return { t: ts, y: ys, nfev: 0, success: true, }
  }
  let mut t = t0
  let mut y = Array::makei(n, fn(i) { y0[i] })
  let mut h = dir * (span / 20.0).min(0.1)
  let mut k1 = f(t, y[:])
  let mut nfev = 1
  let mut steps = 0
  let tmp = Array::make(n, 0.0)
  let y5 = Array::make(n, 0.0)
  let yerr = Array::make(n, 0.0)
  while steps < max_steps && dir * (t1 - t) > 1.0e-14 * span.max(1.0) {
    if dir * (t + h - t1) > 0.0 {
      h = t1 - t
    }
    // Dormand-Prince stages
    for i = 0; i < n; i = i + 1 {
      tmp[i] = y[i] + h * (1.0 / 5.0) * k1[i]
    }
    let k2 = f(t + h / 5.0, tmp[:])
    for i = 0; i < n; i = i + 1 {
      tmp[i] = y[i] + h * (3.0 / 40.0 * k1[i] + 9.0 / 40.0 * k2[i])
    }
    let k3 = f(t + 3.0 * h / 10.0, tmp[:])
    for i = 0; i < n; i = i + 1 {
      tmp[i] = y[i] +
        h * (44.0 / 45.0 * k1[i] - 56.0 / 15.0 * k2[i] + 32.0 / 9.0 * k3[i])
    }
    let k4 = f(t + 4.0 * h / 5.0, tmp[:])
    for i = 0; i < n; i = i + 1 {
      tmp[i] = y[i] +
        h *
        (
          19372.0 / 6561.0 * k1[i] -
          25360.0 / 2187.0 * k2[i] +
          64448.0 / 6561.0 * k3[i] -
          212.0 / 729.0 * k4[i]
        )
    }
    let k5 = f(t + 8.0 * h / 9.0, tmp[:])
    for i = 0; i < n; i = i + 1 {
      tmp[i] = y[i] +
        h *
        (
          9017.0 / 3168.0 * k1[i] -
          355.0 / 33.0 * k2[i] +
          46732.0 / 5247.0 * k3[i] +
          49.0 / 176.0 * k4[i] -
          5103.0 / 18656.0 * k5[i]
        )
    }
    let k6 = f(t + h, tmp[:])
    for i = 0; i < n; i = i + 1 {
      y5[i] = y[i] +
        h *
        (
          35.0 / 384.0 * k1[i] +
          500.0 / 1113.0 * k3[i] +
          125.0 / 192.0 * k4[i] -
          2187.0 / 6784.0 * k5[i] +
          11.0 / 84.0 * k6[i]
        )
    }
    let k7 = f(t + h, y5[:])
    nfev += 6
    let mut err_sq = 0.0
    for i = 0; i < n; i = i + 1 {
      yerr[i] = h *
        (
          71.0 / 57600.0 * k1[i] -
          71.0 / 16695.0 * k3[i] +
          71.0 / 1920.0 * k4[i] -
          17253.0 / 339200.0 * k5[i] +
          22.0 / 525.0 * k6[i] -
          1.0 / 40.0 * k7[i]
        )
      let scale = atol + rtol * y[i].abs().max(y5[i].abs())
      let r = yerr[i] / scale
      err_sq += r * r
    }
    let err = (err_sq / n.to_double()).sqrt()
    if err <= 1.0 || h.abs() <= 1.0e-13 * span.max(1.0) {
      t += h
      y = y5.copy()
      k1 = k7
      ts.push(t)
      ys.push(y.copy())
      steps += 1
    }
    let fac = if err <= 1.0e-30 {
      5.0
    } else {
      (0.9 * @math.pow(err, -0.2)).max(0.2).min(5.0)
    }
    h *= fac
  }
  let ok = dir * (t1 - t) <= 1.0e-12 * span.max(1.0)
  { t: ts, y: ys, nfev, success: ok, }
}

///|
fn solve_linear_small(
  a : Array[Array[Double]],
  b : Array[Double],
) -> (Array[Double], Bool) {
  let n = b.length()
  let m = Array::makei(n, fn(i) { a[i].copy() })
  let rhs = b.copy()
  for k = 0; k < n; k = k + 1 {
    let mut piv = k
    let mut best = m[k][k].abs()
    for i = k + 1; i < n; i = i + 1 {
      let c = m[i][k].abs()
      if c > best {
        best = c
        piv = i
      }
    }
    if best <= 1.0e-30 {
      return (Array::make(n, 0.0), false)
    }
    if piv != k {
      let tr = m[k]
      m[k] = m[piv]
      m[piv] = tr
      let tb = rhs[k]
      rhs[k] = rhs[piv]
      rhs[piv] = tb
    }
    for i = k + 1; i < n; i = i + 1 {
      let fac = m[i][k] / m[k][k]
      for j = k + 1; j < n; j = j + 1 {
        m[i][j] -= fac * m[k][j]
      }
      rhs[i] -= fac * rhs[k]
    }
  }
  let x = Array::make(n, 0.0)
  let mut i = n - 1
  while i >= 0 {
    let mut s = rhs[i]
    for j = i + 1; j < n; j = j + 1 {
      s -= m[i][j] * x[j]
    }
    x[i] = s / m[i][i]
    i -= 1
  }
  (x, true)
}

///|
/// Implicit 2-step Backward Differentiation Formula (BDF2) with finite-difference
/// Newton iteration for stiff ODEs `y' = f(t, y)` on `[t0, t1]`.
pub fn ode_bdf2(
  f : (Double, ArrayView[Double]) -> Array[Double],
  t0 : Double,
  t1 : Double,
  y0 : ArrayView[Double],
  dt~ : Double = 0.01,
  tol~ : Double = 1.0e-8,
  max_newton~ : Int32 = 15,
) -> OdeSolution {
  let n = y0.length()
  let ts : Array[Double] = [t0]
  let ys : Array[Array[Double]] = [Array::makei(n, fn(i) { y0[i] })]
  let span = t1 - t0
  if span.abs() <= 1.0e-30 {
    return { t: ts, y: ys, nfev: 0, success: true, }
  }
  let dir = if span >= 0.0 { 1.0 } else { -1.0 }
  let step_mag = dt.abs()
  let nsteps = (span.abs() / step_mag).ceil().to_int().max(1)
  let h = dir * span.abs() / nsteps.to_double()
  let mut nfev = 0
  let mut ok = true
  let newton_step = fn(
    tn : Double,
    y_guess : Array[Double],
    rhs_const : Array[Double],
    c_jac : Double,
  ) -> (Array[Double], Bool) {
    let yk = y_guess.copy()
    let mut converged = false
    for _it = 0; _it < max_newton; _it = _it + 1 {
      let fk = f(tn, yk[:])
      nfev += 1
      let g = Array::makei(n, fn(i) { yk[i] - c_jac * fk[i] - rhs_const[i] })
      let mut gnorm = 0.0
      for v in g {
        gnorm += v * v
      }
      if gnorm.sqrt() <= tol {
        converged = true
        break
      }
      // Finite-difference Jacobian of G(y) = y - c_jac * f(tn, y) - rhs_const
      let jac = Array::makei(n, fn(i) {
        let row = Array::make(n, 0.0)
        row[i] = 1.0
        row
      })
      for j = 0; j < n; j = j + 1 {
        let eps = 1.0e-7 * (1.0 + yk[j].abs())
        let yp = yk.copy()
        yp[j] += eps
        let fp = f(tn, yp[:])
        nfev += 1
        for i = 0; i < n; i = i + 1 {
          jac[i][j] -= c_jac * (fp[i] - fk[i]) / eps
        }
      }
      let neg_g = g.map(fn(v) { -v })
      let (dy, solved) = solve_linear_small(jac, neg_g)
      if !solved {
        return (yk, false)
      }
      let mut dnorm = 0.0
      for i = 0; i < n; i = i + 1 {
        yk[i] += dy[i]
        dnorm += dy[i] * dy[i]
      }
      if dnorm.sqrt() <= tol {
        converged = true
        break
      }
    }
    (yk, converged)
  }
  // Bootstrap step 1 with Backward Euler (BDF1): y1 - h f(t1, y1) = y0
  let y_prev0 = ys[0]
  let t1_step = t0 + h
  let (y1, ok1) = newton_step(t1_step, y_prev0, y_prev0, h)
  if !ok1 {
    ok = false
  }
  ts.push(t1_step)
  ys.push(y1)
  // BDF2 steps: y_{k+1} - (2/3) h f(t_{k+1}, y_{k+1}) = (4/3) y_k - (1/3) y_{k-1}
  let c2 = 2.0 * h / 3.0
  for s = 2; s <= nsteps; s = s + 1 {
    let tn = t0 + s.to_double() * h
    let yk = ys[s - 1]
    let ykm1 = ys[s - 2]
    let rhs_const = Array::makei(n, fn(i) {
      4.0 / 3.0 * yk[i] - 1.0 / 3.0 * ykm1[i]
    })
    let (yn, okn) = newton_step(tn, yk, rhs_const, c2)
    if !okn {
      ok = false
    }
    ts.push(tn)
    ys.push(yn)
  }
  { t: ts, y: ys, nfev, success: ok, }
}
