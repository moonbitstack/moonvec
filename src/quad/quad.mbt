// Numerical integration and finite-difference differentiation.

///|
/// Composite trapezoidal rule over sample points `(xs, ys)`.
pub fn trapz(xs : ArrayView[Double], ys : ArrayView[Double]) -> Double {
  let n = xs.length()
  let mut s = 0.0
  for i = 0; i < n - 1; i = i + 1 {
    s += 0.5 * (xs[i + 1] - xs[i]) * (ys[i] + ys[i + 1])
  }
  s
}

///|
/// Composite Simpson's rule for `f` on `[a, b]` with `n` subintervals (rounded up to even).
pub fn simpson(
  f : (Double) -> Double,
  a : Double,
  b : Double,
  n~ : Int32 = 64,
) -> Double {
  let m = if n % 2 == 0 { n } else { n + 1 }
  let h = (b - a) / m.to_double()
  let mut s = f(a) + f(b)
  for i = 1; i < m; i = i + 1 {
    let w = if i % 2 == 0 { 2.0 } else { 4.0 }
    s += w * f(a + i.to_double() * h)
  }
  s * h / 3.0
}

///|
/// Romberg integration on `[a, b]` up to `order` Richardson extrapolations.
pub fn romberg(
  f : (Double) -> Double,
  a : Double,
  b : Double,
  order~ : Int32 = 6,
) -> Double {
  let r = Array::makei(order, fn(_) { Array::make(order, 0.0) })
  let mut h = b - a
  r[0][0] = 0.5 * h * (f(a) + f(b))
  let mut steps = 1
  for i = 1; i < order; i = i + 1 {
    h *= 0.5
    let mut sum = 0.0
    for k = 1; k <= steps; k = k + 1 {
      sum += f(a + (2 * k - 1).to_double() * h)
    }
    r[i][0] = 0.5 * r[i - 1][0] + h * sum
    let mut fac = 4.0
    for j = 1; j <= i; j = j + 1 {
      r[i][j] = r[i][j - 1] + (r[i][j - 1] - r[i - 1][j - 1]) / (fac - 1.0)
      fac *= 4.0
    }
    steps *= 2
  }
  r[order - 1][order - 1]
}

///|
/// 5-point Gauss-Legendre quadrature on `[a, b]`.
pub fn gauss_leg(f : (Double) -> Double, a : Double, b : Double) -> Double {
  let nodes = [
    -0.906179845938664, -0.5384693101056831, 0.0, 0.5384693101056831, 0.906179845938664,
  ]
  let weights = [
    0.2369268850561891, 0.4786286704993665, 0.5688888888888889, 0.4786286704993665,
    0.2369268850561891,
  ]
  let mid = 0.5 * (a + b)
  let half = 0.5 * (b - a)
  let mut s = 0.0
  for i = 0; i < 5; i = i + 1 {
    s += weights[i] * f(mid + half * nodes[i])
  }
  half * s
}

///|
/// Adaptive Simpson quadrature on `[a, b]` to absolute tolerance `tol`.
pub fn quad(
  f : (Double) -> Double,
  a : Double,
  b : Double,
  tol~ : Double = 1.0e-10,
) -> Double {
  fn asr(
    lo : Double,
    hi : Double,
    eps : Double,
    whole : Double,
    fa : Double,
    fb : Double,
    fc : Double,
    depth : Int32,
  ) -> Double {
    let mid = 0.5 * (lo + hi)
    let lm = 0.5 * (lo + mid)
    let rm = 0.5 * (mid + hi)
    let flm = f(lm)
    let frm = f(rm)
    let left = (mid - lo) / 6.0 * (fa + 4.0 * flm + fc)
    let right = (hi - mid) / 6.0 * (fc + 4.0 * frm + fb)
    let delta = left + right - whole
    if depth <= 0 || delta.abs() <= 15.0 * eps {
      return left + right + delta / 15.0
    }
    asr(lo, mid, 0.5 * eps, left, fa, fc, flm, depth - 1) +
    asr(mid, hi, 0.5 * eps, right, fc, fb, frm, depth - 1)
  }

  let fa = f(a)
  let fb = f(b)
  let mid = 0.5 * (a + b)
  let fc = f(mid)
  let whole = (b - a) / 6.0 * (fa + 4.0 * fc + fb)
  asr(a, b, tol, whole, fa, fb, fc, 20)
}

///|
/// Central finite-difference derivative of `f` at `x`.
pub fn diff(f : (Double) -> Double, x : Double, h~ : Double = 1.0e-6) -> Double {
  (f(x + h) - f(x - h)) / (2.0 * h)
}

///|
/// Central finite-difference gradient of scalar field `f` at `x`.
pub fn grad(
  f : (ArrayView[Double]) -> Double,
  x : ArrayView[Double],
  h~ : Double = 1.0e-6,
) -> Array[Double] {
  let p = Array::makei(x.length(), fn(i) { x[i] })
  Array::makei(x.length(), fn(i) {
    let orig = p[i]
    p[i] = orig + h
    let fp = f(p[:])
    p[i] = orig - h
    let fm = f(p[:])
    p[i] = orig
    (fp - fm) / (2.0 * h)
  })
}

///|
/// Result of adaptive Gauss-Kronrod quadrature.
pub(all) struct QuadResult {
  value : Double
  abserr : Double
  evals : Int32
}

///|
fn gk15_panel(
  f : (Double) -> Double,
  a : Double,
  b : Double,
) -> (Double, Double) {
  // Positive abscissae and weights for G7-K15 (Kronrod 1965 / QUADPACK).
  let xgk = [
    0.9914553711208126, 0.9491079123427585, 0.8648644233597691, 0.7415311855993944,
    0.5860872354376911, 0.4058451513773972, 0.2077849550078985, 0.0,
  ]
  let wgk = [
    0.0229353220105292, 0.06309209262997855, 0.10479001032225018, 0.14065325971552592,
    0.1690047266392679, 0.1903505780647854, 0.20443294007529889, 0.20948214108472782,
  ]
  let wg = [
    0.1294849661688697, 0.27970539148927664, 0.3818300505051189, 0.4179591836734694,
  ]
  let center = 0.5 * (a + b)
  let half = 0.5 * (b - a)
  let fc = f(center)
  let mut resk = wgk[7] * fc
  let mut resg = wg[3] * fc
  for j = 0; j < 7; j = j + 1 {
    let dx = half * xgk[j]
    let fsum = f(center - dx) + f(center + dx)
    resk += wgk[j] * fsum
    if j % 2 == 1 {
      resg += wg[j / 2] * fsum
    }
  }
  let v_k = resk * half
  let v_g = resg * half
  (v_k, (v_k - v_g).abs())
}

///|
/// Adaptive 15-point Gauss-Kronrod quadrature on `[a, b]`.
pub fn gk15(
  f : (Double) -> Double,
  a : Double,
  b : Double,
  tol~ : Double = 1.0e-10,
  max_depth~ : Int32 = 20,
) -> QuadResult {
  let mut evals = 0
  fn rec(
    lo : Double,
    hi : Double,
    eps : Double,
    depth : Int32,
  ) -> (Double, Double) {
    let (v, err) = gk15_panel(f, lo, hi)
    evals += 15
    if depth <= 0 || err <= eps {
      return (v, err)
    }
    let mid = 0.5 * (lo + hi)
    let (lv, le) = rec(lo, mid, 0.5 * eps, depth - 1)
    let (rv, re) = rec(mid, hi, 0.5 * eps, depth - 1)
    (lv + rv, le + re)
  }

  let (value, abserr) = rec(a, b, tol, max_depth)
  { value, abserr, evals, }
}

///|
/// N-dimensional tensor-product Gauss-Legendre cubature over `[lower, upper]`.
pub fn cubature(
  f : (ArrayView[Double]) -> Double,
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  order~ : Int32 = 5,
) -> Double {
  let dim = lower.length()
  if dim == 0 {
    return 0.0
  }
  let (nodes, weights) = if order <= 3 {
    (
      [-0.7745966692414834, 0.0, 0.7745966692414834],
      [0.5555555555555556, 0.8888888888888888, 0.5555555555555556],
    )
  } else {
    (
      [
        -0.906179845938664, -0.5384693101056831, 0.0, 0.5384693101056831, 0.906179845938664,
      ],
      [
        0.2369268850561891, 0.4786286704993665, 0.5688888888888889, 0.4786286704993665,
        0.2369268850561891,
      ],
    )
  }
  let nq = nodes.length()
  let pt = Array::make(dim, 0.0)
  let mut total = 0.0
  fn walk(d : Int32, w : Double) -> Unit {
    if d == dim {
      total += w * f(pt[:])
      return
    }
    let mid = 0.5 * (lower[d] + upper[d])
    let half = 0.5 * (upper[d] - lower[d])
    for i = 0; i < nq; i = i + 1 {
      pt[d] = mid + half * nodes[i]
      walk(d + 1, w * half * weights[i])
    }
  }

  walk(0, 1.0)
  total
}
