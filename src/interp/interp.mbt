// Interpolation: piecewise linear, natural cubic spline, PCHIP, barycentric
// Lagrange, and 2D bilinear.

///|
fn find_interval(xs : ArrayView[Double], x : Double) -> Int32 {
  let n = xs.length()
  if x <= xs[0] {
    return 0
  }
  if x >= xs[n - 1] {
    return n - 2
  }
  let mut lo = 0
  let mut hi = n - 2
  while lo <= hi {
    let mid = (lo + hi) / 2
    if x < xs[mid] {
      hi = mid - 1
    } else if x > xs[mid + 1] {
      lo = mid + 1
    } else {
      return mid
    }
  }
  lo
}

///|
/// Piecewise linear 1D interpolation (clamped outside `[xs[0], xs[n-1]]`).
pub fn linear(
  xs : ArrayView[Double],
  ys : ArrayView[Double],
  x : Double,
) -> Double {
  let n = xs.length()
  if n == 0 {
    return 0.0 / 0.0
  }
  if n == 1 || x <= xs[0] {
    return ys[0]
  }
  if x >= xs[n - 1] {
    return ys[n - 1]
  }
  let i = find_interval(xs, x)
  let t = (x - xs[i]) / (xs[i + 1] - xs[i])
  ys[i] + t * (ys[i + 1] - ys[i])
}

///|
/// Natural cubic spline interpolator.
pub struct Spline {
  xs : Array[Double]
  a : Array[Double]
  b : Array[Double]
  c : Array[Double]
  d : Array[Double]
}

///|
pub fn Spline::new(xs : ArrayView[Double], ys : ArrayView[Double]) -> Spline {
  let n = xs.length()
  let x_arr = Array::makei(n, fn(i) { xs[i] })
  let a = Array::makei(n, fn(i) { ys[i] })
  let b = Array::make(n - 1, 0.0)
  let c = Array::make(n, 0.0)
  let d = Array::make(n - 1, 0.0)
  if n <= 2 {
    if n == 2 {
      b[0] = (ys[1] - ys[0]) / (xs[1] - xs[0])
    }
    return { xs: x_arr, a, b, c, d, }
  }
  let h = Array::makei(n - 1, fn(i) { xs[i + 1] - xs[i] })
  let alpha = Array::make(n, 0.0)
  for i = 1; i < n - 1; i = i + 1 {
    alpha[i] = 3.0 / h[i] * (a[i + 1] - a[i]) -
      3.0 / h[i - 1] * (a[i] - a[i - 1])
  }
  let l = Array::make(n, 1.0)
  let mu = Array::make(n, 0.0)
  let z = Array::make(n, 0.0)
  for i = 1; i < n - 1; i = i + 1 {
    l[i] = 2.0 * (xs[i + 1] - xs[i - 1]) - h[i - 1] * mu[i - 1]
    mu[i] = h[i] / l[i]
    z[i] = (alpha[i] - h[i - 1] * z[i - 1]) / l[i]
  }
  let mut j = n - 2
  while j >= 0 {
    c[j] = z[j] - mu[j] * c[j + 1]
    b[j] = (a[j + 1] - a[j]) / h[j] - h[j] * (c[j + 1] + 2.0 * c[j]) / 3.0
    d[j] = (c[j + 1] - c[j]) / (3.0 * h[j])
    j -= 1
  }
  { xs: x_arr, a, b, c, d, }
}

///|
pub fn Spline::eval(self : Spline, x : Double) -> Double {
  let i = find_interval(self.xs[:], x)
  let dx = x - self.xs[i]
  self.a[i] + dx * (self.b[i] + dx * (self.c[i] + dx * self.d[i]))
}

///|
/// Monotonicity-preserving Piecewise Cubic Hermite Interpolating Polynomial (`PCHIP`).
pub fn pchip(
  xs : ArrayView[Double],
  ys : ArrayView[Double],
  x : Double,
) -> Double {
  let n = xs.length()
  if n <= 2 {
    return linear(xs, ys, x)
  }
  let h = Array::makei(n - 1, fn(i) { xs[i + 1] - xs[i] })
  let delta = Array::makei(n - 1, fn(i) { (ys[i + 1] - ys[i]) / h[i] })
  let deriv = Array::make(n, 0.0)
  for k = 1; k < n - 1; k = k + 1 {
    if delta[k - 1] * delta[k] > 0.0 {
      let w1 = 2.0 * h[k] + h[k - 1]
      let w2 = h[k] + 2.0 * h[k - 1]
      deriv[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k])
    }
  }
  deriv[0] = ((2.0 * h[0] + h[1]) * delta[0] - h[0] * delta[1]) / (h[0] + h[1])
  if deriv[0] * delta[0] <= 0.0 {
    deriv[0] = 0.0
  } else if deriv[0].abs() > 3.0 * delta[0].abs() {
    deriv[0] = 3.0 * delta[0]
  }
  let m = n - 1
  deriv[m] = (
      (2.0 * h[m - 1] + h[m - 2]) * delta[m - 1] - h[m - 1] * delta[m - 2]
    ) /
    (h[m - 1] + h[m - 2])
  if deriv[m] * delta[m - 1] <= 0.0 {
    deriv[m] = 0.0
  } else if deriv[m].abs() > 3.0 * delta[m - 1].abs() {
    deriv[m] = 3.0 * delta[m - 1]
  }
  let i = find_interval(xs, x)
  let t = (x - xs[i]) / h[i]
  let t2 = t * t
  let t3 = t2 * t
  let h00 = 2.0 * t3 - 3.0 * t2 + 1.0
  let h10 = t3 - 2.0 * t2 + t
  let h01 = -2.0 * t3 + 3.0 * t2
  let h11 = t3 - t2
  h00 * ys[i] +
  h10 * h[i] * deriv[i] +
  h01 * ys[i + 1] +
  h11 * h[i] * deriv[i + 1]
}

///|
/// Barycentric Lagrange polynomial interpolation through `(xs, ys)`.
pub fn bary(
  xs : ArrayView[Double],
  ys : ArrayView[Double],
  x : Double,
) -> Double {
  let n = xs.length()
  let w = Array::make(n, 1.0)
  for j = 0; j < n; j = j + 1 {
    if (x - xs[j]).abs() < 1.0e-14 {
      return ys[j]
    }
    let mut p = 1.0
    for k = 0; k < n; k = k + 1 {
      if k != j {
        p *= xs[j] - xs[k]
      }
    }
    w[j] = 1.0 / p
  }
  let mut num = 0.0
  let mut den = 0.0
  for j = 0; j < n; j = j + 1 {
    let t = w[j] / (x - xs[j])
    num += t * ys[j]
    den += t
  }
  num / den
}

///|
/// 2D bilinear interpolation on a rectilinear grid `(xs, ys, z[iy][ix])`.
pub fn bilinear(
  xs : ArrayView[Double],
  ys : ArrayView[Double],
  z : Array[Array[Double]],
  x : Double,
  y : Double,
) -> Double {
  let ix = find_interval(xs, x)
  let iy = find_interval(ys, y)
  let tx = (x - xs[ix]) / (xs[ix + 1] - xs[ix])
  let ty = (y - ys[iy]) / (ys[iy + 1] - ys[iy])
  let v0 = z[iy][ix] * (1.0 - tx) + z[iy][ix + 1] * tx
  let v1 = z[iy + 1][ix] * (1.0 - tx) + z[iy + 1][ix + 1] * tx
  v0 * (1.0 - ty) + v1 * ty
}
