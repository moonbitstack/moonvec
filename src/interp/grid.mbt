// N-D regular grid interpolation, RBF scattered-data interpolation, and Akima 1D spline.

///|
/// Interpolation method for `RegularGrid`.
#derive(Eq)
pub(all) enum GridMethod {
  Linear
  Nearest
}

///|
/// Tensor-product N-dimensional regular grid interpolator.
pub struct RegularGrid {
  axes : Array[Array[Double]]
  values : Array[Double]
  strides : Array[Int32]
  mode : GridMethod
}

///|
pub fn RegularGrid::new(
  axes : Array[Array[Double]],
  values : Array[Double],
  mode~ : GridMethod = Linear,
) -> RegularGrid raise @v.Refused {
  let ndim = axes.length()
  if ndim == 0 {
    raise @v.Domain(message="RegularGrid requires at least one axis")
  }
  let mut expected = 1
  for i = 0; i < ndim; i = i + 1 {
    if axes[i].length() < 1 {
      raise @v.Domain(message="RegularGrid axes must be non-empty")
    }
    expected *= axes[i].length()
  }
  if values.length() != expected {
    raise @v.ShapeMismatch(want=[expected], got=[values.length()])
  }
  let strides = Array::make(ndim, 1)
  let mut i = ndim - 2
  while i >= 0 {
    strides[i] = strides[i + 1] * axes[i + 1].length()
    i -= 1
  }
  {
    axes: axes.map(fn(ax) { ax.copy() }),
    values: values.copy(),
    strides,
    mode,
  }
}

///|
pub fn RegularGrid::eval(self : RegularGrid, pt : ArrayView[Double]) -> Double {
  let ndim = self.axes.length()
  match self.mode {
    Nearest => {
      let mut off = 0
      for d = 0; d < ndim; d = d + 1 {
        let ax = self.axes[d]
        let x = pt[d]
        let mut best = 0
        let mut best_dist = (x - ax[0]).abs()
        for k = 1; k < ax.length(); k = k + 1 {
          let dist = (x - ax[k]).abs()
          if dist < best_dist {
            best_dist = dist
            best = k
          }
        }
        off += best * self.strides[d]
      }
      self.values[off]
    }
    Linear => {
      let idxs = Array::make(ndim, 0)
      let weights = Array::make(ndim, 0.0)
      for d = 0; d < ndim; d = d + 1 {
        let ax = self.axes[d]
        let n = ax.length()
        if n == 1 {
          idxs[d] = 0
          weights[d] = 0.0
        } else {
          let idx = find_interval(ax[:], pt[d])
          let lo = ax[idx]
          let hi = ax[idx + 1]
          let t = (pt[d] - lo) / (hi - lo)
          let tc = if t < 0.0 { 0.0 } else if t > 1.0 { 1.0 } else { t }
          idxs[d] = idx
          weights[d] = tc
        }
      }
      let corners = 1 << ndim
      let mut acc = 0.0
      for mask = 0; mask < corners; mask = mask + 1 {
        let mut off = 0
        let mut w = 1.0
        for d = 0; d < ndim; d = d + 1 {
          let bit = (mask >> d) & 1
          let n = self.axes[d].length()
          let ci = if n == 1 { 0 } else { idxs[d] + bit }
          off += ci * self.strides[d]
          w *= if bit == 1 { weights[d] } else { 1.0 - weights[d] }
        }
        acc += w * self.values[off]
      }
      acc
    }
  }
}

///|
/// Radial Basis Function kernel family.
#derive(Eq)
pub(all) enum RbfKernel {
  ThinPlateSpline
  Multiquadric
  Gaussian
  Cubic
  Linear
}

///|
fn eval_rbf_kernel(kernel : RbfKernel, r : Double, eps : Double) -> Double {
  match kernel {
    Linear => r
    Cubic => r * r * r
    ThinPlateSpline => if r <= 1.0e-30 { 0.0 } else { r * r * @math.ln(r) }
    Multiquadric => (1.0 + eps * eps * r * r).sqrt()
    Gaussian => @math.exp(-(eps * eps * r * r))
  }
}

///|
fn solve_rbf(
  a : Array[Array[Double]],
  b : Array[Double],
) -> Array[Double] raise @v.Refused {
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
    if best <= 1.0e-14 {
      raise @v.NotSolvable(message="RBF interpolation matrix is singular")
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
  x
}

///|
/// Scattered-data Radial Basis Function interpolator with linear polynomial tail.
pub struct RbfInterp {
  points : Array[Array[Double]]
  weights : Array[Double]
  poly : Array[Double]
  kernel : RbfKernel
  epsilon : Double
}

///|
pub fn RbfInterp::fit(
  points : Array[Array[Double]],
  values : Array[Double],
  kernel~ : RbfKernel = ThinPlateSpline,
  epsilon~ : Double = 1.0,
  smoothing~ : Double = 0.0,
) -> RbfInterp raise @v.Refused {
  let n = points.length()
  if n == 0 || values.length() != n {
    raise @v.ShapeMismatch(want=[n], got=[values.length()])
  }
  let dim = points[0].length()
  let aug = n + dim + 1
  let mat = Array::makei(aug, fn(_) { Array::make(aug, 0.0) })
  let rhs = Array::make(aug, 0.0)
  for i = 0; i < n; i = i + 1 {
    rhs[i] = values[i]
    for j = 0; j < n; j = j + 1 {
      let mut d2 = 0.0
      for d = 0; d < dim; d = d + 1 {
        let diff = points[i][d] - points[j][d]
        d2 += diff * diff
      }
      let v = eval_rbf_kernel(kernel, d2.sqrt(), epsilon)
      mat[i][j] = if i == j { v + smoothing } else { v }
    }
    mat[i][n] = 1.0
    mat[n][i] = 1.0
    for d = 0; d < dim; d = d + 1 {
      mat[i][n + 1 + d] = points[i][d]
      mat[n + 1 + d][i] = points[i][d]
    }
  }
  let sol = solve_rbf(mat, rhs)
  let weights = Array::makei(n, fn(i) { sol[i] })
  let poly = Array::makei(dim + 1, fn(i) { sol[n + i] })
  { points: points.map(fn(p) { p.copy() }), weights, poly, kernel, epsilon, }
}

///|
pub fn RbfInterp::eval(self : RbfInterp, pt : ArrayView[Double]) -> Double {
  let n = self.points.length()
  let dim = self.points[0].length()
  let mut acc = self.poly[0]
  for d = 0; d < dim; d = d + 1 {
    acc += self.poly[1 + d] * pt[d]
  }
  for i = 0; i < n; i = i + 1 {
    let mut d2 = 0.0
    for d = 0; d < dim; d = d + 1 {
      let diff = pt[d] - self.points[i][d]
      d2 += diff * diff
    }
    acc += self.weights[i] *
      eval_rbf_kernel(self.kernel, d2.sqrt(), self.epsilon)
  }
  acc
}

///|
/// 1D Akima piecewise cubic interpolation (robust against outliers and overshoots).
pub fn akima(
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
  if n == 2 {
    return linear(xs, ys, x)
  }
  // Secant slopes extended by 2 virtual slopes on each side per Akima (1970).
  let m = Array::make(n + 3, 0.0)
  for i = 0; i < n - 1; i = i + 1 {
    m[i + 2] = (ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i])
  }
  m[1] = 2.0 * m[2] - m[3]
  m[0] = 2.0 * m[1] - m[2]
  m[n + 1] = 2.0 * m[n] - m[n - 1]
  m[n + 2] = 2.0 * m[n + 1] - m[n]
  let slopes = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let w1 = (m[i + 3] - m[i + 2]).abs()
    let w2 = (m[i + 1] - m[i]).abs()
    let denom = w1 + w2
    slopes[i] = if denom <= 1.0e-30 {
      0.5 * (m[i + 1] + m[i + 2])
    } else {
      (w1 * m[i + 1] + w2 * m[i + 2]) / denom
    }
  }
  let idx = find_interval(xs, x)
  let h = xs[idx + 1] - xs[idx]
  let dx = x - xs[idx]
  let d = ys[idx]
  let c = slopes[idx]
  let sec = m[idx + 2]
  let b = (3.0 * sec - 2.0 * slopes[idx] - slopes[idx + 1]) / h
  let a = (slopes[idx] + slopes[idx + 1] - 2.0 * sec) / (h * h)
  d + dx * (c + dx * (b + dx * a))
}
