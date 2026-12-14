// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Arbitrary-degree B-spline curve with Cox-de Boor evaluation and analytic derivatives.
pub struct BSpline {
  knots : Array[Double]
  coeffs : Array[Double]
  degree : Int32
}

///|
pub fn BSpline::new(
  knots : ArrayView[Double],
  coeffs : ArrayView[Double],
  degree : Int32,
) -> BSpline raise @v.Refused {
  if degree < 0 {
    raise @v.Domain(message="B-spline degree must be non-negative")
  }
  let n_c = coeffs.length()
  let n_k = knots.length()
  if n_c <= degree || n_k != n_c + degree + 1 {
    raise @v.ShapeMismatch(want=[n_c + degree + 1], got=[n_k])
  }
  for i = 1; i < n_k; i = i + 1 {
    if knots[i] < knots[i - 1] {
      raise @v.Domain(message="B-spline knots must be non-decreasing")
    }
  }
  {
    knots: Array::makei(n_k, fn(i) { knots[i] }),
    coeffs: Array::makei(n_c, fn(i) { coeffs[i] }),
    degree,
  }
}

///|
pub fn BSpline::degree(self : BSpline) -> Int32 {
  self.degree
}

///|
pub fn BSpline::knots(self : BSpline) -> Array[Double] {
  self.knots.copy()
}

///|
pub fn BSpline::coeffs(self : BSpline) -> Array[Double] {
  self.coeffs.copy()
}

///|
/// Evaluates the i-th B-spline basis function of `degree` over `knots` at `x` via Cox-de Boor.
pub fn BSpline::basis(
  knots : ArrayView[Double],
  degree : Int32,
  i : Int32,
  x : Double,
) -> Double {
  let n_k = knots.length()
  if i < 0 || i + degree + 1 >= n_k {
    return 0.0
  }
  if degree == 0 {
    let left = knots[i]
    let right = knots[i + 1]
    if (x >= left && x < right) || (x == right && right == knots[n_k - 1]) {
      return 1.0
    }
    return 0.0
  }
  let b = Array::make(degree + 1, 0.0)
  for j = 0; j <= degree; j = j + 1 {
    b[j] = BSpline::basis(knots, 0, i + j, x)
  }
  for k = 1; k <= degree; k = k + 1 {
    for j = 0; j <= degree - k; j = j + 1 {
      let idx = i + j
      let d1 = knots[idx + k] - knots[idx]
      let d2 = knots[idx + k + 1] - knots[idx + 1]
      let t1 = if d1 > 0.0 { (x - knots[idx]) / d1 * b[j] } else { 0.0 }
      let t2 = if d2 > 0.0 {
        (knots[idx + k + 1] - x) / d2 * b[j + 1]
      } else {
        0.0
      }
      b[j] = t1 + t2
    }
  }
  b[0]
}

///|
/// Evaluates the B-spline at `x` using de Boor's algorithm.
pub fn BSpline::eval(self : BSpline, x : Double) -> Double {
  let k = self.degree
  let n = self.coeffs.length()
  let t_min = self.knots[k]
  let t_max = self.knots[n]
  let x_clamped = if x < t_min { t_min } else if x > t_max { t_max } else { x }
  let mut span = k
  if x_clamped >= t_max {
    span = n - 1
    while span > k && self.knots[span] == t_max {
      span -= 1
    }
  } else {
    for i = k; i < n; i = i + 1 {
      if x_clamped >= self.knots[i] && x_clamped < self.knots[i + 1] {
        span = i
        break
      }
    }
  }
  let d = Array::makei(k + 1, fn(j) { self.coeffs[span - k + j] })
  for r = 1; r <= k; r = r + 1 {
    let mut j = k
    while j >= r {
      let idx = span - k + j
      let denom = self.knots[idx + 1 + k - r] - self.knots[idx]
      let alpha = if denom > 0.0 {
        (x_clamped - self.knots[idx]) / denom
      } else {
        0.0
      }
      d[j] = (1.0 - alpha) * d[j - 1] + alpha * d[j]
      j -= 1
    }
  }
  d[k]
}

///|
/// Returns the `order`-th derivative B-spline (`order >= 0`).
pub fn BSpline::derivative(
  self : BSpline,
  order~ : Int32 = 1,
) -> BSpline raise @v.Refused {
  if order < 0 {
    raise @v.Domain(message="derivative order must be non-negative")
  }
  let mut cur = self
  for _step = 0; _step < order; _step = _step + 1 {
    if cur.degree == 0 {
      return BSpline::new([0.0, 1.0][:], [0.0][:], 0)
    }
    let k = cur.degree
    let n = cur.coeffs.length()
    let new_coeffs = Array::make(n - 1, 0.0)
    for i = 0; i < n - 1; i = i + 1 {
      let denom = cur.knots[i + k + 1] - cur.knots[i + 1]
      new_coeffs[i] = if denom > 0.0 {
        k.to_double() * (cur.coeffs[i + 1] - cur.coeffs[i]) / denom
      } else {
        0.0
      }
    }
    let new_knots : Array[Double] = []
    for i = 1; i < cur.knots.length() - 1; i = i + 1 {
      new_knots.push(cur.knots[i])
    }
    cur = BSpline::new(new_knots[:], new_coeffs[:], k - 1)
  }
  cur
}

///|
/// Evaluates the `order`-th derivative at `x`.
pub fn BSpline::eval_deriv(
  self : BSpline,
  x : Double,
  order~ : Int32 = 1,
) -> Double raise @v.Refused {
  self.derivative(order~).eval(x)
}

///|
/// Fits an interpolating clamped B-spline of `degree` through `(xs, ys)`.
pub fn BSpline::interpolate(
  xs : ArrayView[Double],
  ys : ArrayView[Double],
  degree~ : Int32 = 3,
) -> BSpline raise @v.Refused {
  let n = xs.length()
  if n != ys.length() || n <= degree {
    raise @v.ShapeMismatch(want=[n], got=[ys.length()])
  }
  // Clamped uniform-averaged knot vector (not-a-knot style interior averaging).
  let m = n + degree + 1
  let knots = Array::make(m, 0.0)
  for i = 0; i <= degree; i = i + 1 {
    knots[i] = xs[0]
    knots[m - 1 - i] = xs[n - 1]
  }
  for j = 1; j < n - degree; j = j + 1 {
    let mut sum = 0.0
    for i = j; i < j + degree; i = i + 1 {
      sum += xs[i]
    }
    knots[j + degree] = sum / degree.to_double()
  }
  let mat = Array::make(n * n, 0.0)
  for row = 0; row < n; row = row + 1 {
    for col = 0; col < n; col = col + 1 {
      mat[row * n + col] = BSpline::basis(knots[:], degree, col, xs[row])
    }
  }
  // Solve linear collocation system via Gaussian elimination with partial pivoting.
  let c = solve_dense(mat, Array::makei(n, fn(i) { ys[i] }), n)
  BSpline::new(knots[:], c[:], degree)
}

///|
fn solve_dense(
  a : Array[Double],
  b : Array[Double],
  n : Int32,
) -> Array[Double] raise @v.Refused {
  let m = a.copy()
  let rhs = b.copy()
  for k = 0; k < n; k = k + 1 {
    let mut piv = k
    let mut best = m[k * n + k].abs()
    for r = k + 1; r < n; r = r + 1 {
      let v = m[r * n + k].abs()
      if v > best {
        best = v
        piv = r
      }
    }
    if best == 0.0 {
      raise @v.NotSolvable(message="singular B-spline collocation matrix")
    }
    if piv != k {
      for c = 0; c < n; c = c + 1 {
        let t = m[k * n + c]
        m[k * n + c] = m[piv * n + c]
        m[piv * n + c] = t
      }
      let tr = rhs[k]
      rhs[k] = rhs[piv]
      rhs[piv] = tr
    }
    let diag = m[k * n + k]
    for r = k + 1; r < n; r = r + 1 {
      let f = m[r * n + k] / diag
      for c = k; c < n; c = c + 1 {
        m[r * n + c] -= f * m[k * n + c]
      }
      rhs[r] -= f * rhs[k]
    }
  }
  let x = Array::make(n, 0.0)
  let mut r = n - 1
  while r >= 0 {
    let mut s = rhs[r]
    for c = r + 1; c < n; c = c + 1 {
      s -= m[r * n + c] * x[c]
    }
    x[r] = s / m[r * n + r]
    r -= 1
  }
  x
}
