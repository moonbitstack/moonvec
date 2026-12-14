// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Chebyshev polynomial approximant on `[a, b]` evaluated via Clenshaw recurrence.
pub struct Chebyshev {
  coeffs : Array[Double]
  a : Double
  b : Double
}

///|
pub fn Chebyshev::from_coeffs(
  coeffs : ArrayView[Double],
  a~ : Double = -1.0,
  b~ : Double = 1.0,
) -> Chebyshev raise @v.Refused {
  if a >= b {
    raise @v.Domain(message="Chebyshev interval requires a < b")
  }
  { coeffs: Array::makei(coeffs.length(), fn(i) { coeffs[i] }), a, b, }
}

///|
pub fn Chebyshev::coeffs(self : Chebyshev) -> Array[Double] {
  self.coeffs.copy()
}

///|
/// Returns `n` Chebyshev nodes of the first kind mapped to `[a, b]`.
pub fn Chebyshev::nodes(
  n : Int32,
  a~ : Double = -1.0,
  b~ : Double = 1.0,
) -> Array[Double] raise @v.Refused {
  if n <= 0 {
    raise @v.Domain(message="Chebyshev node count must be positive")
  }
  if a >= b {
    raise @v.Domain(message="Chebyshev interval requires a < b")
  }
  let pi = 3.141592653589793
  let mid = 0.5 * (a + b)
  let half = 0.5 * (b - a)
  Array::makei(n, fn(k) {
    let theta = pi * (k.to_double() + 0.5) / n.to_double()
    mid + half * @math.cos(theta)
  })
}

///|
/// Fits a degree `n - 1` Chebyshev expansion to `f` over `[a, b]` at `Chebyshev::nodes(n)`.
pub fn Chebyshev::fit(
  f : (Double) -> Double,
  n : Int32,
  a~ : Double = -1.0,
  b~ : Double = 1.0,
) -> Chebyshev raise @v.Refused {
  let xs = Chebyshev::nodes(n, a~, b~)
  let ys = xs.map(f)
  let pi = 3.141592653589793
  let coeffs = Array::make(n, 0.0)
  for j = 0; j < n; j = j + 1 {
    let mut sum = 0.0
    for k = 0; k < n; k = k + 1 {
      let theta = pi * (k.to_double() + 0.5) / n.to_double()
      sum += ys[k] * @math.cos(j.to_double() * theta)
    }
    let scale = if j == 0 { 1.0 / n.to_double() } else { 2.0 / n.to_double() }
    coeffs[j] = sum * scale
  }
  { coeffs, a, b, }
}

///|
/// Evaluates the Chebyshev expansion at `x` via Clenshaw's algorithm.
pub fn Chebyshev::eval(self : Chebyshev, x : Double) -> Double {
  let n = self.coeffs.length()
  if n == 0 {
    return 0.0
  }
  let u = (2.0 * x - (self.a + self.b)) / (self.b - self.a)
  let mut b_kp1 = 0.0
  let mut b_kp2 = 0.0
  let mut k = n - 1
  while k >= 1 {
    let b_k = 2.0 * u * b_kp1 - b_kp2 + self.coeffs[k]
    b_kp2 = b_kp1
    b_kp1 = b_k
    k -= 1
  }
  u * b_kp1 - b_kp2 + self.coeffs[0]
}

///|
/// Returns the first derivative Chebyshev expansion on `[a, b]`.
pub fn Chebyshev::derivative(self : Chebyshev) -> Chebyshev {
  let n = self.coeffs.length()
  if n <= 1 {
    return { coeffs: [0.0], a: self.a, b: self.b, }
  }
  let d = Array::make(n - 1, 0.0)
  let scale = 2.0 / (self.b - self.a)
  if n - 2 >= 0 {
    d[n - 2] = (n - 1).to_double() * self.coeffs[n - 1] * scale
  }
  let mut k = n - 3
  while k >= 0 {
    let next = if k + 2 < n - 1 { d[k + 2] } else { 0.0 }
    let term = 2.0 * (k + 1).to_double() * self.coeffs[k + 1] * scale + next
    d[k] = if k == 0 { 0.5 * term } else { term }
    k -= 1
  }
  { coeffs: d, a: self.a, b: self.b, }
}
