// Distance and similarity kernels: L2, L1, Cosine, Dot, Hamming, Jaccard, cdist, pdist.

///|
pub fn dot(a : ArrayView[Double], b : ArrayView[Double]) -> Double {
  let n = if a.length() < b.length() { a.length() } else { b.length() }
  let mut s = 0.0
  for i = 0; i < n; i = i + 1 {
    s += a[i] * b[i]
  }
  s
}

///|
pub fn l2_sq(a : ArrayView[Double], b : ArrayView[Double]) -> Double {
  let n = if a.length() < b.length() { a.length() } else { b.length() }
  let mut s = 0.0
  for i = 0; i < n; i = i + 1 {
    let d = a[i] - b[i]
    s += d * d
  }
  s
}

///|
pub fn l2(a : ArrayView[Double], b : ArrayView[Double]) -> Double {
  l2_sq(a, b).sqrt()
}

///|
pub fn l1(a : ArrayView[Double], b : ArrayView[Double]) -> Double {
  let n = if a.length() < b.length() { a.length() } else { b.length() }
  let mut s = 0.0
  for i = 0; i < n; i = i + 1 {
    s += (a[i] - b[i]).abs()
  }
  s
}

///|
/// Cosine distance `1.0 - dot(a, b) / (||a|| * ||b||)`.
pub fn cos(a : ArrayView[Double], b : ArrayView[Double]) -> Double {
  let n = if a.length() < b.length() { a.length() } else { b.length() }
  let mut ab = 0.0
  let mut aa = 0.0
  let mut bb = 0.0
  for i = 0; i < n; i = i + 1 {
    ab += a[i] * b[i]
    aa += a[i] * a[i]
    bb += b[i] * b[i]
  }
  let den = (aa * bb).sqrt()
  if den <= 1.0e-30 {
    1.0
  } else {
    1.0 - ab / den
  }
}

///|
pub fn hamming(a : ArrayView[Int32], b : ArrayView[Int32]) -> Int32 {
  let n = if a.length() < b.length() { a.length() } else { b.length() }
  let mut cnt = 0
  for i = 0; i < n; i = i + 1 {
    if a[i] != b[i] {
      cnt += 1
    }
  }
  cnt
}

///|
pub fn jaccard(a : ArrayView[Bool], b : ArrayView[Bool]) -> Double {
  let n = if a.length() < b.length() { a.length() } else { b.length() }
  let mut inter = 0
  let mut union = 0
  for i = 0; i < n; i = i + 1 {
    if a[i] || b[i] {
      union += 1
      if a[i] && b[i] {
        inter += 1
      }
    }
  }
  if union == 0 {
    0.0
  } else {
    1.0 - inter.to_double() / union.to_double()
  }
}

///|
/// Pairwise distance matrix between `xs` and `ys` using `metric`.
pub fn cdist(
  xs : Array[Array[Double]],
  ys : Array[Array[Double]],
  metric~ : (ArrayView[Double], ArrayView[Double]) -> Double = l2,
) -> Array[Array[Double]] {
  Array::makei(xs.length(), fn(i) {
    Array::makei(ys.length(), fn(j) { metric(xs[i][:], ys[j][:]) })
  })
}

///|
/// Condensed upper-triangular pairwise distances for `xs`.
pub fn pdist(
  xs : Array[Array[Double]],
  metric~ : (ArrayView[Double], ArrayView[Double]) -> Double = l2,
) -> Array[Double] {
  let out : Array[Double] = []
  for i = 0; i < xs.length(); i = i + 1 {
    for j = i + 1; j < xs.length(); j = j + 1 {
      out.push(metric(xs[i][:], xs[j][:]))
    }
  }
  out
}
