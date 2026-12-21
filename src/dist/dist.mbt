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

///|
/// Chebyshev (L-infinity) distance `max_i |a_i - b_i|`.
pub fn chebyshev(a : ArrayView[Double], b : ArrayView[Double]) -> Double {
  let n = if a.length() < b.length() { a.length() } else { b.length() }
  let mut m = 0.0
  for i = 0; i < n; i = i + 1 {
    let d = (a[i] - b[i]).abs()
    if d > m {
      m = d
    }
  }
  m
}

///|
/// Mahalanobis distance `sqrt((a - b)^T inv_cov (a - b))`.
pub fn mahalanobis(
  a : ArrayView[Double],
  b : ArrayView[Double],
  inv_cov : Array[Array[Double]],
) -> Double {
  let n = inv_cov.length()
  let diff = Array::makei(n, fn(i) { a[i] - b[i] })
  let mut s = 0.0
  for i = 0; i < n; i = i + 1 {
    let mut row_s = 0.0
    for j = 0; j < n; j = j + 1 {
      row_s += inv_cov[i][j] * diff[j]
    }
    s += diff[i] * row_s
  }
  if s > 0.0 {
    s.sqrt()
  } else {
    0.0
  }
}

///|
/// Bit-level Hamming distance between packed byte vectors.
pub fn hamming_bits(a : ArrayView[Byte], b : ArrayView[Byte]) -> Int32 {
  let n = if a.length() < b.length() { a.length() } else { b.length() }
  let mut cnt = 0
  for i = 0; i < n; i = i + 1 {
    let mut x = a[i].to_int() ^ b[i].to_int()
    while x != 0 {
      x = x & (x - 1)
      cnt += 1
    }
  }
  cnt
}

///|
/// Cosine distance for integer-quantized (`i8`-range) vectors.
pub fn cos_i8(a : ArrayView[Int32], b : ArrayView[Int32]) -> Double {
  let n = if a.length() < b.length() { a.length() } else { b.length() }
  let mut ab = 0.0
  let mut aa = 0.0
  let mut bb = 0.0
  for i = 0; i < n; i = i + 1 {
    let ai = a[i].to_double()
    let bi = b[i].to_double()
    ab += ai * bi
    aa += ai * ai
    bb += bi * bi
  }
  let den = (aa * bb).sqrt()
  if den <= 1.0e-30 {
    1.0
  } else {
    1.0 - ab / den
  }
}

///|
/// Pairwise distance matrix over 2D `NDArray` inputs `[m, d]` and `[n, d]`.
pub fn cdist_ndarray(
  xs : @v.NDArray,
  ys : @v.NDArray,
  metric~ : (ArrayView[Double], ArrayView[Double]) -> Double = l2,
) -> @v.NDArray raise @v.Refused {
  if xs.ndim() != 2 || ys.ndim() != 2 {
    raise @v.ShapeMismatch(want=[2], got=xs.shape())
  }
  let xs_s = xs.shape()
  let ys_s = ys.shape()
  let m = xs_s[0]
  let d = xs_s[1]
  let n = ys_s[0]
  if ys_s[1] != d {
    raise @v.ShapeMismatch(want=[n, d], got=ys_s)
  }
  let x_vals = xs.to_doubles()
  let y_vals = ys.to_doubles()
  let out = Array::make(m * n, 0.0)
  for i = 0; i < m; i = i + 1 {
    let xi = x_vals[i * d:(i + 1) * d]
    for j = 0; j < n; j = j + 1 {
      let yj = y_vals[j * d:(j + 1) * d]
      out[i * n + j] = metric(xi, yj)
    }
  }
  @v.from_doubles(out, [m, n])
}
