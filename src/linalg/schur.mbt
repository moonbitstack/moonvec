// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn mat_mul_arr(
  a : Array[Double],
  b : Array[Double],
  m : Int32,
  k : Int32,
  n : Int32,
) -> Array[Double] {
  let out = Array::make(m * n, 0.0)
  for i in 0..<m {
    for p in 0..<k {
      let aip = a[i * k + p]
      if aip != 0.0 {
        for j in 0..<n {
          out[i * n + j] += aip * b[p * n + j]
        }
      }
    }
  }
  out
}

///|
fn mat_transpose_arr(a : Array[Double], m : Int32, n : Int32) -> Array[Double] {
  let out = Array::make(n * m, 0.0)
  for i in 0..<m {
    for j in 0..<n {
      out[j * m + i] = a[i * n + j]
    }
  }
  out
}

///|
fn eye_arr(n : Int32) -> Array[Double] {
  let out = Array::make(n * n, 0.0)
  for i in 0..<n {
    out[i * n + i] = 1.0
  }
  out
}

///|
fn givens(a : Double, b : Double) -> (Double, Double) {
  if b == 0.0 {
    return (1.0, 0.0)
  }
  if a == 0.0 {
    return (0.0, if b >= 0.0 { 1.0 } else { -1.0 })
  }
  let r = (a * a + b * b).sqrt()
  (a / r, b / r)
}

///|
fn apply_row_givens(
  m : Array[Double],
  n : Int32,
  i : Int32,
  j : Int32,
  c : Double,
  s : Double,
  start_col : Int32,
) -> Unit {
  for k in start_col..<n {
    let t1 = m[i * n + k]
    let t2 = m[j * n + k]
    m[i * n + k] = c * t1 + s * t2
    m[j * n + k] = -s * t1 + c * t2
  }
}

///|
fn apply_col_givens(
  m : Array[Double],
  n : Int32,
  i : Int32,
  j : Int32,
  c : Double,
  s : Double,
  end_row : Int32,
) -> Unit {
  for k in 0..<end_row {
    let t1 = m[k * n + i]
    let t2 = m[k * n + j]
    m[k * n + i] = c * t1 + s * t2
    m[k * n + j] = -s * t1 + c * t2
  }
}

///|
fn hessenberg_reduce(
  a : Array[Double],
  n : Int32,
) -> (Array[Double], Array[Double]) {
  let h = a.copy()
  let z = eye_arr(n)
  for k in 0..<(n - 2) {
    let mut norm_sq = 0.0
    for i in (k + 1)..<n {
      let val = h[i * n + k]
      norm_sq += val * val
    }
    let norm = norm_sq.sqrt()
    if norm == 0.0 {
      continue
    }
    let x0 = h[(k + 1) * n + k]
    let alpha = if x0 >= 0.0 { -norm } else { norm }
    let v_len = n - k - 1
    let v = Array::make(v_len, 0.0)
    v[0] = x0 - alpha
    for i in 1..<v_len {
      v[i] = h[(k + 1 + i) * n + k]
    }
    let mut vnorm_sq = 0.0
    for val in v {
      vnorm_sq += val * val
    }
    if vnorm_sq == 0.0 {
      continue
    }
    let beta = 2.0 / vnorm_sq
    for j in k..<n {
      let mut dot = 0.0
      for i in 0..<v_len {
        dot += v[i] * h[(k + 1 + i) * n + j]
      }
      let s = beta * dot
      for i in 0..<v_len {
        h[(k + 1 + i) * n + j] -= s * v[i]
      }
    }
    for i in 0..<n {
      let mut dot = 0.0
      for j in 0..<v_len {
        dot += h[i * n + (k + 1 + j)] * v[j]
      }
      let s = beta * dot
      for j in 0..<v_len {
        h[i * n + (k + 1 + j)] -= s * v[j]
      }
    }
    for i in 0..<n {
      let mut dot = 0.0
      for j in 0..<v_len {
        dot += z[i * n + (k + 1 + j)] * v[j]
      }
      let s = beta * dot
      for j in 0..<v_len {
        z[i * n + (k + 1 + j)] -= s * v[j]
      }
    }
    h[(k + 1) * n + k] = alpha
    for i in (k + 2)..<n {
      h[i * n + k] = 0.0
    }
  }
  (h, z)
}

///|
fn house_vec(xs : Array[Double]) -> (Array[Double], Double) {
  let m = xs.length()
  let mut norm_sq = 0.0
  for x in xs {
    norm_sq += x * x
  }
  let norm = norm_sq.sqrt()
  if norm == 0.0 {
    return (Array::make(m, 0.0), 0.0)
  }
  let v = xs.copy()
  v[0] += if xs[0] >= 0.0 { norm } else { -norm }
  let mut vsq = 0.0
  for val in v {
    vsq += val * val
  }
  if vsq == 0.0 {
    (Array::make(m, 0.0), 0.0)
  } else {
    (v, 2.0 / vsq)
  }
}

///|
fn francis_step(
  h : Array[Double],
  z : Array[Double],
  n : Int32,
  p : Int32,
  q : Int32,
  s : Double,
  t : Double,
) -> Unit {
  let h00 = h[p * n + p]
  let h01 = h[p * n + p + 1]
  let h10 = h[(p + 1) * n + p]
  let h11 = h[(p + 1) * n + p + 1]
  let h21 = h[(p + 2) * n + p + 1]
  let mut x = h00 * h00 + h01 * h10 - s * h00 + t
  let mut y = h10 * (h00 + h11 - s)
  let mut w = h10 * h21
  for k in p..<q {
    let r_len = if k + 2 <= q { 3 } else { 2 }
    let xs = if r_len == 3 { [x, y, w] } else { [x, y] }
    let (v, beta) = house_vec(xs)
    if beta != 0.0 {
      let col_start = if k > p { k - 1 } else { p }
      for j in col_start..<n {
        let mut dot = 0.0
        for i in 0..<r_len {
          dot += v[i] * h[(k + i) * n + j]
        }
        let sc = beta * dot
        for i in 0..<r_len {
          h[(k + i) * n + j] -= sc * v[i]
        }
      }
      let row_end = if k + r_len < n { k + r_len + 1 } else { n }
      for i in 0..<row_end {
        let mut dot = 0.0
        for j in 0..<r_len {
          dot += h[i * n + (k + j)] * v[j]
        }
        let sc = beta * dot
        for j in 0..<r_len {
          h[i * n + (k + j)] -= sc * v[j]
        }
      }
      for i in 0..<n {
        let mut dot = 0.0
        for j in 0..<r_len {
          dot += z[i * n + (k + j)] * v[j]
        }
        let sc = beta * dot
        for j in 0..<r_len {
          z[i * n + (k + j)] -= sc * v[j]
        }
      }
    }
    if k + 1 < q {
      x = h[(k + 1) * n + k]
      y = h[(k + 2) * n + k]
      w = if k + 3 <= q { h[(k + 3) * n + k] } else { 0.0 }
    }
  }
  for i in (p + 2)..<=q {
    for j in p..<(i - 1) {
      h[i * n + j] = 0.0
    }
  }
}

///|
fn standardize_schur_block(
  h : Array[Double],
  z : Array[Double],
  n : Int32,
  p : Int32,
) -> Unit {
  let a = h[p * n + p]
  let b = h[p * n + p + 1]
  let c = h[(p + 1) * n + p]
  let d = h[(p + 1) * n + p + 1]
  let tr = 0.5 * (a + d)
  let half_diff = 0.5 * (a - d)
  let disc = half_diff * half_diff + b * c
  if disc < 0.0 {
    return
  }
  let sq = disc.sqrt()
  let lam = if half_diff >= 0.0 { tr + sq } else { tr - sq }
  let (u0, u1) = if (lam - d).abs() + c.abs() >= b.abs() + (lam - a).abs() {
    (lam - d, c)
  } else {
    (b, lam - a)
  }
  let (cg, sg) = givens(u0, u1)
  apply_row_givens(h, n, p, p + 1, cg, sg, p)
  apply_col_givens(h, n, p, p + 1, cg, sg, p + 2)
  apply_col_givens(z, n, p, p + 1, cg, sg, n)
  h[(p + 1) * n + p] = 0.0
}

///|
fn compute_schur_raw(
  a : Array[Double],
  n : Int32,
) -> (Array[Double], Array[Double]) {
  if n <= 1 {
    return (a.copy(), eye_arr(n))
  }
  let (h, z) = hessenberg_reduce(a, n)
  let eps = 2.220446049250313e-16
  let mut q = n - 1
  let mut iter = 0
  let max_iter = 60 * n + 100
  while q > 0 && iter < max_iter {
    for i in 1..<=q {
      let s = h[(i - 1) * n + (i - 1)].abs() + h[i * n + i].abs()
      let ref_s = if s > 0.0 { s } else { 1.0 }
      if h[i * n + (i - 1)].abs() <= eps * ref_s {
        h[i * n + (i - 1)] = 0.0
      }
    }
    if h[q * n + (q - 1)] == 0.0 {
      q -= 1
      iter = 0
      continue
    }
    if q == 1 {
      standardize_schur_block(h, z, n, 0)
      break
    }
    if h[(q - 1) * n + (q - 2)] == 0.0 {
      standardize_schur_block(h, z, n, q - 1)
      q -= 2
      iter = 0
      continue
    }
    let mut p = q - 1
    while p > 0 && h[p * n + (p - 1)] != 0.0 {
      p -= 1
    }
    iter += 1
    let (s, t) = if iter % 15 == 0 {
      let w = h[q * n + (q - 1)].abs() + h[(q - 1) * n + (q - 2)].abs()
      let d = 0.75 * w + h[q * n + q]
      (2.0 * d, d * d + 0.4375 * w * w)
    } else {
      let a11 = h[(q - 1) * n + (q - 1)]
      let a12 = h[(q - 1) * n + q]
      let a21 = h[q * n + (q - 1)]
      let a22 = h[q * n + q]
      (a11 + a22, a11 * a22 - a12 * a21)
    }
    francis_step(h, z, n, p, q, s, t)
  }
  (h, z)
}

///|
/// Real Schur decomposition `A = Z T Z^T`. Returns `(T, Z)`.
pub fn schur(a : @v.NDArray) -> (@v.NDArray, @v.NDArray) raise @v.Refused {
  let (vals, n, cols) = as_matrix(a)
  if n != cols {
    raise @v.NotSolvable(message="schur needs a square matrix")
  }
  let (t, z) = compute_schur_raw(vals, n)
  let dt = real_dtype(a)
  (matrix(t, n, n, dt), matrix(z, n, n, dt))
}

///|
fn schur_blocks(t : Array[Double], n : Int32) -> Array[(Int32, Int32)] {
  let blocks : Array[(Int32, Int32)] = []
  let mut i = 0
  while i < n {
    if i + 1 < n && t[(i + 1) * n + i].abs() > 0.0 {
      blocks.push((i, 2))
      i += 2
    } else {
      blocks.push((i, 1))
      i += 1
    }
  }
  blocks
}
