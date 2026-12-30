// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Randomized truncated SVD (Halko, Martinsson & Tropp, SIAM Review 2011).
///
/// Uses an explicit deterministic `seed` via `@moonrand` Gaussian projections and `n_iter` power
/// iterations to compute rank-`k` factors `(u, s, vt)` in `O(m n (k + oversample))`.
pub fn rsvd(
  a : @v.NDArray,
  k~ : Int32,
  oversample~ : Int32 = 8,
  n_iter~ : Int32 = 2,
  seed~ : BytesView = b"moonvec-rsvd-v1\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"[:],
) -> (@v.NDArray, @v.NDArray, @v.NDArray) raise @v.Refused {
  let (vals, m, n) = as_matrix(a)
  let min_mn = if m < n { m } else { n }
  if k <= 0 || k > min_mn {
    raise @v.Domain(message="rsvd rank k must satisfy 1 <= k <= min(m, n)")
  }
  let l = if k + oversample < min_mn { k + oversample } else { min_mn }
  let rng = @moonrand.seeded(seed)
  let omega = Array::makei(n * l, fn(_) { @moonrand.gauss(rng) })
  let mut y = mat_mul_arr(vals, omega, m, n, l)
  let (q0, _) = qr(matrix(y, m, l, @v.F64))
  let mut q = q0.to_doubles()
  let at = mat_transpose_arr(vals, m, n)
  for _ in 0..<n_iter {
    let z = mat_mul_arr(at, q, n, m, l)
    let (qz, _) = qr(matrix(z, n, l, @v.F64))
    y = mat_mul_arr(vals, qz.to_doubles(), m, n, l)
    let (qy, _) = qr(matrix(y, m, l, @v.F64))
    q = qy.to_doubles()
  }
  let qt = mat_transpose_arr(q, m, l)
  let b = mat_mul_arr(qt, vals, l, m, n)
  let (ub, s_full, vt_full) = svd(matrix(b, l, n, @v.F64))
  let u_full = mat_mul_arr(q, ub.to_doubles(), m, l, l)
  let u_k = Array::make(m * k, 0.0)
  for r in 0..<m {
    for c in 0..<k {
      u_k[r * k + c] = u_full[r * l + c]
    }
  }
  let s_vals = s_full.to_doubles()
  let s_k = Array::makei(k, fn(i) { s_vals[i] })
  let vt_vals = vt_full.to_doubles()
  let vt_k = Array::make(k * n, 0.0)
  for r in 0..<k {
    for c in 0..<n {
      vt_k[r * n + c] = vt_vals[r * n + c]
    }
  }
  let dt = real_dtype(a)
  (matrix(u_k, m, k, dt), vector(s_k, dt), matrix(vt_k, k, n, dt))
}

///|
/// Randomized PCA returning `(components, singular_values, mean)` centered along rows.
pub fn rpca(
  x : @v.NDArray,
  n_components~ : Int32,
  n_iter~ : Int32 = 2,
  seed~ : BytesView = b"moonvec-rpca-v1\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"[:],
) -> (@v.NDArray, @v.NDArray, @v.NDArray) raise @v.Refused {
  let (vals, m, n) = as_matrix(x)
  let mean = Array::make(n, 0.0)
  for i in 0..<m {
    for j in 0..<n {
      mean[j] += vals[i * n + j]
    }
  }
  let inv_m = if m > 0 { 1.0 / m.to_double() } else { 0.0 }
  for j in 0..<n {
    mean[j] = mean[j] * inv_m
  }
  let centered = Array::makei(m * n, fn(idx) { vals[idx] - mean[idx % n] })
  let (_, s, vt) = rsvd(
    matrix(centered, m, n, @v.F64),
    k=n_components,
    n_iter~,
    seed~,
  )
  (vt, s, vector(mean, real_dtype(x)))
}

///|
/// Column interpolative decomposition `A ≈ A[:, idx[:k]] @ proj`.
///
/// Returns `(col_indices, proj)` using column-pivoted QR (`qr_pivoted`).
pub fn interpolative_decomp(
  a : @v.NDArray,
  k~ : Int32,
) -> (Array[Int32], @v.NDArray) raise @v.Refused {
  let (_, m, n) = as_matrix(a)
  let r_max = if m < n { m } else { n }
  if k <= 0 || k > r_max {
    raise @v.Domain(
      message="interpolative_decomp rank k must satisfy 1 <= k <= min(m, n)",
    )
  }
  let (_, r, perm) = qr_pivoted(a)
  let r_vals = r.to_doubles()
  let r11 = Array::make(k * k, 0.0)
  let r12 = Array::make(k * (n - k), 0.0)
  for i in 0..<k {
    for j in 0..<k {
      r11[i * k + j] = r_vals[i * n + j]
    }
    for j in k..<n {
      r12[i * (n - k) + (j - k)] = r_vals[i * n + j]
    }
  }
  let proj = Array::make(k * n, 0.0)
  for i in 0..<k {
    proj[i * n + perm[i]] = 1.0
  }
  if n > k {
    let t = solve(matrix(r11, k, k, @v.F64), matrix(r12, k, n - k, @v.F64)).to_doubles()
    for i in 0..<k {
      for j in 0..<(n - k) {
        proj[i * n + perm[k + j]] = t[i * (n - k) + j]
      }
    }
  }
  let idx = Array::makei(k, fn(i) { perm[i] })
  (idx, matrix(proj, k, n, real_dtype(a)))
}

///|
/// Variance-reduced implicit trace estimator `Hutch++` (Meyer et al., SOSA 2021).
///
/// Estimates `tr(A)` using `n_probes` matrix-vector products with explicit `@moonrand` seed.
pub fn hutchpp_trace(
  matvec : (ArrayView[Double]) -> Array[Double],
  n~ : Int32,
  n_probes~ : Int32 = 36,
  seed~ : BytesView = b"moonvec-hpp--v1\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"[:],
) -> Double raise @v.Refused {
  if n <= 0 {
    return 0.0
  }
  let m = if n_probes / 3 < n {
    if n_probes / 3 > 0 {
      n_probes / 3
    } else {
      1
    }
  } else {
    n
  }
  let rng = @moonrand.seeded(seed)
  let s_cols : Array[Array[Double]] = []
  for _ in 0..<m {
    s_cols.push(
      Array::makei(n, fn(_) {
        if @moonrand.bernoulli(rng) {
          1.0
        } else {
          -1.0
        }
      }),
    )
  }
  let y_flat = Array::make(n * m, 0.0)
  for c in 0..<m {
    let yc = matvec(s_cols[c][:])
    for r in 0..<n {
      y_flat[r * m + c] = yc[r]
    }
  }
  let (q_nd, _) = qr(matrix(y_flat, n, m, @v.F64))
  let q = q_nd.to_doubles()
  let mut low_rank_trace = 0.0
  for c in 0..<m {
    let qc = Array::makei(n, fn(r) { q[r * m + c] })
    let aqc = matvec(qc[:])
    for r in 0..<n {
      low_rank_trace += qc[r] * aqc[r]
    }
  }
  if m >= n {
    return low_rank_trace
  }
  let mut rem_sum = 0.0
  for _ in 0..<m {
    let g = Array::makei(n, fn(_) {
      if @moonrand.bernoulli(rng) {
        1.0
      } else {
        -1.0
      }
    })
    // Project g -> (I - Q Q^T) g
    let proj = Array::make(m, 0.0)
    for c in 0..<m {
      let mut dot = 0.0
      for r in 0..<n {
        dot += q[r * m + c] * g[r]
      }
      proj[c] = dot
    }
    let gp = g.copy()
    for r in 0..<n {
      let mut sub = 0.0
      for c in 0..<m {
        sub += q[r * m + c] * proj[c]
      }
      gp[r] = gp[r] - sub
    }
    let agp = matvec(gp[:])
    for r in 0..<n {
      rem_sum += gp[r] * agp[r]
    }
  }
  low_rank_trace + rem_sum / m.to_double()
}
