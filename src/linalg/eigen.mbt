// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0
// Dense real Schur (`schur`), general eigendecomposition (`eig`), generalized
// real Schur (`qz`), Sylvester (`solve_sylvester`), and Lyapunov (`solve_lyapunov`).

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
/// Applies row Givens rotation G = [[c, s], [-s, c]] to rows (i, j) for cols >= start_col.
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
/// Applies column Givens rotation G^T = [[c, -s], [s, c]] to cols (i, j) for rows < end_row.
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
/// Reduces square matrix `a` to upper Hessenberg `h` with orthogonal `z` such that `a = z h z^T`.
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
    // Left multiply: H = P H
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
    // Right multiply: H = H P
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
    // Accumulate Z = Z P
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
/// Householder reflector of length 2 or 3 zeroing all entries after index 0.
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
/// Francis implicit double-shift QR step on submatrix `[p..=q]` of Hessenberg `h`.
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
  // Clean sub-subdiagonals introduced during bulge chase.
  for i in (p + 2)..<=q {
    for j in p..<(i - 1) {
      h[i * n + j] = 0.0
    }
  }
}

///|
/// Reduces any 2x2 diagonal block with real eigenvalues into upper-triangular form.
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
  // Real eigenvalues: apply orthogonal similarity rotation to zero h[p+1, p].
  let sq = disc.sqrt()
  let lam = if half_diff >= 0.0 { tr + sq } else { tr - sq }
  let (cs, sn) = givens(a - lam, c)
  // Actually eigenvector of [[a,b],[c,d]] for eigenvalue `lam` is [lam-d, c] or [b, lam-a].
  let (u0, u1) = if (lam - d).abs() + c.abs() >= b.abs() + (lam - a).abs() {
    (lam - d, c)
  } else {
    (b, lam - a)
  }
  let _ = (cs, sn)
  let (cg, sg) = givens(u0, u1)
  // Rotate rows (p, p+1) by [[cg, sg], [-sg, cg]] and cols (p, p+1) by its transpose.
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
    // Deflate tiny subdiagonals.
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
    // Find start `p` of active unreduced Hessenberg block.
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
/// Real Schur decomposition `A = Z T Z^T`. Returns `(T, Z)` matching `scipy.linalg.schur`.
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
/// Solves small dense linear system `m * x = rhs` by partial-pivoting LU.
fn lu_solve_small(
  m : Array[Double],
  rhs : Array[Double],
  k : Int32,
) -> Array[Double] raise @v.Refused {
  let (lu, swaps, singular) = lu_factor(m, k)
  if singular {
    raise @v.NotSolvable(message="Sylvester/Lyapunov system is singular")
  }
  let w = rhs.copy()
  apply_swaps(w, swaps, k, 1)
  for r in 1..<k {
    let mut s = w[r]
    for c in 0..<r {
      s -= lu[r * k + c] * w[c]
    }
    w[r] = s
  }
  let mut r = k - 1
  while r >= 0 {
    let mut s = w[r]
    for c in (r + 1)..<k {
      s -= lu[r * k + c] * w[c]
    }
    w[r] = s / lu[r * k + r]
    r -= 1
  }
  w
}

///|
/// Partition quasi-upper-triangular matrix `t` into 1x1 and 2x2 diagonal blocks.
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

///|
/// Solves the continuous Sylvester equation `A X + X B = Q` via Bartels-Stewart.
pub fn solve_sylvester(
  a : @v.NDArray,
  b : @v.NDArray,
  q : @v.NDArray,
) -> @v.NDArray raise @v.Refused {
  let (a_vals, m, m2) = as_matrix(a)
  let (b_vals, n, n2) = as_matrix(b)
  let (q_vals, qm, qn) = as_matrix(q)
  if m != m2 || n != n2 || qm != m || qn != n {
    raise @v.ShapeMismatch(want=[m, n], got=[qm, qn])
  }
  let (r, u) = compute_schur_raw(a_vals, m)
  let (s, v) = compute_schur_raw(b_vals, n)
  let ut = mat_transpose_arr(u, m, m)
  let f = mat_mul_arr(mat_mul_arr(ut, q_vals, m, m, n), v, m, n, n)
  let y = Array::make(m * n, 0.0)
  let r_blocks = schur_blocks(r, m)
  let s_blocks = schur_blocks(s, n)
  // Solve R Y + Y S = F: loop j_blk forward, i_blk backward.
  for jb in 0..<s_blocks.length() {
    let (j0, js) = s_blocks[jb]
    let mut ib = r_blocks.length() - 1
    while ib >= 0 {
      let (i0, isz) = r_blocks[ib]
      let dim = isz * js
      let rhs = Array::make(dim, 0.0)
      for ii in 0..<isz {
        for jj in 0..<js {
          let mut val = f[(i0 + ii) * n + (j0 + jj)]
          for p in (i0 + isz)..<m {
            val -= r[(i0 + ii) * m + p] * y[p * n + (j0 + jj)]
          }
          for p in 0..<j0 {
            val -= y[(i0 + ii) * n + p] * s[p * n + (j0 + jj)]
          }
          rhs[ii * js + jj] = val
        }
      }
      // Build small Kronecker system (I_js x R_block + S_block^T x I_isz)
      // Indexing vec(Y_blk) in row-major: idx(ii, jj) = ii * js + jj.
      let mat = Array::make(dim * dim, 0.0)
      for ii in 0..<isz {
        for jj in 0..<js {
          let row = ii * js + jj
          for p in 0..<isz {
            mat[row * dim + (p * js + jj)] += r[(i0 + ii) * m + (i0 + p)]
          }
          for p in 0..<js {
            mat[row * dim + (ii * js + p)] += s[(j0 + p) * n + (j0 + jj)]
          }
        }
      }
      let sol = lu_solve_small(mat, rhs, dim)
      for ii in 0..<isz {
        for jj in 0..<js {
          y[(i0 + ii) * n + (j0 + jj)] = sol[ii * js + jj]
        }
      }
      ib -= 1
    }
  }
  let vt = mat_transpose_arr(v, n, n)
  let x = mat_mul_arr(mat_mul_arr(u, y, m, m, n), vt, m, n, n)
  matrix(x, m, n, real_dtype(a))
}

///|
/// Solves the continuous Lyapunov equation `A X + X A^T = Q` (`discrete = false`)
/// or the discrete Lyapunov equation `A X A^T - X + Q = 0` (`discrete = true`).
pub fn solve_lyapunov(
  a : @v.NDArray,
  q : @v.NDArray,
  discrete~ : Bool = false,
) -> @v.NDArray raise @v.Refused {
  if !discrete {
    return solve_sylvester(a, @v.transpose(a), q)
  }
  let (a_vals, n, n2) = as_matrix(a)
  let (q_vals, qm, qn) = as_matrix(q)
  if n != n2 || qm != n || qn != n {
    raise @v.ShapeMismatch(want=[n, n], got=[qm, qn])
  }
  let (r, u) = compute_schur_raw(a_vals, n)
  let ut = mat_transpose_arr(u, n, n)
  let f = mat_mul_arr(mat_mul_arr(ut, q_vals, n, n, n), u, n, n, n)
  // Solve Y - R Y R^T = F using Schur blocks (backward in both i and j).
  let y = Array::make(n * n, 0.0)
  let blocks = schur_blocks(r, n)
  let nb = blocks.length()
  let mut ib = nb - 1
  while ib >= 0 {
    let (i0, isz) = blocks[ib]
    let mut jb = nb - 1
    while jb >= 0 {
      let (j0, jsz) = blocks[jb]
      // Compute residual F_ij + sum_{(p,q) != (ib,jb), p>=i0, q>=j0} R_{ip} Y_{pq} R_{jq}
      let dim = isz * jsz
      let rhs = Array::make(dim, 0.0)
      for ii in 0..<isz {
        for jj in 0..<jsz {
          let mut val = f[(i0 + ii) * n + (j0 + jj)]
          for p in i0..<n {
            let rip = r[(i0 + ii) * n + p]
            if rip == 0.0 {
              continue
            }
            for q in j0..<n {
              if p < i0 + isz && q < j0 + jsz {
                continue
              }
              val += rip * y[p * n + q] * r[(j0 + jj) * n + q]
            }
          }
          rhs[ii * jsz + jj] = val
        }
      }
      // Build (I - R_ii kron R_jj)
      let mat = Array::make(dim * dim, 0.0)
      for ii in 0..<isz {
        for jj in 0..<jsz {
          let row = ii * jsz + jj
          mat[row * dim + row] = 1.0
          for p in 0..<isz {
            for q in 0..<jsz {
              mat[row * dim + (p * jsz + q)] -= r[(i0 + ii) * n + (i0 + p)] *
                r[(j0 + jj) * n + (j0 + q)]
            }
          }
        }
      }
      let sol = lu_solve_small(mat, rhs, dim)
      for ii in 0..<isz {
        for jj in 0..<jsz {
          y[(i0 + ii) * n + (j0 + jj)] = sol[ii * jsz + jj]
        }
      }
      jb -= 1
    }
    ib -= 1
  }
  let x = mat_mul_arr(mat_mul_arr(u, y, n, n, n), ut, n, n, n)
  matrix(x, n, n, real_dtype(a))
}

///|
/// Computes eigenvalues and right eigenvectors of a general real square matrix.
/// Returns `(vals, vecs)` as `C128` arrays of shapes `[n]` and `[n, n]`.
pub fn eig(a : @v.NDArray) -> (@v.NDArray, @v.NDArray) raise @v.Refused {
  let (vals, n, cols) = as_matrix(a)
  if n != cols {
    raise @v.NotSolvable(message="eig needs a square matrix")
  }
  let (t, z) = compute_schur_raw(vals, n)
  let blocks = schur_blocks(t, n)
  let eig_re : Array[Double] = []
  let eig_im : Array[Double] = []
  for blk in blocks {
    let (i, sz) = blk
    if sz == 1 {
      eig_re.push(t[i * n + i])
      eig_im.push(0.0)
    } else {
      let a11 = t[i * n + i]
      let a12 = t[i * n + i + 1]
      let a21 = t[(i + 1) * n + i]
      let a22 = t[(i + 1) * n + i + 1]
      let tr = 0.5 * (a11 + a22)
      let hd = 0.5 * (a11 - a22)
      let disc = hd * hd + a12 * a21
      if disc >= 0.0 {
        let sq = disc.sqrt()
        eig_re.push(tr + sq)
        eig_im.push(0.0)
        eig_re.push(tr - sq)
        eig_im.push(0.0)
      } else {
        let im = (-disc).sqrt()
        eig_re.push(tr)
        eig_im.push(im)
        eig_re.push(tr)
        eig_im.push(-im)
      }
    }
  }
  // Compute eigenvectors of T via complex shifted solve (T - lambda I) y = 0,
  // using the real/imag block solve from the bottom up.
  let vecs_re = Array::make(n * n, 0.0)
  let vecs_im = Array::make(n * n, 0.0)
  for ev_idx in 0..<n {
    let lr = eig_re[ev_idx]
    let li = eig_im[ev_idx]
    // Find eigenvector of `vals` (actually `T`, then map via `Z`) using 2n x 2n real null-space
    // or inverse-shifted back-substitution on T for crisp accuracy on repeated/complex blocks.
    let yr = Array::make(n, 0.0)
    let yi = Array::make(n, 0.0)
    // Locate the highest index whose diagonal block owns this eigenvalue.
    let mut owner = 0
    let mut best_d = 1.0e300
    for blk in blocks {
      let (bi, bsz) = blk
      if bsz == 1 {
        let d = (t[bi * n + bi] - lr).abs() + li.abs()
        if d <= best_d {
          best_d = d
          owner = bi
        }
      } else {
        let a11 = t[bi * n + bi]
        let a12 = t[bi * n + bi + 1]
        let a21 = t[(bi + 1) * n + bi]
        let a22 = t[(bi + 1) * n + bi + 1]
        let tr = 0.5 * (a11 + a22)
        let hd = 0.5 * (a11 - a22)
        let disc = hd * hd + a12 * a21
        let d = if disc >= 0.0 {
          let sq = disc.sqrt()
          let d1 = (tr + sq - lr).abs() + li.abs()
          let d2 = (tr - sq - lr).abs() + li.abs()
          d1.min(d2)
        } else {
          (tr - lr).abs() + ((-disc).sqrt() - li.abs()).abs()
        }
        if d <= best_d {
          best_d = d
          owner = bi + 1
        }
      }
    }
    // Seed the owner block eigenvector.
    let mut start_row = owner - 1
    let mut is_2x2_owner = false
    for blk in blocks {
      if blk.1 == 2 && (blk.0 == owner || blk.0 + 1 == owner) {
        is_2x2_owner = true
        let bi = blk.0
        let a11 = t[bi * n + bi]
        let a12 = t[bi * n + bi + 1]
        let a21 = t[(bi + 1) * n + bi]
        let a22 = t[(bi + 1) * n + bi + 1]
        if a12.abs() >= a21.abs() {
          yr[bi] = a12
          yi[bi] = 0.0
          yr[bi + 1] = lr - a11
          yi[bi + 1] = li
        } else {
          yr[bi] = lr - a22
          yi[bi] = li
          yr[bi + 1] = a21
          yi[bi + 1] = 0.0
        }
        start_row = bi - 1
      }
    }
    if !is_2x2_owner {
      yr[owner] = 1.0
      yi[owner] = 0.0
    }
    // Back-substitute remaining rows above the owner block.
    let mut r = start_row
    while r >= 0 {
      if r > 0 && t[r * n + r - 1].abs() > 0.0 {
        // 2x2 block (r-1, r)
        let r0 = r - 1
        let mut rhs0_r = 0.0
        let mut rhs0_i = 0.0
        let mut rhs1_r = 0.0
        let mut rhs1_i = 0.0
        for c in (r + 1)..<n {
          rhs0_r -= t[r0 * n + c] * yr[c]
          rhs0_i -= t[r0 * n + c] * yi[c]
          rhs1_r -= t[r * n + c] * yr[c]
          rhs1_i -= t[r * n + c] * yi[c]
        }
        // Solve 4x4 real system for [yr[r0], yi[r0], yr[r], yi[r]]
        let m00 = t[r0 * n + r0] - lr
        let m01 = t[r0 * n + r]
        let m10 = t[r * n + r0]
        let m11 = t[r * n + r] - lr
        let sys = [
          m00,
          li,
          m01,
          0.0,
          -li,
          m00,
          0.0,
          m01,
          m10,
          0.0,
          m11,
          li,
          0.0,
          m10,
          -li,
          m11,
        ]
        let rhs = [rhs0_r, rhs0_i, rhs1_r, rhs1_i]
        let (lu, swaps, sing) = lu_factor(sys, 4)
        if !sing {
          let w = rhs.copy()
          apply_swaps(w, swaps, 4, 1)
          for ii in 1..<4 {
            let mut s = w[ii]
            for jj in 0..<ii {
              s -= lu[ii * 4 + jj] * w[jj]
            }
            w[ii] = s
          }
          let mut ii = 3
          while ii >= 0 {
            let mut s = w[ii]
            for jj in (ii + 1)..<4 {
              s -= lu[ii * 4 + jj] * w[jj]
            }
            w[ii] = s / lu[ii * 4 + ii]
            ii -= 1
          }
          yr[r0] = w[0]
          yi[r0] = w[1]
          yr[r] = w[2]
          yi[r] = w[3]
        }
        r -= 2
      } else {
        let mut sr = 0.0
        let mut si = 0.0
        for c in (r + 1)..<n {
          sr -= t[r * n + c] * yr[c]
          si -= t[r * n + c] * yi[c]
        }
        let dr = t[r * n + r] - lr
        let di = -li
        let denom = dr * dr + di * di
        if denom > 1.0e-30 {
          yr[r] = (sr * dr + si * di) / denom
          yi[r] = (si * dr - sr * di) / denom
        }
        r -= 1
      }
    }
    // Transform v = Z * y and normalize.
    let mut norm_sq = 0.0
    for row in 0..<n {
      let mut vr = 0.0
      let mut vi = 0.0
      for c in 0..<n {
        vr += z[row * n + c] * yr[c]
        vi += z[row * n + c] * yi[c]
      }
      vecs_re[row * n + ev_idx] = vr
      vecs_im[row * n + ev_idx] = vi
      norm_sq += vr * vr + vi * vi
    }
    let norm = norm_sq.sqrt()
    if norm > 0.0 {
      for row in 0..<n {
        vecs_re[row * n + ev_idx] /= norm
        vecs_im[row * n + ev_idx] /= norm
      }
    }
  }
  let val_nums = Array::makei(n, fn(i) {
    @v.complex_number(eig_re[i], eig_im[i])
  })
  let vec_nums = Array::makei(n * n, fn(i) {
    @v.complex_number(vecs_re[i], vecs_im[i])
  })
  (
    @v.from_numbers(val_nums, [n], dtype=@v.C128),
    @v.from_numbers(vec_nums, [n, n], dtype=@v.C128),
  )
}

///|
/// Generalized real Schur decomposition `A = Q S Z^T`, `B = Q T Z^T`
/// where `S` is quasi-upper-triangular, `T` is upper-triangular, and `Q, Z` are orthogonal.
/// Returns `(S, T, Q, Z)` matching `scipy.linalg.qz`.
pub fn qz(
  a : @v.NDArray,
  b : @v.NDArray,
) -> (@v.NDArray, @v.NDArray, @v.NDArray, @v.NDArray) raise @v.Refused {
  let (a0, n, na) = as_matrix(a)
  let (b0, nb, nb2) = as_matrix(b)
  if n != na || nb != n || nb2 != n {
    raise @v.ShapeMismatch(want=[n, n], got=[nb, nb2])
  }
  let s = a0.copy()
  let t = b0.copy()
  let q = eye_arr(n)
  let z = eye_arr(n)
  if n <= 1 {
    let dt = real_dtype(a)
    return (
      matrix(s, n, n, dt),
      matrix(t, n, n, dt),
      matrix(q, n, n, dt),
      matrix(z, n, n, dt),
    )
  }
  // 1. Triangularize T by left Givens rotations (apply same to S and right-accumulate Q).
  for j in 0..<(n - 1) {
    let mut i = n - 1
    while i > j {
      if t[i * n + j] != 0.0 {
        let (cg, sg) = givens(t[(i - 1) * n + j], t[i * n + j])
        apply_row_givens(t, n, i - 1, i, cg, sg, j)
        t[i * n + j] = 0.0
        apply_row_givens(s, n, i - 1, i, cg, sg, 0)
        // A = Q S Z^T -> S' = G S => Q' = Q G^T (apply col Givens to Q).
        apply_col_givens(q, n, i - 1, i, cg, sg, n)
      }
      i -= 1
    }
  }
  // 2. Hessenberg-triangular reduction (Golub & Van Loan Alg 7.7.1).
  for j in 0..<(n - 2) {
    let mut i = n - 1
    while i >= j + 2 {
      // Zero S[i, j] with left Givens on rows (i-1, i)
      if s[i * n + j] != 0.0 {
        let (cg, sg) = givens(s[(i - 1) * n + j], s[i * n + j])
        apply_row_givens(s, n, i - 1, i, cg, sg, j)
        s[i * n + j] = 0.0
        apply_row_givens(t, n, i - 1, i, cg, sg, i - 1)
        apply_col_givens(q, n, i - 1, i, cg, sg, n)
      }
      // Zero fill-in T[i, i-1] with right Givens on cols (i-1, i)
      if t[i * n + (i - 1)] != 0.0 {
        let (cg, sg) = givens(t[i * n + i], -t[i * n + (i - 1)])
        // Post-multiply cols (i-1, i) by [[cg, -sg], [sg, cg]] -> new (i-1) is cg*t[i,i-1]+sg*t[i,i] = 0
        apply_col_givens(t, n, i - 1, i, cg, sg, i + 1)
        t[i * n + (i - 1)] = 0.0
        apply_col_givens(s, n, i - 1, i, cg, sg, n)
        // S' = S Z_step => Z' = Z Z_step (apply col Givens to Z).
        apply_col_givens(z, n, i - 1, i, cg, sg, n)
      }
      i -= 1
    }
  }
  // 3. Implicit QZ iteration with Wilkinson shift (single/double shift bulge chase).
  let eps = 2.220446049250313e-16
  let mut hi = n - 1
  let mut iter = 0
  let max_iter = 80 * n + 120
  while hi > 0 && iter < max_iter {
    // Deflate tiny subdiagonals of S.
    for i in 1..<=hi {
      let sc = s[(i - 1) * n + (i - 1)].abs() + s[i * n + i].abs()
      let ref_s = if sc > 0.0 { sc } else { 1.0 }
      if s[i * n + (i - 1)].abs() <= eps * ref_s {
        s[i * n + (i - 1)] = 0.0
      }
    }
    if s[hi * n + (hi - 1)] == 0.0 {
      hi -= 1
      iter = 0
      continue
    }
    // Find start of active unreduced block.
    let mut lo = hi - 1
    while lo > 0 && s[lo * n + (lo - 1)] != 0.0 {
      lo -= 1
    }
    if hi - lo == 1 {
      // Check if 2x2 pencil has real generalized eigenvalues.
      let t00 = t[lo * n + lo]
      let t11 = t[hi * n + hi]
      if t00.abs() > eps && t11.abs() > eps {
        let a00 = s[lo * n + lo] / t00
        let a11 = s[hi * n + hi] / t11
        let a01 = (s[lo * n + hi] - a11 * t[lo * n + hi]) / t00
        let a10 = s[hi * n + lo] / t11
        let hd = 0.5 * (a00 - a11)
        let disc = hd * hd + a01 * a10
        if disc < 0.0 {
          hi -= 2
          iter = 0
          continue
        }
      }
    }
    iter += 1
    // Single-shift Wilkinson step on [lo..=hi] using eigenvalue of trailing 2x2 pencil.
    let t_hi = t[hi * n + hi]
    let shift = if iter % 10 == 0 {
      s[hi * n + (hi - 1)] / (if t_hi.abs() > eps { t_hi } else { 1.0 })
    } else if t_hi.abs() > eps {
      let t_hm = t[(hi - 1) * n + (hi - 1)]
      if t_hm.abs() > eps {
        let a00 = s[(hi - 1) * n + (hi - 1)] / t_hm
        let a11 = s[hi * n + hi] / t_hi
        let a01 = (s[(hi - 1) * n + hi] - a11 * t[(hi - 1) * n + hi]) / t_hm
        let a10 = s[hi * n + (hi - 1)] / t_hi
        let tr = 0.5 * (a00 + a11)
        let hd = 0.5 * (a00 - a11)
        let disc = hd * hd + a01 * a10
        if disc >= 0.0 {
          let sq = disc.sqrt()
          let l1 = tr + sq
          let l2 = tr - sq
          if (l1 - a11).abs() <= (l2 - a11).abs() {
            l1
          } else {
            l2
          }
        } else {
          tr
        }
      } else {
        s[hi * n + hi] / t_hi
      }
    } else {
      0.0
    }
    // Initial left Givens rotation on rows (lo, lo+1).
    let x0 = s[lo * n + lo] - shift * t[lo * n + lo]
    let x1 = s[(lo + 1) * n + lo]
    let (cg0, sg0) = givens(x0, x1)
    apply_row_givens(s, n, lo, lo + 1, cg0, sg0, lo)
    apply_row_givens(t, n, lo, lo + 1, cg0, sg0, lo)
    apply_col_givens(q, n, lo, lo + 1, cg0, sg0, n)
    // Chase bulge down to hi.
    for k in lo..<hi {
      // Zero T[k+1, k] from the right.
      let (cr, sr) = givens(t[(k + 1) * n + (k + 1)], -t[(k + 1) * n + k])
      apply_col_givens(t, n, k, k + 1, cr, sr, k + 2)
      t[(k + 1) * n + k] = 0.0
      apply_col_givens(s, n, k, k + 1, cr, sr, n)
      apply_col_givens(z, n, k, k + 1, cr, sr, n)
      if k + 2 <= hi {
        // Zero S[k+2, k] from the left.
        let (cl, sl) = givens(s[(k + 1) * n + k], s[(k + 2) * n + k])
        apply_row_givens(s, n, k + 1, k + 2, cl, sl, k)
        s[(k + 2) * n + k] = 0.0
        apply_row_givens(t, n, k + 1, k + 2, cl, sl, k + 1)
        apply_col_givens(q, n, k + 1, k + 2, cl, sl, n)
      }
    }
  }
  let dt = real_dtype(a)
  (
    matrix(s, n, n, dt),
    matrix(t, n, n, dt),
    matrix(q, n, n, dt),
    matrix(z, n, n, dt),
  )
}
