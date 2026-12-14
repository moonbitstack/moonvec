// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Conjugate Gradient solver for symmetric positive-definite `A * x = b`.
pub fn cg(
  a : Csr,
  b : ArrayView[Double],
  tol~ : Double = 1.0e-10,
  max_iter~ : Int32 = 1000,
) -> Array[Double] {
  let n = a.rows
  let x = Array::make(n, 0.0)
  let r = Array::makei(n, fn(i) { b[i] })
  let p = r.copy()
  let mut rsold = 0.0
  for v in r {
    rsold += v * v
  }
  if rsold.sqrt() <= tol {
    return x
  }
  for _it = 0; _it < max_iter; _it = _it + 1 {
    let ap = spmv(a, p[:])
    let mut pap = 0.0
    for i = 0; i < n; i = i + 1 {
      pap += p[i] * ap[i]
    }
    if pap.abs() <= 1.0e-30 {
      break
    }
    let alpha = rsold / pap
    let mut rsnew = 0.0
    for i = 0; i < n; i = i + 1 {
      x[i] += alpha * p[i]
      r[i] -= alpha * ap[i]
      rsnew += r[i] * r[i]
    }
    if rsnew.sqrt() <= tol {
      break
    }
    let beta = rsnew / rsold
    for i = 0; i < n; i = i + 1 {
      p[i] = r[i] + beta * p[i]
    }
    rsold = rsnew
  }
  x
}

///|
/// Restarted GMRES(`m`) solver for general non-symmetric sparse systems `A * x = b`.
pub fn gmres(
  a : Csr,
  b : ArrayView[Double],
  tol~ : Double = 1.0e-10,
  restart~ : Int32 = 30,
  max_iter~ : Int32 = 500,
) -> Array[Double] {
  let n = a.rows
  let m = if restart < n { restart } else { n }
  let x = Array::make(n, 0.0)
  let mut b_norm = 0.0
  for v in b {
    b_norm += v * v
  }
  b_norm = b_norm.sqrt()
  if b_norm <= tol {
    return x
  }
  for _outer = 0; _outer < max_iter; _outer = _outer + 1 {
    let ax = spmv(a, x[:])
    let r = Array::makei(n, fn(i) { b[i] - ax[i] })
    let mut beta = 0.0
    for v in r {
      beta += v * v
    }
    beta = beta.sqrt()
    if beta / b_norm <= tol {
      return x
    }
    let v_basis : Array[Array[Double]] = Array::makei(m + 1, fn(_) {
      Array::make(n, 0.0)
    })
    for i = 0; i < n; i = i + 1 {
      v_basis[0][i] = r[i] / beta
    }
    let h = Array::makei(m + 1, fn(_) { Array::make(m, 0.0) })
    let cs = Array::make(m, 0.0)
    let sn = Array::make(m, 0.0)
    let g = Array::make(m + 1, 0.0)
    g[0] = beta
    let mut k_done = 0
    for j = 0; j < m; j = j + 1 {
      let w = spmv(a, v_basis[j][:])
      for i = 0; i <= j; i = i + 1 {
        let mut hij = 0.0
        for row = 0; row < n; row = row + 1 {
          hij += w[row] * v_basis[i][row]
        }
        h[i][j] = hij
        for row = 0; row < n; row = row + 1 {
          w[row] -= hij * v_basis[i][row]
        }
      }
      let mut wn = 0.0
      for row = 0; row < n; row = row + 1 {
        wn += w[row] * w[row]
      }
      wn = wn.sqrt()
      h[j + 1][j] = wn
      if wn > 1.0e-30 {
        for row = 0; row < n; row = row + 1 {
          v_basis[j + 1][row] = w[row] / wn
        }
      }
      for i = 0; i < j; i = i + 1 {
        let tmp = cs[i] * h[i][j] + sn[i] * h[i + 1][j]
        h[i + 1][j] = -sn[i] * h[i][j] + cs[i] * h[i + 1][j]
        h[i][j] = tmp
      }
      let denom = (h[j][j] * h[j][j] + h[j + 1][j] * h[j + 1][j]).sqrt()
      if denom > 1.0e-30 {
        cs[j] = h[j][j] / denom
        sn[j] = h[j + 1][j] / denom
      } else {
        cs[j] = 1.0
        sn[j] = 0.0
      }
      h[j][j] = cs[j] * h[j][j] + sn[j] * h[j + 1][j]
      h[j + 1][j] = 0.0
      let g_next = -sn[j] * g[j]
      g[j] = cs[j] * g[j]
      g[j + 1] = g_next
      k_done = j + 1
      if g[j + 1].abs() / b_norm <= tol {
        break
      }
    }
    let y = Array::make(k_done, 0.0)
    let mut i = k_done - 1
    while i >= 0 {
      let mut s = g[i]
      for j = i + 1; j < k_done; j = j + 1 {
        s -= h[i][j] * y[j]
      }
      y[i] = if h[i][i].abs() > 1.0e-30 { s / h[i][i] } else { 0.0 }
      i -= 1
    }
    for j = 0; j < k_done; j = j + 1 {
      for row = 0; row < n; row = row + 1 {
        x[row] += y[j] * v_basis[j][row]
      }
    }
  }
  x
}

///|
/// BiCGSTAB solver for general non-symmetric sparse systems `A * x = b`.
pub fn bicgstab(
  a : Csr,
  b : ArrayView[Double],
  tol~ : Double = 1.0e-10,
  max_iter~ : Int32 = 1000,
) -> Array[Double] {
  let n = a.rows
  let x = Array::make(n, 0.0)
  let r = Array::makei(n, fn(i) { b[i] })
  let r_hat = r.copy()
  let p = Array::make(n, 0.0)
  let v = Array::make(n, 0.0)
  let mut b_norm = 0.0
  for bi in b {
    b_norm += bi * bi
  }
  b_norm = b_norm.sqrt()
  if b_norm <= tol {
    return x
  }
  let mut rho = 1.0
  let mut alpha = 1.0
  let mut omega = 1.0
  for _it = 0; _it < max_iter; _it = _it + 1 {
    let mut rho_new = 0.0
    for i = 0; i < n; i = i + 1 {
      rho_new += r_hat[i] * r[i]
    }
    if rho_new.abs() <= 1.0e-30 || omega.abs() <= 1.0e-30 {
      break
    }
    let beta = rho_new / rho * (alpha / omega)
    for i = 0; i < n; i = i + 1 {
      p[i] = r[i] + beta * (p[i] - omega * v[i])
    }
    let av = spmv(a, p[:])
    for i = 0; i < n; i = i + 1 {
      v[i] = av[i]
    }
    let mut denom = 0.0
    for i = 0; i < n; i = i + 1 {
      denom += r_hat[i] * v[i]
    }
    if denom.abs() <= 1.0e-30 {
      break
    }
    alpha = rho_new / denom
    let s = Array::makei(n, fn(i) { r[i] - alpha * v[i] })
    let mut s_norm = 0.0
    for si in s {
      s_norm += si * si
    }
    if s_norm.sqrt() / b_norm <= tol {
      for i = 0; i < n; i = i + 1 {
        x[i] += alpha * p[i]
      }
      break
    }
    let t = spmv(a, s[:])
    let mut ts = 0.0
    let mut tt = 0.0
    for i = 0; i < n; i = i + 1 {
      ts += t[i] * s[i]
      tt += t[i] * t[i]
    }
    omega = if tt > 1.0e-30 { ts / tt } else { 0.0 }
    let mut r_norm = 0.0
    for i = 0; i < n; i = i + 1 {
      x[i] += alpha * p[i] + omega * s[i]
      r[i] = s[i] - omega * t[i]
      r_norm += r[i] * r[i]
    }
    rho = rho_new
    if r_norm.sqrt() / b_norm <= tol {
      break
    }
  }
  x
}

///|
/// Mixed-precision iterative refinement using `@fp.F128` residual accumulation (`b - A * x`)
/// and a precomputed `NumericFactor`, driving ill-conditioned residuals below `tol`.
pub fn refine_solve(
  a : Csr,
  factor : NumericFactor,
  b : ArrayView[Double],
  tol~ : Double = 1.0e-14,
  max_iter~ : Int32 = 10,
) -> Array[Double] raise @v.Refused {
  let n = a.rows
  let x = factor.solve(b)
  let x_hi = x.map(fn(v) { @fp.F128::of_f64(v) })
  let mut b_norm = 0.0
  for bi in b {
    b_norm += bi * bi
  }
  b_norm = b_norm.sqrt()
  if b_norm == 0.0 {
    return x
  }
  for _it = 0; _it < max_iter; _it = _it + 1 {
    let r = Array::makei(n, fn(i) {
      let mut acc = @fp.F128::of_f64(b[i])
      for p = a.indptr[i]; p < a.indptr[i + 1]; p = p + 1 {
        acc = acc - @fp.F128::of_f64(a.data[p]) * x_hi[a.indices[p]]
      }
      acc.to_f64()
    })
    let mut r_norm = 0.0
    for ri in r {
      r_norm += ri * ri
    }
    if r_norm.sqrt() / b_norm <= tol {
      break
    }
    let dx = factor.solve(r[:])
    for i = 0; i < n; i = i + 1 {
      x_hi[i] = x_hi[i] + @fp.F128::of_f64(dx[i])
    }
  }
  x_hi.map(fn(v) { v.to_f64() })
}
