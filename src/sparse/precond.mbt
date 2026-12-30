// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Linear preconditioner applying `M^{-1} * r` in Krylov solvers.
pub(open) trait Preconditioner {
  fn apply(Self, ArrayView[Double]) -> Array[Double]
}

///|
/// Diagonal (Jacobi) preconditioner `M = diag(A)`.
pub struct JacobiPrecond {
  inv_diag : Array[Double]
}

///|
pub fn JacobiPrecond::build(a : Csr) -> JacobiPrecond {
  let n = a.rows
  let inv_diag = Array::make(n, 1.0)
  for r = 0; r < n; r = r + 1 {
    for p = a.indptr[r]; p < a.indptr[r + 1]; p = p + 1 {
      if a.indices[p] == r {
        let d = a.data[p]
        inv_diag[r] = if d.abs() > 1.0e-30 { 1.0 / d } else { 1.0 }
      }
    }
  }
  { inv_diag, }
}

///|
pub impl Preconditioner for JacobiPrecond with fn apply(self, r) {
  let n = self.inv_diag.length()
  Array::makei(n, fn(i) { self.inv_diag[i] * r[i] })
}

///|
/// Symmetric Successive Over-Relaxation (SSOR) preconditioner.
pub struct SsorPrecond {
  a : Csr
  diag : Array[Double]
  omega : Double
}

///|
pub fn SsorPrecond::build(a : Csr, omega~ : Double = 1.0) -> SsorPrecond {
  let n = a.rows
  let diag = Array::make(n, 1.0)
  for r = 0; r < n; r = r + 1 {
    for p = a.indptr[r]; p < a.indptr[r + 1]; p = p + 1 {
      if a.indices[p] == r && a.data[p].abs() > 1.0e-30 {
        diag[r] = a.data[p]
      }
    }
  }
  { a, diag, omega, }
}

///|
pub impl Preconditioner for SsorPrecond with fn apply(self, r) {
  let n = self.a.rows
  let w = self.omega
  let y = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let mut s = r[i]
    for p = self.a.indptr[i]; p < self.a.indptr[i + 1]; p = p + 1 {
      let c = self.a.indices[p]
      if c < i {
        s -= self.a.data[p] * y[c]
      }
    }
    y[i] = s * w / self.diag[i]
  }
  let scale = (2.0 - w) / w
  let z = Array::makei(n, fn(i) { y[i] * self.diag[i] * scale })
  let x = Array::make(n, 0.0)
  let mut i = n - 1
  while i >= 0 {
    let mut s = z[i]
    for p = self.a.indptr[i]; p < self.a.indptr[i + 1]; p = p + 1 {
      let c = self.a.indices[p]
      if c > i {
        s -= self.a.data[p] * x[c]
      }
    }
    x[i] = s * w / self.diag[i]
    i -= 1
  }
  x
}

///|
fn vec_dot(a : ArrayView[Double], b : ArrayView[Double]) -> Double {
  let mut s = 0.0
  for i = 0; i < a.length(); i = i + 1 {
    s += a[i] * b[i]
  }
  s
}

///|
fn vec_norm(a : ArrayView[Double]) -> Double {
  vec_dot(a, a).sqrt()
}

///|
/// Preconditioned Conjugate Gradient solver returning `(x, iterations)`.
pub fn[P : Preconditioner] cg_precond(
  a : Csr,
  b : ArrayView[Double],
  precond : P,
  tol~ : Double = 1.0e-10,
  max_iter~ : Int32 = 1000,
) -> (Array[Double], Int32) {
  let n = a.rows
  let x = Array::make(n, 0.0)
  let r = Array::makei(n, fn(i) { b[i] })
  let b_norm = vec_norm(b)
  if b_norm <= tol {
    return (x, 0)
  }
  let mut z = precond.apply(r[:])
  let p = z.copy()
  let mut rz = vec_dot(r[:], z[:])
  let mut it = 0
  while it < max_iter {
    it += 1
    let ap = spmv(a, p[:])
    let pap = vec_dot(p[:], ap[:])
    if pap.abs() <= 1.0e-30 {
      break
    }
    let alpha = rz / pap
    for i = 0; i < n; i = i + 1 {
      x[i] += alpha * p[i]
      r[i] -= alpha * ap[i]
    }
    if vec_norm(r[:]) / b_norm <= tol {
      break
    }
    z = precond.apply(r[:])
    let rz_new = vec_dot(r[:], z[:])
    if rz.abs() <= 1.0e-30 {
      break
    }
    let beta = rz_new / rz
    for i = 0; i < n; i = i + 1 {
      p[i] = z[i] + beta * p[i]
    }
    rz = rz_new
  }
  (x, it)
}

///|
/// Left-preconditioned restarted GMRES(`m`) returning `(x, total_iters)`.
pub fn[P : Preconditioner] gmres_precond(
  a : Csr,
  b : ArrayView[Double],
  precond : P,
  tol~ : Double = 1.0e-10,
  restart~ : Int32 = 30,
  max_iter~ : Int32 = 500,
) -> (Array[Double], Int32) {
  let n = a.rows
  let m = if restart < n { restart } else { n }
  let x = Array::make(n, 0.0)
  let pb = precond.apply(b)
  let pb_norm = vec_norm(pb[:])
  if pb_norm <= tol {
    return (x, 0)
  }
  let mut total_iters = 0
  for _outer = 0; _outer < max_iter; _outer = _outer + 1 {
    let ax = spmv(a, x[:])
    let raw_r = Array::makei(n, fn(i) { b[i] - ax[i] })
    let r = precond.apply(raw_r[:])
    let beta = vec_norm(r[:])
    if beta / pb_norm <= tol {
      return (x, total_iters)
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
      total_iters += 1
      let av = spmv(a, v_basis[j][:])
      let w = precond.apply(av[:])
      for i = 0; i <= j; i = i + 1 {
        let hij = vec_dot(w[:], v_basis[i][:])
        h[i][j] = hij
        for row = 0; row < n; row = row + 1 {
          w[row] -= hij * v_basis[i][row]
        }
      }
      let wn = vec_norm(w[:])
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
      let hyp = (h[j][j] * h[j][j] + h[j + 1][j] * h[j + 1][j]).sqrt()
      if hyp > 1.0e-30 {
        cs[j] = h[j][j] / hyp
        sn[j] = h[j + 1][j] / hyp
      } else {
        cs[j] = 1.0
        sn[j] = 0.0
      }
      h[j][j] = cs[j] * h[j][j] + sn[j] * h[j + 1][j]
      h[j + 1][j] = 0.0
      let tmp_g = cs[j] * g[j] + sn[j] * g[j + 1]
      g[j + 1] = -sn[j] * g[j] + cs[j] * g[j + 1]
      g[j] = tmp_g
      k_done = j + 1
      if g[j + 1].abs() / pb_norm <= tol {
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
  (x, total_iters)
}
