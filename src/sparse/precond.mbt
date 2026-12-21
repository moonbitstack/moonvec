// Iterative preconditioners (`Preconditioner`, `JacobiPrecond`, `SsorPrecond`,
// `Ilu0`, `Ic0`) and Krylov solvers (`cg_precond`, `gmres_precond`, `minres`, `lsmr`).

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
  // Forward sweep: (D/w + L) y = r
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
  // Scale by (2-w)/w * D
  let scale = (2.0 - w) / w
  let z = Array::makei(n, fn(i) { y[i] * self.diag[i] * scale })
  // Backward sweep: (D/w + U) x = z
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
fn find_csr_pos(a : Csr, row : Int32, col : Int32) -> Int32 {
  let mut lo = a.indptr[row]
  let mut hi = a.indptr[row + 1] - 1
  while lo <= hi {
    let mid = (lo + hi) / 2
    let c = a.indices[mid]
    if c == col {
      return mid
    } else if c < col {
      lo = mid + 1
    } else {
      hi = mid - 1
    }
  }
  -1
}

///|
/// Incomplete LU factorization with zero fill-in (`ILU(0)`) on a CSR pattern.
pub struct Ilu0 {
  rows : Int32
  indptr : Array[Int32]
  indices : Array[Int32]
  lu : Array[Double]
  diag_pos : Array[Int32]
}

///|
pub fn Ilu0::build(a : Csr) -> Ilu0 {
  let n = a.rows
  let lu = a.data.copy()
  let diag_pos = Array::make(n, -1)
  for r = 0; r < n; r = r + 1 {
    diag_pos[r] = find_csr_pos(a, r, r)
  }
  for r = 0; r < n; r = r + 1 {
    for p = a.indptr[r]; p < a.indptr[r + 1]; p = p + 1 {
      let k = a.indices[p]
      if k >= r {
        break
      }
      let dk = diag_pos[k]
      if dk < 0 || lu[dk].abs() <= 1.0e-30 {
        continue
      }
      let mult = lu[p] / lu[dk]
      lu[p] = mult
      for q = dk + 1; q < a.indptr[k + 1]; q = q + 1 {
        let j = a.indices[q]
        let pos = find_csr_pos(a, r, j)
        if pos >= 0 {
          lu[pos] -= mult * lu[q]
        }
      }
    }
  }
  { rows: n, indptr: a.indptr.copy(), indices: a.indices.copy(), lu, diag_pos, }
}

///|
pub impl Preconditioner for Ilu0 with fn apply(self, r) {
  let n = self.rows
  let y = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let mut s = r[i]
    for p = self.indptr[i]; p < self.indptr[i + 1]; p = p + 1 {
      let c = self.indices[p]
      if c >= i {
        break
      }
      s -= self.lu[p] * y[c]
    }
    y[i] = s
  }
  let x = Array::make(n, 0.0)
  let mut i = n - 1
  while i >= 0 {
    let mut s = y[i]
    let dpos = self.diag_pos[i]
    for p = self.indptr[i]; p < self.indptr[i + 1]; p = p + 1 {
      let c = self.indices[p]
      if c > i {
        s -= self.lu[p] * x[c]
      }
    }
    let diag = if dpos >= 0 && self.lu[dpos].abs() > 1.0e-30 {
      self.lu[dpos]
    } else {
      1.0
    }
    x[i] = s / diag
    i -= 1
  }
  x
}

///|
/// Incomplete Cholesky factorization with zero fill-in (`IC(0)`) for SPD CSR matrices.
pub struct Ic0 {
  rows : Int32
  l_indptr : Array[Int32]
  l_indices : Array[Int32]
  l_data : Array[Double]
}

///|
pub fn Ic0::build(a : Csr) -> Ic0 {
  let n = a.rows
  let l_indptr = Array::make(n + 1, 0)
  let l_indices : Array[Int32] = []
  let l_data : Array[Double] = []
  for r = 0; r < n; r = r + 1 {
    for p = a.indptr[r]; p < a.indptr[r + 1]; p = p + 1 {
      let c = a.indices[p]
      if c <= r {
        l_indices.push(c)
        l_data.push(a.data[p])
      }
    }
    l_indptr[r + 1] = l_indices.length()
  }
  let pos_in_l = fn(row : Int32, col : Int32) -> Int32 {
    let mut lo = l_indptr[row]
    let mut hi = l_indptr[row + 1] - 1
    while lo <= hi {
      let mid = (lo + hi) / 2
      let c = l_indices[mid]
      if c == col {
        return mid
      } else if c < col {
        lo = mid + 1
      } else {
        hi = mid - 1
      }
    }
    -1
  }
  for i = 0; i < n; i = i + 1 {
    for p = l_indptr[i]; p < l_indptr[i + 1]; p = p + 1 {
      let j = l_indices[p]
      let mut s = l_data[p]
      for q = l_indptr[i]; q < p; q = q + 1 {
        let k = l_indices[q]
        let j_k = pos_in_l(j, k)
        if j_k >= 0 {
          s -= l_data[q] * l_data[j_k]
        }
      }
      if j == i {
        l_data[p] = if s > 1.0e-30 { s.sqrt() } else { 1.0 }
      } else {
        let j_j = pos_in_l(j, j)
        let diag_j = if j_j >= 0 && l_data[j_j].abs() > 1.0e-30 {
          l_data[j_j]
        } else {
          1.0
        }
        l_data[p] = s / diag_j
      }
    }
  }
  { rows: n, l_indptr, l_indices, l_data, }
}

///|
pub impl Preconditioner for Ic0 with fn apply(self, r) {
  let n = self.rows
  // Forward: L y = r
  let y = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let mut s = r[i]
    let mut diag = 1.0
    for p = self.l_indptr[i]; p < self.l_indptr[i + 1]; p = p + 1 {
      let c = self.l_indices[p]
      if c < i {
        s -= self.l_data[p] * y[c]
      } else if c == i {
        diag = self.l_data[p]
      }
    }
    y[i] = s / (if diag.abs() > 1.0e-30 { diag } else { 1.0 })
  }
  // Backward: L^T x = y
  let x = y.copy()
  let mut i = n - 1
  while i >= 0 {
    let mut diag = 1.0
    for p = self.l_indptr[i]; p < self.l_indptr[i + 1]; p = p + 1 {
      if self.l_indices[p] == i {
        diag = self.l_data[p]
        break
      }
    }
    x[i] /= if diag.abs() > 1.0e-30 { diag } else { 1.0 }
    for p = self.l_indptr[i]; p < self.l_indptr[i + 1]; p = p + 1 {
      let c = self.l_indices[p]
      if c < i {
        x[c] -= self.l_data[p] * x[i]
      }
    }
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

///|
/// Minimum Residual (MINRES) solver for symmetric (possibly indefinite) CSR systems.
pub fn minres(
  a : Csr,
  b : ArrayView[Double],
  tol~ : Double = 1.0e-10,
  max_iter~ : Int32 = 1000,
) -> (Array[Double], Int32) {
  let n = a.rows
  let x = Array::make(n, 0.0)
  let r1 = Array::makei(n, fn(i) { b[i] })
  let beta1 = vec_norm(r1[:])
  if beta1 <= tol {
    return (x, 0)
  }
  let mut beta = beta1
  let mut y = r1.copy()
  let r2 = r1.copy()
  let mut oldb = 0.0
  let mut oldeps = 0.0
  let mut dbar = 0.0
  let mut epsln = 0.0
  let mut phibar = beta1
  let mut cs = -1.0
  let mut sn = 0.0
  let w = Array::make(n, 0.0)
  let w1 = Array::make(n, 0.0)
  let w2 = Array::make(n, 0.0)
  let mut it = 0
  while it < max_iter {
    it += 1
    let s = 1.0 / beta
    let v = Array::makei(n, fn(i) { s * y[i] })
    y = spmv(a, v[:])
    if it >= 2 {
      let ratio = beta / oldb
      for i = 0; i < n; i = i + 1 {
        y[i] -= ratio * r1[i]
      }
    }
    let alfa = vec_dot(v[:], y[:])
    let ratio2 = alfa / beta
    for i = 0; i < n; i = i + 1 {
      y[i] -= ratio2 * r2[i]
      r1[i] = r2[i]
      r2[i] = y[i]
    }
    oldb = beta
    beta = vec_norm(r2[:])
    oldeps = epsln
    let delta = cs * dbar + sn * alfa
    let gbar = sn * dbar - cs * alfa
    epsln = sn * beta
    dbar = -cs * beta
    let gamma = (gbar * gbar + beta * beta).sqrt().max(1.0e-30)
    cs = gbar / gamma
    sn = beta / gamma
    let phi = cs * phibar
    phibar = sn * phibar
    let denom = 1.0 / gamma
    for i = 0; i < n; i = i + 1 {
      w1[i] = w2[i]
      w2[i] = w[i]
      w[i] = (v[i] - oldeps * w1[i] - delta * w2[i]) * denom
      x[i] += phi * w[i]
    }
    if phibar / beta1 <= tol {
      break
    }
  }
  (x, it)
}

///|
/// Least Squares Minimum Residual (LSMR) solver for `min ||A x - b||^2 + damp^2 ||x||^2`.
pub fn lsmr(
  a : Csr,
  b : ArrayView[Double],
  damp~ : Double = 0.0,
  tol~ : Double = 1.0e-10,
  max_iter~ : Int32 = 1000,
) -> (Array[Double], Int32) {
  let m = a.rows
  let n = a.cols
  let at = transpose(a)
  let x = Array::make(n, 0.0)
  let u = Array::makei(m, fn(i) { b[i] })
  let mut beta = vec_norm(u[:])
  if beta <= 1.0e-30 {
    return (x, 0)
  }
  for i = 0; i < m; i = i + 1 {
    u[i] /= beta
  }
  let v = spmv(at, u[:])
  let mut alpha = vec_norm(v[:])
  if alpha <= 1.0e-30 {
    return (x, 0)
  }
  for i = 0; i < n; i = i + 1 {
    v[i] /= alpha
  }
  let norm_ar0 = alpha * beta
  let mut zetabar = alpha * beta
  let mut alphabar = alpha
  let mut rho = 1.0
  let mut rhobar = 1.0
  let mut cbar = 1.0
  let mut sbar = 0.0
  let h = v.copy()
  let hbar = Array::make(n, 0.0)
  let mut it = 0
  while it < max_iter {
    it += 1
    let av = spmv(a, v[:])
    for i = 0; i < m; i = i + 1 {
      u[i] = av[i] - alpha * u[i]
    }
    beta = vec_norm(u[:])
    if beta > 1.0e-30 {
      for i = 0; i < m; i = i + 1 {
        u[i] /= beta
      }
    }
    let atu = spmv(at, u[:])
    for i = 0; i < n; i = i + 1 {
      v[i] = atu[i] - beta * v[i]
    }
    alpha = vec_norm(v[:])
    if alpha > 1.0e-30 {
      for i = 0; i < n; i = i + 1 {
        v[i] /= alpha
      }
    }
    let alphahat = (alphabar * alphabar + damp * damp).sqrt()
    let rho_old = rho
    rho = (alphahat * alphahat + beta * beta).sqrt().max(1.0e-30)
    let c = alphahat / rho
    let s = beta / rho
    let thetanew = s * alpha
    alphabar = c * alpha
    let rhobar_old = rhobar
    let zeta_old = zetabar
    let thetabar = sbar * rho
    let rhotemp = cbar * rho
    rhobar = (rhotemp * rhotemp + thetanew * thetanew).sqrt().max(1.0e-30)
    cbar = rhotemp / rhobar
    sbar = thetanew / rhobar
    let zeta = cbar * zetabar
    zetabar = -sbar * zetabar
    let h_scale = thetabar * rho / (rho_old * rhobar_old)
    for i = 0; i < n; i = i + 1 {
      hbar[i] = h[i] - h_scale * hbar[i]
      x[i] += zeta / (rho * rhobar) * hbar[i]
      h[i] = v[i] - thetanew / rho * h[i]
    }
    let _ = zeta_old
    if zetabar.abs() / norm_ar0.max(1.0e-30) <= tol {
      break
    }
  }
  (x, it)
}
