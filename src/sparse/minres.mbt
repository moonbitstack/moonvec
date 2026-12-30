// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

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
/// Preconditioned Minimum Residual (`MINRES`) solver for symmetric indefinite CSR systems
/// with an SPD preconditioner `P` (Paige & Saunders 1975).
pub fn[P : Preconditioner] minres_precond(
  a : Csr,
  b : ArrayView[Double],
  precond : P,
  tol~ : Double = 1.0e-10,
  max_iter~ : Int32 = 1000,
) -> (Array[Double], Int32) {
  let n = a.rows
  let x = Array::make(n, 0.0)
  let r1 = Array::makei(n, fn(i) { b[i] })
  let mut y = precond.apply(r1[:])
  let beta1_sq = vec_dot(r1[:], y[:])
  if beta1_sq <= 0.0 {
    return minres(a, b, tol~, max_iter~)
  }
  let beta1 = beta1_sq.sqrt()
  if beta1 <= tol {
    return (x, 0)
  }
  let mut beta = beta1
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
    y = precond.apply(r2[:])
    oldb = beta
    let bsq = vec_dot(r2[:], y[:])
    beta = if bsq > 0.0 { bsq.sqrt() } else { 0.0 }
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
    if phibar / beta1 <= tol || beta == 0.0 {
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
    if zetabar.abs() / norm_ar0.max(1.0e-30) <= tol {
      break
    }
  }
  (x, it)
}
