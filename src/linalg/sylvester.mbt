// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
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
  let y = Array::make(n * n, 0.0)
  let blocks = schur_blocks(r, n)
  let nb = blocks.length()
  let mut ib = nb - 1
  while ib >= 0 {
    let (i0, isz) = blocks[ib]
    let mut jb = nb - 1
    while jb >= 0 {
      let (j0, jsz) = blocks[jb]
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
            for q_idx in j0..<n {
              if p < i0 + isz && q_idx < j0 + jsz {
                continue
              }
              val += rip * y[p * n + q_idx] * r[(j0 + jj) * n + q_idx]
            }
          }
          rhs[ii * jsz + jj] = val
        }
      }
      let mat = Array::make(dim * dim, 0.0)
      for ii in 0..<isz {
        for jj in 0..<jsz {
          let row = ii * jsz + jj
          mat[row * dim + row] = 1.0
          for p in 0..<isz {
            for q_idx in 0..<jsz {
              mat[row * dim + (p * jsz + q_idx)] -= r[(i0 + ii) * n + (i0 + p)] *
                r[(j0 + jj) * n + (j0 + q_idx)]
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
/// Solves the continuous-time algebraic Riccati equation (CARE):
/// `A^T X + X A - X B R^{-1} B^T X + Q = 0` via the matrix sign function iteration on the
/// `2n x 2n` Hamiltonian matrix.
pub fn solve_care(
  a : @v.NDArray,
  b : @v.NDArray,
  q : @v.NDArray,
  r : @v.NDArray,
  max_iter~ : Int32 = 100,
  tol~ : Double = 1.0e-12,
) -> @v.NDArray raise @v.Refused {
  let (a_vals, n, n2) = as_matrix(a)
  let (b_vals, bm, m) = as_matrix(b)
  let (q_vals, qm, qn) = as_matrix(q)
  let (r_vals, rm, rn) = as_matrix(r)
  if n != n2 || bm != n || qm != n || qn != n || rm != m || rn != m {
    raise @v.ShapeMismatch(want=[n, n], got=[qm, qn])
  }
  let r_inv = inv(matrix(r_vals, m, m, @v.F64)).to_doubles()
  let bt = mat_transpose_arr(b_vals, n, m)
  let g = mat_mul_arr(mat_mul_arr(b_vals, r_inv, n, m, m), bt, n, m, n)
  // Hamiltonian H = [[A, -G], [-Q, -A^T]]
  let sz = 2 * n
  let h = Array::make(sz * sz, 0.0)
  for i in 0..<n {
    for j in 0..<n {
      h[i * sz + j] = a_vals[i * n + j]
      h[i * sz + (n + j)] = -g[i * n + j]
      h[(n + i) * sz + j] = -q_vals[i * n + j]
      h[(n + i) * sz + (n + j)] = -a_vals[j * n + i]
    }
  }
  // Matrix sign iteration: S_{k+1} = 0.5 * (S_k + S_k^{-1}) with determinant scaling.
  let mut s = h
  for _ in 0..<max_iter {
    let s_mat = matrix(s, sz, sz, @v.F64)
    let s_inv = inv(s_mat).to_doubles()
    let next = Array::make(sz * sz, 0.0)
    let mut diff = 0.0
    for i in 0..<(sz * sz) {
      let nv = 0.5 * (s[i] + s_inv[i])
      let d = (nv - s[i]).abs()
      if d > diff {
        diff = d
      }
      next[i] = nv
    }
    s = next
    if diff < tol {
      break
    }
  }
  // From sign(H) = [[S11, S12], [S21, S22]], solve [S12; S22 + I] X = -[S11 + I; S21]
  // via least squares (normal equations on 2n x n system).
  let lhs = Array::make(sz * n, 0.0)
  let rhs = Array::make(sz * n, 0.0)
  for i in 0..<n {
    for j in 0..<n {
      lhs[i * n + j] = s[i * sz + (n + j)]
      lhs[(n + i) * n + j] = s[(n + i) * sz + (n + j)] +
        (if i == j { 1.0 } else { 0.0 })
      rhs[i * n + j] = -(s[i * sz + j] + (if i == j { 1.0 } else { 0.0 }))
      rhs[(n + i) * n + j] = -s[(n + i) * sz + j]
    }
  }
  let x = lstsq(matrix(lhs, sz, n, @v.F64), matrix(rhs, sz, n, @v.F64))
  let xv = x.to_doubles()
  let sym = Array::make(n * n, 0.0)
  for i in 0..<n {
    for j in 0..<n {
      sym[i * n + j] = 0.5 * (xv[i * n + j] + xv[j * n + i])
    }
  }
  matrix(sym, n, n, real_dtype(a))
}

///|
/// Solves the discrete-time algebraic Riccati equation (DARE):
/// `A^T X A - X - A^T X B (R + B^T X B)^{-1} B^T X A + Q = 0`
/// via the Structure-preserving Doubling Algorithm (SDA).
pub fn solve_dare(
  a : @v.NDArray,
  b : @v.NDArray,
  q : @v.NDArray,
  r : @v.NDArray,
  max_iter~ : Int32 = 100,
  tol~ : Double = 1.0e-12,
) -> @v.NDArray raise @v.Refused {
  let (a0, n, n2) = as_matrix(a)
  let (b0, bm, m) = as_matrix(b)
  let (q0, qm, qn) = as_matrix(q)
  let (r0, rm, rn) = as_matrix(r)
  if n != n2 || bm != n || qm != n || qn != n || rm != m || rn != m {
    raise @v.ShapeMismatch(want=[n, n], got=[qm, qn])
  }
  let r_inv = inv(matrix(r0, m, m, @v.F64)).to_doubles()
  let bt = mat_transpose_arr(b0, n, m)
  let mut ak = a0.copy()
  let mut gk = mat_mul_arr(mat_mul_arr(b0, r_inv, n, m, m), bt, n, m, n)
  let mut hk = q0.copy()
  let id = eye_arr(n)
  for _ in 0..<max_iter {
    let gkhk = mat_mul_arr(gk, hk, n, n, n)
    let ipgkhk = Array::makei(n * n, fn(i) { id[i] + gkhk[i] })
    let hkgk = mat_mul_arr(hk, gk, n, n, n)
    let iphkgk = Array::makei(n * n, fn(i) { id[i] + hkgk[i] })
    let w1 = solve(matrix(ipgkhk, n, n, @v.F64), matrix(ak, n, n, @v.F64)).to_doubles()
    let akt = mat_transpose_arr(ak, n, n)
    let w2 = solve(matrix(iphkgk, n, n, @v.F64), matrix(akt, n, n, @v.F64)).to_doubles()
    let a_next = mat_mul_arr(ak, w1, n, n, n)
    let g_upd = mat_mul_arr(mat_mul_arr(ak, gk, n, n, n), w2, n, n, n)
    let g_next = Array::makei(n * n, fn(i) { gk[i] + g_upd[i] })
    let h_upd = mat_mul_arr(mat_mul_arr(akt, hk, n, n, n), w1, n, n, n)
    let h_next = Array::makei(n * n, fn(i) { hk[i] + h_upd[i] })
    let mut diff = 0.0
    for i in 0..<(n * n) {
      let d = (h_next[i] - hk[i]).abs()
      if d > diff {
        diff = d
      }
    }
    ak = a_next
    gk = g_next
    hk = h_next
    if diff < tol {
      break
    }
  }
  let sym = Array::make(n * n, 0.0)
  for i in 0..<n {
    for j in 0..<n {
      sym[i * n + j] = 0.5 * (hk[i * n + j] + hk[j * n + i])
    }
  }
  matrix(sym, n, n, real_dtype(a))
}
