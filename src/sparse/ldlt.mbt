// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Counts `(positive, negative, zero)` eigenvalues of the factored symmetric matrix (Sylvester's
/// law of inertia) for KKT non-convexity detection in nonlinear optimization.
pub fn NumericFactor::inertia(
  self : NumericFactor,
  tol~ : Double = 1.0e-14,
) -> (Int32, Int32, Int32) {
  let n = self.symbolic.n
  let mut pos = 0
  let mut neg = 0
  let mut zero = 0
  match self.kind {
    Spd => (n, 0, 0)
    Sqd => {
      for i = 0; i < n; i = i + 1 {
        let d = self.d_diag[i]
        if d > tol {
          pos += 1
        } else if d < -tol {
          neg += 1
        } else {
          zero += 1
        }
      }
      (pos, neg, zero)
    }
    Sid => {
      let mut k = 0
      while k < n {
        if self.piv_size[k] == 2 {
          let d11 = self.d_diag[k]
          let d21 = self.d_sub[k]
          let d22 = self.d_diag[k + 1]
          let tr = 0.5 * (d11 + d22)
          let hd = 0.5 * (d11 - d22)
          let r = (hd * hd + d21 * d21).sqrt()
          for eig in [tr + r, tr - r] {
            if eig > tol {
              pos += 1
            } else if eig < -tol {
              neg += 1
            } else {
              zero += 1
            }
          }
          k += 2
        } else {
          let d = self.d_diag[k]
          if d > tol {
            pos += 1
          } else if d < -tol {
            neg += 1
          } else {
            zero += 1
          }
          k += 1
        }
      }
      (pos, neg, zero)
    }
    Lu => (0, 0, 0)
  }
}

///|
fn NumericFactor::factor_sqd(self : NumericFactor, a : Csr) -> Unit {
  let l_ptr = self.symbolic.l_col_ptr
  let l_row = self.symbolic.l_row_idx
  for i = 0; i < self.l_val.length(); i = i + 1 {
    self.l_val[i] = 0.0
  }
  for sn in self.symbolic.supernodes {
    let (s_start, s_end) = sn
    for j = s_start; j < s_end; j = j + 1 {
      self.load_permuted_lower_col(a, j)
      for k = 0; k < j; k = k + 1 {
        let slot = find_l_slot(l_ptr, l_row, k, j)
        if slot >= 0 {
          let ljk = self.l_val[slot]
          if ljk != 0.0 {
            let scale = ljk * self.d_diag[k]
            self.work[j] -= scale * ljk
            for p = slot + 1; p < l_ptr[k + 1]; p = p + 1 {
              self.work[l_row[p]] -= scale * self.l_val[p]
            }
          }
        }
      }
      let raw_d = self.work[j]
      let dj = if raw_d.abs() < self.static_reg {
        if raw_d < 0.0 {
          -self.static_reg
        } else {
          self.static_reg
        }
      } else {
        raw_d
      }
      self.d_diag[j] = dj
      self.piv_size[j] = 1
      for p = l_ptr[j]; p < l_ptr[j + 1]; p = p + 1 {
        let r = l_row[p]
        self.l_val[p] = self.work[r] / dj
      }
    }
  }
}

///|
fn NumericFactor::solve_sqd(
  self : NumericFactor,
  y : Array[Double],
  b : ArrayView[Double],
) -> Array[Double] {
  let n = self.symbolic.n
  let l_ptr = self.symbolic.l_col_ptr
  let l_row = self.symbolic.l_row_idx
  for i = 0; i < n; i = i + 1 {
    y[i] = b[self.symbolic.perm[i]]
  }
  for j = 0; j < n; j = j + 1 {
    for p = l_ptr[j]; p < l_ptr[j + 1]; p = p + 1 {
      y[l_row[p]] -= self.l_val[p] * y[j]
    }
  }
  for j = 0; j < n; j = j + 1 {
    y[j] = y[j] / self.d_diag[j]
  }
  let mut j = n - 1
  while j >= 0 {
    for p = l_ptr[j]; p < l_ptr[j + 1]; p = p + 1 {
      y[j] -= self.l_val[p] * y[l_row[p]]
    }
    j -= 1
  }
  Array::makei(n, fn(i) { y[self.symbolic.inv_perm[i]] })
}

///|
fn NumericFactor::factor_sid(
  self : NumericFactor,
  a : Csr,
) -> Unit raise @v.Refused {
  let n = self.symbolic.n
  let dense = Array::make(n * n, 0.0)
  for r = 0; r < n; r = r + 1 {
    let pr = self.symbolic.inv_perm[r]
    for p = a.indptr[r]; p < a.indptr[r + 1]; p = p + 1 {
      let pc = self.symbolic.inv_perm[a.indices[p]]
      dense[pr * n + pc] += a.data[p]
    }
  }
  for i = 0; i < n; i = i + 1 {
    self.bk_perm[i] = i
    self.d_diag[i] = 0.0
    self.d_sub[i] = 0.0
    self.piv_size[i] = 0
  }
  let alpha = (1.0 + 17.0.sqrt()) / 8.0
  let l_mat = Array::make(n * n, 0.0)
  for i = 0; i < n; i = i + 1 {
    l_mat[i * n + i] = 1.0
  }
  let mut k = 0
  while k < n {
    let mut lambda = 0.0
    let mut r_idx = k
    for i = k + 1; i < n; i = i + 1 {
      let v = dense[i * n + k].abs()
      if v > lambda {
        lambda = v
        r_idx = i
      }
    }
    let akk = dense[k * n + k].abs()
    if akk == 0.0 && lambda == 0.0 {
      raise @v.NotSolvable(message="sparse Sid matrix is singular")
    }
    let mut step = 1
    if akk >= alpha * lambda {
      step = 1
    } else {
      let mut sigma = 0.0
      for i = k; i < n; i = i + 1 {
        if i != r_idx {
          let v = dense[i * n + r_idx].abs()
          if v > sigma {
            sigma = v
          }
        }
      }
      if akk * sigma >= alpha * lambda * lambda {
        step = 1
      } else if dense[r_idx * n + r_idx].abs() >= alpha * sigma {
        swap_sym(dense, l_mat, self.bk_perm, n, k, r_idx)
        step = 1
      } else {
        if r_idx != k + 1 {
          swap_sym(dense, l_mat, self.bk_perm, n, k + 1, r_idx)
        }
        step = 2
      }
    }
    if step == 1 {
      let dk = dense[k * n + k]
      if dk == 0.0 {
        raise @v.NotSolvable(message="sparse Sid zero 1x1 pivot")
      }
      self.piv_size[k] = 1
      self.d_diag[k] = dk
      for i = k + 1; i < n; i = i + 1 {
        let lik = dense[i * n + k] / dk
        l_mat[i * n + k] = lik
        for j = k + 1; j <= i; j = j + 1 {
          let upd = dense[i * n + j] - lik * dense[j * n + k]
          dense[i * n + j] = upd
          dense[j * n + i] = upd
        }
      }
      k += 1
    } else {
      let d11 = dense[k * n + k]
      let d21 = dense[(k + 1) * n + k]
      let d22 = dense[(k + 1) * n + (k + 1)]
      let det = d11 * d22 - d21 * d21
      if det == 0.0 {
        raise @v.NotSolvable(message="sparse Sid singular 2x2 pivot")
      }
      self.piv_size[k] = 2
      self.piv_size[k + 1] = 0
      self.d_diag[k] = d11
      self.d_sub[k] = d21
      self.d_diag[k + 1] = d22
      for i = k + 2; i < n; i = i + 1 {
        let a1 = dense[i * n + k]
        let a2 = dense[i * n + (k + 1)]
        let l1 = (d22 * a1 - d21 * a2) / det
        let l2 = (-d21 * a1 + d11 * a2) / det
        l_mat[i * n + k] = l1
        l_mat[i * n + (k + 1)] = l2
        for j = k + 2; j <= i; j = j + 1 {
          let b1 = dense[j * n + k]
          let b2 = dense[j * n + (k + 1)]
          let upd = dense[i * n + j] - (l1 * b1 + l2 * b2)
          dense[i * n + j] = upd
          dense[j * n + i] = upd
        }
      }
      k += 2
    }
  }
  self.lu_l.clear()
  for v in l_mat {
    self.lu_l.push(v)
  }
  for i = 0; i < n; i = i + 1 {
    self.bk_inv_perm[self.bk_perm[i]] = i
  }
}

///|
fn NumericFactor::solve_sid(
  self : NumericFactor,
  y : Array[Double],
  b : ArrayView[Double],
) -> Array[Double] {
  let n = self.symbolic.n
  for i = 0; i < n; i = i + 1 {
    y[i] = b[self.symbolic.perm[self.bk_perm[i]]]
  }
  for k = 0; k < n; k = k + 1 {
    for i = k + 1; i < n; i = i + 1 {
      y[i] -= self.lu_l[i * n + k] * y[k]
    }
  }
  let mut k = 0
  while k < n {
    if self.piv_size[k] == 2 {
      let d11 = self.d_diag[k]
      let d21 = self.d_sub[k]
      let d22 = self.d_diag[k + 1]
      let det = d11 * d22 - d21 * d21
      let y1 = y[k]
      let y2 = y[k + 1]
      y[k] = (d22 * y1 - d21 * y2) / det
      y[k + 1] = (-d21 * y1 + d11 * y2) / det
      k += 2
    } else {
      y[k] = y[k] / self.d_diag[k]
      k += 1
    }
  }
  let mut j = n - 1
  while j >= 0 {
    for i = j + 1; i < n; i = i + 1 {
      y[j] -= self.lu_l[i * n + j] * y[i]
    }
    j -= 1
  }
  let tmp = Array::makei(n, fn(i) { y[self.bk_inv_perm[i]] })
  Array::makei(n, fn(i) { tmp[self.symbolic.inv_perm[i]] })
}

///|
fn swap_sym(
  dense : Array[Double],
  l_mat : Array[Double],
  perm : Array[Int32],
  n : Int32,
  p : Int32,
  q : Int32,
) -> Unit {
  if p == q {
    return
  }
  let tmp_p = perm[p]
  perm[p] = perm[q]
  perm[q] = tmp_p
  for j = 0; j < n; j = j + 1 {
    let t = dense[p * n + j]
    dense[p * n + j] = dense[q * n + j]
    dense[q * n + j] = t
  }
  for i = 0; i < n; i = i + 1 {
    let t = dense[i * n + p]
    dense[i * n + p] = dense[i * n + q]
    dense[i * n + q] = t
  }
  let limit = if p < q { p } else { q }
  for j = 0; j < limit; j = j + 1 {
    let t = l_mat[p * n + j]
    l_mat[p * n + j] = l_mat[q * n + j]
    l_mat[q * n + j] = t
  }
}
