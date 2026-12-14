// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Sparse direct factorization variant.
#derive(Eq, @debug.Debug)
pub(all) enum FactorKind {
  /// Symmetric positive definite supernodal/simplicial Cholesky (`L L^T`).
  Spd
  /// Symmetric quasi-definite static-pivoted `L D L^T` (preserves inertia).
  Sqd
  /// Symmetric indefinite Bunch-Kaufman `L D L^T` with `1x1` and `2x2` pivots.
  Sid
  /// General non-symmetric sparse `L U` with partial pivoting.
  Lu
}

///|
/// Reusable numeric factorization linked to a `SymbolicAnalysis`.
///
/// Calling `refactor(a)` on matrices with the same sparsity pattern reuses preallocated
/// factor buffers without reallocating for `Spd` / `Sqd`.
pub struct NumericFactor {
  symbolic : SymbolicAnalysis
  kind : FactorKind
  static_reg : Double
  l_val : Array[Double]
  d_diag : Array[Double]
  d_sub : Array[Double]
  piv_size : Array[Int32]
  bk_perm : Array[Int32]
  bk_inv_perm : Array[Int32]
  lu_l : Array[Double]
  lu_u : Array[Double]
  lu_row_perm : Array[Int32]
  work : Array[Double]
  rhs_work : Array[Double]
}

///|
pub fn NumericFactor::factor(
  symbolic : SymbolicAnalysis,
  a : Csr,
  kind~ : FactorKind = Sqd,
  static_reg~ : Double = 1.0e-12,
) -> NumericFactor raise @v.Refused {
  let n = symbolic.n
  if a.rows != n || a.cols != n {
    raise @v.ShapeMismatch(want=[n, n], got=[a.rows, a.cols])
  }
  let nnz_l = symbolic.nnz_l()
  let nf : NumericFactor = {
    symbolic,
    kind,
    static_reg,
    l_val: Array::make(nnz_l, 0.0),
    d_diag: Array::make(n, 1.0),
    d_sub: Array::make(n, 0.0),
    piv_size: Array::make(n, 1),
    bk_perm: Array::makei(n, fn(i) { i }),
    bk_inv_perm: Array::makei(n, fn(i) { i }),
    lu_l: Array::make(if kind is Lu { n * n } else { 0 }, 0.0),
    lu_u: Array::make(if kind is Lu { n * n } else { 0 }, 0.0),
    lu_row_perm: Array::makei(n, fn(i) { i }),
    work: Array::make(n, 0.0),
    rhs_work: Array::make(n, 0.0),
  }
  nf.refactor(a)
  nf
}

///|
pub fn NumericFactor::refactor(
  self : NumericFactor,
  a : Csr,
) -> Unit raise @v.Refused {
  let n = self.symbolic.n
  if a.rows != n || a.cols != n {
    raise @v.ShapeMismatch(want=[n, n], got=[a.rows, a.cols])
  }
  match self.kind {
    Spd => self.factor_spd(a)
    Sqd => self.factor_sqd(a)
    Sid => self.factor_sid(a)
    Lu => self.factor_lu(a)
  }
}

///|
fn find_l_slot(
  l_col_ptr : Array[Int32],
  l_row_idx : Array[Int32],
  col : Int32,
  row : Int32,
) -> Int32 {
  let mut lo = l_col_ptr[col]
  let mut hi = l_col_ptr[col + 1] - 1
  while lo <= hi {
    let mid = (lo + hi) / 2
    let r = l_row_idx[mid]
    if r == row {
      return mid
    } else if r < row {
      lo = mid + 1
    } else {
      hi = mid - 1
    }
  }
  -1
}

///|
fn NumericFactor::load_permuted_lower_col(
  self : NumericFactor,
  a : Csr,
  j : Int32,
) -> Unit {
  let n = self.symbolic.n
  let inv = self.symbolic.inv_perm
  for k = 0; k < n; k = k + 1 {
    self.work[k] = 0.0
  }
  let orig_j = self.symbolic.perm[j]
  for p = a.indptr[orig_j]; p < a.indptr[orig_j + 1]; p = p + 1 {
    let pi = inv[a.indices[p]]
    if pi >= j {
      self.work[pi] += a.data[p]
    }
  }
}

///|
fn NumericFactor::factor_spd(
  self : NumericFactor,
  a : Csr,
) -> Unit raise @v.Refused {
  let n = self.symbolic.n
  let l_ptr = self.symbolic.l_col_ptr
  let l_row = self.symbolic.l_row_idx
  for i = 0; i < self.l_val.length(); i = i + 1 {
    self.l_val[i] = 0.0
  }
  // Left-looking supernodal/simplicial Cholesky over preallocated l_val & d_diag.
  for sn in self.symbolic.supernodes {
    let (s_start, s_end) = sn
    for j = s_start; j < s_end; j = j + 1 {
      self.load_permuted_lower_col(a, j)
      for k = 0; k < j; k = k + 1 {
        let slot = find_l_slot(l_ptr, l_row, k, j)
        if slot >= 0 {
          let ljk = self.l_val[slot]
          if ljk != 0.0 {
            self.work[j] -= ljk * ljk
            for p = slot + 1; p < l_ptr[k + 1]; p = p + 1 {
              self.work[l_row[p]] -= ljk * self.l_val[p]
            }
          }
        }
      }
      let diag = self.work[j]
      if diag <= 0.0 {
        raise @v.NotSolvable(
          message="sparse Spd matrix is not positive definite at column " +
            j.to_string(),
        )
      }
      let d_sqrt = diag.sqrt()
      self.d_diag[j] = d_sqrt
      for p = l_ptr[j]; p < l_ptr[j + 1]; p = p + 1 {
        let r = l_row[p]
        self.l_val[p] = self.work[r] / d_sqrt
      }
    }
  }
  ignore(n)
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
fn NumericFactor::factor_sid(
  self : NumericFactor,
  a : Csr,
) -> Unit raise @v.Refused {
  // Symmetric indefinite Bunch-Kaufman L D L^T with 1x1 and 2x2 pivots.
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
  // Reuse l_val/lu_l style dense lower triangle in lu_l (resize if needed? No, use dense work? Wait: allocate local or store in d_diag/d_sub + bk_perm + dense l_val? Wait: for Sid let's store L in a flat array or l_val? Let's check lu_l size: for Sid we can keep an internal array or preallocate!).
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

///|
fn NumericFactor::factor_lu(
  self : NumericFactor,
  a : Csr,
) -> Unit raise @v.Refused {
  let n = self.symbolic.n
  for i = 0; i < n * n; i = i + 1 {
    self.lu_l[i] = 0.0
    self.lu_u[i] = 0.0
  }
  for i = 0; i < n; i = i + 1 {
    self.lu_row_perm[i] = i
    self.lu_l[i * n + i] = 1.0
  }
  for r = 0; r < n; r = r + 1 {
    let orig_r = self.symbolic.perm[r]
    for p = a.indptr[orig_r]; p < a.indptr[orig_r + 1]; p = p + 1 {
      let c = self.symbolic.inv_perm[a.indices[p]]
      self.lu_u[r * n + c] += a.data[p]
    }
  }
  for k = 0; k < n; k = k + 1 {
    let mut piv = k
    let mut best = self.lu_u[k * n + k].abs()
    for r = k + 1; r < n; r = r + 1 {
      let v = self.lu_u[r * n + k].abs()
      if v > best {
        best = v
        piv = r
      }
    }
    if best == 0.0 {
      raise @v.NotSolvable(message="sparse Lu matrix is singular")
    }
    if piv != k {
      let tp = self.lu_row_perm[k]
      self.lu_row_perm[k] = self.lu_row_perm[piv]
      self.lu_row_perm[piv] = tp
      for c = 0; c < n; c = c + 1 {
        let tu = self.lu_u[k * n + c]
        self.lu_u[k * n + c] = self.lu_u[piv * n + c]
        self.lu_u[piv * n + c] = tu
      }
      for c = 0; c < k; c = c + 1 {
        let tl = self.lu_l[k * n + c]
        self.lu_l[k * n + c] = self.lu_l[piv * n + c]
        self.lu_l[piv * n + c] = tl
      }
    }
    let diag = self.lu_u[k * n + k]
    for r = k + 1; r < n; r = r + 1 {
      let fac = self.lu_u[r * n + k] / diag
      self.lu_l[r * n + k] = fac
      self.lu_u[r * n + k] = 0.0
      for c = k + 1; c < n; c = c + 1 {
        self.lu_u[r * n + c] -= fac * self.lu_u[k * n + c]
      }
    }
  }
}

///|
/// Solves `A x = b` using the precomputed numeric factorization.
pub fn NumericFactor::solve(
  self : NumericFactor,
  b : ArrayView[Double],
) -> Array[Double] raise @v.Refused {
  let n = self.symbolic.n
  if b.length() != n {
    raise @v.ShapeMismatch(want=[n], got=[b.length()])
  }
  let y = self.rhs_work
  match self.kind {
    Spd => {
      let l_ptr = self.symbolic.l_col_ptr
      let l_row = self.symbolic.l_row_idx
      for i = 0; i < n; i = i + 1 {
        y[i] = b[self.symbolic.perm[i]]
      }
      for j = 0; j < n; j = j + 1 {
        y[j] = y[j] / self.d_diag[j]
        for p = l_ptr[j]; p < l_ptr[j + 1]; p = p + 1 {
          y[l_row[p]] -= self.l_val[p] * y[j]
        }
      }
      let mut j = n - 1
      while j >= 0 {
        for p = l_ptr[j]; p < l_ptr[j + 1]; p = p + 1 {
          y[j] -= self.l_val[p] * y[l_row[p]]
        }
        y[j] = y[j] / self.d_diag[j]
        j -= 1
      }
      Array::makei(n, fn(i) { y[self.symbolic.inv_perm[i]] })
    }
    Sqd => {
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
    Sid => {
      for i = 0; i < n; i = i + 1 {
        y[i] = b[self.symbolic.perm[self.bk_perm[i]]]
      }
      // Forward L y = P b
      for k = 0; k < n; k = k + 1 {
        for i = k + 1; i < n; i = i + 1 {
          y[i] -= self.lu_l[i * n + k] * y[k]
        }
      }
      // Block diagonal D z = y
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
      // Backward L^T w = z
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
    Lu => {
      for i = 0; i < n; i = i + 1 {
        y[i] = b[self.symbolic.perm[self.lu_row_perm[i]]]
      }
      for r = 1; r < n; r = r + 1 {
        for c = 0; c < r; c = c + 1 {
          y[r] -= self.lu_l[r * n + c] * y[c]
        }
      }
      let mut r = n - 1
      while r >= 0 {
        for c = r + 1; c < n; c = c + 1 {
          y[r] -= self.lu_u[r * n + c] * y[c]
        }
        y[r] = y[r] / self.lu_u[r * n + r]
        r -= 1
      }
      Array::makei(n, fn(i) { y[self.symbolic.inv_perm[i]] })
    }
  }
}

///|
/// Convenience symmetric `LDL^T` solve with AMD fill-reducing ordering.
pub fn ldlt_solve(a : Csr, b : ArrayView[Double]) -> Array[Double] {
  let sym = SymbolicAnalysis::analyze(a, ordering=Amd) catch {
    err => abort(err.message())
  }
  let nf = NumericFactor::factor(sym, a, kind=Sqd, static_reg=1.0e-15) catch {
    err => abort(err.message())
  }
  nf.solve(b) catch {
    err => abort(err.message())
  }
}
