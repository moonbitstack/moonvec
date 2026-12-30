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
    Sqd => self.solve_sqd(y, b)
    Sid => self.solve_sid(y, b)
    Lu => self.solve_lu(y, b)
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
