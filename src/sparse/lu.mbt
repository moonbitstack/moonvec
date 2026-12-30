// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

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
fn NumericFactor::solve_lu(
  self : NumericFactor,
  y : Array[Double],
  b : ArrayView[Double],
) -> Array[Double] {
  let n = self.symbolic.n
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
