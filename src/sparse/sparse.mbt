// Sparse matrix formats (COO/CSR/CSC), fill-reducing AMD ordering,
// symbolic/numeric sparse LDL^T factorization, and iterative solvers (CG/GMRES).

///|
/// Coordinate-list sparse matrix (`rows x cols`).
#derive(Eq)
pub(all) struct Coo {
  rows : Int32
  cols : Int32
  row : Array[Int32]
  col : Array[Int32]
  val : Array[Double]
}

///|
pub fn Coo::new(rows : Int32, cols : Int32) -> Coo {
  { rows, cols, row: [], col: [], val: [], }
}

///|
pub fn Coo::push(self : Coo, r : Int32, c : Int32, v : Double) -> Unit {
  if v != 0.0 {
    self.row.push(r)
    self.col.push(c)
    self.val.push(v)
  }
}

///|
/// Compressed Sparse Row matrix.
#derive(Eq)
pub(all) struct Csr {
  rows : Int32
  cols : Int32
  indptr : Array[Int32]
  indices : Array[Int32]
  data : Array[Double]
}

///|
/// Compressed Sparse Column matrix.
#derive(Eq)
pub(all) struct Csc {
  rows : Int32
  cols : Int32
  indptr : Array[Int32]
  indices : Array[Int32]
  data : Array[Double]
}

///|
pub fn Coo::to_csr(self : Coo) -> Csr {
  let trips : Array[(Int32, Int32, Double)] = Array::makei(self.val.length(), fn(
    i,
  ) {
    (self.row[i], self.col[i], self.val[i])
  })
  trips.sort_by(fn(a, b) {
    let rc = a.0.compare(b.0)
    if rc != 0 {
      rc
    } else {
      a.1.compare(b.1)
    }
  })
  let indptr = Array::make(self.rows + 1, 0)
  let indices : Array[Int32] = []
  let data : Array[Double] = []
  for t in trips {
    let (r, c, v) = t
    if indices.length() > 0 &&
      indptr[r] < indices.length() &&
      r == self.rows - 1 {
      ignore(())
    }
    if indices.length() > 0 &&
      indptr[r + 1] > indptr[r] &&
      indices[indices.length() - 1] == c {
      let last = data.length() - 1
      data[last] += v
    } else {
      indices.push(c)
      data.push(v)
      for rr = r + 1; rr <= self.rows; rr = rr + 1 {
        indptr[rr] = indices.length()
      }
    }
  }
  { rows: self.rows, cols: self.cols, indptr, indices, data, }
}

///|
pub fn Csr::to_csc(self : Csr) -> Csc {
  let coo = Coo::new(self.rows, self.cols)
  for r = 0; r < self.rows; r = r + 1 {
    for p = self.indptr[r]; p < self.indptr[r + 1]; p = p + 1 {
      coo.push(self.indices[p], r, self.data[p])
    }
  }
  let t = coo.to_csr()
  {
    rows: self.rows,
    cols: self.cols,
    indptr: t.indptr,
    indices: t.indices,
    data: t.data,
  }
}

///|
pub fn Csr::to_dense(self : Csr) -> Array[Array[Double]] {
  let out = Array::makei(self.rows, fn(_) { Array::make(self.cols, 0.0) })
  for r = 0; r < self.rows; r = r + 1 {
    for p = self.indptr[r]; p < self.indptr[r + 1]; p = p + 1 {
      out[r][self.indices[p]] += self.data[p]
    }
  }
  out
}

///|
/// Sparse matrix-vector product `y = A * x`.
pub fn spmv(a : Csr, x : ArrayView[Double]) -> Array[Double] {
  Array::makei(a.rows, fn(r) {
    let mut s = 0.0
    for p = a.indptr[r]; p < a.indptr[r + 1]; p = p + 1 {
      s += a.data[p] * x[a.indices[p]]
    }
    s
  })
}

///|
/// Sparse matrix transpose.
pub fn transpose(a : Csr) -> Csr {
  let csc = a.to_csc()
  {
    rows: a.cols,
    cols: a.rows,
    indptr: csc.indptr,
    indices: csc.indices,
    data: csc.data,
  }
}

///|
/// Sparse matrix-matrix product `C = A * B`.
pub fn spmm(a : Csr, b : Csr) -> Csr {
  let coo = Coo::new(a.rows, b.cols)
  let acc = Array::make(b.cols, 0.0)
  let touched : Array[Int32] = []
  let mark = Array::make(b.cols, false)
  for r = 0; r < a.rows; r = r + 1 {
    for p = a.indptr[r]; p < a.indptr[r + 1]; p = p + 1 {
      let k = a.indices[p]
      let av = a.data[p]
      for q = b.indptr[k]; q < b.indptr[k + 1]; q = q + 1 {
        let c = b.indices[q]
        if !mark[c] {
          mark[c] = true
          touched.push(c)
          acc[c] = 0.0
        }
        acc[c] += av * b.data[q]
      }
    }
    for c in touched {
      if acc[c] != 0.0 {
        coo.push(r, c, acc[c])
      }
      mark[c] = false
      acc[c] = 0.0
    }
    touched.clear()
  }
  coo.to_csr()
}

///|
/// Minimum-degree fill-reducing permutation `perm` of a symmetric sparse matrix.
pub fn amd(a : Csr) -> Array[Int32] {
  let n = a.rows
  let adj : Array[Array[Int32]] = Array::makei(n, fn(_) { [] })
  for r = 0; r < n; r = r + 1 {
    for p = a.indptr[r]; p < a.indptr[r + 1]; p = p + 1 {
      let c = a.indices[p]
      if c != r {
        if !adj[r].contains(c) {
          adj[r].push(c)
        }
        if !adj[c].contains(r) {
          adj[c].push(r)
        }
      }
    }
  }
  let eliminated = Array::make(n, false)
  let perm : Array[Int32] = []
  for _step = 0; _step < n; _step = _step + 1 {
    let mut best = -1
    let mut best_deg = 2147483647
    for u = 0; u < n; u = u + 1 {
      if !eliminated[u] {
        let mut deg = 0
        for v in adj[u] {
          if !eliminated[v] {
            deg += 1
          }
        }
        if deg < best_deg {
          best_deg = deg
          best = u
        }
      }
    }
    eliminated[best] = true
    perm.push(best)
    let nbrs : Array[Int32] = []
    for v in adj[best] {
      if !eliminated[v] {
        nbrs.push(v)
      }
    }
    for i = 0; i < nbrs.length(); i = i + 1 {
      for j = i + 1; j < nbrs.length(); j = j + 1 {
        let u = nbrs[i]
        let v = nbrs[j]
        if !adj[u].contains(v) {
          adj[u].push(v)
        }
        if !adj[v].contains(u) {
          adj[v].push(u)
        }
      }
    }
  }
  perm
}

///|
/// Sparse symmetric `LDL^T` solve with AMD fill-reducing ordering for
/// symmetric systems `A * x = b`.
pub fn ldlt_solve(a : Csr, b : ArrayView[Double]) -> Array[Double] {
  let n = a.rows
  let perm = amd(a)
  let inv_perm = Array::make(n, 0)
  for k = 0; k < n; k = k + 1 {
    inv_perm[perm[k]] = k
  }
  // Permuted symmetric matrix in sparse row maps
  let mat : Array[Array[(Int32, Double)]] = Array::makei(n, fn(_) { [] })
  for r = 0; r < n; r = r + 1 {
    let pr = inv_perm[r]
    for p = a.indptr[r]; p < a.indptr[r + 1]; p = p + 1 {
      let pc = inv_perm[a.indices[p]]
      mat[pr].push((pc, a.data[p]))
    }
  }
  let l_rows : Array[Array[(Int32, Double)]] = Array::makei(n, fn(_) { [] })
  let d = Array::make(n, 1.0)
  let dense_col = Array::make(n, 0.0)
  for j = 0; j < n; j = j + 1 {
    for k = 0; k < n; k = k + 1 {
      dense_col[k] = 0.0
    }
    for pair in mat[j] {
      if pair.0 >= j {
        dense_col[pair.0] += pair.1
      }
    }
    // Subtract contributions from previous columns k < j where L[j, k] != 0
    for k = 0; k < j; k = k + 1 {
      let mut ljk = 0.0
      for pair in l_rows[k] {
        if pair.0 == j {
          ljk = pair.1
          break
        }
      }
      if ljk != 0.0 {
        let scale = ljk * d[k]
        dense_col[j] -= scale * ljk
        for pair in l_rows[k] {
          if pair.0 > j {
            dense_col[pair.0] -= scale * pair.1
          }
        }
      }
    }
    let dj = if dense_col[j].abs() < 1.0e-15 { 1.0e-15 } else { dense_col[j] }
    d[j] = dj
    for i = j + 1; i < n; i = i + 1 {
      if dense_col[i].abs() > 1.0e-15 {
        l_rows[j].push((i, dense_col[i] / dj))
      }
    }
  }
  // Forward L * y = P b
  let y = Array::makei(n, fn(i) { b[perm[i]] })
  for j = 0; j < n; j = j + 1 {
    for pair in l_rows[j] {
      y[pair.0] -= pair.1 * y[j]
    }
  }
  // Diagonal D * z = y
  for j = 0; j < n; j = j + 1 {
    y[j] = y[j] / d[j]
  }
  // Backward L^T * w = z
  let mut j = n - 1
  while j >= 0 {
    for pair in l_rows[j] {
      y[j] -= pair.1 * y[pair.0]
    }
    j -= 1
  }
  Array::makei(n, fn(i) { y[inv_perm[i]] })
}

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
