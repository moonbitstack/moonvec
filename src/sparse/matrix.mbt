// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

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
/// High-precision residual `r = b - A * x` accumulated in `@fp.F128` (quad precision).
pub fn residual_f128(
  a : Csr,
  x : ArrayView[Double],
  b : ArrayView[Double],
) -> Array[Double] {
  Array::makei(a.rows, fn(r) {
    let mut acc = @fp.F128::of_f64(b[r])
    for p = a.indptr[r]; p < a.indptr[r + 1]; p = p + 1 {
      let term = @fp.F128::of_f64(a.data[p]) * @fp.F128::of_f64(x[a.indices[p]])
      acc = acc - term
    }
    acc.to_f64()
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
