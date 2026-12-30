// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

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
/// Dual-threshold Incomplete LU factorization (`ILUT(drop_tol, fill_factor)`, Saad 1994).
pub struct Ilut {
  rows : Int32
  l_rows : Array[Array[(Int32, Double)]]
  u_rows : Array[Array[(Int32, Double)]]
  u_diag : Array[Double]
}

///|
pub fn Ilut::build(
  a : Csr,
  drop_tol~ : Double = 1.0e-4,
  fill_factor~ : Int32 = 10,
) -> Ilut {
  let n = a.rows
  let l_rows : Array[Array[(Int32, Double)]] = Array::makei(n, fn(_) { [] })
  let u_rows : Array[Array[(Int32, Double)]] = Array::makei(n, fn(_) { [] })
  let u_diag = Array::make(n, 1.0)
  let p_keep = if fill_factor > 0 { fill_factor } else { 1 }
  for i = 0; i < n; i = i + 1 {
    let w : Map[Int32, Double] = Map([])
    let mut row_norm = 0.0
    for ptr = a.indptr[i]; ptr < a.indptr[i + 1]; ptr = ptr + 1 {
      let c = a.indices[ptr]
      let v = a.data[ptr]
      w[c] = w.get_or_default(c, 0.0) + v
      row_norm += v.abs()
    }
    let thresh = drop_tol * row_norm
    let l_cand : Array[(Int32, Double)] = []
    // Process lower columns k < i in increasing order.
    let k_list : Array[Int32] = []
    for kv in w {
      if kv.0 < i {
        k_list.push(kv.0)
      }
    }
    k_list.sort()
    let mut ki = 0
    while ki < k_list.length() {
      let k = k_list[ki]
      ki += 1
      let wk = w.get_or_default(k, 0.0)
      let dk = u_diag[k]
      if dk.abs() <= 1.0e-30 {
        continue
      }
      let mult = wk / dk
      if mult.abs() <= thresh {
        continue
      }
      l_cand.push((k, mult))
      for pair in u_rows[k] {
        let j = pair.0
        let val = w.get_or_default(j, 0.0) - mult * pair.1
        w[j] = val
        if j < i && !k_list.contains(j) {
          k_list.push(j)
          k_list.sort()
        }
      }
    }
    // Keep up to p_keep largest entries in L row.
    l_cand.sort_by(fn(x, y) { y.1.abs().compare(x.1.abs()) })
    let l_len = if l_cand.length() < p_keep { l_cand.length() } else { p_keep }
    let l_kept = Array::makei(l_len, fn(idx) { l_cand[idx] })
    l_kept.sort_by(fn(x, y) { x.0.compare(y.0) })
    l_rows[i] = l_kept
    let diag_v = w.get_or_default(i, 0.0)
    u_diag[i] = if diag_v.abs() > 1.0e-30 { diag_v } else { 1.0 }
    let u_cand : Array[(Int32, Double)] = []
    for kv in w {
      if kv.0 > i && kv.1.abs() > thresh {
        u_cand.push((kv.0, kv.1))
      }
    }
    u_cand.sort_by(fn(x, y) { y.1.abs().compare(x.1.abs()) })
    let u_len = if u_cand.length() < p_keep { u_cand.length() } else { p_keep }
    let u_kept = Array::makei(u_len, fn(idx) { u_cand[idx] })
    u_kept.sort_by(fn(x, y) { x.0.compare(y.0) })
    u_rows[i] = u_kept
    let _ = k_list
  }
  { rows: n, l_rows, u_rows, u_diag, }
}

///|
pub impl Preconditioner for Ilut with fn apply(self, r) {
  let n = self.rows
  let y = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let mut s = r[i]
    for pair in self.l_rows[i] {
      s -= pair.1 * y[pair.0]
    }
    y[i] = s
  }
  let x = Array::make(n, 0.0)
  let mut i = n - 1
  while i >= 0 {
    let mut s = y[i]
    for pair in self.u_rows[i] {
      s -= pair.1 * x[pair.0]
    }
    x[i] = s / self.u_diag[i]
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
