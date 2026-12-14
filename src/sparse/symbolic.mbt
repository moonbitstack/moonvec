// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Elimination tree `parent[j]` (`-1` for roots) of a symmetric upper-triangular CSC structure.
pub fn etree(
  n : Int32,
  col_ptr : Array[Int32],
  row_idx : Array[Int32],
) -> Array[Int32] {
  let parent = Array::make(n, -1)
  let ancestor = Array::make(n, -1)
  for k = 0; k < n; k = k + 1 {
    for p = col_ptr[k]; p < col_ptr[k + 1]; p = p + 1 {
      let mut i = row_idx[p]
      while i != -1 && i < k {
        let next = ancestor[i]
        ancestor[i] = k
        if next == -1 {
          parent[i] = k
        }
        i = next
      }
    }
  }
  parent
}

///|
/// Postorder traversal of an elimination tree `parent`.
pub fn postorder(parent : Array[Int32]) -> Array[Int32] {
  let n = parent.length()
  let children : Array[Array[Int32]] = Array::makei(n, fn(_) { [] })
  let roots : Array[Int32] = []
  for j = 0; j < n; j = j + 1 {
    let p = parent[j]
    if p < 0 || p >= n {
      roots.push(j)
    } else {
      children[p].push(j)
    }
  }
  let order : Array[Int32] = []
  fn dfs(u : Int32) -> Unit {
    for c in children[u] {
      dfs(c)
    }
    order.push(u)
  }
  for r in roots {
    dfs(r)
  }
  order
}

///|
/// Symbolic factorization pattern separated from numeric values so repeated solves on the same
/// sparsity pattern (e.g. interior-point iterations) reuse the symbolic structure with zero
/// re-analysis.
pub struct SymbolicAnalysis {
  n : Int32
  ordering : Ordering
  perm : Array[Int32]
  inv_perm : Array[Int32]
  parent : Array[Int32]
  post : Array[Int32]
  l_col_ptr : Array[Int32]
  l_row_idx : Array[Int32]
  supernodes : Array[(Int32, Int32)]
}

///|
pub fn SymbolicAnalysis::size(self : SymbolicAnalysis) -> Int32 {
  self.n
}

///|
pub fn SymbolicAnalysis::perm(self : SymbolicAnalysis) -> Array[Int32] {
  self.perm.copy()
}

///|
pub fn SymbolicAnalysis::inv_perm(self : SymbolicAnalysis) -> Array[Int32] {
  self.inv_perm.copy()
}

///|
pub fn SymbolicAnalysis::etree(self : SymbolicAnalysis) -> Array[Int32] {
  self.parent.copy()
}

///|
pub fn SymbolicAnalysis::postorder(self : SymbolicAnalysis) -> Array[Int32] {
  self.post.copy()
}

///|
pub fn SymbolicAnalysis::supernodes(
  self : SymbolicAnalysis,
) -> Array[(Int32, Int32)] {
  self.supernodes.copy()
}

///|
pub fn SymbolicAnalysis::nnz_l(self : SymbolicAnalysis) -> Int32 {
  self.l_row_idx.length()
}

///|
/// Computes fill-reducing ordering, elimination tree, exact lower-triangle reachability pattern,
/// and fundamental supernode partition for `a`.
pub fn SymbolicAnalysis::analyze(
  a : Csr,
  ordering~ : Ordering = Amd,
  constraints~ : Array[Int32] = [],
) -> SymbolicAnalysis raise @v.Refused {
  if a.rows != a.cols {
    raise @v.NotSolvable(
      message="sparse symbolic analysis requires a square matrix",
    )
  }
  let n = a.rows
  let perm = order(a, ordering~, constraints~)
  let inv_perm = Array::make(n, 0)
  for k = 0; k < n; k = k + 1 {
    inv_perm[perm[k]] = k
  }
  // Build upper-triangular CSC of P A P^T (symmetrized).
  let upper_rows : Array[Array[Int32]] = Array::makei(n, fn(_) { [] })
  for r = 0; r < n; r = r + 1 {
    let pr = inv_perm[r]
    for p = a.indptr[r]; p < a.indptr[r + 1]; p = p + 1 {
      let pc = inv_perm[a.indices[p]]
      let lo = if pr < pc { pr } else { pc }
      let hi = if pr < pc { pc } else { pr }
      if lo < hi && !upper_rows[hi].contains(lo) {
        upper_rows[hi].push(lo)
      }
    }
  }
  let u_col_ptr = Array::make(n + 1, 0)
  let u_row_idx : Array[Int32] = []
  for j = 0; j < n; j = j + 1 {
    upper_rows[j].sort()
    for r in upper_rows[j] {
      u_row_idx.push(r)
    }
    u_col_ptr[j + 1] = u_row_idx.length()
  }
  let parent = etree(n, u_col_ptr, u_row_idx)
  let post = postorder(parent)
  // Symbolic lower-triangle reachability: L[:, j] contains rows i > j reachable in L.
  let l_cols : Array[Array[Int32]] = Array::makei(n, fn(_) { [] })
  let mark = Array::make(n, -1)
  for j = 0; j < n; j = j + 1 {
    mark[j] = j
    // Direct upper-triangle entries (k < j) contribute row j to column k.
    for p = u_col_ptr[j]; p < u_col_ptr[j + 1]; p = p + 1 {
      let mut k = u_row_idx[p]
      while k != -1 && k < j && mark[k] != j {
        mark[k] = j
        l_cols[k].push(j)
        k = parent[k]
      }
    }
  }
  let l_col_ptr = Array::make(n + 1, 0)
  let l_row_idx : Array[Int32] = []
  for j = 0; j < n; j = j + 1 {
    l_cols[j].sort()
    for r in l_cols[j] {
      l_row_idx.push(r)
    }
    l_col_ptr[j + 1] = l_row_idx.length()
  }
  // Partition contiguous columns j..j+w into fundamental supernodes when parent[j] == j+1
  // and col(j+1) == col(j) \ {j+1}.
  let supernodes : Array[(Int32, Int32)] = []
  let mut j = 0
  while j < n {
    let start = j
    let mut cur = j
    while cur + 1 < n && parent[cur] == cur + 1 {
      let len_cur = l_col_ptr[cur + 1] - l_col_ptr[cur]
      let len_nxt = l_col_ptr[cur + 2] - l_col_ptr[cur + 1]
      if len_cur == len_nxt + 1 &&
        len_cur > 0 &&
        l_row_idx[l_col_ptr[cur]] == cur + 1 {
        let mut same = true
        for t = 0; t < len_nxt; t = t + 1 {
          if l_row_idx[l_col_ptr[cur] + 1 + t] !=
            l_row_idx[l_col_ptr[cur + 1] + t] {
            same = false
            break
          }
        }
        if same {
          cur += 1
          continue
        }
      }
      break
    }
    supernodes.push((start, cur + 1))
    j = cur + 1
  }
  {
    n,
    ordering,
    perm,
    inv_perm,
    parent,
    post,
    l_col_ptr,
    l_row_idx,
    supernodes,
  }
}
