// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Fill-reducing permutation strategies.
#derive(Eq, @debug.Debug)
pub(all) enum Ordering {
  Natural
  Amd
  Camd
  Colamd
  Csymamd
  NestedDissection
}

///|
fn build_sym_adj(a : Csr) -> Array[Array[Int32]] {
  let n = a.rows
  let adj : Array[Array[Int32]] = Array::makei(n, fn(_) { [] })
  for r = 0; r < n; r = r + 1 {
    for p = a.indptr[r]; p < a.indptr[r + 1]; p = p + 1 {
      let c = a.indices[p]
      if c != r && c >= 0 && c < n {
        if !adj[r].contains(c) {
          adj[r].push(c)
        }
        if !adj[c].contains(r) {
          adj[c].push(r)
        }
      }
    }
  }
  adj
}

///|
fn run_min_degree(
  n : Int32,
  adj : Array[Array[Int32]],
  constraints : Array[Int32],
) -> Array[Int32] {
  let eliminated = Array::make(n, false)
  let perm : Array[Int32] = []
  let has_constraints = constraints.length() == n && n > 0
  for _step = 0; _step < n; _step = _step + 1 {
    let mut min_group = 2147483647
    if has_constraints {
      for u = 0; u < n; u = u + 1 {
        if !eliminated[u] && constraints[u] < min_group {
          min_group = constraints[u]
        }
      }
    }
    let mut best = -1
    let mut best_deg = 2147483647
    for u = 0; u < n; u = u + 1 {
      if !eliminated[u] && (!has_constraints || constraints[u] == min_group) {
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
/// Minimum-degree fill-reducing permutation `perm` of a symmetric sparse matrix.
pub fn amd(a : Csr) -> Array[Int32] {
  run_min_degree(a.rows, build_sym_adj(a), [])
}

///|
/// Constrained Approximate Minimum Degree ordering (`constraints[i]` orders elimination groups).
pub fn camd(a : Csr, constraints~ : Array[Int32] = []) -> Array[Int32] {
  run_min_degree(a.rows, build_sym_adj(a), constraints)
}

///|
/// Column Approximate Minimum Degree ordering on the column intersection graph of `A` (`A^T A`).
pub fn colamd(a : Csr) -> Array[Int32] {
  let m = a.rows
  let n = a.cols
  let adj : Array[Array[Int32]] = Array::makei(n, fn(_) { [] })
  for r = 0; r < m; r = r + 1 {
    let start = a.indptr[r]
    let stop = a.indptr[r + 1]
    for p = start; p < stop; p = p + 1 {
      let c1 = a.indices[p]
      for q = p + 1; q < stop; q = q + 1 {
        let c2 = a.indices[q]
        if c1 != c2 {
          if !adj[c1].contains(c2) {
            adj[c1].push(c2)
          }
          if !adj[c2].contains(c1) {
            adj[c2].push(c1)
          }
        }
      }
    }
  }
  run_min_degree(n, adj, [])
}

///|
/// Constrained symmetric AMD on `A + A^T`.
pub fn csymamd(a : Csr, constraints~ : Array[Int32] = []) -> Array[Int32] {
  camd(a, constraints~)
}

///|
/// Recursive BFS level-set vertex-separator Nested Dissection ordering.
pub fn nested_dissection(a : Csr) -> Array[Int32] {
  let n = a.rows
  let adj = build_sym_adj(a)
  let nodes = Array::makei(n, fn(i) { i })
  let out : Array[Int32] = []
  nd_recurse(adj, nodes, n, out)
  out
}

///|
fn nd_recurse(
  adj : Array[Array[Int32]],
  nodes : Array[Int32],
  n : Int32,
  out : Array[Int32],
) -> Unit {
  if nodes.length() <= 6 {
    for u in nodes {
      out.push(u)
    }
    return
  }
  let in_sub = Array::make(n, false)
  for u in nodes {
    in_sub[u] = true
  }
  // Pick a pseudo-peripheral start node (lowest degree in subgraph).
  let mut start = nodes[0]
  let mut min_deg = 2147483647
  for u in nodes {
    let mut deg = 0
    for v in adj[u] {
      if in_sub[v] {
        deg += 1
      }
    }
    if deg < min_deg {
      min_deg = deg
      start = u
    }
  }
  // BFS from start to build level order.
  let visited = Array::make(n, false)
  let bfs : Array[Int32] = [start]
  visited[start] = true
  let mut head = 0
  while head < bfs.length() {
    let u = bfs[head]
    head += 1
    for v in adj[u] {
      if in_sub[v] && !visited[v] {
        visited[v] = true
        bfs.push(v)
      }
    }
  }
  // Add any disconnected nodes.
  for u in nodes {
    if !visited[u] {
      visited[u] = true
      bfs.push(u)
    }
  }
  let half = bfs.length() / 2
  let left_mark = Array::make(n, false)
  for i = 0; i < half; i = i + 1 {
    left_mark[bfs[i]] = true
  }
  let left : Array[Int32] = []
  let right : Array[Int32] = []
  let sep : Array[Int32] = []
  for i = 0; i < bfs.length(); i = i + 1 {
    let u = bfs[i]
    if left_mark[u] {
      let mut touches_right = false
      for v in adj[u] {
        if in_sub[v] && !left_mark[v] {
          touches_right = true
          break
        }
      }
      if touches_right {
        sep.push(u)
      } else {
        left.push(u)
      }
    } else {
      right.push(u)
    }
  }
  if left.is_empty() || right.is_empty() {
    for u in bfs {
      out.push(u)
    }
    return
  }
  nd_recurse(adj, left, n, out)
  nd_recurse(adj, right, n, out)
  for u in sep {
    out.push(u)
  }
}

///|
/// Computes a fill-reducing permutation using the selected `Ordering`.
pub fn order(
  a : Csr,
  ordering~ : Ordering = Amd,
  constraints~ : Array[Int32] = [],
) -> Array[Int32] {
  match ordering {
    Natural => Array::makei(a.rows, fn(i) { i })
    Amd => amd(a)
    Camd => camd(a, constraints~)
    Colamd => colamd(a)
    Csymamd => csymamd(a, constraints~)
    NestedDissection => nested_dissection(a)
  }
}
