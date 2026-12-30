// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// DiskANN `Vamana` single-layer navigable graph index (Subramanya et al., NeurIPS 2019).
///
/// Builds a low-diameter single-layer graph via two-pass alpha-RNG `RobustPrune` (first pass
/// `alpha = 1.0`, second pass `alpha >= 1.2`) starting from the dataset medoid.
pub struct Vamana {
  metric : Metric
  r : Int32
  l_build : Int32
  l_search : Int32
  alpha : Double
  mut medoid : Int32
  vecs : Array[Array[Double]]
  links : Array[Array[Int32]]
  deleted : Array[Bool]
}

///|
pub fn Vamana::new(
  metric~ : Metric = L2,
  r~ : Int32 = 16,
  l_build~ : Int32 = 48,
  l_search~ : Int32 = 48,
  alpha~ : Double = 1.2,
) -> Vamana {
  {
    metric,
    r: if r > 1 {
      r
    } else {
      2
    },
    l_build: if l_build > 0 {
      l_build
    } else {
      16
    },
    l_search: if l_search > 0 {
      l_search
    } else {
      16
    },
    alpha: if alpha >= 1.0 {
      alpha
    } else {
      1.0
    },
    medoid: -1,
    vecs: [],
    links: [],
    deleted: [],
  }
}

///|
fn Vamana::greedy_search(
  self : Vamana,
  query : ArrayView[Double],
  l_size : Int32,
  filter_deleted : Bool,
  pred : (Int32) -> Bool,
) -> (Array[(Int32, Double)], Array[Int32]) {
  if self.medoid < 0 {
    return ([], [])
  }
  let n = self.vecs.length()
  let vis = Array::make(n, false)
  let visited_list : Array[Int32] = []
  let d0 = score(self.metric, query, self.vecs[self.medoid][:])
  let pool : Array[(Int32, Double)] = [(self.medoid, d0)]
  let expanded = Array::make(n, false)
  vis[self.medoid] = true
  visited_list.push(self.medoid)
  while true {
    let mut best_idx = -1
    let mut best_d = 1.0e300
    for i = 0; i < pool.length(); i = i + 1 {
      let id = pool[i].0
      if !expanded[id] && pool[i].1 < best_d {
        best_d = pool[i].1
        best_idx = id
      }
    }
    if best_idx < 0 {
      break
    }
    expanded[best_idx] = true
    for nb in self.links[best_idx] {
      if !vis[nb] {
        vis[nb] = true
        visited_list.push(nb)
        let d = score(self.metric, query, self.vecs[nb][:])
        pool.push((nb, d))
      }
    }
    pool.sort_by(fn(a, b) { a.1.compare(b.1) })
    if pool.length() > l_size {
      while pool.length() > l_size {
        let _ = pool.pop()
      }
    }
  }
  let res : Array[(Int32, Double)] = []
  for pair in pool {
    if (!filter_deleted || !self.deleted[pair.0]) && pred(pair.0) {
      res.push(pair)
    }
  }
  (res, visited_list)
}

///|
/// DiskANN `RobustPrune(p, candidates, alpha, R)`.
fn Vamana::robust_prune(
  self : Vamana,
  p : Int32,
  cands : Array[Int32],
  alpha : Double,
) -> Array[Int32] {
  let pool : Array[(Int32, Double)] = []
  let seen : Map[Int32, Bool] = Map([])
  for c in cands {
    if c != p && !seen.contains(c) {
      seen[c] = true
      pool.push((c, score(self.metric, self.vecs[p][:], self.vecs[c][:])))
    }
  }
  for c in self.links[p] {
    if c != p && !seen.contains(c) {
      seen[c] = true
      pool.push((c, score(self.metric, self.vecs[p][:], self.vecs[c][:])))
    }
  }
  pool.sort_by(fn(a, b) { a.1.compare(b.1) })
  let out : Array[Int32] = []
  let active = Array::make(pool.length(), true)
  for i = 0; i < pool.length(); i = i + 1 {
    if !active[i] {
      continue
    }
    let p_star = pool[i].0
    out.push(p_star)
    if out.length() >= self.r {
      break
    }
    for j = i + 1; j < pool.length(); j = j + 1 {
      if active[j] {
        let pj = pool[j].0
        let d_star_pj = score(
          self.metric,
          self.vecs[p_star][:],
          self.vecs[pj][:],
        )
        if alpha * d_star_pj <= pool[j].1 {
          active[j] = false
        }
      }
    }
  }
  out
}

///|
/// Builds a `Vamana` index with two-pass alpha-RNG pruning (`1.0` then `alpha`).
pub fn Vamana::build(
  vecs : Array[Array[Double]],
  metric~ : Metric = L2,
  r~ : Int32 = 16,
  l_build~ : Int32 = 48,
  l_search~ : Int32 = 48,
  alpha~ : Double = 1.2,
  seed~ : BytesView = b"moonvec-vamana\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"[:],
) -> Vamana {
  let idx = Vamana::new(metric~, r~, l_build~, l_search~, alpha~)
  let n = vecs.length()
  if n == 0 {
    return idx
  }
  for v in vecs {
    idx.vecs.push(v)
    idx.links.push([])
    idx.deleted.push(false)
  }
  // Find medoid closest to arithmetic mean.
  let dim = vecs[0].length()
  let mean = Array::make(dim, 0.0)
  for v in vecs {
    for d = 0; d < dim; d = d + 1 {
      mean[d] += v[d]
    }
  }
  let inv_n = 1.0 / n.to_double()
  for d = 0; d < dim; d = d + 1 {
    mean[d] *= inv_n
  }
  let mut best_m = 0
  let mut best_d = score(metric, mean[:], vecs[0][:])
  for i = 1; i < n; i = i + 1 {
    let d = score(metric, mean[:], vecs[i][:])
    if d < best_d {
      best_d = d
      best_m = i
    }
  }
  idx.medoid = best_m
  // Initialize random out-edges up to degree `r`.
  let rng = @moonrand.seeded(seed)
  let deg = if r < n - 1 { r } else { n - 1 }
  for i = 0; i < n; i = i + 1 {
    while idx.links[i].length() < deg {
      let cand = @moonrand.randint(rng, 0L, n.to_int64() - 1L).to_int()
      if cand != i && !idx.links[i].contains(cand) {
        idx.links[i].push(cand)
      }
    }
  }
  // Two-pass Vamana refinement: alpha = 1.0 then alpha = target.
  for cur_alpha in [1.0, idx.alpha] {
    let order = @moonrand.permutation(rng, n)
    for p in order {
      let (_, visited) = idx.greedy_search(idx.vecs[p][:], idx.l_build, false, fn(
        _,
      ) {
        true
      })
      idx.links[p] = idx.robust_prune(p, visited, cur_alpha)
      for nb in idx.links[p] {
        if !idx.links[nb].contains(p) {
          let expanded = idx.links[nb].copy()
          expanded.push(p)
          if expanded.length() > idx.r {
            idx.links[nb] = idx.robust_prune(nb, expanded, cur_alpha)
          } else {
            idx.links[nb] = expanded
          }
        }
      }
    }
  }
  idx
}

///|
pub fn Vamana::add(self : Vamana, v : Array[Double]) -> Int32 {
  let id = self.vecs.length()
  self.vecs.push(v)
  self.links.push([])
  self.deleted.push(false)
  if self.medoid < 0 {
    self.medoid = id
    return id
  }
  let (_, visited) = self.greedy_search(v[:], self.l_build, false, fn(_) {
    true
  })
  self.links[id] = self.robust_prune(id, visited, self.alpha)
  for nb in self.links[id] {
    if !self.links[nb].contains(id) {
      let expanded = self.links[nb].copy()
      expanded.push(id)
      if expanded.length() > self.r {
        self.links[nb] = self.robust_prune(nb, expanded, self.alpha)
      } else {
        self.links[nb] = expanded
      }
    }
  }
  id
}

///|
pub fn Vamana::remove(self : Vamana, id : Int32) -> Bool {
  if id < 0 || id >= self.deleted.length() || self.deleted[id] {
    return false
  }
  self.deleted[id] = true
  true
}

///|
pub fn Vamana::len(self : Vamana) -> Int32 {
  let mut c = 0
  for d in self.deleted {
    if !d {
      c += 1
    }
  }
  c
}

///|
pub fn Vamana::search_filtered(
  self : Vamana,
  query : ArrayView[Double],
  k : Int32,
  pred : (Int32) -> Bool,
) -> Array[(Int32, Double)] {
  if self.medoid < 0 || k <= 0 {
    return []
  }
  let l = if k > self.l_search { k } else { self.l_search }
  let (res, _) = self.greedy_search(query, l, true, pred)
  let cap = if k < res.length() { k } else { res.length() }
  Array::makei(cap, fn(i) { res[i] })
}

///|
pub fn Vamana::search(
  self : Vamana,
  query : ArrayView[Double],
  k : Int32,
) -> Array[(Int32, Double)] {
  self.search_filtered(query, k, fn(_) { true })
}

///|
pub fn Vamana::encode(self : Vamana) -> Bytes {
  let buf : Array[Byte] = [
    b'V',
    b'A',
    b'M',
    b'A',
    b'\x01',
    metric_code(self.metric),
  ]
  push_i32(buf, self.r)
  push_i32(buf, self.l_search)
  push_i32(buf, self.medoid)
  push_f64(buf, self.alpha)
  push_i32(buf, self.vecs.length())
  for i = 0; i < self.vecs.length(); i = i + 1 {
    buf.push(if self.deleted[i] { b'\x01' } else { b'\x00' })
    push_i32(buf, self.vecs[i].length())
    for x in self.vecs[i] {
      push_f64(buf, x)
    }
    push_i32(buf, self.links[i].length())
    for id in self.links[i] {
      push_i32(buf, id)
    }
  }
  Bytes::from_array(buf[:])
}

///|
pub impl VectorIndex for Vamana with fn add(self, v) {
  Vamana::add(self, v)
}

///|
pub impl VectorIndex for Vamana with fn remove(self, id) {
  Vamana::remove(self, id)
}

///|
pub impl VectorIndex for Vamana with fn search(self, query, k) {
  Vamana::search(self, query, k)
}

///|
pub impl VectorIndex for Vamana with fn search_filtered(self, query, k, pred) {
  Vamana::search_filtered(self, query, k, pred)
}

///|
pub impl VectorIndex for Vamana with fn len(self) {
  Vamana::len(self)
}

///|
pub impl VectorIndex for Vamana with fn encode(self) {
  Vamana::encode(self)
}
