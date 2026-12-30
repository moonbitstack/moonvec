// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// True multi-layer Hierarchical Navigable Small World (`Hnsw`, Malkov & Yashunin TPAMI 2020)
/// with geometric skip-list layers, Algorithm 4 diversity heuristic neighbor pruning, and
/// deterministic `@moonrand` level sampling.
pub struct Hnsw {
  metric : Metric
  m : Int32
  ef_construction : Int32
  ef_search : Int32
  mut max_level : Int32
  mut entry : Int32
  vecs : Array[Array[Double]]
  /// `layers[node][level]` holds neighbor node IDs at that hierarchy level.
  layers : Array[Array[Array[Int32]]]
  deleted : Array[Bool]
  rng : @moonrand.StdRng
}

///|
pub fn Hnsw::new(
  metric~ : Metric = L2,
  m~ : Int32 = 12,
  ef_construction~ : Int32 = 64,
  ef_search~ : Int32 = 32,
  seed~ : BytesView = b"moonvec-hnsw-v2\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"[:],
) -> Hnsw {
  {
    metric,
    m: if m > 1 {
      m
    } else {
      2
    },
    ef_construction: if ef_construction > 0 {
      ef_construction
    } else {
      16
    },
    ef_search: if ef_search > 0 {
      ef_search
    } else {
      16
    },
    max_level: -1,
    entry: -1,
    vecs: [],
    layers: [],
    deleted: [],
    rng: @moonrand.seeded(seed),
  }
}

///|
fn Hnsw::sample_level(self : Hnsw) -> Int32 {
  let ml = 1.0 / @math.ln(self.m.to_double())
  let u = @moonrand.random(self.rng).max(1.0e-12)
  let raw = (-@math.ln(u) * ml).floor().to_int()
  if raw > 16 {
    16
  } else if raw < 0 {
    0
  } else {
    raw
  }
}

///|
/// Greedy single-element descent on one graph layer.
fn Hnsw::search_layer_greedy(
  self : Hnsw,
  query : ArrayView[Double],
  start : Int32,
  level : Int32,
) -> Int32 {
  let mut cur = start
  let mut cur_d = score(self.metric, query, self.vecs[cur][:])
  while true {
    let mut improved = false
    if level < self.layers[cur].length() {
      for nb in self.layers[cur][level] {
        let d = score(self.metric, query, self.vecs[nb][:])
        if d < cur_d {
          cur = nb
          cur_d = d
          improved = true
        }
      }
    }
    if !improved {
      break
    }
  }
  cur
}

///|
/// Beam search on a single HNSW layer returning up to `ef` closest candidates sorted ascending.
fn Hnsw::search_layer(
  self : Hnsw,
  query : ArrayView[Double],
  entry : Int32,
  ef : Int32,
  level : Int32,
  filter_deleted : Bool,
  pred : (Int32) -> Bool,
) -> Array[(Int32, Double)] {
  let n = self.vecs.length()
  let vis = Array::make(n, false)
  let d0 = score(self.metric, query, self.vecs[entry][:])
  vis[entry] = true
  let cands : Array[(Int32, Double)] = [(entry, d0)]
  let res : Array[(Int32, Double)] = if (
      !filter_deleted || !self.deleted[entry]
    ) &&
    pred(entry) {
    [(entry, d0)]
  } else {
    []
  }
  while cands.length() > 0 {
    cands.sort_by(fn(a, b) { a.1.compare(b.1) })
    let cur = cands[0]
    let rest : Array[(Int32, Double)] = []
    for i = 1; i < cands.length(); i = i + 1 {
      rest.push(cands[i])
    }
    cands.clear()
    for x in rest {
      cands.push(x)
    }
    if res.length() >= ef && cur.1 > res[res.length() - 1].1 {
      break
    }
    if level >= self.layers[cur.0].length() {
      continue
    }
    for nb in self.layers[cur.0][level] {
      if !vis[nb] {
        vis[nb] = true
        let d = score(self.metric, query, self.vecs[nb][:])
        if res.length() < ef || d < res[res.length() - 1].1 || !filter_deleted {
          cands.push((nb, d))
          if (!filter_deleted || !self.deleted[nb]) && pred(nb) {
            res.push((nb, d))
            res.sort_by(fn(a, b) { a.1.compare(b.1) })
            if res.length() > ef {
              let _ = res.pop()
            }
          }
        }
      }
    }
  }
  res
}

///|
/// Algorithm 4 diversity heuristic neighbor selection (Malkov & Yashunin 2020).
fn Hnsw::select_neighbors_heuristic(
  self : Hnsw,
  cands : Array[(Int32, Double)],
  max_m : Int32,
) -> Array[Int32] {
  let sorted = cands.copy()
  sorted.sort_by(fn(a, b) { a.1.compare(b.1) })
  let selected : Array[Int32] = []
  let discarded : Array[Int32] = []
  for pair in sorted {
    if selected.length() >= max_m {
      break
    }
    let e = pair.0
    let dist_eq = pair.1
    let mut diverse = true
    for s in selected {
      if score(self.metric, self.vecs[e][:], self.vecs[s][:]) < dist_eq {
        diverse = false
        break
      }
    }
    if diverse {
      selected.push(e)
    } else {
      discarded.push(e)
    }
  }
  for d in discarded {
    if selected.length() >= max_m {
      break
    }
    selected.push(d)
  }
  selected
}

///|
pub fn Hnsw::add(self : Hnsw, v : Array[Double]) -> Int32 {
  let id = self.vecs.length()
  let level = self.sample_level()
  self.vecs.push(v)
  self.deleted.push(false)
  self.layers.push(Array::makei(level + 1, fn(_) { [] }))
  if self.entry < 0 {
    self.entry = id
    self.max_level = level
    return id
  }
  let mut cur = self.entry
  let mut l = self.max_level
  while l > level {
    cur = self.search_layer_greedy(v[:], cur, l)
    l -= 1
  }
  let top = if level < self.max_level { level } else { self.max_level }
  let mut lvl = top
  while lvl >= 0 {
    let max_m = if lvl == 0 { self.m * 2 } else { self.m }
    let cands = self.search_layer(v[:], cur, self.ef_construction, lvl, false, fn(
      _,
    ) {
      true
    })
    let nbrs = self.select_neighbors_heuristic(cands, max_m)
    self.layers[id][lvl] = nbrs
    for other in nbrs {
      let existing = self.layers[other][lvl]
      if !existing.contains(id) {
        existing.push(id)
        if existing.length() > max_m {
          let ocands = existing.map(fn(nb) {
            (nb, score(self.metric, self.vecs[other][:], self.vecs[nb][:]))
          })
          self.layers[other][lvl] = self.select_neighbors_heuristic(
            ocands, max_m,
          )
        }
      }
    }
    if cands.length() > 0 {
      cur = cands[0].0
    }
    lvl -= 1
  }
  if level > self.max_level {
    self.max_level = level
    self.entry = id
  }
  id
}

///|
pub fn Hnsw::remove(self : Hnsw, id : Int32) -> Bool {
  if id < 0 || id >= self.deleted.length() || self.deleted[id] {
    return false
  }
  self.deleted[id] = true
  true
}

///|
pub fn Hnsw::len(self : Hnsw) -> Int32 {
  let mut c = 0
  for d in self.deleted {
    if !d {
      c += 1
    }
  }
  c
}

///|
pub fn Hnsw::search_filtered(
  self : Hnsw,
  query : ArrayView[Double],
  k : Int32,
  pred : (Int32) -> Bool,
) -> Array[(Int32, Double)] {
  if self.entry < 0 || k <= 0 {
    return []
  }
  let mut cur = self.entry
  let mut l = self.max_level
  while l > 0 {
    cur = self.search_layer_greedy(query, cur, l)
    l -= 1
  }
  let ef = if k > self.ef_search { k } else { self.ef_search }
  let res = self.search_layer(query, cur, ef, 0, true, pred)
  let cap = if k < res.length() { k } else { res.length() }
  Array::makei(cap, fn(i) { res[i] })
}

///|
pub fn Hnsw::search(
  self : Hnsw,
  query : ArrayView[Double],
  k : Int32,
) -> Array[(Int32, Double)] {
  self.search_filtered(query, k, fn(_) { true })
}

///|
pub impl VectorIndex for Hnsw with fn add(self, v) {
  Hnsw::add(self, v)
}

///|
pub impl VectorIndex for Hnsw with fn remove(self, id) {
  Hnsw::remove(self, id)
}

///|
pub impl VectorIndex for Hnsw with fn search(self, query, k) {
  Hnsw::search(self, query, k)
}

///|
pub impl VectorIndex for Hnsw with fn search_filtered(self, query, k, pred) {
  Hnsw::search_filtered(self, query, k, pred)
}

///|
pub impl VectorIndex for Hnsw with fn len(self) {
  Hnsw::len(self)
}

///|
pub impl VectorIndex for Hnsw with fn encode(self) {
  Hnsw::encode(self)
}
