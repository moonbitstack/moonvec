// In-memory vector search indices (`Flat`, `KdTree`, `Hnsw`, `IvfPq`) shared by
// `moonml/neighbors` and `moonrag`.

///|
/// Distance/similarity metric used by all `index` structures.
#derive(Eq)
pub(all) enum Metric {
  L2
  Cos
  Dot
}

///|
fn score(m : Metric, a : ArrayView[Double], b : ArrayView[Double]) -> Double {
  match m {
    L2 => @dist.l2_sq(a, b)
    Cos => @dist.cos(a, b)
    Dot => -@dist.dot(a, b)
  }
}

///|
/// Exact brute-force nearest-neighbor index.
pub struct Flat {
  metric : Metric
  vecs : Array[Array[Double]]
}

///|
pub fn Flat::new(metric~ : Metric = L2) -> Flat {
  { metric, vecs: [], }
}

///|
pub fn Flat::add(self : Flat, v : Array[Double]) -> Int32 {
  let id = self.vecs.length()
  self.vecs.push(v)
  id
}

///|
pub fn Flat::search(
  self : Flat,
  query : ArrayView[Double],
  k : Int32,
) -> Array[(Int32, Double)] {
  let res : Array[(Int32, Double)] = Array::makei(self.vecs.length(), fn(i) {
    (i, score(self.metric, query, self.vecs[i][:]))
  })
  res.sort_by(fn(a, b) { a.1.compare(b.1) })
  let cap = if k < res.length() { k } else { res.length() }
  Array::makei(cap, fn(i) { res[i] })
}

///|
enum KdNode {
  Leaf(Int32)
  Split(Int32, Int32, Double, KdNode?, KdNode?)
}

///|
/// Exact KD-Tree index for low/moderate-dimensional L2/Cos/Dot queries.
pub struct KdTree {
  metric : Metric
  vecs : Array[Array[Double]]
  root : KdNode?
}

///|
pub fn KdTree::build(
  vecs : Array[Array[Double]],
  metric~ : Metric = L2,
) -> KdTree {
  let ids = Array::makei(vecs.length(), fn(i) { i })
  fn build_rec(pts : Array[Int32], depth : Int32) -> KdNode? {
    if pts.length() == 0 {
      return None
    }
    if pts.length() == 1 {
      return Some(Leaf(pts[0]))
    }
    let dim = vecs[pts[0]].length()
    let axis = depth % dim
    pts.sort_by(fn(a, b) { vecs[a][axis].compare(vecs[b][axis]) })
    let mid = pts.length() / 2
    let left : Array[Int32] = []
    let right : Array[Int32] = []
    for i = 0; i < mid; i = i + 1 {
      left.push(pts[i])
    }
    for i = mid + 1; i < pts.length(); i = i + 1 {
      right.push(pts[i])
    }
    let id = pts[mid]
    Some(
      Split(
        id,
        axis,
        vecs[id][axis],
        build_rec(left, depth + 1),
        build_rec(right, depth + 1),
      ),
    )
  }

  { metric, vecs, root: build_rec(ids, 0), }
}

///|
pub fn KdTree::search(
  self : KdTree,
  query : ArrayView[Double],
  k : Int32,
) -> Array[(Int32, Double)] {
  if k <= 0 || self.vecs.length() == 0 {
    return []
  }
  let best : Array[(Int32, Double)] = []
  fn consider(id : Int32) -> Unit {
    let d = score(self.metric, query, self.vecs[id][:])
    best.push((id, d))
    best.sort_by(fn(a, b) { a.1.compare(b.1) })
    if best.length() > k {
      let _ = best.pop()
    }
  }

  fn walk(node : KdNode?) -> Unit {
    match node {
      None => ()
      Some(Leaf(id)) => consider(id)
      Some(Split(id, axis, split_v, left, right)) => {
        consider(id)
        let qv = query[axis]
        let (near, far) = if qv <= split_v {
          (left, right)
        } else {
          (right, left)
        }
        walk(near)
        let diff = qv - split_v
        let worst = if best.length() < k {
          1.0e300
        } else {
          best[best.length() - 1].1
        }
        if self.metric != L2 || diff * diff <= worst {
          walk(far)
        }
      }
    }
  }

  walk(self.root)
  best
}

///|
/// Hierarchical Navigable Small World (`Hnsw`) approximate nearest-neighbor graph.
pub struct Hnsw {
  metric : Metric
  m : Int32
  ef_search : Int32
  vecs : Array[Array[Double]]
  links : Array[Array[Int32]]
}

///|
pub fn Hnsw::new(
  metric~ : Metric = L2,
  m~ : Int32 = 12,
  ef_search~ : Int32 = 32,
) -> Hnsw {
  { metric, m, ef_search, vecs: [], links: [], }
}

///|
pub fn Hnsw::add(self : Hnsw, v : Array[Double]) -> Int32 {
  let id = self.vecs.length()
  self.vecs.push(v)
  self.links.push([])
  if id == 0 {
    return 0
  }
  let nbrs = self.search(v[:], self.m)
  for pair in nbrs {
    let other = pair.0
    self.links[id].push(other)
    self.links[other].push(id)
    if self.links[other].length() > self.m * 2 {
      self.links[other].sort_by(fn(a, b) {
        score(self.metric, self.vecs[other][:], self.vecs[a][:]).compare(
          score(self.metric, self.vecs[other][:], self.vecs[b][:]),
        )
      })
      while self.links[other].length() > self.m {
        let _ = self.links[other].pop()
      }
    }
  }
  id
}

///|
pub fn Hnsw::search(
  self : Hnsw,
  query : ArrayView[Double],
  k : Int32,
) -> Array[(Int32, Double)] {
  let n = self.vecs.length()
  if n == 0 || k <= 0 {
    return []
  }
  let ef = if k > self.ef_search { k } else { self.ef_search }
  let vis = Array::make(n, false)
  let cands : Array[(Int32, Double)] = [
    (0, score(self.metric, query, self.vecs[0][:])),
  ]
  let res : Array[(Int32, Double)] = [cands[0]]
  vis[0] = true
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
    res.sort_by(fn(a, b) { a.1.compare(b.1) })
    if res.length() >= ef && cur.1 > res[ef - 1].1 {
      break
    }
    for nb in self.links[cur.0] {
      if !vis[nb] {
        vis[nb] = true
        let d = score(self.metric, query, self.vecs[nb][:])
        if res.length() < ef || d < res[res.length() - 1].1 {
          cands.push((nb, d))
          res.push((nb, d))
          res.sort_by(fn(a, b) { a.1.compare(b.1) })
          if res.length() > ef {
            let _ = res.pop()
          }
        }
      }
    }
  }
  res.sort_by(fn(a, b) { a.1.compare(b.1) })
  let cap = if k < res.length() { k } else { res.length() }
  Array::makei(cap, fn(i) { res[i] })
}

///|
/// Inverted File with Product/Scalar Quantized coarse clustering (`IvfPq`).
pub struct IvfPq {
  metric : Metric
  nlist : Int32
  vecs : Array[Array[Double]]
  centroids : Array[Array[Double]]
  lists : Array[Array[Int32]]
}

///|
pub fn IvfPq::build(
  vecs : Array[Array[Double]],
  nlist~ : Int32 = 4,
  metric~ : Metric = L2,
) -> IvfPq {
  let n = vecs.length()
  let k = if nlist < n { nlist } else if n > 0 { n } else { 1 }
  let centroids : Array[Array[Double]] = []
  let lists : Array[Array[Int32]] = Array::makei(k, fn(_) { [] })
  if n == 0 {
    return { metric, nlist: k, vecs, centroids, lists, }
  }
  for c = 0; c < k; c = c + 1 {
    centroids.push(vecs[c * n / k].copy())
  }
  for i = 0; i < n; i = i + 1 {
    let mut best_c = 0
    let mut best_d = score(metric, vecs[i][:], centroids[0][:])
    for c = 1; c < k; c = c + 1 {
      let d = score(metric, vecs[i][:], centroids[c][:])
      if d < best_d {
        best_d = d
        best_c = c
      }
    }
    lists[best_c].push(i)
  }
  { metric, nlist: k, vecs, centroids, lists, }
}

///|
pub fn IvfPq::search(
  self : IvfPq,
  query : ArrayView[Double],
  k : Int32,
  nprobe~ : Int32 = 2,
) -> Array[(Int32, Double)] {
  if self.centroids.length() == 0 || k <= 0 {
    return []
  }
  let c_dists = Array::makei(self.centroids.length(), fn(c) {
    (c, score(self.metric, query, self.centroids[c][:]))
  })
  c_dists.sort_by(fn(a, b) { a.1.compare(b.1) })
  let probe = if nprobe < c_dists.length() { nprobe } else { c_dists.length() }
  let out : Array[(Int32, Double)] = []
  for p = 0; p < probe; p = p + 1 {
    let cid = c_dists[p].0
    for id in self.lists[cid] {
      out.push((id, score(self.metric, query, self.vecs[id][:])))
    }
  }
  out.sort_by(fn(a, b) { a.1.compare(b.1) })
  let cap = if k < out.length() { k } else { out.length() }
  Array::makei(cap, fn(i) { out[i] })
}
