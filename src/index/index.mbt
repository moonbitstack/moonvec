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
  deleted : Array[Bool]
}

///|
pub fn Hnsw::new(
  metric~ : Metric = L2,
  m~ : Int32 = 12,
  ef_search~ : Int32 = 32,
) -> Hnsw {
  { metric, m, ef_search, vecs: [], links: [], deleted: [], }
}

///|
pub fn Hnsw::add(self : Hnsw, v : Array[Double]) -> Int32 {
  let id = self.vecs.length()
  self.vecs.push(v)
  self.links.push([])
  self.deleted.push(false)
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
/// Marks `id` as deleted (tombstone) so future searches skip it.
pub fn Hnsw::remove(self : Hnsw, id : Int32) -> Bool {
  if id < 0 || id >= self.deleted.length() || self.deleted[id] {
    return false
  }
  self.deleted[id] = true
  true
}

///|
pub fn Hnsw::search_filtered(
  self : Hnsw,
  query : ArrayView[Double],
  k : Int32,
  pred : (Int32) -> Bool,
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
  let res : Array[(Int32, Double)] = if !self.deleted[0] && pred(0) {
    [cands[0]]
  } else {
    []
  }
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
        cands.push((nb, d))
        if !self.deleted[nb] && pred(nb) {
          if res.length() < ef || d < res[res.length() - 1].1 {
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
  res.sort_by(fn(a, b) { a.1.compare(b.1) })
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
pub fn IvfPq::search_filtered(
  self : IvfPq,
  query : ArrayView[Double],
  k : Int32,
  pred : (Int32) -> Bool,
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
      if pred(id) {
        out.push((id, score(self.metric, query, self.vecs[id][:])))
      }
    }
  }
  out.sort_by(fn(a, b) { a.1.compare(b.1) })
  let cap = if k < out.length() { k } else { out.length() }
  Array::makei(cap, fn(i) { out[i] })
}

///|
pub fn IvfPq::search(
  self : IvfPq,
  query : ArrayView[Double],
  k : Int32,
  nprobe~ : Int32 = 2,
) -> Array[(Int32, Double)] {
  self.search_filtered(query, k, fn(_) { true }, nprobe~)
}

///|
fn metric_code(m : Metric) -> Byte {
  match m {
    L2 => b'\x00'
    Cos => b'\x01'
    Dot => b'\x02'
  }
}

///|
fn decode_metric(b : Byte) -> Metric? {
  match b {
    b'\x00' => Some(L2)
    b'\x01' => Some(Cos)
    b'\x02' => Some(Dot)
    _ => None
  }
}

///|
fn push_i32_le(buf : Array[Byte], v : Int32) -> Unit {
  let u = v.reinterpret_as_uint()
  buf.push((u & 0xFFU).to_byte())
  buf.push(((u >> 8) & 0xFFU).to_byte())
  buf.push(((u >> 16) & 0xFFU).to_byte())
  buf.push(((u >> 24) & 0xFFU).to_byte())
}

///|
fn push_f64_le(buf : Array[Byte], v : Double) -> Unit {
  let u = v.reinterpret_as_uint64()
  for sh = 0; sh < 64; sh = sh + 8 {
    buf.push(((u >> sh) & 0xFFUL).to_byte())
  }
}

///|
fn read_i32_le(bytes : Bytes, pos : Ref[Int32]) -> Int32? {
  let p = pos.val
  if p + 4 > bytes.length() {
    return None
  }
  let u = bytes[p].to_uint() |
    (bytes[p + 1].to_uint() << 8) |
    (bytes[p + 2].to_uint() << 16) |
    (bytes[p + 3].to_uint() << 24)
  pos.val = p + 4
  Some(u.reinterpret_as_int())
}

///|
fn read_f64_le(bytes : Bytes, pos : Ref[Int32]) -> Double? {
  let p = pos.val
  if p + 8 > bytes.length() {
    return None
  }
  let mut u = 0UL
  for i = 0; i < 8; i = i + 1 {
    u = u | (bytes[p + i].to_uint64() << (i * 8))
  }
  pos.val = p + 8
  Some(u.reinterpret_as_double())
}

///|
/// Serializes an `Hnsw` index into deterministic little-endian IEEE 754 bytes.
pub fn Hnsw::encode(self : Hnsw) -> Bytes {
  let buf : Array[Byte] = [
    b'H',
    b'N',
    b'S',
    b'W',
    b'\x01',
    metric_code(self.metric),
  ]
  push_i32_le(buf, self.m)
  push_i32_le(buf, self.ef_search)
  push_i32_le(buf, self.vecs.length())
  for i = 0; i < self.vecs.length(); i = i + 1 {
    buf.push(if self.deleted[i] { b'\x01' } else { b'\x00' })
    let v = self.vecs[i]
    push_i32_le(buf, v.length())
    for x in v {
      push_f64_le(buf, x)
    }
    let lk = self.links[i]
    push_i32_le(buf, lk.length())
    for id in lk {
      push_i32_le(buf, id)
    }
  }
  Bytes::from_array(buf[:])
}

///|
/// Deserializes an `Hnsw` index from bytes produced by `Hnsw::encode`.
pub fn Hnsw::decode(bytes : Bytes) -> Hnsw? {
  if bytes.length() < 18 ||
    bytes[0] != b'H' ||
    bytes[1] != b'N' ||
    bytes[2] != b'S' ||
    bytes[3] != b'W' ||
    bytes[4] != b'\x01' {
    return None
  }
  let metric = match decode_metric(bytes[5]) {
    Some(m) => m
    None => return None
  }
  let pos : Ref[Int32] = { val: 6, }
  let m = match read_i32_le(bytes, pos) {
    Some(v) => v
    None => return None
  }
  let ef_search = match read_i32_le(bytes, pos) {
    Some(v) => v
    None => return None
  }
  let n = match read_i32_le(bytes, pos) {
    Some(v) if v >= 0 => v
    _ => return None
  }
  let vecs : Array[Array[Double]] = []
  let links : Array[Array[Int32]] = []
  let deleted : Array[Bool] = []
  for _i = 0; _i < n; _i = _i + 1 {
    if pos.val >= bytes.length() {
      return None
    }
    deleted.push(bytes[pos.val] != b'\x00')
    pos.val += 1
    let dim = match read_i32_le(bytes, pos) {
      Some(v) if v >= 0 => v
      _ => return None
    }
    let v : Array[Double] = []
    for _d = 0; _d < dim; _d = _d + 1 {
      match read_f64_le(bytes, pos) {
        Some(x) => v.push(x)
        None => return None
      }
    }
    vecs.push(v)
    let lk_len = match read_i32_le(bytes, pos) {
      Some(v) if v >= 0 => v
      _ => return None
    }
    let lk : Array[Int32] = []
    for _j = 0; _j < lk_len; _j = _j + 1 {
      match read_i32_le(bytes, pos) {
        Some(id) => lk.push(id)
        None => return None
      }
    }
    links.push(lk)
  }
  Some({ metric, m, ef_search, vecs, links, deleted, })
}

///|
/// Serializes an `IvfPq` index into deterministic little-endian IEEE 754 bytes.
pub fn IvfPq::encode(self : IvfPq) -> Bytes {
  let buf : Array[Byte] = [
    b'I',
    b'V',
    b'F',
    b'P',
    b'\x01',
    metric_code(self.metric),
  ]
  push_i32_le(buf, self.nlist)
  push_i32_le(buf, self.vecs.length())
  for v in self.vecs {
    push_i32_le(buf, v.length())
    for x in v {
      push_f64_le(buf, x)
    }
  }
  push_i32_le(buf, self.centroids.length())
  for c in self.centroids {
    push_i32_le(buf, c.length())
    for x in c {
      push_f64_le(buf, x)
    }
  }
  push_i32_le(buf, self.lists.length())
  for lst in self.lists {
    push_i32_le(buf, lst.length())
    for id in lst {
      push_i32_le(buf, id)
    }
  }
  Bytes::from_array(buf[:])
}

///|
/// Deserializes an `IvfPq` index from bytes produced by `IvfPq::encode`.
pub fn IvfPq::decode(bytes : Bytes) -> IvfPq? {
  if bytes.length() < 18 ||
    bytes[0] != b'I' ||
    bytes[1] != b'V' ||
    bytes[2] != b'F' ||
    bytes[3] != b'P' ||
    bytes[4] != b'\x01' {
    return None
  }
  let metric = match decode_metric(bytes[5]) {
    Some(m) => m
    None => return None
  }
  let pos : Ref[Int32] = { val: 6, }
  let nlist = match read_i32_le(bytes, pos) {
    Some(v) => v
    None => return None
  }
  let nvecs = match read_i32_le(bytes, pos) {
    Some(v) if v >= 0 => v
    _ => return None
  }
  let vecs : Array[Array[Double]] = []
  for _i = 0; _i < nvecs; _i = _i + 1 {
    let dim = match read_i32_le(bytes, pos) {
      Some(v) if v >= 0 => v
      _ => return None
    }
    let v : Array[Double] = []
    for _d = 0; _d < dim; _d = _d + 1 {
      match read_f64_le(bytes, pos) {
        Some(x) => v.push(x)
        None => return None
      }
    }
    vecs.push(v)
  }
  let nc = match read_i32_le(bytes, pos) {
    Some(v) if v >= 0 => v
    _ => return None
  }
  let centroids : Array[Array[Double]] = []
  for _i = 0; _i < nc; _i = _i + 1 {
    let dim = match read_i32_le(bytes, pos) {
      Some(v) if v >= 0 => v
      _ => return None
    }
    let c : Array[Double] = []
    for _d = 0; _d < dim; _d = _d + 1 {
      match read_f64_le(bytes, pos) {
        Some(x) => c.push(x)
        None => return None
      }
    }
    centroids.push(c)
  }
  let nl = match read_i32_le(bytes, pos) {
    Some(v) if v >= 0 => v
    _ => return None
  }
  let lists : Array[Array[Int32]] = []
  for _i = 0; _i < nl; _i = _i + 1 {
    let cnt = match read_i32_le(bytes, pos) {
      Some(v) if v >= 0 => v
      _ => return None
    }
    let lst : Array[Int32] = []
    for _j = 0; _j < cnt; _j = _j + 1 {
      match read_i32_le(bytes, pos) {
        Some(id) => lst.push(id)
        None => return None
      }
    }
    lists.push(lst)
  }
  Some({ metric, nlist, vecs, centroids, lists, })
}
