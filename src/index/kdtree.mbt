// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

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
  deleted : Array[Bool]
  root : KdNode?
}

///|
pub fn KdTree::build(
  vecs : Array[Array[Double]],
  metric~ : Metric = L2,
) -> KdTree {
  let ids = Array::makei(vecs.length(), fn(i) { i })
  let deleted = Array::make(vecs.length(), false)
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
  { metric, vecs, deleted, root: build_rec(ids, 0), }
}

///|
pub fn KdTree::search_filtered(
  self : KdTree,
  query : ArrayView[Double],
  k : Int32,
  pred : (Int32) -> Bool,
) -> Array[(Int32, Double)] {
  if k <= 0 || self.vecs.length() == 0 {
    return []
  }
  let best : Array[(Int32, Double)] = []
  fn consider(id : Int32) -> Unit {
    if self.deleted[id] || !pred(id) {
      return
    }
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
pub fn KdTree::search(
  self : KdTree,
  query : ArrayView[Double],
  k : Int32,
) -> Array[(Int32, Double)] {
  self.search_filtered(query, k, fn(_) { true })
}
