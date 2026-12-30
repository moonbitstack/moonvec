// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Exact brute-force nearest-neighbor index with tombstone soft-deletion.
pub struct Flat {
  metric : Metric
  vecs : Array[Array[Double]]
  deleted : Array[Bool]
}

///|
pub fn Flat::new(metric~ : Metric = L2) -> Flat {
  { metric, vecs: [], deleted: [], }
}

///|
pub fn Flat::add(self : Flat, v : Array[Double]) -> Int32 {
  let id = self.vecs.length()
  self.vecs.push(v)
  self.deleted.push(false)
  id
}

///|
pub fn Flat::remove(self : Flat, id : Int32) -> Bool {
  if id < 0 || id >= self.deleted.length() || self.deleted[id] {
    return false
  }
  self.deleted[id] = true
  true
}

///|
pub fn Flat::len(self : Flat) -> Int32 {
  let mut count = 0
  for d in self.deleted {
    if !d {
      count += 1
    }
  }
  count
}

///|
pub fn Flat::search_filtered(
  self : Flat,
  query : ArrayView[Double],
  k : Int32,
  pred : (Int32) -> Bool,
) -> Array[(Int32, Double)] {
  let res : Array[(Int32, Double)] = []
  for i = 0; i < self.vecs.length(); i = i + 1 {
    if !self.deleted[i] && pred(i) {
      res.push((i, score(self.metric, query, self.vecs[i][:])))
    }
  }
  res.sort_by(fn(a, b) { a.1.compare(b.1) })
  let cap = if k < res.length() { k } else { res.length() }
  Array::makei(cap, fn(i) { res[i] })
}

///|
pub fn Flat::search(
  self : Flat,
  query : ArrayView[Double],
  k : Int32,
) -> Array[(Int32, Double)] {
  self.search_filtered(query, k, fn(_) { true })
}

///|
pub fn Flat::encode(self : Flat) -> Bytes {
  let buf : Array[Byte] = [
    b'F',
    b'L',
    b'A',
    b'T',
    b'\x01',
    metric_code(self.metric),
  ]
  push_i32(buf, self.vecs.length())
  for i = 0; i < self.vecs.length(); i = i + 1 {
    buf.push(if self.deleted[i] { b'\x01' } else { b'\x00' })
    let v = self.vecs[i]
    push_i32(buf, v.length())
    for x in v {
      push_f64(buf, x)
    }
  }
  Bytes::from_array(buf[:])
}

///|
pub impl VectorIndex for Flat with fn add(self, v) {
  Flat::add(self, v)
}

///|
pub impl VectorIndex for Flat with fn remove(self, id) {
  Flat::remove(self, id)
}

///|
pub impl VectorIndex for Flat with fn search(self, query, k) {
  Flat::search(self, query, k)
}

///|
pub impl VectorIndex for Flat with fn search_filtered(self, query, k, pred) {
  Flat::search_filtered(self, query, k, pred)
}

///|
pub impl VectorIndex for Flat with fn len(self) {
  Flat::len(self)
}

///|
pub impl VectorIndex for Flat with fn encode(self) {
  Flat::encode(self)
}
