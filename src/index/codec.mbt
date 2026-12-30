// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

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
fn push_i32(buf : Array[Byte], v : Int32) -> Unit {
  let tmp = @buffer.Buffer(capacity=4)
  @fixed.write_i32(tmp, v, order=@fixed.Little)
  let b = tmp.to_bytes()
  for i = 0; i < b.length(); i = i + 1 {
    buf.push(b[i])
  }
}

///|
fn push_f64(buf : Array[Byte], v : Double) -> Unit {
  let tmp = @buffer.Buffer(capacity=8)
  @fixed.write_f64(tmp, v, order=@fixed.Little)
  let b = tmp.to_bytes()
  for i = 0; i < b.length(); i = i + 1 {
    buf.push(b[i])
  }
}

///|
fn read_i32(view : BytesView, pos : Ref[Int32]) -> Int32? {
  match @fixed.read_i32(view, at=pos.val, order=@fixed.Little) {
    Some(v) => {
      pos.val += 4
      Some(v)
    }
    None => None
  }
}

///|
fn read_f64(view : BytesView, pos : Ref[Int32]) -> Double? {
  match @fixed.read_f64(view, at=pos.val, order=@fixed.Little) {
    Some(v) => {
      pos.val += 8
      Some(v)
    }
    None => None
  }
}

///|
/// Serializes a multi-layer `Hnsw` index into deterministic little-endian bytes via `@moonvar`.
pub fn Hnsw::encode(self : Hnsw) -> Bytes {
  let buf : Array[Byte] = [
    b'H',
    b'N',
    b'S',
    b'W',
    b'\x02',
    metric_code(self.metric),
  ]
  push_i32(buf, self.m)
  push_i32(buf, self.ef_search)
  push_i32(buf, self.max_level)
  push_i32(buf, self.entry)
  push_i32(buf, self.vecs.length())
  for i = 0; i < self.vecs.length(); i = i + 1 {
    buf.push(if self.deleted[i] { b'\x01' } else { b'\x00' })
    let v = self.vecs[i]
    push_i32(buf, v.length())
    for x in v {
      push_f64(buf, x)
    }
    let layers = self.layers[i]
    push_i32(buf, layers.length())
    for lk in layers {
      push_i32(buf, lk.length())
      for id in lk {
        push_i32(buf, id)
      }
    }
  }
  Bytes::from_array(buf[:])
}

///|
/// Deserializes a multi-layer `Hnsw` index from bytes produced by `Hnsw::encode`.
pub fn Hnsw::decode(bytes : Bytes) -> Hnsw? {
  if bytes.length() < 26 ||
    bytes[0] != b'H' ||
    bytes[1] != b'N' ||
    bytes[2] != b'S' ||
    bytes[3] != b'W' ||
    bytes[4] != b'\x02' {
    return None
  }
  let metric = match decode_metric(bytes[5]) {
    Some(m) => m
    None => return None
  }
  let view = bytes[:]
  let pos : Ref[Int32] = { val: 6, }
  let m = match read_i32(view, pos) {
    Some(v) => v
    None => return None
  }
  let ef_search = match read_i32(view, pos) {
    Some(v) => v
    None => return None
  }
  let max_level = match read_i32(view, pos) {
    Some(v) => v
    None => return None
  }
  let entry = match read_i32(view, pos) {
    Some(v) => v
    None => return None
  }
  let n = match read_i32(view, pos) {
    Some(v) if v >= 0 => v
    _ => return None
  }
  let vecs : Array[Array[Double]] = []
  let layers : Array[Array[Array[Int32]]] = []
  let deleted : Array[Bool] = []
  for _i = 0; _i < n; _i = _i + 1 {
    if pos.val >= bytes.length() {
      return None
    }
    deleted.push(bytes[pos.val] != b'\x00')
    pos.val += 1
    let dim = match read_i32(view, pos) {
      Some(v) if v >= 0 => v
      _ => return None
    }
    let v : Array[Double] = []
    for _d = 0; _d < dim; _d = _d + 1 {
      match read_f64(view, pos) {
        Some(x) => v.push(x)
        None => return None
      }
    }
    vecs.push(v)
    let nl = match read_i32(view, pos) {
      Some(v) if v >= 0 => v
      _ => return None
    }
    let node_layers : Array[Array[Int32]] = []
    for _l = 0; _l < nl; _l = _l + 1 {
      let lk_len = match read_i32(view, pos) {
        Some(v) if v >= 0 => v
        _ => return None
      }
      let lk : Array[Int32] = []
      for _j = 0; _j < lk_len; _j = _j + 1 {
        match read_i32(view, pos) {
          Some(id) => lk.push(id)
          None => return None
        }
      }
      node_layers.push(lk)
    }
    layers.push(node_layers)
  }
  let rng = @moonrand.seeded(
    b"moonvec-hnsw-v2\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"[:],
  )
  Some({
    metric,
    m,
    ef_construction: if ef_search > 32 {
      ef_search
    } else {
      32
    },
    ef_search,
    max_level,
    entry,
    vecs,
    layers,
    deleted,
    rng,
  })
}

///|
/// Serializes a true subspace-codebook `IvfPq` index into deterministic bytes via `@moonvar`.
pub fn IvfPq::encode(self : IvfPq) -> Bytes {
  let buf : Array[Byte] = [
    b'I',
    b'V',
    b'F',
    b'P',
    b'\x02',
    metric_code(self.metric),
  ]
  push_i32(buf, self.nlist)
  push_i32(buf, self.m_sub)
  push_i32(buf, self.ks)
  push_i32(buf, self.dim)
  push_i32(buf, self.n_total)
  push_i32(buf, self.centroids.length())
  for c in self.centroids {
    for x in c {
      push_f64(buf, x)
    }
  }
  push_i32(buf, self.codebooks.length())
  for cb in self.codebooks {
    push_i32(buf, cb.length())
    for cw in cb {
      for x in cw {
        push_f64(buf, x)
      }
    }
  }
  push_i32(buf, self.lists.length())
  for lst in self.lists {
    push_i32(buf, lst.length())
    for entry in lst {
      push_i32(buf, entry.0)
      for b in entry.1 {
        buf.push(b)
      }
    }
  }
  push_i32(buf, self.deleted.length())
  for d in self.deleted {
    buf.push(if d { b'\x01' } else { b'\x00' })
  }
  Bytes::from_array(buf[:])
}

///|
/// Deserializes an `IvfPq` index from bytes produced by `IvfPq::encode`.
pub fn IvfPq::decode(bytes : Bytes) -> IvfPq? {
  if bytes.length() < 26 ||
    bytes[0] != b'I' ||
    bytes[1] != b'V' ||
    bytes[2] != b'F' ||
    bytes[3] != b'P' ||
    bytes[4] != b'\x02' {
    return None
  }
  let metric = match decode_metric(bytes[5]) {
    Some(m) => m
    None => return None
  }
  let view = bytes[:]
  let pos : Ref[Int32] = { val: 6, }
  let nlist = match read_i32(view, pos) {
    Some(v) => v
    None => return None
  }
  let m_sub = match read_i32(view, pos) {
    Some(v) if v > 0 => v
    _ => return None
  }
  let ks = match read_i32(view, pos) {
    Some(v) if v > 0 => v
    _ => return None
  }
  let dim = match read_i32(view, pos) {
    Some(v) if v >= 0 => v
    _ => return None
  }
  let n_total = match read_i32(view, pos) {
    Some(v) if v >= 0 => v
    _ => return None
  }
  let nc = match read_i32(view, pos) {
    Some(v) if v >= 0 => v
    _ => return None
  }
  let centroids : Array[Array[Double]] = []
  for _i = 0; _i < nc; _i = _i + 1 {
    let c : Array[Double] = []
    for _d = 0; _d < dim; _d = _d + 1 {
      match read_f64(view, pos) {
        Some(x) => c.push(x)
        None => return None
      }
    }
    centroids.push(c)
  }
  let sub_dim = if m_sub > 0 { dim / m_sub } else { 0 }
  let ncb = match read_i32(view, pos) {
    Some(v) if v >= 0 => v
    _ => return None
  }
  let codebooks : Array[Array[Array[Double]]] = []
  for _s = 0; _s < ncb; _s = _s + 1 {
    let ncw = match read_i32(view, pos) {
      Some(v) if v >= 0 => v
      _ => return None
    }
    let cb : Array[Array[Double]] = []
    for _k = 0; _k < ncw; _k = _k + 1 {
      let cw : Array[Double] = []
      for _d = 0; _d < sub_dim; _d = _d + 1 {
        match read_f64(view, pos) {
          Some(x) => cw.push(x)
          None => return None
        }
      }
      cb.push(cw)
    }
    codebooks.push(cb)
  }
  let nl = match read_i32(view, pos) {
    Some(v) if v >= 0 => v
    _ => return None
  }
  let lists : Array[Array[(Int32, Bytes)]] = []
  for _i = 0; _i < nl; _i = _i + 1 {
    let cnt = match read_i32(view, pos) {
      Some(v) if v >= 0 => v
      _ => return None
    }
    let lst : Array[(Int32, Bytes)] = []
    for _j = 0; _j < cnt; _j = _j + 1 {
      let id = match read_i32(view, pos) {
        Some(v) => v
        None => return None
      }
      if pos.val + m_sub > bytes.length() {
        return None
      }
      let code = bytes[pos.val:pos.val + m_sub].to_owned()
      pos.val += m_sub
      lst.push((id, code))
    }
    lists.push(lst)
  }
  let deleted : Array[Bool] = if pos.val + 4 <= bytes.length() {
    match read_i32(view, pos) {
      Some(nd) if nd >= 0 && pos.val + nd <= bytes.length() => {
        let out = Array::make(nd, false)
        for i = 0; i < nd; i = i + 1 {
          out[i] = bytes[pos.val] != b'\x00'
          pos.val += 1
        }
        out
      }
      _ => Array::make(n_total, false)
    }
  } else {
    Array::make(n_total, false)
  }
  Some({
    metric,
    nlist,
    m_sub,
    ks,
    dim,
    n_total,
    centroids,
    codebooks,
    lists,
    deleted,
  })
}
