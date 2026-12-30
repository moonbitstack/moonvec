// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Deserializes a `Vamana` index from bytes produced by `Vamana::encode`.
pub fn Vamana::decode(bytes : Bytes) -> Vamana? {
  if bytes.length() < 30 ||
    bytes[0] != b'V' ||
    bytes[1] != b'A' ||
    bytes[2] != b'M' ||
    bytes[3] != b'A' ||
    bytes[4] != b'\x01' {
    return None
  }
  let metric = match decode_metric(bytes[5]) {
    Some(m) => m
    None => return None
  }
  let view = bytes[:]
  let pos : Ref[Int32] = { val: 6, }
  let r = match read_i32(view, pos) {
    Some(v) if v >= 1 => v
    _ => return None
  }
  let l_search = match read_i32(view, pos) {
    Some(v) if v >= 1 => v
    _ => return None
  }
  let medoid = match read_i32(view, pos) {
    Some(v) => v
    None => return None
  }
  let alpha = match read_f64(view, pos) {
    Some(v) => v
    None => return None
  }
  let n = match read_i32(view, pos) {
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
    let nb : Array[Int32] = []
    for _j = 0; _j < nl; _j = _j + 1 {
      match read_i32(view, pos) {
        Some(id) => nb.push(id)
        None => return None
      }
    }
    links.push(nb)
  }
  Some({
    metric,
    r,
    l_build: l_search,
    l_search,
    alpha,
    medoid,
    vecs,
    links,
    deleted,
  })
}

///|
/// Deserializes a `RaBitQIndex` from bytes produced by `RaBitQIndex::encode`.
pub fn RaBitQIndex::decode(
  bytes : Bytes,
  seed~ : BytesView = b"moonvec-rabitq\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"[:],
) -> RaBitQIndex? {
  if bytes.length() < 18 ||
    bytes[0] != b'R' ||
    bytes[1] != b'A' ||
    bytes[2] != b'B' ||
    bytes[3] != b'Q' ||
    bytes[4] != b'\x01' {
    return None
  }
  let metric = match decode_metric(bytes[5]) {
    Some(m) => m
    None => return None
  }
  let view = bytes[:]
  let pos : Ref[Int32] = { val: 6, }
  let dim = match read_i32(view, pos) {
    Some(v) if v > 0 => v
    _ => return None
  }
  let rerank_k = match read_i32(view, pos) {
    Some(v) if v > 0 => v
    _ => return None
  }
  let n = match read_i32(view, pos) {
    Some(v) if v >= 0 => v
    _ => return None
  }
  let vecs : Array[Array[Double]] = []
  let deleted : Array[Bool] = []
  for _i = 0; _i < n; _i = _i + 1 {
    if pos.val >= bytes.length() {
      return None
    }
    deleted.push(bytes[pos.val] != b'\x00')
    pos.val += 1
    match read_f64(view, pos) {
      Some(_) => ()
      None => return None
    }
    match read_f64(view, pos) {
      Some(_) => ()
      None => return None
    }
    let v : Array[Double] = []
    for _d = 0; _d < dim; _d = _d + 1 {
      match read_f64(view, pos) {
        Some(x) => v.push(x)
        None => return None
      }
    }
    vecs.push(v)
  }
  let idx = RaBitQIndex::build(vecs, metric~, rerank_k~, seed~)
  for i = 0; i < deleted.length(); i = i + 1 {
    idx.deleted[i] = deleted[i]
  }
  Some(idx)
}
