// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Unbiased 1-bit randomized orthogonal quantization index (`RaBitQ`, Gao & Long SIGMOD 2024).
///
/// Rotates centered vectors via a deterministic random orthogonal matrix (Householder reflections
/// driven by `@moonrand`), packs each vector into a 1-bit sign code with correction factor
/// `<o_bar, o>`, estimates inner products via bitwise popcount, and optionally reranks the top
/// `rerank_k` candidates with exact distances.
pub struct RaBitQIndex {
  metric : Metric
  dim : Int32
  rerank_k : Int32
  centroid : Array[Double]
  /// Random orthogonal matrix `P` (`dim x dim`, row-major).
  rot : Array[Double]
  codes : Array[Array[UInt64]]
  norms : Array[Double]
  /// Precomputed projection factors `<o_bar, o>` for unbiased distance estimation.
  factors : Array[Double]
  vecs : Array[Array[Double]]
  deleted : Array[Bool]
}

///|
/// Generates a deterministic orthogonal matrix via Gram-Schmidt on Gaussian columns.
fn random_orthogonal(dim : Int32, seed : BytesView) -> Array[Double] {
  let rng = @moonrand.seeded(seed)
  let cols : Array[Array[Double]] = Array::makei(dim, fn(_) {
    Array::makei(dim, fn(_) { @moonrand.gauss(rng) })
  })
  for j = 0; j < dim; j = j + 1 {
    for k = 0; k < j; k = k + 1 {
      let mut dot = 0.0
      for i = 0; i < dim; i = i + 1 {
        dot += cols[j][i] * cols[k][i]
      }
      for i = 0; i < dim; i = i + 1 {
        cols[j][i] -= dot * cols[k][i]
      }
    }
    let mut norm_sq = 0.0
    for i = 0; i < dim; i = i + 1 {
      norm_sq += cols[j][i] * cols[j][i]
    }
    let norm = norm_sq.sqrt().max(1.0e-12)
    for i = 0; i < dim; i = i + 1 {
      cols[j][i] /= norm
    }
  }
  let p = Array::make(dim * dim, 0.0)
  for r = 0; r < dim; r = r + 1 {
    for c = 0; c < dim; c = c + 1 {
      p[r * dim + c] = cols[c][r]
    }
  }
  p
}

///|
fn RaBitQIndex::rotate_centered(
  self : RaBitQIndex,
  v : ArrayView[Double],
) -> Array[Double] {
  let d = self.dim
  let out = Array::make(d, 0.0)
  for r = 0; r < d; r = r + 1 {
    let mut s = 0.0
    for c = 0; c < d; c = c + 1 {
      s += self.rot[r * d + c] * (v[c] - self.centroid[c])
    }
    out[r] = s
  }
  out
}

///|
fn pack_sign_bits(rot_v : Array[Double]) -> (Array[UInt64], Double, Double) {
  let d = rot_v.length()
  let words = (d + 63) / 64
  let bits = Array::make(words, 0UL)
  let mut norm_sq = 0.0
  let mut abs_sum = 0.0
  for i = 0; i < d; i = i + 1 {
    let x = rot_v[i]
    norm_sq += x * x
    abs_sum += x.abs()
    if x >= 0.0 {
      bits[i / 64] = bits[i / 64] | (1UL << (i % 64))
    }
  }
  let norm = norm_sq.sqrt()
  let factor = if norm > 1.0e-12 && d > 0 {
    abs_sum / (norm * d.to_double().sqrt())
  } else {
    1.0
  }
  (bits, norm, factor)
}

///|
fn popcount_u64(x : UInt64) -> Int32 {
  let mut v = x
  let mut count = 0
  while v != 0UL {
    v = v & (v - 1UL)
    count += 1
  }
  count
}

///|
pub fn RaBitQIndex::new(
  dim~ : Int32,
  metric~ : Metric = L2,
  rerank_k~ : Int32 = 32,
  seed~ : BytesView = b"moonvec-rabitq\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"[:],
) -> RaBitQIndex {
  let d = if dim > 0 { dim } else { 1 }
  {
    metric,
    dim: d,
    rerank_k: if rerank_k > 0 {
      rerank_k
    } else {
      16
    },
    centroid: Array::make(d, 0.0),
    rot: random_orthogonal(d, seed),
    codes: [],
    norms: [],
    factors: [],
    vecs: [],
    deleted: [],
  }
}

///|
pub fn RaBitQIndex::build(
  vecs : Array[Array[Double]],
  metric~ : Metric = L2,
  rerank_k~ : Int32 = 32,
  seed~ : BytesView = b"moonvec-rabitq\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"[:],
) -> RaBitQIndex {
  let dim = if vecs.length() > 0 { vecs[0].length() } else { 1 }
  let idx = RaBitQIndex::new(dim~, metric~, rerank_k~, seed~)
  if vecs.length() > 0 {
    for v in vecs {
      for d = 0; d < dim; d = d + 1 {
        idx.centroid[d] += v[d]
      }
    }
    let inv_n = 1.0 / vecs.length().to_double()
    for d = 0; d < dim; d = d + 1 {
      idx.centroid[d] *= inv_n
    }
    for v in vecs {
      let _ = idx.add(v)
    }
  }
  idx
}

///|
pub fn RaBitQIndex::add(self : RaBitQIndex, v : Array[Double]) -> Int32 {
  let id = self.vecs.length()
  let rot_v = self.rotate_centered(v[:])
  let (bits, norm, factor) = pack_sign_bits(rot_v)
  self.codes.push(bits)
  self.norms.push(norm)
  self.factors.push(factor)
  self.vecs.push(v)
  self.deleted.push(false)
  id
}

///|
pub fn RaBitQIndex::remove(self : RaBitQIndex, id : Int32) -> Bool {
  if id < 0 || id >= self.deleted.length() || self.deleted[id] {
    return false
  }
  self.deleted[id] = true
  true
}

///|
pub fn RaBitQIndex::len(self : RaBitQIndex) -> Int32 {
  let mut c = 0
  for d in self.deleted {
    if !d {
      c += 1
    }
  }
  c
}

///|
/// Unbiased estimated squared L2 distance between rotated query and quantized vector `id`.
pub fn RaBitQIndex::estimate_dist_sq(
  self : RaBitQIndex,
  q_norm : Double,
  q_bits : Array[UInt64],
  id : Int32,
) -> Double {
  let d = self.dim.to_double()
  let mut ham = 0
  let code = self.codes[id]
  for w = 0; w < code.length(); w = w + 1 {
    ham += popcount_u64(q_bits[w] ^ code[w])
  }
  // Map Hamming distance in [0, D] to estimated cosine <q_bar, o_bar> in [-1, 1].
  let raw_ip = (d - 2.0 * ham.to_double()) / d
  let est_ip = raw_ip / self.factors[id].max(1.0e-6)
  let o_norm = self.norms[id]
  let est = o_norm * o_norm + q_norm * q_norm - 2.0 * o_norm * q_norm * est_ip
  if est > 0.0 {
    est
  } else {
    0.0
  }
}

///|
pub fn RaBitQIndex::search_filtered(
  self : RaBitQIndex,
  query : ArrayView[Double],
  k : Int32,
  pred : (Int32) -> Bool,
) -> Array[(Int32, Double)] {
  let n = self.vecs.length()
  if n == 0 || k <= 0 {
    return []
  }
  let q_rot = self.rotate_centered(query)
  let (q_bits, q_norm, _) = pack_sign_bits(q_rot)
  let cands : Array[(Int32, Double)] = []
  for i = 0; i < n; i = i + 1 {
    if !self.deleted[i] && pred(i) {
      let est = self.estimate_dist_sq(q_norm, q_bits, i)
      cands.push((i, est))
    }
  }
  cands.sort_by(fn(a, b) { a.1.compare(b.1) })
  let rerank_n = if self.rerank_k > k { self.rerank_k } else { k }
  let take_n = if rerank_n < cands.length() { rerank_n } else { cands.length() }
  let reranked : Array[(Int32, Double)] = Array::makei(take_n, fn(idx) {
    let id = cands[idx].0
    (id, score(self.metric, query, self.vecs[id][:]))
  })
  reranked.sort_by(fn(a, b) { a.1.compare(b.1) })
  let cap = if k < reranked.length() { k } else { reranked.length() }
  Array::makei(cap, fn(i) { reranked[i] })
}

///|
pub fn RaBitQIndex::search(
  self : RaBitQIndex,
  query : ArrayView[Double],
  k : Int32,
) -> Array[(Int32, Double)] {
  self.search_filtered(query, k, fn(_) { true })
}

///|
pub fn RaBitQIndex::encode(self : RaBitQIndex) -> Bytes {
  let buf : Array[Byte] = [
    b'R',
    b'A',
    b'B',
    b'Q',
    b'\x01',
    metric_code(self.metric),
  ]
  push_i32(buf, self.dim)
  push_i32(buf, self.rerank_k)
  push_i32(buf, self.vecs.length())
  for i = 0; i < self.vecs.length(); i = i + 1 {
    buf.push(if self.deleted[i] { b'\x01' } else { b'\x00' })
    push_f64(buf, self.norms[i])
    push_f64(buf, self.factors[i])
    for x in self.vecs[i] {
      push_f64(buf, x)
    }
  }
  Bytes::from_array(buf[:])
}

///|
pub impl VectorIndex for RaBitQIndex with fn add(self, v) {
  RaBitQIndex::add(self, v)
}

///|
pub impl VectorIndex for RaBitQIndex with fn remove(self, id) {
  RaBitQIndex::remove(self, id)
}

///|
pub impl VectorIndex for RaBitQIndex with fn search(self, query, k) {
  RaBitQIndex::search(self, query, k)
}

///|
pub impl VectorIndex for RaBitQIndex with fn search_filtered(
  self,
  query,
  k,
  pred,
) {
  RaBitQIndex::search_filtered(self, query, k, pred)
}

///|
pub impl VectorIndex for RaBitQIndex with fn len(self) {
  RaBitQIndex::len(self)
}

///|
pub impl VectorIndex for RaBitQIndex with fn encode(self) {
  RaBitQIndex::encode(self)
}
