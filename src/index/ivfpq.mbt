// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Inverted File with true `M`-subspace `UInt8` Product Quantization (`IvfPq`, Jégou et al. 2011).
///
/// Stores coarse centroids plus residual subspace codebooks (`codebooks[sub][k]`), encoding each
/// indexed vector as `m_sub` compact bytes and scoring candidates with Asymmetric Distance
/// Computation (ADC) lookup tables.
pub struct IvfPq {
  metric : Metric
  nlist : Int32
  m_sub : Int32
  ks : Int32
  dim : Int32
  mut n_total : Int32
  centroids : Array[Array[Double]]
  /// `codebooks[subspace][code]` is a centroid of length `dim / m_sub`.
  codebooks : Array[Array[Array[Double]]]
  /// `lists[cluster]` holds `(id, pq_code_bytes)` entries.
  lists : Array[Array[(Int32, Bytes)]]
  deleted : Array[Bool]
}

///|
fn k_means_sub(
  data : Array[Array[Double]],
  k : Int32,
  iters : Int32,
) -> Array[Array[Double]] {
  let n = data.length()
  if n == 0 {
    return []
  }
  let dim = data[0].length()
  let kk = if k < n { k } else { n }
  let centers : Array[Array[Double]] = Array::makei(kk, fn(c) {
    data[c * n / kk].copy()
  })
  let assign = Array::make(n, 0)
  for _it = 0; _it < iters; _it = _it + 1 {
    for i = 0; i < n; i = i + 1 {
      let mut best_c = 0
      let mut best_d = @dist.l2_sq(data[i][:], centers[0][:])
      for c = 1; c < kk; c = c + 1 {
        let d = @dist.l2_sq(data[i][:], centers[c][:])
        if d < best_d {
          best_d = d
          best_c = c
        }
      }
      assign[i] = best_c
    }
    let sums : Array[Array[Double]] = Array::makei(kk, fn(_) {
      Array::make(dim, 0.0)
    })
    let counts = Array::make(kk, 0)
    for i = 0; i < n; i = i + 1 {
      let c = assign[i]
      counts[c] += 1
      for d = 0; d < dim; d = d + 1 {
        sums[c][d] += data[i][d]
      }
    }
    for c = 0; c < kk; c = c + 1 {
      if counts[c] > 0 {
        let inv = 1.0 / counts[c].to_double()
        for d = 0; d < dim; d = d + 1 {
          centers[c][d] = sums[c][d] * inv
        }
      }
    }
  }
  centers
}

///|
fn IvfPq::encode_residual(self : IvfPq, res : ArrayView[Double]) -> Bytes {
  let sub_dim = self.dim / self.m_sub
  let code = FixedArray::make(self.m_sub, b'\x00')
  for s = 0; s < self.m_sub; s = s + 1 {
    let lo = s * sub_dim
    let sub_vec = res[lo:lo + sub_dim]
    let cb = self.codebooks[s]
    let mut best_k = 0
    let mut best_d = @dist.l2_sq(sub_vec, cb[0][:])
    for k = 1; k < cb.length(); k = k + 1 {
      let d = @dist.l2_sq(sub_vec, cb[k][:])
      if d < best_d {
        best_d = d
        best_k = k
      }
    }
    code[s] = best_k.to_byte()
  }
  Bytes::from_array(code[:])
}

///|
fn IvfPq::nearest_centroid(self : IvfPq, v : ArrayView[Double]) -> Int32 {
  let mut best_c = 0
  let mut best_d = score(self.metric, v, self.centroids[0][:])
  for c = 1; c < self.centroids.length(); c = c + 1 {
    let d = score(self.metric, v, self.centroids[c][:])
    if d < best_d {
      best_d = d
      best_c = c
    }
  }
  best_c
}

///|
/// Builds an `IvfPq` index using `nlist` coarse clusters, `m_sub` product subspaces, and up to
/// `ks` (`<= 256`) codewords per subspace.
pub fn IvfPq::build(
  vecs : Array[Array[Double]],
  nlist~ : Int32 = 4,
  m_sub~ : Int32 = 4,
  ks~ : Int32 = 16,
  metric~ : Metric = L2,
) -> IvfPq {
  let n = vecs.length()
  let k_list = if nlist < n { nlist } else if n > 0 { n } else { 1 }
  let dim = if n > 0 { vecs[0].length() } else { 0 }
  let eff_m = if dim == 0 {
    1
  } else {
    let mut m = if m_sub < dim { m_sub } else { dim }
    if m < 1 {
      m = 1
    }
    while m > 1 && dim % m != 0 {
      m -= 1
    }
    m
  }
  let eff_ks = if ks > 256 { 256 } else if ks < 1 { 1 } else { ks }
  let lists : Array[Array[(Int32, Bytes)]] = Array::makei(k_list, fn(_) { [] })
  if n == 0 {
    return {
      metric,
      nlist: k_list,
      m_sub: eff_m,
      ks: eff_ks,
      dim,
      n_total: 0,
      centroids: [],
      codebooks: [],
      lists,
      deleted: [],
    }
  }
  let centroids = k_means_sub(vecs, k_list, 8)
  let residuals : Array[Array[Double]] = []
  let assigns : Array[Int32] = []
  for i = 0; i < n; i = i + 1 {
    let mut best_c = 0
    let mut best_d = score(metric, vecs[i][:], centroids[0][:])
    for c = 1; c < centroids.length(); c = c + 1 {
      let d = score(metric, vecs[i][:], centroids[c][:])
      if d < best_d {
        best_d = d
        best_c = c
      }
    }
    assigns.push(best_c)
    let r = Array::makei(dim, fn(d) { vecs[i][d] - centroids[best_c][d] })
    residuals.push(r)
  }
  let sub_dim = dim / eff_m
  let codebooks : Array[Array[Array[Double]]] = []
  for s = 0; s < eff_m; s = s + 1 {
    let lo = s * sub_dim
    let sub_data = residuals.map(fn(r) {
      Array::makei(sub_dim, fn(d) { r[lo + d] })
    })
    codebooks.push(k_means_sub(sub_data, eff_ks, 6))
  }
  let idx : IvfPq = {
    metric,
    nlist: centroids.length(),
    m_sub: eff_m,
    ks: eff_ks,
    dim,
    n_total: n,
    centroids,
    codebooks,
    lists,
    deleted: Array::make(n, false),
  }
  for i = 0; i < n; i = i + 1 {
    let code = idx.encode_residual(residuals[i][:])
    idx.lists[assigns[i]].push((i, code))
  }
  idx
}

///|
pub fn IvfPq::add(self : IvfPq, v : Array[Double]) -> Int32 {
  let id = self.n_total
  self.n_total += 1
  self.deleted.push(false)
  if self.centroids.is_empty() {
    return id
  }
  let cid = self.nearest_centroid(v[:])
  let res = Array::makei(self.dim, fn(d) { v[d] - self.centroids[cid][d] })
  let code = self.encode_residual(res[:])
  self.lists[cid].push((id, code))
  id
}

///|
pub fn IvfPq::remove(self : IvfPq, id : Int32) -> Bool {
  if id < 0 || id >= self.deleted.length() || self.deleted[id] {
    return false
  }
  self.deleted[id] = true
  true
}

///|
pub fn IvfPq::len(self : IvfPq) -> Int32 {
  let mut c = 0
  for d in self.deleted {
    if !d {
      c += 1
    }
  }
  c
}

///|
/// Searches using Asymmetric Distance Computation (ADC) lookup tables over the `nprobe` closest
/// Voronoi cells.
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
  let sub_dim = self.dim / self.m_sub
  let out : Array[(Int32, Double)] = []
  for p = 0; p < probe; p = p + 1 {
    let cid = c_dists[p].0
    let cvec = self.centroids[cid]
    let q_res = Array::makei(self.dim, fn(d) { query[d] - cvec[d] })
    // Build ADC distance lookup table: lut[s][code] = ||q_res_s - cb_s[code]||^2
    let lut : Array[Array[Double]] = Array::makei(self.m_sub, fn(s) {
      let lo = s * sub_dim
      let qr_s = q_res[lo:lo + sub_dim]
      let cb = self.codebooks[s]
      Array::makei(cb.length(), fn(code_idx) {
        @dist.l2_sq(qr_s, cb[code_idx][:])
      })
    })
    for entry in self.lists[cid] {
      let id = entry.0
      if id < self.deleted.length() && !self.deleted[id] && pred(id) {
        let code = entry.1
        let mut approx_d = 0.0
        for s = 0; s < self.m_sub; s = s + 1 {
          let cw_idx = code[s].to_int()
          approx_d += lut[s][cw_idx]
        }
        out.push((id, approx_d))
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
pub impl VectorIndex for IvfPq with fn add(self, v) {
  IvfPq::add(self, v)
}

///|
pub impl VectorIndex for IvfPq with fn remove(self, id) {
  IvfPq::remove(self, id)
}

///|
pub impl VectorIndex for IvfPq with fn search(self, query, k) {
  IvfPq::search(self, query, k)
}

///|
pub impl VectorIndex for IvfPq with fn search_filtered(self, query, k, pred) {
  IvfPq::search_filtered(self, query, k, pred)
}

///|
pub impl VectorIndex for IvfPq with fn len(self) {
  IvfPq::len(self)
}

///|
pub impl VectorIndex for IvfPq with fn encode(self) {
  IvfPq::encode(self)
}
