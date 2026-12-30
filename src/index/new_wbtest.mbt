// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn search_via_trait(
  idx : &VectorIndex,
  q : ArrayView[Double],
  k : Int32,
) -> Array[(Int32, Double)] {
  idx.search(q, k)
}

///|
test "index config and multi-layer hnsw ivfpq vamana rabitq" {
  let cfg = IndexConfig::resolve(m=8, ef_search=40, alpha=1.25)
  assert_eq(cfg.m, 8)
  assert_eq(cfg.ef_search, 40)
  let vecs : Array[Array[Double]] = Array::makei(40, fn(i) {
    let f = i.to_double()
    [
      @math.sin(f * 0.7),
      @math.cos(f * 0.3),
      f * 0.05,
      @math.sin(f * 1.1) * 0.5,
      @math.cos(f * 0.5),
      f * 0.02,
      @math.sin(f * 0.9),
      @math.cos(f * 0.4),
    ]
  })
  let q = vecs[17][:]
  let hnsw = Hnsw::new(metric=L2, m=8, ef_construction=32, ef_search=32)
  for v in vecs {
    let _ = hnsw.add(v)
  }
  let hr = search_via_trait(hnsw, q, 1)
  assert_eq(hr[0].0, 17)
  let enc = hnsw.encode()
  let hnsw2 = Hnsw::decode(enc).unwrap()
  assert_eq(hnsw2.search(q, 1)[0].0, 17)
  assert_true(hnsw2.remove(17))
  assert_true(hnsw2.search(q, 1)[0].0 != 17)
  let ivf = IvfPq::build(vecs, nlist=4, m_sub=4, ks=8, metric=L2)
  let ir = search_via_trait(ivf, q, 3)
  assert_true(ir.length() >= 1)
  assert_true(ivf.remove(ir[0].0))
  let ivf2 = IvfPq::decode(ivf.encode()).unwrap()
  assert_eq(ivf2.len(), ivf.len())
  assert_true(ivf2.search(q, 3).all(fn(p) { p.0 != ir[0].0 }))
  let vam = Vamana::build(
    vecs,
    metric=L2,
    r=8,
    l_build=24,
    l_search=24,
    alpha=1.2,
  )
  assert_eq(search_via_trait(vam, q, 1)[0].0, 17)
  let vam2 = Vamana::decode(vam.encode()).unwrap()
  assert_eq(vam2.search(q, 1)[0].0, 17)
  let rq = RaBitQIndex::build(vecs, metric=L2, rerank_k=16)
  assert_eq(search_via_trait(rq, q, 1)[0].0, 17)
  let rq2 = RaBitQIndex::decode(rq.encode()).unwrap()
  assert_eq(rq2.search(q, 1)[0].0, 17)
}
