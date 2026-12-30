// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Distance/similarity metric used by all `index` structures.
#derive(Eq, @debug.Debug)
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
/// Open extension seam unifying all in-memory vector search indices (`Flat`, `KdTree`, `Hnsw`,
/// `IvfPq`, `Vamana`, `RaBitQIndex`, and user-supplied algorithms).
pub(open) trait VectorIndex {
  fn add(Self, Array[Double]) -> Int32
  fn remove(Self, Int32) -> Bool
  fn search(Self, ArrayView[Double], Int32) -> Array[(Int32, Double)]
  fn search_filtered(Self, ArrayView[Double], Int32, (Int32) -> Bool) -> Array[
    (Int32, Double),
  ]
  fn len(Self) -> Int32
  fn encode(Self) -> Bytes
}

///|
/// Shared `@moonknob`-arbitrated configuration for graph and quantization vector indices.
#derive(Eq, @debug.Debug)
pub(all) struct IndexConfig {
  metric : Metric
  m : Int32
  ef_construction : Int32
  ef_search : Int32
  nlist : Int32
  m_sub : Int32
  nprobe : Int32
  alpha : Double
  rerank_k : Int32
}

///|
pub fn IndexConfig::preset() -> IndexConfig {
  {
    metric: L2,
    m: 16,
    ef_construction: 100,
    ef_search: 64,
    nlist: 8,
    m_sub: 4,
    nprobe: 2,
    alpha: 1.2,
    rerank_k: 32,
  }
}

///|
#callsite(autofill(loc))
pub fn IndexConfig::resolve(
  config? : IndexConfig,
  metric? : Metric,
  m? : Int32,
  ef_construction? : Int32,
  ef_search? : Int32,
  nlist? : Int32,
  m_sub? : Int32,
  nprobe? : Int32,
  alpha? : Double,
  rerank_k? : Int32,
  wins~ : @moonknob.Wins = Extra,
  loc~ : SourceLoc,
) -> IndexConfig {
  ignore(loc)
  let base = match config {
    Some(c) => c
    None => IndexConfig::preset()
  }
  let mg = @moonknob.Merge::new(wins)
  {
    metric: mg.pick("metric", base.metric, metric),
    m: mg.pick("m", base.m, m),
    ef_construction: mg.pick(
      "ef_construction",
      base.ef_construction,
      ef_construction,
    ),
    ef_search: mg.pick("ef_search", base.ef_search, ef_search),
    nlist: mg.pick("nlist", base.nlist, nlist),
    m_sub: mg.pick("m_sub", base.m_sub, m_sub),
    nprobe: mg.pick("nprobe", base.nprobe, nprobe),
    alpha: mg.pick("alpha", base.alpha, alpha),
    rerank_k: mg.pick("rerank_k", base.rerank_k, rerank_k),
  }
}
