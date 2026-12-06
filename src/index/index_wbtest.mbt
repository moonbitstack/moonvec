///|
test "Flat, KdTree, Hnsw, IvfPq agree on nearest neighbors" {
  let vecs = [
    [0.0, 0.0],
    [1.0, 0.0],
    [0.0, 1.0],
    [5.0, 5.0],
    [6.0, 5.0],
    [5.0, 6.0],
  ]
  let flat = Flat::new()
  let hnsw = Hnsw::new()
  for v in vecs {
    let _ = flat.add(v)
    let _ = hnsw.add(v)
  }
  let kd = KdTree::build(vecs)
  let ivf = IvfPq::build(vecs, nlist=2)
  let q = [5.1, 5.1]
  let r_flat = flat.search(q[:], 2)
  let r_kd = kd.search(q[:], 2)
  let r_hnsw = hnsw.search(q[:], 2)
  let r_ivf = ivf.search(q[:], 2, nprobe=2)
  assert_eq(r_flat[0].0, 3)
  assert_eq(r_kd[0].0, 3)
  assert_eq(r_hnsw[0].0, 3)
  assert_eq(r_ivf[0].0, 3)
}
