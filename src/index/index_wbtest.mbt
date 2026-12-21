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
  // Tombstone remove + predicate filter + encode/decode round-trip
  assert_true(hnsw.remove(3))
  assert_true(!hnsw.remove(3))
  assert_eq(hnsw.search(q[:], 1)[0].0 != 3, true)
  let filt = hnsw.search_filtered(q[:], 2, fn(id) { id % 2 == 0 })
  for pair in filt {
    assert_true(pair.0 % 2 == 0)
  }
  let hbytes = hnsw.encode()
  let hdec = Hnsw::decode(hbytes).unwrap()
  assert_eq(hdec.search(q[:], 1)[0].0, hnsw.search(q[:], 1)[0].0)
  let ifilt = ivf.search_filtered(q[:], 2, fn(id) { id < 3 }, nprobe=2)
  for pair in ifilt {
    assert_true(pair.0 < 3)
  }
  let ibytes = ivf.encode()
  let idec = IvfPq::decode(ibytes).unwrap()
  assert_eq(idec.search(q[:], 1, nprobe=2)[0].0, 3)
  assert_true(Hnsw::decode(b"bad") is None)
  assert_true(IvfPq::decode(b"bad") is None)
}
