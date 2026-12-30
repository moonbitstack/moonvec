// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "qr_pivoted slogdet cond polar" {
  let a = @v.from_doubles([3.0, 1.0, 0.0, 1.0, 2.0, 1.0, 0.0, 1.0, 4.0], [3, 3])
  let (q, r, perm) = qr_pivoted(a)
  let qr_prod = @v.matmul(q, r).to_doubles()
  let av = a.to_doubles()
  for i = 0; i < 3; i = i + 1 {
    for j = 0; j < 3; j = j + 1 {
      assert_true((qr_prod[i * 3 + j] - av[i * 3 + perm[j]]).abs() < 1.0e-11)
    }
  }
  let (sgn, ld) = slogdet(a)
  let d = det(a)
  assert_true((sgn * @math.exp(ld) - d).abs() < 1.0e-10)
  assert_true(cond(a) > 1.0)
  let (u, p) = polar(a)
  let up = @v.matmul(u, p).to_doubles()
  for i = 0; i < 9; i = i + 1 {
    assert_true((up[i] - av[i]).abs() < 1.0e-11)
  }
}

///|
test "solve_care and solve_dare residuals" {
  // Simple stable 2D double integrator-like system
  let a = @v.from_doubles([0.0, 1.0, 0.0, -1.0], [2, 2])
  let b = @v.from_doubles([0.0, 1.0], [2, 1])
  let q = @v.from_doubles([1.0, 0.0, 0.0, 1.0], [2, 2])
  let r = @v.from_doubles([1.0], [1, 1])
  let x = solve_care(a, b, q, r)
  let atx = @v.matmul(@v.transpose(a), x)
  let xa = @v.matmul(x, a)
  let xb = @v.matmul(x, b)
  let term = @v.matmul(xb, @v.transpose(xb))
  let res = @v.add(@v.subtract(@v.add(atx, xa), term), q).to_doubles()
  for v in res {
    assert_true(v.abs() < 1.0e-9)
  }
  // DARE: discrete system
  let ad = @v.from_doubles([0.8, 0.1, 0.0, 0.7], [2, 2])
  let xd = solve_dare(ad, b, q, r)
  let bt = @v.transpose(b)
  let adt = @v.transpose(ad)
  let r_btxb = @v.add(r, @v.matmul(bt, @v.matmul(xd, b)))
  let k_rhs = @v.matmul(bt, @v.matmul(xd, ad))
  let k_gain = solve(r_btxb, k_rhs)
  let adtxad = @v.matmul(adt, @v.matmul(xd, ad))
  let mid = @v.matmul(adt, @v.matmul(xd, @v.matmul(b, k_gain)))
  let res_d = @v.add(@v.subtract(@v.subtract(adtxad, xd), mid), q).to_doubles()
  for v in res_d {
    assert_true(v.abs() < 1.0e-9)
  }
}

///|
test "rsvd rpca interpolative_decomp and hutchpp_trace" {
  // Rank-2 matrix 10x8
  let vals = Array::makei(10 * 8, fn(idx) {
    let r = (idx / 8).to_double()
    let c = (idx % 8).to_double()
    (r + 1.0) * (c + 2.0) + @math.sin(r * 0.3) * @math.cos(c * 0.5)
  })
  let a = @v.from_doubles(vals, [10, 8])
  let (u, s, vt) = rsvd(a, k=2, oversample=4, n_iter=3)
  let recon = @v.matmul(
    @v.matmul(
      u,
      @v.from_doubles([s.to_doubles()[0], 0.0, 0.0, s.to_doubles()[1]], [2, 2]),
    ),
    vt,
  ).to_doubles()
  let mut err = 0.0
  for i = 0; i < vals.length(); i = i + 1 {
    let d = (recon[i] - vals[i]).abs()
    if d > err {
      err = d
    }
  }
  assert_true(err < 1.0e-8)
  let (comps, _, mean) = rpca(a, n_components=2)
  assert_eq(comps.shape(), [2, 8])
  assert_eq(mean.shape(), [8])
  let (cols, proj) = interpolative_decomp(a, k=2)
  assert_eq(cols.length(), 2)
  assert_eq(proj.shape(), [2, 8])
  let diag = [5.0, 3.0, 2.0, 1.0, 0.5, 0.25]
  let tr_est = hutchpp_trace(
    fn(v) { Array::makei(6, fn(i) { diag[i] * v[i] }) },
    n=6,
    n_probes=36,
  )
  assert_true((tr_est - 11.75).abs() < 1.0e-6)
}
