// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn assert_residual(
  a : Csr,
  x : Array[Double],
  b : Array[Double],
  tol : Double,
) -> Unit raise {
  let r = spmv(a, x[:])
  for i = 0; i < b.length(); i = i + 1 {
    assert_true((r[i] - b[i]).abs() < tol)
  }
}

///|
test "sparse CSR/CSC, spmv, spmm, amd, ldlt_solve, cg, gmres, bicgstab" {
  let coo = Coo::new(3, 3)
  coo.push(0, 0, 4.0)
  coo.push(0, 1, 1.0)
  coo.push(1, 0, 1.0)
  coo.push(1, 1, 3.0)
  coo.push(1, 2, 1.0)
  coo.push(2, 1, 1.0)
  coo.push(2, 2, 2.0)
  let a = coo.to_csr()
  let b = [1.0, 2.0, 3.0]
  assert_residual(a, ldlt_solve(a, b[:]), b, 1.0e-10)
  assert_residual(a, cg(a, b[:]), b, 1.0e-9)
  assert_residual(a, gmres(a, b[:]), b, 1.0e-9)
  assert_residual(a, bicgstab(a, b[:]), b, 1.0e-9)
  let sq = spmm(a, a)
  assert_eq(sq.to_dense()[0][0], 17.0)
  assert_eq(amd(a).length(), 3)
}

///|
test "five orderings, symbolic/numeric separation, Spd, Sqd, Sid KKT, Lu, and F128 refinement" {
  // 8x8 banded SPD matrix
  let n = 8
  let coo = Coo::new(n, n)
  for i = 0; i < n; i = i + 1 {
    coo.push(i, i, 4.0)
    if i + 1 < n {
      coo.push(i, i + 1, -1.0)
      coo.push(i + 1, i, -1.0)
    }
  }
  let spd = coo.to_csr()
  for m in [Natural, Amd, Camd, Colamd, Csymamd, NestedDissection] {
    let p = order(spd, ordering=m)
    assert_eq(p.length(), n)
  }
  let sym = SymbolicAnalysis::analyze(spd, ordering=NestedDissection)
  let nf_spd = NumericFactor::factor(sym, spd, kind=Spd)
  let b = Array::makei(n, fn(i) { (i + 1).to_double() })
  let x_spd = nf_spd.solve(b[:])
  assert_residual(spd, x_spd, b, 1.0e-11)
  // Refactor on scaled matrix with same sparsity pattern
  let coo2 = Coo::new(n, n)
  for i = 0; i < n; i = i + 1 {
    coo2.push(i, i, 6.0)
    if i + 1 < n {
      coo2.push(i, i + 1, -1.0)
      coo2.push(i + 1, i, -1.0)
    }
  }
  let spd2 = coo2.to_csr()
  nf_spd.refactor(spd2)
  assert_residual(spd2, nf_spd.solve(b[:]), b, 1.0e-11)

  // Pure KKT saddle-point matrix with zero lower-right block (requires Sid Bunch-Kaufman)
  let kkt_coo = Coo::new(3, 3)
  kkt_coo.push(0, 0, 2.0)
  kkt_coo.push(1, 1, 3.0)
  kkt_coo.push(0, 2, 1.0)
  kkt_coo.push(2, 0, 1.0)
  kkt_coo.push(1, 2, 1.0)
  kkt_coo.push(2, 1, 1.0)
  let kkt = kkt_coo.to_csr()
  let kkt_sym = SymbolicAnalysis::analyze(kkt, ordering=Amd)
  let nf_sid = NumericFactor::factor(kkt_sym, kkt, kind=Sid)
  let kkt_b = [1.0, 2.0, 3.0]
  assert_residual(kkt, nf_sid.solve(kkt_b[:]), kkt_b, 1.0e-12)

  // Non-symmetric sparse LU
  let ns_coo = Coo::new(3, 3)
  ns_coo.push(0, 0, 2.0)
  ns_coo.push(0, 1, 3.0)
  ns_coo.push(1, 0, 1.0)
  ns_coo.push(1, 2, 4.0)
  ns_coo.push(2, 1, 2.0)
  ns_coo.push(2, 2, 5.0)
  let ns = ns_coo.to_csr()
  let ns_sym = SymbolicAnalysis::analyze(ns, ordering=Colamd)
  let nf_lu = NumericFactor::factor(ns_sym, ns, kind=Lu)
  assert_residual(ns, nf_lu.solve(kkt_b[:]), kkt_b, 1.0e-12)

  // Ill-conditioned matrix (kappa ~ 1e8) with F128 residual refinement
  let ill_coo = Coo::new(2, 2)
  ill_coo.push(0, 0, 1.0)
  ill_coo.push(0, 1, 1.0)
  ill_coo.push(1, 0, 1.0)
  ill_coo.push(1, 1, 1.0 + 1.0e-8)
  let ill = ill_coo.to_csr()
  let ill_b = [2.0, 2.0 + 1.0e-8]
  let ill_sym = SymbolicAnalysis::analyze(ill, ordering=Natural)
  let ill_nf = NumericFactor::factor(ill_sym, ill, kind=Sqd, static_reg=1.0e-15)
  let x_ref = refine_solve(ill, ill_nf, ill_b[:])
  let r_f128 = residual_f128(ill, x_ref[:], ill_b[:])
  for ri in r_f128 {
    assert_true(ri.abs() < 1.0e-12)
  }
}

///|
test "preconditioners (Jacobi, SSOR, ILU0, IC0), cg_precond, gmres_precond, minres, lsmr" {
  let n = 16
  let coo = Coo::new(n, n)
  for i = 0; i < n; i = i + 1 {
    coo.push(i, i, 2.0 + 0.5 * i.to_double())
    if i + 1 < n {
      coo.push(i, i + 1, -0.8)
      coo.push(i + 1, i, -0.8)
    }
  }
  let spd = coo.to_csr()
  let b = Array::makei(n, fn(i) { (i + 1).to_double() })

  let (xj, ij) = cg_precond(spd, b[:], JacobiPrecond::build(spd), tol=1.0e-11)
  assert_residual(spd, xj, b, 1.0e-9)
  let (xs, _) = cg_precond(
    spd,
    b[:],
    SsorPrecond::build(spd, omega=1.0),
    tol=1.0e-11,
  )
  assert_residual(spd, xs, b, 1.0e-9)
  let (xic, iic) = cg_precond(spd, b[:], Ic0::build(spd), tol=1.0e-11)
  assert_residual(spd, xic, b, 1.0e-9)
  assert_true(iic <= ij)

  // Non-symmetric matrix for GMRES + ILU0
  let ns_coo = Coo::new(n, n)
  for i = 0; i < n; i = i + 1 {
    ns_coo.push(i, i, 4.0)
    if i + 1 < n {
      ns_coo.push(i, i + 1, -1.5)
      ns_coo.push(i + 1, i, -0.4)
    }
  }
  let ns = ns_coo.to_csr()
  let (xg, _) = gmres_precond(ns, b[:], Ilu0::build(ns), tol=1.0e-11)
  assert_residual(ns, xg, b, 1.0e-9)

  // Symmetric indefinite matrix for MINRES
  let ind_coo = Coo::new(4, 4)
  ind_coo.push(0, 0, 2.0)
  ind_coo.push(1, 1, -3.0)
  ind_coo.push(2, 2, 1.5)
  ind_coo.push(3, 3, -2.0)
  ind_coo.push(0, 1, 0.5)
  ind_coo.push(1, 0, 0.5)
  ind_coo.push(2, 3, 0.4)
  ind_coo.push(3, 2, 0.4)
  let ind = ind_coo.to_csr()
  let ib = [1.0, -2.0, 3.0, -1.0]
  let (xm, _) = minres(ind, ib[:], tol=1.0e-11)
  assert_residual(ind, xm, ib, 1.0e-9)

  // Overdetermined least-squares for LSMR: A^T (A x - b) == 0
  let ls_coo = Coo::new(4, 2)
  ls_coo.push(0, 0, 1.0)
  ls_coo.push(0, 1, 1.0)
  ls_coo.push(1, 0, 1.0)
  ls_coo.push(1, 1, 2.0)
  ls_coo.push(2, 0, 1.0)
  ls_coo.push(2, 1, 3.0)
  ls_coo.push(3, 0, 1.0)
  ls_coo.push(3, 1, 4.0)
  let ls = ls_coo.to_csr()
  let lb = [2.0, 3.0, 5.0, 6.0]
  let (xl, _) = lsmr(ls, lb[:], tol=1.0e-11)
  let r_ls = spmv(ls, xl[:])
  let diff = Array::makei(4, fn(i) { r_ls[i] - lb[i] })
  let grad = spmv(transpose(ls), diff[:])
  for g in grad {
    assert_true(g.abs() < 1.0e-9)
  }
}
