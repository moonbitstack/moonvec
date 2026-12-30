// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn build_csr(
  m : Int32,
  n : Int32,
  rows : Array[Int32],
  cols : Array[Int32],
  data : Array[Double],
) -> Csr {
  let coo = Coo::new(m, n)
  for i = 0; i < rows.length(); i = i + 1 {
    coo.push(rows[i], cols[i], data[i])
  }
  coo.to_csr()
}

///|
test "sparse inertia ilut and minres_precond" {
  // Saddle point 3x3 symmetric indefinite matrix: [[2, 0, 1], [0, 3, 1], [1, 1, 0]]
  let a = build_csr(3, 3, [0, 0, 1, 1, 2, 2], [0, 2, 1, 2, 0, 1], [
    2.0, 1.0, 3.0, 1.0, 1.0, 1.0,
  ])
  let sym = SymbolicAnalysis::analyze(a, ordering=Amd)
  let nf = NumericFactor::factor(sym, a, kind=Sid)
  let (pos, neg, zero) = nf.inertia()
  assert_eq(pos, 2)
  assert_eq(neg, 1)
  assert_eq(zero, 0)
  // ILUT preconditioned GMRES on diagonally dominant 4x4 system
  let a2 = build_csr(
    4,
    4,
    [0, 0, 1, 1, 1, 2, 2, 2, 3, 3],
    [0, 1, 0, 1, 2, 1, 2, 3, 2, 3],
    [4.0, -1.0, -0.5, 4.0, -1.0, -0.5, 4.0, -1.0, -0.5, 4.0],
  )
  let ilut = Ilut::build(a2, drop_tol=1.0e-5, fill_factor=5)
  let b2 = [3.0, 2.5, 2.5, 3.5]
  let (x_g, it_g) = gmres_precond(a2, b2[:], ilut, tol=1.0e-10)
  assert_true(it_g <= 10)
  let ax = spmv(a2, x_g[:])
  for i = 0; i < 4; i = i + 1 {
    assert_true((ax[i] - b2[i]).abs() < 1.0e-9)
  }
  // Preconditioned MINRES on SPD tridiagonal
  let a3 = build_csr(3, 3, [0, 0, 1, 1, 1, 2, 2], [0, 1, 0, 1, 2, 1, 2], [
    4.0, -1.0, -1.0, 4.0, -1.0, -1.0, 4.0,
  ])
  let jac = JacobiPrecond::build(a3)
  let b3 = [3.0, 2.0, 3.0]
  let (x_m, it_m) = minres_precond(a3, b3[:], jac, tol=1.0e-10)
  assert_true(it_m <= 10)
  let ax3 = spmv(a3, x_m[:])
  for i = 0; i < 3; i = i + 1 {
    assert_true((ax3[i] - b3[i]).abs() < 1.0e-9)
  }
}
