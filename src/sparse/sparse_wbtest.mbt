///|
test "sparse CSR/CSC, spmv, spmm, amd, ldlt_solve, cg, gmres" {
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
  let x_ldlt = ldlt_solve(a, b[:])
  let x_cg = cg(a, b[:])
  let x_gm = gmres(a, b[:])
  let r1 = spmv(a, x_ldlt[:])
  let r2 = spmv(a, x_cg[:])
  let r3 = spmv(a, x_gm[:])
  for i = 0; i < 3; i = i + 1 {
    assert_true((r1[i] - b[i]).abs() < 1.0e-10)
    assert_true((r2[i] - b[i]).abs() < 1.0e-9)
    assert_true((r3[i] - b[i]).abs() < 1.0e-9)
  }
  let sq = spmm(a, a)
  assert_eq(sq.to_dense()[0][0], 17.0)
  assert_eq(amd(a).length(), 3)
}
