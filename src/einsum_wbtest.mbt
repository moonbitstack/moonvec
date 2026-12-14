// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "dot_general batched matrix multiplication" {
  let a = arange(start=0.0, stop=12.0) |> reshape([2, 2, 3])
  let b = arange(start=0.0, stop=12.0) |> reshape([2, 3, 2])
  let c = dot_general(a, b, lhs_contract=[2], rhs_contract=[1], lhs_batch=[0], rhs_batch=[
    0,
  ])
  assert_eq(c, matmul(a, b))
}

///|
test "einsum covers matmul, trace, diagonal, transpose, outer, ellipsis, and 3-operand chain" {
  let a = from_doubles([1.0, 2.0, 3.0, 4.0], [2, 2])
  let b = from_doubles([5.0, 6.0, 7.0, 8.0], [2, 2])
  assert_eq(einsum("ij,jk->ik", [a, b]), matmul(a, b))
  assert_eq(einsum("ij->ji", [a]), transpose(a))
  assert_eq(einsum("ii->", [a]).item().to_double(), 5.0)
  assert_eq(einsum("ii->i", [a]).to_doubles(), [1.0, 4.0])
  assert_eq(
    einsum("i,j->ij", [array([1.0, 2.0]), array([3.0, 4.0])]),
    outer(array([1.0, 2.0]), array([3.0, 4.0])),
  )
  let ba = reshape(arange(start=0.0, stop=12.0), [2, 2, 3])
  let bb = reshape(arange(start=0.0, stop=12.0), [2, 3, 2])
  assert_eq(einsum("...ij,...jk->...ik", [ba, bb]), matmul(ba, bb))
  let v = array([1.0, 2.0])
  let chain = einsum("i,ij,j->", [v, a, v])
  assert_eq(chain.item().to_double(), 27.0)
}
