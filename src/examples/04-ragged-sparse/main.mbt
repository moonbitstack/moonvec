// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Demonstrates ragged nested arrays, einsum contractions, symbolic/numeric sparse KKT solves
/// with F128 refinement, and arbitrary-degree B-spline derivatives.
fn main raise {
  let r = @ragged.Ragged::from_rows([[1.0, 2.0], [], [3.0, 4.0, 5.0]])
  println("ragged row sums: " + r.row_sums().to_string())

  let a = @vec.matrix([[1.0, 2.0], [3.0, 4.0]])
  let b = @vec.matrix([[5.0, 6.0], [7.0, 8.0]])
  println("einsum matmul: " + @vec.einsum("ij,jk->ik", [a, b]).to_string())

  let kkt_coo = @sparse.Coo::new(3, 3)
  kkt_coo.push(0, 0, 2.0)
  kkt_coo.push(1, 1, 3.0)
  kkt_coo.push(0, 2, 1.0)
  kkt_coo.push(2, 0, 1.0)
  kkt_coo.push(1, 2, 1.0)
  kkt_coo.push(2, 1, 1.0)
  let kkt = kkt_coo.to_csr()
  let sym = @sparse.SymbolicAnalysis::analyze(kkt, ordering=@sparse.Amd)
  let nf = @sparse.NumericFactor::factor(sym, kkt, kind=@sparse.Sid)
  let x = @sparse.refine_solve(kkt, nf, [1.0, 2.0, 3.0][:])
  println("sparse KKT x[0]: " + @vec.format_real(x[0]))

  let xs = [0.0, 1.0, 2.0, 3.0, 4.0]
  let ys = xs.map(fn(t) { t * t * t })
  let sp = @interp.BSpline::interpolate(xs[:], ys[:], degree=3)
  println("bspline d/dx(2.0): " + @vec.format_real(sp.eval_deriv(2.0, order=1)))
}
