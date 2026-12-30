// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Generalized real Schur decomposition `A = Q S Z^T`, `B = Q T Z^T`.
pub fn qz(
  a : @v.NDArray,
  b : @v.NDArray,
) -> (@v.NDArray, @v.NDArray, @v.NDArray, @v.NDArray) raise @v.Refused {
  let (a0, n, na) = as_matrix(a)
  let (b0, nb, nb2) = as_matrix(b)
  if n != na || nb != n || nb2 != n {
    raise @v.ShapeMismatch(want=[n, n], got=[nb, nb2])
  }
  let s = a0.copy()
  let t = b0.copy()
  let q = eye_arr(n)
  let z = eye_arr(n)
  if n <= 1 {
    let dt = real_dtype(a)
    return (
      matrix(s, n, n, dt),
      matrix(t, n, n, dt),
      matrix(q, n, n, dt),
      matrix(z, n, n, dt),
    )
  }
  for j in 0..<(n - 1) {
    let mut i = n - 1
    while i > j {
      if t[i * n + j] != 0.0 {
        let (cg, sg) = givens(t[(i - 1) * n + j], t[i * n + j])
        apply_row_givens(t, n, i - 1, i, cg, sg, j)
        t[i * n + j] = 0.0
        apply_row_givens(s, n, i - 1, i, cg, sg, 0)
        apply_col_givens(q, n, i - 1, i, cg, sg, n)
      }
      i -= 1
    }
  }
  for j in 0..<(n - 2) {
    let mut i = n - 1
    while i >= j + 2 {
      if s[i * n + j] != 0.0 {
        let (cg, sg) = givens(s[(i - 1) * n + j], s[i * n + j])
        apply_row_givens(s, n, i - 1, i, cg, sg, j)
        s[i * n + j] = 0.0
        apply_row_givens(t, n, i - 1, i, cg, sg, i - 1)
        apply_col_givens(q, n, i - 1, i, cg, sg, n)
      }
      if t[i * n + (i - 1)] != 0.0 {
        let (cg, sg) = givens(t[i * n + i], -t[i * n + (i - 1)])
        apply_col_givens(t, n, i - 1, i, cg, sg, i + 1)
        t[i * n + (i - 1)] = 0.0
        apply_col_givens(s, n, i - 1, i, cg, sg, n)
        apply_col_givens(z, n, i - 1, i, cg, sg, n)
      }
      i -= 1
    }
  }
  let eps = 2.220446049250313e-16
  let mut hi = n - 1
  let mut iter = 0
  let max_iter = 80 * n + 120
  while hi > 0 && iter < max_iter {
    for i in 1..<=hi {
      let sc = s[(i - 1) * n + (i - 1)].abs() + s[i * n + i].abs()
      let ref_s = if sc > 0.0 { sc } else { 1.0 }
      if s[i * n + (i - 1)].abs() <= eps * ref_s {
        s[i * n + (i - 1)] = 0.0
      }
    }
    if s[hi * n + (hi - 1)] == 0.0 {
      hi -= 1
      iter = 0
      continue
    }
    let mut lo = hi - 1
    while lo > 0 && s[lo * n + (lo - 1)] != 0.0 {
      lo -= 1
    }
    if hi - lo == 1 {
      let t00 = t[lo * n + lo]
      let t11 = t[hi * n + hi]
      if t00.abs() > eps && t11.abs() > eps {
        let a00 = s[lo * n + lo] / t00
        let a11 = s[hi * n + hi] / t11
        let a01 = (s[lo * n + hi] - a11 * t[lo * n + hi]) / t00
        let a10 = s[hi * n + lo] / t11
        let hd = 0.5 * (a00 - a11)
        let disc = hd * hd + a01 * a10
        if disc < 0.0 {
          hi -= 2
          iter = 0
          continue
        }
      }
    }
    iter += 1
    let t_hi = t[hi * n + hi]
    let shift = if iter % 10 == 0 {
      s[hi * n + (hi - 1)] / (if t_hi.abs() > eps { t_hi } else { 1.0 })
    } else if t_hi.abs() > eps {
      let t_hm = t[(hi - 1) * n + (hi - 1)]
      if t_hm.abs() > eps {
        let a00 = s[(hi - 1) * n + (hi - 1)] / t_hm
        let a11 = s[hi * n + hi] / t_hi
        let a01 = (s[(hi - 1) * n + hi] - a11 * t[(hi - 1) * n + hi]) / t_hm
        let a10 = s[hi * n + (hi - 1)] / t_hi
        let tr = 0.5 * (a00 + a11)
        let hd = 0.5 * (a00 - a11)
        let disc = hd * hd + a01 * a10
        if disc >= 0.0 {
          let sq = disc.sqrt()
          let l1 = tr + sq
          let l2 = tr - sq
          if (l1 - a11).abs() <= (l2 - a11).abs() {
            l1
          } else {
            l2
          }
        } else {
          tr
        }
      } else {
        s[hi * n + hi] / t_hi
      }
    } else {
      0.0
    }
    let x0 = s[lo * n + lo] - shift * t[lo * n + lo]
    let x1 = s[(lo + 1) * n + lo]
    let (cg0, sg0) = givens(x0, x1)
    apply_row_givens(s, n, lo, lo + 1, cg0, sg0, lo)
    apply_row_givens(t, n, lo, lo + 1, cg0, sg0, lo)
    apply_col_givens(q, n, lo, lo + 1, cg0, sg0, n)
    for k in lo..<hi {
      let (cr, sr) = givens(t[(k + 1) * n + (k + 1)], -t[(k + 1) * n + k])
      apply_col_givens(t, n, k, k + 1, cr, sr, k + 2)
      t[(k + 1) * n + k] = 0.0
      apply_col_givens(s, n, k, k + 1, cr, sr, n)
      apply_col_givens(z, n, k, k + 1, cr, sr, n)
      if k + 2 <= hi {
        let (cl, sl) = givens(s[(k + 1) * n + k], s[(k + 2) * n + k])
        apply_row_givens(s, n, k + 1, k + 2, cl, sl, k)
        s[(k + 2) * n + k] = 0.0
        apply_row_givens(t, n, k + 1, k + 2, cl, sl, k + 1)
        apply_col_givens(q, n, k + 1, k + 2, cl, sl, n)
      }
    }
  }
  let dt = real_dtype(a)
  (
    matrix(s, n, n, dt),
    matrix(t, n, n, dt),
    matrix(q, n, n, dt),
    matrix(z, n, n, dt),
  )
}
