// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Computes eigenvalues and right eigenvectors of a general real square matrix.
/// Returns `(vals, vecs)` as `C128` arrays of shapes `[n]` and `[n, n]`.
pub fn eig(a : @v.NDArray) -> (@v.NDArray, @v.NDArray) raise @v.Refused {
  let (vals, n, cols) = as_matrix(a)
  if n != cols {
    raise @v.NotSolvable(message="eig needs a square matrix")
  }
  let (t, z) = compute_schur_raw(vals, n)
  let blocks = schur_blocks(t, n)
  let eig_re : Array[Double] = []
  let eig_im : Array[Double] = []
  for blk in blocks {
    let (i, sz) = blk
    if sz == 1 {
      eig_re.push(t[i * n + i])
      eig_im.push(0.0)
    } else {
      let a11 = t[i * n + i]
      let a12 = t[i * n + i + 1]
      let a21 = t[(i + 1) * n + i]
      let a22 = t[(i + 1) * n + i + 1]
      let tr = 0.5 * (a11 + a22)
      let hd = 0.5 * (a11 - a22)
      let disc = hd * hd + a12 * a21
      if disc >= 0.0 {
        let sq = disc.sqrt()
        eig_re.push(tr + sq)
        eig_im.push(0.0)
        eig_re.push(tr - sq)
        eig_im.push(0.0)
      } else {
        let im = (-disc).sqrt()
        eig_re.push(tr)
        eig_im.push(im)
        eig_re.push(tr)
        eig_im.push(-im)
      }
    }
  }
  let vecs_re = Array::make(n * n, 0.0)
  let vecs_im = Array::make(n * n, 0.0)
  for ev_idx in 0..<n {
    let lr = eig_re[ev_idx]
    let li = eig_im[ev_idx]
    let yr = Array::make(n, 0.0)
    let yi = Array::make(n, 0.0)
    let mut owner = 0
    let mut best_d = 1.0e300
    for blk in blocks {
      let (bi, bsz) = blk
      if bsz == 1 {
        let d = (t[bi * n + bi] - lr).abs() + li.abs()
        if d <= best_d {
          best_d = d
          owner = bi
        }
      } else {
        let a11 = t[bi * n + bi]
        let a12 = t[bi * n + bi + 1]
        let a21 = t[(bi + 1) * n + bi]
        let a22 = t[(bi + 1) * n + bi + 1]
        let tr = 0.5 * (a11 + a22)
        let hd = 0.5 * (a11 - a22)
        let disc = hd * hd + a12 * a21
        let d = if disc >= 0.0 {
          let sq = disc.sqrt()
          let d1 = (tr + sq - lr).abs() + li.abs()
          let d2 = (tr - sq - lr).abs() + li.abs()
          d1.min(d2)
        } else {
          (tr - lr).abs() + ((-disc).sqrt() - li.abs()).abs()
        }
        if d <= best_d {
          best_d = d
          owner = bi + 1
        }
      }
    }
    let mut start_row = owner - 1
    let mut is_2x2_owner = false
    for blk in blocks {
      if blk.1 == 2 && (blk.0 == owner || blk.0 + 1 == owner) {
        is_2x2_owner = true
        let bi = blk.0
        let a11 = t[bi * n + bi]
        let a12 = t[bi * n + bi + 1]
        let a21 = t[(bi + 1) * n + bi]
        let a22 = t[(bi + 1) * n + bi + 1]
        if a12.abs() >= a21.abs() {
          yr[bi] = a12
          yi[bi] = 0.0
          yr[bi + 1] = lr - a11
          yi[bi + 1] = li
        } else {
          yr[bi] = lr - a22
          yi[bi] = li
          yr[bi + 1] = a21
          yi[bi + 1] = 0.0
        }
        start_row = bi - 1
      }
    }
    if !is_2x2_owner {
      yr[owner] = 1.0
      yi[owner] = 0.0
    }
    let mut r = start_row
    while r >= 0 {
      if r > 0 && t[r * n + r - 1].abs() > 0.0 {
        let r0 = r - 1
        let mut rhs0_r = 0.0
        let mut rhs0_i = 0.0
        let mut rhs1_r = 0.0
        let mut rhs1_i = 0.0
        for c in (r + 1)..<n {
          rhs0_r -= t[r0 * n + c] * yr[c]
          rhs0_i -= t[r0 * n + c] * yi[c]
          rhs1_r -= t[r * n + c] * yr[c]
          rhs1_i -= t[r * n + c] * yi[c]
        }
        let m00 = t[r0 * n + r0] - lr
        let m01 = t[r0 * n + r]
        let m10 = t[r * n + r0]
        let m11 = t[r * n + r] - lr
        let sys = [
          m00,
          li,
          m01,
          0.0,
          -li,
          m00,
          0.0,
          m01,
          m10,
          0.0,
          m11,
          li,
          0.0,
          m10,
          -li,
          m11,
        ]
        let rhs = [rhs0_r, rhs0_i, rhs1_r, rhs1_i]
        let (lu, swaps, sing) = lu_factor(sys, 4)
        if !sing {
          let w = rhs.copy()
          apply_swaps(w, swaps, 4, 1)
          for ii in 1..<4 {
            let mut s = w[ii]
            for jj in 0..<ii {
              s -= lu[ii * 4 + jj] * w[jj]
            }
            w[ii] = s
          }
          let mut ii = 3
          while ii >= 0 {
            let mut s = w[ii]
            for jj in (ii + 1)..<4 {
              s -= lu[ii * 4 + jj] * w[jj]
            }
            w[ii] = s / lu[ii * 4 + ii]
            ii -= 1
          }
          yr[r0] = w[0]
          yi[r0] = w[1]
          yr[r] = w[2]
          yi[r] = w[3]
        }
        r -= 2
      } else {
        let mut sr = 0.0
        let mut si = 0.0
        for c in (r + 1)..<n {
          sr -= t[r * n + c] * yr[c]
          si -= t[r * n + c] * yi[c]
        }
        let dr = t[r * n + r] - lr
        let di = -li
        let denom = dr * dr + di * di
        if denom > 1.0e-30 {
          yr[r] = (sr * dr + si * di) / denom
          yi[r] = (si * dr - sr * di) / denom
        }
        r -= 1
      }
    }
    let mut norm_sq = 0.0
    for row in 0..<n {
      let mut vr = 0.0
      let mut vi = 0.0
      for c in 0..<n {
        vr += z[row * n + c] * yr[c]
        vi += z[row * n + c] * yi[c]
      }
      vecs_re[row * n + ev_idx] = vr
      vecs_im[row * n + ev_idx] = vi
      norm_sq += vr * vr + vi * vi
    }
    let norm = norm_sq.sqrt()
    if norm > 0.0 {
      for row in 0..<n {
        vecs_re[row * n + ev_idx] /= norm
        vecs_im[row * n + ev_idx] /= norm
      }
    }
  }
  let val_nums = Array::makei(n, fn(i) {
    @v.complex_number(eig_re[i], eig_im[i])
  })
  let vec_nums = Array::makei(n * n, fn(i) {
    @v.complex_number(vecs_re[i], vecs_im[i])
  })
  (
    @v.from_numbers(val_nums, [n], dtype=@v.C128),
    @v.from_numbers(vec_nums, [n, n], dtype=@v.C128),
  )
}
