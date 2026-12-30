// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// The singular value decomposition by one-sided Jacobi rotations: `a = u s vᵀ`, with the singular
/// values in descending order.
pub fn svd(
  a : @v.NDArray,
) -> (@v.NDArray, @v.NDArray, @v.NDArray) raise @v.Refused {
  let (values, m, n) = as_matrix(a)
  let transpose_first = m < n
  let rows = if transpose_first { n } else { m }
  let columns = if transpose_first { m } else { n }
  let work = Array::make(rows * columns, 0.0)
  for i in 0..<rows {
    for j in 0..<columns {
      work[i * columns + j] = if transpose_first {
        values[j * n + i]
      } else {
        values[i * columns + j]
      }
    }
  }
  let v = Array::make(columns * columns, 0.0)
  for i in 0..<columns {
    v[i * columns + i] = 1.0
  }
  let mut sweep = 0
  while sweep < 60 {
    let mut rotated = false
    for left in 0..<columns {
      for right in (left + 1)..<columns {
        let mut alpha = 0.0
        let mut beta = 0.0
        let mut gamma = 0.0
        for row in 0..<rows {
          let a_row = work[row * columns + left]
          let b_row = work[row * columns + right]
          alpha = alpha + a_row * a_row
          beta = beta + b_row * b_row
          gamma = gamma + a_row * b_row
        }
        if gamma == 0.0 {
          continue
        }
        let tolerance = 1.0e-17 * alpha.sqrt() * beta.sqrt()
        if gamma.abs() <= tolerance {
          continue
        }
        rotated = true
        let zeta = (beta - alpha) / (2.0 * gamma)
        let t = sign_of(zeta) / (zeta.abs() + (1.0 + zeta * zeta).sqrt())
        let cosine = 1.0 / (1.0 + t * t).sqrt()
        let sine = cosine * t
        for row in 0..<rows {
          let a_row = work[row * columns + left]
          let b_row = work[row * columns + right]
          work[row * columns + left] = cosine * a_row - sine * b_row
          work[row * columns + right] = sine * a_row + cosine * b_row
        }
        for row in 0..<columns {
          let a_row = v[row * columns + left]
          let b_row = v[row * columns + right]
          v[row * columns + left] = cosine * a_row - sine * b_row
          v[row * columns + right] = sine * a_row + cosine * b_row
        }
      }
    }
    if !rotated {
      break
    }
    sweep = sweep + 1
  }
  let singular = Array::make(columns, 0.0)
  for column in 0..<columns {
    let mut total = 0.0
    for row in 0..<rows {
      let value = work[row * columns + column]
      total = total + value * value
    }
    singular[column] = total.sqrt()
  }
  let order = Array::makei(columns, fn(i) { i })
  order.sort_by(fn(left, right) {
    let a_value = singular[left]
    let b_value = singular[right]
    if b_value < a_value {
      -1
    } else if b_value > a_value {
      1
    } else {
      left.compare(right)
    }
  })
  let sorted = Array::make(columns, 0.0)
  let u = Array::make(rows * columns, 0.0)
  let vt = Array::make(columns * columns, 0.0)
  for i in 0..<columns {
    let from = order[i]
    sorted[i] = singular[from]
    for row in 0..<rows {
      u[row * columns + i] = if singular[from] == 0.0 {
        0.0
      } else {
        work[row * columns + from] / singular[from]
      }
    }
    for column in 0..<columns {
      vt[i * columns + column] = v[column * columns + from]
    }
  }
  let dtype = real_dtype(a)
  if transpose_first {
    let transposed_u = Array::make(rows * columns, 0.0)
    for i in 0..<rows {
      for j in 0..<columns {
        transposed_u[j * rows + i] = u[i * columns + j]
      }
    }
    (
      matrix(vt, columns, columns, dtype),
      vector(sorted, dtype),
      matrix(transposed_u, columns, rows, dtype),
    )
  } else {
    (
      matrix(u, rows, columns, dtype),
      vector(sorted, dtype),
      matrix(vt, columns, columns, dtype),
    )
  }
}

///|
/// Moore-Penrose pseudoinverse via SVD, zeroing singular values <= `rcond * max(s)`.
pub fn pinv(
  a : @v.NDArray,
  rcond~ : Double = 1.0e-15,
) -> @v.NDArray raise @v.Refused {
  let (_, m, n) = as_matrix(a)
  let (u, s, vt) = svd(a)
  let s_vals = s.to_doubles()
  let mut max_s = 0.0
  for sv in s_vals {
    if sv > max_s {
      max_s = sv
    }
  }
  let cutoff = rcond * max_s
  let k = s_vals.length()
  let u_vals = u.to_doubles()
  let vt_vals = vt.to_doubles()
  let out = Array::make(n * m, 0.0)
  for r in 0..<k {
    let sv = s_vals[r]
    if sv > cutoff {
      let inv_s = 1.0 / sv
      for i in 0..<n {
        let vi = vt_vals[r * n + i] * inv_s
        for j in 0..<m {
          out[i * m + j] = out[i * m + j] + vi * u_vals[j * k + r]
        }
      }
    }
  }
  matrix(out, n, m, real_dtype(a))
}

///|
/// 2-norm condition number `sigma_max / sigma_min` via SVD.
pub fn cond(a : @v.NDArray) -> Double raise @v.Refused {
  let (_, s, _) = svd(a)
  let sv = s.to_doubles()
  if sv.is_empty() {
    return 0.0
  }
  let s_max = sv[0]
  let s_min = sv[sv.length() - 1]
  if s_min <= 0.0 {
    @double.infinity
  } else {
    s_max / s_min
  }
}

///|
/// Polar decomposition `A = U @ P` where `U` is orthogonal (`U^T U = I`) and `P` is symmetric
/// positive semi-definite.
pub fn polar(a : @v.NDArray) -> (@v.NDArray, @v.NDArray) raise @v.Refused {
  let (u_svd, s, vt) = svd(a)
  let u = @v.matmul(u_svd, vt)
  let p = @v.matmul(@v.transpose(u), a)
  ignore(s)
  (u, p)
}

///|
/// Sign and natural logarithm of the absolute value of the determinant: `(sign, logabsdet)`.
pub fn slogdet(a : @v.NDArray) -> (Double, Double) raise @v.Refused {
  let (values, n, cols) = as_matrix(a)
  if n != cols {
    raise @v.NotSolvable(message="slogdet needs a square matrix")
  }
  let (lu, swaps, singular) = lu_factor(values, n)
  if singular {
    return (0.0, @double.neg_infinity)
  }
  let mut sign = 1.0
  for i in 0..<n {
    if swaps[i] != i {
      sign = -sign
    }
  }
  let mut log_abs = 0.0
  for i in 0..<n {
    let d = lu[i * n + i]
    if d == 0.0 {
      return (0.0, @double.neg_infinity)
    }
    if d < 0.0 {
      sign = -sign
      log_abs = log_abs + @math.ln(-d)
    } else {
      log_abs = log_abs + @math.ln(d)
    }
  }
  (sign, log_abs)
}
