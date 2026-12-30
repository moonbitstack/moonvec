// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// The thin QR factorisation by Householder reflections: `q` is `m` by `k` with orthonormal columns
/// and `r` is `k` by `n` upper triangular, where `k = min(m, n)`.
pub fn qr(a : @v.NDArray) -> (@v.NDArray, @v.NDArray) raise @v.Refused {
  let (values, m, n) = as_matrix(a)
  let k = if m < n { m } else { n }
  let working = values.copy()
  let reflectors = Array::make(k * m, 0.0)
  let taus = Array::make(k, 0.0)
  for step in 0..<k {
    let mut norm = 0.0
    for row in step..<m {
      let value = working[row * n + step]
      norm = norm + value * value
    }
    norm = norm.sqrt()
    if norm == 0.0 {
      taus[step] = 0.0
      continue
    }
    let leading = working[step * n + step]
    let alpha = if leading >= 0.0 { -norm } else { norm }
    let denominator = leading - alpha
    reflectors[step * m + step] = 1.0
    for row in (step + 1)..<m {
      reflectors[step * m + row] = working[row * n + step] / denominator
    }
    let mut squared = 0.0
    for row in step..<m {
      squared = squared +
        reflectors[step * m + row] * reflectors[step * m + row]
    }
    taus[step] = 2.0 / squared
    for column in step..<n {
      let mut dot = 0.0
      for row in step..<m {
        dot = dot + reflectors[step * m + row] * working[row * n + column]
      }
      let scale = taus[step] * dot
      for row in step..<m {
        working[row * n + column] = working[row * n + column] -
          scale * reflectors[step * m + row]
      }
    }
  }
  let r = Array::make(k * n, 0.0)
  for row in 0..<k {
    for column in row..<n {
      r[row * n + column] = working[row * n + column]
    }
  }
  let q = Array::make(m * k, 0.0)
  for column in 0..<k {
    q[column * k + column] = 1.0
  }
  let mut step = k - 1
  while step >= 0 {
    if taus[step] != 0.0 {
      for column in 0..<k {
        let mut dot = 0.0
        for row in step..<m {
          dot = dot + reflectors[step * m + row] * q[row * k + column]
        }
        let scale = taus[step] * dot
        for row in step..<m {
          q[row * k + column] = q[row * k + column] -
            scale * reflectors[step * m + row]
        }
      }
    }
    step = step - 1
  }
  (matrix(q, m, k, real_dtype(a)), matrix(r, k, n, real_dtype(a)))
}

///|
/// Rank-revealing column-pivoted Householder QR: `A[:, perm] = Q @ R`.
///
/// Returns `(q, r, perm)` where `perm` is a column permutation placing largest residual norms first.
pub fn qr_pivoted(
  a : @v.NDArray,
) -> (@v.NDArray, @v.NDArray, Array[Int32]) raise @v.Refused {
  let (values, m, n) = as_matrix(a)
  let k = if m < n { m } else { n }
  let work = values.copy()
  let perm = Array::makei(n, fn(i) { i })
  let reflectors = Array::make(k * m, 0.0)
  let taus = Array::make(k, 0.0)
  for step in 0..<k {
    // Pick column with largest norm in rows step..m.
    let mut best_col = step
    let mut best_norm_sq = -1.0
    for c in step..<n {
      let mut ns = 0.0
      for r in step..<m {
        let v = work[r * n + c]
        ns = ns + v * v
      }
      if ns > best_norm_sq {
        best_norm_sq = ns
        best_col = c
      }
    }
    if best_col != step {
      let tp = perm[step]
      perm[step] = perm[best_col]
      perm[best_col] = tp
      for r in 0..<m {
        let tv = work[r * n + step]
        work[r * n + step] = work[r * n + best_col]
        work[r * n + best_col] = tv
      }
    }
    let norm = best_norm_sq.sqrt()
    if norm == 0.0 {
      taus[step] = 0.0
      continue
    }
    let leading = work[step * n + step]
    let alpha = if leading >= 0.0 { -norm } else { norm }
    let denom = leading - alpha
    reflectors[step * m + step] = 1.0
    for r in (step + 1)..<m {
      reflectors[step * m + r] = work[r * n + step] / denom
    }
    let mut sq = 0.0
    for r in step..<m {
      let rv = reflectors[step * m + r]
      sq = sq + rv * rv
    }
    taus[step] = 2.0 / sq
    for c in step..<n {
      let mut dot = 0.0
      for r in step..<m {
        dot = dot + reflectors[step * m + r] * work[r * n + c]
      }
      let scale = taus[step] * dot
      for r in step..<m {
        work[r * n + c] = work[r * n + c] - scale * reflectors[step * m + r]
      }
    }
  }
  let r = Array::make(k * n, 0.0)
  for row in 0..<k {
    for col in row..<n {
      r[row * n + col] = work[row * n + col]
    }
  }
  let q = Array::make(m * k, 0.0)
  for col in 0..<k {
    q[col * k + col] = 1.0
  }
  let mut step = k - 1
  while step >= 0 {
    if taus[step] != 0.0 {
      for col in 0..<k {
        let mut dot = 0.0
        for row in step..<m {
          dot = dot + reflectors[step * m + row] * q[row * k + col]
        }
        let scale = taus[step] * dot
        for row in step..<m {
          q[row * k + col] = q[row * k + col] -
            scale * reflectors[step * m + row]
        }
      }
    }
    step = step - 1
  }
  (matrix(q, m, k, real_dtype(a)), matrix(r, k, n, real_dtype(a)), perm)
}

///|
/// The least squares solution of `a x = b` for an overdetermined or underdetermined system.
pub fn lstsq(a : @v.NDArray, b : @v.NDArray) -> @v.NDArray raise @v.Refused {
  let (_, m, n) = as_matrix(a)
  if m < n {
    let transposed = @v.transpose(a)
    let gram = @v.matmul(a, transposed)
    let multiplier = solve(gram, b)
    return @v.matmul(transposed, multiplier)
  }
  let (q, r) = qr(a)
  let vector_side = b.ndim() == 1
  let shaped = if vector_side { @v.reshape(b, [b.size(), 1]) } else { b }
  let (right, rows, width) = as_matrix(shaped)
  if rows != m {
    raise @v.ShapeMismatch(want=a.shape(), got=b.shape())
  }
  let projected = Array::make(n * width, 0.0)
  let q_values = q.to_doubles()
  for column in 0..<width {
    for row in 0..<n {
      let mut total = 0.0
      for i in 0..<m {
        total = total + q_values[i * n + row] * right[i * width + column]
      }
      projected[row * width + column] = total
    }
  }
  let r_values = r.to_doubles()
  let mut row = n - 1
  while row >= 0 {
    let pivot = r_values[row * n + row]
    if pivot == 0.0 {
      raise @v.NotSolvable(
        message="the columns of the matrix are linearly dependent",
      )
    }
    for column in 0..<width {
      let mut total = projected[row * width + column]
      for k in (row + 1)..<n {
        total = total - r_values[row * n + k] * projected[k * width + column]
      }
      projected[row * width + column] = total / pivot
    }
    row = row - 1
  }
  if vector_side {
    vector(projected, real_dtype(a))
  } else {
    matrix(projected, n, width, real_dtype(a))
  }
}

///|
fn sign_of(value : Double) -> Double {
  if value < 0.0 {
    -1.0
  } else {
    1.0
  }
}

///|
/// The eigenvalues and eigenvectors of a symmetric matrix, by cyclic Jacobi rotations.
pub fn eigh(a : @v.NDArray) -> (@v.NDArray, @v.NDArray) raise @v.Refused {
  let (values, n, columns) = as_matrix(a)
  if n != columns {
    raise @v.NotSolvable(message="eigh needs a square matrix")
  }
  let work = values.copy()
  let vectors = Array::make(n * n, 0.0)
  for i in 0..<n {
    vectors[i * n + i] = 1.0
  }
  for _sweep in 0..<60 {
    let mut off = 0.0
    for i in 0..<n {
      for j in (i + 1)..<n {
        off = off + work[i * n + j] * work[i * n + j]
      }
    }
    if off.sqrt() < 1.0e-15 {
      break
    }
    for left in 0..<n {
      for right in (left + 1)..<n {
        let gamma = work[left * n + right]
        if gamma.abs() < 1.0e-300 {
          continue
        }
        let theta = (work[right * n + right] - work[left * n + left]) /
          (2.0 * gamma)
        let t = sign_of(theta) / (theta.abs() + (1.0 + theta * theta).sqrt())
        let cosine = 1.0 / (1.0 + t * t).sqrt()
        let sine = cosine * t
        for k in 0..<n {
          let a_k = work[k * n + left]
          let b_k = work[k * n + right]
          work[k * n + left] = cosine * a_k - sine * b_k
          work[k * n + right] = sine * a_k + cosine * b_k
        }
        for k in 0..<n {
          let a_k = work[left * n + k]
          let b_k = work[right * n + k]
          work[left * n + k] = cosine * a_k - sine * b_k
          work[right * n + k] = sine * a_k + cosine * b_k
        }
        for k in 0..<n {
          let a_k = vectors[k * n + left]
          let b_k = vectors[k * n + right]
          vectors[k * n + left] = cosine * a_k - sine * b_k
          vectors[k * n + right] = sine * a_k + cosine * b_k
        }
      }
    }
  }
  let eigenvalues = Array::make(n, 0.0)
  for i in 0..<n {
    eigenvalues[i] = work[i * n + i]
  }
  let order = Array::makei(n, fn(i) { i })
  order.sort_by(fn(left, right) {
    let a_value = eigenvalues[left]
    let b_value = eigenvalues[right]
    if a_value < b_value {
      -1
    } else if a_value > b_value {
      1
    } else {
      left.compare(right)
    }
  })
  let sorted_values = Array::make(n, 0.0)
  let sorted_vectors = Array::make(n * n, 0.0)
  for i in 0..<n {
    let from = order[i]
    sorted_values[i] = eigenvalues[from]
    for row in 0..<n {
      sorted_vectors[row * n + i] = vectors[row * n + from]
    }
  }
  let dtype = real_dtype(a)
  (vector(sorted_values, dtype), matrix(sorted_vectors, n, n, dtype))
}
