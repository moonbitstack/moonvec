// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// A square matrix raised to an integer power; a negative power inverts first.
pub fn matrix_power(
  a : @v.NDArray,
  exponent~ : Int32,
) -> @v.NDArray raise @v.Refused {
  let (_, n, columns) = as_matrix(a)
  if n != columns {
    raise @v.NotSolvable(message="only a square matrix has a power")
  }
  if exponent == 0 {
    return @v.eye(n~, dtype=real_dtype(a))
  }
  let mut base = if exponent < 0 { inv(a) } else { a.copy() }
  let mut remaining = if exponent < 0 { -exponent } else { exponent }
  let mut result = @v.eye(n~, dtype=real_dtype(a))
  while remaining > 0 {
    if remaining % 2 == 1 {
      result = @v.matmul(result, base)
    }
    remaining = remaining / 2
    if remaining > 0 {
      base = @v.matmul(base, base)
    }
  }
  result
}

///|
/// The Kronecker product: every element of `a` multiplied by the whole of `b`, tiled to match.
pub fn kron(a : @v.NDArray, b : @v.NDArray) -> @v.NDArray raise @v.Refused {
  let (left, left_rows, left_columns) = as_matrix(a)
  let (right, right_rows, right_columns) = as_matrix(b)
  let rows = left_rows * right_rows
  let columns = left_columns * right_columns
  let out = Array::make(rows * columns, 0.0)
  for i in 0..<left_rows {
    for j in 0..<left_columns {
      let factor = left[i * left_columns + j]
      for k in 0..<right_rows {
        for l in 0..<right_columns {
          out[(i * right_rows + k) * columns + j * right_columns + l] = factor *
            right[k * right_columns + l]
        }
      }
    }
  }
  matrix(out, rows, columns, @v.promote(a.dtype(), b.dtype()))
}

///|
/// Matrix exponential `exp(A)` via Higham (2005) scaling and squaring `[13/13]` Pade approximant.
pub fn expm(a : @v.NDArray) -> @v.NDArray raise @v.Refused {
  let (_, n, cols) = as_matrix(a)
  if n != cols {
    raise @v.NotSolvable(message="expm needs a square matrix")
  }
  if n == 0 {
    return @v.zeros([0, 0], dtype=real_dtype(a))
  }
  let a_f64 = @v.astype(a, dtype=@v.F64)
  let norm1 = matrix_norm(a_f64, order=One)
  let theta13 = 5.371920351148152
  let mut s : Int32 = 0
  if norm1 > theta13 {
    let ratio = norm1 / theta13
    let log2_r = @math.ln(ratio) / 0.6931471805599453
    let ceil_s = log2_r.ceil().to_int()
    s = if ceil_s > 0 { ceil_s } else { 0 }
  }
  let scale = if s > 0 { 1.0 / @math.pow(2.0, s.to_double()) } else { 1.0 }
  let a_s = @v.multiply_scalar(a_f64, scale)
  let ident = @v.eye(n~, dtype=@v.F64)
  let a2 = @v.matmul(a_s, a_s)
  let a4 = @v.matmul(a2, a2)
  let a6 = @v.matmul(a4, a2)
  let b : Array[Double] = [
    64764752532480000.0, 32382376266240000.0, 7771770303897600.0, 1187353796428800.0,
    129060195264000.0, 10559470521600.0, 670442572800.0, 33522128640.0, 1323241920.0,
    40840800.0, 960960.0, 16380.0, 182.0, 1.0,
  ]
  let u_hi = lincomb4(a6, b[13], a4, b[11], a2, b[9], ident, 0.0)
  let u_lo = lincomb4(a6, b[7], a4, b[5], a2, b[3], ident, b[1])
  let u = @v.matmul(a_s, @v.add(@v.matmul(a6, u_hi), u_lo))
  let v_hi = lincomb4(a6, b[12], a4, b[10], a2, b[8], ident, 0.0)
  let v_lo = lincomb4(a6, b[6], a4, b[4], a2, b[2], ident, b[0])
  let v = @v.add(@v.matmul(a6, v_hi), v_lo)
  let mut r = solve(@v.subtract(v, u), @v.add(v, u))
  for _ in 0..<s {
    r = @v.matmul(r, r)
  }
  @v.astype(r, dtype=real_dtype(a))
}

///|
fn lincomb4(
  m1 : @v.NDArray,
  c1 : Double,
  m2 : @v.NDArray,
  c2 : Double,
  m3 : @v.NDArray,
  c3 : Double,
  m4 : @v.NDArray,
  c4 : Double,
) -> @v.NDArray raise @v.Refused {
  let t1 = @v.multiply_scalar(m1, c1)
  let t2 = @v.multiply_scalar(m2, c2)
  let t3 = @v.multiply_scalar(m3, c3)
  let t4 = @v.multiply_scalar(m4, c4)
  @v.add(@v.add(t1, t2), @v.add(t3, t4))
}
