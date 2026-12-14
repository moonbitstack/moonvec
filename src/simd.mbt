// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
let lanes_f64 : Int32 = 2

///|
let lanes_f32 : Int32 = 4

///|
fn exec_binary_scalar(
  op : BinaryOp,
  dtype : DType,
  a : Buffer,
  a_at : Int32,
  a_step : Int32,
  b : Buffer,
  b_at : Int32,
  b_step : Int32,
  out : Buffer,
  out_at : Int32,
  out_step : Int32,
  len : Int32,
) -> Unit raise Refused {
  for i in 0..<len {
    let value = apply_binary(
      op,
      dtype,
      a.read(a_at + i * a_step),
      b.read(b_at + i * b_step),
    )
    out.write(out_at + i * out_step, value)
  }
}

///|
fn exec_binary(
  op : BinaryOp,
  dtype : DType,
  a : Buffer,
  a_at : Int32,
  a_step : Int32,
  b : Buffer,
  b_at : Int32,
  b_step : Int32,
  out : Buffer,
  out_at : Int32,
  out_step : Int32,
  len : Int32,
) -> Unit raise Refused {
  let same_dtype = a.dtype() == dtype &&
    b.dtype() == dtype &&
    out.dtype() == dtype
  if a_step == 1 && b_step == 1 && out_step == 1 && same_dtype {
    match (a.raw_owned_bytes(), b.raw_owned_bytes(), out.raw_owned_bytes()) {
      (Some(ad), Some(bd), Some(od)) =>
        match dtype {
          F64 =>
            if binary_vector_f64(
                op, ad, a, a_at, bd, b, b_at, od, out, out_at, len,
              ) {
              return
            }
          F32 =>
            if binary_vector_f32(
                op, ad, a, a_at, bd, b, b_at, od, out, out_at, len,
              ) {
              return
            }
          _ => ()
        }
      _ => ()
    }
  }
  exec_binary_scalar(
    op, dtype, a, a_at, a_step, b, b_at, b_step, out, out_at, out_step, len,
  )
}

///|
fn exec_unary_scalar(
  op : UnaryOp,
  dtype : DType,
  a : Buffer,
  a_at : Int32,
  a_step : Int32,
  out : Buffer,
  out_at : Int32,
  out_step : Int32,
  len : Int32,
) -> Unit raise Refused {
  for i in 0..<len {
    out.write(
      out_at + i * out_step,
      apply_unary(op, dtype, a.read(a_at + i * a_step)),
    )
  }
}

///|
fn exec_unary(
  op : UnaryOp,
  dtype : DType,
  a : Buffer,
  a_at : Int32,
  a_step : Int32,
  out : Buffer,
  out_at : Int32,
  out_step : Int32,
  len : Int32,
) -> Unit raise Refused {
  if a_step == 1 && out_step == 1 && a.dtype() == dtype && out.dtype() == dtype {
    match (a.raw_owned_bytes(), out.raw_owned_bytes()) {
      (Some(ad), Some(od)) =>
        match dtype {
          F64 =>
            if unary_vector_f64(op, ad, a, a_at, od, out, out_at, len) {
              return
            }
          F32 =>
            if unary_vector_f32(op, ad, a, a_at, od, out, out_at, len) {
              return
            }
          _ => ()
        }
      _ => ()
    }
  }
  exec_unary_scalar(op, dtype, a, a_at, a_step, out, out_at, out_step, len)
}

///|
fn exec_matmul(
  dtype : DType,
  a : Buffer,
  a_at : Int32,
  b : Buffer,
  b_at : Int32,
  out : Buffer,
  out_at : Int32,
  m : Int32,
  k : Int32,
  n : Int32,
) -> Unit raise Refused {
  let accumulators = Array::make(m * n, reduce_identity(Sum, dtype))
  for i in 0..<m {
    for inner in 0..<k {
      let left = a.read(a_at + i * k + inner)
      for j in 0..<n {
        let right = b.read(b_at + inner * n + j)
        let product = apply_binary(Multiply, dtype, left, right)
        let slot = i * n + j
        accumulators[slot] = apply_binary(
          Add,
          dtype,
          accumulators[slot],
          product,
        )
      }
    }
  }
  let total = m * n
  for i in 0..<total {
    out.write(out_at + i, accumulators[i])
  }
}

///|
fn exec_reduce_scalar(
  op : ReduceOp,
  dtype : DType,
  a : Buffer,
  a_at : Int32,
  a_step : Int32,
  len : Int32,
  into : Number,
) -> Number raise Refused {
  let mut total = into
  for i in 0..<len {
    total = apply_reduce(op, dtype, total, a.read(a_at + i * a_step))
  }
  total
}

///|
fn exec_reduce(
  op : ReduceOp,
  dtype : DType,
  a : Buffer,
  a_at : Int32,
  a_step : Int32,
  len : Int32,
  into : Number,
) -> Number raise Refused {
  match (op, dtype) {
    (Sum, F64) =>
      if a_step == 1 && len >= 8 && a.dtype() == F64 {
        match a.raw_owned_bytes() {
          Some(ad) =>
            return Real(reduce_sum_f64(ad, a, a_at, len) + into.to_double())
          None => ()
        }
      }
    _ => ()
  }
  exec_reduce_scalar(op, dtype, a, a_at, a_step, len, into)
}

///|
fn binary_vector_f64(
  op : BinaryOp,
  ad : FixedArray[Byte],
  a : Buffer,
  a_at : Int32,
  bd : FixedArray[Byte],
  b : Buffer,
  b_at : Int32,
  od : FixedArray[Byte],
  out : Buffer,
  out_at : Int32,
  len : Int32,
) -> Bool raise Refused {
  let vector_len = len - len % lanes_f64
  if vector_len == 0 {
    return false
  }
  match op {
    Add =>
      apply_vector_f64(
        ad, a_at, bd, b_at, od, out_at, vector_len, @simd.f64x2_add,
      )
    Subtract =>
      apply_vector_f64(
        ad, a_at, bd, b_at, od, out_at, vector_len, @simd.f64x2_sub,
      )
    Multiply =>
      apply_vector_f64(
        ad, a_at, bd, b_at, od, out_at, vector_len, @simd.f64x2_mul,
      )
    Divide =>
      apply_vector_f64(
        ad, a_at, bd, b_at, od, out_at, vector_len, @simd.f64x2_div,
      )
    _ => return false
  }
  let mut i = vector_len
  while i < len {
    out.write(
      out_at + i,
      apply_binary(op, F64, a.read(a_at + i), b.read(b_at + i)),
    )
    i = i + 1
  }
  true
}

///|
fn apply_vector_f64(
  ad : FixedArray[Byte],
  a_at : Int32,
  bd : FixedArray[Byte],
  b_at : Int32,
  od : FixedArray[Byte],
  out_at : Int32,
  vector_len : Int32,
  combine : (V128, V128) -> V128,
) -> Unit {
  let mut i = 0
  while i < vector_len {
    let x = @simd.v128_load(ad, (a_at + i) * 8)
    let y = @simd.v128_load(bd, (b_at + i) * 8)
    @simd.v128_store(od, (out_at + i) * 8, combine(x, y))
    i = i + lanes_f64
  }
}

///|
fn binary_vector_f32(
  op : BinaryOp,
  ad : FixedArray[Byte],
  a : Buffer,
  a_at : Int32,
  bd : FixedArray[Byte],
  b : Buffer,
  b_at : Int32,
  od : FixedArray[Byte],
  out : Buffer,
  out_at : Int32,
  len : Int32,
) -> Bool raise Refused {
  let vector_len = len - len % lanes_f32
  if vector_len == 0 {
    return false
  }
  match op {
    Add =>
      apply_vector_f32(
        ad, a_at, bd, b_at, od, out_at, vector_len, @simd.f32x4_add,
      )
    Subtract =>
      apply_vector_f32(
        ad, a_at, bd, b_at, od, out_at, vector_len, @simd.f32x4_sub,
      )
    Multiply =>
      apply_vector_f32(
        ad, a_at, bd, b_at, od, out_at, vector_len, @simd.f32x4_mul,
      )
    Divide =>
      apply_vector_f32(
        ad, a_at, bd, b_at, od, out_at, vector_len, @simd.f32x4_div,
      )
    _ => return false
  }
  let mut i = vector_len
  while i < len {
    out.write(
      out_at + i,
      apply_binary(op, F32, a.read(a_at + i), b.read(b_at + i)),
    )
    i = i + 1
  }
  true
}

///|
fn apply_vector_f32(
  ad : FixedArray[Byte],
  a_at : Int32,
  bd : FixedArray[Byte],
  b_at : Int32,
  od : FixedArray[Byte],
  out_at : Int32,
  vector_len : Int32,
  combine : (V128, V128) -> V128,
) -> Unit {
  let mut i = 0
  while i < vector_len {
    let x = @simd.v128_load(ad, (a_at + i) * 4)
    let y = @simd.v128_load(bd, (b_at + i) * 4)
    @simd.v128_store(od, (out_at + i) * 4, combine(x, y))
    i = i + lanes_f32
  }
}

///|
fn unary_vector_f64(
  op : UnaryOp,
  ad : FixedArray[Byte],
  a : Buffer,
  a_at : Int32,
  od : FixedArray[Byte],
  out : Buffer,
  out_at : Int32,
  len : Int32,
) -> Bool raise Refused {
  let vector_len = len - len % lanes_f64
  if vector_len == 0 {
    return false
  }
  let mut i = 0
  match op {
    Negate =>
      while i < vector_len {
        let x = @simd.v128_load(ad, (a_at + i) * 8)
        @simd.v128_store(od, (out_at + i) * 8, @simd.f64x2_neg(x))
        i = i + lanes_f64
      }
    Absolute =>
      while i < vector_len {
        let x = @simd.v128_load(ad, (a_at + i) * 8)
        @simd.v128_store(od, (out_at + i) * 8, @simd.f64x2_abs(x))
        i = i + lanes_f64
      }
    Sqrt =>
      while i < vector_len {
        let x = @simd.v128_load(ad, (a_at + i) * 8)
        @simd.v128_store(od, (out_at + i) * 8, @simd.f64x2_sqrt(x))
        i = i + lanes_f64
      }
    _ => return false
  }
  while i < len {
    out.write(out_at + i, apply_unary(op, F64, a.read(a_at + i)))
    i = i + 1
  }
  true
}

///|
fn unary_vector_f32(
  op : UnaryOp,
  ad : FixedArray[Byte],
  a : Buffer,
  a_at : Int32,
  od : FixedArray[Byte],
  out : Buffer,
  out_at : Int32,
  len : Int32,
) -> Bool raise Refused {
  let vector_len = len - len % lanes_f32
  if vector_len == 0 {
    return false
  }
  let mut i = 0
  match op {
    Negate =>
      while i < vector_len {
        let x = @simd.v128_load(ad, (a_at + i) * 4)
        @simd.v128_store(od, (out_at + i) * 4, @simd.f32x4_neg(x))
        i = i + lanes_f32
      }
    Absolute =>
      while i < vector_len {
        let x = @simd.v128_load(ad, (a_at + i) * 4)
        @simd.v128_store(od, (out_at + i) * 4, @simd.f32x4_abs(x))
        i = i + lanes_f32
      }
    Sqrt =>
      while i < vector_len {
        let x = @simd.v128_load(ad, (a_at + i) * 4)
        @simd.v128_store(od, (out_at + i) * 4, @simd.f32x4_sqrt(x))
        i = i + lanes_f32
      }
    _ => return false
  }
  while i < len {
    out.write(out_at + i, apply_unary(op, F32, a.read(a_at + i)))
    i = i + 1
  }
  true
}

///|
fn reduce_sum_f64(
  ad : FixedArray[Byte],
  a : Buffer,
  a_at : Int32,
  len : Int32,
) -> Double raise Refused {
  let vector_len = len - len % lanes_f64
  let mut acc = @simd.f64x2_splat(0.0)
  let mut i = 0
  while i < vector_len {
    acc = @simd.f64x2_add(acc, @simd.v128_load(ad, (a_at + i) * 8))
    i = i + lanes_f64
  }
  let mut total = @simd.f64x2_extract_lane(acc, 0)
  let mut lane = 1
  while lane < lanes_f64 {
    total = total + @simd.f64x2_extract_lane(acc, lane)
    lane = lane + 1
  }
  while i < len {
    total = total + a.read(a_at + i).to_double()
    i = i + 1
  }
  total
}
