// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn f8e4m3_bytes_to_f32_le(
  src : FixedArray[Byte],
  idx : Int32,
  dst : FixedArray[Byte],
  lane : Int32,
) -> Unit {
  let bits = src[idx].to_uint()
  let f = @fp.F8E4M3::from_bits(bits).to_f32()
  let u = f.reinterpret_as_uint()
  let doff = lane * 4
  dst[doff] = (u & 0xFFU).to_byte()
  dst[doff + 1] = ((u >> 8) & 0xFFU).to_byte()
  dst[doff + 2] = ((u >> 16) & 0xFFU).to_byte()
  dst[doff + 3] = ((u >> 24) & 0xFFU).to_byte()
}

///|
fn store_f32_le_to_f8e4m3_bytes(
  src : FixedArray[Byte],
  lane : Int32,
  dst : FixedArray[Byte],
  idx : Int32,
) -> Unit {
  let soff = lane * 4
  let u = src[soff].to_uint() |
    (src[soff + 1].to_uint() << 8) |
    (src[soff + 2].to_uint() << 16) |
    (src[soff + 3].to_uint() << 24)
  let f = Float::reinterpret_from_uint(u)
  let bits = @fp.F8E4M3::of_f32(f).to_bits()
  dst[idx] = (bits & 0xFFU).to_byte()
}

///|
fn f8e5m2_bytes_to_f32_le(
  src : FixedArray[Byte],
  idx : Int32,
  dst : FixedArray[Byte],
  lane : Int32,
) -> Unit {
  let bits = src[idx].to_uint()
  let f = @fp.F8E5M2::from_bits(bits).to_f32()
  let u = f.reinterpret_as_uint()
  let doff = lane * 4
  dst[doff] = (u & 0xFFU).to_byte()
  dst[doff + 1] = ((u >> 8) & 0xFFU).to_byte()
  dst[doff + 2] = ((u >> 16) & 0xFFU).to_byte()
  dst[doff + 3] = ((u >> 24) & 0xFFU).to_byte()
}

///|
fn store_f32_le_to_f8e5m2_bytes(
  src : FixedArray[Byte],
  lane : Int32,
  dst : FixedArray[Byte],
  idx : Int32,
) -> Unit {
  let soff = lane * 4
  let u = src[soff].to_uint() |
    (src[soff + 1].to_uint() << 8) |
    (src[soff + 2].to_uint() << 16) |
    (src[soff + 3].to_uint() << 24)
  let f = Float::reinterpret_from_uint(u)
  let bits = @fp.F8E5M2::of_f32(f).to_bits()
  dst[idx] = (bits & 0xFFU).to_byte()
}

///|
fn binary_vector_fp8(
  dtype : DType,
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
  let combine : (V128, V128) -> V128 = match op {
    Add => @simd.f32x4_add
    Subtract => @simd.f32x4_sub
    Multiply => @simd.f32x4_mul
    Divide => @simd.f32x4_div
    _ => return false
  }
  let sa = FixedArray::make(16, b'\x00')
  let sb = FixedArray::make(16, b'\x00')
  let so = FixedArray::make(16, b'\x00')
  let is_e4m3 = dtype == F8E4M3
  let mut i = 0
  while i < vector_len {
    for lane in 0..<lanes_f32 {
      if is_e4m3 {
        f8e4m3_bytes_to_f32_le(ad, a_at + i + lane, sa, lane)
        f8e4m3_bytes_to_f32_le(bd, b_at + i + lane, sb, lane)
      } else {
        f8e5m2_bytes_to_f32_le(ad, a_at + i + lane, sa, lane)
        f8e5m2_bytes_to_f32_le(bd, b_at + i + lane, sb, lane)
      }
    }
    @simd.v128_store(
      so,
      0,
      combine(@simd.v128_load(sa, 0), @simd.v128_load(sb, 0)),
    )
    for lane in 0..<lanes_f32 {
      if is_e4m3 {
        store_f32_le_to_f8e4m3_bytes(so, lane, od, out_at + i + lane)
      } else {
        store_f32_le_to_f8e5m2_bytes(so, lane, od, out_at + i + lane)
      }
    }
    i = i + lanes_f32
  }
  while i < len {
    out.write(
      out_at + i,
      apply_binary(op, dtype, a.read(a_at + i), b.read(b_at + i)),
    )
    i = i + 1
  }
  true
}

///|
fn unary_vector_fp8(
  dtype : DType,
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
  let apply : (V128) -> V128 = match op {
    Negate => @simd.f32x4_neg
    Absolute => @simd.f32x4_abs
    Sqrt => @simd.f32x4_sqrt
    _ => return false
  }
  let sa = FixedArray::make(16, b'\x00')
  let so = FixedArray::make(16, b'\x00')
  let is_e4m3 = dtype == F8E4M3
  let mut i = 0
  while i < vector_len {
    for lane in 0..<lanes_f32 {
      if is_e4m3 {
        f8e4m3_bytes_to_f32_le(ad, a_at + i + lane, sa, lane)
      } else {
        f8e5m2_bytes_to_f32_le(ad, a_at + i + lane, sa, lane)
      }
    }
    @simd.v128_store(so, 0, apply(@simd.v128_load(sa, 0)))
    for lane in 0..<lanes_f32 {
      if is_e4m3 {
        store_f32_le_to_f8e4m3_bytes(so, lane, od, out_at + i + lane)
      } else {
        store_f32_le_to_f8e5m2_bytes(so, lane, od, out_at + i + lane)
      }
    }
    i = i + lanes_f32
  }
  while i < len {
    out.write(out_at + i, apply_unary(op, dtype, a.read(a_at + i)))
    i = i + 1
  }
  true
}

///|
fn reduce_sum_i64(
  ad : FixedArray[Byte],
  a : Buffer,
  a_at : Int32,
  len : Int32,
) -> Int64 raise Refused {
  let vector_len = len - len % 2
  let mut acc = @simd.i64x2_splat(0UL)
  let mut i = 0
  while i < vector_len {
    acc = @simd.i64x2_add(acc, @simd.v128_load(ad, (a_at + i) * 8))
    i = i + 2
  }
  let mut total = (@simd.i64x2_extract_lane(acc, 0) +
  @simd.i64x2_extract_lane(acc, 1)).reinterpret_as_int64()
  while i < len {
    total = total + a.read(a_at + i).to_int64()
    i = i + 1
  }
  total
}

///|
fn dispatch_binary_fp(
  op : BinaryOp,
  dtype : DType,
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
  match dtype {
    Bf16 =>
      binary_vector_bf16(op, ad, a, a_at, bd, b, b_at, od, out, out_at, len)
    F16 => binary_vector_f16(op, ad, a, a_at, bd, b, b_at, od, out, out_at, len)
    F8E4M3 | F8E5M2 =>
      binary_vector_fp8(
        dtype, op, ad, a, a_at, bd, b, b_at, od, out, out_at, len,
      )
    _ => false
  }
}

///|
fn dispatch_unary_fp(
  op : UnaryOp,
  dtype : DType,
  ad : FixedArray[Byte],
  a : Buffer,
  a_at : Int32,
  od : FixedArray[Byte],
  out : Buffer,
  out_at : Int32,
  len : Int32,
) -> Bool raise Refused {
  match dtype {
    Bf16 => unary_vector_bf16(op, ad, a, a_at, od, out, out_at, len)
    F16 => unary_vector_f16(op, ad, a, a_at, od, out, out_at, len)
    F8E4M3 | F8E5M2 =>
      unary_vector_fp8(dtype, op, ad, a, a_at, od, out, out_at, len)
    _ => false
  }
}
