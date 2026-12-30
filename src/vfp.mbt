// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn bf16_bytes_to_f32_le(
  src : FixedArray[Byte],
  idx : Int32,
  dst : FixedArray[Byte],
  lane : Int32,
) -> Unit {
  let soff = idx * 2
  let doff = lane * 4
  dst[doff] = b'\x00'
  dst[doff + 1] = b'\x00'
  dst[doff + 2] = src[soff]
  dst[doff + 3] = src[soff + 1]
}

///|
fn store_f32_le_to_bf16_bytes(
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
  // Round-to-nearest-even from IEEE 754 F32 to Bf16.
  let round_bias = 0x7FFFU + ((u >> 16) & 1U)
  let exp = (u >> 23) & 0xFFU
  let bits = if exp == 0xFFU && (u & 0x7FFFFFU) != 0U {
    (u >> 16) | 0x0040U
  } else {
    (u + round_bias) >> 16
  }
  let doff = idx * 2
  dst[doff] = (bits & 0xFFU).to_byte()
  dst[doff + 1] = ((bits >> 8) & 0xFFU).to_byte()
}

///|
fn f16_bytes_to_f32_le(
  src : FixedArray[Byte],
  idx : Int32,
  dst : FixedArray[Byte],
  lane : Int32,
) -> Unit {
  let soff = idx * 2
  let bits = src[soff].to_uint() | (src[soff + 1].to_uint() << 8)
  let f = @fp.F16::from_bits(bits).to_f32()
  let u = f.reinterpret_as_uint()
  let doff = lane * 4
  dst[doff] = (u & 0xFFU).to_byte()
  dst[doff + 1] = ((u >> 8) & 0xFFU).to_byte()
  dst[doff + 2] = ((u >> 16) & 0xFFU).to_byte()
  dst[doff + 3] = ((u >> 24) & 0xFFU).to_byte()
}

///|
fn store_f32_le_to_f16_bytes(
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
  let bits = @fp.F16::of_f32(f).to_bits()
  let doff = idx * 2
  dst[doff] = (bits & 0xFFU).to_byte()
  dst[doff + 1] = ((bits >> 8) & 0xFFU).to_byte()
}

///|
fn binary_vector_bf16(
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
  let mut i = 0
  while i < vector_len {
    for lane in 0..<lanes_f32 {
      bf16_bytes_to_f32_le(ad, a_at + i + lane, sa, lane)
      bf16_bytes_to_f32_le(bd, b_at + i + lane, sb, lane)
    }
    @simd.v128_store(
      so,
      0,
      combine(@simd.v128_load(sa, 0), @simd.v128_load(sb, 0)),
    )
    for lane in 0..<lanes_f32 {
      store_f32_le_to_bf16_bytes(so, lane, od, out_at + i + lane)
    }
    i = i + lanes_f32
  }
  while i < len {
    out.write(
      out_at + i,
      apply_binary(op, Bf16, a.read(a_at + i), b.read(b_at + i)),
    )
    i = i + 1
  }
  true
}

///|
fn unary_vector_bf16(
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
  let mut i = 0
  while i < vector_len {
    for lane in 0..<lanes_f32 {
      bf16_bytes_to_f32_le(ad, a_at + i + lane, sa, lane)
    }
    @simd.v128_store(so, 0, apply(@simd.v128_load(sa, 0)))
    for lane in 0..<lanes_f32 {
      store_f32_le_to_bf16_bytes(so, lane, od, out_at + i + lane)
    }
    i = i + lanes_f32
  }
  while i < len {
    out.write(out_at + i, apply_unary(op, Bf16, a.read(a_at + i)))
    i = i + 1
  }
  true
}

///|
fn binary_vector_f16(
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
  let mut i = 0
  while i < vector_len {
    for lane in 0..<lanes_f32 {
      f16_bytes_to_f32_le(ad, a_at + i + lane, sa, lane)
      f16_bytes_to_f32_le(bd, b_at + i + lane, sb, lane)
    }
    @simd.v128_store(
      so,
      0,
      combine(@simd.v128_load(sa, 0), @simd.v128_load(sb, 0)),
    )
    for lane in 0..<lanes_f32 {
      store_f32_le_to_f16_bytes(so, lane, od, out_at + i + lane)
    }
    i = i + lanes_f32
  }
  while i < len {
    out.write(
      out_at + i,
      apply_binary(op, F16, a.read(a_at + i), b.read(b_at + i)),
    )
    i = i + 1
  }
  true
}

///|
fn unary_vector_f16(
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
  let mut i = 0
  while i < vector_len {
    for lane in 0..<lanes_f32 {
      f16_bytes_to_f32_le(ad, a_at + i + lane, sa, lane)
    }
    @simd.v128_store(so, 0, apply(@simd.v128_load(sa, 0)))
    for lane in 0..<lanes_f32 {
      store_f32_le_to_f16_bytes(so, lane, od, out_at + i + lane)
    }
    i = i + lanes_f32
  }
  while i < len {
    out.write(out_at + i, apply_unary(op, F16, a.read(a_at + i)))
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
  let mut total = @simd.f64x2_extract_lane(acc, 0) +
    @simd.f64x2_extract_lane(acc, 1)
  while i < len {
    total = total + a.read(a_at + i).to_double()
    i = i + 1
  }
  total
}

///|
fn lane_i32_to_i64(v : V128, lane : Int32) -> Int64 {
  let u = @simd.i32x4_extract_lane(v, lane).to_uint64()
  let masked = u & 0xFFFFFFFFUL
  if (masked & 0x80000000UL) != 0UL {
    (masked | 0xFFFFFFFF00000000UL).reinterpret_as_int64()
  } else {
    masked.reinterpret_as_int64()
  }
}

///|
fn reduce_sum_i32_to_i64(
  ad : FixedArray[Byte],
  a : Buffer,
  a_at : Int32,
  len : Int32,
) -> Int64 raise Refused {
  let vector_len = len - len % 4
  let mut total = 0L
  let mut i = 0
  while i < vector_len {
    let v = @simd.v128_load(ad, (a_at + i) * 4)
    total = total +
      lane_i32_to_i64(v, 0) +
      lane_i32_to_i64(v, 1) +
      lane_i32_to_i64(v, 2) +
      lane_i32_to_i64(v, 3)
    i = i + 4
  }
  while i < len {
    total = total + a.read(a_at + i).to_int64()
    i = i + 1
  }
  total
}
