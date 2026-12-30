// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Decodes an IEEE-style FP8 E4M3FNUZ byte (bias 8, no inf, 0x80 = NaN).
fn f8e4m3fnuz_to_f64(bits : UInt32) -> Double {
  let b = bits & 0xFFU
  if b == 0U {
    return 0.0
  }
  if b == 0x80U {
    return @double.not_a_number
  }
  let sign = if (b & 0x80U) != 0U { -1.0 } else { 1.0 }
  let exp = ((b >> 3) & 0x0FU).reinterpret_as_int()
  let mant = (b & 0x07U).reinterpret_as_int()
  let val = if exp == 0 {
    mant.to_double() * @math.pow(2.0, -10.0)
  } else {
    (1.0 + mant.to_double() / 8.0) * @math.pow(2.0, (exp - 8).to_double())
  }
  sign * val
}

///|
fn f64_to_f8e4m3fnuz(x : Double) -> Int32 {
  if x.is_nan() {
    return 0x80
  }
  if x == 0.0 {
    return 0
  }
  let sign = if x < 0.0 { 0x80 } else { 0 }
  let ax = x.abs()
  if ax >= 240.0 {
    return sign | 0x7F
  }
  if ax < 0.0009765625 {
    return 0
  }
  let mut best_bits = 0
  let mut best_err = 1.0e300
  for code in 0..<128 {
    let v = f8e4m3fnuz_to_f64(code.reinterpret_as_uint())
    let err = (ax - v).abs()
    if err < best_err {
      best_err = err
      best_bits = code
    }
  }
  if best_bits == 0 {
    0
  } else {
    sign | best_bits
  }
}

///|
/// Decodes an OCP FP6 E3M2 / E2M3 byte (unpacked in lower 6 bits).
fn fp6_to_f64(bits : UInt32, exp_bits : Int32, mant_bits : Int32) -> Double {
  let b = bits & 0x3FU
  let sign = if (b & 0x20U) != 0U { -1.0 } else { 1.0 }
  let mant_mask = (1 << mant_bits) - 1
  let exp_mask = (1 << exp_bits) - 1
  let exp = (b >> mant_bits).reinterpret_as_int() & exp_mask
  let mant = b.reinterpret_as_int() & mant_mask
  let bias = (1 << (exp_bits - 1)) - 1
  let denom = (1 << mant_bits).to_double()
  let val = if exp == 0 {
    mant.to_double() / denom * @math.pow(2.0, (1 - bias).to_double())
  } else {
    (1.0 + mant.to_double() / denom) * @math.pow(2.0, (exp - bias).to_double())
  }
  sign * val
}

///|
fn f64_to_fp6(x : Double, exp_bits : Int32, mant_bits : Int32) -> Int32 {
  if x.is_nan() || x == 0.0 {
    return 0
  }
  let sign = if x < 0.0 { 0x20 } else { 0 }
  let ax = x.abs()
  let mut best_bits = 0
  let mut best_err = 1.0e300
  for code in 0..<32 {
    let v = fp6_to_f64(code.reinterpret_as_uint(), exp_bits, mant_bits)
    let err = (ax - v).abs()
    if err < best_err {
      best_err = err
      best_bits = code
    }
  }
  sign | best_bits
}

///|
/// OCP Microscaling (`MX` v1.0) element format identifier for 32-element blocks sharing one
/// `Ue8m0` power-of-two exponent scale.
#derive(Eq, @debug.Debug)
pub(all) enum MxFormat {
  MxFp8E4M3
  MxFp8E5M2
  MxFp6E3M2
  MxFp6E2M3
  MxFp4E2M1
  MxInt8
}

///|
/// One 32-element OCP MX v1.0 block pairing a shared `Ue8m0` exponent scale with raw element bytes.
#derive(Eq, @debug.Debug)
pub(all) struct MxBlock {
  format : MxFormat
  scale : @fp.Ue8m0
  data : Bytes
}

///|
/// Computes the shared `Ue8m0` power-of-two scale for a 32-element chunk given format max value.
fn compute_mx_scale(chunk : ArrayView[Float], fmt_max : Double) -> @fp.Ue8m0 {
  let mut max_abs = 0.0
  for v in chunk {
    let av = v.to_double().abs()
    if av > max_abs {
      max_abs = av
    }
  }
  if max_abs <= 0.0 || fmt_max <= 0.0 {
    return @fp.Ue8m0::from_bits(127U)
  }
  let ratio = max_abs / fmt_max
  let exp = (@math.ln(ratio) / 0.6931471805599453).floor().to_int()
  let biased = exp + 127
  let clamped = if biased < 0 { 0 } else if biased > 254 { 254 } else { biased }
  @fp.Ue8m0::from_bits(clamped.reinterpret_as_uint())
}

///|
fn mx_format_max(format : MxFormat) -> Double {
  match format {
    MxFp8E4M3 => 448.0
    MxFp8E5M2 => 57344.0
    MxFp6E3M2 => 28.0
    MxFp6E2M3 => 7.5
    MxFp4E2M1 => 6.0
    MxInt8 => 127.0
  }
}

///|
/// Quantizes a 32-element `Float` slice into one OCP `MxBlock`.
pub fn mx_quantize_f32(
  chunk : ArrayView[Float],
  format~ : MxFormat = MxFp8E4M3,
) -> MxBlock {
  let scale = compute_mx_scale(chunk, mx_format_max(format))
  let s_val = scale.to_f64()
  let inv_s = if s_val > 0.0 { 1.0 / s_val } else { 1.0 }
  let raw = FixedArray::make(if format is MxFp4E2M1 { 16 } else { 32 }, b'\x00')
  let n = if chunk.length() < 32 { chunk.length() } else { 32 }
  match format {
    MxFp8E4M3 =>
      for i = 0; i < n; i = i + 1 {
        let q = @fp.F8E4M3::of_f64(chunk[i].to_double() * inv_s)
        raw[i] = (q.to_bits() & 0xFFU).to_byte()
      }
    MxFp8E5M2 =>
      for i = 0; i < n; i = i + 1 {
        let q = @fp.F8E5M2::of_f64(chunk[i].to_double() * inv_s)
        raw[i] = (q.to_bits() & 0xFFU).to_byte()
      }
    MxFp6E3M2 =>
      for i = 0; i < n; i = i + 1 {
        raw[i] = (f64_to_fp6(chunk[i].to_double() * inv_s, 3, 2) & 0x3F).to_byte()
      }
    MxFp6E2M3 =>
      for i = 0; i < n; i = i + 1 {
        raw[i] = (f64_to_fp6(chunk[i].to_double() * inv_s, 2, 3) & 0x3F).to_byte()
      }
    MxFp4E2M1 =>
      for i = 0; i < 16; i = i + 1 {
        let lo_v = if i * 2 < n {
          chunk[i * 2].to_double() * inv_s
        } else {
          0.0
        }
        let hi_v = if i * 2 + 1 < n {
          chunk[i * 2 + 1].to_double() * inv_s
        } else {
          0.0
        }
        let lo = @fp.Fp4E2M1::of_f64(lo_v)
        let hi = @fp.Fp4E2M1::of_f64(hi_v)
        raw[i] = @fp.Fp4E2M1::pack_pair(lo, hi)
      }
    MxInt8 =>
      for i = 0; i < n; i = i + 1 {
        let scaled = (chunk[i].to_double() * inv_s).round().to_int()
        let clamped = if scaled < -127 {
          -127
        } else if scaled > 127 {
          127
        } else {
          scaled
        }
        raw[i] = (clamped & 0xFF).to_byte()
      }
  }
  { format, scale, data: Bytes::from_array(raw[:]), }
}

///|
/// Dequantizes one OCP `MxBlock` back to 32 `Float` values.
pub fn mx_dequantize_f32(blk : MxBlock) -> Array[Float] {
  let s_val = blk.scale.to_f64()
  let out = Array::make(32, Float::from_double(0.0))
  match blk.format {
    MxFp8E4M3 =>
      for i = 0; i < 32; i = i + 1 {
        let b = blk.data[i].to_uint()
        out[i] = Float::from_double(@fp.F8E4M3::from_bits(b).to_f64() * s_val)
      }
    MxFp8E5M2 =>
      for i = 0; i < 32; i = i + 1 {
        let b = blk.data[i].to_uint()
        out[i] = Float::from_double(@fp.F8E5M2::from_bits(b).to_f64() * s_val)
      }
    MxFp6E3M2 =>
      for i = 0; i < 32; i = i + 1 {
        let b = blk.data[i].to_uint()
        out[i] = Float::from_double(fp6_to_f64(b, 3, 2) * s_val)
      }
    MxFp6E2M3 =>
      for i = 0; i < 32; i = i + 1 {
        let b = blk.data[i].to_uint()
        out[i] = Float::from_double(fp6_to_f64(b, 2, 3) * s_val)
      }
    MxFp4E2M1 =>
      for i = 0; i < 16; i = i + 1 {
        let (lo, hi) = @fp.Fp4E2M1::unpack_pair(blk.data[i])
        out[i * 2] = Float::from_double(lo.to_f64() * s_val)
        out[i * 2 + 1] = Float::from_double(hi.to_f64() * s_val)
      }
    MxInt8 =>
      for i = 0; i < 32; i = i + 1 {
        let b = blk.data[i].to_int()
        let signed = if b >= 128 { b - 256 } else { b }
        out[i] = Float::from_double(signed.to_double() * s_val)
      }
  }
  out
}

///|
/// OCP Microscaling (`MX` v1.0) block-scaled tensor storing groups of 32 elements sharing one
/// `Ue8m0` power-of-two exponent scale.
pub struct MxArray {
  format : MxFormat
  shape : Array[Int32]
  blocks : Array[MxBlock]
}

///|
/// Quantizes a float `NDArray` into an `MxArray` using 32-element blocks in `format`.
pub fn MxArray::from_ndarray(
  arr : NDArray,
  format~ : MxFormat = MxFp8E4M3,
) -> MxArray raise Refused {
  let shape = arr.shape()
  let flat = arr.to_doubles()
  let n = flat.length()
  let n_blocks = if n == 0 { 0 } else { (n + 31) / 32 }
  let blocks : Array[MxBlock] = []
  for b in 0..<n_blocks {
    let chunk = Array::make(32, Float::from_double(0.0))
    let start = b * 32
    let limit = if start + 32 < n { 32 } else { n - start }
    for j in 0..<limit {
      chunk[j] = Float::from_double(flat[start + j])
    }
    blocks.push(mx_quantize_f32(chunk[:], format~))
  }
  { format, shape, blocks, }
}

///|
/// Dequantizes an `MxArray` back to a contiguous `F32` `NDArray` with its original shape.
pub fn MxArray::to_ndarray(self : MxArray) -> NDArray raise Refused {
  let total = element_count(self.shape)
  let out = alloc(self.shape, F32)
  let mut dst = 0
  for blk in self.blocks {
    let vals = mx_dequantize_f32(blk)
    for v in vals {
      if dst >= total {
        break
      }
      out.buffer.write(dst, Real(v.to_double()))
      dst += 1
    }
  }
  out
}

///|
/// Number of 32-element MX blocks stored.
pub fn MxArray::block_count(self : MxArray) -> Int32 {
  self.blocks.length()
}

///|
/// Element shape of the logical tensor.
pub fn MxArray::shape(self : MxArray) -> Array[Int32] {
  self.shape.copy()
}

///|
/// Fused block-dequantizing matrix multiplication `A (m x k) @ W (k x n, MxArray)`.
pub fn matmul_mx(a : NDArray, w_mx : MxArray) -> NDArray raise Refused {
  if a.ndim() != 2 || w_mx.shape.length() != 2 {
    raise ShapeMismatch(want=a.shape(), got=w_mx.shape)
  }
  let m = a.shape()[0]
  let k = a.shape()[1]
  let wk = w_mx.shape[0]
  let n = w_mx.shape[1]
  if k != wk {
    raise ShapeMismatch(want=[m, k], got=[wk, n])
  }
  let a_vals = a.to_doubles()
  let out = Array::make(m * n, 0.0)
  let mut cached_bi = -1
  let mut cached_vals : Array[Float] = []
  for p in 0..<k {
    for j in 0..<n {
      let w_idx = p * n + j
      let bi = w_idx / 32
      let off = w_idx % 32
      if bi != cached_bi {
        cached_vals = mx_dequantize_f32(w_mx.blocks[bi])
        cached_bi = bi
      }
      let wv = cached_vals[off].to_double()
      for i in 0..<m {
        out[i * n + j] += a_vals[i * k + p] * wv
      }
    }
  }
  from_doubles(out, [m, n], dtype=F32)
}
