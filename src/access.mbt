// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn map_slice_err(err : Error) -> Refused {
  Domain(message=Show::to_string(err))
}

///|
fn read_mut_uint16(
  slice : @slice.MutByteSlice,
  at : Int32,
) -> UInt16 raise Refused {
  let v = slice.get_u16(at, order=@fixed.Little) catch {
    e => raise map_slice_err(e)
  }
  v.to_uint16()
}

///|
fn read_view_uint16(view : BytesView, at : Int32) -> UInt16 raise Refused {
  match @fixed.read_u16(view, at~, order=@fixed.Little) {
    Some(v) => v.to_uint16()
    None => raise IndexOutOfBounds(index=at, len=view.length())
  }
}

///|
/// The element at `index`, widened to the class its dtype belongs to.
pub fn Buffer::read(self : Buffer, index : Int32) -> Number raise Refused {
  if index < 0 || index >= self.len {
    raise IndexOutOfBounds(index~, len=self.len)
  }
  let at = index * self.dtype.item_size()
  match self.storage {
    ReadOnly(view) => read_from_view(view, self.dtype, at)
    Owned(arr) => read_from_mut(@slice.MutByteSlice::of(arr), self.dtype, at)
    Mutable(slice) => read_from_mut(slice, self.dtype, at)
  }
}

///|
fn read_narrow_float(dtype : DType, raw : UInt32) -> Number {
  match dtype {
    F8E4M3 => Real(@fp.F8E4M3::from_bits(raw).to_f64())
    F8E5M2 => Real(@fp.F8E5M2::from_bits(raw).to_f64())
    F8E4M3Fnuz => Real(f8e4m3fnuz_to_f64(raw))
    Fp6E3M2 => Real(fp6_to_f64(raw, 3, 2))
    Fp6E2M3 => Real(fp6_to_f64(raw, 2, 3))
    Fp4E2M1 => Real(@fp.Fp4E2M1::from_bits(raw & 0x0FU).to_f64())
    Ue8m0 => Real(@fp.Ue8m0::from_bits(raw).to_f64())
    _ => Real(0.0)
  }
}

///|
fn read_from_view(
  view : BytesView,
  dtype : DType,
  at : Int32,
) -> Number raise Refused {
  match dtype {
    Bool =>
      match @fixed.read_u8(view, at~) {
        Some(v) => Boolean(v != 0)
        None => raise IndexOutOfBounds(index=at, len=view.length())
      }
    I8 =>
      match @fixed.read_i8(view, at~) {
        Some(v) => Signed(v.to_int64())
        None => raise IndexOutOfBounds(index=at, len=view.length())
      }
    I16 =>
      match @fixed.read_i16(view, at~, order=@fixed.Little) {
        Some(v) => Signed(v.to_int64())
        None => raise IndexOutOfBounds(index=at, len=view.length())
      }
    I32 =>
      match @fixed.read_i32(view, at~, order=@fixed.Little) {
        Some(v) => Signed(v.to_int64())
        None => raise IndexOutOfBounds(index=at, len=view.length())
      }
    I64 =>
      match @fixed.read_i64(view, at~, order=@fixed.Little) {
        Some(v) => Signed(v)
        None => raise IndexOutOfBounds(index=at, len=view.length())
      }
    U8 =>
      match @fixed.read_u8(view, at~) {
        Some(v) => Unsigned(v.to_uint64())
        None => raise IndexOutOfBounds(index=at, len=view.length())
      }
    U16 =>
      match @fixed.read_u16(view, at~, order=@fixed.Little) {
        Some(v) => Unsigned(v.to_uint64())
        None => raise IndexOutOfBounds(index=at, len=view.length())
      }
    U32 =>
      match @fixed.read_u32(view, at~, order=@fixed.Little) {
        Some(v) => Unsigned(v.to_uint64())
        None => raise IndexOutOfBounds(index=at, len=view.length())
      }
    U64 =>
      match @fixed.read_u64(view, at~, order=@fixed.Little) {
        Some(v) => Unsigned(v)
        None => raise IndexOutOfBounds(index=at, len=view.length())
      }
    F16 =>
      Real(@fp.F16::from_bits(read_view_uint16(view, at).to_uint()).to_f64())
    Bf16 =>
      Real(@fp.Bf16::from_bits(read_view_uint16(view, at).to_uint()).to_f64())
    F8E4M3 | F8E5M2 | F8E4M3Fnuz | Fp6E3M2 | Fp6E2M3 | Fp4E2M1 | Ue8m0 =>
      match @fixed.read_u8(view, at~) {
        Some(v) => read_narrow_float(dtype, v.reinterpret_as_uint())
        None => raise IndexOutOfBounds(index=at, len=view.length())
      }
    F32 =>
      match @fixed.read_f32(view, at~, order=@fixed.Little) {
        Some(v) => Real(v.to_double())
        None => raise IndexOutOfBounds(index=at, len=view.length())
      }
    F64 =>
      match @fixed.read_f64(view, at~, order=@fixed.Little) {
        Some(v) => Real(v)
        None => raise IndexOutOfBounds(index=at, len=view.length())
      }
    C64 =>
      match
        (
          @fixed.read_f32(view, at~, order=@fixed.Little),
          @fixed.read_f32(view, at=at + 4, order=@fixed.Little),
        ) {
        (Some(re), Some(im)) =>
          Complex(Complex::new(re.to_double(), im.to_double()))
        _ => raise IndexOutOfBounds(index=at, len=view.length())
      }
    C128 =>
      match
        (
          @fixed.read_f64(view, at~, order=@fixed.Little),
          @fixed.read_f64(view, at=at + 8, order=@fixed.Little),
        ) {
        (Some(re), Some(im)) => Complex(Complex::new(re, im))
        _ => raise IndexOutOfBounds(index=at, len=view.length())
      }
  }
}

///|
fn read_from_mut(
  slice : @slice.MutByteSlice,
  dtype : DType,
  at : Int32,
) -> Number raise Refused {
  try {
    match dtype {
      Bool => Boolean(slice.get_u8(at) != 0)
      I8 => Signed(slice.get_i8(at).to_int64())
      I16 => Signed(slice.get_i16(at, order=@fixed.Little).to_int64())
      I32 => Signed(slice.get_i32(at, order=@fixed.Little).to_int64())
      I64 => Signed(slice.get_i64(at, order=@fixed.Little))
      U8 => Unsigned(slice.get_u8(at).to_uint64())
      U16 => Unsigned(slice.get_u16(at, order=@fixed.Little).to_uint64())
      U32 => Unsigned(slice.get_u32(at, order=@fixed.Little).to_uint64())
      U64 => Unsigned(slice.get_u64(at, order=@fixed.Little))
      F16 =>
        Real(@fp.F16::from_bits(read_mut_uint16(slice, at).to_uint()).to_f64())
      Bf16 =>
        Real(@fp.Bf16::from_bits(read_mut_uint16(slice, at).to_uint()).to_f64())
      F8E4M3 | F8E5M2 | F8E4M3Fnuz | Fp6E3M2 | Fp6E2M3 | Fp4E2M1 | Ue8m0 =>
        read_narrow_float(dtype, slice.get_u8(at).reinterpret_as_uint())
      F32 => Real(slice.get_f32(at, order=@fixed.Little).to_double())
      F64 => Real(slice.get_f64(at, order=@fixed.Little))
      C64 =>
        Complex(
          Complex::new(
            slice.get_f32(at, order=@fixed.Little).to_double(),
            slice.get_f32(at + 4, order=@fixed.Little).to_double(),
          ),
        )
      C128 =>
        Complex(
          Complex::new(
            slice.get_f64(at, order=@fixed.Little),
            slice.get_f64(at + 8, order=@fixed.Little),
          ),
        )
    }
  } catch {
    e => raise map_slice_err(e)
  }
}

///|
/// Stores `value` at `index`, converted to the buffer's dtype.
pub fn Buffer::write(
  self : Buffer,
  index : Int32,
  value : Number,
) -> Unit raise Refused {
  if index < 0 || index >= self.len {
    raise IndexOutOfBounds(index~, len=self.len)
  }
  let slice = self.as_mut_byte_slice()
  let at = index * self.dtype.item_size()
  try {
    match self.dtype {
      Bool => slice.put_u8(at, if value.to_bool() { 1 } else { 0 })
      I8 =>
        slice.put_u8(
          at,
          (value.to_int64().reinterpret_as_uint64() & 0xFFUL).to_int(),
        )
      I16 =>
        slice.put_u16(
          at,
          (value.to_int64().reinterpret_as_uint64() & 0xFFFFUL).to_int(),
          order=@fixed.Little,
        )
      I32 =>
        slice.put_u32(
          at,
          (value.to_int64().reinterpret_as_uint64() & 0xFFFFFFFFUL).to_uint(),
          order=@fixed.Little,
        )
      I64 => slice.put_i64(at, value.to_int64(), order=@fixed.Little)
      U8 =>
        slice.put_u8(
          at,
          (value.to_int64().reinterpret_as_uint64() & 0xFFUL).to_int(),
        )
      U16 =>
        slice.put_u16(
          at,
          (value.to_int64().reinterpret_as_uint64() & 0xFFFFUL).to_int(),
          order=@fixed.Little,
        )
      U32 =>
        slice.put_u32(
          at,
          (value.to_int64().reinterpret_as_uint64() & 0xFFFFFFFFUL).to_uint(),
          order=@fixed.Little,
        )
      U64 =>
        slice.put_u64(
          at,
          value.to_int64().reinterpret_as_uint64(),
          order=@fixed.Little,
        )
      F16 =>
        slice.put_u16(
          at,
          @fp.F16::of_f64(value.to_double()).to_bits().reinterpret_as_int(),
          order=@fixed.Little,
        )
      Bf16 =>
        slice.put_u16(
          at,
          @fp.Bf16::of_f64(value.to_double()).to_bits().reinterpret_as_int(),
          order=@fixed.Little,
        )
      F8E4M3 =>
        slice.put_u8(
          at,
          @fp.F8E4M3::of_f64(value.to_double()).to_bits().reinterpret_as_int(),
        )
      F8E5M2 =>
        slice.put_u8(
          at,
          @fp.F8E5M2::of_f64(value.to_double()).to_bits().reinterpret_as_int(),
        )
      F8E4M3Fnuz => slice.put_u8(at, f64_to_f8e4m3fnuz(value.to_double()))
      Fp6E3M2 => slice.put_u8(at, f64_to_fp6(value.to_double(), 3, 2))
      Fp6E2M3 => slice.put_u8(at, f64_to_fp6(value.to_double(), 2, 3))
      Fp4E2M1 =>
        slice.put_u8(
          at,
          @fp.Fp4E2M1::of_f64(value.to_double()).to_bits().reinterpret_as_int() &
          0x0F,
        )
      Ue8m0 =>
        slice.put_u8(
          at,
          @fp.Ue8m0::of_f64(value.to_double()).to_bits().reinterpret_as_int() &
          0xFF,
        )
      F32 =>
        slice.put_f32(
          at,
          Float::from_double(value.to_double()),
          order=@fixed.Little,
        )
      F64 => slice.put_f64(at, value.to_double(), order=@fixed.Little)
      C64 => {
        let c = value.to_complex()
        slice.put_f32(at, Float::from_double(c.re), order=@fixed.Little)
        slice.put_f32(at + 4, Float::from_double(c.im), order=@fixed.Little)
      }
      C128 => {
        let c = value.to_complex()
        slice.put_f64(at, c.re, order=@fixed.Little)
        slice.put_f64(at + 8, c.im, order=@fixed.Little)
      }
    }
  } catch {
    e => raise map_slice_err(e)
  }
}
