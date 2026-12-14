// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
priv enum Storage {
  Owned(FixedArray[Byte])
  Mutable(@slice.MutByteSlice)
  ReadOnly(BytesView)
}

///|
/// A flat block of elements of one dtype, which views of an array share.
///
/// The bytes are little endian on every target, so a buffer written on one machine reads back the
/// same on another and a file of vectors can carry raw values. Storage may be owned, a borrowed
/// mutable `MutByteSlice`, or a zero-copy read-only `BytesView`.
pub struct Buffer {
  priv storage : Storage
  dtype : DType
  len : Int32
}

///|
/// Allocates `len` elements of `dtype`, zeroed.
pub fn Buffer::new(dtype~ : DType, len~ : Int32) -> Buffer {
  {
    storage: Owned(FixedArray::make(len * dtype.item_size(), b'\x00')),
    dtype,
    len,
  }
}

///|
/// Wraps bytes by copying into a mutable buffer; a partial element is refused.
pub fn Buffer::from_bytes(
  bytes : Bytes,
  dtype~ : DType,
) -> Buffer raise Refused {
  let size = dtype.item_size()
  let total = bytes.length()
  if total % size != 0 {
    raise ByteCountMismatch(total~, item_size=size)
  }
  { storage: Owned(bytes.to_fixedarray()), dtype, len: total / size, }
}

///|
/// Wraps a `BytesView` as a zero-copy read-only buffer; a partial element is refused.
pub fn Buffer::from_bytes_view(
  bytes : BytesView,
  dtype~ : DType,
) -> Buffer raise Refused {
  let size = dtype.item_size()
  let total = bytes.length()
  if total % size != 0 {
    raise ByteCountMismatch(total~, item_size=size)
  }
  { storage: ReadOnly(bytes), dtype, len: total / size, }
}

///|
/// Wraps a `MutByteSlice` as a zero-copy mutable buffer; a partial element is refused.
pub fn Buffer::from_mut_byte_slice(
  slice : @slice.MutByteSlice,
  dtype~ : DType,
) -> Buffer raise Refused {
  let size = dtype.item_size()
  let total = slice.length()
  if total % size != 0 {
    raise ByteCountMismatch(total~, item_size=size)
  }
  { storage: Mutable(slice), dtype, len: total / size, }
}

///|
/// The element type this buffer stores.
pub fn Buffer::dtype(self : Buffer) -> DType {
  self.dtype
}

///|
/// How many elements the buffer holds.
pub fn Buffer::len(self : Buffer) -> Int32 {
  self.len
}

///|
/// How many bytes the buffer spans (`len * dtype.item_size()`).
pub fn Buffer::byte_len(self : Buffer) -> Int32 {
  self.len * self.dtype.item_size()
}

///|
/// True when the buffer wraps an immutable `BytesView` and refuses writes.
pub fn Buffer::is_read_only(self : Buffer) -> Bool {
  self.storage is ReadOnly(_)
}

///|
/// A copy of the bytes, for handing to another library or writing to a file.
pub fn Buffer::to_bytes(self : Buffer) -> Bytes {
  match self.storage {
    Owned(arr) => Bytes::from_array(arr[:])
    Mutable(slice) => slice.to_bytes()
    ReadOnly(view) => view.to_owned()
  }
}

///|
/// A read-only `BytesView` over the buffer (zero-copy when backed by `BytesView`).
pub fn Buffer::as_bytes_view(self : Buffer) -> BytesView {
  match self.storage {
    ReadOnly(view) => view
    Owned(arr) => Bytes::from_array(arr[:])[:]
    Mutable(slice) => slice.to_bytes()[:]
  }
}

///|
/// A zero-copy mutable `MutByteSlice` over the buffer; refused if read-only.
pub fn Buffer::as_mut_byte_slice(
  self : Buffer,
) -> @slice.MutByteSlice raise Refused {
  match self.storage {
    Owned(arr) => @slice.MutByteSlice::of(arr)
    Mutable(slice) => slice
    ReadOnly(_) =>
      raise Domain(message="cannot mutably borrow a read-only buffer")
  }
}

///|
fn Buffer::raw_owned_bytes(self : Buffer) -> FixedArray[Byte]? {
  match self.storage {
    Owned(arr) => Some(arr)
    _ => None
  }
}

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
    F8E4M3 =>
      match @fixed.read_u8(view, at~) {
        Some(v) => Real(@fp.F8E4M3::from_bits(v.reinterpret_as_uint()).to_f64())
        None => raise IndexOutOfBounds(index=at, len=view.length())
      }
    F8E5M2 =>
      match @fixed.read_u8(view, at~) {
        Some(v) => Real(@fp.F8E5M2::from_bits(v.reinterpret_as_uint()).to_f64())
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
      F8E4M3 =>
        Real(
          @fp.F8E4M3::from_bits(slice.get_u8(at).reinterpret_as_uint()).to_f64(),
        )
      F8E5M2 =>
        Real(
          @fp.F8E5M2::from_bits(slice.get_u8(at).reinterpret_as_uint()).to_f64(),
        )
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
/// Stores `value` at `index`, converted the way C converts it to the buffer's dtype.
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
      I8 => {
        let low = (value.to_int64().reinterpret_as_uint64() & 0xFFUL).to_int()
        slice.put_u8(at, low)
      }
      I16 => {
        let low = (value.to_int64().reinterpret_as_uint64() & 0xFFFFUL).to_int()
        slice.put_u16(at, low, order=@fixed.Little)
      }
      I32 => {
        let low = (value.to_int64().reinterpret_as_uint64() & 0xFFFFFFFFUL).to_uint()
        slice.put_u32(at, low, order=@fixed.Little)
      }
      I64 => slice.put_i64(at, value.to_int64(), order=@fixed.Little)
      U8 => {
        let low = (value.to_int64().reinterpret_as_uint64() & 0xFFUL).to_int()
        slice.put_u8(at, low)
      }
      U16 => {
        let low = (value.to_int64().reinterpret_as_uint64() & 0xFFFFUL).to_int()
        slice.put_u16(at, low, order=@fixed.Little)
      }
      U32 => {
        let low = (value.to_int64().reinterpret_as_uint64() & 0xFFFFFFFFUL).to_uint()
        slice.put_u32(at, low, order=@fixed.Little)
      }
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

///|
/// Sets every element to `value`.
pub fn Buffer::fill(self : Buffer, value : Number) -> Unit raise Refused {
  for i in 0..<self.len {
    self.write(i, value)
  }
}
