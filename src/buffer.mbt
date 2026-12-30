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
/// Sets every element to `value`.
pub fn Buffer::fill(self : Buffer, value : Number) -> Unit raise Refused {
  for i in 0..<self.len {
    self.write(i, value)
  }
}
