// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Zero-copy Apache Arrow Columnar Format layout descriptor for primitive buffers.
///
/// Follows the Arrow C Data Interface convention: an optional LSB-packed validity bitmap
/// (1 = valid, 0 = null) plus a contiguous little-endian data buffer aligned to 64 bytes when
/// exported via `to_arrow_buffers`.
pub struct ArrowArrayLayout {
  dtype : DType
  len : Int32
  null_count : Int32
  validity : BytesView?
  values : BytesView
}

///|
/// Number of bytes required for an LSB-packed validity bitmap covering `len` elements.
pub fn arrow_validity_byte_len(len : Int32) -> Int32 {
  if len <= 0 {
    0
  } else {
    (len + 7) / 8
  }
}

///|
/// Rounds `byte_len` up to the next 64-byte Apache Arrow buffer alignment boundary.
pub fn arrow_align_64(byte_len : Int32) -> Int32 {
  if byte_len <= 0 {
    0
  } else {
    (byte_len + 63) & -64
  }
}

///|
/// Counts zero (null) bits in the leading `len` positions of an LSB-packed Arrow validity bitmap.
pub fn arrow_null_count(validity : BytesView, len : Int32) -> Int32 {
  let mut nulls = 0
  for i in 0..<len {
    let byte_idx = i / 8
    let bit_idx = i % 8
    if byte_idx < validity.length() {
      let b = validity[byte_idx].to_int()
      if ((b >> bit_idx) & 1) == 0 {
        nulls += 1
      }
    }
  }
  nulls
}

///|
/// Decodes an Arrow LSB-packed validity bitmap into a 1-D `Bool` mask array (`true` = valid).
pub fn null_bitmap_to_mask(
  validity : BytesView,
  len : Int32,
) -> NDArray raise Refused {
  let out = alloc([len], Bool)
  let slice = out.buffer.as_mut_byte_slice()
  for i in 0..<len {
    let byte_idx = i / 8
    let bit_idx = i % 8
    let valid = if byte_idx < validity.length() {
      ((validity[byte_idx].to_int() >> bit_idx) & 1) != 0
    } else {
      false
    }
    slice.put_u8(i, if valid { 1 } else { 0 }) catch {
      e => raise map_slice_err(e)
    }
  }
  out
}

///|
/// Wraps Arrow C-Data / IPC `values` (`BytesView`) and optional `validity` bitmap as a zero-copy
/// read-only 1-D `NDArray` paired with its optional `Bool` validity mask (`host_copy_bytes == 0`).
pub fn from_arrow_buffers(
  values : BytesView,
  dtype~ : DType,
  len~ : Int32,
  validity? : BytesView,
) -> (NDArray, NDArray?) raise Refused {
  let expected_bytes = len * dtype.item_size()
  if values.length() < expected_bytes {
    raise ByteCountMismatch(total=values.length(), item_size=dtype.item_size())
  }
  let view = values[:expected_bytes]
  let buf = Buffer::from_bytes_view(view, dtype~)
  let arr = NDArray::new(buffer=buf, shape=[len])
  let mask_opt = match validity {
    Some(bm) => {
      let need = arrow_validity_byte_len(len)
      if bm.length() < need {
        raise ByteCountMismatch(total=bm.length(), item_size=need)
      }
      Some(null_bitmap_to_mask(bm[:need], len))
    }
    None => None
  }
  (arr, mask_opt)
}

///|
/// Exports a contiguous 1-D `NDArray` (and optional `Bool` validity mask) into an
/// `ArrowArrayLayout` with zero-copy `BytesView` over the values buffer when already contiguous.
pub fn to_arrow_buffers(
  arr : NDArray,
  valid_mask? : NDArray,
) -> ArrowArrayLayout raise Refused {
  let len = arr.size()
  let contiguous = if arr.is_contiguous() { arr } else { arr.copy() }
  let values = contiguous.buffer.as_bytes_view()
  match valid_mask {
    None => { dtype: arr.dtype(), len, null_count: 0, validity: None, values, }
    Some(m) => {
      if m.size() != len {
        raise ShapeMismatch(want=[len], got=[m.size()])
      }
      let bm_len = arrow_validity_byte_len(len)
      let bm = FixedArray::make(bm_len, b'\x00')
      let mut nulls = 0
      let m_flat = if m.is_contiguous() { m } else { m.copy() }
      for i in 0..<len {
        let ok = m_flat.buffer.read(m_flat.offset() + i).to_bool()
        if ok {
          let bi = i / 8
          let bit = i % 8
          bm[bi] = (bm[bi].to_int() | (1 << bit)).to_byte()
        } else {
          nulls += 1
        }
      }
      let validity_bytes = Bytes::from_array(bm[:])[:]
      {
        dtype: arr.dtype(),
        len,
        null_count: nulls,
        validity: Some(validity_bytes),
        values,
      }
    }
  }
}
