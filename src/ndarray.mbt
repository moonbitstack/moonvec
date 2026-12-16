// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Byte-level layout metadata for zero-copy cross-library interop (`moondata`, `moondask`,
/// `moontile`, `moonggml`, `moonsft`).
#derive(Eq, @debug.Debug)
pub(all) struct TensorLayout {
  shape : Array[Int32]
  byte_strides : Array[Int32]
  byte_offset : Int32
  dtype : DType
}

///|
/// An N-dimensional array: a view over a flat buffer, described by a shape and a stride per axis.
///
/// The strides are counted in elements, not bytes, and follow C order: the last axis varies
/// fastest. Any axis may have stride 0, which is how a size-one axis broadcasts without
/// copying its data, and any axis may be negative, which is how a reversed view is made. Two arrays
/// made by slicing the same array share one buffer, so a write through one is visible through the
/// other.
pub struct NDArray {
  buffer : Buffer
  shape : Array[Int32]
  strides : Array[Int32]
  offset : Int32
}

///|
/// Builds a view over `buffer`; the strides default to the contiguous layout of `shape`.
pub fn NDArray::new(
  buffer~ : Buffer,
  shape~ : Array[Int32],
  strides? : Array[Int32],
  offset~ : Int32 = 0,
) -> NDArray raise Refused {
  for dim in shape {
    if dim < 0 {
      raise CannotReshape(size=buffer.len(), shape~)
    }
  }
  let strides = match strides {
    Some(strides) => {
      if strides.length() != shape.length() {
        raise ShapeMismatch(want=shape, got=strides)
      }
      strides
    }
    None => contiguous_strides(shape)
  }
  if offset < 0 {
    raise IndexOutOfBounds(index=offset, len=buffer.len())
  }
  let mut reach = offset
  for i in 0..<shape.length() {
    if shape[i] > 1 {
      let step = strides[i] * (shape[i] - 1)
      if step > 0 {
        reach = reach + step
      }
    }
  }
  if shape.length() > 0 && element_count(shape) > 0 && reach >= buffer.len() {
    raise IndexOutOfBounds(index=reach, len=buffer.len())
  }
  { buffer, shape, strides, offset, }
}

///|
/// The buffer this view reads, shared with every other view of the same data.
pub fn NDArray::buffer(self : NDArray) -> Buffer {
  self.buffer
}

///|
/// The size of each axis; a copy, so changing it cannot break the view.
pub fn NDArray::shape(self : NDArray) -> Array[Int32] {
  self.shape.copy()
}

///|
/// The element distance between neighbours along each axis; a copy.
pub fn NDArray::strides(self : NDArray) -> Array[Int32] {
  self.strides.copy()
}

///|
/// The index in the buffer of the first element, after any slicing.
pub fn NDArray::offset(self : NDArray) -> Int32 {
  self.offset
}

///|
/// How many axes the shape has.
pub fn NDArray::ndim(self : NDArray) -> Int32 {
  self.shape.length()
}

///|
/// How many elements the shape holds, counting a stretched axis once per position.
pub fn NDArray::size(self : NDArray) -> Int32 {
  element_count(self.shape)
}

///|
/// The element type of the buffer.
pub fn NDArray::dtype(self : NDArray) -> DType {
  self.buffer.dtype
}

///|
/// The byte offset of the first element from the start of the backing buffer.
pub fn NDArray::byte_offset(self : NDArray) -> Int32 {
  self.offset * self.dtype().item_size()
}

///|
/// The byte distance between neighbours along each axis.
pub fn NDArray::byte_strides(self : NDArray) -> Array[Int32] {
  let item = self.dtype().item_size()
  self.strides.map(fn(s) { s * item })
}

///|
/// The byte-level layout descriptor of this view.
pub fn NDArray::tensor_layout(self : NDArray) -> TensorLayout {
  {
    shape: self.shape(),
    byte_strides: self.byte_strides(),
    byte_offset: self.byte_offset(),
    dtype: self.dtype(),
  }
}

///|
/// Zero-copy read-only byte view when the array is contiguous; refused if strided/non-contiguous.
pub fn NDArray::as_bytes_view(self : NDArray) -> BytesView raise Refused {
  if !self.is_contiguous() {
    raise Domain(message="cannot borrow a non-contiguous array as a byte view")
  }
  let item = self.dtype().item_size()
  let start = self.offset * item
  let stop = start + self.size() * item
  self.buffer.as_bytes_view()[start:stop]
}

///|
/// Zero-copy mutable byte slice when contiguous and backed by mutable storage.
pub fn NDArray::as_mut_byte_slice(
  self : NDArray,
) -> @slice.MutByteSlice raise Refused {
  if !self.is_contiguous() {
    raise Domain(
      message="cannot mutably borrow a non-contiguous array as a byte slice",
    )
  }
  let item = self.dtype().item_size()
  let start = self.offset * item
  let stop = start + self.size() * item
  self.buffer.as_mut_byte_slice().sub(start, end=stop) catch {
    e => raise map_slice_err(e)
  }
}

///|
/// True for a 0-dimensional array, the result of a full reduction.
pub fn NDArray::is_scalar(self : NDArray) -> Bool {
  self.shape.length() == 0
}

///|
/// True when the elements sit next to each other in buffer order, so a backend can take the whole
/// array as one run.
pub fn NDArray::is_contiguous(self : NDArray) -> Bool {
  if self.shape.length() == 0 {
    return true
  }
  let mut expected = 1
  let mut i = self.shape.length() - 1
  while i >= 0 {
    if self.shape[i] != 1 && self.strides[i] != expected {
      return false
    }
    expected = expected * self.shape[i]
    i = i - 1
  }
  true
}

///|
/// The offset of the element at `index`, without checking that `index` is inside the shape.
fn NDArray::offset_of(self : NDArray, index : ArrayView[Int32]) -> Int32 {
  let mut at = self.offset
  for i in 0..<index.length() {
    at = at + index[i] * self.strides[i]
  }
  at
}

///|
/// The element at `index`, one integer per axis.
#alias("_[_]")
pub fn NDArray::at(
  self : NDArray,
  index : Array[Int32],
) -> Number raise Refused {
  check_index(self.shape, index)
  self.buffer.read(self.offset_of(index))
}

///|
/// Writes one element at `index`.
#alias("_[_]=_")
pub fn NDArray::set_at(
  self : NDArray,
  index : Array[Int32],
  value : Number,
) -> Unit raise Refused {
  check_index(self.shape, index)
  self.buffer.write(self.offset_of(index), value)
}

///|
/// Slices along axis 0 (`arr[start:end]`), defaulting to `[0:shape[0]]`.
#alias("_[_:_]")
pub fn NDArray::slice_axis0(
  self : NDArray,
  start~ : Int32 = 0,
  end? : Int32,
) -> NDArray raise Refused {
  if self.shape.length() == 0 {
    raise ShapeMismatch(want=[1], got=self.shape)
  }
  let stop = match end {
    Some(e) => e
    None => self.shape[0]
  }
  slice(self, [Span(start, stop, 1)])
}

///|
fn check_index(
  shape : Array[Int32],
  index : Array[Int32],
) -> Unit raise Refused {
  if index.length() != shape.length() {
    raise ShapeMismatch(want=shape, got=index)
  }
  for i in 0..<index.length() {
    if index[i] < 0 || index[i] >= shape[i] {
      raise IndexOutOfBounds(index=index[i], len=shape[i])
    }
  }
}

///|
/// The one value of a 0-dimensional array.
pub fn NDArray::item(self : NDArray) -> Number raise Refused {
  if !self.is_scalar() {
    raise ShapeMismatch(want=[], got=self.shape)
  }
  self.buffer.read(self.offset)
}

///|
/// Every element in row-major order, as a fresh array.
pub fn NDArray::to_numbers(self : NDArray) -> Array[Number] raise Refused {
  let out = Array::make(self.size(), Boolean(false))
  let mut at = 0
  for_each_offset(self, fn(offset) raise Refused {
    out[at] = self.buffer.read(offset)
    at = at + 1
  })
  out
}

///|
/// Every element as a double, in row-major order. Complex values lose their imaginary part, as any
/// conversion to a real type does.
pub fn NDArray::to_doubles(self : NDArray) -> Array[Double] raise Refused {
  let values = self.to_numbers()
  values.map(fn(v) { v.to_double() })
}

///|
/// A contiguous copy, whatever the layout of this view.
pub fn NDArray::copy(self : NDArray) -> NDArray raise Refused {
  let out = alloc(self.shape, self.buffer.dtype)
  let mut at = 0
  for_each_offset(self, fn(offset) raise Refused {
    out.buffer.write(at, self.buffer.read(offset))
    at = at + 1
  })
  out
}

///|
/// The product of the axis sizes; an empty shape has one element, the 0-dimensional case.
fn element_count(shape : Array[Int32]) -> Int32 {
  let mut total = 1
  for dim in shape {
    total = total * dim
  }
  total
}

///|
/// The strides of a contiguous array of this shape.
fn contiguous_strides(shape : Array[Int32]) -> Array[Int32] {
  let strides = Array::make(shape.length(), 1)
  if shape.length() == 0 {
    return strides
  }
  let mut run = 1
  let mut i = shape.length() - 1
  while i >= 0 {
    strides[i] = run
    run = run * shape[i]
    i = i - 1
  }
  strides
}

///|
/// Allocates a zeroed contiguous array of `shape`.
fn alloc(shape : Array[Int32], dtype : DType) -> NDArray {
  let count = element_count(shape)
  {
    buffer: Buffer::new(dtype~, len=count),
    shape,
    strides: contiguous_strides(shape),
    offset: 0,
  }
}
