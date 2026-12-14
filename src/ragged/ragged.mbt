// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Awkward-style variable-length 2-D array backed by monotonic CSR `offsets` and one flat
/// `@moonvec.NDArray` of values.
pub struct Ragged {
  offsets : Array[Int32]
  values : @v.NDArray
}

///|
/// Builds a `Ragged` array from monotonic `offsets` (`offsets[0] == 0`, `offsets.last() == values.size()`).
pub fn Ragged::from_offsets(
  offsets : Array[Int32],
  values : @v.NDArray,
) -> Ragged raise @v.Refused {
  if values.ndim() != 1 {
    raise @v.ShapeMismatch(want=[values.size()], got=values.shape())
  }
  if offsets.is_empty() || offsets[0] != 0 {
    raise @v.Domain(message="ragged offsets must start at 0")
  }
  for i in 1..<offsets.length() {
    if offsets[i] < offsets[i - 1] {
      raise @v.Domain(message="ragged offsets must be non-decreasing")
    }
  }
  if offsets[offsets.length() - 1] != values.size() {
    raise @v.ShapeMismatch(want=[offsets[offsets.length() - 1]], got=[
      values.size(),
    ])
  }
  { offsets: offsets.copy(), values, }
}

///|
/// Builds a `Ragged` array from per-row lengths.
pub fn Ragged::from_lengths(
  lengths : Array[Int32],
  values : @v.NDArray,
) -> Ragged raise @v.Refused {
  let offsets : Array[Int32] = [0]
  let mut acc = 0
  for len in lengths {
    if len < 0 {
      raise @v.Domain(message="ragged row length cannot be negative")
    }
    acc = acc + len
    offsets.push(acc)
  }
  Ragged::from_offsets(offsets, values)
}

///|
/// Packs a list of `Double` rows into one `Ragged` array.
pub fn Ragged::from_rows(
  rows : Array[Array[Double]],
  dtype~ : @v.DType = @v.F64,
) -> Ragged raise @v.Refused {
  let offsets : Array[Int32] = [0]
  let flat : Array[Double] = []
  let mut acc = 0
  for row in rows {
    for x in row {
      flat.push(x)
    }
    acc = acc + row.length()
    offsets.push(acc)
  }
  let values = @v.from_doubles(flat, [acc], dtype~)
  { offsets, values, }
}

///|
pub fn Ragged::num_rows(self : Ragged) -> Int32 {
  self.offsets.length() - 1
}

///|
pub fn Ragged::total_len(self : Ragged) -> Int32 {
  self.values.size()
}

///|
pub fn Ragged::offsets(self : Ragged) -> Array[Int32] {
  self.offsets.copy()
}

///|
pub fn Ragged::lengths(self : Ragged) -> Array[Int32] {
  Array::makei(self.num_rows(), fn(i) { self.offsets[i + 1] - self.offsets[i] })
}

///|
pub fn Ragged::values(self : Ragged) -> @v.NDArray {
  self.values
}

///|
/// Zero-copy slice of row `index` sharing the underlying `values` buffer.
pub fn Ragged::row(self : Ragged, index : Int32) -> @v.NDArray raise @v.Refused {
  let n = self.num_rows()
  let pos = if index < 0 { index + n } else { index }
  if pos < 0 || pos >= n {
    raise @v.IndexOutOfBounds(index~, len=n)
  }
  @v.slice(self.values, [@v.span(self.offsets[pos], self.offsets[pos + 1])])
}

///|
/// Zero-copy sub-range `[start, stop)` of rows sharing the underlying `values` buffer.
pub fn Ragged::slice_rows(
  self : Ragged,
  start : Int32,
  stop : Int32,
) -> Ragged raise @v.Refused {
  let n = self.num_rows()
  let s = if start < 0 { 0 } else if start > n { n } else { start }
  let e = if stop < s { s } else if stop > n { n } else { stop }
  let base = self.offsets[s]
  let end_off = self.offsets[e]
  let sub_offsets : Array[Int32] = []
  for i in s..<=e {
    sub_offsets.push(self.offsets[i] - base)
  }
  let sub_values = @v.slice(self.values, [@v.span(base, end_off)])
  { offsets: sub_offsets, values: sub_values, }
}

///|
/// Sum of each row as a 1-D `NDArray` (0.0 for empty rows).
pub fn Ragged::row_sums(self : Ragged) -> @v.NDArray raise @v.Refused {
  let n = self.num_rows()
  let sums = Array::make(n, 0.0)
  for i in 0..<n {
    if self.offsets[i + 1] > self.offsets[i] {
      sums[i] = @v.sum(self.row(i)).item().to_double()
    }
  }
  @v.from_doubles(sums, [n], dtype=@v.F64)
}

///|
/// Mean of each row; empty rows produce `NaN`.
pub fn Ragged::row_means(self : Ragged) -> @v.NDArray raise @v.Refused {
  let n = self.num_rows()
  let means = Array::make(n, 0.0 / 0.0)
  for i in 0..<n {
    let len = self.offsets[i + 1] - self.offsets[i]
    if len > 0 {
      means[i] = @v.sum(self.row(i)).item().to_double() / len.to_double()
    }
  }
  @v.from_doubles(means, [n], dtype=@v.F64)
}

///|
/// Applies an elementwise array transform to `values`, keeping the same `offsets`.
pub fn Ragged::map_values(
  self : Ragged,
  f : (@v.NDArray) -> @v.NDArray raise @v.Refused,
) -> Ragged raise @v.Refused {
  let mapped = f(self.values)
  if mapped.ndim() != 1 || mapped.size() != self.values.size() {
    raise @v.ShapeMismatch(want=[self.values.size()], got=mapped.shape())
  }
  { offsets: self.offsets.copy(), values: mapped, }
}

///|
/// Pads every row to the maximum row length with `fill`, returning a dense `[num_rows, max_len]` array.
pub fn Ragged::to_padded(
  self : Ragged,
  fill~ : Double = 0.0,
) -> @v.NDArray raise @v.Refused {
  let n = self.num_rows()
  let mut max_len = 0
  for i in 0..<n {
    let len = self.offsets[i + 1] - self.offsets[i]
    if len > max_len {
      max_len = len
    }
  }
  let out = @v.full([n, max_len], @v.Real(fill), dtype=@v.F64)
  for i in 0..<n {
    let start = self.offsets[i]
    let stop = self.offsets[i + 1]
    for j in 0..<(stop - start) {
      out.set_at([i, j], self.values.at([start + j]))
    }
  }
  out
}

///|
/// Multi-level nested ragged array: `levels[0]` indexes `levels[1]`, ..., and `levels.last()`
/// indexes `values`.
pub struct NestedRagged {
  levels : Array[Array[Int32]]
  values : @v.NDArray
}

///|
pub fn NestedRagged::new(
  levels : Array[Array[Int32]],
  values : @v.NDArray,
) -> NestedRagged raise @v.Refused {
  if levels.is_empty() {
    raise @v.Domain(
      message="nested ragged array needs at least one offset level",
    )
  }
  if values.ndim() != 1 {
    raise @v.ShapeMismatch(want=[values.size()], got=values.shape())
  }
  for k in 0..<levels.length() {
    let off = levels[k]
    if off.is_empty() || off[0] != 0 {
      raise @v.Domain(message="nested ragged offsets must start at 0")
    }
    for i in 1..<off.length() {
      if off[i] < off[i - 1] {
        raise @v.Domain(message="nested ragged offsets must be non-decreasing")
      }
    }
    let expected = if k + 1 < levels.length() {
      levels[k + 1].length() - 1
    } else {
      values.size()
    }
    if off[off.length() - 1] != expected {
      raise @v.ShapeMismatch(want=[off[off.length() - 1]], got=[expected])
    }
  }
  { levels: levels.map(fn(a) { a.copy() }), values, }
}

///|
pub fn NestedRagged::depth(self : NestedRagged) -> Int32 {
  self.levels.length()
}

///|
pub fn NestedRagged::outer_len(self : NestedRagged) -> Int32 {
  self.levels[0].length() - 1
}

///|
pub fn NestedRagged::level_offsets(
  self : NestedRagged,
  level : Int32,
) -> Array[Int32] raise @v.Refused {
  if level < 0 || level >= self.levels.length() {
    raise @v.AxisOutOfRange(axis=level, ndim=self.levels.length())
  }
  self.levels[level].copy()
}

///|
/// Collapses the outermost nesting level by composing `levels[0]` with `levels[1]`.
pub fn NestedRagged::flatten_one(
  self : NestedRagged,
) -> NestedRagged raise @v.Refused {
  if self.levels.length() <= 1 {
    raise @v.Domain(
      message="cannot flatten a single-level ragged array further",
    )
  }
  let outer = self.levels[0]
  let inner = self.levels[1]
  let composed = outer.map(fn(idx) { inner[idx] })
  let rest : Array[Array[Int32]] = [composed]
  for k in 2..<self.levels.length() {
    rest.push(self.levels[k].copy())
  }
  { levels: rest, values: self.values, }
}

///|
/// Collapses all nesting levels into a flat 1-D `@moonvec.NDArray`.
pub fn NestedRagged::flatten_all(self : NestedRagged) -> @v.NDArray {
  self.values
}

///|
/// Converts a single-level `NestedRagged` (or after composing all levels) to `Ragged`.
pub fn NestedRagged::to_ragged(self : NestedRagged) -> Ragged raise @v.Refused {
  let mut cur = self
  while cur.depth() > 1 {
    cur = cur.flatten_one()
  }
  Ragged::from_offsets(cur.levels[0], cur.values)
}
