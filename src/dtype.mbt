// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// The element type of an array.
///
/// Covers boolean, signed/unsigned integers, standard IEEE 754 floats, low-precision AI floats
/// (`F16`, `Bf16`, `F8E4M3`, `F8E5M2`, `F8E4M3Fnuz`, `Fp6E3M2`, `Fp6E2M3`, `Fp4E2M1`, `Ue8m0`),
/// and complex widths (22 variants total).
pub(all) enum DType {
  Bool
  I8
  I16
  I32
  I64
  U8
  U16
  U32
  U64
  F16
  Bf16
  F8E4M3
  F8E5M2
  F8E4M3Fnuz
  Fp6E3M2
  Fp6E2M3
  Fp4E2M1
  Ue8m0
  F32
  F64
  C64
  C128
}

///|
/// The number of bytes one element occupies in an unpacked byte buffer.
///
/// Sub-byte microscaling types (`Fp4E2M1`, `Fp6E3M2`, `Fp6E2M3`) take 1 byte per element in
/// unpacked `Buffer` storage; use `MxArray` for packed 32-element OCP MX blocks.
pub fn DType::item_size(self : DType) -> Int32 {
  match self {
    Bool
    | I8
    | U8
    | F8E4M3
    | F8E5M2
    | F8E4M3Fnuz
    | Fp6E3M2
    | Fp6E2M3
    | Fp4E2M1
    | Ue8m0 => 1
    I16 | U16 | F16 | Bf16 => 2
    I32 | U32 | F32 => 4
    I64 | U64 | F64 | C64 => 8
    C128 => 16
  }
}

///|
/// The bit width of one element in packed storage (4 for `Fp4E2M1`, 6 for `Fp6*`).
pub fn DType::bit_width(self : DType) -> Int32 {
  match self {
    Fp4E2M1 => 4
    Fp6E3M2 | Fp6E2M3 => 6
    _ => self.item_size() * 8
  }
}

///|
/// The name this type is written as, lower case and without spaces.
pub fn DType::name(self : DType) -> String {
  match self {
    Bool => "bool"
    I8 => "int8"
    I16 => "int16"
    I32 => "int32"
    I64 => "int64"
    U8 => "uint8"
    U16 => "uint16"
    U32 => "uint32"
    U64 => "uint64"
    F16 => "float16"
    Bf16 => "bfloat16"
    F8E4M3 => "float8_e4m3"
    F8E5M2 => "float8_e5m2"
    F8E4M3Fnuz => "float8_e4m3fnuz"
    Fp6E3M2 => "float6_e3m2"
    Fp6E2M3 => "float6_e2m3"
    Fp4E2M1 => "float4_e2m1"
    Ue8m0 => "ue8m0"
    F32 => "float32"
    F64 => "float64"
    C64 => "complex64"
    C128 => "complex128"
  }
}

///|
/// Reads a dtype back from its name, as written by `to_string` or a vector file.
pub fn DType::parse(text : StringView) -> DType? {
  match text {
    "bool" => Some(Bool)
    "int8" => Some(I8)
    "int16" => Some(I16)
    "int32" => Some(I32)
    "int64" => Some(I64)
    "uint8" => Some(U8)
    "uint16" => Some(U16)
    "uint32" => Some(U32)
    "uint64" => Some(U64)
    "float16" => Some(F16)
    "bfloat16" => Some(Bf16)
    "float8_e4m3" => Some(F8E4M3)
    "float8_e5m2" => Some(F8E5M2)
    "float8_e4m3fnuz" => Some(F8E4M3Fnuz)
    "float6_e3m2" => Some(Fp6E3M2)
    "float6_e2m3" => Some(Fp6E2M3)
    "float4_e2m1" => Some(Fp4E2M1)
    "ue8m0" => Some(Ue8m0)
    "float32" => Some(F32)
    "float64" => Some(F64)
    "complex64" => Some(C64)
    "complex128" => Some(C128)
    _ => None
  }
}

///|
pub impl Show for DType with fn to_string(self) {
  self.name()
}

///|
pub impl @debug.Debug for DType with fn to_repr(self) {
  @debug.Repr::literal("DType::" + self.constructor_name())
}

///|
fn DType::constructor_name(self : DType) -> String {
  @debug.Repr::literal(
    match self {
      Bool => "Bool"
      I8 => "I8"
      I16 => "I16"
      I32 => "I32"
      I64 => "I64"
      U8 => "U8"
      U16 => "U16"
      U32 => "U32"
      U64 => "U64"
      F16 => "F16"
      Bf16 => "Bf16"
      F8E4M3 => "F8E4M3"
      F8E5M2 => "F8E5M2"
      F8E4M3Fnuz => "F8E4M3Fnuz"
      Fp6E3M2 => "Fp6E3M2"
      Fp6E2M3 => "Fp6E2M3"
      Fp4E2M1 => "Fp4E2M1"
      Ue8m0 => "Ue8m0"
      F32 => "F32"
      F64 => "F64"
      C64 => "C64"
      C128 => "C128"
    },
  ).to_string()
}

///|
pub impl Eq for DType with fn equal(self, other) {
  self.index() == other.index()
}

///|
/// The row and column of the dtype in the promotion table.
fn DType::index(self : DType) -> Int32 {
  match self {
    Bool => 0
    I8 => 1
    I16 => 2
    I32 => 3
    I64 => 4
    U8 => 5
    U16 => 6
    U32 => 7
    U64 => 8
    F16 => 9
    F32 => 10
    F64 => 11
    C64 => 12
    C128 => 13
    Bf16 => 14
    F8E4M3 => 15
    F8E5M2 => 16
    F8E4M3Fnuz => 17
    Fp6E3M2 => 18
    Fp6E2M3 => 19
    Fp4E2M1 => 20
    Ue8m0 => 21
  }
}

///|
/// True for the boolean dtype.
pub fn DType::is_bool(self : DType) -> Bool {
  self is Bool
}

///|
/// True for the signed and unsigned integer dtypes, false for `bool`.
pub fn DType::is_integer(self : DType) -> Bool {
  match self {
    I8 | I16 | I32 | I64 | U8 | U16 | U32 | U64 => true
    _ => false
  }
}

///|
/// True for the four signed integer dtypes.
pub fn DType::is_signed(self : DType) -> Bool {
  match self {
    I8 | I16 | I32 | I64 => true
    _ => false
  }
}

///|
/// True for real floating-point dtypes (including low-precision AI and MX microscaling floats).
pub fn DType::is_float(self : DType) -> Bool {
  match self {
    F8E4M3
    | F8E5M2
    | F8E4M3Fnuz
    | Fp6E3M2
    | Fp6E2M3
    | Fp4E2M1
    | Ue8m0
    | F16
    | Bf16
    | F32
    | F64 => true
    _ => false
  }
}

///|
/// True for OCP microscaling / sub-byte element types.
pub fn DType::is_microscaling(self : DType) -> Bool {
  match self {
    F8E4M3Fnuz | Fp6E3M2 | Fp6E2M3 | Fp4E2M1 | Ue8m0 => true
    _ => false
  }
}

///|
/// True for the two complex dtypes.
pub fn DType::is_complex(self : DType) -> Bool {
  match self {
    C64 | C128 => true
    _ => false
  }
}

///|
/// True for anything whose values are stored as a real or complex floating-point number.
pub fn DType::is_real(self : DType) -> Bool {
  self.is_float() || self.is_complex()
}

///|
/// True for exact integer and boolean dtypes.
pub fn DType::is_exact(self : DType) -> Bool {
  self.is_bool() || self.is_integer()
}

///|
/// The float dtype that holds this one at the same width, for operations that leave the integer
/// domain. Complex and float dtypes are returned unchanged.
pub fn DType::to_real(self : DType) -> DType {
  match self {
    Bool | I8 | U8 => F16
    I16 | U16 => F32
    I32 | U32 | I64 | U64 => F64
    F8E4M3
    | F8E5M2
    | F8E4M3Fnuz
    | Fp6E3M2
    | Fp6E2M3
    | Fp4E2M1
    | Ue8m0
    | F16
    | Bf16
    | F32
    | F64
    | C64
    | C128 => self
  }
}

///|
/// The byte width of the floating-point component of `self`.
pub fn DType::float_size(self : DType) -> Int32 {
  match self {
    F8E4M3 | F8E5M2 | F8E4M3Fnuz | Fp6E3M2 | Fp6E2M3 | Fp4E2M1 | Ue8m0 => 1
    F16 | Bf16 => 2
    F32 | C64 => 4
    _ => 8
  }
}
