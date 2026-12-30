// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// The binary operations a backend has to provide.
priv enum BinaryOp {
  Add
  Subtract
  Multiply
  Divide
  FloorDivide
  Remainder
  Power
  Maximum
  Minimum
  ArcTangent2
  Hypotenuse
  BitAnd
  BitOr
  BitXor
  LeftShift
  RightShift
  Equal
  NotEqual
  Less
  LessEqual
  Greater
  GreaterEqual
  LogicalAnd
  LogicalOr
  LogicalXor
}

///|
/// The reductions a backend has to provide, as an associative pair of values.
priv enum ReduceOp {
  Sum
  Product
  Minimum
  Maximum
  Any
  All
}

///|
/// Applies a binary operation to two values already in `dtype`.
fn apply_binary(
  op : BinaryOp,
  dtype : DType,
  left : Number,
  right : Number,
) -> Number raise Refused {
  let left = left.cast(dtype)
  let right = right.cast(dtype)
  match (left, right) {
    (Signed(a), Signed(b)) => apply_binary_signed(op, a, b)
    (Unsigned(a), Unsigned(b)) => apply_binary_unsigned(op, a, b)
    (Real(a), Real(b)) => apply_binary_real(op, a, b)
    (Complex(a), Complex(b)) => apply_binary_complex(op, a, b)
    (Boolean(a), Boolean(b)) => apply_binary_bool(op, a, b)
    _ => apply_binary_real(op, left.to_double(), right.to_double())
  }
}

///|
fn apply_binary_signed(
  op : BinaryOp,
  a : Int64,
  b : Int64,
) -> Number raise Refused {
  match op {
    Add => Signed(a + b)
    Subtract => Signed(a - b)
    Multiply => Signed(a * b)
    Divide => Real(a.to_double() / b.to_double())
    FloorDivide => {
      if b == 0L {
        raise Domain(message="integer division by zero")
      }
      Signed(floor_div_int(a, b))
    }
    Remainder => {
      if b == 0L {
        raise Domain(message="integer remainder by zero")
      }
      Signed(floor_mod_int(a, b))
    }
    Power => Signed(int_power(a, b))
    Maximum => Signed(if a > b { a } else { b })
    Minimum => Signed(if a < b { a } else { b })
    ArcTangent2 => Real(@math.atan2(a.to_double(), b.to_double()))
    Hypotenuse => Real(@math.hypot(a.to_double(), b.to_double()))
    BitAnd => Signed(a & b)
    BitOr => Signed(a | b)
    BitXor => Signed(a ^ b)
    LeftShift => Signed(shift_left_int(a, b))
    RightShift => Signed(shift_right_int(a, b))
    Equal => Boolean(a == b)
    NotEqual => Boolean(a != b)
    Less => Boolean(a < b)
    LessEqual => Boolean(a <= b)
    Greater => Boolean(a > b)
    GreaterEqual => Boolean(a >= b)
    LogicalAnd => Boolean(a != 0L && b != 0L)
    LogicalOr => Boolean(a != 0L || b != 0L)
    LogicalXor => Boolean((a != 0L) != (b != 0L))
  }
}

///|
fn apply_binary_unsigned(
  op : BinaryOp,
  a : UInt64,
  b : UInt64,
) -> Number raise Refused {
  match op {
    Add => Unsigned(a + b)
    Subtract => Unsigned(a - b)
    Multiply => Unsigned(a * b)
    Divide => Real(a.to_double() / b.to_double())
    FloorDivide => {
      if b == 0UL {
        raise Domain(message="integer division by zero")
      }
      Unsigned(a / b)
    }
    Remainder => {
      if b == 0UL {
        raise Domain(message="integer remainder by zero")
      }
      Unsigned(a % b)
    }
    Power => Unsigned(uint_power(a, b))
    Maximum => Unsigned(if a > b { a } else { b })
    Minimum => Unsigned(if a < b { a } else { b })
    ArcTangent2 => Real(@math.atan2(a.to_double(), b.to_double()))
    Hypotenuse => Real(@math.hypot(a.to_double(), b.to_double()))
    BitAnd => Unsigned(a & b)
    BitOr => Unsigned(a | b)
    BitXor => Unsigned(a ^ b)
    LeftShift => Unsigned(shift_left_uint(a, b))
    RightShift => Unsigned(shift_right_uint(a, b))
    Equal => Boolean(a == b)
    NotEqual => Boolean(a != b)
    Less => Boolean(a < b)
    LessEqual => Boolean(a <= b)
    Greater => Boolean(a > b)
    GreaterEqual => Boolean(a >= b)
    LogicalAnd => Boolean(a != 0UL && b != 0UL)
    LogicalOr => Boolean(a != 0UL || b != 0UL)
    LogicalXor => Boolean((a != 0UL) != (b != 0UL))
  }
}

///|
fn apply_binary_real(
  op : BinaryOp,
  a : Double,
  b : Double,
) -> Number raise Refused {
  match op {
    Add => Real(a + b)
    Subtract => Real(a - b)
    Multiply => Real(a * b)
    Divide => Real(a / b)
    FloorDivide => Real((a / b).floor())
    Remainder => Real(float_mod(a, b))
    Power => Real(@math.pow(a, b))
    Maximum =>
      Real(
        if a.is_nan() || b.is_nan() {
          @double.not_a_number
        } else if a > b {
          a
        } else {
          b
        },
      )
    Minimum =>
      Real(
        if a.is_nan() || b.is_nan() {
          @double.not_a_number
        } else if a < b {
          a
        } else {
          b
        },
      )
    ArcTangent2 => Real(@math.atan2(a, b))
    Hypotenuse => Real(@math.hypot(a, b))
    BitAnd | BitOr | BitXor | LeftShift | RightShift =>
      raise Domain(message="bitwise operations need integer operands")
    Equal => Boolean(a == b)
    NotEqual => Boolean(a != b)
    Less => Boolean(a < b)
    LessEqual => Boolean(a <= b)
    Greater => Boolean(a > b)
    GreaterEqual => Boolean(a >= b)
    LogicalAnd => Boolean(a != 0.0 && b != 0.0)
    LogicalOr => Boolean(a != 0.0 || b != 0.0)
    LogicalXor => Boolean((a != 0.0) != (b != 0.0))
  }
}

///|
fn apply_binary_complex(
  op : BinaryOp,
  a : Complex,
  b : Complex,
) -> Number raise Refused {
  match op {
    Add => Complex(a + b)
    Subtract => Complex(a - b)
    Multiply => Complex(a * b)
    Divide => Complex(c_div(a, b))
    Power => Complex(c_pow(a, b))
    Equal => Boolean(a == b)
    NotEqual => Boolean(a != b)
    LogicalAnd => Boolean(c_is_nonzero(a) && c_is_nonzero(b))
    LogicalOr => Boolean(c_is_nonzero(a) || c_is_nonzero(b))
    LogicalXor => Boolean(c_is_nonzero(a) != c_is_nonzero(b))
    Maximum => Complex(if compare_complex(a, b) >= 0 { a } else { b })
    Minimum => Complex(if compare_complex(a, b) <= 0 { a } else { b })
    Less => Boolean(compare_complex(a, b) < 0)
    LessEqual => Boolean(compare_complex(a, b) <= 0)
    Greater => Boolean(compare_complex(a, b) > 0)
    GreaterEqual => Boolean(compare_complex(a, b) >= 0)
    _ => raise Domain(message="the operation has no complex form")
  }
}

///|
fn apply_binary_bool(op : BinaryOp, a : Bool, b : Bool) -> Number raise Refused {
  match op {
    Add | LogicalOr | Maximum | BitOr => Boolean(a || b)
    Multiply | LogicalAnd | Minimum | BitAnd => Boolean(a && b)
    LogicalXor => Boolean(a != b)
    Subtract =>
      raise Domain(message="subtracting booleans has no boolean answer")
    Divide => Real(if b { 1.0 } else { 0.0 })
    FloorDivide => {
      if !b {
        raise Domain(message="integer division by zero")
      }
      Boolean(a)
    }
    Remainder => {
      if !b {
        raise Domain(message="integer remainder by zero")
      }
      Boolean(false)
    }
    Power => Boolean(a || !b)
    BitXor => Boolean(a != b)
    LeftShift => Boolean(if b { false } else { a })
    RightShift => Boolean(a)
    Equal => Boolean(a == b)
    NotEqual => Boolean(a != b)
    Less => Boolean(!a && b)
    LessEqual => Boolean(!a || b)
    Greater => Boolean(a && !b)
    GreaterEqual => Boolean(a || !b)
    ArcTangent2 | Hypotenuse => Real(0.0)
  }
}

///|
/// Combines two values in a reduction.
fn apply_reduce(
  op : ReduceOp,
  dtype : DType,
  left : Number,
  right : Number,
) -> Number raise Refused {
  let left = left.cast(dtype)
  let right = right.cast(dtype)
  match op {
    Sum => apply_binary(Add, dtype, left, right)
    Product => apply_binary(Multiply, dtype, left, right)
    Minimum => apply_binary(Minimum, dtype, left, right)
    Maximum => apply_binary(Maximum, dtype, left, right)
    Any => Boolean(left.to_bool() || right.to_bool())
    All => Boolean(left.to_bool() && right.to_bool())
  }
}

///|
/// The identity value a reduction starts from.
fn reduce_identity(op : ReduceOp, dtype : DType) -> Number {
  match op {
    Sum => Number::cast(Signed(0L), dtype)
    Product => Number::cast(Signed(1L), dtype)
    Minimum =>
      match dtype {
        Bool => Boolean(true)
        I8 => Signed(127L)
        I16 => Signed(32767L)
        I32 => Signed(2147483647L)
        I64 => Signed(0x7FFFFFFFFFFFFFFFL)
        U8 => Unsigned(255UL)
        U16 => Unsigned(65535UL)
        U32 => Unsigned(4294967295UL)
        U64 => Unsigned(0xFFFFFFFFFFFFFFFFUL)
        F16
        | Bf16
        | F8E4M3
        | F8E5M2
        | F8E4M3Fnuz
        | Fp6E3M2
        | Fp6E2M3
        | Fp4E2M1
        | Ue8m0
        | F32
        | F64 => Real(@double.infinity)
        C64 | C128 => complex_number(@double.infinity, @double.infinity)
      }
    Maximum =>
      match dtype {
        Bool => Boolean(false)
        I8 => Signed(-128L)
        I16 => Signed(-32768L)
        I32 => Signed(-2147483648L)
        I64 => Signed(-0x7FFFFFFFFFFFFFFFL - 1L)
        U8 | U16 | U32 | U64 => Unsigned(0UL)
        F16
        | Bf16
        | F8E4M3
        | F8E5M2
        | F8E4M3Fnuz
        | Fp6E3M2
        | Fp6E2M3
        | Fp4E2M1
        | Ue8m0
        | F32
        | F64 => Real(@double.neg_infinity)
        C64 | C128 => complex_number(@double.neg_infinity, @double.neg_infinity)
      }
    Any => Boolean(false)
    All => Boolean(true)
  }
}
