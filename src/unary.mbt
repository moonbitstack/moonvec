// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// The unary operations a backend has to provide.
priv enum UnaryOp {
  Negate
  Absolute
  Square
  Reciprocal
  Sign
  Sqrt
  Cbrt
  Exp
  Exp2
  Expm1
  Log
  Log2
  Log10
  Log1p
  Sin
  Cos
  Tan
  ArcSin
  ArcCos
  ArcTan
  Sinh
  Cosh
  Tanh
  ArcSinh
  ArcCosh
  ArcTanh
  Floor
  Ceil
  Trunc
  Rint
  Degrees
  Radians
  LogicalNot
  Conjugate
}

///|
/// Applies a unary operation to a value already cast to `dtype`.
fn apply_unary(
  op : UnaryOp,
  dtype : DType,
  value : Number,
) -> Number raise Refused {
  let value = value.cast(dtype)
  match value {
    Signed(a) => apply_unary_signed(op, a)
    Unsigned(a) => apply_unary_unsigned(op, a)
    Real(a) => apply_unary_real(op, a)
    Complex(a) => apply_unary_complex(op, a)
    Boolean(a) => apply_unary_bool(op, a)
  }
}

///|
fn apply_unary_signed(op : UnaryOp, a : Int64) -> Number {
  match op {
    Negate => Signed(-a)
    Absolute => Signed(if a < 0L { -a } else { a })
    Square => Signed(a * a)
    Sign => Signed(if a > 0L { 1L } else if a < 0L { -1L } else { 0L })
    LogicalNot => Boolean(a == 0L)
    Reciprocal => Real(1.0 / a.to_double())
    _ => apply_unary_real(op, a.to_double())
  }
}

///|
fn apply_unary_unsigned(op : UnaryOp, a : UInt64) -> Number {
  match op {
    Absolute => Unsigned(a)
    Square => Unsigned(a * a)
    Sign => Unsigned(if a > 0UL { 1UL } else { 0UL })
    LogicalNot => Boolean(a == 0UL)
    Reciprocal => Real(1.0 / a.to_double())
    _ => apply_unary_real(op, a.to_double())
  }
}

///|
fn apply_unary_real(op : UnaryOp, a : Double) -> Number {
  match op {
    Negate => Real(-a)
    Absolute => Real(a.abs())
    Square => Real(a * a)
    Reciprocal => Real(1.0 / a)
    Sign =>
      Real(
        if a.is_nan() {
          @double.not_a_number
        } else if a > 0.0 {
          1.0
        } else if a < 0.0 {
          -1.0
        } else {
          0.0
        },
      )
    Sqrt => Real(a.sqrt())
    Cbrt => Real(@math.cbrt(a))
    Exp => Real(@math.exp(a))
    Exp2 => Real(@math.pow(2.0, a))
    Expm1 => Real(@math.expm1(a))
    Log => Real(@math.ln(a))
    Log2 => Real(@math.log2(a))
    Log10 => Real(@math.log10(a))
    Log1p => Real(@math.ln_1p(a))
    Sin => Real(@math.sin(a))
    Cos => Real(@math.cos(a))
    Tan => Real(@math.tan(a))
    ArcSin => Real(@math.asin(a))
    ArcCos => Real(@math.acos(a))
    ArcTan => Real(@math.atan(a))
    Sinh => Real(@math.sinh(a))
    Cosh => Real(@math.cosh(a))
    Tanh => Real(@math.tanh(a))
    ArcSinh => Real(@math.asinh(a))
    ArcCosh => Real(@math.acosh(a))
    ArcTanh => Real(@math.atanh(a))
    Floor => Real(a.floor())
    Ceil => Real(a.ceil())
    Trunc => Real(a.trunc())
    Rint => Real(round_half_even(a))
    Degrees => Real(a * 57.29577951308232)
    Radians => Real(a * 0.017453292519943295)
    LogicalNot => Boolean(a == 0.0)
    Conjugate => Real(a)
  }
}

///|
fn apply_unary_complex(op : UnaryOp, a : Complex) -> Number raise Refused {
  match op {
    Negate => Complex(-a)
    Absolute => Real(a.abs())
    Square => Complex(a * a)
    Reciprocal => complex_number(1.0 / a.re, 0.0)
    Sqrt => Complex(c_sqrt(a))
    Exp => Complex(c_exp(a))
    Log => Complex(c_log(a))
    Sin => Complex(c_sin(a))
    Cos => Complex(c_cos(a))
    Tan => Complex(c_tan(a))
    Sinh => Complex(c_sinh(a))
    Cosh => Complex(c_cosh(a))
    Tanh => Complex(c_tanh(a))
    Conjugate => Complex(a.conjugate())
    LogicalNot => Boolean(!c_is_nonzero(a))
    Sign => Complex(c_div(a, Complex::new(a.abs(), 0.0)))
    _ => raise Domain(message="the operation needs a real operand")
  }
}

///|
fn apply_unary_bool(op : UnaryOp, a : Bool) -> Number {
  match op {
    LogicalNot => Boolean(!a)
    Negate => Signed(if a { -1L } else { 0L })
    Absolute | Conjugate => Boolean(a)
    _ => apply_unary_real(op, if a { 1.0 } else { 0.0 })
  }
}

///|
/// Orders two complex values by real part, then by imaginary part.
fn compare_complex(a : Complex, b : Complex) -> Int32 {
  let by_real = compare_real(a.re, b.re)
  if by_real != 0 {
    by_real
  } else {
    compare_real(a.im, b.im)
  }
}

///|
/// Division rounded towards negative infinity, which is what `//` means for integers.
fn floor_div_int(a : Int64, b : Int64) -> Int64 {
  let quotient = a / b
  if a % b != 0L && (a < 0L) != (b < 0L) {
    quotient - 1L
  } else {
    quotient
  }
}

///|
/// The remainder that pairs with `floor_div_int`: it carries the sign of the divisor.
fn floor_mod_int(a : Int64, b : Int64) -> Int64 {
  let rest = a % b
  if rest != 0L && (rest < 0L) != (b < 0L) {
    rest + b
  } else {
    rest
  }
}

///|
/// The remainder with the sign of the divisor.
fn float_mod(a : Double, b : Double) -> Double {
  if b == 0.0 || a.is_nan() || b.is_nan() || a.is_inf() {
    @double.not_a_number
  } else {
    let rest = a - (a / b).floor() * b
    if rest == 0.0 {
      0.0 * b
    } else {
      rest
    }
  }
}

///|
fn int_power(base : Int64, exponent : Int64) -> Int64 raise Refused {
  if exponent < 0L {
    raise Domain(
      message="an integer power with a negative exponent has no integer result",
    )
  }
  let mut result = 1L
  let mut factor = base
  let mut left = exponent
  while left > 0L {
    if (left & 1L) == 1L {
      result = result * factor
    }
    factor = factor * factor
    left = left >> 1
  }
  result
}

///|
fn uint_power(base : UInt64, exponent : UInt64) -> UInt64 {
  let mut result = 1UL
  let mut factor = base
  let mut left = exponent
  while left > 0UL {
    if (left & 1UL) == 1UL {
      result = result * factor
    }
    factor = factor * factor
    left = left >> 1
  }
  result
}

///|
fn shift_left_int(value : Int64, count : Int64) -> Int64 raise Refused {
  if count < 0L {
    raise Domain(message="a shift count cannot be negative")
  } else if count >= 64L {
    0L
  } else {
    value << count.to_int()
  }
}

///|
fn shift_right_int(value : Int64, count : Int64) -> Int64 raise Refused {
  if count < 0L {
    raise Domain(message="a shift count cannot be negative")
  } else if count >= 64L {
    if value < 0L {
      -1L
    } else {
      0L
    }
  } else {
    value >> count.to_int()
  }
}

///|
fn shift_left_uint(value : UInt64, count : UInt64) -> UInt64 {
  if count >= 64UL {
    0UL
  } else {
    value << count.to_int()
  }
}

///|
fn shift_right_uint(value : UInt64, count : UInt64) -> UInt64 {
  if count >= 64UL {
    0UL
  } else {
    value >> count.to_int()
  }
}

///|
/// Rounds to the nearest integer, with a tie going to the even one.
fn round_half_even(value : Double) -> Double {
  if value.is_nan() || value.is_inf() {
    return value
  }
  let floor = value.floor()
  let rest = value - floor
  if rest < 0.5 {
    floor
  } else if rest > 0.5 {
    floor + 1.0
  } else if (floor / 2.0).floor() * 2.0 == floor {
    floor
  } else {
    floor + 1.0
  }
}
