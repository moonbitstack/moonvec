// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Elementwise square root; a negative input gives NaN.
pub fn sqrt(a : NDArray) -> NDArray raise Refused {
  math_unary(a, Sqrt)
}

///|
/// Elementwise cube root, defined for negative inputs too: `cbrt(-8)` is `-2`.
pub fn cbrt(a : NDArray) -> NDArray raise Refused {
  math_unary(a, Cbrt)
}

///|
/// `e` raised to each element.
pub fn exp(a : NDArray) -> NDArray raise Refused {
  math_unary(a, Exp)
}

///|
/// Two raised to each element.
pub fn exp2(a : NDArray) -> NDArray raise Refused {
  math_unary(a, Exp2)
}

///|
/// `exp(a) - 1`, accurate near zero.
pub fn expm1(a : NDArray) -> NDArray raise Refused {
  math_unary(a, Expm1)
}

///|
/// Natural logarithm; zero gives minus infinity and a negative input gives NaN.
pub fn log(a : NDArray) -> NDArray raise Refused {
  math_unary(a, Log)
}

///|
/// Base-two logarithm.
pub fn log2(a : NDArray) -> NDArray raise Refused {
  math_unary(a, Log2)
}

///|
/// Base-ten logarithm.
pub fn log10(a : NDArray) -> NDArray raise Refused {
  math_unary(a, Log10)
}

///|
/// `log(1 + a)`, accurate near zero.
pub fn log1p(a : NDArray) -> NDArray raise Refused {
  math_unary(a, Log1p)
}

///|
/// Sine of each element, in radians.
pub fn sin(a : NDArray) -> NDArray raise Refused {
  math_unary(a, Sin)
}

///|
/// Cosine of each element, in radians.
pub fn cos(a : NDArray) -> NDArray raise Refused {
  math_unary(a, Cos)
}

///|
/// Tangent of each element, in radians.
pub fn tan(a : NDArray) -> NDArray raise Refused {
  math_unary(a, Tan)
}

///|
/// Inverse sine of each element, in radians.
pub fn arcsin(a : NDArray) -> NDArray raise Refused {
  math_unary(a, ArcSin)
}

///|
/// Inverse cosine of each element, in radians.
pub fn arccos(a : NDArray) -> NDArray raise Refused {
  math_unary(a, ArcCos)
}

///|
/// Inverse tangent of each element, in radians.
pub fn arctan(a : NDArray) -> NDArray raise Refused {
  math_unary(a, ArcTan)
}

///|
/// Hyperbolic sine of each element.
pub fn sinh(a : NDArray) -> NDArray raise Refused {
  math_unary(a, Sinh)
}

///|
/// Hyperbolic cosine of each element.
pub fn cosh(a : NDArray) -> NDArray raise Refused {
  math_unary(a, Cosh)
}

///|
/// Hyperbolic tangent of each element.
pub fn tanh(a : NDArray) -> NDArray raise Refused {
  math_unary(a, Tanh)
}

///|
/// Inverse hyperbolic sine of each element.
pub fn arcsinh(a : NDArray) -> NDArray raise Refused {
  math_unary(a, ArcSinh)
}

///|
/// Inverse hyperbolic cosine of each element.
pub fn arccosh(a : NDArray) -> NDArray raise Refused {
  math_unary(a, ArcCosh)
}

///|
/// Inverse hyperbolic tangent of each element.
pub fn arctanh(a : NDArray) -> NDArray raise Refused {
  math_unary(a, ArcTanh)
}

///|
/// Rounds down.
pub fn floor(a : NDArray) -> NDArray raise Refused {
  math_unary(a, Floor)
}

///|
/// Rounds up.
pub fn ceil(a : NDArray) -> NDArray raise Refused {
  math_unary(a, Ceil)
}

///|
/// Drops the fractional part, towards zero.
pub fn trunc(a : NDArray) -> NDArray raise Refused {
  math_unary(a, Trunc)
}

///|
/// Rounds to the nearest integer with a tie going to even.
pub fn rint(a : NDArray) -> NDArray raise Refused {
  math_unary(a, Rint)
}

///|
/// Rounds to the nearest integer, a tie going away from zero.
pub fn round(a : NDArray) -> NDArray raise Refused {
  let out = alloc(a.shape(), a.dtype())
  let mut at = 0
  for_each_offset(a, fn(offset) raise Refused {
    out.buffer.write(
      at,
      Real(round_half_away(a.buffer.read(offset).to_double())),
    )
    at = at + 1
  })
  out
}

///|
/// Converts radians to degrees.
pub fn degrees(a : NDArray) -> NDArray raise Refused {
  math_unary(a, Degrees)
}

///|
/// Converts degrees to radians.
pub fn radians(a : NDArray) -> NDArray raise Refused {
  math_unary(a, Radians)
}

///|
fn round_half_away(value : Double) -> Double {
  if value >= 0.0 {
    (value + 0.5).floor()
  } else {
    (value - 0.5).ceil()
  }
}
