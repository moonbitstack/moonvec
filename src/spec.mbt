// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// The real part; a real array is returned as it is.
pub fn real(a : NDArray) -> NDArray raise Refused {
  match a.dtype() {
    C64 => complex_part(a, F32, false)
    C128 => complex_part(a, F64, false)
    _ => a.copy()
  }
}

///|
/// The imaginary part; a real array gives zeros.
pub fn imag(a : NDArray) -> NDArray raise Refused {
  match a.dtype() {
    C64 => complex_part(a, F32, true)
    C128 => complex_part(a, F64, true)
    _ => zeros(a.shape(), dtype=a.dtype())
  }
}

///|
/// The angle of each complex value in radians; a real array is `0` where positive and `pi` where
/// negative.
pub fn angle(a : NDArray) -> NDArray raise Refused {
  let out_dtype = if a.dtype() == C64 || a.dtype() == F32 { F32 } else { F64 }
  let out = alloc(a.shape(), out_dtype)
  let mut at = 0
  for_each_offset(a, fn(offset) raise Refused {
    let value = a.buffer.read(offset)
    let radians = if a.dtype().is_complex() {
      c_arg(value.to_complex())
    } else if value.to_double() < 0.0 {
      3.141592653589793
    } else {
      0.0
    }
    out.buffer.write(at, Real(radians))
    at = at + 1
  })
  out
}

///|
/// Elementwise conjugate; a real array is returned as it is.
pub fn conj(a : NDArray) -> NDArray raise Refused {
  unary_map(a, a.dtype(), a.dtype(), Conjugate)
}

///|
fn complex_part(
  a : NDArray,
  out_dtype : DType,
  imag_part : Bool,
) -> NDArray raise Refused {
  let out = alloc(a.shape(), out_dtype)
  let mut at = 0
  for_each_offset(a, fn(offset) raise Refused {
    let c = a.buffer.read(offset).to_complex()
    let value = if imag_part { c.im } else { c.re }
    out.buffer.write(at, Real(value))
    at = at + 1
  })
  out
}

///|
fn map_real(a : NDArray, f : (Double) -> Double) -> NDArray raise Refused {
  let dtype = math_dtype(a.dtype())
  if dtype.is_complex() {
    raise Domain(message="this function is not defined on complex numbers")
  }
  let out = alloc(a.shape(), dtype)
  let mut at = 0
  for_each_offset(a, fn(offset) raise Refused {
    out.buffer.write(at, Real(f(a.buffer.read(offset).to_double())))
    at = at + 1
  })
  out
}

///|
/// The gamma function, from the special-function library.
pub fn gamma(a : NDArray) -> NDArray raise Refused {
  map_real(a, fn(x) {
    if x.is_nan() || x == @double.infinity {
      x
    } else {
      @special.gamma(x)
    }
  })
}

///|
/// The natural logarithm of the absolute value of gamma.
pub fn lgamma(a : NDArray) -> NDArray raise Refused {
  map_real(a, fn(x) {
    if x.is_nan() || x == @double.infinity {
      x
    } else {
      @special.lgamma(x)
    }
  })
}

///|
/// The logarithmic derivative of gamma.
pub fn digamma(a : NDArray) -> NDArray raise Refused {
  map_real(a, @special.digamma)
}

///|
/// The error function.
pub fn erf(a : NDArray) -> NDArray raise Refused {
  map_real(a, fn(x) {
    if x.is_nan() {
      x
    } else if x == @double.infinity {
      1.0
    } else if x == @double.neg_infinity {
      -1.0
    } else {
      @special.erf(x)
    }
  })
}

///|
/// The complementary error function, `1 - erf(x)`.
pub fn erfc(a : NDArray) -> NDArray raise Refused {
  map_real(a, fn(x) {
    if x == @double.infinity {
      0.0
    } else if x == @double.neg_infinity {
      2.0
    } else {
      @special.erfc(x)
    }
  })
}

///|
/// The inverse of the error function.
pub fn erfinv(a : NDArray) -> NDArray raise Refused {
  map_real(a, @special.erfinv)
}

///|
/// The inverse of the complementary error function.
pub fn erfcinv(a : NDArray) -> NDArray raise Refused {
  map_real(a, @special.erfcinv)
}

///|
/// The beta function, elementwise over two broadcast operands.
pub fn beta(a : NDArray, b : NDArray) -> NDArray raise Refused {
  let dtype = math_dtype(promote(a.dtype(), b.dtype()))
  if dtype.is_complex() {
    raise Domain(message="beta is not defined on complex numbers")
  }
  let shape = broadcast_shape(a.shape(), b.shape())
  let out = alloc(shape, dtype)
  let plan = plan_loop(
    shape,
    [
      contiguous_strides(shape),
      broadcast_strides(a.shape(), a.strides(), shape),
      broadcast_strides(b.shape(), b.strides(), shape),
    ],
    [0, a.offset(), b.offset()],
  )
  plan.run(fn(bases, len) raise Refused {
    for i in 0..<len {
      let left = a.buffer.read(bases[1] + i * plan.run_strides[1]).to_double()
      let right = b.buffer.read(bases[2] + i * plan.run_strides[2]).to_double()
      out.buffer.write(
        bases[0] + i * plan.run_strides[0],
        Real(@special.beta(left, right)),
      )
    }
  })
  out
}

///|
/// The Riemann zeta function.
pub fn zeta(a : NDArray) -> NDArray raise Refused {
  map_real(a, @special.zeta)
}

///|
/// The Bessel function of the first kind of order `order`.
pub fn bessel_j(order~ : Double, a : NDArray) -> NDArray raise Refused {
  map_real(a, fn(x) { @special.bessel_j(order, x) })
}

///|
/// The Bessel function of the second kind of order `order`.
pub fn bessel_y(order~ : Double, a : NDArray) -> NDArray raise Refused {
  map_real(a, fn(x) { @special.bessel_y(order, x) })
}

///|
/// The modified Bessel function of the first kind of order `order`.
pub fn bessel_i(order~ : Double, a : NDArray) -> NDArray raise Refused {
  map_real(a, fn(x) { @special.bessel_i(order, x) })
}

///|
/// The modified Bessel function of the second kind of order `order`.
pub fn bessel_k(order~ : Double, a : NDArray) -> NDArray raise Refused {
  map_real(a, fn(x) { @special.bessel_k(order, x) })
}
