// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// True when the sign bit is set, which `-0.0` and `-inf` also are; `x < 0.0` misses both.
fn is_negative(value : Double) -> Bool {
  value < 0.0 || (value == 0.0 && 1.0 / value < 0.0)
}

///|
fn c_is_nonzero(z : Complex) -> Bool {
  z.re != 0.0 || z.im != 0.0
}

///|
fn c_arg(z : Complex) -> Double {
  @math.atan2(z.im, z.re)
}

///|
fn c_exp(z : Complex) -> Complex {
  let r = @math.exp(z.re)
  Complex::new(r * @math.cos(z.im), r * @math.sin(z.im))
}

///|
fn c_log(z : Complex) -> Complex {
  Complex::new(@math.ln(z.abs()), c_arg(z))
}

///|
fn c_sqrt(z : Complex) -> Complex {
  if z.re == 0.0 && z.im == 0.0 {
    return Complex::new(0.0, 0.0)
  }
  let r = z.abs()
  if z.re >= 0.0 {
    let t = ((r + z.re) / 2.0).sqrt()
    Complex::new(t, z.im / (2.0 * t))
  } else {
    let t = ((r - z.re) / 2.0).sqrt()
    let im = if z.im < 0.0 { -t } else { t }
    Complex::new(z.im.abs() / (2.0 * t), im)
  }
}

///|
fn c_pow(z : Complex, exponent : Complex) -> Complex {
  if z.re == 0.0 && z.im == 0.0 {
    if exponent.re == 0.0 && exponent.im == 0.0 {
      return Complex::new(1.0, 0.0)
    }
    return Complex::new(0.0, 0.0)
  }
  c_exp(exponent * c_log(z))
}

///|
/// IEEE 754 / C99 division so zero divisor produces inf/NaN instead of raising.
fn c_div(a : Complex, b : Complex) -> Complex {
  if !c_is_nonzero(b) {
    return Complex::new(a.re / 0.0, a.im / 0.0)
  }
  if b.re.abs() >= b.im.abs() {
    let r = b.im / b.re
    let d = b.re + b.im * r
    Complex::new((a.re + a.im * r) / d, (a.im - a.re * r) / d)
  } else {
    let r = b.re / b.im
    let d = b.re * r + b.im
    Complex::new((a.re * r + a.im) / d, (a.im * r - a.re) / d)
  }
}

///|
fn c_sin(z : Complex) -> Complex {
  Complex::new(
    @math.sin(z.re) * @math.cosh(z.im),
    @math.cos(z.re) * @math.sinh(z.im),
  )
}

///|
fn c_cos(z : Complex) -> Complex {
  Complex::new(
    @math.cos(z.re) * @math.cosh(z.im),
    -@math.sin(z.re) * @math.sinh(z.im),
  )
}

///|
fn c_tan(z : Complex) -> Complex {
  c_div(c_sin(z), c_cos(z))
}

///|
fn c_sinh(z : Complex) -> Complex {
  Complex::new(
    @math.sinh(z.re) * @math.cos(z.im),
    @math.cosh(z.re) * @math.sin(z.im),
  )
}

///|
fn c_cosh(z : Complex) -> Complex {
  Complex::new(
    @math.cosh(z.re) * @math.cos(z.im),
    @math.sinh(z.re) * @math.sin(z.im),
  )
}

///|
fn c_tanh(z : Complex) -> Complex {
  c_div(c_sinh(z), c_cosh(z))
}

///|
fn c_to_repr_string(z : Complex) -> String {
  let sign = if is_negative(z.im) { "-" } else { "+" }
  "(" + format_real(z.re) + sign + format_real(z.im.abs()) + "j)"
}
