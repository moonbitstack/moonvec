// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "simd binary and scalar reference agree across lengths 1..17" {
  for dtype in [F64, F32, Bf16, F16, F8E4M3, F8E5M2] {
    for len in 1..<18 {
      let a = Buffer::new(dtype~, len~)
      let b = Buffer::new(dtype~, len~)
      let simd_out = Buffer::new(dtype~, len~)
      let scalar_out = Buffer::new(dtype~, len~)
      for i in 0..<len {
        a.write(i, Real((i + 1).to_double() * 1.5))
        b.write(i, Real((i + 2).to_double() * 0.5))
      }
      for op in [Add, Subtract, Multiply, Divide] {
        exec_binary(op, dtype, a, 0, 1, b, 0, 1, simd_out, 0, 1, len)
        exec_binary_scalar(op, dtype, a, 0, 1, b, 0, 1, scalar_out, 0, 1, len)
        for i in 0..<len {
          assert_eq(simd_out.read(i), scalar_out.read(i))
        }
      }
    }
  }
}

///|
test "simd unary and reduce agree with scalar reference" {
  for dtype in [F64, F32, Bf16, F16, F8E4M3, F8E5M2] {
    for len in 1..<18 {
      let a = Buffer::new(dtype~, len~)
      let simd_out = Buffer::new(dtype~, len~)
      let scalar_out = Buffer::new(dtype~, len~)
      for i in 0..<len {
        a.write(i, Real((i + 1).to_double()))
      }
      for op in [Negate, Absolute, Sqrt] {
        exec_unary(op, dtype, a, 0, 1, simd_out, 0, 1, len)
        exec_unary_scalar(op, dtype, a, 0, 1, scalar_out, 0, 1, len)
        for i in 0..<len {
          assert_eq(simd_out.read(i), scalar_out.read(i))
        }
      }
      if dtype == F64 || dtype == F32 {
        let r_simd = exec_reduce(Sum, dtype, a, 0, 1, len, Real(0.0)).to_double()
        let r_scalar = exec_reduce_scalar(Sum, dtype, a, 0, 1, len, Real(0.0)).to_double()
        assert_true((r_simd - r_scalar).abs() < 1.0e-12)
      }
    }
  }
}

///|
test "simd i64 sum reduction agrees with scalar reference" {
  for len in 1..<18 {
    let a = Buffer::new(dtype=I64, len~)
    for i in 0..<len {
      let sign = if i % 2 == 0 { 1L } else { -1L }
      a.write(i, Signed(sign * (i.to_int64() + 1L) * 1000L))
    }
    let r_simd = exec_reduce(Sum, I64, a, 0, 1, len, Signed(7L)).to_int64()
    let r_scalar = exec_reduce_scalar(Sum, I64, a, 0, 1, len, Signed(7L)).to_int64()
    assert_eq(r_simd, r_scalar)
  }
}
