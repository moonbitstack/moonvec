// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "22 dtypes roundtrip and metadata" {
  let all_dt : Array[DType] = [
    Bool,
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    F16,
    Bf16,
    F8E4M3,
    F8E5M2,
    F8E4M3Fnuz,
    Fp6E3M2,
    Fp6E2M3,
    Fp4E2M1,
    Ue8m0,
    F32,
    F64,
    C64,
    C128,
  ]
  assert_eq(all_dt.length(), 22)
  for dt in all_dt {
    assert_eq(DType::parse(dt.name()), Some(dt))
    assert_true(dt.item_size() >= 1)
    assert_eq(promote(dt, F64), promote(F64, dt))
  }
  assert_eq(Fp4E2M1.bit_width(), 4)
  assert_eq(Fp6E3M2.bit_width(), 6)
  assert_true(Fp4E2M1.is_microscaling())
}

///|
test "vec config knob arbitration and error classification" {
  let cfg = VecConfig::resolve(use_simd=false, einsum_strategy=BranchAndBound)
  assert_eq(cfg.use_simd, false)
  assert_eq(cfg.einsum_strategy, BranchAndBound)
  let err : Refused = Domain(message="bad")
  assert_eq(@moonward.ErrorClassified::error_class(err), @moonward.Refused)
}

///|
test "where_ put_mask and fancy_take" {
  let cond = from_numbers(
    [Boolean(true), Boolean(false), Boolean(true)],
    [3],
    dtype=Bool,
  )
  let x = from_doubles([1.0, 2.0, 3.0], [3])
  let y = from_doubles([10.0, 20.0, 30.0], [3])
  let w = where_(cond, x, y)
  assert_eq(w.to_doubles(), [1.0, 20.0, 3.0])
  put_mask(x, cond, Real(99.0))
  assert_eq(x.to_doubles(), [99.0, 2.0, 99.0])
  let mat = from_doubles([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
  let picked = fancy_take(mat, [[0, 1], [2, 0]])
  assert_eq(picked.to_doubles(), [3.0, 4.0])
}

///|
test "einsum_path optimizes 4-tensor chain and matches matmul" {
  let a = from_doubles(
    Array::makei(4 * 8, fn(i) { (i + 1).to_double() * 0.1 }),
    [4, 8],
  )
  let b = from_doubles(
    Array::makei(8 * 6, fn(i) { (i + 1).to_double() * 0.05 }),
    [8, 6],
  )
  let c = from_doubles(
    Array::makei(6 * 5, fn(i) { (i + 1).to_double() * 0.07 }),
    [6, 5],
  )
  let d = from_doubles(
    Array::makei(5 * 3, fn(i) { (i + 1).to_double() * 0.09 }),
    [5, 3],
  )
  let p_g = einsum_path("ij,jk,kl,lm->im", [a, b, c, d], strategy=Greedy)
  let p_b = einsum_path(
    "ij,jk,kl,lm->im",
    [a, b, c, d],
    strategy=BranchAndBound,
  )
  assert_eq(p_g.steps.length(), 3)
  assert_true(p_b.flops <= p_g.flops)
  let res = einsum("ij,jk,kl,lm->im", [a, b, c, d], strategy=BranchAndBound)
  let want = matmul(matmul(matmul(a, b), c), d)
  let rv = res.to_doubles()
  let wv = want.to_doubles()
  assert_eq(rv.length(), wv.length())
  for i = 0; i < rv.length(); i = i + 1 {
    assert_true((rv[i] - wv[i]).abs() < 1.0e-10)
  }
}

///|
test "arrow zero-copy buffers roundtrip with validity bitmap" {
  let arr = from_doubles([1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5], [9])
  let mask = from_numbers(
    [
      Boolean(true),
      Boolean(false),
      Boolean(true),
      Boolean(true),
      Boolean(false),
      Boolean(true),
      Boolean(true),
      Boolean(true),
      Boolean(true),
    ],
    [9],
    dtype=Bool,
  )
  let layout = to_arrow_buffers(arr, valid_mask=mask)
  assert_eq(layout.len, 9)
  assert_eq(layout.null_count, 2)
  assert_eq(arrow_align_64(9 * 8), 128)
  let (out_arr, out_mask_opt) = from_arrow_buffers(
    layout.values,
    dtype=F64,
    len=9,
    validity=layout.validity.unwrap(),
  )
  assert_eq(out_arr.to_doubles(), arr.to_doubles())
  let om = out_mask_opt.unwrap()
  assert_eq(om.buffer.read(1).to_bool(), false)
  assert_eq(om.buffer.read(0).to_bool(), true)
}

///|
test "mx array roundtrip and matmul_mx matches dequantized matmul" {
  let w_vals = Array::makei(8 * 8, fn(i) { (i.to_double() - 32.0) * 0.25 })
  let w = from_doubles(w_vals, [8, 8], dtype=F32)
  let w_mx = MxArray::from_ndarray(w, format=MxFp8E4M3)
  assert_eq(w_mx.block_count(), 2)
  let w_deq = w_mx.to_ndarray()
  let a = from_doubles(
    Array::makei(4 * 8, fn(i) { (i + 1).to_double() * 0.5 }),
    [4, 8],
    dtype=F32,
  )
  let got = matmul_mx(a, w_mx).to_doubles()
  let want = matmul(a, w_deq).to_doubles()
  for i = 0; i < got.length(); i = i + 1 {
    assert_true((got[i] - want[i]).abs() < 1.0e-3)
  }
  let w_fp4 = MxArray::from_ndarray(w, format=MxFp4E2M1)
  assert_eq(w_fp4.block_count(), 2)
  assert_eq(w_fp4.to_ndarray().shape(), [8, 8])
  for fmt in [MxFp8E5M2, MxFp6E3M2, MxFp6E2M3, MxInt8] {
    let wf = MxArray::from_ndarray(w, format=fmt)
    assert_eq(wf.block_count(), 2)
    let wd = wf.to_ndarray()
    assert_eq(wd.shape(), [8, 8])
    let gf = matmul_mx(a, wf).to_doubles()
    let wf_ref = matmul(a, wd).to_doubles()
    for i = 0; i < gf.length(); i = i + 1 {
      assert_true(!gf[i].is_nan() && !gf[i].is_inf())
      assert_true((gf[i] - wf_ref[i]).abs() < 1.0e-3)
    }
  }
}

///|
test "f16 simd binary and unary match expected values" {
  let vals_a = Array::makei(13, fn(i) { (i + 1).to_double() * 0.5 })
  let vals_b = Array::makei(13, fn(i) { (i + 2).to_double() * 0.25 })
  let a = from_doubles(vals_a, [13], dtype=F16)
  let b = from_doubles(vals_b, [13], dtype=F16)
  let s = add(a, b).to_doubles()
  for i = 0; i < 13; i = i + 1 {
    assert_true((s[i] - (vals_a[i] + vals_b[i])).abs() < 1.0e-2)
  }
  let r = sqrt(a).to_doubles()
  for i = 0; i < 13; i = i + 1 {
    assert_true((r[i] - vals_a[i].sqrt()).abs() < 1.0e-2)
  }
}
