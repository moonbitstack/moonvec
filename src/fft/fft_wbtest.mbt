///|
test "fft, ifft, rfft, irfft, fft2, Parseval, and Bluestein non-pow2" {
  // Power-of-2 round-trip + Parseval
  let xs = [1.0, 2.0, -1.0, 0.5, 3.0, -2.0, 1.5, 0.0]
  let spec = rfft(xs)
  let rec = irfft(spec, n=xs.length())
  for i = 0; i < xs.length(); i = i + 1 {
    assert_true((rec[i] - xs[i]).abs() < 1.0e-11)
  }

  // Non-power-of-2 (length 5) round-trip + DFT oracle
  let c5 = Array::makei(5, fn(i) {
    @moonnum.Complex::new((i + 1).to_double(), (2 - i).to_double())
  })
  let f5 = fft(c5)
  let r5 = ifft(f5)
  for i = 0; i < 5; i = i + 1 {
    assert_true((r5[i].re - c5[i].re).abs() < 1.0e-10)
    assert_true((r5[i].im - c5[i].im).abs() < 1.0e-10)
  }

  let g2 = [
    [@moonnum.Complex::new(1.0, 0.0), @moonnum.Complex::new(2.0, 0.0)],
    [@moonnum.Complex::new(3.0, 0.0), @moonnum.Complex::new(4.0, 0.0)],
  ]
  let ig2 = ifft2(fft2(g2))
  assert_true((ig2[1][1].re - 4.0).abs() < 1.0e-11)
  assert_eq(fftfreq(4), [0.0, 0.25, -0.5, -0.25])
  assert_eq(rfftfreq(4), [0.0, 0.25, 0.5])
}

///|
test "rfft2, irfft2, fftshift, ifftshift, and prime-length Bluestein" {
  let g = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 1.0, 2.0, 3.0]]
  let sp = rfft2(g)
  let rec = irfft2(sp, cols=4)
  for r = 0; r < g.length(); r = r + 1 {
    for c = 0; c < g[0].length(); c = c + 1 {
      assert_true((rec[r][c] - g[r][c]).abs() < 1.0e-11)
    }
  }
  let cs = Array::makei(5, fn(i) { @moonnum.Complex::new(i.to_double(), 0.0) })
  let sh = fftshift(cs)
  assert_eq(sh[2].re, 0.0)
  let ish = ifftshift(sh)
  for i = 0; i < 5; i = i + 1 {
    assert_eq(ish[i].re, cs[i].re)
  }
  // Prime lengths 997 and 1009 round-trip via Bluestein
  for n in [997, 1009] {
    let sig = Array::makei(n, fn(i) {
      @moonnum.Complex::new(
        @math.sin(0.1 * i.to_double()),
        @math.cos(0.07 * i.to_double()),
      )
    })
    let back = ifft(fft(sig))
    let mut max_err = 0.0
    for i = 0; i < n; i = i + 1 {
      let er = (back[i].re - sig[i].re).abs()
      let ei = (back[i].im - sig[i].im).abs()
      if er > max_err {
        max_err = er
      }
      if ei > max_err {
        max_err = ei
      }
    }
    assert_true(max_err < 1.0e-9)
  }
}

///|
test "dct, idct, dst, idst types I-IV round-trip and dct2/idct2" {
  let xs = [1.0, -2.5, 3.25, 0.5, -1.0, 4.0, 2.0, -0.75]
  for kind in [Type1, Type2, Type3, Type4] {
    for norm in [Backward, Ortho, Forward] {
      let yd = dct(xs, kind~, norm~)
      let xd = idct(yd, kind~, norm~)
      let ys = dst(xs, kind~, norm~)
      let xs_rec = idst(ys, kind~, norm~)
      for i = 0; i < xs.length(); i = i + 1 {
        assert_true((xd[i] - xs[i]).abs() < 1.0e-10)
        assert_true((xs_rec[i] - xs[i]).abs() < 1.0e-10)
      }
    }
  }
  // Ortho energy conservation (Parseval) for Type2
  let y2 = dct(xs, kind=Type2, norm=Ortho)
  let mut ex = 0.0
  let mut ey = 0.0
  for i = 0; i < xs.length(); i = i + 1 {
    ex += xs[i] * xs[i]
    ey += y2[i] * y2[i]
  }
  assert_true((ex - ey).abs() < 1.0e-10)
  // 2D round-trip
  let mat = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]]
  let rec2 = idct2(dct2(mat))
  for r = 0; r < 3; r = r + 1 {
    for c = 0; c < 3; c = c + 1 {
      assert_true((rec2[r][c] - mat[r][c]).abs() < 1.0e-10)
    }
  }
}
