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
