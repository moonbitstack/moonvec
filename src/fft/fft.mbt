// 1D/2D complex & real FFT (radix-2 Cooley-Tukey + Bluestein arbitrary length).

///|
fn next_pow2(n : Int32) -> Int32 {
  let mut p = 1
  while p < n {
    p = p << 1
  }
  p
}

///|
fn bit_reverse_permute(buf : Array[@moonnum.Complex]) -> Unit {
  let n = buf.length()
  let mut j = 0
  for i = 1; i < n; i = i + 1 {
    let mut bit = n >> 1
    while (j & bit) != 0 {
      j = j ^ bit
      bit = bit >> 1
    }
    j = j ^ bit
    if i < j {
      let tmp = buf[i]
      buf[i] = buf[j]
      buf[j] = tmp
    }
  }
}

///|
fn fft_radix2_inplace(buf : Array[@moonnum.Complex], inverse : Bool) -> Unit {
  let n = buf.length()
  if n <= 1 {
    return
  }
  bit_reverse_permute(buf)
  let sign = if inverse { 1.0 } else { -1.0 }
  let two_pi = 6.283185307179586
  let mut len = 2
  while len <= n {
    let half = len >> 1
    let ang = sign * two_pi / len.to_double()
    let wlen = @moonnum.Complex::new(@math.cos(ang), @math.sin(ang))
    let mut i = 0
    while i < n {
      let mut w = @moonnum.Complex::new(1.0, 0.0)
      for j = 0; j < half; j = j + 1 {
        let u = buf[i + j]
        let v = buf[i + j + half] * w
        buf[i + j] = u + v
        buf[i + j + half] = u - v
        w = w * wlen
      }
      i += len
    }
    len = len << 1
  }
  if inverse {
    let inv_n = 1.0 / n.to_double()
    for i = 0; i < n; i = i + 1 {
      buf[i] = @moonnum.Complex::new(buf[i].re * inv_n, buf[i].im * inv_n)
    }
  }
}

///|
fn fft_core(
  xs : Array[@moonnum.Complex],
  inverse : Bool,
) -> Array[@moonnum.Complex] {
  let n = xs.length()
  if n <= 1 {
    return xs.copy()
  }
  if (n & (n - 1)) == 0 {
    let out = xs.copy()
    fft_radix2_inplace(out, inverse)
    return out
  }
  // Bluestein's algorithm for arbitrary lengths.
  let m = next_pow2(2 * n - 1)
  let sign = if inverse { 1.0 } else { -1.0 }
  let pi = 3.141592653589793
  let chirp : Array[@moonnum.Complex] = Array::makei(n, fn(k) {
    let theta = sign * pi * (k * k % (2 * n)).to_double() / n.to_double()
    @moonnum.Complex::new(@math.cos(theta), @math.sin(theta))
  })
  let a = Array::make(m, @moonnum.Complex::new(0.0, 0.0))
  let b = Array::make(m, @moonnum.Complex::new(0.0, 0.0))
  for k = 0; k < n; k = k + 1 {
    a[k] = xs[k] * chirp[k]
    let inv_c = chirp[k].conjugate()
    b[k] = inv_c
    if k > 0 {
      b[m - k] = inv_c
    }
  }
  fft_radix2_inplace(a, false)
  fft_radix2_inplace(b, false)
  for k = 0; k < m; k = k + 1 {
    a[k] = a[k] * b[k]
  }
  fft_radix2_inplace(a, true)
  let scale = if inverse { 1.0 / n.to_double() } else { 1.0 }
  Array::makei(n, fn(k) {
    let c = a[k] * chirp[k]
    @moonnum.Complex::new(c.re * scale, c.im * scale)
  })
}

///|
/// 1D complex Discrete Fourier Transform.
pub fn fft(xs : Array[@moonnum.Complex]) -> Array[@moonnum.Complex] {
  fft_core(xs, false)
}

///|
/// 1D inverse complex Discrete Fourier Transform.
pub fn ifft(xs : Array[@moonnum.Complex]) -> Array[@moonnum.Complex] {
  fft_core(xs, true)
}

///|
/// 1D real-input FFT returning the `n / 2 + 1` non-negative frequencies.
pub fn rfft(xs : Array[Double]) -> Array[@moonnum.Complex] {
  let n = xs.length()
  if n == 0 {
    return []
  }
  let cs = Array::makei(n, fn(i) { @moonnum.Complex::new(xs[i], 0.0) })
  let full = fft(cs)
  let out : Array[@moonnum.Complex] = []
  let half = n / 2 + 1
  for i = 0; i < half; i = i + 1 {
    out.push(full[i])
  }
  out
}

///|
/// Inverse of `rfft` reconstructing a real sequence of length `n`.
pub fn irfft(spec : Array[@moonnum.Complex], n~ : Int32 = 0) -> Array[Double] {
  if spec.length() == 0 {
    return []
  }
  let len = if n > 0 { n } else { (spec.length() - 1) * 2 }
  let full = Array::make(len, @moonnum.Complex::new(0.0, 0.0))
  for i = 0; i < spec.length() && i < len; i = i + 1 {
    full[i] = spec[i]
  }
  for i = 1; i < len - i; i = i + 1 {
    if i < spec.length() {
      full[len - i] = spec[i].conjugate()
    }
  }
  let res = ifft(full)
  Array::makei(len, fn(i) { res[i].re })
}

///|
/// 2D complex FFT over a row-major `rows x cols` matrix.
pub fn fft2(
  grid : Array[Array[@moonnum.Complex]],
) -> Array[Array[@moonnum.Complex]] {
  let r = grid.length()
  if r == 0 {
    return []
  }
  let c = grid[0].length()
  let row_done = Array::makei(r, fn(i) { fft(grid[i]) })
  let out = Array::makei(r, fn(_) {
    Array::make(c, @moonnum.Complex::new(0.0, 0.0))
  })
  for j = 0; j < c; j = j + 1 {
    let col = Array::makei(r, fn(i) { row_done[i][j] })
    let tcol = fft(col)
    for i = 0; i < r; i = i + 1 {
      out[i][j] = tcol[i]
    }
  }
  out
}

///|
/// 2D inverse complex FFT.
pub fn ifft2(
  grid : Array[Array[@moonnum.Complex]],
) -> Array[Array[@moonnum.Complex]] {
  let r = grid.length()
  if r == 0 {
    return []
  }
  let c = grid[0].length()
  let row_done = Array::makei(r, fn(i) { ifft(grid[i]) })
  let out = Array::makei(r, fn(_) {
    Array::make(c, @moonnum.Complex::new(0.0, 0.0))
  })
  for j = 0; j < c; j = j + 1 {
    let col = Array::makei(r, fn(i) { row_done[i][j] })
    let tcol = ifft(col)
    for i = 0; i < r; i = i + 1 {
      out[i][j] = tcol[i]
    }
  }
  out
}

///|
/// Sample frequencies for an `n`-point DFT with sample spacing `d`.
pub fn fftfreq(n : Int32, d~ : Double = 1.0) -> Array[Double] {
  if n <= 0 {
    return []
  }
  let val = 1.0 / (n.to_double() * d)
  let mid = (n - 1) / 2 + 1
  Array::makei(n, fn(i) {
    let k = if i < mid { i } else { i - n }
    k.to_double() * val
  })
}

///|
/// Non-negative sample frequencies for `rfft` of length `n`.
pub fn rfftfreq(n : Int32, d~ : Double = 1.0) -> Array[Double] {
  if n <= 0 {
    return []
  }
  let val = 1.0 / (n.to_double() * d)
  Array::makei(n / 2 + 1, fn(i) { i.to_double() * val })
}

///|
/// 2D real-input FFT returning `rows x (cols / 2 + 1)` non-negative horizontal frequencies.
pub fn rfft2(grid : Array[Array[Double]]) -> Array[Array[@moonnum.Complex]] {
  let r = grid.length()
  if r == 0 {
    return []
  }
  let c = grid[0].length()
  let half = c / 2 + 1
  let row_done = Array::makei(r, fn(i) { rfft(grid[i]) })
  let out = Array::makei(r, fn(_) {
    Array::make(half, @moonnum.Complex::new(0.0, 0.0))
  })
  for j = 0; j < half; j = j + 1 {
    let col = Array::makei(r, fn(i) { row_done[i][j] })
    let tcol = fft(col)
    for i = 0; i < r; i = i + 1 {
      out[i][j] = tcol[i]
    }
  }
  out
}

///|
/// Inverse of `rfft2` reconstructing a real `rows x cols` matrix.
pub fn irfft2(
  spec : Array[Array[@moonnum.Complex]],
  cols~ : Int32 = 0,
) -> Array[Array[Double]] {
  let r = spec.length()
  if r == 0 {
    return []
  }
  let half = spec[0].length()
  let c = if cols > 0 { cols } else { (half - 1) * 2 }
  let col_done = Array::makei(r, fn(_) {
    Array::make(half, @moonnum.Complex::new(0.0, 0.0))
  })
  for j = 0; j < half; j = j + 1 {
    let col = Array::makei(r, fn(i) { spec[i][j] })
    let tcol = ifft(col)
    for i = 0; i < r; i = i + 1 {
      col_done[i][j] = tcol[i]
    }
  }
  Array::makei(r, fn(i) { irfft(col_done[i], n=c) })
}

///|
/// Shifts the zero-frequency component to the center of the spectrum.
pub fn fftshift(xs : Array[@moonnum.Complex]) -> Array[@moonnum.Complex] {
  let n = xs.length()
  if n <= 1 {
    return xs.copy()
  }
  let split = (n + 1) / 2
  Array::makei(n, fn(i) { xs[(i + split) % n] })
}

///|
/// Inverse of `fftshift`.
pub fn ifftshift(xs : Array[@moonnum.Complex]) -> Array[@moonnum.Complex] {
  let n = xs.length()
  if n <= 1 {
    return xs.copy()
  }
  let split = n / 2
  Array::makei(n, fn(i) { xs[(i + split) % n] })
}
