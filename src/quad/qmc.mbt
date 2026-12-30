// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Low-discrepancy Joe-Kuo Sobol direction numbers for dimensions 1..12 (32-bit).
let sobol_v_init : Array[Array[UInt32]] = [
  [],
  [1U],
  [1U, 3U],
  [1U, 3U, 1U],
  [1U, 1U, 1U],
  [1U, 1U, 3U, 3U],
  [1U, 3U, 5U, 13U],
  [1U, 1U, 5U, 5U, 17U],
  [1U, 1U, 5U, 5U, 5U],
  [1U, 1U, 7U, 11U, 19U],
  [1U, 1U, 5U, 1U, 1U],
  [1U, 1U, 1U, 3U, 11U],
]

///|
/// Primitive polynomial degrees and coefficients matching Joe & Kuo (2008).
let sobol_poly : Array[(Int32, UInt32)] = [
  (0, 0U),
  (1, 0U),
  (2, 1U),
  (3, 1U),
  (3, 2U),
  (4, 1U),
  (4, 4U),
  (5, 2U),
  (5, 4U),
  (5, 7U),
  (5, 11U),
  (5, 13U),
]

///|
/// Sobol quasi-random low-discrepancy sequence generator with optional Owen scrambling via
/// `@moonrand` for unbiased variance estimation.
pub struct Sobol {
  dim : Int32
  dirs : Array[Array[UInt32]]
  scramble : Array[UInt32]
  mut index : UInt32
  state : Array[UInt32]
}

///|
fn build_sobol_dirs(dim : Int32) -> Array[Array[UInt32]] {
  let dirs : Array[Array[UInt32]] = Array::makei(dim, fn(_) {
    Array::make(32, 0U)
  })
  // Dimension 0: standard Van der Corput base 2.
  for i in 0..<32 {
    dirs[0][i] = 1U << (31 - i)
  }
  for d in 1..<dim {
    let slot = if d < sobol_poly.length() { d } else { d % 11 + 1 }
    let (s, a) = sobol_poly[slot]
    let m_init = sobol_v_init[slot]
    let m = Array::make(32, 0U)
    for i in 0..<s {
      m[i] = m_init[i]
    }
    for i in s..<32 {
      let mut val = (m[i - s] << s) ^ m[i - s]
      for k in 1..<s {
        if ((a >> (s - 1 - k)) & 1U) != 0U {
          val = val ^ (m[i - k] << k)
        }
      }
      m[i] = val
    }
    for i in 0..<32 {
      dirs[d][i] = m[i] << (31 - i)
    }
  }
  dirs
}

///|
pub fn Sobol::new(dim~ : Int32, scramble_seed? : BytesView) -> Sobol {
  let d = if dim > 0 { dim } else { 1 }
  let dirs = build_sobol_dirs(d)
  let scramble = match scramble_seed {
    Some(seed) => {
      let rng = @moonrand.seeded(seed)
      Array::makei(d, fn(_) { @moonrand.getrandbits(rng, 32).to_uint() })
    }
    None => Array::make(d, 0U)
  }
  { dim: d, dirs, scramble, index: 0U, state: Array::make(d, 0U), }
}

///|
/// Generates the next Gray-code Sobol point in `[0, 1)^dim`.
pub fn Sobol::next(self : Sobol) -> Array[Double] {
  let scale = 1.0 / 4294967296.0
  let pt = Array::makei(self.dim, fn(d) {
    (self.state[d] ^ self.scramble[d]).to_double() * scale
  })
  // Find rightmost zero bit of current index for Gray-code transition.
  let mut c = 0
  let mut v = self.index
  while (v & 1U) != 0U && c < 31 {
    v = v >> 1
    c += 1
  }
  for d in 0..<self.dim {
    self.state[d] = self.state[d] ^ self.dirs[d][c]
  }
  self.index += 1U
  pt
}

///|
/// Generates `n` points from the Sobol sequence.
pub fn Sobol::sample(self : Sobol, n : Int32) -> Array[Array[Double]] {
  Array::makei(n, fn(_) { self.next() })
}

///|
/// First `dim` prime numbers used by `Halton`.
let small_primes : Array[Int32] = [
  2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71,
]

///|
/// Halton low-discrepancy sequence using coprime prime bases.
pub struct Halton {
  dim : Int32
  mut index : Int32
}

///|
pub fn Halton::new(dim~ : Int32) -> Halton {
  { dim: if dim > 0 { dim } else { 1 }, index: 1, }
}

///|
fn radical_inverse(n : Int32, base : Int32) -> Double {
  let mut f = 1.0
  let mut r = 0.0
  let mut i = n
  let b = base.to_double()
  while i > 0 {
    f = f / b
    r = r + f * (i % base).to_double()
    i = i / base
  }
  r
}

///|
pub fn Halton::next(self : Halton) -> Array[Double] {
  let n = self.index
  self.index += 1
  Array::makei(self.dim, fn(d) {
    let base = small_primes[d % small_primes.length()]
    radical_inverse(n, base)
  })
}

///|
pub fn Halton::sample(self : Halton, n : Int32) -> Array[Array[Double]] {
  Array::makei(n, fn(_) { self.next() })
}

///|
/// Stratified Latin Hypercube sampler over `[0, 1)^dim` with explicit `@moonrand` seed.
pub struct LatinHypercube {
  dim : Int32
  seed : BytesView
}

///|
pub fn LatinHypercube::new(
  dim~ : Int32,
  seed~ : BytesView = b"moonvec-lhs--v1\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"[:],
) -> LatinHypercube {
  { dim: if dim > 0 { dim } else { 1 }, seed, }
}

///|
pub fn LatinHypercube::sample(
  self : LatinHypercube,
  n : Int32,
  centered~ : Bool = false,
) -> Array[Array[Double]] {
  if n <= 0 {
    return []
  }
  let rng = @moonrand.seeded(self.seed)
  let pts : Array[Array[Double]] = Array::makei(n, fn(_) {
    Array::make(self.dim, 0.0)
  })
  let inv_n = 1.0 / n.to_double()
  for d in 0..<self.dim {
    let perm = @moonrand.permutation(rng, n)
    for i in 0..<n {
      let jitter = if centered { 0.5 } else { @moonrand.random(rng) }
      pts[i][d] = (perm[i].to_double() + jitter) * inv_n
    }
  }
  pts
}

///|
/// Estimates the L-infinity star discrepancy of a point set in `[0, 1)^dim`.
pub fn star_discrepancy(points : Array[Array[Double]]) -> Double {
  let n = points.length()
  if n == 0 {
    return 1.0
  }
  let dim = points[0].length()
  let mut max_disc = 0.0
  let inv_n = 1.0 / n.to_double()
  for p in points {
    let mut vol = 1.0
    for d in 0..<dim {
      vol = vol * p[d]
    }
    let mut count = 0
    for q in points {
      let mut inside = true
      for d in 0..<dim {
        if q[d] > p[d] {
          inside = false
          break
        }
      }
      if inside {
        count += 1
      }
    }
    let diff = (count.to_double() * inv_n - vol).abs()
    if diff > max_disc {
      max_disc = diff
    }
  }
  max_disc
}

///|
/// High-dimensional quasi-Monte Carlo integration of `f` over the unit hypercube `[0, 1)^dim`.
pub fn qmc_integrate(
  f : (ArrayView[Double]) -> Double,
  dim~ : Int32,
  n~ : Int32 = 1024,
  scramble_seed? : BytesView,
) -> Double {
  if n <= 0 {
    return 0.0
  }
  let sobol = Sobol::new(dim~, scramble_seed?)
  let mut sum = 0.0
  for _ in 0..<n {
    let pt = sobol.next()
    sum += f(pt[:])
  }
  sum / n.to_double()
}
