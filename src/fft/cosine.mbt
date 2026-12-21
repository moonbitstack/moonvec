// Discrete Cosine Transforms (DCT I-IV) and Discrete Sine Transforms (DST I-IV)
// following scipy.fft normalization conventions (`Backward`, `Ortho`, `Forward`).

///|
/// Type of Discrete Cosine or Sine Transform.
#derive(Eq)
pub(all) enum DctKind {
  Type1
  Type2
  Type3
  Type4
}

///|
/// Normalization convention matching `scipy.fft`.
#derive(Eq)
pub(all) enum DctNorm {
  Backward
  Ortho
  Forward
}

///|
let pi : Double = 3.141592653589793

///|
fn forward_scale(n : Int32, kind : DctKind, norm : DctNorm) -> Double {
  let nf = n.to_double()
  match kind {
    Type1 => {
      let denom = 2.0 * (nf - 1.0)
      match norm {
        Backward => 1.0
        Forward => 1.0 / denom
        Ortho => 1.0 / denom.sqrt()
      }
    }
    _ => {
      let denom = 2.0 * nf
      match norm {
        Backward => 1.0
        Forward => 1.0 / denom
        Ortho => 1.0 / denom.sqrt()
      }
    }
  }
}

///|
fn inverse_kind(kind : DctKind) -> DctKind {
  match kind {
    Type1 => Type1
    Type2 => Type3
    Type3 => Type2
    Type4 => Type4
  }
}

///|
fn inverse_norm(norm : DctNorm) -> DctNorm {
  match norm {
    Backward => Forward
    Forward => Backward
    Ortho => Ortho
  }
}

///|
/// 1D Discrete Cosine Transform (Types I-IV).
pub fn dct(
  xs : Array[Double],
  kind~ : DctKind = Type2,
  norm~ : DctNorm = Backward,
) -> Array[Double] {
  let n = xs.length()
  if n == 0 {
    return []
  }
  if n == 1 {
    return match (kind, norm) {
      (Type1, _) => xs.copy()
      (_, Backward) => [2.0 * xs[0]]
      (_, Ortho) => [xs[0]]
      (_, Forward) => [xs[0]]
    }
  }
  let nf = n.to_double()
  let out = Array::make(n, 0.0)
  match kind {
    Type1 => {
      let m = n - 1
      let mf = m.to_double()
      let ortho = norm == Ortho
      for k = 0; k < n; k = k + 1 {
        let mut s = 0.0
        for j = 0; j < n; j = j + 1 {
          let is_edge = j == 0 || j == m
          let w = if is_edge {
            if ortho {
              2.0.sqrt()
            } else {
              1.0
            }
          } else {
            2.0
          }
          s += w * xs[j] * @math.cos(pi * (j * k).to_double() / mf)
        }
        let scale = match norm {
          Backward => 1.0
          Forward => 1.0 / (2.0 * mf)
          Ortho => {
            let ck = if k == 0 || k == m { 1.0 / 2.0.sqrt() } else { 1.0 }
            ck / (2.0 * mf).sqrt()
          }
        }
        out[k] = s * scale
      }
    }
    Type2 => {
      let s_fac = forward_scale(n, Type2, norm)
      for k = 0; k < n; k = k + 1 {
        let mut s = 0.0
        for j = 0; j < n; j = j + 1 {
          s += xs[j] *
            @math.cos(
              pi * k.to_double() * (2.0 * j.to_double() + 1.0) / (2.0 * nf),
            )
        }
        let ortho_k = if norm == Ortho && k == 0 {
          1.0 / 2.0.sqrt()
        } else {
          1.0
        }
        out[k] = 2.0 * s * s_fac * ortho_k
      }
    }
    Type3 => {
      let s_fac = forward_scale(n, Type3, norm)
      for k = 0; k < n; k = k + 1 {
        let x0 = if norm == Ortho { xs[0] * 2.0.sqrt() } else { xs[0] }
        let mut s = x0
        for j = 1; j < n; j = j + 1 {
          s += 2.0 *
            xs[j] *
            @math.cos(
              pi * j.to_double() * (2.0 * k.to_double() + 1.0) / (2.0 * nf),
            )
        }
        out[k] = s * s_fac
      }
    }
    Type4 => {
      let s_fac = forward_scale(n, Type4, norm)
      for k = 0; k < n; k = k + 1 {
        let mut s = 0.0
        for j = 0; j < n; j = j + 1 {
          s += xs[j] *
            @math.cos(
              pi *
              (2.0 * j.to_double() + 1.0) *
              (2.0 * k.to_double() + 1.0) /
              (4.0 * nf),
            )
        }
        out[k] = 2.0 * s * s_fac
      }
    }
  }
  out
}

///|
/// 1D inverse Discrete Cosine Transform (Types I-IV).
pub fn idct(
  xs : Array[Double],
  kind~ : DctKind = Type2,
  norm~ : DctNorm = Backward,
) -> Array[Double] {
  dct(xs, kind=inverse_kind(kind), norm=inverse_norm(norm))
}

///|
/// 1D Discrete Sine Transform (Types I-IV).
pub fn dst(
  xs : Array[Double],
  kind~ : DctKind = Type2,
  norm~ : DctNorm = Backward,
) -> Array[Double] {
  let n = xs.length()
  if n == 0 {
    return []
  }
  let nf = n.to_double()
  let out = Array::make(n, 0.0)
  match kind {
    Type1 => {
      let np1 = (n + 1).to_double()
      let scale = match norm {
        Backward => 1.0
        Forward => 1.0 / (2.0 * np1)
        Ortho => 1.0 / (2.0 * np1).sqrt()
      }
      for k = 0; k < n; k = k + 1 {
        let mut s = 0.0
        for j = 0; j < n; j = j + 1 {
          s += xs[j] * @math.sin(pi * ((j + 1) * (k + 1)).to_double() / np1)
        }
        out[k] = 2.0 * s * scale
      }
    }
    Type2 => {
      let s_fac = forward_scale(n, Type2, norm)
      for k = 0; k < n; k = k + 1 {
        let mut s = 0.0
        for j = 0; j < n; j = j + 1 {
          s += xs[j] *
            @math.sin(
              pi *
              (k.to_double() + 1.0) *
              (2.0 * j.to_double() + 1.0) /
              (2.0 * nf),
            )
        }
        let ortho_k = if norm == Ortho && k == n - 1 {
          1.0 / 2.0.sqrt()
        } else {
          1.0
        }
        out[k] = 2.0 * s * s_fac * ortho_k
      }
    }
    Type3 => {
      let s_fac = forward_scale(n, Type3, norm)
      for k = 0; k < n; k = k + 1 {
        let last = if norm == Ortho {
          xs[n - 1] * 2.0.sqrt()
        } else {
          xs[n - 1]
        }
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 }
        let mut s = sign * last
        for j = 0; j < n - 1; j = j + 1 {
          s += 2.0 *
            xs[j] *
            @math.sin(
              pi *
              (j.to_double() + 1.0) *
              (2.0 * k.to_double() + 1.0) /
              (2.0 * nf),
            )
        }
        out[k] = s * s_fac
      }
    }
    Type4 => {
      let s_fac = forward_scale(n, Type4, norm)
      for k = 0; k < n; k = k + 1 {
        let mut s = 0.0
        for j = 0; j < n; j = j + 1 {
          s += xs[j] *
            @math.sin(
              pi *
              (2.0 * j.to_double() + 1.0) *
              (2.0 * k.to_double() + 1.0) /
              (4.0 * nf),
            )
        }
        out[k] = 2.0 * s * s_fac
      }
    }
  }
  out
}

///|
/// 1D inverse Discrete Sine Transform (Types I-IV).
pub fn idst(
  xs : Array[Double],
  kind~ : DctKind = Type2,
  norm~ : DctNorm = Backward,
) -> Array[Double] {
  dst(xs, kind=inverse_kind(kind), norm=inverse_norm(norm))
}

///|
/// 2D Discrete Cosine Transform applied separably along rows then columns.
pub fn dct2(
  grid : Array[Array[Double]],
  kind~ : DctKind = Type2,
  norm~ : DctNorm = Ortho,
) -> Array[Array[Double]] {
  let r = grid.length()
  if r == 0 {
    return []
  }
  let c = grid[0].length()
  let row_done = Array::makei(r, fn(i) { dct(grid[i], kind~, norm~) })
  let out = Array::makei(r, fn(_) { Array::make(c, 0.0) })
  for j = 0; j < c; j = j + 1 {
    let col = Array::makei(r, fn(i) { row_done[i][j] })
    let tcol = dct(col, kind~, norm~)
    for i = 0; i < r; i = i + 1 {
      out[i][j] = tcol[i]
    }
  }
  out
}

///|
/// 2D inverse Discrete Cosine Transform.
pub fn idct2(
  grid : Array[Array[Double]],
  kind~ : DctKind = Type2,
  norm~ : DctNorm = Ortho,
) -> Array[Array[Double]] {
  let r = grid.length()
  if r == 0 {
    return []
  }
  let c = grid[0].length()
  let row_done = Array::makei(r, fn(i) { idct(grid[i], kind~, norm~) })
  let out = Array::makei(r, fn(_) { Array::make(c, 0.0) })
  for j = 0; j < c; j = j + 1 {
    let col = Array::makei(r, fn(i) { row_done[i][j] })
    let tcol = idct(col, kind~, norm~)
    for i = 0; i < r; i = i + 1 {
      out[i][j] = tcol[i]
    }
  }
  out
}
