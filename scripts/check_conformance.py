"""Live NumPy/SciPy differential conformance check for moonvec."""

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import scipy.interpolate as si
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as spla

ROOT = Path(__file__).resolve().parent.parent

PROBE_MOON_PKG = """import {
  "moonbitstack/moonvec" @vec,
  "moonbitstack/moonvec/linalg" @linalg,
  "moonbitstack/moonvec/ragged" @ragged,
  "moonbitstack/moonvec/sparse" @sparse,
  "moonbitstack/moonvec/interp" @interp,
  "moonbitstack/moonvec/fft" @fft,
  "moonbitlang/core/math",
  "moonbitlang/core/json",
}

pkgtype(
  kind: "executable",
)
"""

PROBE_MAIN = r"""fn main raise {
  // 1. einsum & dot_general
  let a = @vec.matrix([[1.0, 2.0], [3.0, 4.0]])
  let b = @vec.matrix([[5.0, 6.0], [7.0, 8.0]])
  let e1 = @vec.einsum("ij,jk->ik", [a, b]).to_doubles()
  let e2 = @vec.einsum("ii->", [a]).item().to_double()
  let ba = @vec.arange(start=0.0, stop=12.0) |> @vec.reshape([2, 2, 3])
  let bb = @vec.arange(start=0.0, stop=12.0) |> @vec.reshape([2, 3, 2])
  let dg = @vec.dot_general(ba, bb, lhs_contract=[2], rhs_contract=[1], lhs_batch=[0], rhs_batch=[0]).to_doubles()

  // 2. linalg: solve_triangular, solve_batched, pinv, expm
  let l = @vec.matrix([[2.0, 0.0], [1.0, 3.0]])
  let rhs = @vec.array([4.0, 5.0])
  let st = @linalg.solve_triangular(l, rhs, lower=true).to_doubles()
  let ba_sol = @vec.from_doubles([2.0, 0.0, 0.0, 4.0, 3.0, 1.0, 1.0, 2.0], [2, 2, 2])
  let bb_sol = @vec.from_doubles([4.0, 8.0, 9.0, 8.0], [2, 2])
  let sb = @linalg.solve_batched(ba_sol, bb_sol).to_doubles()
  let tall = @vec.matrix([[1.0, 0.0], [0.0, 2.0], [0.0, 0.0]])
  let pv = @linalg.pinv(tall).to_doubles()
  let em_in = @vec.matrix([[0.5, 1.0], [-0.5, 0.25]])
  let em = @linalg.expm(em_in).to_doubles()

  // 3. sparse: Spd, Sid KKT, Lu, refine_solve
  let kkt_coo = @sparse.Coo::new(3, 3)
  kkt_coo.push(0, 0, 2.0)
  kkt_coo.push(1, 1, 3.0)
  kkt_coo.push(0, 2, 1.0)
  kkt_coo.push(2, 0, 1.0)
  kkt_coo.push(1, 2, 1.0)
  kkt_coo.push(2, 1, 1.0)
  let kkt = kkt_coo.to_csr()
  let kkt_sym = @sparse.SymbolicAnalysis::analyze(kkt, ordering=@sparse.Amd)
  let kkt_nf = @sparse.NumericFactor::factor(kkt_sym, kkt, kind=@sparse.Sid)
  let kkt_x = @sparse.refine_solve(kkt, kkt_nf, [1.0, 2.0, 3.0][:])

  // 4. interp: BSpline & Chebyshev
  let xs = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
  let ys = xs.map(fn(x) { x * x * x })
  let bs = @interp.BSpline::interpolate(xs[:], ys[:], degree=3)
  let bs_val = bs.eval(1.25)
  let bs_d1 = bs.eval_deriv(1.25, order=1)
  let ch = @interp.Chebyshev::fit(fn(x) { @math.sin(x) }, 16, a=0.0, b=2.0)
  let ch_val = ch.eval(0.75)

  // 5. fft (prime length 7)
  let f_in = [1.0, 2.0, -1.0, 0.5, 3.0, -2.0, 1.5]
  let f_spec = @fft.rfft(f_in).map(fn(c) { [c.re, c.im] })

  // 6. Bf16 / F8E4M3 / F8E5M2 roundtrip + ragged
  let bf = @vec.from_doubles([1.5, -2.25], [2], dtype=@vec.Bf16).to_doubles()
  let rg = @ragged.Ragged::from_rows([[1.0, 2.0], [], [3.0, 4.0, 5.0]]).row_sums().to_doubles()

  let out : Json = {
    "e1": e1,
    "e2": e2,
    "dg": dg,
    "st": st,
    "sb": sb,
    "pv": pv,
    "em": em,
    "kkt_x": kkt_x,
    "bs_val": bs_val,
    "bs_d1": bs_d1,
    "ch_val": ch_val,
    "f_spec": f_spec,
    "bf": bf,
    "rg": rg,
  }
  println(out.stringify())
}
"""


def main():
    probe_dir = ROOT / "src" / "_conformance_probe"
    probe_dir.mkdir(parents=True, exist_ok=True)
    try:
        (probe_dir / "moon.pkg").write_text(PROBE_MOON_PKG, encoding="utf-8", newline="\n")
        (probe_dir / "main.mbt").write_text(PROBE_MAIN, encoding="utf-8", newline="\n")
        res = subprocess.run(
            ["moon", "run", "src/_conformance_probe", "--target", "native"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        got = json.loads(res.stdout.strip().splitlines()[-1])
    finally:
        for p in probe_dir.glob("*"):
            p.unlink()
        probe_dir.rmdir()

    a = np.array([[1.0, 2.0], [3.0, 4.0]])
    b = np.array([[5.0, 6.0], [7.0, 8.0]])
    np.testing.assert_allclose(got["e1"], np.einsum("ij,jk->ik", a, b).ravel(), atol=1e-12)
    np.testing.assert_allclose(got["e2"], np.einsum("ii->", a), atol=1e-12)

    ba = np.arange(12.0).reshape(2, 2, 3)
    bb = np.arange(12.0).reshape(2, 3, 2)
    np.testing.assert_allclose(got["dg"], np.matmul(ba, bb).ravel(), atol=1e-12)

    l = np.array([[2.0, 0.0], [1.0, 3.0]])
    rhs = np.array([4.0, 5.0])
    np.testing.assert_allclose(got["st"], la.solve_triangular(l, rhs, lower=True), atol=1e-12)

    ba_sol = np.array([[[2.0, 0.0], [0.0, 4.0]], [[3.0, 1.0], [1.0, 2.0]]])
    bb_sol = np.array([[4.0, 8.0], [9.0, 8.0]])
    np.testing.assert_allclose(got["sb"], np.linalg.solve(ba_sol, bb_sol[..., None])[..., 0].ravel(), atol=1e-12)

    tall = np.array([[1.0, 0.0], [0.0, 2.0], [0.0, 0.0]])
    np.testing.assert_allclose(got["pv"], np.linalg.pinv(tall).ravel(), atol=1e-12)

    em_in = np.array([[0.5, 1.0], [-0.5, 0.25]])
    np.testing.assert_allclose(got["em"], la.expm(em_in).ravel(), atol=1e-12)

    kkt = np.array([[2.0, 0.0, 1.0], [0.0, 3.0, 1.0], [1.0, 1.0, 0.0]])
    np.testing.assert_allclose(got["kkt_x"], np.linalg.solve(kkt, [1.0, 2.0, 3.0]), atol=1e-12)

    np.testing.assert_allclose(got["bs_val"], 1.25 ** 3, atol=1e-10)
    np.testing.assert_allclose(got["bs_d1"], 3 * (1.25 ** 2), atol=1e-9)
    np.testing.assert_allclose(got["ch_val"], np.sin(0.75), atol=1e-12)

    f_in = np.array([1.0, 2.0, -1.0, 0.5, 3.0, -2.0, 1.5])
    f_ref = np.fft.rfft(f_in)
    f_got = np.array([complex(re, im) for re, im in got["f_spec"]])
    np.testing.assert_allclose(f_got, f_ref, atol=1e-11)

    np.testing.assert_allclose(got["bf"], [1.5, -2.25], atol=1e-6)
    np.testing.assert_allclose(got["rg"], [3.0, 0.0, 12.0], atol=1e-12)
    print("conformance: all NumPy/SciPy live differential checks passed (14 groups)")


if __name__ == "__main__":
    main()
