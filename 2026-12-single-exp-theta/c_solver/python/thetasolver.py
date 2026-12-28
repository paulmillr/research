"""Pure-stdlib Python ctypes bindings for libthetasolver (C11 / FLINT 3.6.0).

Zero third-party Python dependencies. Accepts exact ints, fractions.Fraction,
or rational strings ("p/q"), returning rigorous Arb interval strings ("[mid +/- rad]")
and full certification diagnostics.

Example:
    from thetasolver import ThetaSolver
    solver = ThetaSolver()
    res = solver.eval(
        X=[[0, 0], [0, 0]],
        Y=[[1, 0], [0, 1]],
        B=64,
        all_chars=True,
    )
    print(res["diag"]["time_total_ms"], res["theta_tilde"][0])
"""
from __future__ import annotations

import ctypes
from fractions import Fraction
import json
import os
from pathlib import Path
from typing import Any, Sequence


MODE_DEFAULT = 0          # Full Alg. A.4 zero-error Las Vegas (Single-Circle Stream-PC)
MODE_STRICT_DAG = 1       # Alg. A.4 with classic Alg. A.2 Circle-FFT
MODE_DIRECT = 2           # Thm 4.3(2) direct tie-free fast path (falls back to Alg. A.4)
MODE_STREAM_PC = 5        # Single-Circle Streaming Poisson-Cauchy zero-error LV (direct first)
MODE_CIRCLE_FFT = 6       # Classic Alg. A.2 Circle-FFT
MODE_AUX_SHIFT = 8        # Alg. A.5 (Thm 4.5) M=1 six-point auxiliary shift z_t + W_unit


def _to_rat_bytes(val: int | Fraction | str) -> bytes:
    if isinstance(val, bool):
        raise TypeError("boolean is not a valid rational entry")
    if isinstance(val, int):
        return str(val).encode("ascii")
    if isinstance(val, Fraction):
        return f"{val.numerator}/{val.denominator}".encode("ascii")
    if isinstance(val, str):
        s = val.strip()
        if not s or "\x00" in s:
            raise ValueError("rational string must be non-empty and contain no NUL bytes")
        # Validate exact rational syntax & reject zero denominator before crossing FFI
        q = Fraction(s)
        return f"{q.numerator}/{q.denominator}".encode("ascii")
    raise TypeError(f"Expected int, Fraction, or rational str, got {type(val).__name__}")


def _check_int_range(name: str, val: int, lo: int, hi: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{name} must be an integer, got {type(val).__name__}")
    if val < lo or val > hi:
        raise ValueError(f"{name} out of range [{lo}, {hi}]: {val}")
    return val


def _find_library(lib_path: str | os.PathLike[str] | None = None) -> Path:
    if lib_path is not None:
        p = Path(lib_path)
        if p.is_file():
            return p
        raise FileNotFoundError(f"libthetasolver not found at {p}")

    env = os.environ.get("THETASOLVER_LIB")
    if env and Path(env).is_file():
        return Path(env)

    here = Path(__file__).resolve().parent
    candidates = [
        here.parent / "build" / "libthetasolver.so",
        here.parent / "build-cmake" / "libthetasolver.so",
        here.parent / "build" / "libthetasolver.dylib",
        Path("/usr/local/lib/libthetasolver.so"),
        Path("/usr/lib/libthetasolver.so"),
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "Could not locate libthetasolver.so. Run `make shared` in c_solver/ or set THETASOLVER_LIB."
    )


class ThetaSolver:
    """Wrapper around libthetasolver's certified C11/FLINT ball-arithmetic FFI."""

    def __init__(self, lib_path: str | os.PathLike[str] | None = None) -> None:
        self.lib_path = _find_library(lib_path)
        self._lib = ctypes.CDLL(str(self.lib_path))

        self._lib.theta_solver_version.argtypes = []
        self._lib.theta_solver_version.restype = ctypes.c_char_p

        c_str_ptr = ctypes.POINTER(ctypes.c_char_p)
        self._lib.theta_ffi_eval_json.argtypes = [
            ctypes.c_long,      # s
            c_str_ptr,          # X_flat
            c_str_ptr,          # Y_flat
            c_str_ptr,          # u_vec
            c_str_ptr,          # w_vec
            ctypes.c_long,      # B
            ctypes.c_int,       # all_chars
            ctypes.c_int,       # mode
            ctypes.c_int,       # num_threads
            ctypes.c_uint64,    # seed
            ctypes.c_long,      # digits
        ]
        self._lib.theta_ffi_eval_json.restype = ctypes.c_void_p

        self._lib.theta_ffi_free_str.argtypes = [ctypes.c_void_p]
        self._lib.theta_ffi_free_str.restype = None

    @property
    def version(self) -> str:
        return self._lib.theta_solver_version().decode("ascii")

    def eval(
        self,
        X: Sequence[Sequence[int | Fraction | str]],
        Y: Sequence[Sequence[int | Fraction | str]],
        *,
        u: Sequence[int | Fraction | str] | None = None,
        w: Sequence[int | Fraction | str] | None = None,
        B: int = 128,
        all_chars: bool = False,
        mode: int = MODE_DIRECT,
        threads: int = 0,
        seed: int = 0,
        digits: int = 0,
    ) -> dict[str, Any]:
        s = len(Y)
        max_s = 14 if all_chars else 20
        if s < 1 or s > max_s or len(X) != s or any(len(row) != s for row in X) or any(len(row) != s for row in Y):
            raise ValueError(f"X and Y must be s x s square matrices with 1 <= s <= {max_s}")

        B = _check_int_range("B", B, 1, 500_000_000)
        mode = _check_int_range("mode", mode, 0, 8)
        threads = _check_int_range("threads", threads, 0, 1024)
        seed = _check_int_range("seed", seed, 0, (1 << 64) - 1)
        digits = _check_int_range("digits", digits, 0, 500_000_000)

        x_bytes = [_to_rat_bytes(X[i][j]) for i in range(s) for j in range(s)]
        y_bytes = [_to_rat_bytes(Y[i][j]) for i in range(s) for j in range(s)]
        arr_s2 = ctypes.c_char_p * (s * s)
        x_arr = arr_s2(*x_bytes)
        y_arr = arr_s2(*y_bytes)

        if (u is None) != (w is None):
            raise ValueError("Provide both u and w for shifted evaluation, or neither")

        if u is not None and w is not None:
            if len(u) != s or len(w) != s:
                raise ValueError("u and w must have length s")
            arr_s = ctypes.c_char_p * s
            u_arr = arr_s(*[_to_rat_bytes(v) for v in u])
            w_arr = arr_s(*[_to_rat_bytes(v) for v in w])
            u_ptr = ctypes.cast(u_arr, ctypes.POINTER(ctypes.c_char_p))
            w_ptr = ctypes.cast(w_arr, ctypes.POINTER(ctypes.c_char_p))
        else:
            u_ptr = ctypes.POINTER(ctypes.c_char_p)()
            w_ptr = ctypes.POINTER(ctypes.c_char_p)()

        raw_ptr = self._lib.theta_ffi_eval_json(
            s, x_arr, y_arr, u_ptr, w_ptr,
            B, int(bool(all_chars)), int(mode), int(threads), int(seed), int(digits),
        )
        if not raw_ptr:
            raise MemoryError("theta_ffi_eval_json returned NULL")
        try:
            payload = ctypes.cast(raw_ptr, ctypes.c_char_p).value.decode("utf-8")
        finally:
            self._lib.theta_ffi_free_str(raw_ptr)

        res = json.loads(payload)
        if not res.get("ok"):
            raise RuntimeError(f"libthetasolver error {res.get('error_code')}: {res.get('error')}")
        return res


if __name__ == "__main__":
    solver = ThetaSolver()
    print(f"libthetasolver v{solver.version} loaded from {solver.lib_path}")

    # 1. Pure tie I_2 with all 4^2 = 16 characteristics at 64 bits (hybrid Direct -> Alg A.5 M=1)
    r1 = solver.eval(
        X=[[0, 0], [0, 0]],
        Y=[[1, 0], [0, 1]],
        B=64,
        all_chars=True,
        mode=MODE_STREAM_PC,
    )
    assert r1["count"] == 16 and r1["diag"]["M_nodes"] == 1 and r1["diag"]["max_log2_rad_tilde"] < -64.0
    print(f"  I_2 all-16 chars (64b): {r1['diag']['time_total_ms']:.1f} ms, M={r1['diag']['M_nodes']}, rad=2^{r1['diag']['max_log2_rad_tilde']:.1f}, theta[0,0]={r1['theta_tilde'][0][0]}")

    # 2. Shifted s=3 dense F_3 at 128 bits
    X3 = [[-Fraction(1, 7), Fraction(1, 6), Fraction(1, 7)],
          [Fraction(1, 6), Fraction(1, 7), Fraction(1, 6)],
          [Fraction(1, 7), Fraction(1, 6), -Fraction(1, 7)]]
    Y3 = [[Fraction(10, 8), -Fraction(1, 7), Fraction(1, 9)],
          [-Fraction(1, 7), Fraction(13, 8), -Fraction(1, 8)],
          [Fraction(1, 9), -Fraction(1, 8), Fraction(16, 8)]]
    r2 = solver.eval(X3, Y3, u=[Fraction(-1, 7), 0, Fraction(1, 7)], w=[Fraction(-1, 9), Fraction(1, 9), Fraction(3, 9)], B=128)
    assert r2["count"] == 8 and r2["diag"]["max_log2_rad_tilde"] < -128.0
    print(f"  F_3 shifted (128b)    : {r2['diag']['time_total_ms']:.1f} ms, rad=2^{r2['diag']['max_log2_rad_tilde']:.1f}, theta[0]={r2['theta_tilde'][0][0][:36]}...")

    # 3. Pure tie I_2 via Algorithm A.5 (M = 1 six-point auxiliary shift, zero Chebyshev!)
    r3 = solver.eval(
        X=[[0, 0], [0, 0]],
        Y=[[1, 0], [0, 1]],
        B=128,
        mode=MODE_AUX_SHIFT,
    )
    assert r3["count"] == 4 and r3["diag"]["M_nodes"] == 1 and r3["diag"]["max_log2_rad_tilde"] < -128.0
    print(f"  I_2 Alg A.5 M=1 (128b): {r3['diag']['time_total_ms']:.1f} ms, M={r3['diag']['M_nodes']}, rad=2^{r3['diag']['max_log2_rad_tilde']:.1f}")
    print("Python ctypes FFI self-test PASSED!")
