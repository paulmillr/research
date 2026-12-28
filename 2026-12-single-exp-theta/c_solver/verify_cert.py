#!/usr/bin/env python3
"""Standalone, zero-TCB proof-carrying certificate verifier for libthetasolver.

Pure Python stdlib (fractions + decimal + json) with ZERO dependency on
libthetasolver, FLINT, Arb, MV13, 4-tier FWHT/sparse doubling, or OpenMP.

Independently re-verifies every step of a libthetasolver-cert-v1 JSON file:
  1. Exact rational input symmetry & strict SPD (LDL^T over Fraction).
  2. Exact Stage-0 unimodularity (U * U_inv = I), congruence (X_red, Y_red),
     mod-2 coset permutation, quasi-periodicity identities, W_unit_hat, and
     (when M > 1) exact rational Lagrange barycentric weights & Chebyshev tail.
  3. Per-node exact Voronoi minimality (2|(v_* - t)^T Y_k u| <= u^T Y_k u for
     all u in VR(Y_k)), exact coset parities, distances d0/dz, and exact gaps.
  4. Independent Stage-1 Streaming Discrete Poisson-Cauchy disk-chain replay:
     exact rational disk connectivity & containment |t_nxt - t_cur| <= rho,
     Re(t_cur) - delta > 0, and high-precision Decimal verification of the
     L1 or Parseval variation plus the alias and Taylor tails. All roots
     used by lower levels must be certified on the entire sampling disk.
  5. Independent Stage-2 naive O(4^s) scalar doubling + half-plane lock
     (Re(w conj(h)) >= (3/4)|w||h|), centered interpolation (M > 1), final
     output ball Euclidean radius < 2^{-B}, and strict containment of the
     independently recomputed value inside every certified ball.

Usage:
  python3 verify_cert.py path/to/cert.json
  python3 verify_cert.py --self-test
"""

from __future__ import annotations

import copy
import decimal
from decimal import Decimal
from fractions import Fraction
import json
import math
import os
import subprocess
import sys
import tempfile
from typing import Any


# ---------------------------------------------------------------------------
# Security limits & non-strippable verification checks (immune to python -O)
# ---------------------------------------------------------------------------

MAX_RANK = 20
MAX_PREC_BITS = 500_000_000
MAX_NODES = 100_000
MAX_J = 1024
MAX_STEPS = 100_000
MAX_N_USE = 100_000
MAX_VR = 1 << 20


class VerificationError(AssertionError):
    """Raised when a certificate fails independent verification (never stripped by -O)."""


def require(cond: bool, msg: str = "Certificate verification failed") -> None:
    if not cond:
        raise VerificationError(msg)


def req_int(v: Any, name: str, lo: int, hi: int) -> int:
    require(type(v) is int, f"{name} must be an integer, got {type(v).__name__}")
    require(lo <= v <= hi, f"{name}={v} out of range [{lo}, {hi}]")
    return v


def req_bool(v: Any, name: str) -> bool:
    require(type(v) is bool, f"{name} must be a boolean, got {type(v).__name__}")
    return v


def D(s: Any, name: str = "decimal") -> Decimal:
    require(isinstance(s, str) and len(s) > 0, f"{name} must be a non-empty string")
    try:
        val = Decimal(s)
    except decimal.InvalidOperation as exc:
        raise VerificationError(f"{name} invalid decimal {s!r}: {exc}") from exc
    require(val.is_finite(), f"{name} must be finite, got {s!r}")
    return val


# Precomputed outward bounds on log2(10) = 3.3219280948873623478703194294893901758648...
_LOG2_10_LO = Decimal("3.321928094887362347870319429489390175864")
_LOG2_10_HI = Decimal("3.321928094887362347870319429489390175865")
_LOG2_CEIL_CTX = decimal.Context(prec=50, rounding=decimal.ROUND_CEILING)
_LOG2_FLOOR_CTX = decimal.Context(prec=50, rounding=decimal.ROUND_FLOOR)
_LN2_LO = _LOG2_FLOOR_CTX.ln(Decimal(2))


def cert_rad_log2_ub(rr: Decimal, ir: Decimal, label: str) -> Decimal | None:
    """Exact exponent-aware outward upper bound on log2(sqrt(rr^2 + ir^2)).
    Returns None iff both rr and ir are exact zero.
    Immune to ambient Decimal Emin/Emax underflow/overflow for arbitrarily large B."""
    require(rr.is_finite() and ir.is_finite(), f"{label} non-finite radius")
    require(rr >= 0 and ir >= 0, f"{label} negative radius")
    if rr == 0 and ir == 0:
        return None
    m = rr if rr >= ir else ir
    require(m > 0, f"{label} positive radius collapsed to zero")
    exp10 = m.adjusted()
    digits = m.as_tuple().digits
    first_nz = 0
    while first_nz < len(digits) and digits[first_nz] == 0:
        first_nz += 1
    require(first_nz < len(digits), f"{label} positive radius had zero digits")
    digits = digits[first_nz:]
    k = min(len(digits), 32)
    lead = list(digits[:k])
    if any(d != 0 for d in digits[k:]):
        carry = 1
        for idx in range(k - 1, -1, -1):
            val = lead[idx] + carry
            if val >= 10:
                lead[idx] = val - 10
                carry = 1
            else:
                lead[idx] = val
                carry = 0
                break
        if carry:
            lead = [1] + lead
            exp10 += 1
    mant_ub = Decimal((0, tuple(lead), -(len(lead) - 1)))
    require(mant_ub >= 1 and mant_ub <= 10, f"{label} mantissa normalization failed")
    ln_mant_hi = _LOG2_CEIL_CTX.ln(mant_ub)
    log2_mant_hi = _LOG2_CEIL_CTX.divide(ln_mant_hi, _LN2_LO)
    log2_10 = _LOG2_10_HI if exp10 >= 0 else _LOG2_10_LO
    wide_ce = decimal.Context(prec=max(50, len(str(abs(exp10))) + 30), rounding=decimal.ROUND_CEILING)
    term_exp = wide_ce.multiply(Decimal(exp10), log2_10)
    res = wide_ce.add(wide_ce.add(term_exp, log2_mant_hi), Decimal("0.5"))
    require(res.is_finite(), f"{label} log2 radius bound non-finite")
    return res


# ---------------------------------------------------------------------------
# Exact rational linear algebra & high-precision Decimal complex primitives
# ---------------------------------------------------------------------------

def F(s: Any) -> Fraction:
    require(isinstance(s, str) and len(s) > 0, f"Expected rational string, got {type(s).__name__}")
    try:
        return Fraction(s)
    except (ValueError, ZeroDivisionError) as exc:
        raise VerificationError(f"Invalid rational {s!r}: {exc}") from exc


def mat_f(rows: Any, expected_rows: int | None = None, expected_cols: int | None = None) -> list[list[Fraction]]:
    require(isinstance(rows, list), "Expected matrix list")
    if expected_rows is not None:
        require(len(rows) == expected_rows, f"Matrix row count {len(rows)} != {expected_rows}")
    out = []
    for row in rows:
        require(isinstance(row, list), "Expected matrix row list")
        if expected_cols is not None:
            require(len(row) == expected_cols, f"Matrix col count {len(row)} != {expected_cols}")
        out.append([F(x) for x in row])
    return out


def mat_i(rows: Any, expected_rows: int | None = None, expected_cols: int | None = None) -> list[list[int]]:
    require(isinstance(rows, list), "Expected integer matrix list")
    if expected_rows is not None:
        require(len(rows) == expected_rows, f"Int matrix row count {len(rows)} != {expected_rows}")
    out = []
    for row in rows:
        require(isinstance(row, list), "Expected integer matrix row list")
        if expected_cols is not None:
            require(len(row) == expected_cols, f"Int matrix col count {len(row)} != {expected_cols}")
        parsed_row = []
        for x in row:
            require(isinstance(x, (str, int)) and type(x) is not bool, f"Invalid integer entry {x!r}")
            try:
                parsed_row.append(int(x))
            except ValueError as exc:
                raise VerificationError(f"Invalid integer entry {x!r}: {exc}") from exc
        out.append(parsed_row)
    return out


def vec_f(xs: Any, expected_len: int | None = None) -> list[Fraction]:
    require(isinstance(xs, list), "Expected rational vector list")
    if expected_len is not None:
        require(len(xs) == expected_len, f"Vector len {len(xs)} != {expected_len}")
    return [F(x) for x in xs]


def vec_i(xs: Any, expected_len: int | None = None) -> list[int]:
    require(isinstance(xs, list), "Expected integer vector list")
    if expected_len is not None:
        require(len(xs) == expected_len, f"Int vector len {len(xs)} != {expected_len}")
    out = []
    for x in xs:
        require(isinstance(x, (str, int)) and type(x) is not bool, f"Invalid integer entry {x!r}")
        try:
            out.append(int(x))
        except ValueError as exc:
            raise VerificationError(f"Invalid integer entry {x!r}: {exc}") from exc
    return out


def mat_mul_q(A: list[list[Fraction]], B: list[list[Fraction]]) -> list[list[Fraction]]:
    m, k, n = len(A), len(B), len(B[0])
    return [
        [sum(A[i][p] * B[p][j] for p in range(k)) for j in range(n)]
        for i in range(m)
    ]


def mat_T(A: list[list[Fraction]]) -> list[list[Fraction]]:
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]


def check_symm_spd_exact(Y: list[list[Fraction]], name: str) -> tuple[list[list[Fraction]], list[Fraction]]:
    s = len(Y)
    require(s >= 1, f"{name} must be non-empty")
    for i in range(s):
        require(len(Y[i]) == s, f"{name} not square")
        for j in range(i + 1, s):
            require(Y[i][j] == Y[j][i], f"{name} not symmetric at ({i},{j})")
    # Exact LDL^T over Q: SPD iff every pivot D[i] > 0
    L = [[Fraction(0)] * s for _ in range(s)]
    D_piv = [Fraction(0)] * s
    for i in range(s):
        L[i][i] = Fraction(1)
        s_diag = Y[i][i] - sum(L[i][k] * L[i][k] * D_piv[k] for k in range(i))
        require(s_diag > 0, f"{name} not SPD (pivot D[{i}] = {s_diag} <= 0)")
        D_piv[i] = s_diag
        for j in range(i + 1, s):
            L[j][i] = (Y[j][i] - sum(L[j][k] * L[i][k] * D_piv[k] for k in range(i))) / D_piv[i]
    return L, D_piv


def quad_inv_from_ldlt(L: list[list[Fraction]], D_piv: list[Fraction], rhs: list[Fraction]) -> Fraction:
    """Compute rhs^T (L D L^T)^{-1} rhs exactly over Q."""
    s = len(rhs)
    y = [Fraction(0)] * s
    for i in range(s):
        y[i] = rhs[i] - sum(L[i][k] * y[k] for k in range(i))
    return sum(y[i] * y[i] / D_piv[i] for i in range(s))


def check_vr_valid(
    vr: list[list[int]],
    Y: list[list[Fraction]],
    s: int,
    name: str,
    allow_unverified_vr: bool = False,
) -> tuple[list[Fraction], set[tuple[int, ...]], bool]:
    """Validate VR(Y): length, non-zero, positive norm, no duplicates, central symmetry,
    exact integer HNF Z-spanning, and exact rational Fincke-Pohst VR(Y) completeness.
    Returns (vr_norm, vr_set, vr_completeness_certified). Refuses uncertified full
    verification when completeness cannot be proved unless allow_unverified_vr=True."""
    require(2 * s <= len(vr) <= MAX_VR, f"{name}: invalid VR count {len(vr)}")
    vr_norm: list[Fraction] = []
    vr_set: set[tuple[int, ...]] = set()
    for r, u in enumerate(vr):
        require(len(u) == s, f"{name}: vr[{r}] wrong length")
        require(any(x != 0 for x in u), f"{name}: zero vector in VR at {r}")
        tu = tuple(u)
        require(tu not in vr_set, f"{name}: duplicate vector in VR at {r}")
        vr_set.add(tu)
        nq = quad_q(Y, [Fraction(x) for x in u])
        require(nq > 0, f"{name}: non-positive VR norm at {r}")
        vr_norm.append(nq)
    for tu in vr_set:
        require(tuple(-x for x in tu) in vr_set, f"{name}: VR not centrally symmetric")

    # 1. Exact integer Hermite Normal Form (Z-spanning) check: VR(Y) must generate ALL of Z^s
    #    (rejects proper sublattice forgeries such as 3Z x Z that have full Q-rank s).
    hnf_rows: list[list[int]] = [list(u) for u in vr]
    piv_row = 0
    for col in range(s):
        while True:
            nz = [r for r in range(piv_row, len(hnf_rows)) if hnf_rows[r][col] != 0]
            if not nz:
                break
            r_min = min(nz, key=lambda r: abs(hnf_rows[r][col]))
            hnf_rows[piv_row], hnf_rows[r_min] = hnf_rows[r_min], hnf_rows[piv_row]
            if hnf_rows[piv_row][col] < 0:
                hnf_rows[piv_row] = [-x for x in hnf_rows[piv_row]]
            if len(nz) == 1:
                break
            p_val = hnf_rows[piv_row][col]
            for r in range(piv_row + 1, len(hnf_rows)):
                if hnf_rows[r][col] != 0:
                    q = hnf_rows[r][col] // p_val
                    for c in range(col, s):
                        hnf_rows[r][c] -= q * hnf_rows[piv_row][c]
        require(
            piv_row < len(hnf_rows) and hnf_rows[piv_row][col] == 1,
            f"{name}: VR does not generate Z^{s} (HNF pivot[{col}] != 1)",
        )
        piv_row += 1

    # 2. Exact rational Fincke-Pohst VR(Y) completeness check (Babai bound Q_Y(v) <= sum_i Y_ii):
    #    every Voronoi-relevant vector v in VR(Y) obeys Q_Y(v) <= sum Y_ii and is strictly shortest
    #    in its mod-2 coset (uniquely up to +/-v). Rejects incomplete VR subsets (including
    #    Z^s-spanning sets such as {+-2e_i, +-3e_i} missing all Voronoi facets +-e_i).
    vr_complete = False
    if s <= 10:
        L_mat, D_piv = check_symm_spd_exact(Y, f"{name}.Y_vr")
        babai_R = sum(Y[i][i] for i in range(s))
        sphere_vecs: list[tuple[Fraction, tuple[int, ...]]] = []
        v_cur = [0] * s
        enum_cap = 200000
        truncated = False

        def _enum_fp(k: int, rem: Fraction) -> None:
            nonlocal truncated
            if truncated:
                return
            if k < 0:
                if any(x != 0 for x in v_cur):
                    sphere_vecs.append((babai_R - rem, tuple(v_cur)))
                    if len(sphere_vecs) > enum_cap:
                        truncated = True
                return
            shift = sum(L_mat[j][k] * v_cur[j] for j in range(k + 1, s))
            bound_sq = rem / D_piv[k]
            if bound_sq < 0:
                return
            rad = int(math.isqrt(bound_sq.numerator // bound_sq.denominator)) + 2
            c_int = round(-shift)
            for xk in range(c_int - rad, c_int + rad + 1):
                diff = Fraction(xk) + shift
                cost = D_piv[k] * diff * diff
                if cost <= rem:
                    v_cur[k] = xk
                    _enum_fp(k - 1, rem - cost)
                    if truncated:
                        return
            v_cur[k] = 0

        _enum_fp(s - 1, babai_R)
        if not truncated:
            coset_min: dict[tuple[int, ...], tuple[Fraction, list[tuple[int, ...]]]] = {}
            for nq, tv in sphere_vecs:
                parity = tuple(x & 1 for x in tv)
                if not any(parity):
                    continue
                cur_entry = coset_min.get(parity)
                if cur_entry is None or nq < cur_entry[0]:
                    coset_min[parity] = (nq, [tv])
                elif nq == cur_entry[0]:
                    cur_entry[1].append(tv)
            for parity, (nq, vecs) in coset_min.items():
                if len(vecs) == 2 and vecs[0] == tuple(-x for x in vecs[1]):
                    for tv in vecs:
                        require(
                            tv in vr_set,
                            f"{name}: missing Voronoi-relevant vector {tv} (Q_Y={nq}) in VR",
                        )
            vr_complete = True

    if not vr_complete:
        require(
            allow_unverified_vr,
            f"{name}: VR(Y) completeness could not be independently certified (s={s}); "
            f"refusing full verification (pass --assume-vr-complete for a conditional candidate-set check)",
        )

    return vr_norm, vr_set, vr_complete


def build_exact_w_unit_scaled(
    vr: list[list[int]], Y: list[list[Fraction]], s: int, name: str
) -> tuple[list[list[Fraction]], Fraction]:
    """Independently reconstruct exact rational M_W = W_unit / mu^2 and lam_1^2(Y)
    from verified complete VR(Y) via Theorem 2.1 (greedy successive minima + exact Y-GS)."""
    scored: list[tuple[Fraction, list[int]]] = []
    for u in vr:
        uq = [Fraction(x) for x in u]
        scored.append((quad_q(Y, uq), u))
    scored.sort(key=lambda item: (item[0], item[1]))

    rref_rows: list[list[Fraction]] = []
    piv_cols: list[int] = []
    sm_vecs: list[list[Fraction]] = []
    lam_sq: list[Fraction] = []

    for nq, u in scored:
        if len(sm_vecs) == s:
            break
        cand = [Fraction(x) for x in u]
        for r, pc in enumerate(piv_cols):
            fac = cand[pc]
            if fac != 0:
                for c in range(pc, s):
                    cand[c] -= fac * rref_rows[r][c]
        piv = next((c for c in range(s) if cand[c] != 0), -1)
        if piv < 0:
            continue
        inv_p = Fraction(1) / cand[piv]
        rref_rows.append([x * inv_p for x in cand])
        piv_cols.append(piv)
        sm_vecs.append([Fraction(x) for x in u])
        lam_sq.append(nq)

    require(len(sm_vecs) == s, f"{name}: failed to extract {s} independent successive minima from VR")

    # Exact rational unnormalized Y-Gram-Schmidt
    e_tilde: list[list[Fraction]] = []
    Ye_tilde: list[list[Fraction]] = []
    N_sq: list[Fraction] = []
    for i in range(s):
        v = list(sm_vecs[i])
        for k in range(i):
            ip = sum(v[p] * Ye_tilde[k][p] for p in range(s))
            ratio = ip / N_sq[k]
            v = [v[p] - ratio * e_tilde[k][p] for p in range(s)]
        Yv = [sum(Y[p][q] * v[q] for q in range(s)) for p in range(s)]
        ni = sum(v[p] * Yv[p] for p in range(s))
        require(ni > 0, f"{name}: degenerate Y-Gram-Schmidt norm at {i}")
        e_tilde.append(v)
        Ye_tilde.append(Yv)
        N_sq.append(ni)

    M_W = [[Fraction(0)] * s for _ in range(s)]
    for i in range(s):
        coeff = Fraction(1) / (lam_sq[i] * N_sq[i])
        for p in range(s):
            for q in range(s):
                M_W[p][q] += coeff * Ye_tilde[i][p] * Ye_tilde[i][q]
    return M_W, lam_sq[0]


def quad_q(M: list[list[Fraction]], v: list[Fraction]) -> Fraction:
    s = len(v)
    acc = Fraction(0)
    for i in range(s):
        if v[i] == 0:
            continue
        acc += M[i][i] * v[i] * v[i]
        for j in range(i + 1, s):
            if v[j] != 0:
                acc += 2 * M[i][j] * v[i] * v[j]
    return acc


def d_pi() -> Decimal:
    # Machin's formula: pi = 16*atan(1/5) - 4*atan(1/239)
    def atan_inv(n: int) -> Decimal:
        inv_n2 = Decimal(1) / Decimal(n * n)
        term = Decimal(1) / Decimal(n)
        total = term
        k = 1
        while True:
            term *= -inv_n2
            nxt = total + term / (2 * k + 1)
            if nxt == total:
                break
            total = nxt
            k += 1
        return total
    return 16 * atan_inv(5) - 4 * atan_inv(239)


def d_cos_sin(x: Decimal, pi_val: Decimal) -> tuple[Decimal, Decimal]:
    two_pi = 2 * pi_val
    r = x % two_pi
    if r > pi_val:
        r -= two_pi
    r2 = r * r
    c_term = Decimal(1)
    s_term = r
    c_sum = c_term
    s_sum = s_term
    k = 1
    while True:
        c_term = -c_term * r2 / Decimal((2 * k - 1) * (2 * k))
        s_term = -s_term * r2 / Decimal((2 * k) * (2 * k + 1))
        nc = c_sum + c_term
        ns = s_sum + s_term
        if nc == c_sum and ns == s_sum:
            break
        c_sum, s_sum = nc, ns
        k += 1
    return c_sum, s_sum


def d_frac(q: Fraction) -> Decimal:
    return Decimal(q.numerator) / Decimal(q.denominator)


def c_add(a: tuple[Decimal, Decimal], b: tuple[Decimal, Decimal]) -> tuple[Decimal, Decimal]:
    return (a[0] + b[0], a[1] + b[1])


def c_sub(a: tuple[Decimal, Decimal], b: tuple[Decimal, Decimal]) -> tuple[Decimal, Decimal]:
    return (a[0] - b[0], a[1] - b[1])


def c_mul(a: tuple[Decimal, Decimal], b: tuple[Decimal, Decimal]) -> tuple[Decimal, Decimal]:
    return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])


def c_scale(a: tuple[Decimal, Decimal], r: Decimal) -> tuple[Decimal, Decimal]:
    return (a[0] * r, a[1] * r)


def c_abs(a: tuple[Decimal, Decimal]) -> Decimal:
    return (a[0] * a[0] + a[1] * a[1]).sqrt()


def c_exp_i_pi(q: Fraction, j: int, pi_val: Decimal) -> tuple[Decimal, Decimal]:
    sc = q * (1 << j)
    # Reduce mod 2 exactly in Fraction
    k2 = sc.numerator // (2 * sc.denominator)
    red = sc - 2 * k2
    ang = d_frac(red) * pi_val
    return d_cos_sin(ang, pi_val)


def c_sqrt_lock(
    G: tuple[Decimal, Decimal],
    hint: tuple[Decimal, Decimal],
    require_inv4: bool,
) -> tuple[Decimal, Decimal]:
    mag = c_abs(G)
    require(mag > 0, "sqrt_lock: G is zero")
    hmag = c_abs(hint)
    require(hmag > 0, "sqrt_lock: hint is zero")
    if G[0] >= 0:
        re = ((mag + G[0]) / 2).sqrt()
        im = G[1] / (2 * re) if re != 0 else Decimal(0)
    else:
        im = ((mag - G[0]) / 2).sqrt()
        if G[1] < 0:
            im = -im
        re = G[1] / (2 * im) if im != 0 else Decimal(0)
    w = (re, im)
    dot = w[0] * hint[0] + w[1] * hint[1]
    if dot < 0:
        w = (-w[0], -w[1])
        dot = -dot
    require(dot > 0, "sqrt_lock: ambiguous 90-deg boundary")
    if require_inv4:
        require(
            dot >= Decimal("0.75") * c_abs(w) * hmag,
            f"Invariant (iv) failed: dot/(|w||h|) = {dot / (c_abs(w) * hmag)}",
        )
    return w


# ---------------------------------------------------------------------------
# Rigorous Outward-Rounded Real/Complex Ball Arithmetic (Zero-TCB Decimal)
# ---------------------------------------------------------------------------
# RBall = (mid, rad) with exact value in [mid - rad, mid + rad], rad >= 0.
# CBall = (re_mid, re_rad, im_mid, im_rad) with re in [re_mid +- re_rad],
#         im in [im_mid +- im_rad], re_rad >= 0, im_rad >= 0.

RBall = tuple[Decimal, Decimal]
CBall = tuple[Decimal, Decimal, Decimal, Decimal]


class BallCtx:
    """Directed-rounding Decimal interval/ball engine for certified Stage-2 replay."""

    def __init__(self, prec: int) -> None:
        self.prec = prec
        self.near = decimal.Context(prec=prec, rounding=decimal.ROUND_HALF_EVEN)
        self.fl = decimal.Context(prec=prec, rounding=decimal.ROUND_FLOOR)
        self.ce = decimal.Context(prec=prec, rounding=decimal.ROUND_CEILING)
        self.hi_prec = prec + 24
        self.hi = decimal.Context(prec=self.hi_prec, rounding=decimal.ROUND_HALF_EVEN)
        # Conservative relative guard > 10 * ulp at working precision for transcendental ops
        self.trans_rel_eps = Decimal(10) ** (-(prec - 4))
        self.one_m_eps = self.fl.subtract(Decimal(1), self.trans_rel_eps)
        self.one_p_eps = self.ce.add(Decimal(1), self.trans_rel_eps)
        self.etiny_pos = self.near.next_plus(Decimal(0))
        require(self.etiny_pos > 0 and self.etiny_pos.is_finite(), "Invalid Decimal etiny_pos")
        self.pi_ball = self._compute_pi_ball()
        with decimal.localcontext(self.hi):
            self.pi_hi = d_pi()

    def _from_interval(self, lo: Decimal, hi: Decimal) -> RBall:
        require(lo.is_finite() and hi.is_finite() and lo <= hi, f"Invalid interval [{lo}, {hi}]")
        mid = self.near.multiply(self.near.add(lo, hi), Decimal("0.5"))
        r1 = self.ce.subtract(hi, mid)
        r2 = self.ce.subtract(mid, lo)
        rad = r1 if r1 >= r2 else r2
        if rad < 0:
            rad = Decimal(0)
        return (mid, rad)

    def r_sqrt_lo(self, x: Decimal) -> Decimal:
        """Rigorous lower bound s >= 0 with s^2 <= x (independent of Decimal.sqrt rounding)."""
        require(x.is_finite() and x >= 0, f"r_sqrt_lo invalid input {x}")
        if x == 0:
            return Decimal(0)
        s = self.near.sqrt(x)
        while self.ce.multiply(s, s) > x:
            s = self.near.next_minus(s)
            if s <= 0:
                return Decimal(0)
        return s

    def r_sqrt_hi(self, x: Decimal) -> Decimal:
        """Rigorous upper bound s >= 0 with s^2 >= x (independent of Decimal.sqrt rounding)."""
        require(x.is_finite() and x >= 0, f"r_sqrt_hi invalid input {x}")
        if x == 0:
            return Decimal(0)
        s = self.near.sqrt(x)
        if s == 0:
            s = self.etiny_pos
        while self.fl.multiply(s, s) < x:
            s = self.near.next_plus(s)
            require(s.is_finite(), f"r_sqrt_hi overflow for {x}")
        return s

    def _exp_lo(self, x: Decimal) -> Decimal:
        """Rigorous outward lower bound <= exp(x), explicitly handling underflow/overflow."""
        require(x.is_finite(), f"_exp_lo non-finite {x}")
        ctx = self.near.copy()
        ctx.clear_flags()
        v = ctx.exp(x)
        require(
            v.is_finite() and not ctx.flags[decimal.Overflow] and not ctx.flags[decimal.InvalidOperation],
            f"_exp_lo overflow/invalid for x={x}",
        )
        if ctx.flags[decimal.Underflow] or ctx.flags[decimal.Subnormal] or v <= 0:
            return Decimal(0)
        v1 = self.near.next_minus(self.near.next_minus(v))
        return v1 if v1 > 0 else Decimal(0)

    def _exp_hi(self, x: Decimal) -> Decimal:
        """Rigorous outward upper bound >= exp(x); strictly positive even on underflow."""
        require(x.is_finite(), f"_exp_hi non-finite {x}")
        ctx = self.near.copy()
        ctx.clear_flags()
        v = ctx.exp(x)
        require(
            v.is_finite() and not ctx.flags[decimal.Overflow] and not ctx.flags[decimal.InvalidOperation],
            f"_exp_hi overflow/invalid for x={x}",
        )
        if v <= 0:
            # True exp(x) > 0 underflowed to 0 => strictly bounded above by smallest positive subnormal.
            return self.etiny_pos
        v1 = self.near.next_plus(self.near.next_plus(v))
        require(v1.is_finite(), f"_exp_hi neighbor overflow for x={x}")
        return v1

    def _compute_pi_ball(self) -> RBall:
        # Machin's formula pi = 16*atan(1/5) - 4*atan(1/239) with alternating upper/lower bounds
        # computed in high precision and enclosed with directed rounding.
        def atan_bounds(q: int) -> tuple[Decimal, Decimal]:
            # Need q^(-(2k+1)) < 10^{-(hi_prec + 4)}
            k_max = int(math.ceil(((self.hi_prec + 6) * math.log(10) / math.log(q) - 1) / 2)) + 2
            if k_max % 2 == 1:
                k_max += 1  # even => upper bound, k_max - 1 odd => lower bound
            # Use exact rational or high-precision alternating sum with explicit truncation bound
            ctx_fl_hi = decimal.Context(prec=self.hi_prec + 8, rounding=decimal.ROUND_FLOOR)
            ctx_ce_hi = decimal.Context(prec=self.hi_prec + 8, rounding=decimal.ROUND_CEILING)
            inv_q2_lo = ctx_fl_hi.divide(Decimal(1), Decimal(q * q))
            inv_q2_hi = ctx_ce_hi.divide(Decimal(1), Decimal(q * q))
            p_lo = ctx_fl_hi.divide(Decimal(1), Decimal(q))
            p_hi = ctx_ce_hi.divide(Decimal(1), Decimal(q))
            s_lo = Decimal(0)
            s_hi = Decimal(0)
            for k in range(k_max + 1):
                denom = Decimal(2 * k + 1)
                t_lo = ctx_fl_hi.divide(p_lo, denom)
                t_hi = ctx_ce_hi.divide(p_hi, denom)
                if k % 2 == 0:
                    s_lo = ctx_fl_hi.add(s_lo, t_lo)
                    s_hi = ctx_ce_hi.add(s_hi, t_hi)
                else:
                    s_lo = ctx_fl_hi.subtract(s_lo, t_hi)
                    s_hi = ctx_ce_hi.subtract(s_hi, t_lo)
                if k < k_max:
                    p_lo = ctx_fl_hi.multiply(p_lo, inv_q2_lo)
                    p_hi = ctx_ce_hi.multiply(p_hi, inv_q2_hi)
            # Last included term has even k = k_max (positive), so exact atan <= s_hi and
            # exact atan >= s_lo - (next positive-magnitude term at k_max + 1)
            rem_ub = ctx_ce_hi.divide(ctx_ce_hi.multiply(p_hi, inv_q2_hi), Decimal(2 * k_max + 3))
            s_lo = ctx_fl_hi.subtract(s_lo, rem_ub)
            return self.fl.plus(s_lo), self.ce.plus(s_hi)

        a5_lo, a5_hi = atan_bounds(5)
        a239_lo, a239_hi = atan_bounds(239)
        pi_lo = self.fl.subtract(self.fl.multiply(Decimal(16), a5_lo), self.ce.multiply(Decimal(4), a239_hi))
        pi_hi = self.ce.subtract(self.ce.multiply(Decimal(16), a5_hi), self.fl.multiply(Decimal(4), a239_lo))
        return self._from_interval(pi_lo, pi_hi)

    def r_from_frac(self, q: Fraction) -> RBall:
        lo = self.fl.divide(Decimal(q.numerator), Decimal(q.denominator))
        hi = self.ce.divide(Decimal(q.numerator), Decimal(q.denominator))
        return self._from_interval(lo, hi)

    def r_from_dec(self, x: Decimal) -> RBall:
        lo = self.fl.plus(x)
        hi = self.ce.plus(x)
        return self._from_interval(lo, hi)

    def r_bounds(self, x: RBall) -> tuple[Decimal, Decimal]:
        return (self.fl.subtract(x[0], x[1]), self.ce.add(x[0], x[1]))

    def r_add(self, a: RBall, b: RBall) -> RBall:
        a_lo, a_hi = self.r_bounds(a)
        b_lo, b_hi = self.r_bounds(b)
        return self._from_interval(self.fl.add(a_lo, b_lo), self.ce.add(a_hi, b_hi))

    def r_sub(self, a: RBall, b: RBall) -> RBall:
        a_lo, a_hi = self.r_bounds(a)
        b_lo, b_hi = self.r_bounds(b)
        return self._from_interval(self.fl.subtract(a_lo, b_hi), self.ce.subtract(a_hi, b_lo))

    def r_neg(self, a: RBall) -> RBall:
        return (a[0].copy_negate(), a[1])

    def r_mul(self, a: RBall, b: RBall) -> RBall:
        a_lo, a_hi = self.r_bounds(a)
        b_lo, b_hi = self.r_bounds(b)
        p1_lo = self.fl.multiply(a_lo, b_lo)
        p2_lo = self.fl.multiply(a_lo, b_hi)
        p3_lo = self.fl.multiply(a_hi, b_lo)
        p4_lo = self.fl.multiply(a_hi, b_hi)
        p1_hi = self.ce.multiply(a_lo, b_lo)
        p2_hi = self.ce.multiply(a_lo, b_hi)
        p3_hi = self.ce.multiply(a_hi, b_lo)
        p4_hi = self.ce.multiply(a_hi, b_hi)
        return self._from_interval(min(p1_lo, p2_lo, p3_lo, p4_lo), max(p1_hi, p2_hi, p3_hi, p4_hi))

    def r_exp(self, a: RBall) -> RBall:
        a_lo, a_hi = self.r_bounds(a)
        e_lo = self._exp_lo(a_lo)
        e_hi = self._exp_hi(a_hi)
        return self._from_interval(e_lo, e_hi)

    def r_cos_sin(self, ang: RBall) -> tuple[RBall, RBall]:
        # Evaluate midpoint cos/sin in hi_prec using hi_prec pi; |cos'|, |sin'| <= 1
        # bounds variation over +-ang[1], plus explicit range-reduction guard.
        with decimal.localcontext(self.hi):
            c_m, s_m = d_cos_sin(ang[0], self.pi_hi)
        ang_abs = ang[0].copy_abs()
        red_err = self.ce.multiply(ang_abs, Decimal(10) ** (-(self.hi_prec - 8)))
        var_ub = self.ce.add(self.ce.add(ang[1], self.trans_rel_eps), red_err)
        c_lo = self.fl.subtract(self.fl.plus(c_m), var_ub)
        c_hi = self.ce.add(self.ce.plus(c_m), var_ub)
        s_lo = self.fl.subtract(self.fl.plus(s_m), var_ub)
        s_hi = self.ce.add(self.ce.plus(s_m), var_ub)
        if c_lo < -1:
            c_lo = Decimal(-1)
        if c_hi > 1:
            c_hi = Decimal(1)
        if s_lo < -1:
            s_lo = Decimal(-1)
        if s_hi > 1:
            s_hi = Decimal(1)
        return (self._from_interval(c_lo, c_hi), self._from_interval(s_lo, s_hi))

    def cb_zero(self) -> CBall:
        z = Decimal(0)
        return (z, z, z, z)

    def cb_add(self, a: CBall, b: CBall) -> CBall:
        re = self.r_add((a[0], a[1]), (b[0], b[1]))
        im = self.r_add((a[2], a[3]), (b[2], b[3]))
        return (re[0], re[1], im[0], im[1])

    def cb_sub(self, a: CBall, b: CBall) -> CBall:
        re = self.r_sub((a[0], a[1]), (b[0], b[1]))
        im = self.r_sub((a[2], a[3]), (b[2], b[3]))
        return (re[0], re[1], im[0], im[1])

    def cb_neg(self, a: CBall) -> CBall:
        return (a[0].copy_negate(), a[1], a[2].copy_negate(), a[3])

    def cb_mul(self, a: CBall, b: CBall) -> CBall:
        ar, ai = (a[0], a[1]), (a[2], a[3])
        br, bi = (b[0], b[1]), (b[2], b[3])
        re = self.r_sub(self.r_mul(ar, br), self.r_mul(ai, bi))
        im = self.r_add(self.r_mul(ar, bi), self.r_mul(ai, br))
        return (re[0], re[1], im[0], im[1])

    def cb_scale_r(self, a: CBall, s: RBall) -> CBall:
        re = self.r_mul((a[0], a[1]), s)
        im = self.r_mul((a[2], a[3]), s)
        return (re[0], re[1], im[0], im[1])

    def cb_add_err(self, a: CBall, err: Decimal) -> CBall:
        require(err >= 0 and err.is_finite(), f"cb_add_err: invalid err {err}")
        return (a[0], self.ce.add(a[1], err), a[2], self.ce.add(a[3], err))

    def cb_abs_bounds(self, a: CBall) -> tuple[Decimal, Decimal]:
        """Return rigorous (lb, ub) with lb <= |z| <= ub for all z in ball a."""
        r_lo, r_hi = self.r_bounds((a[0], a[1]))
        i_lo, i_hi = self.r_bounds((a[2], a[3]))
        r_min = Decimal(0) if (r_lo <= 0 <= r_hi) else min(r_lo.copy_abs(), r_hi.copy_abs())
        i_min = Decimal(0) if (i_lo <= 0 <= i_hi) else min(i_lo.copy_abs(), i_hi.copy_abs())
        r_max = max(r_lo.copy_abs(), r_hi.copy_abs())
        i_max = max(i_lo.copy_abs(), i_hi.copy_abs())
        lb_sq = self.fl.add(self.fl.multiply(r_min, r_min), self.fl.multiply(i_min, i_min))
        ub_sq = self.ce.add(self.ce.multiply(r_max, r_max), self.ce.multiply(i_max, i_max))
        return (self.r_sqrt_lo(lb_sq), self.r_sqrt_hi(ub_sq))

    def cb_exp_neg_pi_tau(self, tau_c: CBall, gap: Fraction) -> CBall:
        """Rigorous ball enclosure of exp(-pi * tau_c * gap) for complex ball tau_c and rational gap >= 0."""
        g_pi = self.r_mul(self.r_from_frac(gap), self.pi_ball)
        re_arg = self.r_neg(self.r_mul((tau_c[0], tau_c[1]), g_pi))
        mag = self.r_exp(re_arg)
        if tau_c[2] == 0 and tau_c[3] == 0:
            return (mag[0], mag[1], Decimal(0), Decimal(0))
        im_arg = self.r_neg(self.r_mul((tau_c[2], tau_c[3]), g_pi))
        cb_c, cb_s = self.r_cos_sin(im_arg)
        return self.cb_scale_r((cb_c[0], cb_c[1], cb_s[0], cb_s[1]), mag)

    def cb_exp_i_pi(self, q: Fraction, j: int) -> CBall:
        sc = q * (1 << j)
        k2 = sc.numerator // (2 * sc.denominator)
        red = sc - 2 * k2
        ang = self.r_mul(self.r_from_frac(red), self.pi_ball)
        cb_c, cb_s = self.r_cos_sin(ang)
        return (cb_c[0], cb_c[1], cb_s[0], cb_s[1])

    def cb_div(self, num: CBall, den: CBall) -> CBall:
        """Centered-form rigorous complex ball division (matches Arb acb_div tightness)."""
        den_lb, _ = self.cb_abs_bounds(den)
        require(den_lb > 0, "cb_div: denominator ball contains zero")
        # Midpoint quotient q0 in high precision
        with decimal.localcontext(self.hi):
            q0_re, q0_im = c_div((num[0], num[2]), (den[0], den[2]))
        q0_r = self.near.plus(q0_re)
        q0_i = self.near.plus(q0_im)
        q0_ball: CBall = (q0_r, Decimal(0), q0_i, Decimal(0))
        # Exact residual res = num - q0 * den; |num/den - q0| <= |res|_ub / |den|_lb
        res = self.cb_sub(num, self.cb_mul(q0_ball, den))
        _, res_ub = self.cb_abs_bounds(res)
        rad = self.ce.divide(res_ub, den_lb)
        return (q0_r, rad, q0_i, rad)

    def cb_sqrt_lock(
        self,
        G: CBall,
        hint: tuple[Decimal, Decimal],
        require_inv4: bool,
        center: CBall | None = None,
    ) -> CBall:
        """Rigorous sign-locked complex ball square root.
        Uses exact sharp bound |sqrt(w0^2 + delta) - w0| <= |w0| - sqrt(|w0|^2 - R)
        whenever R < |w0|^2, and certifies unique branch sign across the ENTIRE output ball."""
        # Midpoint w0 in high precision
        with decimal.localcontext(self.hi):
            w0_re, w0_im = c_sqrt_lock((G[0], G[2]), hint, require_inv4)
        w0_r = self.near.plus(w0_re)
        w0_i = self.near.plus(w0_im)
        w0_ball: CBall = (w0_r, Decimal(0), w0_i, Decimal(0))
        # Rigorous residual G - w0^2 (includes BOTH G's radius AND w0 rounding error)
        res = self.cb_sub(G, self.cb_mul(w0_ball, w0_ball))
        _, R_ub = self.cb_abs_bounds(res)
        w0_sq_lb = self.fl.add(self.fl.multiply(w0_r, w0_r), self.fl.multiply(w0_i, w0_i))
        w0_abs_lb = self.r_sqrt_lo(w0_sq_lb)
        require(w0_sq_lb > R_ub and w0_abs_lb > 0, "cb_sqrt_lock: radicand ball contains zero (branch point inside ball)")
        inner_lb = self.r_sqrt_lo(self.fl.subtract(w0_sq_lb, R_ub))
        denom_lb = self.fl.add(w0_abs_lb, inner_lb)
        require(denom_lb > 0, "cb_sqrt_lock: degenerate sqrt denominator")
        r_w = self.ce.divide(R_ub, denom_lb)
        out: CBall = (w0_r, r_w, w0_i, r_w)

        # Certify sign lock across the ENTIRE output ball (not merely its midpoint!)
        # A midpoint suffices to select a candidate. For continuation verify
        # its sign against the entire certified center enclosure.
        if center is None:
            h_r, h_i = self.r_from_dec(hint[0]), self.r_from_dec(hint[1])
        else:
            h_r, h_i = (center[0], center[1]), (center[2], center[3])
        h_abs_lb, h_abs_ub = self.cb_abs_bounds((h_r[0], h_r[1], h_i[0], h_i[1]))
        require(h_abs_lb > 0, "cb_sqrt_lock: zero hint")
        dot_ball = self.r_add(self.r_mul((w0_r, r_w), h_r), self.r_mul((w0_i, r_w), h_i))
        dot_lb, _ = self.r_bounds(dot_ball)
        require(dot_lb > 0, "cb_sqrt_lock: output ball straddles 90-deg branch boundary")
        if require_inv4:
            _, w_abs_ub = self.cb_abs_bounds(out)
            rhs_ub = self.ce.multiply(Decimal("0.75"), self.ce.multiply(w_abs_ub, h_abs_ub))
            require(
                dot_lb >= rhs_ub,
                f"cb_sqrt_lock: Invariant (iv) fails on output ball (dot_lb={dot_lb} < 0.75*|w|*|h|={rhs_ub})",
            )
        return out

    def top_tail_bound_ub(
        self, s: int, J: int, tau_lb: Decimal, delta_min: Fraction, lam1_sq: Fraction
    ) -> Decimal:
        """Rigorous upper bound on the top-level truncation tail using directed rounding."""
        require(J >= 0 and tau_lb > 0 and lam1_sq > 0 and delta_min >= 0, "Invalid top_tail_bound_ub args")
        scale_lo = self.fl.multiply(self.fl.plus(tau_lb), Decimal(1 << J))
        pi_lo, _ = self.r_bounds(self.pi_ball)
        dm_lo, _ = self.r_bounds(self.r_from_frac(delta_min))
        l1_lo, _ = self.r_bounds(self.r_from_frac(lam1_sq))
        # -pi * scale * delta_min <= -(pi_lo * scale_lo * dm_lo)
        exp1_arg_ub = self.fl.multiply(self.fl.multiply(pi_lo, scale_lo), dm_lo).copy_negate()
        t1_ub = self.ce.multiply(Decimal(1 << s), self._exp_hi(exp1_arg_ub))
        c_lam_lo = self.fl.multiply(self.fl.multiply(pi_lo, scale_lo), l1_lo)
        require(c_lam_lo > 0, "top_tail_bound_ub: c_lam_lo <= 0")
        t2_ub = Decimal(0)
        r = 2
        while r <= 200000:
            arg_ub = self.fl.multiply(c_lam_lo, Decimal((r - 1) * (r - 1))).copy_negate()
            term_ub = self.ce.multiply(
                Decimal(2 * r) ** s,
                self._exp_hi(arg_ub),
            )
            t2_ub = self.ce.add(t2_ub, term_ub)
            # Upper bound on next ratio ((r+1)/r)^s * exp(-c_lam_lo * (2r-1))
            r_step = self.ce.divide(Decimal(r + 1), Decimal(r))
            r_pow = Decimal(1)
            for _ in range(s):
                r_pow = self.ce.multiply(r_pow, r_step)
            ratio_ub = self.ce.multiply(
                r_pow,
                self._exp_hi(self.fl.multiply(c_lam_lo, Decimal(2 * r - 1)).copy_negate()),
            )
            if ratio_ub < Decimal("0.5"):
                # Exact outward geometric remainder: sum_{k>=1} term_ub * ratio_ub^k
                # = term_ub * ratio_ub / (1 - ratio_ub), strictly valid since shell ratios decrease with r.
                denom_lo = self.fl.subtract(Decimal(1), ratio_ub)
                require(denom_lo > 0, "top_tail_bound_ub: 1 - ratio_ub <= 0")
                rem_ub = self.ce.divide(self.ce.multiply(term_ub, ratio_ub), denom_lo)
                cur_tot = self.ce.add(t1_ub, t2_ub)
                if rem_ub <= self.fl.multiply(cur_tot, Decimal("1e-12")):
                    return self.ce.add(cur_tot, rem_ub)
            r += 1
        raise VerificationError("top_tail_bound_ub did not converge")

    def shell_E_ub(self, s: int, c_lo: Decimal) -> Decimal:
        """Rigorous upper bound on sum_{r>=1} (2r)^s exp(-pi c_lo (r-1)^2)."""
        require(c_lo > 0, f"shell_E_ub requires c_lo > 0, got {c_lo}")
        pi_lo, _ = self.r_bounds(self.pi_ball)
        c_pi_lo = self.fl.multiply(pi_lo, c_lo)
        total = Decimal(1 << s)
        r = 2
        while r <= 200000:
            arg_ub = self.fl.multiply(c_pi_lo, Decimal((r - 1) * (r - 1))).copy_negate()
            term_ub = self.ce.multiply(
                Decimal(2 * r) ** s,
                self._exp_hi(arg_ub),
            )
            total = self.ce.add(total, term_ub)
            r_step = self.ce.divide(Decimal(r + 1), Decimal(r))
            r_pow = Decimal(1)
            for _ in range(s):
                r_pow = self.ce.multiply(r_pow, r_step)
            ratio_ub = self.ce.multiply(
                r_pow,
                self._exp_hi(self.fl.multiply(c_pi_lo, Decimal(2 * r - 1)).copy_negate()),
            )
            if ratio_ub < Decimal("0.5") and term_ub <= self.fl.multiply(total, Decimal("1e-12")):
                return self.ce.add(total, term_ub)
            r += 1
        raise VerificationError("BallCtx.shell_E_ub did not converge")


def naive_double_step_ball_complex(
    bc: BallCtx,
    g0: list[CBall],
    gz: list[CBall] | None,
    d0: list[Fraction],
    dz: list[Fraction] | None,
    tau_c: CBall,
) -> tuple[list[CBall], list[CBall] | None]:
    """Rigorous outward-rounded O(4^s) complex-tau doubling for Stage-1 ball replay."""
    n = len(g0)
    G0: list[CBall] = []
    for a in range(n):
        acc = bc.cb_zero()
        for c in range(n):
            gap = d0[a ^ c] + d0[c] - d0[a]
            require(gap >= 0, f"Parallelogram inequality violated at a={a}, c={c}: {gap}")
            prod = bc.cb_mul(g0[a ^ c], g0[c])
            if gap != 0:
                prod = bc.cb_mul(prod, bc.cb_exp_neg_pi_tau(tau_c, gap))
            acc = bc.cb_add(acc, prod)
        G0.append(acc)
    if gz is None or dz is None:
        return G0, None
    Gz: list[CBall] = []
    for a in range(n):
        acc = bc.cb_zero()
        for c in range(n):
            gap = dz[a ^ c] + d0[c] - dz[a]
            require(gap >= 0, f"Shifted parallelogram inequality violated at a={a}, c={c}: {gap}")
            prod = bc.cb_mul(gz[a ^ c], g0[c])
            if gap != 0:
                prod = bc.cb_mul(prod, bc.cb_exp_neg_pi_tau(tau_c, gap))
            acc = bc.cb_add(acc, prod)
        Gz.append(acc)
    return G0, Gz


def naive_aux_double_step_ball_complex(
    bc: BallCtx,
    g0: list[CBall],
    gm: list[CBall],
    d0: list[Fraction],
    dm: list[Fraction],
    tau_c: CBall,
) -> list[CBall]:
    n = len(g0)
    out: list[CBall] = []
    for a in range(n):
        acc = bc.cb_zero()
        for c in range(n):
            gap = dm[a ^ c] + d0[c] - dm[a]
            require(gap >= 0, f"Aux doubling parallelogram inequality violated at a={a}, c={c}: {gap}")
            prod = bc.cb_mul(gm[a ^ c], g0[c])
            if gap != 0:
                prod = bc.cb_mul(prod, bc.cb_exp_neg_pi_tau(tau_c, gap))
            acc = bc.cb_add(acc, prod)
        out.append(acc)
    return out


def naive_aux_addition_div_ball_complex(
    bc: BallCtx,
    g_L: list[CBall],
    g_R: list[CBall],
    g_den: list[CBall],
    d_L: list[Fraction],
    d_R: list[Fraction],
    d_T: list[Fraction],
    d_D: list[Fraction],
    tau_c: CBall,
) -> list[CBall]:
    n = len(g_L)
    out: list[CBall] = []
    for a in range(n):
        acc = bc.cb_zero()
        for c in range(n):
            gamma = 2 * d_L[c] + 2 * d_R[a ^ c] - d_T[a] - d_D[a]
            require(gamma >= 0, f"6-point addition gap violated at a={a}, c={c}: {gamma}")
            prod = bc.cb_mul(g_L[c], g_R[a ^ c])
            if gamma != 0:
                prod = bc.cb_mul(prod, bc.cb_exp_neg_pi_tau(tau_c, gamma))
            acc = bc.cb_add(acc, prod)
        out.append(bc.cb_div(acc, g_den[a]))
    return out


def eval_leading_ball(
    bc: BallCtx, q_phase: list[Fraction], j: int, shifted: bool, tail_ubs: list[Decimal]
) -> list[CBall]:
    out: list[CBall] = []
    for a, qp in enumerate(q_phase):
        if not shifted and a == 0:
            z: CBall = (Decimal(1), Decimal(0), Decimal(0), Decimal(0))
        else:
            z = bc.cb_exp_i_pi(qp, j)
            if not shifted:
                z = bc.cb_scale_r(z, (Decimal(2), Decimal(0)))
        out.append(bc.cb_add_err(z, tail_ubs[a]))
    return out


def naive_double_step_ball(
    bc: BallCtx,
    g0: list[CBall],
    gz: list[CBall] | None,
    d0: list[Fraction],
    dz: list[Fraction] | None,
    tau_re: int,
) -> tuple[list[CBall], list[CBall] | None]:
    """Rigorous outward-rounded O(4^s) Stage-2 real-tau doubling."""
    n = len(g0)
    tau_b: RBall = (Decimal(tau_re), Decimal(0))
    G0: list[CBall] = []
    for a in range(n):
        acc = bc.cb_zero()
        for c in range(n):
            gap = d0[a ^ c] + d0[c] - d0[a]
            require(gap >= 0, f"Parallelogram inequality violated at a={a}, c={c}: {gap}")
            prod = bc.cb_mul(g0[a ^ c], g0[c])
            if gap != 0:
                g_b = bc.r_mul(bc.r_from_frac(gap), bc.pi_ball)
                mag = bc.r_exp(bc.r_neg(bc.r_mul(tau_b, g_b)))
                prod = bc.cb_scale_r(prod, mag)
            acc = bc.cb_add(acc, prod)
        G0.append(acc)
    if gz is None or dz is None:
        return G0, None
    Gz: list[CBall] = []
    for a in range(n):
        acc = bc.cb_zero()
        for c in range(n):
            gap = dz[a ^ c] + d0[c] - dz[a]
            require(gap >= 0, f"Shifted parallelogram inequality violated at a={a}, c={c}: {gap}")
            prod = bc.cb_mul(gz[a ^ c], g0[c])
            if gap != 0:
                g_b = bc.r_mul(bc.r_from_frac(gap), bc.pi_ball)
                mag = bc.r_exp(bc.r_neg(bc.r_mul(tau_b, g_b)))
                prod = bc.cb_scale_r(prod, mag)
            acc = bc.cb_add(acc, prod)
        Gz.append(acc)
    return G0, Gz


def naive_aux_double_step_ball(
    bc: BallCtx,
    g0: list[CBall],
    gm: list[CBall],
    d0: list[Fraction],
    dm: list[Fraction],
    tau_re: int,
) -> list[CBall]:
    n = len(g0)
    tau_b: RBall = (Decimal(tau_re), Decimal(0))
    out: list[CBall] = []
    for a in range(n):
        acc = bc.cb_zero()
        for c in range(n):
            gap = dm[a ^ c] + d0[c] - dm[a]
            require(gap >= 0, f"Aux doubling parallelogram inequality violated at a={a}, c={c}: {gap}")
            prod = bc.cb_mul(gm[a ^ c], g0[c])
            if gap != 0:
                g_b = bc.r_mul(bc.r_from_frac(gap), bc.pi_ball)
                mag = bc.r_exp(bc.r_neg(bc.r_mul(tau_b, g_b)))
                prod = bc.cb_scale_r(prod, mag)
            acc = bc.cb_add(acc, prod)
        out.append(acc)
    return out


def naive_aux_addition_div_ball(
    bc: BallCtx,
    g_L: list[CBall],
    g_R: list[CBall],
    g_den: list[CBall],
    d_L: list[Fraction],
    d_R: list[Fraction],
    d_T: list[Fraction],
    d_D: list[Fraction],
    tau_re: int,
) -> list[CBall]:
    n = len(g_L)
    tau_b: RBall = (Decimal(tau_re), Decimal(0))
    out: list[CBall] = []
    for a in range(n):
        acc = bc.cb_zero()
        for c in range(n):
            gamma = 2 * d_L[c] + 2 * d_R[a ^ c] - d_T[a] - d_D[a]
            require(gamma >= 0, f"6-point addition gap violated at a={a}, c={c}: {gamma}")
            prod = bc.cb_mul(g_L[c], g_R[a ^ c])
            if gamma != 0:
                g_b = bc.r_mul(bc.r_from_frac(gamma), bc.pi_ball)
                mag = bc.r_exp(bc.r_neg(bc.r_mul(tau_b, g_b)))
                prod = bc.cb_scale_r(prod, mag)
            acc = bc.cb_add(acc, prod)
        out.append(bc.cb_div(acc, g_den[a]))
    return out


# ---------------------------------------------------------------------------
# Independent Theorem 2.2 bounds & naive O(4^s) doubling (zero FWHT/sparse!)
# ---------------------------------------------------------------------------

def shell_E_ub(s: int, c_val: Decimal, pi_val: Decimal) -> Decimal:
    require(c_val > 0, f"shell_E_ub requires c > 0, got {c_val}")
    c_pi = pi_val * c_val
    total = Decimal(1 << s)
    r = 2
    while r <= 200000:
        term = Decimal(2 * r) ** s * (-c_pi * Decimal((r - 1) * (r - 1))).exp()
        total += term
        ratio = (Decimal(r + 1) / Decimal(r)) ** s * (-c_pi * Decimal(2 * r - 1)).exp()
        if ratio < Decimal("0.5") and term <= total * Decimal("1e-12"):
            return total + term
        r += 1
    raise VerificationError("shell_E_ub did not converge")


def top_tail_bound(
    s: int, J: int, tau_lb: Decimal, delta_min: Fraction, lam1_sq: Fraction, pi_val: Decimal
) -> Decimal:
    require(J >= 0 and tau_lb > 0 and lam1_sq > 0 and delta_min >= 0, "Invalid top_tail_bound args")
    scale = tau_lb * Decimal(1 << J)
    t1 = Decimal(1 << s) * (-pi_val * scale * d_frac(delta_min)).exp()
    c_lam = pi_val * scale * d_frac(lam1_sq)
    t2 = Decimal(0)
    r = 2
    while r <= 200000:
        term = Decimal(2 * r) ** s * (-c_lam * Decimal((r - 1) * (r - 1))).exp()
        t2 += term
        ratio = (Decimal(r + 1) / Decimal(r)) ** s * (-c_lam * Decimal(2 * r - 1)).exp()
        if ratio < Decimal("0.5") and term <= (t1 + t2) * Decimal("1e-12"):
            return t1 + t2 + term
        r += 1
    raise VerificationError("top_tail_bound did not converge")


def verify_jhi_tail_lt_2negB(
    s: int, J_hi: int, delta_min: Fraction, lam1_sq: Fraction, B: int, pi_val: Decimal, label: str
) -> None:
    """Certify top_tail_bound(s, J_hi, 1, delta_min, lam1_sq) < 2^{-B}, safe even for B = 10^8."""
    require(delta_min > 0 and lam1_sq > 0, f"{label}: non-positive gap/lam1_sq")
    if B <= 4096:
        tb = top_tail_bound(s, J_hi, Decimal(1), delta_min, lam1_sq, pi_val)
        require(tb < Decimal(2) ** (-B), f"{label}: top_tail_bound(J_hi={J_hi})={tb} >= 2^-{B}")
        return
    # Exact log2 upper bound for huge B (avoids Decimal exponent underflow):
    # t1 = 2^s * exp(-pi * 2^J_hi * delta_min), t2 <= 2 * 4^s * exp(-pi * 2^J_hi * lam1_sq) when ratio < 1/2
    ln2 = Decimal(2).ln()
    scale = Decimal(1 << J_hi)
    min_exp = pi_val * scale * d_frac(min(delta_min, lam1_sq))
    log2_ub = Decimal(2 * s + 2) - min_exp / ln2
    require(log2_ub < Decimal(-B), f"{label}: log2(top_tail_bound(J_hi={J_hi})) <= {log2_ub} >= -{B}")


def naive_double_step(
    g0: list[tuple[Decimal, Decimal]],
    gz: list[tuple[Decimal, Decimal]] | None,
    d0: list[Fraction],
    dz: list[Fraction] | None,
    tau_c: tuple[Decimal, Decimal],
    pi_val: Decimal,
) -> tuple[list[tuple[Decimal, Decimal]], list[tuple[Decimal, Decimal]] | None]:
    """Completely naive O(4^s) direct normalized doubling — zero FWHT, zero sparse cutoffs."""
    n = len(g0)
    G0: list[tuple[Decimal, Decimal]] = []
    for a in range(n):
        acc = (Decimal(0), Decimal(0))
        for c in range(n):
            gap = d0[a ^ c] + d0[c] - d0[a]
            require(gap >= 0, f"Parallelogram inequality violated at a={a}, c={c}: {gap}")
            prod = c_mul(g0[a ^ c], g0[c])
            if gap != 0:
                g_d = d_frac(gap) * pi_val
                mag = (-tau_c[0] * g_d).exp()
                ang = -tau_c[1] * g_d
                cs, sn = d_cos_sin(ang, pi_val)
                prod = c_mul(prod, (mag * cs, mag * sn))
            acc = c_add(acc, prod)
        G0.append(acc)

    if gz is None or dz is None:
        return G0, None

    Gz: list[tuple[Decimal, Decimal]] = []
    for a in range(n):
        acc = (Decimal(0), Decimal(0))
        for c in range(n):
            gap = dz[a ^ c] + d0[c] - dz[a]
            require(gap >= 0, f"Shifted parallelogram inequality violated at a={a}, c={c}: {gap}")
            prod = c_mul(gz[a ^ c], g0[c])
            if gap != 0:
                g_d = d_frac(gap) * pi_val
                mag = (-tau_c[0] * g_d).exp()
                ang = -tau_c[1] * g_d
                cs, sn = d_cos_sin(ang, pi_val)
                prod = c_mul(prod, (mag * cs, mag * sn))
            acc = c_add(acc, prod)
        Gz.append(acc)
    return G0, Gz


def eval_leading(q_phase: list[Fraction], j: int, shifted: bool, pi_val: Decimal) -> list[tuple[Decimal, Decimal]]:
    out = []
    for a, qp in enumerate(q_phase):
        if not shifted and a == 0:
            out.append((Decimal(1), Decimal(0)))
        else:
            z = c_exp_i_pi(qp, j, pi_val)
            if not shifted:
                z = c_scale(z, Decimal(2))
            out.append(z)
    return out


def c_div(a: tuple[Decimal, Decimal], b: tuple[Decimal, Decimal]) -> tuple[Decimal, Decimal]:
    den = b[0] * b[0] + b[1] * b[1]
    require(den > 0, "c_div: division by zero")
    return ((a[0] * b[0] + a[1] * b[1]) / den, (a[1] * b[0] - a[0] * b[1]) / den)


def naive_aux_double_step(
    g0: list[tuple[Decimal, Decimal]],
    gm: list[tuple[Decimal, Decimal]],
    d0: list[Fraction],
    dm: list[Fraction],
    tau_c: tuple[Decimal, Decimal],
    pi_val: Decimal,
) -> list[tuple[Decimal, Decimal]]:
    """Naive O(4^s) shifted doubling G_m[a] = sum_c exp(-pi*tau_c*(dm[a^c]+d0[c]-dm[a])) gm[a^c] g0[c]."""
    n = len(g0)
    out: list[tuple[Decimal, Decimal]] = []
    for a in range(n):
        acc = (Decimal(0), Decimal(0))
        for c in range(n):
            gap = dm[a ^ c] + d0[c] - dm[a]
            require(gap >= 0, f"Aux doubling parallelogram inequality violated at a={a}, c={c}: {gap}")
            prod = c_mul(gm[a ^ c], g0[c])
            if gap != 0:
                g_d = d_frac(gap) * pi_val
                mag = (-tau_c[0] * g_d).exp()
                ang = -tau_c[1] * g_d
                cs, sn = d_cos_sin(ang, pi_val)
                prod = c_mul(prod, (mag * cs, mag * sn))
            acc = c_add(acc, prod)
        out.append(acc)
    return out


def naive_aux_addition_div(
    g_L: list[tuple[Decimal, Decimal]],
    g_R: list[tuple[Decimal, Decimal]],
    g_den: list[tuple[Decimal, Decimal]],
    d_L: list[Fraction],
    d_R: list[Fraction],
    d_T: list[Fraction],
    d_D: list[Fraction],
    tau_j: tuple[Decimal, Decimal],
    pi_val: Decimal,
) -> list[tuple[Decimal, Decimal]]:
    """Naive O(4^s) 6-point addition recovery:
       g_T[a] = (1/g_den[a]) * sum_c exp(-pi*tau_j*(2*d_L[c] + 2*d_R[a^c] - d_T[a] - d_D[a])) g_L[c] g_R[a^c]."""
    n = len(g_L)
    out: list[tuple[Decimal, Decimal]] = []
    for a in range(n):
        acc = (Decimal(0), Decimal(0))
        for c in range(n):
            gamma = 2 * d_L[c] + 2 * d_R[a ^ c] - d_T[a] - d_D[a]
            require(gamma >= 0, f"6-point addition gap violated at a={a}, c={c}: {gamma}")
            prod = c_mul(g_L[c], g_R[a ^ c])
            if gamma != 0:
                g_d = d_frac(gamma) * pi_val
                mag = (-tau_j[0] * g_d).exp()
                ang = -tau_j[1] * g_d
                cs, sn = d_cos_sin(ang, pi_val)
                prod = c_mul(prod, (mag * cs, mag * sn))
            acc = c_add(acc, prod)
        out.append(c_div(acc, g_den[a]))
    return out


def verify_aux_shift_certificate(
    cert: dict[str, Any],
    X_red: list[list[Fraction]],
    Y_red: list[list[Fraction]],
    u_prime: list[Fraction] | None,
    t_prime: list[Fraction] | None,
    d0_red: list[Fraction],
    dz_red: list[Fraction],
    red_to_orig: list[int],
    k_qp: list[int] | None,
    phi_qp_exp: Fraction,
    work_digits: int,
    pi_val: Decimal,
    skip_s2: bool,
    verbose: bool,
    allow_unverified_vr: bool = False,
) -> dict[str, Any]:
    s = req_int(cert["s"], "s", 1, MAX_RANK)
    B = req_int(cert["B"], "B", 1, MAX_PREC_BITS)
    shifted = req_bool(cert["shifted"], "shifted")
    n_cosets = 1 << s
    ax = cert["aux_shift"]
    require(isinstance(ax, dict), "aux_shift must be an object")
    is_unsh_z = req_bool(ax["is_unshifted_z"], "aux_shift.is_unshifted_z")
    n_act = req_int(ax["n_active"], "aux_shift.n_active", 2, 4)
    active_ms = [req_int(x, "aux_shift.active_ms", 0, 5) for x in ax["active_ms"]]
    J_seed = req_int(ax["J_seed"], "aux_shift.J_seed", 0, MAX_J)
    J_hi = req_int(ax["J_hi"], "aux_shift.J_hi", max(1, J_seed), MAX_J)
    require(n_act == (2 if is_unsh_z else 4), "aux_shift.n_active mismatch")
    require(active_ms == ([1, 2] if is_unsh_z else [1, 2, 4, 5]), "aux_shift.active_ms mismatch")
    if not shifted:
        require(is_unsh_z is True, "Unshifted certificate cannot have aux_shift.is_unshifted_z == False")
    elif is_unsh_z:
        require(u_prime is not None and t_prime is not None, "Missing u_prime/t_prime")
        require(all(x == 0 for x in u_prime) and all(x == 0 for x in t_prime), "is_unshifted_z with non-zero shift")
        require(dz_red == d0_red, "is_unshifted_z with dz_red != d0_red")

    # 2a. Verify Stage-0 base Voronoi minimality for d0_red (and dz_red if shifted) — ties allowed!
    bvor = ax["base_voronoi"]
    bvr = mat_i(bvor["vr"], expected_cols=s)
    bvr_norm, _, all_vr_complete = check_vr_valid(
        bvr, Y_red, s, "aux.base_voronoi", allow_unverified_vr=allow_unverified_vr
    )
    bv0 = mat_i(bvor["v0_0_doubled"], expected_rows=n_cosets, expected_cols=s)
    for a in range(n_cosets):
        vq = [Fraction(bv0[a][i], 2) for i in range(s)]
        for i in range(s):
            require((bv0[a][i] & 1) == ((a >> i) & 1), f"base v0_0 parity mismatch a={a}")
        require(quad_q(Y_red, vq) == d0_red[a], f"base d0_red[{a}] mismatch")
        Yv = [sum(Y_red[i][j] * vq[j] for j in range(s)) for i in range(s)]
        for r, u in enumerate(bvr):
            ex = bvr_norm[r] + 2 * sum(Yv[i] * u[i] for i in range(s))
            require(ex >= 0, f"base v0_0 minimality violated a={a} r={r}")
    if shifted:
        bvz = mat_i(bvor["v0_z_doubled"], expected_rows=n_cosets, expected_cols=s)
        require(t_prime is not None, "Missing t_prime")
        for a in range(n_cosets):
            v_raw = [Fraction(bvz[a][i], 2) for i in range(s)]
            for i in range(s):
                require((bvz[a][i] & 1) == ((a >> i) & 1), f"base v0_z parity mismatch a={a}")
            v_sh = [v_raw[i] - t_prime[i] for i in range(s)]
            require(quad_q(Y_red, v_sh) == dz_red[a], f"base dz_red[{a}] mismatch")
            Yv = [sum(Y_red[i][j] * v_sh[j] for j in range(s)) for i in range(s)]
            for r, u in enumerate(bvr):
                ex = bvr_norm[r] + 2 * sum(Yv[i] * u[i] for i in range(s))
                require(ex >= 0, f"base v0_z minimality violated a={a} r={r}")
    else:
        require(bvor.get("v0_z_doubled") is None, "Unshifted certificate unexpectedly contains aux_shift.base_voronoi.v0_z_doubled")

    lam1_sq = min(4 * d0_red[a] for a in range(1, n_cosets))
    require(lam1_sq > 0, "aux lam1_sq <= 0")

    # 2b. Verify all active shifted slots (exact shift relations + strict Voronoi gaps)
    slots = ax["slots"]
    require(isinstance(slots, list) and len(slots) == n_act, "aux_shift.slots wrong length")
    d_by_m: dict[int, list[Fraction]] = {0: d0_red, 3: dz_red if shifted else d0_red}
    gap_pc_by_slot: list[list[Fraction]] = []
    qX_by_slot: list[list[Fraction]] = []
    t_slots: list[list[Fraction]] = []
    u_slots: list[list[Fraction]] = []
    delta_min: Fraction | None = None

    for k, sl in enumerate(slots):
        require(req_int(sl["slot"], "slot", 0, 3) == k and req_int(sl["m_id"], "m_id", 0, 5) == active_ms[k], "slot/m_id mismatch")
        tm = vec_f(sl["t_m"], expected_len=s)
        um = vec_f(sl["u_m"], expected_len=s)
        t_slots.append(tm)
        u_slots.append(um)

        vor = sl["voronoi"]
        vr = mat_i(vor["vr"], expected_cols=s)
        vr_norm, _, slot_vr_ok = check_vr_valid(
            vr, Y_red, s, f"aux.slot[{k}]", allow_unverified_vr=allow_unverified_vr
        )
        all_vr_complete = all_vr_complete and slot_vr_ok
        vz = mat_i(vor["v0_z_doubled"], expected_rows=n_cosets, expected_cols=s)
        dz = vec_f(vor["dz"], expected_len=n_cosets)
        gap_z = F(vor["gap_z"])
        gap_z_pc = vec_f(vor["gap_z_per_coset"], expected_len=n_cosets)

        qXk: list[Fraction] = []
        min_gz: Fraction | None = None
        for a in range(n_cosets):
            v_raw = [Fraction(vz[a][i], 2) for i in range(s)]
            for i in range(s):
                require((vz[a][i] & 1) == ((a >> i) & 1), f"slot {k} parity mismatch a={a}")
            v_sh = [v_raw[i] - tm[i] for i in range(s)]
            require(quad_q(Y_red, v_sh) == dz[a], f"slot {k} dz[{a}] mismatch")
            qXk.append(quad_q(X_red, v_raw) + 2 * sum(v_raw[i] * um[i] for i in range(s)))
            Yv = [sum(Y_red[i][j] * v_sh[j] for j in range(s)) for i in range(s)]
            best_g: Fraction | None = None
            for r, u in enumerate(vr):
                ex = vr_norm[r] + 2 * sum(Yv[i] * u[i] for i in range(s))
                require(ex >= 0, f"slot {k} Voronoi minimality violated a={a} r={r}")
                if best_g is None or ex < best_g:
                    best_g = ex
            require(best_g == gap_z_pc[a] and best_g is not None and best_g > 0, f"slot {k} gap_z_pc[{a}] mismatch")
            if min_gz is None or best_g < min_gz:
                min_gz = best_g
        require(min_gz == gap_z and gap_z > 0, f"slot {k} gap_z mismatch or zero")
        if delta_min is None or gap_z < delta_min:
            delta_min = gap_z
        d_by_m[active_ms[k]] = dz
        gap_pc_by_slot.append(gap_z_pc)
        qX_by_slot.append(qXk)

    # Exact 6-point shift algebraic identities: t_2 = 2 t_1, t_4 = t' + t_1, t_5 = t' + 2 t_1
    require([2 * x for x in t_slots[0]] == t_slots[1], "Aux shift t_2 != 2 t_1")
    require([2 * x for x in u_slots[0]] == u_slots[1], "Aux shift u_2 != 2 u_1")
    if not is_unsh_z:
        require(t_prime is not None and u_prime is not None, "Missing t_prime/u_prime")
        require([t_prime[i] + t_slots[0][i] for i in range(s)] == t_slots[2], "Aux shift t_4 != t' + t_1")
        require([u_prime[i] + u_slots[0][i] for i in range(s)] == u_slots[2], "Aux shift u_4 != u' + u_1")
        require([t_prime[i] + t_slots[1][i] for i in range(s)] == t_slots[3], "Aux shift t_5 != t' + 2 t_1")
        require([u_prime[i] + u_slots[1][i] for i in range(s)] == u_slots[3], "Aux shift u_5 != u' + 2 u_1")
    require(delta_min is not None and delta_min > 0, "aux delta_min <= 0")
    verify_jhi_tail_lt_2negB(s, J_hi, delta_min, lam1_sq, B, pi_val, "aux_shift")

    # 2c. Independent Stage-1 Streaming-PC 6-Point Disk-Chain Replay (Rigorous Ball Arithmetic)
    s1 = ax["stage1"]
    require(req_int(s1["J_seed"], "aux.stage1.J_seed", 0, MAX_J) == J_seed, "aux stage1 J_seed mismatch")
    require(isinstance(s1["tau_start"], list) and len(s1["tau_start"]) == 2, "aux tau_start invalid")
    require(isinstance(s1["tau_end"], list) and len(s1["tau_end"]) == 2, "aux tau_end invalid")
    t_start_re, t_start_im = F(s1["tau_start"][0]), F(s1["tau_start"][1])
    t_end_re, t_end_im = F(s1["tau_end"][0]), F(s1["tau_end"][1])
    require(t_end_re == 1 and t_end_im == 0, "Aux Stage-1 chain must end at tau = 1")
    require(t_start_re > 0 and t_start_im == 0, "Aux Stage-1 chain must start on positive real axis")

    bc_s1 = BallCtx(64)
    t_start_lo, _ = bc_s1.r_bounds(bc_s1.r_from_frac(t_start_re))
    require(bc_s1.top_tail_bound_ub(s, 0, t_start_lo, delta_min, lam1_sq) < Decimal("0.125"), "Aux seed tail >= 1/8")

    h_tr: list[list[list[CBall]]] = [
        [
            eval_leading_ball(
                bc_s1, qX_by_slot[k], j, True,
                [bc_s1.top_tail_bound_ub(s, j, t_start_lo, gap_pc_by_slot[k][a], lam1_sq) for a in range(n_cosets)],
            )
            for j in range(J_seed + 1)
        ]
        for k in range(n_act)
    ]

    def eval_aux_at_tau_ball(
        tau_pt: CBall,
        re_lo_pt: Decimal,
        j_top_loc: int,
        J_act_loc: int,
        lock_h: list[list[list[CBall]]],
        save_hints: bool,
    ) -> tuple[list[list[list[CBall]]], list[list[list[CBall]]] | None]:
        tails_p1 = [bc_s1.top_tail_bound_ub(s, j_top_loc + 1, re_lo_pt, gap_pc_by_slot[0][a], lam1_sq) for a in range(n_cosets)]
        g1_p1 = eval_leading_ball(bc_s1, qX_by_slot[0], j_top_loc + 1, True, tails_p1)
        cur_m: list[list[CBall]] = []
        for k in range(n_act):
            tails_k = [bc_s1.top_tail_bound_ub(s, j_top_loc, re_lo_pt, gap_pc_by_slot[k][a], lam1_sq) for a in range(n_cosets)]
            cur_m.append(eval_leading_ball(bc_s1, qX_by_slot[k], j_top_loc, True, tails_k))
        tau_top = bc_s1.cb_scale_r(tau_pt, (Decimal(1 << j_top_loc), Decimal(0)))
        cur_0 = naive_aux_addition_div_ball_complex(
            bc_s1, g1_p1, g1_p1, cur_m[1], d_by_m[1], d_by_m[1], d_by_m[0], d_by_m[2], tau_top
        )

        G_all: list[list[list[CBall]]] = [[[] for _ in range(J_act_loc + 1)] for _ in range(n_act)]
        sh_all: list[list[list[CBall]]] | None = None
        if save_hints:
            sh_all = [
                [
                    eval_leading_ball(
                        bc_s1, qX_by_slot[k], j, True,
                        [bc_s1.top_tail_bound_ub(s, j, re_lo_pt, gap_pc_by_slot[k][a], lam1_sq) for a in range(n_cosets)],
                    )
                    for j in range(J_seed + 1)
                ]
                for k in range(n_act)
            ]
            if j_top_loc <= J_seed:
                for k in range(n_act):
                    sh_all[k][j_top_loc] = list(cur_m[k])

        for l in range(j_top_loc - 1, -1, -1):
            tau_hi = bc_s1.cb_scale_r(tau_pt, (Decimal(1 << (l + 1)), Decimal(0)))
            nxt_m: list[list[CBall]] = []
            for k in range(n_act):
                m_id = active_ms[k]
                G_l = naive_aux_double_step_ball_complex(bc_s1, cur_0, cur_m[k], d_by_m[0], d_by_m[m_id], tau_hi)
                if l <= J_act_loc:
                    G_all[k][l] = G_l
                row_nxt: list[CBall] = []
                if l > 0 or save_hints:
                    for a in range(n_cosets):
                        h = lock_h[k][l][a] if l <= J_seed else bc_s1.cb_exp_i_pi(qX_by_slot[k][a], l)
                        row_nxt.append(bc_s1.cb_sqrt_lock(G_l[a], (h[0], h[2]), False, h))
                nxt_m.append(row_nxt)
                if sh_all is not None and l <= J_seed:
                    sh_all[k][l] = list(row_nxt)
            if l > 0:
                tau_lo = bc_s1.cb_scale_r(tau_pt, (Decimal(1 << l), Decimal(0)))
                cur_0 = naive_aux_addition_div_ball_complex(
                    bc_s1, cur_m[0], cur_m[0], nxt_m[1], d_by_m[1], d_by_m[1], d_by_m[0], d_by_m[2], tau_lo
                )
            cur_m = nxt_m
        return G_all, sh_all

    steps = s1["steps"]
    require(isinstance(steps, list) and 0 <= len(steps) <= MAX_STEPS, "Invalid Aux Stage-1 disk chain")
    if len(steps) == 0:
        require(t_start_re == 1 and t_start_im == 0, "Empty Aux Stage-1 chain allowed only when tau_start == (1, 0)")
    prev_re, prev_im = t_start_re, t_start_im
    total_s1_steps = 0
    total_s1_samples = 0

    for si, st in enumerate(steps):
        require(isinstance(st["t_cur"], list) and len(st["t_cur"]) == 2, f"Aux t_cur invalid step={si}")
        require(isinstance(st["t_nxt"], list) and len(st["t_nxt"]) == 2, f"Aux t_nxt invalid step={si}")
        c_re, c_im = F(st["t_cur"][0]), F(st["t_cur"][1])
        n_re, n_im = F(st["t_nxt"][0]), F(st["t_nxt"][1])
        rho_q, delta_q = F(st["rho"]), F(st["delta"])
        N_use = req_int(st["N_use"], f"aux.steps[{si}].N_use", 0, MAX_N_USE)
        j_top_s = req_int(st["j_top"], f"aux.steps[{si}].j_top", 1, MAX_J)
        if N_use == 0:
            J_act_s = req_int(st["J_act_top"], f"aux.steps[{si}].J_act_top", -1, 0)
        else:
            J_act_s = req_int(st["J_act_top"], f"aux.steps[{si}].J_act_top", 0, J_seed)

        require(c_re == prev_re and c_im == prev_im, f"Aux chain disconnect at step={si}")
        require(rho_q > 0 and delta_q > rho_q and c_re - delta_q > 0, f"Aux invalid disk at step={si}")
        require((n_re - c_re) ** 2 + (n_im - c_im) ** 2 <= rho_q * rho_q, f"Aux |t_nxt-t_cur|>rho at step={si}")

        t0_re_b = bc_s1.r_from_frac(c_re)
        t0_im_b = bc_s1.r_from_frac(c_im)
        t0_b: CBall = (t0_re_b[0], t0_re_b[1], t0_im_b[0], t0_im_b[1])
        rho_b = bc_s1.r_from_frac(rho_q)
        min_re_disk_lo, _ = bc_s1.r_bounds(bc_s1.r_from_frac(c_re - rho_q))
        require(min_re_disk_lo > 0, f"Aux non-positive min_re_disk at step={si}")

        # C-6: Certify J_seed + 1 is strictly constant-disk on every disk, and j_top is accurate
        for k in range(n_act):
            for a in range(n_cosets):
                require(
                    bc_s1.top_tail_bound_ub(s, J_seed + 1, min_re_disk_lo, gap_pc_by_slot[k][a], lam1_sq) < Decimal("0.125"),
                    f"Aux J_seed+1 not constant-disk at step={si} slot={k} a={a}",
                )
        require(
            bc_s1.top_tail_bound_ub(s, j_top_s, min_re_disk_lo, delta_min, lam1_sq) < Decimal("1e-6"),
            f"Aux j_top={j_top_s} insufficient at step={si}",
        )

        if N_use == 0:
            for k in range(n_act):
                for j in range(J_seed + 1):
                    for a in range(n_cosets):
                        require(
                            bc_s1.top_tail_bound_ub(s, j, min_re_disk_lo, gap_pc_by_slot[k][a], lam1_sq) < Decimal("0.125"),
                            f"Aux constant-disk tail >= 1/8 at step={si} slot={k} j={j} a={a}",
                        )
        else:
            require(N_use >= 3 and 0 <= J_act_s <= J_seed and j_top_s > J_act_s, f"Aux invalid N_use/J_act/j_top at step={si}")
            for j in range(J_act_s + 1, J_seed + 1):
                for k in range(n_act):
                    for a in range(n_cosets):
                        require(
                            bc_s1.top_tail_bound_ub(s, j, min_re_disk_lo, gap_pc_by_slot[k][a], lam1_sq) < Decimal("0.125"),
                            f"Aux skipped level j={j} > J_act_top={J_act_s} not constant-disk at step={si}",
                        )
            c_re_lo, _ = bc_s1.r_bounds(t0_re_b)
            G_c, _ = eval_aux_at_tau_ball(t0_b, c_re_lo, j_top_s, J_act_s, h_tr, False)
            D_sum_ub = [[[Decimal(0)] * n_cosets for _ in range(J_act_s + 1)] for _ in range(n_act)]
            for m in range(N_use):
                ang_b = bc_s1.r_mul(bc_s1.r_from_frac(Fraction(2 * m, N_use)), bc_s1.pi_ball)
                cs_b, sn_b = bc_s1.r_cos_sin(ang_b)
                wm_re = bc_s1.r_add(t0_re_b, bc_s1.r_mul(rho_b, cs_b))
                wm_im = bc_s1.r_add(t0_im_b, bc_s1.r_mul(rho_b, sn_b))
                wm_re_lo, _ = bc_s1.r_bounds(wm_re)
                require(wm_re_lo > 0, f"Aux sample point w_m left UHP step={si} m={m}")
                w_m: CBall = (wm_re[0], wm_re[1], wm_im[0], wm_im[1])
                G_m, _ = eval_aux_at_tau_ball(w_m, wm_re_lo, j_top_s, J_act_s, h_tr, False)
                for k in range(n_act):
                    for j in range(J_act_s + 1):
                        for a in range(n_cosets):
                            _, diff_ub = bc_s1.cb_abs_bounds(bc_s1.cb_sub(G_m[k][j][a], G_c[k][j][a]))
                            D_sum_ub[k][j][a] = bc_s1.ce.add(D_sum_ub[k][j][a], diff_ub)
            total_s1_samples += N_use + 1

            # Rigorous directed-upward aliasing bound and strict ball inequality lhs_ub < rhs_lb
            q_frac = rho_q / delta_q
            _, q_hi = bc_s1.r_bounds(bc_s1.r_from_frac(q_frac))
            require(q_hi < Decimal(1), f"Aux q_hi >= 1 at step={si}")
            qN_hi = Decimal(1)
            for _ in range(N_use):
                qN_hi = bc_s1.ce.multiply(qN_hi, q_hi)
            one_m_q_lo = bc_s1.fl.subtract(Decimal(1), q_hi)
            one_m_qN_lo = bc_s1.fl.subtract(Decimal(1), qN_hi)
            require(one_m_q_lo > 0 and one_m_qN_lo > 0, f"Aux degenerate alias denominator step={si}")
            term1_hi = bc_s1.ce.divide(qN_hi, one_m_q_lo)
            term2_hi = bc_s1.ce.divide(bc_s1.ce.multiply(qN_hi, q_hi), bc_s1.fl.multiply(one_m_q_lo, one_m_qN_lo))
            alias_fac_hi = bc_s1.ce.add(term1_hi, term2_hi)
            coeff_hi = bc_s1.ce.divide(Decimal(N_use - 1), Decimal(N_use))

            for j in range(J_act_s + 1):
                scale_an_lo, _ = bc_s1.r_bounds(bc_s1.r_from_frac((c_re - delta_q) * lam1_sq * (1 << j)))
                E_j_hi = bc_s1.shell_E_ub(s, scale_an_lo)
                M_j_hi = bc_s1.ce.multiply(E_j_hi, E_j_hi)
                T_alias_hi = bc_s1.ce.multiply(M_j_hi, alias_fac_hi)
                for k in range(n_act):
                    for a in range(n_cosets):
                        if bc_s1.top_tail_bound_ub(s, j, min_re_disk_lo, gap_pc_by_slot[k][a], lam1_sq) >= Decimal("0.125"):
                            lhs_ub = bc_s1.ce.add(bc_s1.ce.multiply(coeff_hi, D_sum_ub[k][j][a]), T_alias_hi)
                            Gc_lb, _ = bc_s1.cb_abs_bounds(G_c[k][j][a])
                            rhs_lb = bc_s1.fl.multiply(Decimal("0.9375"), Gc_lb)
                            require(lhs_ub < rhs_lb, f"Aux Stream-PC cert failed step={si} slot={k} j={j} a={a}: {lhs_ub} >= {rhs_lb}")

        tnxt_re_b = bc_s1.r_from_frac(n_re)
        tnxt_im_b = bc_s1.r_from_frac(n_im)
        tnxt_re_lo, _ = bc_s1.r_bounds(tnxt_re_b)
        require(tnxt_re_lo > 0, f"Aux non-positive Re(t_nxt) at step={si}")
        tnxt_b: CBall = (tnxt_re_b[0], tnxt_re_b[1], tnxt_im_b[0], tnxt_im_b[1])
        _, new_h = eval_aux_at_tau_ball(tnxt_b, tnxt_re_lo, j_top_s, 0, h_tr, True)
        require(new_h is not None, "Aux failed to advance hints")
        h_tr = new_h
        prev_re, prev_im = n_re, n_im
        total_s1_steps += 1

    require(prev_re == 1 and prev_im == 0, "Aux Stage-1 chain did not reach tau=1")

    # Verify tracked Stage-1 hint balls match certificate hints at tau = 1
    for k in range(n_act):
        require(isinstance(slots[k]["hints"], list) and len(slots[k]["hints"]) == J_seed + 1, f"Aux hints wrong len slot={k}")
        for j in range(J_seed + 1):
            require(isinstance(slots[k]["hints"][j], list) and len(slots[k]["hints"][j]) == n_cosets, f"Aux hints row wrong len")
            for a in range(n_cosets):
                h_pair = slots[k]["hints"][j][a]
                require(isinstance(h_pair, list) and len(h_pair) == 2, "Aux hint entry must have len 2")
                hc_r, hc_i = bc_s1.r_from_dec(D(h_pair[0], "aux_hint_re")), bc_s1.r_from_dec(D(h_pair[1], "aux_hint_im"))
                hc_b: CBall = (hc_r[0], hc_r[1], hc_i[0], hc_i[1])
                hi_b = h_tr[k][j][a]
                dot_b = bc_s1.r_add(bc_s1.r_mul(hc_r, (hi_b[0], hi_b[1])), bc_s1.r_mul(hc_i, (hi_b[2], hi_b[3])))
                dot_lb, _ = bc_s1.r_bounds(dot_b)
                _, hc_ub = bc_s1.cb_abs_bounds(hc_b)
                _, hi_ub = bc_s1.cb_abs_bounds(hi_b)
                hint_cos = Decimal("0.75") if len(steps) == 0 else Decimal("0.875")
                rhs_ub = bc_s1.ce.multiply(hint_cos, bc_s1.ce.multiply(hc_ub, hi_ub))
                require(dot_lb > rhs_ub, f"Aux hint mismatch slot={k} j={j} a={a}")

    # 2d. Independent Stage-2 Naive O(4^s) M = 1 Six-Point Ladder & Output Ball Containment
    g_cert = cert["output"]["g"]
    t_cert = cert["output"]["theta_tilde"]
    require(isinstance(g_cert, list) and len(g_cert) == n_cosets, "output.g wrong length")
    require(isinstance(t_cert, list) and len(t_cert) == n_cosets, "output.theta_tilde wrong length")
    max_rad_seen = Decimal(0)
    max_log2_rad: Decimal | None = None
    max_diff_seen = Decimal(0)

    if skip_s2:
        log2_target = Decimal(-B)
        for a_orig in range(n_cosets):
            for label, ball in (("g", g_cert[a_orig]), ("theta_tilde", t_cert[a_orig])):
                require(isinstance(ball, list) and len(ball) == 4, f"{label}[{a_orig}] ball must have length 4")
                _rm, rr, _im, ir = D(ball[0], f"{label}.rm"), D(ball[1], f"{label}.rr"), D(ball[2], f"{label}.im"), D(ball[3], f"{label}.ir")
                l2_ub = cert_rad_log2_ub(rr, ir, f"{label}[{a_orig}]")
                if l2_ub is None:
                    continue
                require(l2_ub < log2_target, f"{label}[{a_orig}] log2(rad) <= {l2_ub:.2f} >= -{B}")
                if max_log2_rad is None or l2_ub > max_log2_rad:
                    max_log2_rad = l2_ub
                m_comp = rr if rr >= ir else ir
                if m_comp > max_rad_seen:
                    max_rad_seen = m_comp
    else:
        # Rigorous outward-rounded Stage-2 enclosure replay (C2 / Audit #3 fix):
        # propagate top-level truncation tail, rounding, sqrt, and division errors
        # through every step and certify that the independent enclosure lies STRICTLY
        # INSIDE the submitted certificate box.
        p_hi_cert = ax.get("P_hi", B)
        s2_digits = max(work_digits, int(math.ceil((max(B, int(p_hi_cert) if isinstance(p_hi_cert, int) else B) + 128) * 0.30103)) + 48)
        bc = BallCtx(s2_digits)
        tails_p1 = [bc.top_tail_bound_ub(s, J_hi + 1, Decimal(1), gap_pc_by_slot[0][a], lam1_sq) for a in range(n_cosets)]
        g1_p1_b = eval_leading_ball(bc, qX_by_slot[0], J_hi + 1, True, tails_p1)
        cur_m_b: list[list[CBall]] = []
        for k in range(n_act):
            tails_k = [bc.top_tail_bound_ub(s, J_hi, Decimal(1), gap_pc_by_slot[k][a], lam1_sq) for a in range(n_cosets)]
            cur_m_b.append(eval_leading_ball(bc, qX_by_slot[k], J_hi, True, tails_k))
        cur_0_b = naive_aux_addition_div_ball(
            bc, g1_p1_b, g1_p1_b, cur_m_b[1], d_by_m[1], d_by_m[1], d_by_m[0], d_by_m[2], 1 << J_hi
        )
        for j in range(J_hi - 1, 0, -1):
            tau_hi = 1 << (j + 1)
            nxt_m_b: list[list[CBall]] = []
            for k in range(n_act):
                G_j = naive_aux_double_step_ball(bc, cur_0_b, cur_m_b[k], d_by_m[0], d_by_m[active_ms[k]], tau_hi)
                row_nxt: list[CBall] = []
                for a in range(n_cosets):
                    lh = (h_tr[k][j][a][0], h_tr[k][j][a][2]) if j <= J_seed else eval_leading(qX_by_slot[k], j, True, pi_val)[a]
                    row_nxt.append(bc.cb_sqrt_lock(G_j[a], lh, True))
                nxt_m_b.append(row_nxt)
            cur_0_b = naive_aux_addition_div_ball(
                bc, cur_m_b[0], cur_m_b[0], nxt_m_b[1], d_by_m[1], d_by_m[1], d_by_m[0], d_by_m[2], 1 << j
            )
            cur_m_b = nxt_m_b

        slot_den = 1 if is_unsh_z else 3
        slot_left = 0 if is_unsh_z else 2
        m_den = active_ms[slot_den]
        m_left = active_ms[slot_left]
        m_tgt = 0 if is_unsh_z else 3
        G_den = naive_aux_double_step_ball(bc, cur_0_b, cur_m_b[slot_den], d_by_m[0], d_by_m[m_den], 2)
        g_den0 = [bc.cb_sqrt_lock(G_den[a], (h_tr[slot_den][0][a][0], h_tr[slot_den][0][a][2]), True) for a in range(n_cosets)]
        g_red_b = naive_aux_addition_div_ball(
            bc, cur_m_b[slot_left], cur_m_b[0], g_den0,
            d_by_m[m_left], d_by_m[1], d_by_m[m_tgt], d_by_m[m_den], 1
        )

        phi_qp_b: CBall = bc.cb_exp_i_pi(phi_qp_exp, 0) if (shifted and phi_qp_exp != 0) else (Decimal(1), Decimal(0), Decimal(0), Decimal(0))
        d_base = dz_red if shifted else d0_red
        target_rad = bc.fl.divide(Decimal(1), Decimal(1 << B))

        for a_red in range(n_cosets):
            a_orig = red_to_orig[a_red]
            gv_b = g_red_b[a_red]
            if shifted and k_qp is not None:
                gv_b = bc.cb_mul(gv_b, phi_qp_b)
                parity = sum(((a_red >> i) & 1) * (k_qp[i] & 1) for i in range(s)) & 1
                if parity:
                    gv_b = bc.cb_neg(gv_b)
            scale_d = bc.r_exp(bc.r_neg(bc.r_mul(bc.pi_ball, bc.r_from_frac(d_base[a_red]))))
            tv_b = bc.cb_scale_r(gv_b, scale_d)

            for label, val_b, ball in (("g", gv_b, g_cert[a_orig]), ("theta_tilde", tv_b, t_cert[a_orig])):
                require(isinstance(ball, list) and len(ball) == 4, f"{label}[{a_orig}] ball len != 4")
                rm, rr, im, ir = D(ball[0], f"{label}.rm"), D(ball[1], f"{label}.rr"), D(ball[2], f"{label}.im"), D(ball[3], f"{label}.ir")
                require(rr >= 0 and ir >= 0, f"{label}[{a_orig}] negative radius")
                euclid_rad_ub = bc.r_sqrt_hi(bc.ce.add(bc.ce.multiply(rr, rr), bc.ce.multiply(ir, ir)))
                require(euclid_rad_ub < target_rad, f"{label}[{a_orig}] radius {euclid_rad_ub} >= 2^{-B}")
                if euclid_rad_ub > max_rad_seen:
                    max_rad_seen = euclid_rad_ub
                # Rigorous enclosure containment: certified ball [vm +- vr] MUST lie inside [rm +- rr]
                dr_ub = max(bc.ce.subtract(val_b[0], rm), bc.ce.subtract(rm, val_b[0]))
                di_ub = max(bc.ce.subtract(val_b[2], im), bc.ce.subtract(im, val_b[2]))
                need_re = bc.ce.add(dr_ub, val_b[1])
                need_im = bc.ce.add(di_ub, val_b[3])
                if max(dr_ub, di_ub) > max_diff_seen:
                    max_diff_seen = max(dr_ub, di_ub)
                require(
                    need_re <= rr and need_im <= ir,
                    f"{label}[{a_orig}] independent certified Aux-Shift enclosure not contained in submitted box: "
                    f"|dr|+vr_re={need_re} (rr={rr}, vr_re={val_b[1]}), |di|+vr_im={need_im} (ir={ir}, vr_im={val_b[3]})",
                )

    summary = {
        "s": s, "B": B, "shifted": shifted, "M_nodes": 1, "mode": "aux_shift",
        "s1_steps": total_s1_steps, "s1_samples": total_s1_samples,
        "stage2_replayed": not skip_s2, "vr_complete": all_vr_complete,
        "max_rad": str(max_rad_seen),
        "max_log2_rad": (str(max_log2_rad) if max_log2_rad is not None else "-inf"),
        "max_diff": str(max_diff_seen),
    }
    if verbose:
        base_tag = "AUX-S0+1+RAD" if skip_s2 else "AUX-FULL-E2E"
        mode_tag = base_tag if all_vr_complete else f"{base_tag}+CONDITIONAL-VR"
        rad_str = (
            f"max_log2_rad={max_log2_rad:.2f} (< -{B})" if (skip_s2 and max_log2_rad is not None)
            else f"max_rad={max_rad_seen:.3e} (< 2^-{B})"
        )
        print(
            f"  [CERT PASS/{mode_tag}] s={s} B={B} shifted={shifted} M=1 (Alg A.5) "
            f"s1_steps={total_s1_steps} s1_samples={total_s1_samples} "
            f"{rad_str}"
            + (f" max_indep_diff={max_diff_seen:.3e}" if not skip_s2 else "")
        )
    return summary


# ---------------------------------------------------------------------------
# Full Certificate Verification Pipeline
# ---------------------------------------------------------------------------

def verify_certificate(
    cert: dict[str, Any],
    verbose: bool = True,
    stage01_only: bool = False,
    allow_unverified_vr: bool = False,
) -> dict[str, Any]:
    require(isinstance(cert, dict), "Certificate must be a JSON object")
    require(cert.get("format") == "libthetasolver-cert-v1", "Unsupported certificate format")
    s = req_int(cert["s"], "s", 1, MAX_RANK)
    B = req_int(cert["B"], "B", 1, MAX_PREC_BITS)
    shifted = req_bool(cert["shifted"], "shifted")
    M = req_int(cert["M_nodes"], "M_nodes", 1, MAX_NODES)
    n_cosets = 1 << s
    is_aux_shift = "aux_shift" in cert and cert["aux_shift"] is not None
    if is_aux_shift:
        require(M == 1, "aux_shift requires M_nodes == 1")
    else:
        require(isinstance(cert.get("nodes"), list) and len(cert["nodes"]) == M, "nodes list length != M_nodes")
    if B > 4096 and not stage01_only:
        raise VerificationError(
            f"B={B} > 4096 requires explicit --stage01-only; refusing to silently skip Stage-2 replay"
        )
    skip_s2 = stage01_only

    # 1. Exact Input & Stage-0 Verification over Q
    X = mat_f(cert["input"]["X"], expected_rows=s, expected_cols=s)
    Y = mat_f(cert["input"]["Y"], expected_rows=s, expected_cols=s)
    for i in range(s):
        for j in range(i + 1, s):
            require(X[i][j] == X[j][i], "Input X not symmetric")
    check_symm_spd_exact(Y, "input.Y")

    st0 = cert["stage0"]
    U_i = mat_i(st0["U"], expected_rows=s, expected_cols=s)
    U_inv_i = mat_i(st0["U_inv"], expected_rows=s, expected_cols=s)
    U_q = [[Fraction(x) for x in row] for row in U_i]
    U_inv_q = [[Fraction(x) for x in row] for row in U_inv_i]
    prod_U = mat_mul_q(U_q, U_inv_q)
    for i in range(s):
        for j in range(s):
            require(prod_U[i][j] == (1 if i == j else 0), "U * U_inv != I")

    X_red = mat_f(st0["X_red"], expected_rows=s, expected_cols=s)
    Y_red = mat_f(st0["Y_red"], expected_rows=s, expected_cols=s)
    require(X_red == mat_mul_q(mat_mul_q(mat_T(U_q), X), U_q), "X_red != U^T X U")
    require(Y_red == mat_mul_q(mat_mul_q(mat_T(U_q), Y), U_q), "Y_red != U^T Y U")

    red_to_orig = [req_int(x, "red_to_orig", 0, n_cosets - 1) for x in st0["red_to_orig"]]
    require(len(red_to_orig) == n_cosets and len(set(red_to_orig)) == n_cosets, "red_to_orig not a permutation")
    for a_red in range(n_cosets):
        a_orig = 0
        for i in range(s):
            bit = sum(U_i[i][j] * ((a_red >> j) & 1) for j in range(s)) & 1
            a_orig |= bit << i
        require(red_to_orig[a_red] == a_orig, f"red_to_orig mismatch at {a_red}")

    if not shifted:
        for key in ("u", "w"):
            require(
                cert["input"].get(key) is None,
                f"Contradictory shift input: shifted=false but input.{key} is present",
            )
        for key in ("m_qp", "k_qp", "u_prime", "w_prime", "t_prime", "phi_qp_exp", "dz_red"):
            require(
                st0.get(key) is None,
                f"Contradictory shift field: shifted=false but stage0.{key} is present",
            )

    u_in = vec_f(cert["input"]["u"], expected_len=s) if shifted else None
    w_in = vec_f(cert["input"]["w"], expected_len=s) if shifted else None
    m_qp = vec_i(st0["m_qp"], expected_len=s) if shifted else None
    k_qp = vec_i(st0["k_qp"], expected_len=s) if shifted else None
    u_prime = vec_f(st0["u_prime"], expected_len=s) if shifted else None
    w_prime = vec_f(st0["w_prime"], expected_len=s) if shifted else None
    t_prime = vec_f(st0["t_prime"], expected_len=s) if shifted else None
    phi_qp_exp = F(st0["phi_qp_exp"]) if shifted else Fraction(0)

    if shifted:
        require(u_in is not None and w_in is not None and m_qp is not None and k_qp is not None, "Missing shifted Stage-0 fields")
        require(u_prime is not None and w_prime is not None and t_prime is not None, "Missing reduced shift fields")
        u_red = [sum(U_q[j][i] * u_in[j] for j in range(s)) for i in range(s)]
        w_red = [sum(U_q[j][i] * w_in[j] for j in range(s)) for i in range(s)]
        for i in range(s):
            require(w_prime[i] == w_red[i] + sum(Y_red[i][j] * m_qp[j] for j in range(s)), "w_prime mismatch")
            require(sum(Y_red[i][j] * t_prime[j] for j in range(s)) == -w_prime[i], "Y_red * t_prime != -w_prime")
            require(u_prime[i] == u_red[i] + sum(X_red[i][j] * m_qp[j] for j in range(s)) - k_qp[i], "u_prime mismatch")
            # Stage-0 quasi-periodicity reduction requires reduced representative in [-1/2, 1/2]^s
            require(abs(t_prime[i]) <= Fraction(1, 2), f"t_prime[{i}]={t_prime[i]} outside reduced [-1/2, 1/2]")
            require(abs(u_prime[i]) <= Fraction(1, 2), f"u_prime[{i}]={u_prime[i]} outside reduced [-1/2, 1/2]")
        m_q = [Fraction(x) for x in m_qp]
        phi_chk = quad_q(X_red, m_q) + 2 * sum(m_q[i] * u_red[i] for i in range(s))
        require(phi_qp_exp == phi_chk, "phi_qp_exp mismatch")

    L_W_hat = mat_f(st0["L_W_hat"], expected_rows=s, expected_cols=s)
    W_unit_hat = mat_f(st0["W_unit_hat"], expected_rows=s, expected_cols=s)
    require(W_unit_hat == mat_mul_q(mat_T(L_W_hat), L_W_hat), "W_unit_hat != L_W_hat^T L_W_hat")
    L_W_ldlt, D_W_ldlt = check_symm_spd_exact(W_unit_hat, "W_unit_hat")
    diff_YW = [[Y_red[i][j] - W_unit_hat[i][j] for j in range(s)] for i in range(s)]
    check_symm_spd_exact(diff_YW, "Y_red - W_unit_hat")

    # Set independent high precision for Decimal replay
    eff_B = min(B, 256) if skip_s2 else B
    work_digits = max(64, int(math.ceil((eff_B + 96) * 0.30103)) + 28)
    decimal.getcontext().prec = work_digits
    pi_val = d_pi()

    # Load d0_red / dz_red (and verify base_voronoi when M > 1 so d0_red/dz_red/mu_sq are zero-trust!)
    d0_red = vec_f(st0["d0_red"], expected_len=n_cosets)
    dz_red = vec_f(st0["dz_red"], expected_len=n_cosets) if shifted else d0_red

    # Exact Chebyshev Lagrange weight, unit-cap W_unit domination, Invariant (i),
    # mu_sq & exact Cauchy-Hermite error check for actual rational nodes when M > 1
    bary_w0_exact: list[Fraction] | None = None
    cheb_err_ub = Decimal(0)
    cheb_req_ub = Decimal(0)
    Delta_X = Delta_Y = None
    Delta_u = Delta_w = None
    all_vr_complete = True
    bc_cheb: BallCtx | None = None
    if M > 1:
        # C-5: Independently verify d0_red (and dz_red if shifted) against stage0.base_voronoi
        require("base_voronoi" in st0 and isinstance(st0["base_voronoi"], dict), "M > 1 requires stage0.base_voronoi")
        bvor = st0["base_voronoi"]
        bvr = mat_i(bvor["vr"], expected_cols=s)
        bvr_norm, _, bvr_complete = check_vr_valid(
            bvr, Y_red, s, "stage0.base_voronoi", allow_unverified_vr=allow_unverified_vr
        )
        all_vr_complete = all_vr_complete and bvr_complete
        bv0 = mat_i(bvor["v0_0_doubled"], expected_rows=n_cosets, expected_cols=s)
        for a in range(n_cosets):
            vq = [Fraction(bv0[a][i], 2) for i in range(s)]
            for i in range(s):
                require((bv0[a][i] & 1) == ((a >> i) & 1), f"stage0 base v0_0 parity mismatch a={a}")
            require(quad_q(Y_red, vq) == d0_red[a], f"stage0 base d0_red[{a}] mismatch")
            Yv = [sum(Y_red[i][j] * vq[j] for j in range(s)) for i in range(s)]
            for r, u in enumerate(bvr):
                ex = bvr_norm[r] + 2 * sum(Yv[i] * u[i] for i in range(s))
                require(ex >= 0, f"stage0 base v0_0 minimality violated a={a} r={r}")
        if not shifted:
            require(bvor.get("v0_z_doubled") is None, "Contradictory shift field: shifted=false but stage0.base_voronoi.v0_z_doubled is present")
        if shifted:
            bvz = mat_i(bvor["v0_z_doubled"], expected_rows=n_cosets, expected_cols=s)
            require(t_prime is not None, "Missing t_prime")
            for a in range(n_cosets):
                v_raw = [Fraction(bvz[a][i], 2) for i in range(s)]
                for i in range(s):
                    require((bvz[a][i] & 1) == ((a >> i) & 1), f"stage0 base v0_z parity mismatch a={a}")
                v_sh = [v_raw[i] - t_prime[i] for i in range(s)]
                require(quad_q(Y_red, v_sh) == dz_red[a], f"stage0 base dz_red[{a}] mismatch")
                Yv = [sum(Y_red[i][j] * v_sh[j] for j in range(s)) for i in range(s)]
                for r, u in enumerate(bvr):
                    ex = bvr_norm[r] + 2 * sum(Yv[i] * u[i] for i in range(s))
                    require(ex >= 0, f"stage0 base v0_z minimality violated a={a} r={r}")

        lam1_sq_red = min(4 * d0_red[a] for a in range(1, n_cosets))
        require(lam1_sq_red > 0, "stage0 lam1_sq_red <= 0")

        # Independently reconstruct exact W_unit = mu^2 * M_W from verified VR(Y_red)
        # and certify strict unit-cap Loewner domination 0 < W_unit_hat < W_unit!
        M_W_exact, lam1_sq_w = build_exact_w_unit_scaled(bvr, Y_red, s, "stage0.base_voronoi")
        require(lam1_sq_w == lam1_sq_red, "stage0 lam1_sq mismatch between VR and d0_red")
        # Rigorous rational lower bound on sqrt(3)/2 (4 * q^2 <= 3 verified exactly)
        sqrt3_half_lb_q = Fraction(8660254037844386467637231707529361834714, 10**40)
        sqrt3_half_ub_q = Fraction(8660254037844386467637231707529361834715, 10**40)
        require(4 * sqrt3_half_lb_q * sqrt3_half_lb_q <= 3 < 4 * sqrt3_half_ub_q * sqrt3_half_ub_q, "sqrt(3)/2 rational bracket invalid")
        mu_sq_lb_q = lam1_sq_red if lam1_sq_red <= sqrt3_half_lb_q else sqrt3_half_lb_q
        # Check exact W_unit_hat < mu^2 * M_W (using upper bound on mu^2 would be unsafe if tight;
        # c_solver scales L_W_hat by (1 - 2^-12), leaving ~5e-4 margin below mu_sq_lb_q * M_W).
        check_symm_spd_exact(
            [[mu_sq_lb_q * M_W_exact[i][j] - W_unit_hat[i][j] for j in range(s)] for i in range(s)],
            "W_unit - W_unit_hat (unit-cap domination)",
        )

        # C-2: Independently verify Invariant (i) bounds on Delta_X, Delta_Y, Delta_u, Delta_w
        pt = st0["perturb"]
        Delta_X = mat_f(pt["Delta_X"], expected_rows=s, expected_cols=s)
        Delta_Y = mat_f(pt["Delta_Y"], expected_rows=s, expected_cols=s)
        rx_q = Fraction(1, 4)
        ry_q = Fraction(1, 4 * (s + 2))
        check_symm_spd_exact(
            [[rx_q * W_unit_hat[i][j] - Delta_X[i][j] for j in range(s)] for i in range(s)],
            "(1/4)*W_unit_hat - Delta_X",
        )
        check_symm_spd_exact(
            [[rx_q * W_unit_hat[i][j] + Delta_X[i][j] for j in range(s)] for i in range(s)],
            "(1/4)*W_unit_hat + Delta_X",
        )
        check_symm_spd_exact(
            [[ry_q * W_unit_hat[i][j] - Delta_Y[i][j] for j in range(s)] for i in range(s)],
            "(1/(4(s+2)))*W_unit_hat - Delta_Y",
        )
        check_symm_spd_exact(
            [[ry_q * W_unit_hat[i][j] + Delta_Y[i][j] for j in range(s)] for i in range(s)],
            "(1/(4(s+2)))*W_unit_hat + Delta_Y",
        )
        if not shifted:
            require(pt.get("Delta_u") is None and pt.get("Delta_w") is None, "Contradictory shift field: shifted=false but stage0.perturb.Delta_u/Delta_w is present")
        if shifted:
            require(t_prime is not None, "Missing t_prime")
            Delta_u = vec_f(pt["Delta_u"], expected_len=s)
            Delta_w = vec_f(pt["Delta_w"], expected_len=s)
            rhs_u = [Delta_u[i] + sum(Delta_X[i][j] * t_prime[j] for j in range(s)) for i in range(s)]
            rhs_w = [Delta_w[i] + sum(Delta_Y[i][j] * t_prime[j] for j in range(s)) for i in range(s)]
            au_sq = quad_inv_from_ldlt(L_W_ldlt, D_W_ldlt, rhs_u)
            aw_sq = quad_inv_from_ldlt(L_W_ldlt, D_W_ldlt, rhs_w)
            denom_p = Decimal(4) * (Decimal(2) * Decimal(2 * s).sqrt() + Decimal(6))
            sigma0 = Decimal(1) / denom_p
            sigma0Y = sigma0 / Decimal(s + 2)
            vfac = Decimal(s).sqrt() + Decimal(6)
            b_au = vfac * Decimal(2).sqrt() * sigma0
            b_aw = vfac * sigma0Y / Decimal(2).sqrt()
            require(d_frac(au_sq) <= b_au * b_au * Decimal("1.000001"), "Invariant (i) ||a_u||_2 exceeded")
            require(d_frac(aw_sq) <= b_aw * b_aw * Decimal("1.000001"), "Invariant (i) ||a_w||_2 exceeded")

        ch = st0["chebyshev"]
        require(req_int(ch["M"], "chebyshev.M", 2, MAX_NODES) == M, "chebyshev.M != M_nodes")
        require(M % 2 == 0, f"chebyshev.M={M} must be even so zeta=0 is not a Chebyshev node")
        zetas = vec_f(ch["zeta_nodes"], expected_len=M)
        require(len(set(zetas)) == M, "Duplicate Chebyshev zeta_nodes")
        for k, zk in enumerate(zetas):
            require(zk != 0 and abs(zk) <= Fraction(1, 4), f"zeta_nodes[{k}]={zk} outside [-1/4, 1/4]\\{{0}}")
        require(isinstance(ch["bary_w0"], list) and len(ch["bary_w0"]) == M, "bary_w0 wrong len")
        # Exact rational Lagrange weights l_k(0) = prod_{j != k} (-zeta_j) / (zeta_k - zeta_j)
        bary_w0_exact = []
        for k in range(M):
            w_k = Fraction(1)
            for j in range(M):
                if j != k:
                    w_k *= (-zetas[j]) / (zetas[k] - zetas[j])
            bary_w0_exact.append(w_k)
            require(isinstance(ch["bary_w0"][k], list) and len(ch["bary_w0"][k]) == 2, f"bary_w0[{k}] invalid")
            w_mid, w_rad = D(ch["bary_w0"][k][0], "bary_w0.mid"), D(ch["bary_w0"][k][1], "bary_w0.rad")
            require(0 <= w_rad <= Decimal("1e-6"), f"bary_w0[{k}] invalid radius {w_rad}")
            require(
                abs(d_frac(w_k) - w_mid) <= w_rad + Decimal(10) ** (-(work_digits - 16)),
                f"bary_w0[{k}] mismatch against exact Lagrange weight",
            )
        require(sum(bary_w0_exact) == 1, "Lagrange weights do not sum to 1")

        # C-2: Independently verify stage0.mu_sq with ZERO slack against exact min(sqrt(3)/2, lam1_sq_red)
        require(isinstance(st0["mu_sq"], list) and len(st0["mu_sq"]) == 2, "stage0.mu_sq invalid")
        mu_mid, mu_rad = D(st0["mu_sq"][0], "mu_sq.mid"), D(st0["mu_sq"][1], "mu_sq.rad")
        require(mu_rad >= 0, f"mu_sq negative radius {mu_rad}")
        mu_lb_q = Fraction(mu_mid) - Fraction(mu_rad)
        mu_ub_q = Fraction(mu_mid) + Fraction(mu_rad)
        require(mu_lb_q > 0, f"mu_sq lower bound must be strictly positive (got {mu_lb_q})")
        if 4 * lam1_sq_red * lam1_sq_red <= 3:
            # Exact min(sqrt(3)/2, lam1_sq_red) == lam1_sq_red
            require(
                mu_lb_q <= lam1_sq_red <= mu_ub_q,
                f"stage0.mu_sq [{mu_lb_q}, {mu_ub_q}] fails to enclose exact lam1_sq_red={lam1_sq_red}",
            )
        else:
            # Exact min(sqrt(3)/2, lam1_sq_red) == sqrt(3)/2
            require(
                4 * mu_lb_q * mu_lb_q <= 3 <= 4 * mu_ub_q * mu_ub_q,
                f"stage0.mu_sq [{mu_mid} +/- {mu_rad}] fails to enclose exact sqrt(3)/2",
            )

        # Independently certify the exact Cauchy-Hermite interpolation error for the ACTUAL
        # rational nodes zetas on E_{rho_E} (rho_E = 2 + sqrt(3)), including node perturbations
        # from exact Chebyshev nodes and the proved shifted-ellipse analytic envelope (App. B.3)
        # M_an = exp(pi * (0.10 * s * mu^2 + 0.14)) * E(0.60 * mu^2):
        #   |H(0) - P_{M-1}(0)| <= (2/sqrt(3)) * M_an * (2^M prod_k |4 zeta_k|)
        #                          / ((1 - eta)^M * (rho_E^M - rho_E^{-M}))
        # where eta = max_k |4 zeta_k - cos((2k+1)pi/(2M))| < 1 (since dist(E_{rho_E}, [-1,1]) = 1).
        bc_cheb = BallCtx(max(work_digits, 64))
        # Exact node perturbation eta_ub against Chebyshev nodes sorted in ascending order
        y_actual_sorted = sorted(4 * zk for zk in zetas)
        eta_ub = Decimal(0)
        for idx_asc in range(M):
            # cos((2*(M-1-idx_asc)+1) * pi / (2M)) is ascending on (-1, 1)
            k_desc = M - 1 - idx_asc
            ang_k = bc_cheb.r_mul(bc_cheb.r_from_frac(Fraction(2 * k_desc + 1, 2 * M)), bc_cheb.pi_ball)
            yk_cheb_b, _ = bc_cheb.r_cos_sin(ang_k)
            yk_act_b = bc_cheb.r_from_frac(y_actual_sorted[idx_asc])
            diff_b = bc_cheb.r_sub(yk_act_b, yk_cheb_b)
            d_lo, d_hi = bc_cheb.r_bounds(diff_b)
            dev_ub = max(d_lo.copy_abs(), d_hi.copy_abs())
            if dev_ub > eta_ub:
                eta_ub = dev_ub
        require(
            eta_ub < Decimal("0.5"),
            f"Chebyshev node geometry invalid: max |4*zeta_k - y_k^cheb| = {eta_ub} >= 0.5",
        )
        one_m_eta_lo = bc_cheb.fl.subtract(Decimal(1), eta_ub)
        require(one_m_eta_lo > 0, f"Invalid (1 - eta)={one_m_eta_lo}")
        one_m_eta_pow_lo = Decimal(1)
        for _ in range(M):
            one_m_eta_pow_lo = bc_cheb.fl.multiply(one_m_eta_pow_lo, one_m_eta_lo)
        require(one_m_eta_pow_lo > 0, "Node perturbation factor (1 - eta)^M underflowed")

        # Exact rational 2^M * prod_k |4 * zeta_k|
        prod_2y_q = Fraction(1 << M)
        for zk in zetas:
            prod_2y_q *= abs(4 * zk)
        _, prod_2y_hi = bc_cheb.r_bounds(bc_cheb.r_from_frac(prod_2y_q))

        # Proved shifted-ellipse analytic envelope M_an_ub on E_{rho_E} (App. B.3),
        # computed directly from independently bracketed min(sqrt(3)/2, lam1_sq_red)
        sqrt3_lo = bc_cheb.r_sqrt_lo(Decimal(3))
        sqrt3_hi = bc_cheb.r_sqrt_hi(Decimal(3))
        sqrt3_half_lo = bc_cheb.fl.divide(sqrt3_lo, Decimal(2))
        sqrt3_half_hi = bc_cheb.ce.divide(sqrt3_hi, Decimal(2))
        lam1_lo, lam1_hi = bc_cheb.r_bounds(bc_cheb.r_from_frac(lam1_sq_red))
        true_mu_sq_lo = min(sqrt3_half_lo, lam1_lo)
        true_mu_sq_hi = min(sqrt3_half_hi, lam1_hi)
        require(true_mu_sq_lo > 0, "true_mu_sq_lo <= 0")
        c_bern_lo = bc_cheb.fl.multiply(bc_cheb.fl.divide(Decimal(3), Decimal(5)), true_mu_sq_lo)
        E_shell_ub = bc_cheb.shell_E_ub(s, c_bern_lo)
        _, pi_hi = bc_cheb.r_bounds(bc_cheb.pi_ball)
        pref_arg_hi = bc_cheb.ce.multiply(
            pi_hi,
            bc_cheb.ce.add(
                bc_cheb.ce.multiply(bc_cheb.ce.multiply(Decimal("0.10"), Decimal(s)), true_mu_sq_hi),
                Decimal("0.14"),
            ),
        )
        M_an_ub = bc_cheb.ce.multiply(E_shell_ub, bc_cheb._exp_hi(pref_arg_hi))

        rho_lo = bc_cheb.fl.add(Decimal(2), sqrt3_lo)
        rho_hi = bc_cheb.ce.add(Decimal(2), sqrt3_hi)
        rho_pow_lo = Decimal(1)
        rho_pow_hi = Decimal(1)
        for _ in range(M):
            rho_pow_lo = bc_cheb.fl.multiply(rho_pow_lo, rho_lo)
            rho_pow_hi = bc_cheb.ce.multiply(rho_pow_hi, rho_hi)
        rho_inv_pow_hi = bc_cheb.ce.divide(Decimal(1), rho_pow_lo)
        den_rho_lo = bc_cheb.fl.subtract(rho_pow_lo, rho_inv_pow_hi)
        require(den_rho_lo > 0, "Degenerate Bernstein ellipse denominator")
        den_total_lo = bc_cheb.fl.multiply(bc_cheb.fl.multiply(sqrt3_lo, one_m_eta_pow_lo), den_rho_lo)
        require(den_total_lo > 0, "Degenerate Cauchy-Hermite denominator")
        num_total_hi = bc_cheb.ce.multiply(bc_cheb.ce.multiply(Decimal(2), M_an_ub), prod_2y_hi)
        cheb_req_ub = bc_cheb.ce.divide(num_total_hi, den_total_lo)

        require(isinstance(ch["cheb_err_ub"], list) and len(ch["cheb_err_ub"]) == 2, "cheb_err_ub invalid")
        ce_mid, ce_rad = D(ch["cheb_err_ub"][0], "cheb_err_ub.mid"), D(ch["cheb_err_ub"][1], "cheb_err_ub.rad")
        require(ce_mid >= 0 and ce_rad >= 0, "cheb_err_ub negative")
        cheb_err_ub = bc_cheb.ce.add(ce_mid, ce_rad)
        require(
            cheb_err_ub >= bc_cheb.fl.multiply(cheb_req_ub, Decimal("0.999999999999")),
            f"cheb_err_ub={cheb_err_ub} understates exact Cauchy-Hermite bound {cheb_req_ub}",
        )
        # Stage-0 Chebyshev truncation check MUST run in BOTH full mode and --stage01-only mode!
        if B <= 4096:
            target_b_lo = bc_cheb.fl.divide(Decimal(1), Decimal(1 << B))
            require(cheb_req_ub < target_b_lo, f"exact Cauchy-Hermite bound {cheb_req_ub} >= 2^-{B}")
            require(cheb_err_ub < target_b_lo, f"cheb_err_ub={cheb_err_ub} >= 2^-{B}")
        else:
            l2_req = cert_rad_log2_ub(cheb_req_ub, Decimal(0), "cheb_req_ub")
            l2_err = cert_rad_log2_ub(cheb_err_ub, Decimal(0), "cheb_err_ub")
            require(l2_req is None or l2_req < Decimal(-B), f"exact Cauchy-Hermite bound log2={l2_req} >= -{B}")
            require(l2_err is None or l2_err < Decimal(-B), f"cheb_err_ub log2={l2_err} >= -{B}")

    # 2. Per-Node Independent Verification (or Alg A.5 M=1 Six-Point Verification)
    if is_aux_shift:
        return verify_aux_shift_certificate(
            cert, X_red, Y_red, u_prime, t_prime, d0_red, dz_red,
            red_to_orig, k_qp, phi_qp_exp, work_digits, pi_val, skip_s2, verbose,
            allow_unverified_vr=allow_unverified_vr,
        )

    total_s1_steps = 0
    total_s1_samples = 0
    max_P_hi_seen = B
    if not skip_s2:
        for nd_p in cert["nodes"]:
            p_cand = nd_p.get("stage2", {}).get("P_hi", B)
            if isinstance(p_cand, int) and p_cand > max_P_hi_seen:
                max_P_hi_seen = p_cand
    bc_s1 = BallCtx(64)
    bc_s2 = BallCtx(max(work_digits, int(math.ceil((max_P_hi_seen + 128) * 0.30103)) + 48)) if not skip_s2 else None
    H_nodes: list[list[CBall]] = []

    for k, nd in enumerate(cert["nodes"]):
        require(req_int(nd["k"], "node.k", 0, M - 1) == k, f"node.k mismatch at {k}")
        zeta_k = F(nd["zeta"])
        X_k = mat_f(nd["X_k"], expected_rows=s, expected_cols=s)
        Y_k = mat_f(nd["Y_k"], expected_rows=s, expected_cols=s)
        check_symm_spd_exact(Y_k, f"node[{k}].Y_k")
        if not shifted:
            for key in ("u_k", "w_k", "t_k"):
                require(nd.get(key) is None, f"Contradictory shift field: shifted=false but node[{k}].{key} is present")
        u_k = vec_f(nd["u_k"], expected_len=s) if shifted else None
        w_k = vec_f(nd["w_k"], expected_len=s) if shifted else None
        t_k = vec_f(nd["t_k"], expected_len=s) if shifted else None

        if M == 1:
            require(zeta_k == 0 and X_k == X_red and Y_k == Y_red, "M=1 node matrix/zeta mismatch")
            if shifted:
                require(u_k == u_prime and w_k == w_prime and t_k == t_prime, "M=1 node shift mismatch")
        else:
            require(Delta_X is not None and Delta_Y is not None, "Missing Delta_X/Delta_Y")
            require(zeta_k == zetas[k], f"node[{k}].zeta != chebyshev.zeta_nodes[{k}]")
            for i in range(s):
                for j in range(s):
                    require(X_k[i][j] == X_red[i][j] + zeta_k * Delta_X[i][j], f"node[{k}].X_k mismatch")
                    require(Y_k[i][j] == Y_red[i][j] + zeta_k * Delta_Y[i][j], f"node[{k}].Y_k mismatch")
            if shifted:
                require(Delta_u is not None and Delta_w is not None, "Missing Delta_u/Delta_w")
                require(u_prime is not None and w_prime is not None, "Missing u_prime/w_prime")
                require(u_k is not None and w_k is not None and t_k is not None, "Missing u_k/w_k/t_k")
                for i in range(s):
                    require(u_k[i] == u_prime[i] + zeta_k * Delta_u[i], f"node[{k}].u_k mismatch")
                    require(w_k[i] == w_prime[i] + zeta_k * Delta_w[i], f"node[{k}].w_k mismatch")
                    require(sum(Y_k[i][j] * t_k[j] for j in range(s)) == -w_k[i], f"node[{k}] Y_k*t_k != -w_k")

        # 2a. Exact Voronoi & gap verification over Q
        vor = nd["voronoi"]
        vr = mat_i(vor["vr"], expected_cols=s)
        vr_norm, vr_set, node_vr_complete = check_vr_valid(
            vr, Y_k, s, f"node[{k}].voronoi", allow_unverified_vr=allow_unverified_vr
        )
        all_vr_complete = all_vr_complete and node_vr_complete

        v0_0 = mat_i(vor["v0_0_doubled"], expected_rows=n_cosets, expected_cols=s)
        d0 = vec_f(vor["d0"], expected_len=n_cosets)
        gap_0 = F(vor["gap_0"])
        gap_0_pc = vec_f(vor["gap_0_per_coset"], expected_len=n_cosets)

        qX0: list[Fraction] = []
        min_g0 = None
        for a in range(n_cosets):
            vq = [Fraction(v0_0[a][i], 2) for i in range(s)]
            for i in range(s):
                require((v0_0[a][i] & 1) == ((a >> i) & 1), f"v0_0 parity mismatch at a={a}")
            require(quad_q(Y_k, vq) == d0[a], f"d0[{a}] mismatch")
            qX0.append(quad_q(X_k, vq))
            Yv = [sum(Y_k[i][j] * vq[j] for j in range(s)) for i in range(s)]
            best_g = None
            for r, u in enumerate(vr):
                is_anti = (a != 0) and all(v0_0[a][i] + u[i] == 0 for i in range(s))
                ex = vr_norm[r] + 2 * sum(Yv[i] * u[i] for i in range(s))
                require(ex >= 0, f"Voronoi minimality violated at node={k} a={a} r={r}: {ex}")
                if not is_anti and (best_g is None or ex < best_g):
                    best_g = ex
            require(best_g == gap_0_pc[a] and best_g is not None and best_g > 0, f"gap_0_per_coset[{a}] mismatch")
            if a != 0:
                require(tuple(v0_0[a]) in vr_set, f"VR completeness violated: v0_0[{a}] not in VR(Y_k)")
            if min_g0 is None or best_g < min_g0:
                min_g0 = best_g
        require(min_g0 == gap_0 and gap_0 > 0, "gap_0 mismatch or zero")

        # C-5: For M == 1, d0_red MUST match verified d0
        if M == 1:
            require(d0_red == d0, "M=1 stage0.d0_red != node[0].d0")

        lam1_sq = min(4 * d0[a] for a in range(1, n_cosets))
        require(lam1_sq > 0, "lam1_sq <= 0")

        if not shifted:
            for key in ("v0_z_doubled", "dz", "gap_z", "gap_z_per_coset"):
                require(vor.get(key) is None, f"Contradictory shift field: shifted=false but node[{k}].voronoi.{key} is present")
        v0_z = mat_i(vor["v0_z_doubled"], expected_rows=n_cosets, expected_cols=s) if shifted else None
        dz = vec_f(vor["dz"], expected_len=n_cosets) if shifted else None
        gap_z = F(vor["gap_z"]) if shifted else None
        gap_z_pc = vec_f(vor["gap_z_per_coset"], expected_len=n_cosets) if shifted else None
        qXz: list[Fraction] | None = None
        if shifted:
            require(v0_z is not None and dz is not None and gap_z is not None and gap_z_pc is not None, "Missing shifted Voronoi")
            require(u_k is not None and t_k is not None, "Missing u_k/t_k")
            qXz = []
            min_gz = None
            for a in range(n_cosets):
                v_raw = [Fraction(v0_z[a][i], 2) for i in range(s)]
                for i in range(s):
                    require((v0_z[a][i] & 1) == ((a >> i) & 1), f"v0_z parity mismatch at a={a}")
                v_sh = [v_raw[i] - t_k[i] for i in range(s)]
                require(quad_q(Y_k, v_sh) == dz[a], f"dz[{a}] mismatch")
                qXz.append(quad_q(X_k, v_raw) + 2 * sum(v_raw[i] * u_k[i] for i in range(s)))
                Yv = [sum(Y_k[i][j] * v_sh[j] for j in range(s)) for i in range(s)]
                best_g = None
                for r, u in enumerate(vr):
                    ex = vr_norm[r] + 2 * sum(Yv[i] * u[i] for i in range(s))
                    require(ex >= 0, f"Shifted Voronoi minimality violated at node={k} a={a} r={r}")
                    if best_g is None or ex < best_g:
                        best_g = ex
                require(best_g == gap_z_pc[a] and best_g is not None and best_g > 0, f"gap_z_per_coset[{a}] mismatch")
                if min_gz is None or best_g < min_gz:
                    min_gz = best_g
            require(min_gz == gap_z and gap_z > 0, "gap_z mismatch or zero")
            if M == 1:
                require(dz_red == dz, "M=1 stage0.dz_red != node[0].dz")

        # 2b. Independent Stage-1 Streaming Discrete Poisson-Cauchy Disk-Chain Replay
        s1 = nd["stage1"]
        J_seed = req_int(s1["J_seed"], f"node[{k}].stage1.J_seed", 0, MAX_J)
        require(isinstance(s1["tau_start"], list) and len(s1["tau_start"]) == 2, "tau_start invalid")
        require(isinstance(s1["tau_end"], list) and len(s1["tau_end"]) == 2, "tau_end invalid")
        t_start_re, t_start_im = F(s1["tau_start"][0]), F(s1["tau_start"][1])
        t_end_re, t_end_im = F(s1["tau_end"][0]), F(s1["tau_end"][1])
        require(t_end_re == 1 and t_end_im == 0, "Stage-1 chain must end at tau = 1")
        require(t_start_re > 0 and t_start_im == 0, "Stage-1 chain must start on positive real axis")

        # Verify initial seed tail < 1/8 at tau_start in directed-upward ball arithmetic
        t_start_lo, _ = bc_s1.r_bounds(bc_s1.r_from_frac(t_start_re))
        require(bc_s1.top_tail_bound_ub(s, 0, t_start_lo, gap_0, lam1_sq) < Decimal("0.125"), "Seed tail >= 1/8 (unsh)")
        if shifted:
            require(gap_z is not None, "Missing gap_z")
            require(bc_s1.top_tail_bound_ub(s, 0, t_start_lo, gap_z, lam1_sq) < Decimal("0.125"), "Seed tail >= 1/8 (sh)")

        h0_tr: list[list[CBall]] = [
            eval_leading_ball(
                bc_s1, qX0, j, False,
                [bc_s1.top_tail_bound_ub(s, j, t_start_lo, gap_0_pc[a], lam1_sq) for a in range(n_cosets)],
            )
            for j in range(J_seed + 1)
        ]
        hz_tr: list[list[CBall]] | None = (
            [
                eval_leading_ball(
                    bc_s1, qXz, j, True,
                    [bc_s1.top_tail_bound_ub(s, j, t_start_lo, gap_z_pc[a], lam1_sq) for a in range(n_cosets)],
                )
                for j in range(J_seed + 1)
            ]
            if (shifted and qXz is not None and gap_z_pc is not None)
            else None
        )

        steps = s1["steps"]
        require(isinstance(steps, list) and 0 <= len(steps) <= MAX_STEPS, "Invalid Stage-1 disk chain")
        if len(steps) == 0:
            require(t_start_re == 1 and t_start_im == 0, "Empty Stage-1 chain allowed only when tau_start == (1, 0)")
        prev_re, prev_im = t_start_re, t_start_im

        def eval_at_tau_ball(
            tau_pt: CBall,
            re_lo_pt: Decimal,
            j_top_loc: int,
            J_act_loc: int,
            lock0: list[list[CBall]],
            lockz: list[list[CBall]] | None,
            save_hints: bool,
        ) -> tuple[
            list[list[CBall]],
            list[list[CBall]] | None,
            list[list[CBall]] | None,
            list[list[CBall]] | None,
        ]:
            tails0_top = [bc_s1.top_tail_bound_ub(s, j_top_loc, re_lo_pt, gap_0_pc[a], lam1_sq) for a in range(n_cosets)]
            cur0 = eval_leading_ball(bc_s1, qX0, j_top_loc, False, tails0_top)
            if shifted and qXz is not None and gap_z_pc is not None:
                tailsz_top = [bc_s1.top_tail_bound_ub(s, j_top_loc, re_lo_pt, gap_z_pc[a], lam1_sq) for a in range(n_cosets)]
                curz: list[CBall] | None = eval_leading_ball(bc_s1, qXz, j_top_loc, True, tailsz_top)
            else:
                curz = None
            G0_all: list[list[CBall]] = [[] for _ in range(J_act_loc + 1)]
            Gz_all: list[list[CBall]] | None = [[] for _ in range(J_act_loc + 1)] if shifted else None
            sh0: list[list[CBall]] | None = (
                [
                    eval_leading_ball(
                        bc_s1, qX0, j, False,
                        [bc_s1.top_tail_bound_ub(s, j, re_lo_pt, gap_0_pc[a], lam1_sq) for a in range(n_cosets)],
                    )
                    for j in range(J_seed + 1)
                ]
                if save_hints else None
            )
            shz: list[list[CBall]] | None = (
                [
                    eval_leading_ball(
                        bc_s1, qXz, j, True,
                        [bc_s1.top_tail_bound_ub(s, j, re_lo_pt, gap_z_pc[a], lam1_sq) for a in range(n_cosets)],
                    )
                    for j in range(J_seed + 1)
                ]
                if (save_hints and shifted and qXz is not None and gap_z_pc is not None)
                else None
            )
            if save_hints and j_top_loc <= J_seed and sh0 is not None:
                sh0[j_top_loc] = list(cur0)
                if shz is not None and curz is not None:
                    shz[j_top_loc] = list(curz)
            for l in range(j_top_loc - 1, -1, -1):
                tau_lvl = bc_s1.cb_scale_r(tau_pt, (Decimal(1 << (l + 1)), Decimal(0)))
                G0_l, Gz_l = naive_double_step_ball_complex(bc_s1, cur0, curz, d0, dz, tau_lvl)
                if l <= J_act_loc:
                    G0_all[l] = G0_l
                    if Gz_all is not None and Gz_l is not None:
                        Gz_all[l] = Gz_l
                if l == 0 and not save_hints:
                    break
                nxt0: list[CBall] = []
                nxtz: list[CBall] | None = [] if shifted else None
                for a in range(n_cosets):
                    if l <= J_seed:
                        h0 = lock0[l][a]
                    elif a == 0:
                        h0 = (Decimal(1), Decimal(0), Decimal(0), Decimal(0))
                    else:
                        h0 = bc_s1.cb_scale_r(bc_s1.cb_exp_i_pi(qX0[a], l), (Decimal(2), Decimal(0)))
                    nxt0.append(bc_s1.cb_sqrt_lock(G0_l[a], (h0[0], h0[2]), False, h0))
                    if shifted and Gz_l is not None and nxtz is not None and lockz is not None and qXz is not None:
                        hz = lockz[l][a] if l <= J_seed else bc_s1.cb_exp_i_pi(qXz[a], l)
                        nxtz.append(bc_s1.cb_sqrt_lock(Gz_l[a], (hz[0], hz[2]), False, hz))
                cur0 = nxt0
                curz = nxtz
                if save_hints and l <= J_seed and sh0 is not None:
                    sh0[l] = list(cur0)
                    if shz is not None and curz is not None:
                        shz[l] = list(curz)
            return G0_all, Gz_all, sh0, shz

        s1_bound = s1.get("bound", "l1_n_minus_1")
        require(s1_bound in ("l1_n_minus_1", "parseval_l2_7_10"), f"Unsupported Stage-1 bound mode: {s1_bound!r}")
        use_parseval_l2 = (s1_bound == "parseval_l2_7_10")

        for si, st in enumerate(steps):
            require(isinstance(st["t_cur"], list) and len(st["t_cur"]) == 2, f"t_cur invalid step={si}")
            require(isinstance(st["t_nxt"], list) and len(st["t_nxt"]) == 2, f"t_nxt invalid step={si}")
            c_re, c_im = F(st["t_cur"][0]), F(st["t_cur"][1])
            n_re, n_im = F(st["t_nxt"][0]), F(st["t_nxt"][1])
            rho_q, delta_q = F(st["rho"]), F(st["delta"])
            N_use = req_int(st["N_use"], f"node[{k}].steps[{si}].N_use", 0, MAX_N_USE)
            j_top_s = req_int(st["j_top"], f"node[{k}].steps[{si}].j_top", 1, MAX_J)
            if N_use == 0:
                J_act_s = req_int(st["J_act_top"], f"node[{k}].steps[{si}].J_act_top", -1, 0)
            else:
                J_act_s = req_int(st["J_act_top"], f"node[{k}].steps[{si}].J_act_top", 0, J_seed)

            # Exact rational chain connectivity & closed-disk containment
            require(c_re == prev_re and c_im == prev_im, f"Chain disconnect at node={k} step={si}")
            rho_samp_q = (Fraction(10, 7) * rho_q) if (use_parseval_l2 and N_use > 0) else rho_q
            require(rho_q > 0 and delta_q > rho_samp_q and c_re - delta_q > 0, f"Invalid disk geometry at step={si}")
            dist2 = (n_re - c_re) ** 2 + (n_im - c_im) ** 2
            require(dist2 <= rho_q * rho_q, f"|t_nxt - t_cur| > rho at node={k} step={si}")

            t0_re_b = bc_s1.r_from_frac(c_re)
            t0_im_b = bc_s1.r_from_frac(c_im)
            t0_b: CBall = (t0_re_b[0], t0_re_b[1], t0_im_b[0], t0_im_b[1])
            rho_samp_b = bc_s1.r_from_frac(rho_samp_q)
            min_re_samp_lo, _ = bc_s1.r_bounds(bc_s1.r_from_frac(c_re - rho_samp_q))
            require(min_re_samp_lo > 0, f"Non-positive min_re at node={k} step={si}")

            # Constant-tail skips must hold at the sample nodes as well.
            # With no samples, the two radii are identical.
            for a in range(n_cosets):
                require(
                    bc_s1.top_tail_bound_ub(s, J_seed + 1, min_re_samp_lo, gap_0_pc[a], lam1_sq) < Decimal("0.125"),
                    f"J_seed+1 not constant-disk (unsh) node={k} step={si} a={a}",
                )
                if shifted and gap_z_pc is not None:
                    require(
                        bc_s1.top_tail_bound_ub(s, J_seed + 1, min_re_samp_lo, gap_z_pc[a], lam1_sq) < Decimal("0.125"),
                        f"J_seed+1 not constant-disk (sh) node={k} step={si} a={a}",
                    )
            min_gap_node = min(gap_0, gap_z) if (shifted and gap_z is not None) else gap_0
            require(
                bc_s1.top_tail_bound_ub(s, j_top_s, min_re_samp_lo, min_gap_node, lam1_sq) < Decimal("1e-6"),
                f"j_top={j_top_s} insufficient at node={k} step={si}",
            )

            if N_use == 0:
                # Constant-disk certificate: verify EVERY (j, a) has tail < 1/8 on |t - t_0| <= rho
                for j in range(J_seed + 1):
                    for a in range(n_cosets):
                        require(
                            bc_s1.top_tail_bound_ub(s, j, min_re_samp_lo, gap_0_pc[a], lam1_sq) < Decimal("0.125"),
                            f"Constant-disk tail >= 1/8 (unsh) node={k} step={si} j={j} a={a}",
                        )
                        if shifted and gap_z_pc is not None:
                            require(
                                bc_s1.top_tail_bound_ub(s, j, min_re_samp_lo, gap_z_pc[a], lam1_sq) < Decimal("0.125"),
                                f"Constant-disk tail >= 1/8 (sh) node={k} step={si} j={j} a={a}",
                            )
            else:
                require(
                    N_use >= 3 and 0 <= J_act_s <= J_seed and j_top_s > J_act_s,
                    f"Invalid N_use/J_act/j_top at node={k} step={si}",
                )
                for j in range(J_act_s + 1, J_seed + 1):
                    for a in range(n_cosets):
                        require(
                            bc_s1.top_tail_bound_ub(s, j, min_re_samp_lo, gap_0_pc[a], lam1_sq) < Decimal("0.125"),
                            f"Skipped level j={j} > J_act_top={J_act_s} not constant-disk (unsh) node={k} step={si}",
                        )
                        if shifted and gap_z_pc is not None:
                            require(
                                bc_s1.top_tail_bound_ub(s, j, min_re_samp_lo, gap_z_pc[a], lam1_sq) < Decimal("0.125"),
                                f"Skipped level j={j} > J_act_top={J_act_s} not constant-disk (sh) node={k} step={si}",
                            )
                c_re_lo, _ = bc_s1.r_bounds(t0_re_b)
                G0_c, Gz_c, _, _ = eval_at_tau_ball(t0_b, c_re_lo, j_top_s, J_act_s, h0_tr, hz_tr, False)
                D_sum_0_ub = [[Decimal(0)] * n_cosets for _ in range(J_act_s + 1)]
                D_sum_z_ub = [[Decimal(0)] * n_cosets for _ in range(J_act_s + 1)] if shifted else None
                for m in range(N_use):
                    ang_b = bc_s1.r_mul(bc_s1.r_from_frac(Fraction(2 * m, N_use)), bc_s1.pi_ball)
                    cs_b, sn_b = bc_s1.r_cos_sin(ang_b)
                    wm_re = bc_s1.r_add(t0_re_b, bc_s1.r_mul(rho_samp_b, cs_b))
                    wm_im = bc_s1.r_add(t0_im_b, bc_s1.r_mul(rho_samp_b, sn_b))
                    wm_re_lo, _ = bc_s1.r_bounds(wm_re)
                    require(wm_re_lo > 0, f"Sample point w_m left UHP node={k} step={si} m={m}")
                    w_m: CBall = (wm_re[0], wm_re[1], wm_im[0], wm_im[1])
                    G0_m, Gz_m, _, _ = eval_at_tau_ball(w_m, wm_re_lo, j_top_s, J_act_s, h0_tr, hz_tr, False)
                    for j in range(J_act_s + 1):
                        for a in range(n_cosets):
                            _, d0_ub = bc_s1.cb_abs_bounds(bc_s1.cb_sub(G0_m[j][a], G0_c[j][a]))
                            inc0 = bc_s1.ce.multiply(d0_ub, d0_ub) if use_parseval_l2 else d0_ub
                            D_sum_0_ub[j][a] = bc_s1.ce.add(D_sum_0_ub[j][a], inc0)
                            if shifted and D_sum_z_ub is not None and Gz_m is not None and Gz_c is not None:
                                _, dz_ub = bc_s1.cb_abs_bounds(bc_s1.cb_sub(Gz_m[j][a], Gz_c[j][a]))
                                incz = bc_s1.ce.multiply(dz_ub, dz_ub) if use_parseval_l2 else dz_ub
                                D_sum_z_ub[j][a] = bc_s1.ce.add(D_sum_z_ub[j][a], incz)
                total_s1_samples += N_use + 1

                # Verify Single-Circle Zero-Free Inequality in directed ball arithmetic
                p_frac = rho_q / delta_q
                q_frac = rho_samp_q / delta_q
                _, p_hi = bc_s1.r_bounds(bc_s1.r_from_frac(p_frac))
                _, q_hi = bc_s1.r_bounds(bc_s1.r_from_frac(q_frac))
                require(p_hi < Decimal(1) and q_hi < Decimal(1), f"p_hi/q_hi >= 1 at node={k} step={si}")
                pN_hi = Decimal(1)
                qN_hi = Decimal(1)
                for _ in range(N_use):
                    pN_hi = bc_s1.ce.multiply(pN_hi, p_hi)
                    qN_hi = bc_s1.ce.multiply(qN_hi, q_hi)
                one_m_qN_lo = bc_s1.fl.subtract(Decimal(1), qN_hi)
                require(one_m_qN_lo > 0, f"Degenerate alias denominator node={k} step={si}")
                coeff_hi = bc_s1.ce.divide(Decimal(N_use - 1), Decimal(N_use))

                # The simultaneous sums are provisional. Establish their
                # authenticity downward, starting with the top tail enclosure.
                for j in range(J_act_s, -1, -1):
                    full_radius = use_parseval_l2 and j > 0
                    r_hi, rN_hi = (q_hi, qN_hi) if full_radius else (p_hi, pN_hi)
                    one_m_r_lo = bc_s1.fl.subtract(Decimal(1), r_hi)
                    require(one_m_r_lo > 0, f"Degenerate radius node={k} step={si}")
                    term1_hi = bc_s1.ce.divide(rN_hi, one_m_r_lo)
                    term2_hi = bc_s1.ce.divide(bc_s1.ce.multiply(r_hi, qN_hi), bc_s1.fl.multiply(one_m_r_lo, one_m_qN_lo))
                    alias_fac_hi = bc_s1.ce.add(term1_hi, term2_hi)
                    # Cauchy-Schwarz over N-1 nonconstant modes at R.
                    # At level zero the 7/10 shrink bounds their squared weights by 1.
                    modes = Decimal(N_use - 1 if full_radius else 1)
                    rms_factor = bc_s1.ce.divide(modes, Decimal(N_use))
                    scale_an_lo, _ = bc_s1.r_bounds(bc_s1.r_from_frac((c_re - delta_q) * lam1_sq * (1 << j)))
                    E_j_hi = bc_s1.shell_E_ub(s, scale_an_lo)
                    M_j_hi = bc_s1.ce.multiply(E_j_hi, E_j_hi)
                    T_alias_hi = bc_s1.ce.multiply(M_j_hi, alias_fac_hi)
                    for a in range(n_cosets):
                        if bc_s1.top_tail_bound_ub(s, j, min_re_samp_lo, gap_0_pc[a], lam1_sq) >= Decimal("0.125"):
                            var0_ub = (
                                bc_s1.r_sqrt_hi(bc_s1.ce.multiply(D_sum_0_ub[j][a], rms_factor))
                                if use_parseval_l2
                                else bc_s1.ce.multiply(coeff_hi, D_sum_0_ub[j][a])
                            )
                            lhs_ub = bc_s1.ce.add(var0_ub, T_alias_hi)
                            Gc0_lb, _ = bc_s1.cb_abs_bounds(G0_c[j][a])
                            rhs_lb = bc_s1.fl.multiply(Decimal("0.9375"), Gc0_lb)
                            require(lhs_ub < rhs_lb, f"Stream-PC cert failed (unsh) node={k} step={si} j={j} a={a}: {lhs_ub} >= {rhs_lb}")
                        if shifted and gap_z_pc is not None and D_sum_z_ub is not None and Gz_c is not None:
                            if bc_s1.top_tail_bound_ub(s, j, min_re_samp_lo, gap_z_pc[a], lam1_sq) >= Decimal("0.125"):
                                varz_ub = (
                                    bc_s1.r_sqrt_hi(bc_s1.ce.multiply(D_sum_z_ub[j][a], rms_factor))
                                    if use_parseval_l2
                                    else bc_s1.ce.multiply(coeff_hi, D_sum_z_ub[j][a])
                                )
                                lhs_ub = bc_s1.ce.add(varz_ub, T_alias_hi)
                                Gcz_lb, _ = bc_s1.cb_abs_bounds(Gz_c[j][a])
                                rhs_lb = bc_s1.fl.multiply(Decimal("0.9375"), Gcz_lb)
                                require(lhs_ub < rhs_lb, f"Stream-PC cert failed (sh) node={k} step={si} j={j} a={a}: {lhs_ub} >= {rhs_lb}")

            # Advance independently tracked hint balls to t_nxt
            tnxt_re_b = bc_s1.r_from_frac(n_re)
            tnxt_im_b = bc_s1.r_from_frac(n_im)
            tnxt_re_lo, _ = bc_s1.r_bounds(tnxt_re_b)
            require(tnxt_re_lo > 0, f"Non-positive Re(t_nxt) at node={k} step={si}")
            tnxt_b: CBall = (tnxt_re_b[0], tnxt_re_b[1], tnxt_im_b[0], tnxt_im_b[1])
            _, _, new_h0, new_hz = eval_at_tau_ball(tnxt_b, tnxt_re_lo, j_top_s, 0, h0_tr, hz_tr, True)
            require(new_h0 is not None, "Failed to advance hints")
            h0_tr = new_h0
            hz_tr = new_hz
            prev_re, prev_im = n_re, n_im
            total_s1_steps += 1

        require(prev_re == 1 and prev_im == 0, f"Stage-1 chain did not reach tau=1 (ended at {prev_re}+{prev_im}i)")

        # Verify independently tracked hint balls match certificate hints at t = 1
        s2 = nd["stage2"]
        J_hi = req_int(s2["J_hi"], f"node[{k}].stage2.J_hi", max(1, J_seed), MAX_J)
        verify_jhi_tail_lt_2negB(s, J_hi, gap_0, lam1_sq, B, pi_val, f"node[{k}].unsh")
        if shifted and gap_z is not None:
            verify_jhi_tail_lt_2negB(s, J_hi, gap_z, lam1_sq, B, pi_val, f"node[{k}].sh")

        require(isinstance(s2["hints_0"], list) and len(s2["hints_0"]) == J_seed + 1, "hints_0 wrong length")
        if shifted:
            require(isinstance(s2["hints_z"], list) and len(s2["hints_z"]) == J_seed + 1, "hints_z wrong length")
        else:
            require(s2.get("hints_z") is None, f"Contradictory shift field: shifted=false but node[{k}].stage2.hints_z is present")
        for j in range(J_seed + 1):
            require(isinstance(s2["hints_0"][j], list) and len(s2["hints_0"][j]) == n_cosets, "hints_0 row wrong len")
            if shifted:
                require(isinstance(s2["hints_z"][j], list) and len(s2["hints_z"][j]) == n_cosets, "hints_z row wrong len")
            for a in range(n_cosets):
                h0p = s2["hints_0"][j][a]
                require(isinstance(h0p, list) and len(h0p) == 2, "hints_0 entry len != 2")
                hc_r, hc_i = bc_s1.r_from_dec(D(h0p[0], "hint0_re")), bc_s1.r_from_dec(D(h0p[1], "hint0_im"))
                hc_b: CBall = (hc_r[0], hc_r[1], hc_i[0], hc_i[1])
                hi_b = h0_tr[j][a]
                dot_b = bc_s1.r_add(bc_s1.r_mul(hc_r, (hi_b[0], hi_b[1])), bc_s1.r_mul(hc_i, (hi_b[2], hi_b[3])))
                dot_lb, _ = bc_s1.r_bounds(dot_b)
                _, hc_ub = bc_s1.cb_abs_bounds(hc_b)
                _, hi_ub = bc_s1.cb_abs_bounds(hi_b)
                hint_cos = Decimal("0.75") if len(steps) == 0 else Decimal("0.875")
                require(
                    dot_lb > bc_s1.ce.multiply(hint_cos, bc_s1.ce.multiply(hc_ub, hi_ub)),
                    f"Stage-1 hint0 mismatch node={k} j={j} a={a}",
                )
                if shifted and hz_tr is not None:
                    hzp = s2["hints_z"][j][a]
                    require(isinstance(hzp, list) and len(hzp) == 2, "hints_z entry len != 2")
                    hcz_r, hcz_i = bc_s1.r_from_dec(D(hzp[0], "hintz_re")), bc_s1.r_from_dec(D(hzp[1], "hintz_im"))
                    hcz_b: CBall = (hcz_r[0], hcz_r[1], hcz_i[0], hcz_i[1])
                    hiz_b = hz_tr[j][a]
                    dotz_b = bc_s1.r_add(bc_s1.r_mul(hcz_r, (hiz_b[0], hiz_b[1])), bc_s1.r_mul(hcz_i, (hiz_b[2], hiz_b[3])))
                    dotz_lb, _ = bc_s1.r_bounds(dotz_b)
                    _, hcz_ub = bc_s1.cb_abs_bounds(hcz_b)
                    _, hiz_ub = bc_s1.cb_abs_bounds(hiz_b)
                    require(
                        dotz_lb > bc_s1.ce.multiply(hint_cos, bc_s1.ce.multiply(hcz_ub, hiz_ub)),
                        f"Stage-1 hintz mismatch node={k} j={j} a={a}",
                    )

        # 2c. Independent Stage-2 Rigorous Outward-Rounded O(4^s) Scalar Doubling + Invariant (iv)
        if not skip_s2:
            assert bc_s2 is not None
            tails_0 = [bc_s2.top_tail_bound_ub(s, J_hi, Decimal(1), gap_0_pc[a], lam1_sq) for a in range(n_cosets)]
            cur0_b = eval_leading_ball(bc_s2, qX0, J_hi, False, tails_0)
            if shifted and qXz is not None and gap_z_pc is not None:
                tails_z = [bc_s2.top_tail_bound_ub(s, J_hi, Decimal(1), gap_z_pc[a], lam1_sq) for a in range(n_cosets)]
                curz_b: list[CBall] | None = eval_leading_ball(bc_s2, qXz, J_hi, True, tails_z)
            else:
                curz_b = None
            for j in range(J_hi - 1, -1, -1):
                tau_c_int = 1 << (j + 1)
                G0_j, Gz_j = naive_double_step_ball(bc_s2, cur0_b, curz_b, d0, dz, tau_c_int)
                nxt0_b: list[CBall] = []
                nxtz_b: list[CBall] | None = [] if shifted else None
                for a in range(n_cosets):
                    lh0 = (h0_tr[j][a][0], h0_tr[j][a][2]) if j <= J_seed else eval_leading(qX0, j, False, pi_val)[a]
                    nxt0_b.append(bc_s2.cb_sqrt_lock(G0_j[a], lh0, True))
                    if shifted and Gz_j is not None and nxtz_b is not None and hz_tr is not None and qXz is not None:
                        lhz = (hz_tr[j][a][0], hz_tr[j][a][2]) if j <= J_seed else eval_leading(qXz, j, True, pi_val)[a]
                        nxtz_b.append(bc_s2.cb_sqrt_lock(Gz_j[a], lhz, True))
                cur0_b = nxt0_b
                curz_b = nxtz_b

            g_use_b = curz_b if (shifted and curz_b is not None) else cur0_b
            if M == 1:
                H_nodes.append(g_use_b)
            else:
                # Exact centered factor c_cent (Alg A.4 Step 5) in rigorous ball arithmetic:
                #   (v - t')^T Delta_X (v - t') + 2 (v - t')^T L_W^T a_u
                #     = (v^T Delta_X v + 2 v^T Delta_u) + C_X,   C_X = -2 t'^T Delta_u - t'^T Delta_X t',
                #   and C_Y = -2 t'^T Delta_w - t'^T Delta_Y t'.
                #   Hence c_cent = exp(pi * ((dz_red - base_sh) - (dz_k - node_sh) - zeta_k * C_Y))
                #                  * exp(i * pi * zeta_k * C_X).
                require(Delta_X is not None and Delta_Y is not None, "Missing Delta_X/Delta_Y")
                H_k: list[CBall] = []
                base_sh = quad_q(Y_red, t_prime) if (shifted and t_prime is not None) else Fraction(0)
                node_sh = quad_q(Y_k, t_k) if (shifted and t_k is not None) else Fraction(0)
                for a in range(n_cosets):
                    if shifted:
                        require(Delta_u is not None and Delta_w is not None, "Missing Delta_u/Delta_w")
                        require(t_prime is not None and t_k is not None, "Missing t_prime/t_k")
                        cent_re = -2 * sum(t_prime[i] * Delta_w[i] for i in range(s)) - quad_q(Delta_Y, t_prime)
                        cent_im = -2 * sum(t_prime[i] * Delta_u[i] for i in range(s)) - quad_q(Delta_X, t_prime)
                        exp_arg = dz_red[a] - base_sh - (dz[a] if dz is not None else d0[a]) + node_sh - zeta_k * cent_re
                        im_arg = zeta_k * cent_im
                    else:
                        exp_arg = d0_red[a] - d0[a]
                        im_arg = Fraction(0)
                    mag_b = bc_s2.r_exp(bc_s2.r_mul(bc_s2.pi_ball, bc_s2.r_from_frac(exp_arg)))
                    if im_arg == 0:
                        H_k.append(bc_s2.cb_scale_r(g_use_b[a], mag_b))
                    else:
                        ph_b = bc_s2.cb_exp_i_pi(im_arg, 0)
                        H_k.append(bc_s2.cb_mul(bc_s2.cb_scale_r(ph_b, mag_b), g_use_b[a]))
                H_nodes.append(H_k)

    # 3. Independent Interpolation, Finalization & Certified Output Ball Containment
    g_cert = cert["output"]["g"]
    t_cert = cert["output"]["theta_tilde"]
    require(isinstance(g_cert, list) and len(g_cert) == n_cosets, "output.g wrong length")
    require(isinstance(t_cert, list) and len(t_cert) == n_cosets, "output.theta_tilde wrong length")
    max_rad_seen = Decimal(0)
    max_log2_rad: Decimal | None = None
    max_diff_seen = Decimal(0)

    if skip_s2:
        # Check every output ball's finiteness & Euclidean radius < 2^{-B} in exact exponent-aware log2 space
        log2_target = Decimal(-B)
        for a_orig in range(n_cosets):
            for label, ball in (("g", g_cert[a_orig]), ("theta_tilde", t_cert[a_orig])):
                require(isinstance(ball, list) and len(ball) == 4, f"{label}[{a_orig}] ball len != 4")
                _rm, rr, _im, ir = D(ball[0], f"{label}.rm"), D(ball[1], f"{label}.rr"), D(ball[2], f"{label}.im"), D(ball[3], f"{label}.ir")
                l2_ub = cert_rad_log2_ub(rr, ir, f"{label}[{a_orig}]")
                if l2_ub is None:
                    continue
                require(l2_ub < log2_target, f"{label}[{a_orig}] log2(rad) <= {l2_ub:.2f} >= -{B}")
                if max_log2_rad is None or l2_ub > max_log2_rad:
                    max_log2_rad = l2_ub
                m_comp = rr if rr >= ir else ir
                if m_comp > max_rad_seen:
                    max_rad_seen = m_comp
    else:
        assert bc_s2 is not None
        if M == 1:
            g_red_b = H_nodes[0]
        else:
            require(bary_w0_exact is not None, "Missing bary_w0_exact")
            g_red_b = []
            for a in range(n_cosets):
                acc = bc_s2.cb_zero()
                for k in range(M):
                    acc = bc_s2.cb_add(acc, bc_s2.cb_scale_r(H_nodes[k][a], bc_s2.r_from_frac(bary_w0_exact[k])))
                # Add independently verified Bernstein Chebyshev truncation bound to radius
                g_red_b.append(bc_s2.cb_add_err(acc, cheb_req_ub))

        phi_qp_b = bc_s2.cb_exp_i_pi(phi_qp_exp, 0) if (shifted and phi_qp_exp != 0) else (Decimal(1), Decimal(0), Decimal(0), Decimal(0))
        d_base = dz_red if shifted else d0_red
        target_rad = bc_s2.fl.divide(Decimal(1), Decimal(1 << B))

        for a_red in range(n_cosets):
            a_orig = red_to_orig[a_red]
            gv_b = g_red_b[a_red]
            if shifted and k_qp is not None:
                gv_b = bc_s2.cb_mul(gv_b, phi_qp_b)
                parity = sum(((a_red >> i) & 1) * (k_qp[i] & 1) for i in range(s)) & 1
                if parity:
                    gv_b = bc_s2.cb_neg(gv_b)
            scale_d = bc_s2.r_exp(bc_s2.r_neg(bc_s2.r_mul(bc_s2.pi_ball, bc_s2.r_from_frac(d_base[a_red]))))
            tv_b = bc_s2.cb_scale_r(gv_b, scale_d)

            for label, val_b, ball in (("g", gv_b, g_cert[a_orig]), ("theta_tilde", tv_b, t_cert[a_orig])):
                require(isinstance(ball, list) and len(ball) == 4, f"{label}[{a_orig}] ball len != 4")
                rm, rr, im, ir = D(ball[0], f"{label}.rm"), D(ball[1], f"{label}.rr"), D(ball[2], f"{label}.im"), D(ball[3], f"{label}.ir")
                require(rr >= 0 and ir >= 0, f"{label}[{a_orig}] negative radius")
                euclid_rad_ub = bc_s2.r_sqrt_hi(bc_s2.ce.add(bc_s2.ce.multiply(rr, rr), bc_s2.ce.multiply(ir, ir)))
                require(
                    euclid_rad_ub < target_rad,
                    f"{label}[{a_orig}] radius {euclid_rad_ub} >= 2^{-B}",
                )
                if euclid_rad_ub > max_rad_seen:
                    max_rad_seen = euclid_rad_ub
                # Rigorous enclosure containment: certified ball [vm +- vr] MUST lie inside [rm +- rr]
                dr_ub = max(bc_s2.ce.subtract(val_b[0], rm), bc_s2.ce.subtract(rm, val_b[0]))
                di_ub = max(bc_s2.ce.subtract(val_b[2], im), bc_s2.ce.subtract(im, val_b[2]))
                need_re = bc_s2.ce.add(dr_ub, val_b[1])
                need_im = bc_s2.ce.add(di_ub, val_b[3])
                if max(dr_ub, di_ub) > max_diff_seen:
                    max_diff_seen = max(dr_ub, di_ub)
                require(
                    need_re <= rr and need_im <= ir,
                    f"{label}[{a_orig}] independent certified enclosure not contained in submitted box: "
                    f"|dr|+vr_re={need_re} (rr={rr}, vr_re={val_b[1]}), |di|+vr_im={need_im} (ir={ir}, vr_im={val_b[3]})",
                )

    summary = {
        "s": s,
        "B": B,
        "shifted": shifted,
        "M_nodes": M,
        "s1_steps": total_s1_steps,
        "s1_samples": total_s1_samples,
        "stage2_replayed": not skip_s2,
        "vr_complete": all_vr_complete,
        "max_rad": str(max_rad_seen),
        "max_log2_rad": (str(max_log2_rad) if max_log2_rad is not None else "-inf"),
        "max_diff": str(max_diff_seen),
    }
    if verbose:
        base_tag = "STAGE0+1+RAD" if skip_s2 else "FULL-E2E"
        mode_tag = base_tag if all_vr_complete else f"{base_tag}+CONDITIONAL-VR"
        rad_str = (
            f"max_log2_rad={max_log2_rad:.2f} (< -{B})" if (skip_s2 and max_log2_rad is not None)
            else f"max_rad={max_rad_seen:.3e} (< 2^-{B})"
        )
        print(
            f"  [CERT PASS/{mode_tag}] s={s} B={B} shifted={shifted} M={M} "
            f"s1_steps={total_s1_steps} s1_samples={total_s1_samples} "
            f"{rad_str}"
            + (f" max_indep_diff={max_diff_seen:.3e}" if not skip_s2 else "")
        )
    return summary


def run_self_test() -> None:
    """Emit live certificates from build/theta_cli (M=1 direct & M>1 Chebyshev)
    and verify both PASS and adversarial tamper-rejection negative controls."""
    here = os.path.dirname(os.path.abspath(__file__))
    cli = os.path.join(here, "build", "theta_cli")
    require(os.path.exists(cli), f"Missing {cli}; run `make cli` first")

    print("Tier 2 Proof-Carrying Certificate Independent Verifier Self-Test")
    with tempfile.TemporaryDirectory() as td:
        cases = [
            ("F_2 unshifted direct (64b)", ["--s", "2", "--B", "64", "--direct"]),
            ("F_2 shifted direct (64b)", ["--s", "2", "--B", "64", "--direct", "--shifted"]),
            ("F_3 unshifted direct (96b)", ["--s", "3", "--B", "96", "--direct"]),
            ("F_2 full Alg A.4 Chebyshev (48b)", ["--s", "2", "--B", "48", "--chebyshev"]),
            ("F_2 unshifted Alg A.5 M=1 (64b)", ["--s", "2", "--B", "64", "--aux-shift"]),
            ("F_2 shifted Alg A.5 M=1 (64b)", ["--s", "2", "--B", "64", "--aux-shift", "--shifted"]),
        ]
        sample_cert: dict[str, Any] | None = None
        sample_cheb_cert: dict[str, Any] | None = None
        sample_aux_cert: dict[str, Any] | None = None
        for idx, (label, args) in enumerate(cases):
            cpath = os.path.join(td, f"cert_{idx}.json")
            cmd = [cli] + args + ["--emit-cert", cpath]
            subprocess.run(cmd, capture_output=True, text=True, check=True)
            with open(cpath, "r", encoding="utf-8") as f:
                cert = json.load(f)
            print(f"  Case {idx + 1}: {label}")
            verify_certificate(cert, verbose=True)
            if idx == 1:
                sample_cert = cert
            if idx == 3:
                sample_cheb_cert = cert
            if idx == 5:
                sample_aux_cert = cert

        # Adversarial Tamper-Rejection Negative Controls on shifted F_2 certificate
        require(sample_cert is not None and sample_cheb_cert is not None, "Missing sample certs")
        tampers: list[tuple[str, Any]] = []

        def t_flip_hint(c: dict[str, Any]) -> None:
            h = c["nodes"][0]["stage2"]["hints_0"][0][1]
            c["nodes"][0]["stage2"]["hints_0"][0][1] = [str(-Decimal(h[0])), str(-Decimal(h[1]))]

        def t_shrink_rho(c: dict[str, Any]) -> None:
            st = c["nodes"][0]["stage1"]["steps"][0]
            st["rho"] = str(Fraction(st["rho"]) / 100)

        def t_bad_gap(c: dict[str, Any]) -> None:
            c["nodes"][0]["voronoi"]["gap_0"] = str(Fraction(c["nodes"][0]["voronoi"]["gap_0"]) + 1)

        def t_bad_voronoi(c: dict[str, Any]) -> None:
            v = int(c["nodes"][0]["voronoi"]["v0_0_doubled"][1][0])
            c["nodes"][0]["voronoi"]["v0_0_doubled"][1][0] = str(v + 4)

        def t_bad_U(c: dict[str, Any]) -> None:
            c["stage0"]["U"][0][0] = str(int(c["stage0"]["U"][0][0]) + 1)

        def t_shift_output(c: dict[str, Any]) -> None:
            b = c["output"]["theta_tilde"][0]
            c["output"]["theta_tilde"][0][0] = str(Decimal(b[0]) + Decimal("1e-5"))

        def t_bad_jhi(c: dict[str, Any]) -> None:
            c["nodes"][0]["stage2"]["J_hi"] = 1

        def t_bad_d0_red(c: dict[str, Any]) -> None:
            c["stage0"]["d0_red"][1] = str(Fraction(c["stage0"]["d0_red"][1]) + 1)

        def t_bad_jseed_neg(c: dict[str, Any]) -> None:
            c["nodes"][0]["stage1"]["J_seed"] = -1

        def t_incomplete_vr(c: dict[str, Any]) -> None:
            # Drop the last pair from VR (or duplicate an existing vector)
            vr = c["nodes"][0]["voronoi"]["vr"]
            vr[-1] = list(vr[0])

        def t_sublattice_vr(c: dict[str, Any]) -> None:
            # Index-3 sublattice 3Z x Z forgery (full Q-rank but HNF pivot != 1)
            vr = c["nodes"][0]["voronoi"]["vr"]
            for u in vr:
                u[0] = str(3 * int(u[0]))

        def t_dropped_vr_pair(c: dict[str, Any]) -> None:
            # Centrally symmetric, Z-spanning, yet missing a genuine VR(Y) antipodal pair
            vr = c["nodes"][0]["voronoi"]["vr"]
            if len(vr) > 4:
                drop_v = tuple(int(x) for x in vr[-1])
                drop_neg = tuple(-x for x in drop_v)
                c["nodes"][0]["voronoi"]["vr"] = [
                    u for u in vr if tuple(int(x) for x in u) not in (drop_v, drop_neg)
                ]

        tampers = [
            ("flipped Stage-1 sign hint", t_flip_hint),
            ("shrunk disk radius rho (breaks |t_nxt-t_cur|<=rho)", t_shrink_rho),
            ("inflated Voronoi gap_0", t_bad_gap),
            ("non-minimal coset vector v0_0", t_bad_voronoi),
            ("corrupted unimodular matrix U", t_bad_U),
            ("shifted output ball midpoint", t_shift_output),
            ("under-sized Stage-2 J_hi", t_bad_jhi),
            ("tampered stage0.d0_red", t_bad_d0_red),
            ("negative Stage-1 J_seed", t_bad_jseed_neg),
            ("duplicate/incomplete VR basis", t_incomplete_vr),
            ("proper sublattice 3Z x Z VR forgery", t_sublattice_vr),
            ("missing genuine VR(Y) antipodal pair", t_dropped_vr_pair),
        ]
        for name, mut in tampers:
            bad = copy.deepcopy(sample_cert)
            mut(bad)
            rejected = False
            try:
                verify_certificate(bad, verbose=False)
            except VerificationError:
                rejected = True
            require(rejected, f"Tamper control NOT rejected: {name}")
            print(f"  [TAMPER REJECTED] {name}")

        # Adversarial Tamper-Rejection on M > 1 Chebyshev certificate (C-2, C-5)
        def t_cheb_inflate_err(c: dict[str, Any]) -> None:
            c["stage0"]["chebyshev"]["cheb_err_ub"] = ["1e100", "0"]
            c["output"]["theta_tilde"][0][0] = "999.0"

        def t_cheb_inflate_mu(c: dict[str, Any]) -> None:
            c["stage0"]["mu_sq"] = ["1000.0", "0"]

        for name, mut in [
            ("Chebyshev inflated cheb_err_ub slack bypass", t_cheb_inflate_err),
            ("Chebyshev inflated stage0.mu_sq", t_cheb_inflate_mu),
        ]:
            bad = copy.deepcopy(sample_cheb_cert)
            mut(bad)
            rejected = False
            try:
                verify_certificate(bad, verbose=False)
            except VerificationError:
                rejected = True
            require(rejected, f"Chebyshev tamper control NOT rejected: {name}")
            print(f"  [TAMPER REJECTED] {name}")

        # 3 Adversarial Tamper-Rejection Negative Controls on the shifted Alg A.5 M=1 certificate
        require(sample_aux_cert is not None, "Missing aux sample cert")

        def t_aux_bad_shift(c: dict[str, Any]) -> None:
            c["aux_shift"]["slots"][1]["t_m"][0] = str(Fraction(c["aux_shift"]["slots"][1]["t_m"][0]) + Fraction(1, 100))

        def t_aux_flip_hint(c: dict[str, Any]) -> None:
            h = c["aux_shift"]["slots"][0]["hints"][0][1]
            c["aux_shift"]["slots"][0]["hints"][0][1] = [str(-Decimal(h[0])), str(-Decimal(h[1]))]

        def t_aux_shrink_rho(c: dict[str, Any]) -> None:
            st = c["aux_shift"]["stage1"]["steps"][0]
            st["rho"] = str(Fraction(st["rho"]) / 100)

        for name, mut in [
            ("Alg A.5 corrupted shift relation t_2 != 2 t_1", t_aux_bad_shift),
            ("Alg A.5 flipped Stage-1 shifted hint", t_aux_flip_hint),
            ("Alg A.5 shrunk disk radius rho", t_aux_shrink_rho),
        ]:
            bad = copy.deepcopy(sample_aux_cert)
            mut(bad)
            rejected = False
            try:
                verify_certificate(bad, verbose=False)
            except VerificationError:
                rejected = True
            require(rejected, f"Aux-shift tamper control NOT rejected: {name}")
            print(f"  [TAMPER REJECTED] {name}")

        # Regression controls for C2 (Audit #3): false-enclosure rejection on direct & aux paths
        # (a) Direct s=1, Omega=2i, B=14, J_hi=1 invalid ball (center 1.00367, rad 6e-5)
        bad_direct_b14 = {
            "format": "libthetasolver-cert-v1", "version": "1.0.0", "s": 1, "B": 14,
            "shifted": False, "M_nodes": 1,
            "input": {"X": [["0"]], "Y": [["2"]]},
            "stage0": {
                "U": [["1"]], "U_inv": [["1"]], "X_red": [["0"]], "Y_red": [["2"]],
                "red_to_orig": [0, 1], "d0_red": ["0", "1/2"],
                "L_W_hat": [["1"]], "W_unit_hat": [["1"]], "mu_sq": ["0.8660254037844386", "1e-16"],
            },
            "nodes": [{
                "k": 0, "zeta": "0", "X_k": [["0"]], "Y_k": [["2"]],
                "voronoi": {"vr": [["1"], ["-1"]], "v0_0_doubled": [["0"], ["-1"]],
                            "d0": ["0", "1/2"], "gap_0": "2", "gap_0_per_coset": ["2", "4"]},
                "stage1": {"J_seed": 0, "J_init": 1, "P_pc": 64, "tau_start": ["1", "0"], "tau_end": ["1", "0"],
                           "steps": [{"t_cur": ["1", "0"], "t_nxt": ["1", "0"], "rho": "1/4", "delta": "1/2",
                                      "N_use": 0, "j_top": 3, "J_act_top": 0}]},
                "stage2": {"J_seed": 0, "J_hi": 1, "P_hi": 64, "hints_0": [[["1", "0"], ["2", "0"]]]},
            }],
            "output": {
                "g": [["1.00367", "0.000060", "0", "0"], ["2.0000000000000000", "0.000060", "0", "0"]],
                "theta_tilde": [["1.00367", "0.000060", "0", "0"], ["0.4157593944564652", "0.000060", "0", "0"]],
            },
        }
        rejected_b14 = False
        try:
            verify_certificate(bad_direct_b14, verbose=False)
        except VerificationError:
            rejected_b14 = True
        require(rejected_b14, "Direct false enclosure (s=1, B=14, J_hi=1) NOT rejected!")
        print("  [TAMPER REJECTED] direct false enclosure (s=1, B=14, J_hi=1 unpropagated tail)")

        # (b) Direct s=1, Omega=i, B=64, J_hi=4 false enclosure (error > 2^-64, rad < 2^-64)
        bad_direct_b64 = {
            "format": "libthetasolver-cert-v1", "version": "1.0.0", "s": 1, "B": 64,
            "shifted": False, "M_nodes": 1,
            "input": {"X": [["0"]], "Y": [["1"]]},
            "stage0": {
                "U": [["1"]], "U_inv": [["1"]], "X_red": [["0"]], "Y_red": [["1"]],
                "red_to_orig": [0, 1], "d0_red": ["0", "1/4"],
                "L_W_hat": [["81047324799079845602864124621864229791751/87112285931760246646623899502532662132736"]],
                "W_unit_hat": [["6568668857087542935419207721106383313130049110808187384582458376735691976827646001/7588550360256754183279148073529370729071901715047420004889892225542594864082845696"]],
                "mu_sq": ["0.8660254037844386467637231707529361834714", "1e-39"],
            },
            "nodes": [{
                "k": 0, "zeta": "0", "X_k": [["0"]], "Y_k": [["1"]],
                "voronoi": {"vr": [["1"], ["-1"]], "v0_0_doubled": [["0"], ["-1"]],
                            "d0": ["0", "1/4"], "gap_0": "1", "gap_0_per_coset": ["1", "2"]},
                "stage1": {"J_seed": 1, "J_init": 5, "P_pc": 64, "tau_start": ["2", "0"], "tau_end": ["1", "0"],
                           "steps": [{"t_cur": ["2", "0"], "t_nxt": ["1", "0"], "rho": "1", "delta": "3/2",
                                      "N_use": 16, "j_top": 6, "J_act_top": 1}]},
                "stage2": {"J_seed": 1, "J_hi": 4, "P_hi": 150,
                           "hints_0": [[["1", "0"], ["2", "0"]], [["1", "0"], ["2", "0"]]]},
            }],
            "output": {
                "g": [["1.0864348112133080145209011401227304", "5.415e-20", "0", "0"],
                      ["2.0037348984882403346111304223161155", "1e-21", "0", "0"]],
                "theta_tilde": [["1.0864348112133080145209011401227304", "5.415e-20", "0", "0"],
                                ["0.9135791381561168214069894924208847", "1e-21", "0", "0"]],
            },
        }
        rejected_b64 = False
        try:
            verify_certificate(bad_direct_b64, verbose=False)
        except VerificationError:
            rejected_b64 = True
        require(rejected_b64, "Direct false enclosure (s=1, B=64, J_hi=4) NOT rejected!")
        print("  [TAMPER REJECTED] direct false enclosure (s=1, B=64, J_hi=4 unpropagated tail)")

        # (c) Aux-shift tampered tight-radius box (smaller than propagated replay radius)
        bad_aux_rad = copy.deepcopy(sample_aux_cert)
        bad_aux_rad["output"]["theta_tilde"][0][1] = "1e-100"
        bad_aux_rad["output"]["theta_tilde"][0][3] = "1e-100"
        rejected_aux_rad = False
        try:
            verify_certificate(bad_aux_rad, verbose=False)
        except VerificationError:
            rejected_aux_rad = True
        require(rejected_aux_rad, "Aux-shift undersized output radius NOT rejected!")
        print("  [TAMPER REJECTED] Alg A.5 undersized output radius (not containing certified replay ball)")

        # (d) Audit regressions: unit-cap W_unit forgery, underflow [0,0], ambient-prec negation,
        #     rank-7 incomplete VR ({+-2e_i, +-3e_i}), and Stage-1 dropped-tail disk inequality.
        def _rank1_box(val: object, r: str = "1e-6") -> list[str]:
            return [str(val), r, "0", r]

        def _make_rank1(Y_int: int, M_val: int = 1) -> dict[str, Any]:
            y = [[str(Y_int)]]
            x = [["0"]]
            I = [[1]]
            dists = ["0", str(Y_int // 4)]
            vor = {
                "vr": [[1], [-1]], "v0_0_doubled": [[0], [1]], "d0": dists,
                "gap_0": str(Y_int), "gap_0_per_coset": [str(Y_int), str(2 * Y_int)],
            }
            st: dict[str, Any] = {
                "U": I, "U_inv": I, "X_red": x, "Y_red": y, "red_to_orig": [0, 1],
                "L_W_hat": [["1/2"]], "W_unit_hat": [["1/4"]], "d0_red": dists,
            }
            zetas_r1 = [Fraction(0)]
            if M_val > 1:
                st.update(
                    L_W_hat=[["33"]], W_unit_hat=[["1089"]], base_voronoi=vor,
                    perturb={"Delta_X": [["256"]], "Delta_Y": x},
                    mu_sq=["0.86602540378443864676372317", "1e-25"],
                )
                zetas_r1 = [Fraction(2 * i + 1 - M_val, 64) for i in range(M_val)]
                wts = [math.prod(z / (z - t) for z in zetas_r1 if z != t) for t in zetas_r1]
                st["chebyshev"] = {
                    "M": M_val, "zeta_nodes": [str(z) for z in zetas_r1],
                    "cheb_err_ub": ["1e-7", "0"],
                    "bary_w0": [[str(Decimal(w.numerator) / Decimal(w.denominator)), "1e-20"] for w in wts],
                }
            sgn = -1 if M_val > 1 else 1
            nds = []
            for idx_z, z in enumerate(zetas_r1):
                step = {"t_cur": ["1", "0"], "t_nxt": ["1", "0"], "rho": "1/4", "delta": "1/2",
                        "N_use": 0, "j_top": 1, "J_act_top": 0}
                nds.append({
                    "k": idx_z, "zeta": str(z), "X_k": [[str(256 * z)]], "Y_k": y, "voronoi": vor,
                    "stage1": {"J_seed": 0, "tau_start": ["1", "0"], "tau_end": ["1", "0"], "steps": [step]},
                    "stage2": {"J_hi": 1, "P_hi": 128, "hints_0": [[["1", "0"], [str(sgn), "0"]]]},
                })
            return {
                "format": "libthetasolver-cert-v1", "s": 1, "B": 16, "shifted": False, "M_nodes": M_val,
                "input": {"X": x, "Y": y}, "stage0": st, "nodes": nds,
                "output": {"g": [_rank1_box(1), _rank1_box(2 * sgn)], "theta_tilde": [_rank1_box(1), _rank1_box(0)]},
            }

        for audit_name, audit_cert in [
            ("unit-cap W_unit & equispaced-node forgery", _make_rank1(4096, 16)),
            ("underflow [0,0] theta_tilde forgery (Y=4e6)", (lambda c: (c["output"]["theta_tilde"].__setitem__(1, ["0", "0", "0", "0"]), c)[1])(_make_rank1(4000000))),
        ]:
            rej = False
            try:
                verify_certificate(audit_cert, verbose=False)
            except VerificationError:
                rej = True
            require(rej, f"Audit regression {audit_name} NOT rejected!")
            print(f"  [TAMPER REJECTED] {audit_name}")

        # Ambient-precision unary negation forgery (Y=128, 1e-125 radius)
        neg_cert = _make_rank1(128)
        with decimal.localcontext() as ctx120:
            ctx120.prec = 120
            pi120 = d_pi()
            with decimal.localcontext() as amb64:
                amb64.prec = 64
                neg64 = -(32 * pi120)
            bad_replay = 2 * neg64.exp()
            neg_cert["output"]["theta_tilde"][1] = [str(bad_replay), "1e-125", "0", "1e-125"]
        rej_neg = False
        try:
            verify_certificate(neg_cert, verbose=False)
        except VerificationError:
            rej_neg = True
        require(rej_neg, "Ambient-precision negation forgery NOT rejected!")
        print("  [TAMPER REJECTED] ambient-precision unary-negation forgery (Y=128, rad=1e-125)")

        # Rank-7 Z^7-spanning incomplete VR ({+-2e_i, +-3e_i}) forgery
        s7 = 7
        A7 = range(1 << s7)
        I7 = [[int(i == j) for j in range(s7)] for i in range(s7)]
        X7 = [["0" for _ in range(s7)] for _ in range(s7)]
        Y7 = [[str(128 * x) for x in row] for row in I7]
        v7 = [[(a >> i) & 1 for i in range(s7)] for a in A7]
        d7 = [str(32 * a.bit_count()) for a in A7]
        vr7 = [[c * x for x in row] for row in I7 for c in (2, -2, 3, -3)]
        gaps7 = ["512" if a == 0 else "256" for a in A7]
        vor7 = {"vr": vr7, "v0_0_doubled": v7, "v0_z_doubled": v7, "dz": d7, "gap_z": "256", "gap_z_per_coset": gaps7}
        ax7 = {
            "is_unshifted_z": True, "n_active": 2, "active_ms": [1, 2], "J_seed": 0, "J_hi": 1,
            "base_voronoi": vor7,
            "slots": [
                {"slot": k7, "m_id": k7 + 1, "t_m": ["0"] * s7, "u_m": ["0"] * s7, "voronoi": vor7,
                 "hints": [[["1", "0"] for _ in A7]]}
                for k7 in range(2)
            ],
            "stage1": _make_rank1(128)["nodes"][0]["stage1"],
        }
        vor7_cert = {
            "format": "libthetasolver-cert-v1", "s": s7, "B": 16, "shifted": False, "M_nodes": 1,
            "input": {"X": X7, "Y": Y7},
            "stage0": {"U": I7, "U_inv": I7, "X_red": X7, "Y_red": Y7,
                       "L_W_hat": [[str(x) for x in row] for row in I7],
                       "W_unit_hat": [[str(x) for x in row] for row in I7],
                       "red_to_orig": list(A7), "d0_red": d7},
            "aux_shift": ax7,
            "output": {"g": [_rank1_box((2 / Decimal(3).sqrt()) ** a.bit_count()) for a in A7],
                       "theta_tilde": [_rank1_box(int(a == 0)) for a in A7]},
        }
        rej_v7 = False
        try:
            verify_certificate(vor7_cert, verbose=False)
        except VerificationError:
            rej_v7 = True
        require(rej_v7, "Rank-7 spanning-but-incomplete VR forgery NOT rejected!")
        print("  [TAMPER REJECTED] rank-7 Z^7-spanning incomplete-VR forgery ({+-2e_i, +-3e_i})")

        # (e) Rank-1 zero-step live certificate (tau_start == tau_end == 1, steps == [])
        r1_path = os.path.join(td, "rank1_zero_step.cert.json")
        r1_res = subprocess.run(
            [cli, "--s", "1", "--B", "64", "--stream-pc", "--emit-cert", r1_path],
            capture_output=True, text=True, check=False,
        )
        require(r1_res.returncode == 0, f"theta_cli rank-1 failed: {r1_res.stderr}")
        with open(r1_path, "r", encoding="utf-8") as f:
            r1_cert = json.load(f)
        require(len(r1_cert["nodes"][0]["stage1"]["steps"]) == 0, "Expected 0-step chain for stock rank-1 cert")
        verify_certificate(r1_cert, verbose=True)

        # (f) High-B --stage01-only underflow radius forgery (1e-1100000 at B=10,000,000)
        for lbl_u, base_c in [("direct", sample_cert), ("aux", sample_aux_cert)]:
            u_cert = copy.deepcopy(base_c)
            u_cert["B"] = 10_000_000
            if "aux_shift" in u_cert:
                u_cert["aux_shift"]["J_hi"] = 32
                u_cert["aux_shift"]["P_hi"] = 10_000_200
            else:
                u_cert["nodes"][0]["stage2"]["J_hi"] = 32
                u_cert["nodes"][0]["stage2"]["P_hi"] = 10_000_200
            for ok_k in ("g", "theta_tilde"):
                for b_item in u_cert["output"][ok_k]:
                    b_item[1] = "1e-1100000"
                    b_item[3] = "1e-1100000"
            rej_u = False
            try:
                verify_certificate(u_cert, verbose=False, stage01_only=True)
            except VerificationError:
                rej_u = True
            require(rej_u, f"High-B --stage01-only excessive 1e-1100000 radius ({lbl_u}) NOT rejected!")
            print(f"  [TAMPER REJECTED] high-B --stage01-only Decimal-underflow radius forgery ({lbl_u}, 1e-1100000 vs B=10^7)")

        # (g) Constant-disk J_act_top == -1 with N_use == 0 accepted, while invalid J_act_top rejected
        cd_cert = copy.deepcopy(_make_rank1(128))
        cd_cert["nodes"][0]["stage1"]["steps"][0]["J_act_top"] = -1
        verify_certificate(cd_cert, verbose=False, stage01_only=True)
        print("  [PASS] constant-disk step with N_use=0 and J_act_top=-1 accepted")
        bad_cd = copy.deepcopy(cd_cert)
        bad_cd["nodes"][0]["stage1"]["steps"][0]["J_act_top"] = -2
        rej_cd = False
        try:
            verify_certificate(bad_cd, verbose=False, stage01_only=True)
        except VerificationError:
            rej_cd = True
        require(rej_cd, "Invalid J_act_top=-2 with N_use=0 NOT rejected!")
        print("  [TAMPER REJECTED] invalid J_act_top=-2 with N_use=0")

        # (h) Chebyshev exact-enclosure stage0.mu_sq checks (zero slack below or above sqrt(3)/2)
        cheb_path = os.path.join(td, "cheb_s2.cert.json")
        cheb_res = subprocess.run(
            [cli, "--s", "2", "--B", "48", "--chebyshev", "--threads", "1", "--emit-cert", cheb_path],
            capture_output=True, text=True, check=False,
        )
        require(cheb_res.returncode == 0, f"theta_cli chebyshev failed: {cheb_res.stderr}")
        with open(cheb_path, "r", encoding="utf-8") as f:
            cheb_cert = json.load(f)
        verify_certificate(cheb_cert, verbose=False, stage01_only=True)
        print("  [PASS] fresh Chebyshev certificate passes zero-slack mu_sq enclosure")
        for lbl_m, bad_mu in [
            ("below sqrt(3)/2", ["0.866025403784438646763723", "0"]),
            ("above sqrt(3)/2", ["0.866025403784438646763724", "0"]),
        ]:
            bm = copy.deepcopy(cheb_cert)
            bm["stage0"]["mu_sq"] = bad_mu
            rej_m = False
            try:
                verify_certificate(bm, verbose=False, stage01_only=True)
            except VerificationError:
                rej_m = True
            require(rej_m, f"Bad Chebyshev mu_sq ({lbl_m}) NOT rejected!")
            print(f"  [TAMPER REJECTED] Chebyshev stage0.mu_sq {lbl_m}")

    # Rank-one regression. The endpoint boxes are accurate, but at sample
    # 1033 the analytic g_{0,1} has negative real part. Center locking gives
    # the opposite sign. The old inner-only check accepted both versions.
    with open(os.path.join(here, "tests", "parseval_outer.json"), encoding="utf-8") as f:
        outer = json.load(f)
    for seed, active, reason in [
        (6, 6, "Stream-PC cert failed (sh) node=0 step=0 j=5 a=1"),
        (3, 2, "J_seed+1 not constant-disk"),
        (6, 2, "Skipped level j=3"),
    ]:
        bad = copy.deepcopy(outer)
        s1 = bad["nodes"][0]["stage1"]
        s1["J_seed"] = seed
        for step in s1["steps"]:
            step["J_act_top"] = active
        s2 = bad["nodes"][0]["stage2"]
        s2["J_seed"] = seed
        for key in ("hints_0", "hints_z"):
            s2[key] = s2[key][:seed + 1]
        try:
            verify_certificate(bad, verbose=False)
        except VerificationError as exc:
            require(str(exc).startswith(reason), f"Unexpected outer-circle failure: {exc}")
        else:
            raise VerificationError(f"Uncertified outer circle accepted (seed={seed}, active={active})")
        print(f"  [REJECTED] outer-circle sign-lock regression (seed={seed}, active={active})")

    # Keep the same inputs, hints and endpoint boxes. A chain of smaller
    # disks certifies the path without crossing the ambiguous outer nodes.
    centers = [Fraction(t, 4) for t in range(16, 3, -1)]
    outer["nodes"][0]["stage1"]["steps"] = [
        dict(t_cur=[str(t), "0"], t_nxt=[str(u), "0"], rho=str(t - u),
             delta=str(3 * t / 4), N_use=32, j_top=11, J_act_top=6)
        for t, u in zip(centers, centers[1:])
    ]
    verify_certificate(outer, verbose=True)

    print("Tier 2 Proof-Carrying Certificate Verifier Self-Test ALL PASSED!")


def main(argv: list[str]) -> int:
    if len(argv) == 2 and argv[1] == "--self-test":
        run_self_test()
        return 0
    flags = {"--stage01-only", "--assume-vr-complete"}
    args = argv[1:]
    stage01 = "--stage01-only" in args
    allow_unverified_vr = "--assume-vr-complete" in args
    paths = [a for a in args if a not in flags]
    if len(paths) == 1 and all(a in flags or a == paths[0] for a in args):
        with open(paths[0], "r", encoding="utf-8") as f:
            cert = json.load(f)
        verify_certificate(
            cert,
            verbose=True,
            stage01_only=stage01,
            allow_unverified_vr=allow_unverified_vr,
        )
        return 0
    print(
        "Usage: verify_cert.py [--stage01-only] [--assume-vr-complete] <cert.json> | --self-test",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
