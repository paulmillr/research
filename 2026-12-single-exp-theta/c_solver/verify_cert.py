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
     Re(t_cur) - delta > 0, and naive O(4^s) high-precision Decimal verification
     of ((N-1)/N)*D_sum + T_alias < (15/16)*|G(t_cur)| at every certified disk.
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
# Exact rational linear algebra & high-precision Decimal complex primitives
# ---------------------------------------------------------------------------

def F(s: str) -> Fraction:
    return Fraction(s)


def mat_f(rows: list[list[str]]) -> list[list[Fraction]]:
    return [[F(x) for x in row] for row in rows]


def mat_i(rows: list[list[str]]) -> list[list[int]]:
    return [[int(x) for x in row] for row in rows]


def vec_f(xs: list[str]) -> list[Fraction]:
    return [F(x) for x in xs]


def vec_i(xs: list[str]) -> list[int]:
    return [int(x) for x in xs]


def mat_mul_q(A: list[list[Fraction]], B: list[list[Fraction]]) -> list[list[Fraction]]:
    m, k, n = len(A), len(B), len(B[0])
    return [
        [sum(A[i][p] * B[p][j] for p in range(k)) for j in range(n)]
        for i in range(m)
    ]


def mat_T(A: list[list[Fraction]]) -> list[list[Fraction]]:
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]


def check_symm_spd_exact(Y: list[list[Fraction]], name: str) -> None:
    s = len(Y)
    for i in range(s):
        assert len(Y[i]) == s, f"{name} not square"
        for j in range(i + 1, s):
            assert Y[i][j] == Y[j][i], f"{name} not symmetric at ({i},{j})"
    # Exact LDL^T over Q: SPD iff every pivot D[i] > 0
    L = [[Fraction(0)] * s for _ in range(s)]
    D = [Fraction(0)] * s
    for i in range(s):
        L[i][i] = Fraction(1)
        s_diag = Y[i][i] - sum(L[i][k] * L[i][k] * D[k] for k in range(i))
        assert s_diag > 0, f"{name} not SPD (pivot D[{i}] = {s_diag} <= 0)"
        D[i] = s_diag
        for j in range(i + 1, s):
            L[j][i] = (Y[j][i] - sum(L[j][k] * L[i][k] * D[k] for k in range(i))) / D[i]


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
    assert mag > 0, "sqrt_lock: G is zero"
    hmag = c_abs(hint)
    assert hmag > 0, "sqrt_lock: hint is zero"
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
    assert dot > 0, "sqrt_lock: ambiguous 90-deg boundary"
    if require_inv4:
        assert dot >= Decimal("0.75") * c_abs(w) * hmag, (
            f"Invariant (iv) failed: dot/(|w||h|) = {dot / (c_abs(w) * hmag)}"
        )
    return w


# ---------------------------------------------------------------------------
# Independent Theorem 2.2 bounds & naive O(4^s) doubling (zero FWHT/sparse!)
# ---------------------------------------------------------------------------

def shell_E_ub(s: int, c_val: Decimal, pi_val: Decimal) -> Decimal:
    assert c_val > 0, f"shell_E_ub requires c > 0, got {c_val}"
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
    raise AssertionError("shell_E_ub did not converge")


def top_tail_bound(
    s: int, J: int, tau_lb: Decimal, delta_min: Fraction, lam1_sq: Fraction, pi_val: Decimal
) -> Decimal:
    assert tau_lb > 0 and lam1_sq > 0 and delta_min >= 0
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
    raise AssertionError("top_tail_bound did not converge")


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
            assert gap >= 0, f"Parallelogram inequality violated at a={a}, c={c}: {gap}"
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
            assert gap >= 0, f"Shifted parallelogram inequality violated at a={a}, c={c}: {gap}"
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


# ---------------------------------------------------------------------------
# Full Certificate Verification Pipeline
# ---------------------------------------------------------------------------

def verify_certificate(
    cert: dict[str, Any],
    verbose: bool = True,
    stage01_only: bool = False,
) -> dict[str, Any]:
    assert cert.get("format") == "libthetasolver-cert-v1", "Unsupported certificate format"
    s = int(cert["s"])
    B = int(cert["B"])
    shifted = bool(cert["shifted"])
    M = int(cert["M_nodes"])
    n_cosets = 1 << s
    assert s >= 1 and B >= 1 and M >= 1 and len(cert["nodes"]) == M
    skip_s2 = stage01_only or (B > 4096)

    # 1. Exact Input & Stage-0 Verification over Q
    X = mat_f(cert["input"]["X"])
    Y = mat_f(cert["input"]["Y"])
    for i in range(s):
        for j in range(i + 1, s):
            assert X[i][j] == X[j][i], "Input X not symmetric"
    check_symm_spd_exact(Y, "input.Y")

    st0 = cert["stage0"]
    U_i = mat_i(st0["U"])
    U_inv_i = mat_i(st0["U_inv"])
    U_q = [[Fraction(x) for x in row] for row in U_i]
    U_inv_q = [[Fraction(x) for x in row] for row in U_inv_i]
    prod_U = mat_mul_q(U_q, U_inv_q)
    for i in range(s):
        for j in range(s):
            assert prod_U[i][j] == (1 if i == j else 0), "U * U_inv != I"

    X_red = mat_f(st0["X_red"])
    Y_red = mat_f(st0["Y_red"])
    assert X_red == mat_mul_q(mat_mul_q(mat_T(U_q), X), U_q), "X_red != U^T X U"
    assert Y_red == mat_mul_q(mat_mul_q(mat_T(U_q), Y), U_q), "Y_red != U^T Y U"

    red_to_orig = [int(x) for x in st0["red_to_orig"]]
    assert len(red_to_orig) == n_cosets and len(set(red_to_orig)) == n_cosets
    for a_red in range(n_cosets):
        a_orig = 0
        for i in range(s):
            bit = sum(U_i[i][j] * ((a_red >> j) & 1) for j in range(s)) & 1
            a_orig |= bit << i
        assert red_to_orig[a_red] == a_orig, f"red_to_orig mismatch at {a_red}"

    u_in = vec_f(cert["input"]["u"]) if shifted else None
    w_in = vec_f(cert["input"]["w"]) if shifted else None
    m_qp = vec_i(st0["m_qp"]) if shifted else None
    k_qp = vec_i(st0["k_qp"]) if shifted else None
    u_prime = vec_f(st0["u_prime"]) if shifted else None
    w_prime = vec_f(st0["w_prime"]) if shifted else None
    t_prime = vec_f(st0["t_prime"]) if shifted else None
    phi_qp_exp = F(st0["phi_qp_exp"]) if shifted else Fraction(0)

    if shifted:
        assert u_in is not None and w_in is not None and m_qp is not None and k_qp is not None
        assert u_prime is not None and w_prime is not None and t_prime is not None
        u_red = [sum(U_q[j][i] * u_in[j] for j in range(s)) for i in range(s)]
        w_red = [sum(U_q[j][i] * w_in[j] for j in range(s)) for i in range(s)]
        for i in range(s):
            assert w_prime[i] == w_red[i] + sum(Y_red[i][j] * m_qp[j] for j in range(s)), "w_prime mismatch"
            assert sum(Y_red[i][j] * t_prime[j] for j in range(s)) == -w_prime[i], "Y_red * t_prime != -w_prime"
            assert u_prime[i] == u_red[i] + sum(X_red[i][j] * m_qp[j] for j in range(s)) - k_qp[i], "u_prime mismatch"
        m_q = [Fraction(x) for x in m_qp]
        phi_chk = quad_q(X_red, m_q) + 2 * sum(m_q[i] * u_red[i] for i in range(s))
        assert phi_qp_exp == phi_chk, "phi_qp_exp mismatch"

    L_W_hat = mat_f(st0["L_W_hat"])
    W_unit_hat = mat_f(st0["W_unit_hat"])
    assert W_unit_hat == mat_mul_q(mat_T(L_W_hat), L_W_hat), "W_unit_hat != L_W_hat^T L_W_hat"
    diff_YW = [[Y_red[i][j] - W_unit_hat[i][j] for j in range(s)] for i in range(s)]
    check_symm_spd_exact(diff_YW, "Y_red - W_unit_hat")

    # Set independent high precision for Decimal replay
    eff_B = min(B, 256) if skip_s2 else B
    work_digits = max(64, int(math.ceil((eff_B + 96) * 0.30103)) + 28)
    decimal.getcontext().prec = work_digits
    pi_val = d_pi()

    # Exact Chebyshev Lagrange weight & truncation check when M > 1
    bary_w0_exact: list[Fraction] | None = None
    cheb_err_ub = Decimal(0)
    Delta_X = Delta_Y = None
    Delta_u = Delta_w = None
    if M > 1:
        pt = st0["perturb"]
        Delta_X = mat_f(pt["Delta_X"])
        Delta_Y = mat_f(pt["Delta_Y"])
        if shifted:
            Delta_u = vec_f(pt["Delta_u"])
            Delta_w = vec_f(pt["Delta_w"])
        ch = st0["chebyshev"]
        assert int(ch["M"]) == M
        zetas = vec_f(ch["zeta_nodes"])
        assert len(zetas) == M and len(set(zetas)) == M
        # Exact rational Lagrange weights l_k(0) = prod_{j != k} (-zeta_j) / (zeta_k - zeta_j)
        bary_w0_exact = []
        for k in range(M):
            w_k = Fraction(1)
            for j in range(M):
                if j != k:
                    w_k *= (-zetas[j]) / (zetas[k] - zetas[j])
            bary_w0_exact.append(w_k)
            w_mid, w_rad = Decimal(ch["bary_w0"][k][0]), Decimal(ch["bary_w0"][k][1])
            assert abs(d_frac(w_k) - w_mid) <= w_rad + Decimal(10) ** (-(work_digits - 16)), (
                f"bary_w0[{k}] mismatch against exact Lagrange weight"
            )
        assert sum(bary_w0_exact) == 1
        mu_mid, mu_rad = Decimal(st0["mu_sq"][0]), Decimal(st0["mu_sq"][1])
        mu_lb = mu_mid - mu_rad
        c_bern = (Decimal(16 * (s + 2) - 1) / Decimal(32 * (s + 2))) * mu_lb
        E_bern = shell_E_ub(s, c_bern, pi_val)
        rho_E = Decimal(2) + Decimal(3).sqrt()
        cheb_req = 4 * E_bern / ((rho_E ** M) * (rho_E - 1))
        cheb_err_ub = Decimal(ch["cheb_err_ub"][0]) + Decimal(ch["cheb_err_ub"][1])
        assert cheb_err_ub >= cheb_req * Decimal("0.999999999999"), "cheb_err_ub understates Theorem bound"

    # 2. Per-Node Independent Verification (Voronoi + Stage 1 Disk Chain + Stage 2)
    total_s1_steps = 0
    total_s1_samples = 0
    H_nodes: list[list[tuple[Decimal, Decimal]]] = []
    d0_red = vec_f(st0["d0_red"])
    dz_red = vec_f(st0["dz_red"]) if shifted else d0_red

    for k, nd in enumerate(cert["nodes"]):
        assert int(nd["k"]) == k
        zeta_k = F(nd["zeta"])
        X_k = mat_f(nd["X_k"])
        Y_k = mat_f(nd["Y_k"])
        check_symm_spd_exact(Y_k, f"node[{k}].Y_k")
        u_k = vec_f(nd["u_k"]) if shifted else None
        w_k = vec_f(nd["w_k"]) if shifted else None
        t_k = vec_f(nd["t_k"]) if shifted else None

        if M == 1:
            assert zeta_k == 0 and X_k == X_red and Y_k == Y_red
            if shifted:
                assert u_k == u_prime and w_k == w_prime and t_k == t_prime
        else:
            assert Delta_X is not None and Delta_Y is not None
            for i in range(s):
                for j in range(s):
                    assert X_k[i][j] == X_red[i][j] + zeta_k * Delta_X[i][j], f"node[{k}].X_k mismatch"
                    assert Y_k[i][j] == Y_red[i][j] + zeta_k * Delta_Y[i][j], f"node[{k}].Y_k mismatch"
            if shifted:
                assert Delta_u is not None and Delta_w is not None
                assert u_prime is not None and w_prime is not None
                assert u_k is not None and w_k is not None and t_k is not None
                for i in range(s):
                    assert u_k[i] == u_prime[i] + zeta_k * Delta_u[i]
                    assert w_k[i] == w_prime[i] + zeta_k * Delta_w[i]
                    assert sum(Y_k[i][j] * t_k[j] for j in range(s)) == -w_k[i]

        # 2a. Exact Voronoi & gap verification over Q
        vor = nd["voronoi"]
        vr = mat_i(vor["vr"])
        assert len(vr) >= 2 * s
        vr_norm = []
        for u in vr:
            assert any(x != 0 for x in u), "Zero vector in VR"
            uq = [Fraction(x) for x in u]
            nq = quad_q(Y_k, uq)
            assert nq > 0
            vr_norm.append(nq)

        v0_0 = mat_i(vor["v0_0_doubled"])
        d0 = vec_f(vor["d0"])
        gap_0 = F(vor["gap_0"])
        gap_0_pc = vec_f(vor["gap_0_per_coset"])
        assert len(v0_0) == n_cosets and len(d0) == n_cosets and len(gap_0_pc) == n_cosets

        qX0: list[Fraction] = []
        min_g0 = None
        for a in range(n_cosets):
            vq = [Fraction(v0_0[a][i], 2) for i in range(s)]
            for i in range(s):
                assert (v0_0[a][i] & 1) == ((a >> i) & 1), f"v0_0 parity mismatch at a={a}"
            assert quad_q(Y_k, vq) == d0[a], f"d0[{a}] mismatch"
            qX0.append(quad_q(X_k, vq))
            Yv = [sum(Y_k[i][j] * vq[j] for j in range(s)) for i in range(s)]
            best_g = None
            for r, u in enumerate(vr):
                is_anti = (a != 0) and all(v0_0[a][i] + u[i] == 0 for i in range(s))
                ex = vr_norm[r] + 2 * sum(Yv[i] * u[i] for i in range(s))
                assert ex >= 0, f"Voronoi minimality violated at node={k} a={a} r={r}: {ex}"
                if not is_anti and (best_g is None or ex < best_g):
                    best_g = ex
            assert best_g == gap_0_pc[a], f"gap_0_per_coset[{a}] mismatch"
            if min_g0 is None or best_g < min_g0:
                min_g0 = best_g
        assert min_g0 == gap_0 and gap_0 > 0, "gap_0 mismatch or zero"

        lam1_sq = min(4 * d0[a] for a in range(1, n_cosets))
        assert lam1_sq > 0

        v0_z = mat_i(vor["v0_z_doubled"]) if shifted else None
        dz = vec_f(vor["dz"]) if shifted else None
        gap_z = F(vor["gap_z"]) if shifted else None
        gap_z_pc = vec_f(vor["gap_z_per_coset"]) if shifted else None
        qXz: list[Fraction] | None = None
        if shifted:
            assert v0_z is not None and dz is not None and gap_z is not None and gap_z_pc is not None
            assert u_k is not None and t_k is not None
            qXz = []
            min_gz = None
            for a in range(n_cosets):
                v_raw = [Fraction(v0_z[a][i], 2) for i in range(s)]
                for i in range(s):
                    assert (v0_z[a][i] & 1) == ((a >> i) & 1), f"v0_z parity mismatch at a={a}"
                v_sh = [v_raw[i] - t_k[i] for i in range(s)]
                assert quad_q(Y_k, v_sh) == dz[a], f"dz[{a}] mismatch"
                qXz.append(quad_q(X_k, v_raw) + 2 * sum(v_raw[i] * u_k[i] for i in range(s)))
                Yv = [sum(Y_k[i][j] * v_sh[j] for j in range(s)) for i in range(s)]
                best_g = None
                for r, u in enumerate(vr):
                    ex = vr_norm[r] + 2 * sum(Yv[i] * u[i] for i in range(s))
                    assert ex >= 0, f"Shifted Voronoi minimality violated at node={k} a={a} r={r}"
                    if best_g is None or ex < best_g:
                        best_g = ex
                assert best_g == gap_z_pc[a], f"gap_z_per_coset[{a}] mismatch"
                if min_gz is None or best_g < min_gz:
                    min_gz = best_g
            assert min_gz == gap_z and gap_z > 0, "gap_z mismatch or zero"

        # 2b. Independent Stage-1 Streaming Discrete Poisson-Cauchy Disk-Chain Replay
        s1 = nd["stage1"]
        J_seed = int(s1["J_seed"])
        t_start_re, t_start_im = F(s1["tau_start"][0]), F(s1["tau_start"][1])
        t_end_re, t_end_im = F(s1["tau_end"][0]), F(s1["tau_end"][1])
        assert t_end_re == 1 and t_end_im == 0, "Stage-1 chain must end at tau = 1"
        assert t_start_re > 0 and t_start_im == 0

        # Verify initial seed tail < 1/8 at tau_start
        assert top_tail_bound(s, 0, d_frac(t_start_re), gap_0, lam1_sq, pi_val) < Decimal("0.125")
        if shifted:
            assert gap_z is not None
            assert top_tail_bound(s, 0, d_frac(t_start_re), gap_z, lam1_sq, pi_val) < Decimal("0.125")

        h0_tr = [eval_leading(qX0, j, False, pi_val) for j in range(J_seed + 1)]
        hz_tr = [eval_leading(qXz, j, True, pi_val) for j in range(J_seed + 1)] if shifted and qXz is not None else None

        steps = s1["steps"]
        assert len(steps) >= 1, "Empty Stage-1 disk chain"
        prev_re, prev_im = t_start_re, t_start_im

        def eval_at_tau(
            tau_pt: tuple[Decimal, Decimal],
            j_top_loc: int,
            J_act_loc: int,
            lock0: list[list[tuple[Decimal, Decimal]]],
            lockz: list[list[tuple[Decimal, Decimal]]] | None,
            save_hints: bool,
        ) -> tuple[
            list[list[tuple[Decimal, Decimal]]],
            list[list[tuple[Decimal, Decimal]]] | None,
            list[list[tuple[Decimal, Decimal]]] | None,
            list[list[tuple[Decimal, Decimal]]] | None,
        ]:
            cur0 = eval_leading(qX0, j_top_loc, False, pi_val)
            curz = eval_leading(qXz, j_top_loc, True, pi_val) if shifted and qXz is not None else None
            G0_all: list[list[tuple[Decimal, Decimal]]] = [[] for _ in range(J_act_loc + 1)]
            Gz_all: list[list[tuple[Decimal, Decimal]]] | None = (
                [[] for _ in range(J_act_loc + 1)] if shifted else None
            )
            sh0: list[list[tuple[Decimal, Decimal]]] | None = (
                [eval_leading(qX0, j, False, pi_val) for j in range(J_seed + 1)] if save_hints else None
            )
            shz: list[list[tuple[Decimal, Decimal]]] | None = (
                [eval_leading(qXz, j, True, pi_val) for j in range(J_seed + 1)]
                if (save_hints and shifted and qXz is not None)
                else None
            )
            for l in range(j_top_loc - 1, -1, -1):
                tau_lvl = (tau_pt[0] * Decimal(1 << (l + 1)), tau_pt[1] * Decimal(1 << (l + 1)))
                G0_l, Gz_l = naive_double_step(cur0, curz, d0, dz, tau_lvl, pi_val)
                if l <= J_act_loc:
                    G0_all[l] = G0_l
                    if Gz_all is not None and Gz_l is not None:
                        Gz_all[l] = Gz_l
                if l == 0 and not save_hints:
                    break
                nxt0 = []
                nxtz = [] if shifted else None
                for a in range(n_cosets):
                    lh0 = lock0[l][a] if l <= J_seed else eval_leading(qX0, l, False, pi_val)[a]
                    w0 = c_sqrt_lock(G0_l[a], lh0, False)
                    nxt0.append(w0)
                    if shifted and Gz_l is not None and nxtz is not None and lockz is not None and qXz is not None:
                        lhz = lockz[l][a] if l <= J_seed else eval_leading(qXz, l, True, pi_val)[a]
                        wz = c_sqrt_lock(Gz_l[a], lhz, False)
                        nxtz.append(wz)
                cur0 = nxt0
                curz = nxtz
                if save_hints and l <= J_seed and sh0 is not None:
                    sh0[l] = list(cur0)
                    if shz is not None and curz is not None:
                        shz[l] = list(curz)
            return G0_all, Gz_all, sh0, shz

        for si, st in enumerate(steps):
            c_re, c_im = F(st["t_cur"][0]), F(st["t_cur"][1])
            n_re, n_im = F(st["t_nxt"][0]), F(st["t_nxt"][1])
            rho_q, delta_q = F(st["rho"]), F(st["delta"])
            N_use = int(st["N_use"])
            j_top_s = int(st["j_top"])
            J_act_s = int(st["J_act_top"])

            # Exact rational chain connectivity & closed-disk containment
            assert c_re == prev_re and c_im == prev_im, f"Chain disconnect at node={k} step={si}"
            assert rho_q > 0 and delta_q > rho_q and c_re - delta_q > 0, f"Invalid disk geometry at step={si}"
            dist2 = (n_re - c_re) ** 2 + (n_im - c_im) ** 2
            assert dist2 <= rho_q * rho_q, f"|t_nxt - t_cur| > rho at node={k} step={si}"

            t0_d = (d_frac(c_re), d_frac(c_im))
            rho_d = d_frac(rho_q)
            delta_d = d_frac(delta_q)
            min_re_disk = d_frac(c_re - rho_q)

            if N_use == 0:
                # Constant-disk certificate: verify EVERY (j, a) has tail < 1/8 on |t - t_0| <= rho
                for j in range(J_seed + 1):
                    for a in range(n_cosets):
                        assert top_tail_bound(s, j, min_re_disk, gap_0_pc[a], lam1_sq, pi_val) < Decimal("0.125")
                        if shifted and gap_z_pc is not None:
                            assert top_tail_bound(s, j, min_re_disk, gap_z_pc[a], lam1_sq, pi_val) < Decimal("0.125")
            else:
                assert N_use >= 3 and J_act_s >= 0
                G0_c, Gz_c, _, _ = eval_at_tau(t0_d, j_top_s, J_act_s, h0_tr, hz_tr, False)
                D_sum_0 = [[Decimal(0)] * n_cosets for _ in range(J_act_s + 1)]
                D_sum_z = [[Decimal(0)] * n_cosets for _ in range(J_act_s + 1)] if shifted else None
                for m in range(N_use):
                    ang = 2 * pi_val * Decimal(m) / Decimal(N_use)
                    cs, sn = d_cos_sin(ang, pi_val)
                    w_m = (t0_d[0] + rho_d * cs, t0_d[1] + rho_d * sn)
                    G0_m, Gz_m, _, _ = eval_at_tau(w_m, j_top_s, J_act_s, h0_tr, hz_tr, False)
                    for j in range(J_act_s + 1):
                        for a in range(n_cosets):
                            D_sum_0[j][a] += c_abs(c_sub(G0_m[j][a], G0_c[j][a]))
                            if shifted and D_sum_z is not None and Gz_m is not None and Gz_c is not None:
                                D_sum_z[j][a] += c_abs(c_sub(Gz_m[j][a], Gz_c[j][a]))
                total_s1_samples += N_use + 1

                # Verify Single-Circle Finite-DFT Zero-Free Inequality from SingleCircleStreamingSignLock
                q_rd = rho_d / delta_d
                qN = q_rd ** N_use
                alias_fac = qN / (1 - q_rd) + (qN * q_rd) / ((1 - q_rd) * (1 - qN))
                coeff = Decimal(N_use - 1) / Decimal(N_use)
                for j in range(J_act_s + 1):
                    scale_an = d_frac(c_re - delta_q) * d_frac(lam1_sq) * Decimal(1 << j)
                    M_j = shell_E_ub(s, scale_an, pi_val) ** 2
                    T_alias = M_j * alias_fac
                    for a in range(n_cosets):
                        if top_tail_bound(s, j, min_re_disk, gap_0_pc[a], lam1_sq, pi_val) >= Decimal("0.125"):
                            lhs = coeff * D_sum_0[j][a] + T_alias
                            rhs = Decimal("0.9375") * c_abs(G0_c[j][a])
                            assert lhs < rhs, f"Stream-PC cert failed (unsh) node={k} step={si} j={j} a={a}: {lhs} >= {rhs}"
                        if shifted and gap_z_pc is not None and D_sum_z is not None and Gz_c is not None:
                            if top_tail_bound(s, j, min_re_disk, gap_z_pc[a], lam1_sq, pi_val) >= Decimal("0.125"):
                                lhs = coeff * D_sum_z[j][a] + T_alias
                                rhs = Decimal("0.9375") * c_abs(Gz_c[j][a])
                                assert lhs < rhs, f"Stream-PC cert failed (sh) node={k} step={si} j={j} a={a}: {lhs} >= {rhs}"

            # Advance independently tracked hints to t_nxt
            tnxt_d = (d_frac(n_re), d_frac(n_im))
            _, _, new_h0, new_hz = eval_at_tau(tnxt_d, j_top_s, 0, h0_tr, hz_tr, True)
            assert new_h0 is not None
            h0_tr = new_h0
            hz_tr = new_hz
            prev_re, prev_im = n_re, n_im
            total_s1_steps += 1

        assert prev_re == 1 and prev_im == 0, f"Stage-1 chain did not reach tau=1 (ended at {prev_re}+{prev_im}i)"

        # Verify independently tracked hints match certificate hints at t = 1
        s2 = nd["stage2"]
        J_hi = int(s2["J_hi"])
        for j in range(J_seed + 1):
            for a in range(n_cosets):
                hc = (Decimal(s2["hints_0"][j][a][0]), Decimal(s2["hints_0"][j][a][1]))
                hi = h0_tr[j][a]
                dot = hc[0] * hi[0] + hc[1] * hi[1]
                assert dot > Decimal("0.875") * c_abs(hc) * c_abs(hi), f"Stage-1 hint0 mismatch node={k} j={j} a={a}"
                if shifted and hz_tr is not None:
                    hcz = (Decimal(s2["hints_z"][j][a][0]), Decimal(s2["hints_z"][j][a][1]))
                    hiz = hz_tr[j][a]
                    dotz = hcz[0] * hiz[0] + hcz[1] * hiz[1]
                    assert dotz > Decimal("0.875") * c_abs(hcz) * c_abs(hiz), f"Stage-1 hintz mismatch node={k} j={j} a={a}"

        # 2c. Independent Stage-2 Naive O(4^s) Scalar Doubling + Invariant (iv)
        if not skip_s2:
            cur0 = eval_leading(qX0, J_hi, False, pi_val)
            curz = eval_leading(qXz, J_hi, True, pi_val) if shifted and qXz is not None else None
            for j in range(J_hi - 1, -1, -1):
                tau_c = (Decimal(1 << (j + 1)), Decimal(0))
                G0_j, Gz_j = naive_double_step(cur0, curz, d0, dz, tau_c, pi_val)
                nxt0 = []
                nxtz = [] if shifted else None
                for a in range(n_cosets):
                    lh0 = h0_tr[j][a] if j <= J_seed else eval_leading(qX0, j, False, pi_val)[a]
                    nxt0.append(c_sqrt_lock(G0_j[a], lh0, True))
                    if shifted and Gz_j is not None and nxtz is not None and hz_tr is not None and qXz is not None:
                        lhz = hz_tr[j][a] if j <= J_seed else eval_leading(qXz, j, True, pi_val)[a]
                        nxtz.append(c_sqrt_lock(Gz_j[a], lhz, True))
                cur0 = nxt0
                curz = nxtz

            g_use = curz if (shifted and curz is not None) else cur0
            if M == 1:
                H_nodes.append(g_use)
            else:
                # Independent centered factor c_cent (Alg A.4 Step 5)
                assert Delta_X is not None and Delta_Y is not None
                H_k = []
                base_sh = quad_q(Y_red, t_prime) if (shifted and t_prime is not None) else Fraction(0)
                node_sh = quad_q(Y_k, t_k) if (shifted and t_k is not None) else Fraction(0)
                for a in range(n_cosets):
                    if shifted:
                        assert Delta_u is not None and Delta_w is not None
                        assert t_prime is not None and t_k is not None
                        cent_re = -sum(t_prime[i] * Delta_w[i] for i in range(s)) - quad_q(Delta_Y, t_prime) / 2
                        cent_im = -sum(t_prime[i] * Delta_u[i] for i in range(s)) - quad_q(Delta_X, t_prime) / 2
                        exp_arg = (d0_red[a] if not shifted else dz_red[a]) - base_sh - (dz[a] if dz is not None else d0[a]) + node_sh - zeta_k * cent_re
                        im_arg = -zeta_k * cent_im
                    else:
                        exp_arg = d0_red[a] - d0[a]
                        im_arg = Fraction(0)
                    mag = (pi_val * d_frac(exp_arg)).exp()
                    cs, sn = d_cos_sin(pi_val * d_frac(im_arg), pi_val)
                    H_k.append(c_mul((mag * cs, mag * sn), g_use[a]))
                H_nodes.append(H_k)

    # 3. Independent Interpolation, Finalization & Certified Output Ball Containment
    # Use high enough Decimal exponent range for target_rad = 2^{-B} even at B = 10^8!
    g_cert = cert["output"]["g"]
    t_cert = cert["output"]["theta_tilde"]
    max_rad_seen = Decimal(0)
    max_diff_seen = Decimal(0)

    if skip_s2:
        # Check every output ball's Euclidean radius < 2^{-B} in log2 space (arbitrary B)
        log2_target = -float(B)
        for a_orig in range(n_cosets):
            for label, ball in (("g", g_cert[a_orig]), ("theta_tilde", t_cert[a_orig])):
                rr, ir = Decimal(ball[1]), Decimal(ball[3])
                assert rr >= 0 and ir >= 0
                if rr == 0 and ir == 0:
                    continue
                rad_ub = (rr if rr >= ir else ir) * Decimal("1.4142135623730951")
                # Exact log2 upper bound via Decimal.ln() / ln(2)
                l2 = float(rad_ub.ln() / Decimal(2).ln())
                assert l2 < log2_target, f"{label}[{a_orig}] log2(rad)={l2:.2f} >= -{B}"
                if rad_ub > max_rad_seen:
                    max_rad_seen = rad_ub
    else:
        if M == 1:
            g_red = H_nodes[0]
        else:
            assert bary_w0_exact is not None
            g_red = []
            for a in range(n_cosets):
                acc = (Decimal(0), Decimal(0))
                for k in range(M):
                    acc = c_add(acc, c_scale(H_nodes[k][a], d_frac(bary_w0_exact[k])))
                g_red.append(acc)

        phi_qp = c_exp_i_pi(phi_qp_exp, 0, pi_val) if (shifted and phi_qp_exp != 0) else (Decimal(1), Decimal(0))
        d_base = dz_red if shifted else d0_red
        target_rad = Decimal(2) ** (-B)
        tol_dec = Decimal(10) ** (-(work_digits - 16))

        for a_red in range(n_cosets):
            a_orig = red_to_orig[a_red]
            gv = g_red[a_red]
            if shifted and k_qp is not None:
                gv = c_mul(gv, phi_qp)
                parity = sum(((a_red >> i) & 1) * (k_qp[i] & 1) for i in range(s)) & 1
                if parity:
                    gv = (-gv[0], -gv[1])
            tv = c_scale(gv, (-pi_val * d_frac(d_base[a_red])).exp())

            for label, val, ball in (("g", gv, g_cert[a_orig]), ("theta_tilde", tv, t_cert[a_orig])):
                rm, rr, im, ir = Decimal(ball[0]), Decimal(ball[1]), Decimal(ball[2]), Decimal(ball[3])
                euclid_rad = (rr * rr + ir * ir).sqrt()
                assert euclid_rad < target_rad, (
                    f"{label}[{a_orig}] radius {euclid_rad} >= 2^{-B}"
                )
                if euclid_rad > max_rad_seen:
                    max_rad_seen = euclid_rad
                # Strict componentwise containment inside emitted certified ball
                slack = tol_dec + (Decimal(0) if M == 1 else cheb_err_ub)
                dr = abs(val[0] - rm)
                di = abs(val[1] - im)
                if max(dr, di) > max_diff_seen:
                    max_diff_seen = max(dr, di)
                assert dr <= rr + slack and di <= ir + slack, (
                    f"{label}[{a_orig}] independent value outside certified ball: "
                    f"dr={dr} (rad={rr}), di={di} (rad={ir})"
                )

    summary = {
        "s": s,
        "B": B,
        "shifted": shifted,
        "M_nodes": M,
        "s1_steps": total_s1_steps,
        "s1_samples": total_s1_samples,
        "stage2_replayed": not skip_s2,
        "max_rad": str(max_rad_seen),
        "max_diff": str(max_diff_seen),
    }
    if verbose:
        mode_tag = "STAGE0+1+RAD" if skip_s2 else "FULL-E2E"
        print(
            f"  [CERT PASS/{mode_tag}] s={s} B={B} shifted={shifted} M={M} "
            f"s1_steps={total_s1_steps} s1_samples={total_s1_samples} "
            f"max_rad={max_rad_seen:.3e} (< 2^-{B})"
            + (f" max_indep_diff={max_diff_seen:.3e}" if not skip_s2 else "")
        )
    return summary


def run_self_test() -> None:
    """Emit live certificates from build/theta_cli (M=1 direct & M>1 Chebyshev)
    and verify both PASS and 6 adversarial tamper-rejection negative controls."""
    here = os.path.dirname(os.path.abspath(__file__))
    cli = os.path.join(here, "build", "theta_cli")
    assert os.path.exists(cli), f"Missing {cli}; run `make cli` first"

    print("Tier 2 Proof-Carrying Certificate Independent Verifier Self-Test")
    with tempfile.TemporaryDirectory() as td:
        cases = [
            ("F_2 unshifted direct (64b)", ["--s", "2", "--B", "64", "--direct"]),
            ("F_2 shifted direct (64b)", ["--s", "2", "--B", "64", "--direct", "--shifted"]),
            ("F_3 unshifted direct (96b)", ["--s", "3", "--B", "96", "--direct"]),
            ("F_2 full Alg A.4 Chebyshev (48b)", ["--s", "2", "--B", "48"]),
        ]
        sample_cert: dict[str, Any] | None = None
        for idx, (label, args) in enumerate(cases):
            cpath = os.path.join(td, f"cert_{idx}.json")
            cmd = [cli] + args + ["--emit-cert", cpath]
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            with open(cpath, "r", encoding="utf-8") as f:
                cert = json.load(f)
            print(f"  Case {idx + 1}: {label}")
            verify_certificate(cert, verbose=True)
            if idx == 1:
                sample_cert = cert

        # 6 Adversarial Tamper-Rejection Negative Controls on the shifted F_2 certificate
        assert sample_cert is not None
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

        tampers = [
            ("flipped Stage-1 sign hint", t_flip_hint),
            ("shrunk disk radius rho (breaks |t_nxt-t_cur|<=rho)", t_shrink_rho),
            ("inflated Voronoi gap_0", t_bad_gap),
            ("non-minimal coset vector v0_0", t_bad_voronoi),
            ("corrupted unimodular matrix U", t_bad_U),
            ("shifted output ball midpoint", t_shift_output),
        ]
        for name, mut in tampers:
            bad = copy.deepcopy(sample_cert)
            mut(bad)
            rejected = False
            try:
                verify_certificate(bad, verbose=False)
            except AssertionError:
                rejected = True
            assert rejected, f"Tamper control NOT rejected: {name}"
            print(f"  [TAMPER REJECTED] {name}")

    print("Tier 2 Proof-Carrying Certificate Verifier Self-Test ALL PASSED!")


def main(argv: list[str]) -> int:
    if len(argv) == 2 and argv[1] == "--self-test":
        run_self_test()
        return 0
    if len(argv) in (2, 3):
        stage01 = ("--stage01-only" in argv[1:])
        paths = [a for a in argv[1:] if a != "--stage01-only"]
        if len(paths) == 1:
            with open(paths[0], "r", encoding="utf-8") as f:
                cert = json.load(f)
            verify_certificate(cert, verbose=True, stage01_only=stage01)
            return 0
    print("Usage: verify_cert.py [--stage01-only] <cert.json> | --self-test", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
