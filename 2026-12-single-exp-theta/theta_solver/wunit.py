"""Decimal lattice primitives, LLL, Voronoi enumeration, and W_unit solver (Sec. 3)."""
import cmath
from decimal import Decimal, getcontext
from fractions import Fraction
from itertools import product
import math
import random
import sys

from ._math import (
    TIE_OVERHEAD_BITS,
    bitops_mv13,
    exact_cartan_level_Q,
    exact_shell_log2_E,
    log2_add,
)
from .core import (
    circle_cauchy_sqrt_extract,
    fft_radix2,
    make_goe_matrix,
    ps_eval,
)

D0 = Decimal(0)
D1 = Decimal(1)
D2 = Decimal(2)
D4 = Decimal(4)
DHALF = Decimal("0.5")

_SHELL_CACHE = {}


def _cached_shell_log2_E(s: int, scale_lam1_sq: float) -> float:
    key = (s, scale_lam1_sq)
    val = _SHELL_CACHE.get(key)
    if val is None:
        val = exact_shell_log2_E(s, scale_lam1_sq)
        _SHELL_CACHE[key] = val
    return val


def _pi_decimal(prec: int = 80) -> Decimal:
    """Deterministic Machin-formula high-precision pi in Decimal (stdlib only)."""
    old_prec = getcontext().prec
    try:
        getcontext().prec = prec + 12

        def atan_inv(m: int) -> Decimal:
            m2 = Decimal(m * m)
            term = D1 / Decimal(m)
            total = term
            k = 1
            while True:
                term = -term / m2
                add = term / Decimal(2 * k + 1)
                if add == 0:
                    break
                total += add
                k += 1
            return total

        pi_val = D4 * (D4 * atan_inv(5) - atan_inv(239))
        getcontext().prec = prec
        return +pi_val
    finally:
        getcontext().prec = old_prec


_PI_DEC = _pi_decimal(80)
_old_prec_init = getcontext().prec
getcontext().prec = 80
_PI_OVER_LN2_DEC = _PI_DEC / D2.ln()
getcontext().prec = _old_prec_init


# ==============================================================================
# Section 1: High-Precision Decimal Lattice, LLL, Voronoi, & Sec. 3 W_unit Core
# ==============================================================================

def _to_dec_mat(M):
    return [[x if isinstance(x, Decimal) else Decimal(repr(float(x))) for x in row] for row in M]


def _matmul_d(A, B):
    n, m, k = len(A), len(B[0]), len(B)
    return [[sum(A[i][t] * B[t][j] for t in range(k)) for j in range(m)] for i in range(n)]


def _transpose_d(A):
    return [[A[j][i] for j in range(len(A))] for i in range(len(A[0]))]


def _quad_d(G, v):
    s = len(v)
    acc = D0
    for i in range(s):
        vi = v[i]
        if vi == D0:
            continue
        row = G[i]
        for j in range(s):
            vj = v[j]
            if vj != D0:
                acc += vi * row[j] * vj
    return acc


def _quad_int_d(G, v_int):
    s = len(v_int)
    acc = D0
    for i in range(s):
        vi = v_int[i]
        if vi == 0:
            continue
        row = G[i]
        for j in range(s):
            vj = v_int[j]
            if vj != 0:
                acc += Decimal(vi * vj) * row[j]
    return acc


def _cholesky_upper_d(G):
    n = len(G)
    U = [[D0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            acc = sum(U[k][i] * U[k][j] for k in range(i))
            if i == j:
                diff = G[i][i] - acc
                if diff <= D0:
                    raise ValueError(f"Non-SPD or cancelled pivot at i={i}: {diff}")
                U[i][i] = diff.sqrt()
            else:
                U[i][j] = (G[i][j] - acc) / U[i][i]
    return U


def _lll_reduce_gram_d(G, delta=Decimal("0.99")):
    s = len(G)
    B = [[1 if i == j else 0 for i in range(s)] for j in range(s)]

    def inner_b(u, v):
        acc = D0
        for i in range(s):
            ui = u[i]
            if ui == 0:
                continue
            row = G[i]
            for j in range(s):
                vj = v[j]
                if vj != 0:
                    acc += Decimal(ui * vj) * row[j]
        return acc

    def compute_gso():
        mu = [[D0] * s for _ in range(s)]
        Bstar_norm = [D0] * s
        GB = [[inner_b(B[i], B[j]) for j in range(s)] for i in range(s)]
        for i in range(s):
            for j in range(i):
                acc = GB[i][j]
                for k in range(j):
                    acc -= mu[i][k] * mu[j][k] * Bstar_norm[k]
                if Bstar_norm[j] <= D0:
                    raise ValueError(f"Cancelled GSO norm at j={j}: {Bstar_norm[j]}")
                mu[i][j] = acc / Bstar_norm[j]
            norm_i = GB[i][i]
            for k in range(i):
                norm_i -= mu[i][k] * mu[i][k] * Bstar_norm[k]
            if norm_i <= D0:
                raise ValueError(f"Non-positive GSO norm at i={i}: {norm_i}")
            Bstar_norm[i] = norm_i
        return mu, Bstar_norm

    mu, Bstar_norm = compute_gso()
    k = 1
    iters = 0
    max_iters = max(20000, 20 * s * s * s)
    while k < s and iters < max_iters:
        iters += 1
        for j in range(k - 1, -1, -1):
            if abs(mu[k][j]) > DHALF:
                q = int((mu[k][j] + DHALF).to_integral_value(rounding="ROUND_FLOOR"))
                if q != 0:
                    B[k] = [B[k][t] - q * B[j][t] for t in range(s)]
                    mu, Bstar_norm = compute_gso()
        if Bstar_norm[k] >= (delta - mu[k][k - 1] * mu[k][k - 1]) * Bstar_norm[k - 1]:
            k += 1
        else:
            B[k], B[k - 1] = B[k - 1], B[k]
            mu, Bstar_norm = compute_gso()
            k = max(k - 1, 1)

    if k < s:
        raise RuntimeError(f"Decimal LLL did not converge within {max_iters} iterations (k={k}, s={s})")
    # Verify Lovasz condition holds at exit
    lovasz_slack = Decimal("1e-12")
    for idx in range(1, s):
        if Bstar_norm[idx] < (delta - mu[idx][idx - 1] * mu[idx][idx - 1] - lovasz_slack) * Bstar_norm[idx - 1]:
            raise RuntimeError(f"Decimal LLL Lovasz condition violated at index {idx}")

    U_int = [[B[j][i] for j in range(s)] for i in range(s)]
    G_red = [[inner_b(B[i], B[j]) for j in range(s)] for i in range(s)]
    return U_int, G_red


def _ceil_dec(x):
    return int(x.to_integral_value(rounding="ROUND_CEILING"))


def _floor_dec(x):
    return int(x.to_integral_value(rounding="ROUND_FLOOR"))


def _mod2_col_masks(U_int):
    s = len(U_int)
    col_masks = [0] * s
    for j in range(s):
        m = 0
        for i in range(s):
            if U_int[i][j] & 1:
                m |= (1 << i)
        col_masks[j] = m
    orig_to_red = [0] * (1 << s)
    red_to_orig = [0] * (1 << s)
    for b_mask in range(1 << s):
        om = 0
        for j in range(s):
            if (b_mask >> j) & 1:
                om ^= col_masks[j]
        red_to_orig[b_mask] = om
        orig_to_red[om] = b_mask
    return red_to_orig, orig_to_red


def _nearest_int_with_parity(x_dec, parity):
    half = (x_dec - Decimal(parity)) / D2
    k = int((half + DHALF).to_integral_value(rounding="ROUND_FLOOR"))
    return 2 * k + parity


def _mat_to_exact_int(Y):
    """Scale a Decimal/Fraction matrix to an exact integer matrix by clearing the LCM of denominators."""
    fracs = [[Fraction(x) for x in row] for row in Y]
    den_lcm = 1
    for row in fracs:
        for f in row:
            den_lcm = math.lcm(den_lcm, f.denominator)
    Y_int = [[int(f * den_lcm) for f in row] for row in fracs]
    return Y_int, den_lcm


def _quad_int_exact(G_int, v_int):
    s = len(v_int)
    acc = 0
    for i in range(s):
        vi = v_int[i]
        if vi == 0:
            continue
        row = G_int[i]
        for j in range(s):
            vj = v_int[j]
            if vj != 0:
                acc += (vi * vj) * row[j]
    return acc


def coset_min_voronoi_d(Y):
    """Exact high-precision LLL + Babai-pruned Cholesky enumeration with EXACT Fraction/integer
    leaf comparisons (zero tolerance) for D_min, v0_rep, lam1^2, and VR(L_Y).

    Auto-bumps local Decimal precision when the diagonal dynamic range exceeds current precision
    so extreme matrices such as diag(1e-100, 1e100) terminate instantaneously.
    """
    s = len(Y)
    N2 = 1 << s
    old_prec_cm = getcontext().prec
    old_int_lim = sys.get_int_max_str_digits() if hasattr(sys, "get_int_max_str_digits") else None
    try:
        if old_int_lim is not None and old_int_lim > 0:
            sys.set_int_max_str_digits(0)
        diag_nz = [abs(Y[i][i]) for i in range(s) if Y[i][i] != 0]
        if diag_nz:
            exps = [d.adjusted() for d in diag_nz]
            exp_span = max(exps) - min(exps)
            need_prec = max(old_prec_cm, exp_span + 60)
        else:
            exp_span = 0
            need_prec = old_prec_cm
        Y_int, den_lcm = _mat_to_exact_int(Y)
        den_digits = int(den_lcm.bit_length() * 0.30103) + 2
        max_int_val = max((abs(Y_int[i][j]) for i in range(s) for j in range(s)), default=1)
        max_int_digits = int(max_int_val.bit_length() * 0.30103) + 2
        max_prec_cap = max(
            4000,
            old_prec_cm * 2,
            4 * exp_span + 400,
            3 * den_digits + 400,
            4 * max_int_digits + 400,
        )
        need_prec = min(max_prec_cap, max(need_prec, 2 * max_int_digits + 60))
        getcontext().prec = need_prec
        den_dec = Decimal(den_lcm)
        # Auto-escalate Decimal precision dynamically if nearly-singular or extreme-range Gram matrix
        # cancels LLL/Cholesky pivots (e.g. [[1, 1 - 1e-3000], [1 - 1e-3000, 1]] or N=1e20 det=1e-60).
        prec_try = need_prec
        U_lll = Y_red = R = None
        last_exc = None
        max_diag_orig = max((abs(Y[i][i]) for i in range(s)), default=D1)
        while True:
            getcontext().prec = prec_try
            try:
                U_lll, Y_red = _lll_reduce_gram_d(Y)
                R = _cholesky_upper_d(Y_red)
                min_piv_sq = min(R[i][i] * R[i][i] for i in range(s))
                if min_piv_sq <= D0 or max_diag_orig > min_piv_sq * (Decimal(10) ** max(12, prec_try // 3)):
                    R = None
                    raise ValueError(f"Insufficient Cholesky pivot margin at prec={prec_try}")
                break
            except (ValueError, ZeroDivisionError, ArithmeticError, RuntimeError) as exc:
                last_exc = exc
                if prec_try >= max_prec_cap:
                    break
                prec_try = min(max_prec_cap, prec_try * 2)
        if R is None:
            raise ValueError(f"coset_min_voronoi_d failed to factorize Y up to {max_prec_cap}-digit precision: {last_exc}")
        red_to_orig, _ = _mod2_col_masks(U_lll)

        D_min = [D0] * N2
        v0_rep = [tuple([0] * s)] * N2
        best_vecs = [[tuple([0] * s)]] + [[] for _ in range(N2 - 1)]
        prec_cur = getcontext().prec
        rel_prune = Decimal(10) ** (-max(12, prec_cur - 12))
        r00_sq = R[0][0] * R[0][0]

        for b_mask in range(1, N2):
            y_bab = [0] * s
            bab_acc = D0
            for i in range(s - 1, -1, -1):
                sh = sum(R[i][j] * Decimal(y_bab[j]) for j in range(i + 1, s))
                p_i = (b_mask >> i) & 1
                z_i = _nearest_int_with_parity(-sh / R[i][i], p_i)
                y_bab[i] = z_i
                d = R[i][i] * Decimal(z_i) + sh
                bab_acc += d * d

            b_orig = tuple(sum(U_lll[r][c] * y_bab[c] for c in range(s)) for r in range(s))
            best_int = [_quad_int_exact(Y_int, b_orig)]
            best_dec = [Decimal(best_int[0]) / den_dec]
            found_vecs = [b_orig]
            cur = [0] * s

            def rec(i, acc):
                if i < 0:
                    orig = tuple(sum(U_lll[r][c] * cur[c] for c in range(s)) for r in range(s))
                    qi = _quad_int_exact(Y_int, orig)
                    bi = best_int[0]
                    if qi < bi:
                        best_int[0] = qi
                        best_dec[0] = Decimal(qi) / den_dec
                        found_vecs.clear()
                        found_vecs.append(orig)
                    elif qi == bi:
                        if orig not in found_vecs:
                            found_vecs.append(orig)
                    return
                sh = sum(R[i][j] * Decimal(cur[j]) for j in range(i + 1, s))
                bn = best_dec[0]
                # Precision-scaled relative pruning slack (tight even at K_Y = 1e200, safe at 1e-300)
                rem = bn * (Decimal(1) + rel_prune) + min(bn, r00_sq) * rel_prune - acc
                if rem < D0:
                    return
                rii = R[i][i]
                rad = rem.sqrt() / rii
                cen = -sh / rii
                lo = _ceil_dec(cen - rad)
                hi = _floor_dec(cen + rad)
                p_i = (b_mask >> i) & 1
                if (lo & 1) != p_i:
                    lo += 1
                for z in range(lo, hi + 1, 2):
                    cur[i] = z
                    d = rii * Decimal(z) + sh
                    rec(i - 1, acc + d * d)

            rec(s - 1, D0)
            om = red_to_orig[b_mask]
            D_min[om] = best_dec[0]
            v0_rep[om] = found_vecs[0]
            best_vecs[om] = found_vecs

        lam1_sq = min(D_min[1:])
        vr = []
        for a in range(1, N2):
            if len(best_vecs[a]) == 2:
                v1, v2 = best_vecs[a]
                assert all(v1[k] == -v2[k] for k in range(s))
                vr.append(v1)
                vr.append(v2)
        return D_min, v0_rep, lam1_sq, vr, U_lll, R
    finally:
        getcontext().prec = old_prec_cm
        if old_int_lim is not None:
            sys.set_int_max_str_digits(old_int_lim)


def _greedy_successive_minima_core_d(Y, vr):
    """Exact Fraction sorting & linear independence + auto-escalating Decimal Gram-Schmidt.

    Returns (chosen, lam_sq, e_basis, prec_used) so `build_scale_flattened_metric_d` can
    finish constructing Q, L_W, W at the certified escalated Decimal precision.
    """
    s = len(Y)
    old_prec = getcontext().prec
    old_int_lim = sys.get_int_max_str_digits() if hasattr(sys, "get_int_max_str_digits") else None
    try:
        if old_int_lim is not None and old_int_lim > 0:
            sys.set_int_max_str_digits(0)
        Y_int, den_lcm = _mat_to_exact_int(Y)
        den_digits = int(den_lcm.bit_length() * 0.30103) + 2
        max_int_val = max((abs(Y_int[i][j]) for i in range(s) for j in range(s)), default=1)
        max_int_digits = int(max_int_val.bit_length() * 0.30103) + 2
        diag_nz = [abs(Y[i][i]) for i in range(s) if Y[i][i] != 0]
        exp_span = (max(d.adjusted() for d in diag_nz) - min(d.adjusted() for d in diag_nz)) if diag_nz else 0
        max_prec_cap = max(
            4000,
            old_prec * 2,
            4 * exp_span + 400,
            3 * den_digits + 400,
            4 * max_int_digits + 400,
        )
        # Exact Fraction sorting and exact Fraction RREF linear-independence extraction
        scored = [(_quad_int_exact(Y_int, v), v) for v in vr]
        scored.sort(key=lambda t: t[0])
        chosen = []
        chosen_q_int = []
        rref_pivots = []  # list of (pivot_col, normalized_Fraction_row)
        for q_int, v in scored:
            row = [Fraction(x) for x in v]
            for pcol, prow in rref_pivots:
                fac = row[pcol]
                if fac:
                    for k in range(pcol, s):
                        row[k] -= fac * prow[k]
            piv = next((k for k in range(s) if row[k] != 0), None)
            if piv is None:
                continue
            inv_p = Fraction(1) / row[piv]
            rref_pivots.append((piv, [x * inv_p for x in row]))
            chosen.append(v)
            chosen_q_int.append(q_int)
            if len(chosen) == s:
                break
        assert len(chosen) == s, f"Failed to extract s={s} independent vectors from VR(L)"

        # Escalate working Decimal precision for Y-Gram-Schmidt until all residual norms have wide margin
        max_diag_orig = max((abs(Y[i][i]) for i in range(s)), default=D1)
        prec_try = min(max_prec_cap, max(old_prec, exp_span + 60, den_digits + 60, max_int_digits + 60))
        e_basis = None
        last_exc = None
        while True:
            getcontext().prec = prec_try
            try:
                eb = []
                for v in chosen:
                    w = [Decimal(x) for x in v]
                    for e in eb:
                        proj = sum(w[p] * Y[p][q] * e[q] for p in range(s) for q in range(s))
                        w = [w[p] - proj * e[p] for p in range(s)]
                    nw_sq = _quad_d(Y, w)
                    if nw_sq <= D0 or max_diag_orig > nw_sq * (Decimal(10) ** max(12, prec_try // 3)):
                        raise ValueError(
                            f"Insufficient Gram-Schmidt norm margin nw_sq={nw_sq} at prec={prec_try}"
                        )
                    nw = nw_sq.sqrt()
                    eb.append([x / nw for x in w])
                e_basis = eb
                break
            except (ValueError, ZeroDivisionError, ArithmeticError) as exc:
                last_exc = exc
                if prec_try >= max_prec_cap:
                    break
                prec_try = min(max_prec_cap, prec_try * 2)
        if e_basis is None:
            raise ValueError(
                f"greedy_successive_minima_from_vr_d failed Gram-Schmidt up to {max_prec_cap} digits: {last_exc}"
            )
        getcontext().prec = prec_try
        den_dec = Decimal(den_lcm)
        lam_sq = [Decimal(qi) / den_dec for qi in chosen_q_int]
        return chosen, lam_sq, e_basis, prec_try
    finally:
        getcontext().prec = old_prec
        if old_int_lim is not None:
            sys.set_int_max_str_digits(old_int_lim)


def greedy_successive_minima_from_vr_d(Y, vr):
    """Thm 3.1 deterministic O(s^2 * 2^s) exact successive-minima extraction from VR(L_Y).

    Uses exact integer/Fraction sorting & Gaussian elimination and auto-escalating Decimal
    Gram-Schmidt so dependent/antipodal vectors can NEVER be falsely accepted and nearly-singular
    Gram matrices retain full precision.
    """
    chosen, lam_sq, e_basis, _ = _greedy_successive_minima_core_d(Y, vr)
    return chosen, lam_sq, e_basis


def build_scale_flattened_metric_d(Y, vr, relaxed: bool = False):
    """Construct Thm 3.1 unit-capped scale-flattened metric W_unit = L_W^T L_W with c_i = mu / lam_i(Y).

    Uses mu^2 = min(sqrt(3)/2, lam_1^2(Y)) on classical F_s (relaxed=False) and
    mu^2 = min(0.85, lam_1^2(Y)) on relaxed F_s^{rel} (relaxed=True).
    """
    s = len(Y)
    sm_vecs, lam_sq, e_basis, prec_used = _greedy_successive_minima_core_d(Y, vr)
    old_prec = getcontext().prec
    old_int_lim = sys.get_int_max_str_digits() if hasattr(sys, "get_int_max_str_digits") else None
    try:
        if old_int_lim is not None and old_int_lim > 0:
            sys.set_int_max_str_digits(0)
        getcontext().prec = max(old_prec, prec_used)
        Q = [[sum(e_basis[i][p] * Y[p][j] for p in range(s)) for j in range(s)] for i in range(s)]
        fs_cap = Decimal(3).sqrt() / D2
        mu_sq_cap = Decimal("0.85") if relaxed else fs_cap
        mu_sq = min(mu_sq_cap, lam_sq[0])
        c = [(mu_sq / lam_sq[i]).sqrt() for i in range(s)]
        L_W = [[c[i] * Q[i][j] for j in range(s)] for i in range(s)]
        W = _matmul_d(_transpose_d(L_W), L_W)
        return sm_vecs, lam_sq, mu_sq, c, Q, L_W, W
    finally:
        getcontext().prec = old_prec
        if old_int_lim is not None:
            sys.set_int_max_str_digits(old_int_lim)


def _voronoi_gap_cert_d(Y, D_min, v0_rep, vr):
    """Exact-Fraction Voronoi second-shortest gap certifier (immune to ambient Decimal cancellation)."""
    s = len(Y)
    N2 = 1 << s
    Y_fr = [[Fraction(Y[i][j]) for j in range(s)] for i in range(s)]

    def _quad_int_fr(vec):
        tot = Fraction(0)
        for i in range(s):
            vi = vec[i]
            if vi:
                tot += Y_fr[i][i] * (vi * vi)
                for j in range(i + 1, s):
                    vj = vec[j]
                    if vj:
                        tot += 2 * Y_fr[i][j] * (vi * vj)
        return tot

    gaps = [None] * N2
    evals = 0
    for a in range(N2):
        v0 = v0_rep[a]
        neg_v0 = tuple(-x for x in v0)
        da_fr = _quad_int_fr(v0)
        min_fr = None
        for r in vr:
            cand = tuple(v0[k] + 2 * r[k] for k in range(s))
            evals += 1
            if cand == neg_v0:
                continue
            ex_fr = (_quad_int_fr(cand) - da_fr) / 4
            if min_fr is None or ex_fr < min_fr:
                min_fr = ex_fr
        gaps[a] = Decimal(min_fr.numerator) / Decimal(min_fr.denominator)
    return min(gaps), gaps, evals


def _brute_norm_theta_exact_d(X, Y, D_min, U_lll, R_lll, R2_pad=14.0):
    s = len(Y)
    N2 = 1 << s
    pad_d = Decimal(repr(float(R2_pad)))
    _, orig_to_red = _mod2_col_masks(U_lll)
    vals = [0j] * N2
    for target_a in range(N2):
        b_mask = orig_to_red[target_a]
        da_int = D_min[target_a]
        R2_lim = da_int + D4 * pad_d
        cur = [0] * s
        acc_val = [0j]

        def rec(i, acc):
            if i < 0:
                dq = float((acc - da_int) / D4)
                assert dq >= -1e-12
                dq = max(0.0, dq)
                orig = [sum(U_lll[r][c] * cur[c] for c in range(s)) for r in range(s)]
                qx_d = _quad_int_d(X, orig) / D4
                ang = float(qx_d % D2) * math.pi
                acc_val[0] += math.exp(-math.pi * dq) * cmath.exp(1j * ang)
                return
            sh = sum(R_lll[i][j] * Decimal(cur[j]) for j in range(i + 1, s))
            rem = R2_lim - acc
            if rem < D0:
                return
            rii = R_lll[i][i]
            rad = rem.sqrt() / rii
            cen = -sh / rii
            lo = _ceil_dec(cen - rad)
            hi = _floor_dec(cen + rad)
            p_i = (b_mask >> i) & 1
            if (lo & 1) != p_i:
                lo += 1
            for z in range(lo, hi + 1, 2):
                cur[i] = z
                d = rii * Decimal(z) + sh
                rec(i - 1, acc + d * d)

        rec(s - 1, D0)
        vals[target_a] = acc_val[0]
    return vals


def _make_goe_d(s, rng, sigma):
    A = [[D0] * s for _ in range(s)]
    for i in range(s):
        A[i][i] = Decimal(repr(rng.gauss(0.0, math.sqrt(2.0) * sigma)))
        for j in range(i + 1, s):
            v = Decimal(repr(rng.gauss(0.0, sigma)))
            A[i][j] = A[j][i] = v
    return A


def _mat_frob_norm_d(A):
    return sum(x * x for row in A for x in row).sqrt()


def _make_w_compat_goe_d(L_W, rng, max_norm):
    s = len(L_W)
    sigma = max_norm / (2.0 * math.sqrt(s * (s + 1)))
    lim_d = Decimal(repr(max_norm))
    while True:
        A = _make_goe_d(s, rng, sigma)
        fn = _mat_frob_norm_d(A)
        if fn <= lim_d and fn > Decimal("1e-9"):
            break
    Delta = _matmul_d(_transpose_d(L_W), _matmul_d(A, L_W))
    return Delta, A, float(fn)


def _make_unimodular_int_matrix(s, rng, steps=5):
    U = [[1 if i == j else 0 for j in range(s)] for i in range(s)]
    for _ in range(steps):
        i, j = rng.sample(range(s), 2)
        c = rng.choice([-2, -1, 1, 2])
        for k in range(s):
            U[i][k] += c * U[j][k]
    return U


def _solve_tau_circle_fft_node_d(da_d, top_eval_fn, J, d_ord=20, ratio=0.75, N_fft=64):
    """Inward-shrinking Circle-Cauchy-FFT node solver with 120-digit Decimal gap subtraction."""
    from decimal import localcontext
    N2 = len(da_d)
    gap_tol = Decimal("1e-30")
    with localcontext() as ctx:
        ctx.prec = max(120, getcontext().prec)
        for a in range(N2):
            for c in range(N2):
                raw_gap_d = da_d[c] + da_d[c ^ a] - da_d[a]
                if raw_gap_d < -gap_tol:
                    raise ValueError(f"Negative coset gap detected: {float(raw_gap_d)}")
    tau_0 = float(1 << J)
    J_den = max(1, J)
    r_out = [1.25 + 0.25 * j / J_den for j in range(J + 1)]
    d_G = min(N_fft // 2, 24)
    unit_out = [cmath.exp(2j * math.pi * q / N_fft) for q in range(N_fft)]
    h_out_all = [[r_out[j] * u for u in unit_out] for j in range(J + 1)]
    inv_N = 1.0 / N_fft
    half_N = N_fft >> 1

    def fast_circle_sqrt(G_circ, sign0, r_hi, r_lo):
        G_fft = fft_radix2(G_circ, inverse=False)
        inv_r_hi = 1.0 / r_hi
        G_poly = []
        rp = inv_N
        for k in range(d_G):
            G_poly.append(G_fft[k] * rp)
            rp *= inv_r_hi
        ray_pos = [r_hi * (m / 8.0) for m in range(1, 9)]
        ray_neg = [-r_hi * (m / 8.0) for m in range(1, 9)]
        for q_start, ray in ((0, ray_pos), (half_N, ray_neg)):
            cur = sign0
            min_m = abs(cur)
            ok = True
            for hp in ray:
                r1 = cmath.sqrt(ps_eval(G_poly, hp))
                if abs(r1) < 1e-11:
                    ok = False
                    break
                r = r1 if abs(r1 - cur) <= abs(-r1 - cur) else -r1
                if abs(r - cur) >= 0.45 * max(abs(cur), abs(r)):
                    ok = False
                    break
                cur = r
                if abs(cur) < min_m:
                    min_m = abs(cur)
            if not ok:
                continue
            vals = [0j] * N_fft
            vals[q_start] = cur
            mask_N = N_fft - 1
            for step in range(1, N_fft + 1):
                q = (q_start + step) & mask_N
                r1 = cmath.sqrt(G_circ[q])
                if abs(r1) < 1e-11:
                    ok = False
                    break
                r = r1 if abs(r1 - cur) <= abs(-r1 - cur) else -r1
                if abs(r - cur) >= 0.45 * max(abs(cur), abs(r)):
                    ok = False
                    break
                cur = r
                if step < N_fft:
                    vals[q] = cur
                if abs(cur) < min_m:
                    min_m = abs(cur)
            if not ok or abs(cur - vals[q_start]) > 1e-6 * abs(vals[q_start]):
                continue
            f_fft = fft_radix2(vals, inverse=False)
            if abs(f_fft[0] * inv_N - sign0) < 0.25 * abs(sign0):
                f_scale = max(1e-15, max(abs(z) for z in vals))
                if max(abs(f_fft[k]) * inv_N for k in range(half_N, N_fft)) > 1e-5 * f_scale:
                    continue
                ratio_in = r_lo * inv_r_hi
                modes_lo = [0j] * N_fft
                g_modes_lo = [0j] * N_fft
                rp_lo, rp_1, val_at_1 = 1.0, inv_N, 0j
                for k in range(d_ord):
                    modes_lo[k] = f_fft[k] * rp_lo
                    g_modes_lo[k] = G_fft[k] * rp_lo
                    val_at_1 += f_fft[k] * rp_1
                    rp_lo *= ratio_in
                    rp_1 *= inv_r_hi
                f_lo_out = fft_radix2(modes_lo, inverse=True)
                g_lo_chk = fft_radix2(g_modes_lo, inverse=True)
                g_lo_scale = max(1e-15, max(abs(z) for z in g_lo_chk))
                if max(abs(f_lo_out[q] * f_lo_out[q] - g_lo_chk[q]) for q in range(N_fft)) > 1e-4 * g_lo_scale:
                    continue
                return f_lo_out, val_at_1, min_m
        eval_G = lambda h, gp=G_poly: ps_eval(gp, h)
        r_cands = (r_hi, 0.75 * r_hi + 0.25 * r_lo, 0.5 * (r_hi + r_lo), 0.25 * r_hi + 0.75 * r_lo, r_lo)
        f_poly, r_star, _, min_m = circle_cauchy_sqrt_extract(
            eval_G, sign0, d_ord, r_cand_list=r_cands, N_fft=N_fft, neg_tol=1e-6
        )
        assert r_lo - 1e-12 <= r_star <= r_hi + 1e-12
        modes_lo = [0j] * N_fft
        rp_lo = float(N_fft)
        for k in range(d_ord):
            modes_lo[k] = f_poly[k] * rp_lo
            rp_lo *= r_lo
        return fft_radix2(modes_lo, inverse=True), ps_eval(f_poly, 1.0), min_m

    taus = [tau_0]
    while taus[-1] > 1.0 + 1e-12:
        taus.append(max(1.0, taus[-1] * ratio))

    hints = [top_eval_fn(j, tau_0) for j in range(J + 1)]
    min_circ_mod = float("inf")
    for step_idx in range(len(taus) - 1):
        t_cur = taus[step_idx]
        t_nxt = taus[step_idx + 1]
        dt = t_nxt - t_cur
        j_top = min(J, max(0, math.ceil(J - math.log2(max(1.0, t_nxt))) + 1))
        nxt_hints = [None] * (J + 1)
        for j in range(j_top, J + 1):
            nxt_hints[j] = top_eval_fn(j, t_nxt)
        h_top = h_out_all[j_top]
        top_v0 = top_eval_fn(j_top, t_cur + dt * h_top[0])
        top_v1 = top_eval_fn(j_top, t_cur + dt * h_top[half_N])
        if top_v0 == top_v1:
            cur_circ = [[top_v0[a]] * N_fft for a in range(N2)]
            cur_const = [True] * N2
        else:
            top_vals = [top_eval_fn(j_top, t_cur + dt * h_top[q]) for q in range(N_fft)]
            cur_circ = [[top_vals[q][a] for q in range(N_fft)] for a in range(N2)]
            cur_const = [False] * N2
        for j in range(j_top - 1, -1, -1):
            sc_next = float(1 << (j + 1))
            r_hi, r_lo = r_out[j + 1], r_out[j]
            h_hi = h_out_all[j + 1]
            min_re_tau = t_cur - abs(dt) * r_hi
            nxt_circ = []
            nxt_h_lvl = []
            nxt_const = []
            w_cache = {}
            with localcontext() as ctx:
                ctx.prec = max(120, getcontext().prec)
                gaps_mat = []
                for a in range(N2):
                    da_a = da_d[a]
                    row_g = []
                    for c in range(N2):
                        rg = da_d[c] + da_d[c ^ a] - da_a
                        if rg < -gap_tol:
                            raise ValueError(f"Negative coset gap detected: {float(rg)}")
                        row_g.append(0.0 if rg <= 0 else float(rg))
                    gaps_mat.append(row_g)
            for a in range(N2):
                row_g = gaps_mat[a]
                all_c_const = True
                g0_const = 0j
                for c in range(N2):
                    gap = row_g[c]
                    if min_re_tau > 0.0 and math.pi * sc_next * min_re_tau * gap > 45.0:
                        continue
                    if (not cur_const[c]) or (not cur_const[c ^ a]) or gap > 1e-15:
                        all_c_const = False
                        break
                    g0_const += cur_circ[c][0] * cur_circ[c ^ a][0]
                if all_c_const:
                    r1 = cmath.sqrt(g0_const)
                    sign0 = hints[j][a]
                    r = r1 if abs(r1 - sign0) <= abs(-r1 - sign0) else -r1
                    if abs(r - sign0) < 0.45 * max(abs(sign0), abs(r)):
                        if abs(r) < min_circ_mod:
                            min_circ_mod = abs(r)
                        nxt_circ.append([r] * N_fft)
                        nxt_h_lvl.append(r)
                        nxt_const.append(True)
                        continue
                G_circ = [0j] * N_fft
                for c in range(N2):
                    ca = c ^ a
                    if a != 0 and c > ca:
                        continue
                    gap = row_g[c]
                    if min_re_tau > 0.0 and math.pi * sc_next * min_re_tau * gap > 45.0:
                        continue
                    cc = cur_circ[c]
                    cca = cur_circ[ca]
                    w_base = -math.pi * sc_next * gap
                    if abs(w_base) < 1e-15:
                        for q in range(N_fft):
                            G_circ[q] += cc[q] * cca[q]
                    else:
                        w_vec = w_cache.get(gap)
                        if w_vec is None:
                            e0 = math.exp(w_base * t_cur)
                            w_dt = w_base * dt
                            w_vec = [0j] * N_fft
                            w_vec[0] = e0 * math.exp(w_dt * h_hi[0].real)
                            w_vec[half_N] = e0 * math.exp(w_dt * h_hi[half_N].real)
                            for q in range(1, half_N):
                                v = e0 * cmath.exp(w_dt * h_hi[q])
                                w_vec[q] = v
                                w_vec[N_fft - q] = v.conjugate()
                            if len(w_cache) < N2:
                                w_cache[gap] = w_vec
                        for q in range(N_fft):
                            G_circ[q] += w_vec[q] * cc[q] * cca[q]
                if a != 0:
                    G_circ = [2.0 * v for v in G_circ]
                f_vals_lo, f_at_1, m_mod = fast_circle_sqrt(G_circ, hints[j][a], r_hi, r_lo)
                if m_mod < min_circ_mod:
                    min_circ_mod = m_mod
                nxt_circ.append(f_vals_lo)
                nxt_h_lvl.append(f_at_1)
                nxt_const.append(False)
            cur_circ = nxt_circ
            cur_const = nxt_const
            nxt_hints[j] = nxt_h_lvl
        hints = nxt_hints
    return hints[0], len(taus) - 1, min_circ_mod


def solve_k2_ky_free(
    X, Y, DX, DY, D_min_Y, r0=0.14, M_cheb=16, d_ord=20, precomputed_stage0=None, retry_counter=None
):
    """Thm 4.3 zero-oracle, K_Y-free & lam1-free O~(2^{2s} poly(L, B)) complex Riemann theta solver
    with Delta_floor Las Vegas restart."""
    if not isinstance(M_cheb, int) or isinstance(M_cheb, bool) or M_cheb < 2:
        raise ValueError("M_cheb must be an integer >= 2")
    if M_cheb % 2 != 0:
        M_cheb += 1
    s = len(Y)
    N2 = 1 << s
    da_Y = [D_min_Y[a] / D4 for a in range(N2)]
    lam1_sq_f = float(min(D_min_Y[1:]))
    mu_sq = min(math.sqrt(3.0) / 2.0, lam1_sq_f)
    delta_floor = mu_sq / (1500.0 * (s + 2.0) * (2.0 * math.sqrt(2.0 * s) + 6.0) * (M_cheb ** 2) * (1 << (3 * s)))
    nodes = [r0 * math.cos((2 * k + 1) * math.pi / (2 * M_cheb)) for k in range(M_cheb)]
    bw = [((-1) ** k) * math.sin((2 * k + 1) * math.pi / (2 * M_cheb)) for k in range(M_cheb)]
    raw = [bw[k] / (-nodes[k]) for k in range(M_cheb)]
    denom = sum(raw)
    wts = [r / denom for r in raw]

    DX_cur, DY_cur = DX, DY
    trial = 0
    while True:
        if retry_counter is not None:
            retry_counter[0] += 1
        if trial > 0:
            rng_fb = random.Random(20261220 + 131 * s + 17 * trial)
            _, _, _, vr_b, _, _ = coset_min_voronoi_d(Y)
            _, _, _, _, _, L_W, _ = build_scale_flattened_metric_d(Y, vr_b)
            sig_x = 1.0 / (4.0 * (2.0 * math.sqrt(2.0 * s) + 6.0))
            sig_y = 1.0 / (4.0 * (s + 2.0) * (2.0 * math.sqrt(2.0 * s) + 6.0))
            # Enforce Algorithm A.4 Invariant (i) spectral-norm caps on retry draws
            cap_x = 0.25
            cap_y = 0.25 / (s + 2.0)
            while True:
                AX_f = make_goe_matrix(s, rng_fb, sig_x)
                AY_f = make_goe_matrix(s, rng_fb, sig_y)
                if (
                    math.sqrt(sum(AX_f[i][j] ** 2 for i in range(s) for j in range(s))) <= cap_x
                    and math.sqrt(sum(AY_f[i][j] ** 2 for i in range(s) for j in range(s))) <= cap_y
                ):
                    break
            AX_d = [[Decimal(repr(AX_f[i][j])) for j in range(s)] for i in range(s)]
            AY_d = [[Decimal(repr(AY_f[i][j])) for j in range(s)] for i in range(s)]
            tmpX = [[sum(AX_d[i][m] * L_W[m][j] for m in range(s)) for j in range(s)] for i in range(s)]
            tmpY = [[sum(AY_d[i][m] * L_W[m][j] for m in range(s)) for j in range(s)] for i in range(s)]
            DX_cur = [[sum(L_W[m][i] * tmpX[m][j] for m in range(s)) for j in range(s)] for i in range(s)]
            DY_cur = [[sum(L_W[m][i] * tmpY[m][j] for m in range(s)) for j in range(s)] for i in range(s)]
            precomputed_stage0 = None
        acc = [0j] * N2
        min_gap_all = float("inf")
        max_J_all = 0
        max_shift_all = 0.0
        trial_ok = True
        for k, zk in enumerate(nodes):
            zk_d = Decimal(repr(zk))
            Xk = [[X[i][j] + zk_d * DX_cur[i][j] for j in range(s)] for i in range(s)]
            if precomputed_stage0 is not None:
                Dk_min, vk0_rep, gap_k_d = precomputed_stage0[k]
            else:
                Yk = [[Y[i][j] + zk_d * DY_cur[i][j] for j in range(s)] for i in range(s)]
                Dk_min, vk0_rep, _, vr_k, _, _ = coset_min_voronoi_d(Yk)
                gap_k_d, _, evals_k = _voronoi_gap_cert_d(Yk, Dk_min, vk0_rep, vr_k)
                assert evals_k < 2 * (1 << (2 * s))
            gap_k = float(gap_k_d)
            if gap_k < delta_floor:
                trial_ok = False
                break
            min_gap_all = min(min_gap_all, gap_k)
            c_seed = 4.0 * s * math.log2(s + 2.0) + 16.0
            J_gap = max(4, math.ceil(math.log2(c_seed / gap_k)))
            max_J_all = max(max_J_all, J_gap)
            da_k = [Dk_min[a] / D4 for a in range(N2)]
            qX_dec = [_quad_int_d(Xk, vk0_rep[a]) / D4 for a in range(N2)]
            _cache = {}

            # Top-scale single-shortest-vector approximation (valid to < 1e-19 in float64 at j_top
            # where 2^{j_top} * Re(tau_c) * gap_k >= 14: Q_{Y_k}(v_0) - d_a = 0 cancels tau_c identically).
            def top_eval_single(j_lvl, tau_c, _qXd=qX_dec, _c=_cache):
                hit = _c.get(j_lvl)
                if hit is not None:
                    return hit
                sc_d = Decimal(1 << j_lvl)
                out = [1.0 + 0j]
                for a in range(1, N2):
                    ang = float((sc_d * _qXd[a]) % D2) * math.pi
                    out.append(2.0 * cmath.exp(1j * ang))
                _c[j_lvl] = out
                return out

            norm_vals_k, _, _ = _solve_tau_circle_fft_node_d(da_k, top_eval_single, J=J_gap, d_ord=d_ord)
            wk = wts[k]
            for a in range(N2):
                d_shift = float(da_k[a] - da_Y[a])
                max_shift_all = max(max_shift_all, abs(d_shift))
                acc[a] += wk * norm_vals_k[a] * math.exp(-math.pi * d_shift)
        if trial_ok:
            return acc, min_gap_all, max_J_all, max_shift_all
        trial += 1


def exact_wunit_level_Q(s: int, j: int, M: int, K: float, J: int, delta_Y: float = 0.0, lam1_sq: float = math.sqrt(3.0) / 2.0):
    """Sec. 3 standalone 100%-unconditional K_Y-free & lam1-free global 2^s-coset Cartan bound."""
    if s < 1 or j < 0 or M < 1 or J < 1 or K < 0.0 or lam1_sq <= 0.0 or not (0.0 <= delta_Y < 1.0):
        raise ValueError(
            f"Invalid domain parameters: s={s}, j={j}, M={M}, K={K}, J={J}, delta_Y={delta_Y}, lam1_sq={lam1_sq}"
        )
    mu_sq = min(math.sqrt(3.0) / 2.0, lam1_sq)
    lam1_eff = lam1_sq - delta_Y * mu_sq
    eff_log2 = j + math.log2(lam1_eff)
    if eff_log2 > 800.0:
        # Asymptotic exact regime: r = 1 shell contributes 2^s => log2_E = s (NOT 0!).
        log2_E_strip = float(s) + 1e-12
        log2_E_anchor = float(s) + 1e-12
        ln_E_strip = log2_E_strip * math.log(2.0)
        ln_E1 = log2_E_anchor * math.log(2.0)
        beta_sc = (81.0 / (16.0 * math.pi * mu_sq)) * (ln_E1 + 3.5)
        B_eff = beta_sc / (1.0 - delta_Y)
        inv_one_minus_r = 2.0 * (B_eff + 1.0)
        ln_M_y0_over_c = ln_E_strip + (math.pi * s / 8.0) * (1.0 + delta_Y) * mu_sq + math.log(1.0 / 0.95)
        c_part = (4.0 * math.pi * math.e * (B_eff + 1.0)) / (16.0 * beta_sc) * (1.0 + 1e-12)
    else:
        sc_lam1_eff = math.ldexp(lam1_eff, j)
        log2_E_strip = _cached_shell_log2_E(s, 0.5 * sc_lam1_eff)
        log2_E_anchor = _cached_shell_log2_E(s, sc_lam1_eff)
        ln_E_strip = log2_E_strip * math.log(2.0)
        ln_E1 = log2_E_anchor * math.log(2.0)
        beta_sc = (81.0 / (16.0 * math.pi * mu_sq)) * (ln_E1 + 3.5)
        B_eff = beta_sc / (1.0 - delta_Y)
        inv_one_minus_r = 2.0 * (B_eff + 1.0)
        ln_M_y0_over_c = ln_E_strip + (math.pi * s / 8.0) * (1.0 + delta_Y) * mu_sq + math.log(1.0 / 0.95)
        if j <= 1000:
            sc = math.ldexp(1.0, j)
            n_int = math.ceil(sc / (16.0 * beta_sc))
            n_int_over_sc = n_int / sc
        else:
            n_int_over_sc = (1.0 / (16.0 * beta_sc)) + math.ldexp(1.0, -1000)
        c_part = n_int_over_sc * (4.0 * math.pi * math.e * (B_eff + 1.0))
    ln_inv_eta = s * math.log(2.0) + math.log(
        max(10.0, 1250.0 * M * M * (K + 1.0) * J * (2.0 * math.sqrt(2.0 * s) + 6.0) * math.sqrt(s))
    )
    Q_pt = (2.0 * inv_one_minus_r * ln_M_y0_over_c * (1.0 + math.log(2.0 * c_part) + ln_inv_eta)) / math.log(2.0)
    N_a = (Q_pt + log2_E_strip) * math.log(2.0) / math.log(8.0 / 7.0)
    Q_circ = 13.0 * (Q_pt + log2_E_strip) + N_a * math.log2(3.5 * ((16.0 * math.e * J) ** 4))
    return log2_E_strip, Q_pt, Q_circ, N_a


def wunit_inner_bits(s: int, B_prec: float, kappa_mode: str, extra_calls_bits: float = 0.0) -> float:
    """Exact audited Sec. 3 standalone unconditional K_Y-free & lam1-free inner bit-ops (Thm 4.3)."""
    mu_sq = math.sqrt(3.0) / 2.0
    delta_Y = (1.0 / (16.0 * (s + 2.0))) if kappa_mode == "k2" else 0.0
    lam1_eff = (1.0 - delta_Y) * mu_sq
    log2_E_bern = _cached_shell_log2_E(s, 0.60 * mu_sq) + (math.pi * (0.10 * s * mu_sq + 0.14)) / math.log(2.0)
    log2_E0 = _cached_shell_log2_E(s, 0.5 * lam1_eff)
    M = math.ceil((B_prec + log2_E_bern + 5.0) / math.log2(2.0 + math.sqrt(3.0)))
    M += M % 2

    P_init = B_prec
    J = max(4, 3 * s if kappa_mode == "k2" else 8)
    K = float(max(4, math.ceil(J * math.log(2.0) / math.log(4.0 / 3.0))))
    for _ in range(8):
        if kappa_mode == "k3":
            J = max(4, math.ceil(math.log2(max(2.0, s + P_init))) + 2)
        elif kappa_mode == "k2":
            J = 3 * s + math.ceil(math.log2(
                max(16.0, 500.0 * (P_init + s + 4.0) * (s + 2.0) * (2.0 * math.sqrt(2.0 * s) + 6.0) * M * M / mu_sq)
            ))
        else:
            raise ValueError(kappa_mode)
        K = float(max(4, math.ceil(J * math.log(2.0) / math.log(4.0 / 3.0))))
        _, Q0, Qc0, N_a0 = exact_wunit_level_Q(s, 0, M, K, J, delta_Y=delta_Y, lam1_sq=mu_sq)
        sum_loss = 0.0
        for j in range(min(J, 12)):
            lE, _, Qc, _ = exact_wunit_level_Q(s, j, M, K, J, delta_Y=delta_Y, lam1_sq=mu_sq)
            sum_loss += Qc + s + lE + 6.0
        if J > 12:
            lE12, _, Qc12, _ = exact_wunit_level_Q(s, 12, M, K, J, delta_Y=delta_Y, lam1_sq=mu_sq)
            sum_loss += (J - 12) * (Qc12 + s + lE12 + 6.0)
        P_init = B_prec + sum_loss

    d = math.ceil((P_init + log2_E0) / math.log2(5.0 / 4.0))
    if kappa_mode == "k3":
        P_b = max(4.0, B_prec)
        P_gso = max(P_b, s * math.log2(max(2.0, s)) + 64.0)
        stage0 = 2.0 * s + extra_calls_bits + TIE_OVERHEAD_BITS + bitops_mv13(s, P_b)
        stage0b = 1.0 * s + extra_calls_bits + 3.0 * math.log2(s) + math.log2(P_gso) + math.log2(math.log2(P_gso))
        stage1a = 3.0 * s + extra_calls_bits + 2.0 + 2.0 * math.log2(s) + math.log2(P_b) + math.log2(math.log2(P_b))
        stage1b = 2.0 * s + extra_calls_bits + 2.0 * math.log2(s) + math.log2(P_init) + math.log2(math.log2(P_init))
        prep = log2_add(log2_add(stage0, stage0b), log2_add(stage1a, stage1b))
    else:
        P_mv = max(B_prec, 6.0 * s + 64.0)
        P_gso = max(P_mv, s * math.log2(max(2.0, s)) + 64.0)
        P_q = max(P_mv, P_init)
        stage0 = math.log2(M) + 2.0 * s + extra_calls_bits + TIE_OVERHEAD_BITS + bitops_mv13(s, P_mv)
        stage0b = 1.0 * s + extra_calls_bits + 3.0 * math.log2(s) + math.log2(P_gso) + math.log2(math.log2(P_gso))
        stage1a = math.log2(M) + 2.0 * s + extra_calls_bits + 2.0 + 2.0 * math.log2(s) + math.log2(P_mv) + math.log2(math.log2(P_mv))
        stage1b = math.log2(M) + 2.0 * s + extra_calls_bits + 2.0 * math.log2(s) + math.log2(P_q) + math.log2(math.log2(P_q))
        prep = log2_add(log2_add(stage0, stage0b), log2_add(stage1a, stage1b))

    stage3a_mults = 16.0 * d + 8.0 * d * math.log2(4.0 * d) + 16.0 * d * math.log2(P_init)
    stage3a = (
        2.0 * s + extra_calls_bits + math.log2(M) + math.log2(K) + math.log2(J)
        + math.log2(stage3a_mults) + math.log2(P_init) + math.log2(math.log2(P_init))
    )
    steps_3b = max(16.0, 20.0 * (Q0 + N_a0))
    d_loc = max(16.0, math.ceil(5.0 * Qc0))
    stage3b = (
        1.0 * s + extra_calls_bits + math.log2(M) + math.log2(K) + math.log2(J)
        + math.log2(8.0 * steps_3b * d_loc * math.log2(d_loc))
        + math.log2(P_init) + math.log2(math.log2(P_init))
    )
    return log2_add(prep, log2_add(stage3a, stage3b))


