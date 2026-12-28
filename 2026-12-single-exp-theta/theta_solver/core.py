"""Canonical standalone complex Riemann theta solver primitives (Sec. 1, Sec. 2, Sec. 3-4).

Pure Python stdlib complex Riemann theta solver core.
Provides:
  - Sec. 1: exact algebraic tie-count recurrence |T(p)| = 1 + isqrt(1 + S(p)) & FWHT Obs 1.2(1) check.
  - Sec. 2: Thm 2.1 deterministic O~(2^{3s}) mod-4 near-tie BFS, Thm 2.2 mod-2r shell packing,
    Obs 2.3(1-2) Siegel-corner pi/24 phase & HKZ 2^{1.170 s} strip collapse, Obs 2.3(3) real-zero pole blowup.
  - Sec. 3-4: Thm 3.2 tightened 4/9 cylinder anchor & global 2^s-coset Cartan bound,
    Thm 3.2(3) Frobenius rank-2 separation identity & GOE Parseval anchor,
    Thm 4.1 inward-shrinking Zero-Free-Circle Cauchy-FFT sqrt extraction (annihilating Obs 2.3(3)),
    Thm 4.2 universal second-shortest Voronoi relevance gap certification (< 2 * 2^{2s} ops),
    Thm 4.3 zero-error Las Vegas O~(2^{2s} poly(L, B, K_Y)) solver (zero Mod-4 BFS),
    and Obs 6.3(2) diagonal perturbation no-go on Obs 1.2(2).
"""
import cmath
from collections import deque
from decimal import Decimal, getcontext
from fractions import Fraction
from itertools import product
import math
import random

from ._math import (
    exact_cartan_level_Q,
    exact_shell_log2_E,
    cartan_inner_bits,
)


def cholesky_f(G):
    """Lower-triangular Cholesky factor L of SPD matrix G = L L^T."""
    n = len(G)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            acc = sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                diag = G[i][i] - acc
                if diag <= 0.0:
                    raise ValueError(f"Matrix is not positive definite (pivot {i}: {diag})")
                L[i][j] = math.sqrt(diag)
            else:
                L[i][j] = (G[i][j] - acc) / L[j][j]
    return L


def quad_form_f(G, v):
    """Evaluate v^T G v."""
    s = len(v)
    return sum(v[i] * G[i][j] * v[j] for i in range(s) for j in range(s))


def mat_mul_vec_T(L, v):
    """Compute u = L^T v so ||u||_2^2 = v^T (L L^T) v = v^T Y v."""
    s = len(v)
    return [sum(L[i][k] * v[i] for i in range(k, s)) for k in range(s)]


def _nearest_int_with_parity_f(x, parity):
    k = math.floor(0.5 * (x - parity) + 0.5)
    return 2 * k + parity


def _needs_exact_dec_enum(Y):
    """Detect moderate/high conditioning, small/large pivots, or Cholesky pivot cancellation
    where float64 sphere enumeration can lose accuracy and exact auto-escalating Decimal
    enumeration is required."""
    s = len(Y)
    diags = [Y[i][i] for i in range(s)]
    min_d = min(diags)
    max_d = max(diags)
    if min_d <= 0.0 or not math.isfinite(max_d):
        raise ValueError(f"Non-SPD or non-finite diagonal in Y: {diags}")
    if (min_d < 1e-12) or (max_d >= 1e12) or (max_d / min_d > 1e4):
        return True
    for i in range(s):
        for j in range(i + 1, s):
            aij = abs(Y[i][j])
            if aij > 0.0 and (max_d / aij > 1e8):
                return True
    try:
        L = cholesky_f(Y)
    except ValueError:
        # Float64 cancellation can turn a tiny positive pivot <= 0; let exact Decimal verify SPD.
        return True
    min_piv_sq = min(L[i][i] * L[i][i] for i in range(s))
    if (min_piv_sq <= 0.0) or (min_piv_sq < 1e-12) or (max_d / min_piv_sq > 1e4):
        return True
    return False


def coset_min_and_lam1_f(Y):
    """Per-coset Babai-pruned Cholesky sphere enumeration of D_min[a] = min_{v in 2Z^s + a} v^T Y v,
    one shortest vector v0_rep[a] per coset, and lam1^2 = min_{w in Z^s \\ {0}} w^T Y w.

    Uses strictly scale-relative float64 pruning on well-conditioned inputs (max_diag/min_piv_sq <= 1e4)
    and automatically dispatches moderately/severely ill-conditioned or extreme-pivot matrices
    to exact auto-escalating LLL+Decimal sphere enumeration (`coset_min_voronoi_d`).
    """
    s = len(Y)
    N2 = 1 << s
    if _needs_exact_dec_enum(Y):
        from .upgrades import coset_min_voronoi_d
        Y_d = [[Decimal(float(x)) for x in row] for row in Y]
        D_d, v0_rep, lam1_d, _, _, _ = coset_min_voronoi_d(Y_d)
        return [float(x) for x in D_d], v0_rep, float(lam1_d)

    L = cholesky_f(Y)
    U = [[L[j][i] for j in range(s)] for i in range(s)]
    Y_frac = [[Fraction(Y[i][j]) for j in range(s)] for i in range(s)]

    def _quad_frac(v):
        tot = Fraction(0)
        for ii in range(s):
            vi = v[ii]
            if vi:
                row = Y_frac[ii]
                for jj in range(s):
                    vj = v[jj]
                    if vj:
                        tot += vi * vj * row[jj]
        return tot

    D_min = [0.0] + [float("inf")] * (N2 - 1)
    v0_rep = [tuple([0] * s)] + [None] * (N2 - 1)
    rel_slack = 1.0 + 1e-9

    for mask in range(1, N2):
        # Tight backward Babai nearest-plane initial bound for this exact mod-2 coset
        y_bab = [0] * s
        bab_acc = 0.0
        for i in range(s - 1, -1, -1):
            sh = sum(U[i][j] * y_bab[j] for j in range(i + 1, s))
            p_i = (mask >> i) & 1
            z_i = _nearest_int_with_parity_f(-sh / U[i][i], p_i)
            y_bab[i] = z_i
            d = U[i][i] * z_i + sh
            bab_acc += d * d
        best_v = [tuple(y_bab)]
        best_qf = [_quad_frac(best_v[0])]
        best_q = [float(best_qf[0])]
        cur = [0] * s

        def rec(i, acc):
            if i < 0:
                if acc <= best_q[0] * rel_slack:
                    qf = _quad_frac(cur)
                    if qf < best_qf[0]:
                        best_qf[0] = qf
                        best_q[0] = float(qf)
                        best_v[0] = tuple(cur)
                return
            sh = sum(U[i][j] * cur[j] for j in range(i + 1, s))
            rem = best_q[0] * rel_slack - acc
            if rem < 0.0:
                return
            uii = U[i][i]
            rad = math.sqrt(rem) / uii
            cen = -sh / uii
            lo = math.ceil(cen - rad)
            hi = math.floor(cen + rad)
            p_i = (mask >> i) & 1
            if (lo & 1) != p_i:
                lo += 1
            for z in range(lo, hi + 1, 2):
                cur[i] = z
                d = uii * z + sh
                rec(i - 1, acc + d * d)

        rec(s - 1, 0.0)
        D_min[mask] = best_q[0]
        v0_rep[mask] = best_v[0]

    lam1_sq = min(D_min[1:])
    return D_min, v0_rep, lam1_sq


def exact_tie_counts(D_min_int):
    """Thm 1.1(2)  exact algebraic tie-count recurrence |T(p)| = 1 + isqrt(1 + S(p))
    from exact integer coset minimum squared norms D_min_int[0..2^m - 1]."""
    N2 = len(D_min_int)
    order = sorted(range(N2), key=lambda p: (D_min_int[p], p))
    ties = [0] * N2
    ties[0] = 1
    for p in order:
        if p == 0:
            continue
        dp = D_min_int[p]
        S_p = 0
        for q in range(1, N2):
            if q == p:
                continue
            r = p ^ q
            if D_min_int[q] + D_min_int[r] == dp:
                S_p += ties[q] * ties[r]
        root = math.isqrt(1 + S_p)
        assert root * root == 1 + S_p, f"Non-square discriminant 1 + S({p}) = {1 + S_p}"
        ties[p] = 1 + root
    return ties


def fast_mod4_near_ties_f(Y, D_min, v0_rep, lam1, eps_ratio=0.999):
    """Thm 2.1 Deterministic O~(2^{3s}) Mod-4 Near-Tie BFS (<= 2^{3s} coset-pair steps,
    <= 2 * 2^{3s} signed try_add edge relaxations; exact Fraction boundary tie-break)."""
    s = len(Y)
    N2 = 1 << s
    Y_frac = [[Fraction(Y[i][j]) for j in range(s)] for i in range(s)]

    def _quad_frac(v):
        tot = Fraction(0)
        for ii in range(s):
            vi = v[ii]
            if vi:
                row = Y_frac[ii]
                for jj in range(s):
                    vj = v[jj]
                    if vj:
                        tot += vi * vj * row[jj]
        return tot

    D_min_frac = [_quad_frac(v0_rep[a]) for a in range(N2)]
    lam1_frac = min(D_min_frac[1:])
    eps_ratio_frac = Fraction(eps_ratio)
    eps_full_frac = 4 * eps_ratio_frac * lam1_frac
    eps_half_frac = 2 * eps_ratio_frac * lam1_frac
    eps_full = 4.0 * eps_ratio * lam1
    eps_half = 2.0 * eps_ratio * lam1
    found = {}
    queued = set()
    q = deque()
    coset_pairs = 0
    edge_relaxations = 0

    def try_add(v, a_mask):
        qv = quad_form_f(Y, v)
        sum_abs = sum(abs(v[i] * Y[i][j] * v[j]) for i in range(s) for j in range(s))
        scale_guard = max(1.0, abs(qv), sum_abs)
        thr_full = D_min[a_mask] + eps_full
        if abs(qv - thr_full) <= 1e-9 * scale_guard:
            qf = _quad_frac(v)
            in_full = qf < D_min_frac[a_mask] + eps_full_frac
        else:
            qf = None
            in_full = qv < thr_full
        if in_full:
            c4 = tuple(x & 3 for x in v)
            if c4 not in found:
                found[c4] = (v, a_mask, qv)
            thr_half = D_min[a_mask] + eps_half
            if abs(qv - thr_half) <= 1e-9 * scale_guard:
                if qf is None:
                    qf = _quad_frac(v)
                in_half = qf < D_min_frac[a_mask] + eps_half_frac
            else:
                in_half = qv < thr_half
            if in_half and c4 not in queued:
                queued.add(c4)
                q.append(v)

    try_add(tuple([0] * s), 0)
    for a in range(1, N2):
        v0 = v0_rep[a]
        try_add(v0, a)
        try_add(tuple(-x for x in v0), a)

    while q:
        u = q.popleft()
        for a in range(N2):
            coset_pairs += 1
            v0 = v0_rep[a]
            v = tuple(2 * u[k] + v0[k] for k in range(s))
            try_add(v, a)
            edge_relaxations += 1
            if a != 0:
                try_add(tuple(-x for x in v), a)
                edge_relaxations += 1
    assert coset_pairs <= (1 << (3 * s)) and edge_relaxations <= (2 << (3 * s))
    return found


def compute_voronoi_relevant_f(Y):
    """Voronoi-relevant vectors VR(L_Y) for Z^s under metric Y using per-coset Babai-pruned
    Cholesky sphere enumeration and exact Fraction leaf comparisons (dispatches ill-conditioned
    matrices with max_diag/min_piv_sq > 1e4 to exact auto-escalating LLL+Decimal `coset_min_voronoi_d`)."""
    s = len(Y)
    N2 = 1 << s
    if _needs_exact_dec_enum(Y):
        from .upgrades import coset_min_voronoi_d
        Y_d = [[Decimal(float(x)) for x in row] for row in Y]
        _, _, _, vr, _, _ = coset_min_voronoi_d(Y_d)
        return vr

    L = cholesky_f(Y)
    U = [[L[j][i] for j in range(s)] for i in range(s)]
    Y_frac = [[Fraction(Y[i][j]) for j in range(s)] for i in range(s)]
    rel_slack = 1.0 + 1e-9

    def _quad_frac(v):
        tot = Fraction(0)
        for ii in range(s):
            vi = v[ii]
            if vi:
                row = Y_frac[ii]
                for jj in range(s):
                    vj = v[jj]
                    if vj:
                        tot += vi * vj * row[jj]
        return tot

    vr = []
    for mask in range(1, N2):
        y_bab = [0] * s
        for i in range(s - 1, -1, -1):
            sh = sum(U[i][j] * y_bab[j] for j in range(i + 1, s))
            p_i = (mask >> i) & 1
            y_bab[i] = _nearest_int_with_parity_f(-sh / U[i][i], p_i)
        b_tup = tuple(y_bab)
        best_q = [_quad_frac(b_tup)]
        best_f = [float(best_q[0])]
        found = [b_tup]
        cur = [0] * s

        def rec(i, acc):
            if i < 0:
                tup = tuple(cur)
                qf = _quad_frac(tup)
                bq = best_q[0]
                if qf < bq:
                    best_q[0] = qf
                    best_f[0] = float(qf)
                    found.clear()
                    found.append(tup)
                elif qf == bq and tup not in found:
                    found.append(tup)
                return
            sh = sum(U[i][j] * cur[j] for j in range(i + 1, s))
            rem = best_f[0] * rel_slack - acc
            if rem < 0.0:
                return
            uii = U[i][i]
            rad = math.sqrt(rem) / uii
            cen = -sh / uii
            lo = math.ceil(cen - rad)
            hi = math.floor(cen + rad)
            p_i = (mask >> i) & 1
            if (lo & 1) != p_i:
                lo += 1
            for z in range(lo, hi + 1, 2):
                cur[i] = z
                d = uii * z + sh
                rec(i - 1, acc + d * d)

        rec(s - 1, 0.0)
        if len(found) == 2:
            v1, v2 = found
            assert all(v1[k] == -v2[k] for k in range(s))
            vr.append(v1)
            vr.append(v2)
    return vr


def brute_second_shortest_gap_f(Y, D_min, v0_rep, lam1):
    """Exact brute-force Delta_min(Y) = min_a min_{v in (Z^s + a/2) \\ {+/-v*(a)}} (Q(v) - d_a)."""
    s = len(Y)
    N2 = 1 << s
    L = cholesky_f(Y)
    U = [[L[j][i] for j in range(s)] for i in range(s)]
    R2_full = 9.0 * max(D_min) + 16.0 * lam1 + 1.0
    gaps = [float("inf")] * N2
    cur = [0] * s

    def rec(i, acc):
        if i < 0:
            mask = 0
            for k in range(s):
                if cur[k] & 1:
                    mask |= (1 << k)
            v_int = tuple(cur)
            v0 = v0_rep[mask]
            if v_int == v0 or all(v_int[k] == -v0[k] for k in range(s)):
                return
            ex = 0.25 * (acc - D_min[mask])
            if ex < gaps[mask]:
                gaps[mask] = ex
            return
        sh = sum(U[i][j] * cur[j] for j in range(i + 1, s))
        rem = R2_full - acc
        if rem < 0.0:
            return
        rad = math.sqrt(rem) / U[i][i]
        cen = -sh / U[i][i]
        for z in range(math.ceil(cen - rad), math.floor(cen + rad) + 1):
            cur[i] = z
            d = U[i][i] * z + sh
            rec(i - 1, acc + d * d)

    rec(s - 1, 0.0)
    return min(gaps), gaps


def voronoi_gap_cert_f(Y, D_min, v0_rep, vr):
    """Thm 4.2 Deterministic O~(2^{2s}) Second-Shortest Gap Certification via VR(L_Y).

    ALWAYS evaluates Q(cand) - Q(v0) using exact Fraction arithmetic (zero float64 cancellation
    even on well-conditioned near-ties such as [[1e12, 1e-9], [1e-9, 1e12]]).
    """
    s = len(Y)
    N2 = 1 << s
    gaps = [float("inf")] * N2
    evals = 0
    Y_frac = [[Fraction(Y[i][j]) for j in range(s)] for i in range(s)]

    def _qf_exact(v):
        tot = Fraction(0)
        for i in range(s):
            vi = v[i]
            if vi:
                row = Y_frac[i]
                for j in range(s):
                    vj = v[j]
                    if vj:
                        tot += vi * vj * row[j]
        return tot

    D_exact = [_qf_exact(v0_rep[a]) for a in range(N2)]
    for a in range(N2):
        v0 = v0_rep[a]
        neg_v0 = tuple(-x for x in v0)
        da_int = D_exact[a]
        for r in vr:
            cand = tuple(v0[k] + 2 * r[k] for k in range(s))
            evals += 1
            if cand == neg_v0:
                continue
            ex = 0.25 * float(_qf_exact(cand) - da_int)
            if ex < gaps[a]:
                gaps[a] = ex
    return min(gaps), gaps, evals


def make_goe_matrix(s, rng, sigma):
    """Sample A ~ sigma * GOE(s): Var(A_ii) = 2 * sigma^2, Var(A_ij) = sigma^2 (i < j)."""
    A = [[0.0] * s for _ in range(s)]
    for i in range(s):
        A[i][i] = rng.gauss(0.0, math.sqrt(2.0) * sigma)
        for j in range(i + 1, s):
            v = rng.gauss(0.0, sigma)
            A[i][j] = A[j][i] = v
    return A


def make_y_compat_goe(Y, rng, max_norm=0.22):
    """Sample Y-compatible Delta = L A L^T from GOE(s) conditioned on ||A||_F <= max_norm."""
    s = len(Y)
    L = cholesky_f(Y)
    sigma = max_norm / (2.0 * math.sqrt(s * (s + 1)))
    while True:
        A = make_goe_matrix(s, rng, sigma)
        fn = math.sqrt(sum(x * x for row in A for x in row))
        if 1e-6 < fn <= max_norm:
            break
    AL = [[sum(A[i][k] * L[j][k] for k in range(s)) for j in range(s)] for i in range(s)]
    DX = [[sum(L[i][k] * AL[k][j] for k in range(s)) for j in range(s)] for i in range(s)]
    return DX, A


def make_test_lattices(s, rng):
    """Standard lattice family benchmark suite: Z^s, A_s, D_s, HKZ_s, RandSPD_s."""
    Y_Z = [[1.0 if i == j else 0.0 for j in range(s)] for i in range(s)]
    Y_A = [[2.0 if i == j else 1.0 for j in range(s)] for i in range(s)]
    B_D = [[0.0] * s for _ in range(s)]
    B_D[0][0], B_D[0][1] = 1.0, 1.0
    for r in range(1, s):
        B_D[r][r - 1], B_D[r][r] = 1.0, -1.0
    Y_D = [[sum(B_D[i][k] * B_D[j][k] for k in range(s)) for j in range(s)] for i in range(s)]
    R_hkz = [[1.0 if i == j else (-0.5 if i < j else 0.0) for j in range(s)] for i in range(s)]
    Y_H = [[sum(R_hkz[k][i] * R_hkz[k][j] for k in range(s)) for j in range(s)] for i in range(s)]
    A_r = [[rng.gauss(0, 1) for _ in range(s)] for _ in range(s)]
    Y_R = [
        [sum(A_r[k][i] * A_r[k][j] for k in range(s)) / s + (0.75 if i == j else 0.0) for j in range(s)]
        for i in range(s)
    ]
    return [(f"Z^{s}", Y_Z), (f"A_{s}", Y_A), (f"D_{s}", Y_D), (f"HKZ_{s}", Y_H), (f"RandSPD_{s}", Y_R)]


def brute_theta_exact_f(X, Y, R2_pad=12.0):
    """Direct brute-force sphere evaluation of all 2^s Riemann theta characteristics theta_a(0, X + iY)."""
    s = len(Y)
    L = cholesky_f(Y)
    U = [[L[j][i] for j in range(s)] for i in range(s)]
    R2 = sum(U[i][i] * U[i][i] for i in range(s)) * 0.25 + R2_pad
    vals = [0j] * (1 << s)
    cur = [0] * s

    def rec(i, acc):
        if i < 0:
            mask = 0
            for k in range(s):
                if cur[k] & 1:
                    mask |= (1 << k)
            v = [0.5 * cur[k] for k in range(s)]
            vals[mask] += math.exp(-math.pi * acc) * cmath.exp(1j * math.pi * quad_form_f(X, v))
            return
        sh = sum(U[i][j] * (0.5 * cur[j]) for j in range(i + 1, s))
        rem = R2 - acc
        if rem < 0.0:
            return
        rad = math.sqrt(rem) / U[i][i]
        cen = -sh / U[i][i]
        for z in range(math.ceil(2.0 * (cen - rad)), math.floor(2.0 * (cen + rad)) + 1):
            cur[i] = z
            d = U[i][i] * (0.5 * z) + sh
            rec(i - 1, acc + d * d)

    rec(s - 1, 0.0)
    return vals


def ps_sqrt_raw(g, d, sign_hint):
    """Naive power-series square root (vulnerable to Obs 2.3(3) interior-zero pole blowup)."""
    if d < 1 or len(g) < d:
        raise ValueError(f"ps_sqrt_raw requires d >= 1 and len(g) >= d, got d={d}, len(g)={len(g)}")
    r = cmath.sqrt(g[0])
    if sign_hint is not None and (r.real * sign_hint.real + r.imag * sign_hint.imag) < 0.0:
        r = -r
    f = [0j] * d
    f[0] = r
    if abs(r) < 1e-14:
        return f
    inv_2r = 1.0 / (2.0 * r)
    for k in range(1, d):
        acc = g[k]
        for i in range(1, k):
            acc -= f[i] * f[k - i]
        f[k] = acc * inv_2r
    return f


def ps_eval(f, h):
    """Evaluate power series f at complex point h via Horner's method."""
    acc = 0j
    for c in reversed(f):
        acc = acc * h + c
    return acc


_FFT_PLAN_CACHE = {}


def _get_fft_plan(n, inverse):
    key = (n, inverse)
    plan = _FFT_PLAN_CACHE.get(key)
    if plan is not None:
        return plan
    swaps = []
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            swaps.append((i, j))
    sign = 1.0 if inverse else -1.0
    stages = []
    length = 2
    while length <= n:
        half = length >> 1
        ang = sign * 2.0 * math.pi / length
        twiddles = [cmath.exp(1j * (ang * k)) for k in range(half)]
        stages.append((length, half, twiddles))
        length <<= 1
    plan = (swaps, stages, 1.0 / n)
    _FFT_PLAN_CACHE[key] = plan
    return plan


def fft_radix2(vals, inverse=False):
    """Exact iterative radix-2 Cooley-Tukey FFT with cached bit-reversal & twiddle tables."""
    n = len(vals)
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError(f"fft_radix2 requires power-of-two length >= 1, got n={n}")
    swaps, stages, inv_n = _get_fft_plan(n, inverse)
    a = list(vals)
    for i, j in swaps:
        a[i], a[j] = a[j], a[i]
    for length, half, twiddles in stages:
        for i in range(0, n, length):
            for k in range(half):
                ik = i + k
                ikh = ik + half
                u = a[ik]
                v = a[ikh] * twiddles[k]
                a[ik] = u + v
                a[ikh] = u - v
    if inverse:
        a = [x * inv_n for x in a]
    return a


def circle_cauchy_sqrt_extract(
    eval_G_fn,
    sign_at_0,
    d_out,
    r_cand_list=(1.25, 1.35, 1.45),
    theta_cand_list=(math.pi, 0.5 * math.pi, 1.5 * math.pi, 0.75 * math.pi, 1.25 * math.pi),
    N_fft=64,
    neg_tol=1e-10,
):
    """Thm 4.1 Zero-Free-Circle Cauchy-FFT Square-Root Extractor (annihilates Obs 2.3(3)).

    Contract: operates under the solver's algebraic doubling premise G(h) = g(h)^2 with
    holomorphic g(h) (so every interior zero of G has even multiplicity by identity) and
    certified sign_at_0 from Stage-0 / higher-level seeding. Outer-circle winding parity
    plus pointwise and l1 polynomial-square residual checks certify branch selection and
    reject odd-multiplicity or well-separated simple-zero corruptions; they are NOT a
    standalone proof of global analytic square-root existence against adversarial
    closely-spaced non-squares or forged sign_at_0 inputs.
    """

    def continue_adaptive(h_start, h_end, start_val, max_splits=64):
        stack = [h_end]
        h_cur = h_start
        cur = start_val
        min_mod = abs(cur)
        splits = 0
        while stack:
            h_nxt = stack[-1]
            gv = eval_G_fn(h_nxt)
            r1 = cmath.sqrt(gv)
            if abs(r1) < 1e-12:
                return None, 0.0
            r = r1 if abs(r1 - cur) <= abs(-r1 - cur) else -r1
            if abs(r - cur) < 0.40 * max(abs(cur), abs(r)):
                cur = r
                h_cur = h_nxt
                stack.pop()
                if abs(cur) < min_mod:
                    min_mod = abs(cur)
            else:
                if splits >= max_splits:
                    return None, 0.0
                stack.append(0.5 * (h_cur + h_nxt))
                splits += 1
        return cur, min_mod

    for r_star in r_cand_list:
        for theta_star in theta_cand_list:
            h_anchor = r_star * cmath.exp(1j * theta_star)
            anchor_val, ray_min = continue_adaptive(0.0 + 0j, h_anchor, sign_at_0, max_splits=64)
            if anchor_val is None:
                continue
            mult_sub = max(4, (256 + N_fft - 1) // N_fft)
            N_sub = N_fft * mult_sub
            circ_pts = [
                r_star * cmath.exp(1j * (theta_star + 2.0 * math.pi * k / N_sub))
                for k in range(N_sub + 1)
            ]
            cur = anchor_val
            circ_vals_full = [cur]
            circ_min = abs(cur)
            ok = True
            for k in range(1, N_sub + 1):
                nxt_v, seg_min = continue_adaptive(circ_pts[k - 1], circ_pts[k], cur, max_splits=16)
                if nxt_v is None:
                    ok = False
                    break
                cur = nxt_v
                circ_vals_full.append(cur)
                if seg_min < circ_min:
                    circ_min = seg_min
            if not ok:
                continue
            if abs(circ_vals_full[-1] - anchor_val) > 1e-6 * abs(anchor_val):
                continue
            stride = N_sub // N_fft
            samples = [circ_vals_full[q * stride] for q in range(N_fft)]
            coeffs = []
            inv_N = 1.0 / N_fft
            r_pow = 1.0
            for k in range(d_out):
                acc = 0j
                for q in range(N_fft):
                    ang = theta_star + 2.0 * math.pi * q * inv_N
                    acc += samples[q] * cmath.exp(-1j * k * ang)
                coeffs.append((acc * inv_N) / r_pow)
                r_pow *= r_star
            if abs(coeffs[0] - sign_at_0) < 0.25 * abs(sign_at_0):
                # Branch alignment at h = 0 follows caller-supplied `sign_at_0` (anchored inductively
                # from the unique top-level seed at tau_0 in Alg. A.2/A.4; does not reject global
                # negation of a flipped external seed). Strict continuous polynomial-square + Hardy-space
                # holomorphy check rejects odd-zero functions such as G(h) = h - z_0.
                h_pts = [circ_pts[q * stride] for q in range(N_fft)]
                G_samples = [eval_G_fn(hq) for hq in h_pts]
                min_g = min(abs(z) for z in G_samples)
                max_g = max(abs(z) for z in G_samples)
                if min_g < 1e-24 or max_g < 1e-24:
                    continue
                # 1. Negative-frequency Hardy-space check: holomorphic f on |h| <= r_* has ~0 negative modes
                max_f = max(abs(z) for z in samples)
                neg_mode_max = 0.0
                for k_neg in range(N_fft // 2, N_fft):
                    acc_neg = 0j
                    for q in range(N_fft):
                        ang = theta_star + 2.0 * math.pi * q * inv_N
                        acc_neg += samples[q] * cmath.exp(-1j * k_neg * ang)
                    mag_neg = abs(acc_neg * inv_N)
                    if mag_neg > neg_mode_max:
                        neg_mode_max = mag_neg
                if neg_mode_max > neg_tol * max_f:
                    continue
                # 2. Pointwise circle residual: max_q |f(h_q)^2 - G(h_q)| <= 1e-3 * max_g
                max_pt_err = 0.0
                max_p_circ = 0.0
                for q in range(N_fft):
                    fq = ps_eval(coeffs, h_pts[q])
                    afq = abs(fq)
                    if afq > max_p_circ:
                        max_p_circ = afq
                    err_q = abs(fq * fq - G_samples[q])
                    if err_q > max_pt_err:
                        max_pt_err = err_q
                if max_pt_err > 1e-3 * max_g:
                    continue
                # 3. Coefficient-space l1-weighted residual on |h| <= r_star + Blaschke-Harnack check
                d_g = min(N_fft // 2, 2 * d_out - 1)
                g_coeffs = []
                r_p = 1.0
                for k in range(d_g):
                    acc_g = 0j
                    for q in range(N_fft):
                        ang = theta_star + 2.0 * math.pi * q * inv_N
                        acc_g += G_samples[q] * cmath.exp(-1j * k * ang)
                    g_coeffs.append((acc_g * inv_N) / r_p)
                    r_p *= r_star
                p2_len = 2 * d_out - 1
                p2 = [0j] * p2_len
                for i_c in range(d_out):
                    ci = coeffs[i_c]
                    for j_c in range(d_out):
                        p2[i_c + j_c] += ci * coeffs[j_c]
                l1_err = 0.0
                r_p = 1.0
                for k in range(p2_len):
                    gk = g_coeffs[k] if k < d_g else 0j
                    l1_err += abs(p2[k] - gk) * r_p
                    r_p *= r_star
                if l1_err > 1e-3 * max_g:
                    continue
                # Continuous Blaschke-Harnack sign-lock check at h = 1 (App. D.1(2))
                if r_star > 1.0 + 1e-6:
                    m_0_bh = max(abs(coeffs[0] + sign_at_0), 1e-30)
                    M_tot_bh = max(math.sqrt(max_g) + max_p_circ, m_0_bh)
                    E_bh = (r_star + 1.0) / (r_star - 1.0)
                    p_at_1 = abs(ps_eval(coeffs, 1.0))
                    if p_at_1 > 1e-12:
                        ratio_log = math.log(max(l1_err, 1e-300) / M_tot_bh) + E_bh * math.log(M_tot_bh / m_0_bh)
                        if ratio_log > math.log(0.5 * p_at_1):
                            continue
                return coeffs, r_star, theta_star, min(ray_min, circ_min)
    raise RuntimeError("Circle-Cauchy-FFT sqrt failed to find a zero-free (r_*, theta_*)")


def solve_tau_circle_fft_node(X, da, top_eval_fn, J, d_ord=20, ratio=0.80, N_fft=64):
    """Monotonically inward-shrinking Circle-Cauchy-FFT tau-homotopy solver (zero sign oracle)."""
    N2 = len(da)
    tau_0 = float(1 << J)
    J_den = max(1, J)
    r_out = [1.25 + 0.25 * j / J_den for j in range(J + 1)]
    d_G = N_fft // 2
    ang_out = [2.0 * math.pi * q / N_fft for q in range(N_fft)]
    unit_out = [cmath.exp(1j * th) for th in ang_out]
    h_out_all = [[r_out[j] * u for u in unit_out] for j in range(J + 1)]
    inv_N = 1.0 / N_fft
    half_N = N_fft >> 1
    ray_fracs = [m / 8.0 for m in range(1, 9)]
    # Precompute per-level geometric arrays once per node call
    lvl_pre = []
    for j in range(J):
        r_hi, r_lo = r_out[j + 1], r_out[j]
        inv_r_hi = 1.0 / r_hi
        ratio_in = r_lo * inv_r_hi
        g_scales = [inv_N * (inv_r_hi ** k) for k in range(d_G)]
        lo_scales = [ratio_in ** k for k in range(d_ord)]
        one_scales = [inv_N * (inv_r_hi ** k) for k in range(d_ord)]
        ray_pos = [r_hi * f for f in ray_fracs]
        ray_neg = [-r_hi * f for f in ray_fracs]
        lvl_pre.append((r_hi, r_lo, g_scales, lo_scales, one_scales, ray_pos, ray_neg))

    def fast_circle_sqrt(G_circ, sign0, pre_j):
        r_hi, r_lo, g_scales, lo_scales, one_scales, ray_pos, ray_neg = pre_j
        G_fft = fft_radix2(G_circ, inverse=False)
        G_poly = [G_fft[k] * g_scales[k] for k in range(d_G)]
        for q_start, ray in ((0, ray_pos), (half_N, ray_neg)):
            cur = sign0
            cr, ci = cur.real, cur.imag
            ac2 = cr * cr + ci * ci
            min_m2 = ac2
            ok = True
            for hp in ray:
                gv = ps_eval(G_poly, hp)
                r1 = cmath.sqrt(gv)
                rr, ri = r1.real, r1.imag
                ar2 = rr * rr + ri * ri
                if ar2 < 1e-22:
                    ok = False
                    break
                if rr * cr + ri * ci < 0.0:
                    rr, ri = -rr, -ri
                dr = rr - cr
                di = ri - ci
                mx2 = ac2 if ac2 >= ar2 else ar2
                if dr * dr + di * di >= 0.2025 * mx2:
                    ok = False
                    break
                cr, ci, ac2 = rr, ri, ar2
                if ac2 < min_m2:
                    min_m2 = ac2
            if not ok:
                continue
            vals = [0j] * N_fft
            vals[q_start] = complex(cr, ci)
            mask_N = N_fft - 1
            for step in range(1, N_fft + 1):
                q = (q_start + step) & mask_N
                r1 = cmath.sqrt(G_circ[q])
                rr, ri = r1.real, r1.imag
                ar2 = rr * rr + ri * ri
                if ar2 < 1e-22:
                    ok = False
                    break
                if rr * cr + ri * ci < 0.0:
                    rr, ri = -rr, -ri
                dr = rr - cr
                di = ri - ci
                mx2 = ac2 if ac2 >= ar2 else ar2
                if dr * dr + di * di >= 0.2025 * mx2:
                    ok = False
                    break
                cr, ci, ac2 = rr, ri, ar2
                if step < N_fft:
                    vals[q] = complex(cr, ci)
                if ac2 < min_m2:
                    min_m2 = ac2
            if not ok:
                continue
            cur = complex(cr, ci)
            if abs(cur - vals[q_start]) > 1e-6 * abs(vals[q_start]):
                continue
            min_m = math.sqrt(min_m2)
            f_fft = fft_radix2(vals, inverse=False)
            if abs(f_fft[0] * inv_N - sign0) < 0.25 * abs(sign0):
                f_scale = max(1e-15, max(abs(z) for z in vals))
                if max(abs(f_fft[k]) * inv_N for k in range(half_N, N_fft)) > 1e-5 * f_scale:
                    continue
                modes_lo = [0j] * N_fft
                g_modes_lo = [0j] * N_fft
                val_at_1 = 0j
                for k in range(d_ord):
                    fk = f_fft[k]
                    modes_lo[k] = fk * lo_scales[k]
                    g_modes_lo[k] = G_fft[k] * lo_scales[k]
                    val_at_1 += fk * one_scales[k]
                f_lo_out = fft_radix2(modes_lo, inverse=True)
                g_lo_chk = fft_radix2(g_modes_lo, inverse=True)
                g_lo_scale = max(1e-15, max(abs(z) for z in g_lo_chk))
                if max(abs(f_lo_out[q] * f_lo_out[q] - g_lo_chk[q]) for q in range(N_fft)) > 1e-4 * g_lo_scale:
                    continue
                return f_lo_out, val_at_1, min_m
        eval_G = lambda h, gp=G_poly: ps_eval(gp, h)
        r_cands = (
            r_hi,
            0.75 * r_hi + 0.25 * r_lo,
            0.50 * (r_hi + r_lo),
            0.25 * r_hi + 0.75 * r_lo,
            r_lo,
        )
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
    neg_pi = -math.pi

    for step_idx in range(len(taus) - 1):
        t_cur = taus[step_idx]
        t_nxt = taus[step_idx + 1]
        dt = t_nxt - t_cur
        j_top = min(J, max(0, math.ceil(J - math.log2(max(1.0, t_nxt))) + 1))
        nxt_hints = [None] * (J + 1)
        for j in range(j_top, J + 1):
            nxt_hints[j] = top_eval_fn(j, t_nxt)
        h_top = h_out_all[j_top]
        cols_top = [top_eval_fn(j_top, t_cur + dt * h_top[q]) for q in range(N_fft)]
        cur_circ = [[cols_top[q][a] for q in range(N_fft)] for a in range(N2)]

        for j in range(j_top - 1, -1, -1):
            sc_next = float(1 << (j + 1))
            pre_j = lvl_pre[j]
            h_hi = h_out_all[j + 1]
            r_hi = r_out[j + 1]
            min_re_tau = t_cur - abs(dt) * r_hi
            neg_pi_sc = neg_pi * sc_next
            w_cache = {}
            nxt_circ = []
            nxt_h_lvl = []
            hints_j = hints[j]
            for a in range(N2):
                G_circ = [0j] * N_fft
                da_a = da[a]
                if a == 0:
                    for c in range(N2):
                        gap = da[c] + da[c] - da_a
                        if min_re_tau > 0.0 and math.pi * sc_next * min_re_tau * gap > 45.0:
                            continue
                        cc = cur_circ[c]
                        w_base = neg_pi_sc * gap
                        if abs(w_base) < 1e-15:
                            for q in range(N_fft):
                                cq = cc[q]
                                G_circ[q] += cq * cq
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
                                cq = cc[q]
                                G_circ[q] += w_vec[q] * cq * cq
                else:
                    for c in range(N2):
                        ca = c ^ a
                        if c > ca:
                            continue
                        gap = da[c] + da[ca] - da_a
                        if min_re_tau > 0.0 and math.pi * sc_next * min_re_tau * gap > 45.0:
                            continue
                        cc = cur_circ[c]
                        cca = cur_circ[ca]
                        w_base = neg_pi_sc * gap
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
                    G_circ = [2.0 * v for v in G_circ]
                f_vals_lo, f_at_1, m_mod = fast_circle_sqrt(G_circ, hints_j[a], pre_j)
                if m_mod < min_circ_mod:
                    min_circ_mod = m_mod
                nxt_circ.append(f_vals_lo)
                nxt_h_lvl.append(f_at_1)
            cur_circ = nxt_circ
            nxt_hints[j] = nxt_h_lvl
        hints = nxt_hints

    return [hints[0][a] * math.exp(-math.pi * da[a]) for a in range(N2)], len(taus) - 1, min_circ_mod


def solve_k3_circle_fft(X, Y, DX, r0=0.14, M_cheb=16, J=4, d_ord=20):
    """Thm 4.1 ZERO-ORACLE k=3 Solver: 1x Mod-4 BFS + Real-Chebyshev + Inward Circle-Cauchy-FFT."""
    if M_cheb % 2 != 0:
        M_cheb += 1
    s = len(Y)
    N2 = 1 << s
    D_min, v0_rep, lam1 = coset_min_and_lam1_f(Y)
    found = fast_mod4_near_ties_f(Y, D_min, v0_rep, lam1, 0.999)
    da = [0.25 * D_min[a] for a in range(N2)]
    by_coset = [[] for _ in range(N2)]
    for v, a_mask, qv in found.values():
        by_coset[a_mask].append((tuple(0.5 * x for x in v), 0.25 * qv - da[a_mask]))

    nodes = [r0 * math.cos((2 * k + 1) * math.pi / (2 * M_cheb)) for k in range(M_cheb)]
    bw = [((-1) ** k) * math.sin((2 * k + 1) * math.pi / (2 * M_cheb)) for k in range(M_cheb)]
    raw = [bw[k] / (-nodes[k]) for k in range(M_cheb)]
    denom = sum(raw)
    wts = [r / denom for r in raw]

    acc = [0j] * N2
    min_mod = float("inf")
    for k, zk in enumerate(nodes):
        Xk = [[X[i][j] + zk * DX[i][j] for j in range(s)] for i in range(s)]
        bc_x = [[(dq, quad_form_f(Xk, vh)) for vh, dq in by_coset[a]] for a in range(N2)]

        def top_eval(j_lvl, tau_c, _bc=bc_x):
            sc = float(1 << j_lvl)
            out = []
            for a in range(N2):
                v_sum = 0j
                for dq, qx in _bc[a]:
                    ex = -math.pi * sc * tau_c * dq + 1j * math.pi * sc * qx
                    if ex.real > -45.0:
                        v_sum += cmath.exp(ex)
                out.append(v_sum)
            return out

        vals_k, _, m_k = solve_tau_circle_fft_node(Xk, da, top_eval, J=J, d_ord=d_ord)
        min_mod = min(min_mod, m_k)
        wk = wts[k]
        for a in range(N2):
            acc[a] += wk * vals_k[a]
    return acc, min_mod


def solve_k2_tiebreak_circle_fft(X, Y, DX, DY, r0=0.14, M_cheb=16, d_ord=20):
    """Thm 4.3 unscaled float64 k=2 O~(2^{2s}) prototype solver (ZERO Mod-4 BFS) with Delta_floor retry.

    Note: retries here use simple unscaled GOE perturbations for the core float64 prototype;
    the full scale-flattened L_W-conjugated solver is implemented in theta_solver.upgrades.
    """
    if M_cheb % 2 != 0:
        M_cheb += 1
    s = len(Y)
    N2 = 1 << s
    _, _, lam1_base = coset_min_and_lam1_f(Y)
    mu_sq = min(math.sqrt(3.0) / 2.0, lam1_base)
    delta_floor = mu_sq / (1500.0 * (s + 2.0) * (2.0 * math.sqrt(2.0 * s) + 6.0) * (M_cheb ** 2) * (1 << (3 * s)))
    nodes = [r0 * math.cos((2 * k + 1) * math.pi / (2 * M_cheb)) for k in range(M_cheb)]
    bw = [((-1) ** k) * math.sin((2 * k + 1) * math.pi / (2 * M_cheb)) for k in range(M_cheb)]
    raw = [bw[k] / (-nodes[k]) for k in range(M_cheb)]
    denom = sum(raw)
    wts = [r / denom for r in raw]

    DX_cur, DY_cur = DX, DY
    old_prec_core = getcontext().prec
    try:
        trial = 0
        while True:
            if trial > 0:
                rng_fb = random.Random(20261220 + 97 * s + 13 * trial)
                sig_x = 1.0 / (4.0 * (2.0 * math.sqrt(2.0 * s) + 6.0))
                sig_y = 1.0 / (4.0 * (s + 2.0) * (2.0 * math.sqrt(2.0 * s) + 6.0))
                DX_cur = make_goe_matrix(s, rng_fb, sig_x)
                DY_cur = make_goe_matrix(s, rng_fb, sig_y)
            acc = [0j] * N2
            min_gap_all = float("inf")
            max_J_all = 0
            trial_ok = True
            for k, zk in enumerate(nodes):
                Xk = [[X[i][j] + zk * DX_cur[i][j] for j in range(s)] for i in range(s)]
                Yk = [[Y[i][j] + zk * DY_cur[i][j] for j in range(s)] for i in range(s)]
                D_min, v0_rep, _ = coset_min_and_lam1_f(Yk)
                vr = compute_voronoi_relevant_f(Yk)
                gap_k, _, evals_k = voronoi_gap_cert_f(Yk, D_min, v0_rep, vr)
                assert evals_k < 2 * (1 << (2 * s))
                if gap_k < delta_floor:
                    trial_ok = False
                    break
                min_gap_all = min(min_gap_all, gap_k)
                c_seed = 4.0 * s * math.log2(s + 2.0) + 16.0
                J_gap = max(4, math.ceil(math.log2(c_seed / gap_k)))
                max_J_all = max(max_J_all, J_gap)
                da = [0.25 * D_min[a] for a in range(N2)]
                getcontext().prec = max(50, old_prec_core)
                zk_d = Decimal(repr(zk))
                Xk_d = [
                    [Decimal(repr(X[i][j])) + zk_d * Decimal(repr(DX_cur[i][j])) for j in range(s)]
                    for i in range(s)
                ]
                qX_dec = []
                for a in range(N2):
                    v_int = v0_rep[a]
                    acc_d = Decimal(0)
                    for i in range(s):
                        vi = v_int[i]
                        if vi == 0:
                            continue
                        for j_i in range(s):
                            vj = v_int[j_i]
                            if vj != 0:
                                acc_d += Decimal(vi * vj) * Xk_d[i][j_i]
                    qX_dec.append(acc_d / Decimal(4))

                _top_cache = {}

                def top_eval_single(j_lvl, tau_c, _qXd=qX_dec, _cache=_top_cache):
                    cached = _cache.get(j_lvl)
                    if cached is not None:
                        return cached
                    sc_d = Decimal(1 << j_lvl)
                    out = [1.0 + 0j]
                    for a in range(1, N2):
                        ang = float((sc_d * _qXd[a]) % Decimal(2)) * math.pi
                        out.append(2.0 * cmath.exp(1j * ang))
                    _cache[j_lvl] = out
                    return out

                vals_k, _, _ = solve_tau_circle_fft_node(Xk, da, top_eval_single, J=J_gap, d_ord=d_ord)
                wk = wts[k]
                for a in range(N2):
                    acc[a] += wk * vals_k[a]
            if trial_ok:
                return acc, min_gap_all, max_J_all
            trial += 1
    finally:
        getcontext().prec = old_prec_core


def verify_core_benchmarks(seed=2026089, fast_witness=False):
    """Run the deterministic live core verification suite across Sec. 1, Sec. 2, and Sec. 3-4.

    When fast_witness=True, runs all algebraic/obstruction/Voronoi checks plus the
    representative high-skew and cascading-zero end-to-end benchmarks for sub-2s referee checks.
    """
    # 1. Thm 1.1(2)  exact algebraic tie-count recurrence on Z^4 (total ties = 3^4 = 81)
    D_Z4 = [bin(p).count("1") for p in range(16)]
    ties_Z4 = exact_tie_counts(D_Z4)
    assert sum(ties_Z4) == 81 and ties_Z4[15] == 16

    # 2. Obs 2.3(1-2) Siegel-corner phase flip theta_0(0, omega * I_24) < 0 & HKZ strip collapse
    sq3_2 = math.sqrt(3.0) / 2.0
    th_w = sum(
        math.exp(-math.pi * sq3_2 * n * n) * cmath.exp(0.5j * math.pi * n * n)
        for n in range(-12, 13)
    )
    th_w24 = th_w ** 24
    assert th_w24.real < -1.23 and abs(th_w24.imag) < 1e-12
    # Explicit s=12 HKZ-reduced upper-triangular R (R_ii = 1, R_ij = -1/2 for i < j): solve R^T u = e_0
    s_hkz = 12
    R_hkz = [[1.0 if i == j else (-0.5 if i < j else 0.0) for j in range(s_hkz)] for i in range(s_hkz)]
    u_hkz = [0.0] * s_hkz
    for k in range(s_hkz):
        rhs_k = 1.0 if k == 0 else 0.0
        u_hkz[k] = (rhs_k - sum(R_hkz[j][k] * u_hkz[j] for j in range(k))) / R_hkz[k][k]
    # Verify R^T u_hkz == e_0 directly
    for k in range(s_hkz):
        res_k = sum(R_hkz[j][k] * u_hkz[j] for j in range(k + 1)) - (1.0 if k == 0 else 0.0)
        assert abs(res_k) < 1e-12
    hkz_12 = sum(x * x for x in u_hkz)
    hkz_12_closed = 1.0 + 0.2 * ((9.0 / 4.0) ** (s_hkz - 1) - 1.0)
    assert abs(hkz_12 - hkz_12_closed) < 1e-11 * hkz_12_closed
    assert abs(2.0 / hkz_12 - 1.33572e-3) < 1e-6

    # 3. Obs 2.3(3) real-zero killer annihilated by Thm 4.1 Circle-Cauchy-FFT
    h0, delta, d_ord = 0.05, 1e-15, 14
    G_poly = [0j] * d_ord
    G_poly[0], G_poly[1], G_poly[2] = 1.0 + delta, -2.0 / h0, 1.0 / (h0 * h0)
    raw_val1 = ps_eval(ps_sqrt_raw(G_poly, d_ord, 1.0 + 0j), 1.0).real
    assert raw_val1 > 5.0  # raw ps_sqrt gives wrong sign (+5.508 vs exact -19.000)
    f_circ, r_s, _, _ = circle_cauchy_sqrt_extract(lambda h: (1.0 - h / h0) ** 2 + delta, 1.0 + 0j, d_ord)
    err_o86_2 = abs(ps_eval(f_circ, 1.0) - (-19.0))
    assert err_o86_2 < 1e-13

    # 4. Inward-shrinking vs outward extrapolation at d = 250
    d_test, N_test, eps_noise = 250, 512, 1e-15
    g_test = lambda h: (1.0 - 0.4 * h) / (2.0 - 0.5 * h)
    noise1 = [eps_noise * cmath.exp(1j * (1.73205 * q + 0.31415)) for q in range(N_test)]
    noise2 = [eps_noise * cmath.exp(1j * (2.23606 * q + 0.61803)) for q in range(N_test)]
    fft_out = fft_radix2([g_test(1.25 * cmath.exp(2j * math.pi * q / N_test)) + noise1[q] for q in range(N_test)])
    h_ext = 1.45 * cmath.exp(0.37j)
    acc_ext, rp = 0j, 1.0 + 0j
    for k in range(d_test):
        acc_ext += (fft_out[k] / N_test) * rp
        rp *= h_ext / 1.25
    err_outward = abs(acc_ext - g_test(h_ext))
    assert err_outward > 0.05

    fft_j = fft_radix2([g_test(1.50 * cmath.exp(2j * math.pi * q / N_test)) + noise1[q] for q in range(N_test)])
    modes_star = [fft_j[k] * ((1.45 / 1.50) ** k) if k < d_test else 0j for k in range(N_test)]
    vals_star = [v + noise2[q] for q, v in enumerate(fft_radix2(modes_star, inverse=True))]
    fft_star = fft_radix2(vals_star)
    modes_jm1 = [fft_star[k] * ((1.40 / 1.45) ** k) if k < d_test else 0j for k in range(N_test)]
    vals_jm1 = fft_radix2(modes_jm1, inverse=True)
    err_inward = max(abs(vals_jm1[q] - g_test(1.40 * cmath.exp(2j * math.pi * q / N_test))) for q in range(N_test))
    assert err_inward < 1e-14

    # 5. Thm 3.2(3) Frobenius rank-2 separation + Thm 4.2 Voronoi gap certification
    rng_frob = random.Random(seed + 1)
    frob_checked_pairs = 0
    frob_max_err = 0.0
    frob_min_ratio = float("inf")
    frob_ranks = (2, 3, 4) if fast_witness else (2, 3, 4, 5)
    for s in frob_ranks:
        for _, Y in make_test_lattices(s, rng_frob):
            D_m, v0_r, lam1 = coset_min_and_lam1_f(Y)
            L_f = cholesky_f(Y)
            found = fast_mod4_near_ties_f(Y, D_m, v0_r, lam1, 0.999)
            by_a = [[] for _ in range(1 << s)]
            for v, a_mask, _ in found.values():
                by_a[a_mask].append(tuple(0.5 * x for x in v))
            for a in range(1 << s):
                reps = []
                seen = set()
                for v in by_a[a]:
                    if tuple(-x for x in v) not in seen:
                        seen.add(v)
                        reps.append(v)
                us = [mat_mul_vec_T(L_f, v) for v in reps]
                da_val = 0.25 * D_m[a]
                for i1 in range(len(us)):
                    u1 = us[i1]
                    nu1 = sum(x * x for x in u1)
                    for i2 in range(i1 + 1, len(us)):
                        u2 = us[i2]
                        nu2 = sum(x * x for x in u2)
                        frob_sq = sum(
                            (u1[p] * u1[q] - u2[p] * u2[q]) ** 2
                            for p in range(s) for q in range(s)
                        )
                        n_minus = sum((u1[p] - u2[p]) ** 2 for p in range(s))
                        n_plus = sum((u1[p] + u2[p]) ** 2 for p in range(s))
                        rhs = 0.5 * n_minus * n_plus + 0.5 * (nu1 - nu2) ** 2
                        id_err = abs(frob_sq - rhs)
                        if id_err > frob_max_err:
                            frob_max_err = id_err
                        assert id_err < 1e-11 * max(1.0, frob_sq)
                        ratio_f = frob_sq / (lam1 * lam1)
                        assert ratio_f >= 0.5 - 1e-11
                        assert frob_sq >= lam1 * da_val - 1e-11
                        if ratio_f < frob_min_ratio:
                            frob_min_ratio = ratio_f
                        frob_checked_pairs += 1
    assert frob_checked_pairs > 0 and frob_max_err < 1e-13 and frob_min_ratio >= 0.5 - 1e-11

    rng = random.Random(seed + 2)
    vr_checked = 0
    for s in (2, 3, 4):
        for name, Y in make_test_lattices(s, rng):
            D_m, v0_r, lam1 = coset_min_and_lam1_f(Y)
            vr = compute_voronoi_relevant_f(Y)
            gb, _ = brute_second_shortest_gap_f(Y, D_m, v0_r, lam1)
            gv, _, ev = voronoi_gap_cert_f(Y, D_m, v0_r, vr)
            assert ev < 2 * (1 << (2 * s)) and abs(gb - gv) < 1e-10
            vr_checked += 1

    # 6. Thm 4.1 (k=3) & Thm 4.3 (k=2, ZERO Mod-4 BFS) end-to-end zero-oracle suite (9 benchmarks)
    rng4 = random.Random(seed + 4)
    cases = []
    for s in (2, 3, 4):
        A = [[rng4.gauss(0, 1) for _ in range(s)] for _ in range(s)]
        Y = [[sum(A[k][i] * A[k][j] for k in range(s)) / s + (0.95 if i == j else 0.0) for j in range(s)] for i in range(s)]
        X = [[0.0] * s for _ in range(s)]
        for i in range(s):
            for j in range(i, s):
                X[i][j] = X[j][i] = rng4.uniform(-0.5, 0.5)
        cases.append((f"Random dense F_{s}", X, Y))
    cases.append((
        "Obs 1.2(2) Omega_2 (s=4)",
        [[0.0, 0.5, 0.0, 0.0], [0.5, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.25], [0.0, 0.0, 0.25, 0.0]],
        [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)],
    ))
    cases.append((
        "Obs 2.3(1-2) Corner w*I_4",
        [[0.5 if i == j else 0.0 for j in range(4)] for i in range(4)],
        [[sq3_2 if i == j else 0.0 for j in range(4)] for i in range(4)],
    ))
    cases.append((
        "Ferromag K_3 (s=3)",
        [[0.0 if i == j else -0.5 for j in range(3)] for i in range(3)],
        [[1.0 if i == j else 0.0 for j in range(3)] for i in range(3)],
    ))
    for s in (3, 4):
        R = [[1.0 if i == j else (-0.5 if i < j else 0.0) for j in range(s)] for i in range(s)]
        Y_h = [[sum(R[k][i] * R[k][j] for k in range(s)) for j in range(s)] for i in range(s)]
        X_h = [[0.5 if (i == 0 and j == 0) else 0.0 for j in range(s)] for i in range(s)]
        cases.append((f"HKZ R^T R (s={s})", X_h, Y_h))
    cases.append((
        "Skewed diag(1,50,2500)",
        [[0.25, 0.5, -0.25], [0.5, -0.3, 0.4], [-0.25, 0.4, 0.15]],
        [[1.0, 0.0, 0.0], [0.0, 50.0, 0.0], [0.0, 0.0, 2500.0]],
    ))

    e2e = {}
    witness_labels = {"Random dense F_2", "Random dense F_3", "Skewed diag(1,50,2500)"}
    for label, X, Y in cases:
        s = len(Y)
        D_m, _, lam1_y = coset_min_and_lam1_f(Y)
        K_Y_val = (0.25 * max(D_m)) / lam1_y
        DX, _ = make_y_compat_goe(Y, rng4, max_norm=0.22)
        DY, _ = make_y_compat_goe(Y, rng4, max_norm=0.22 / max(1.0, K_Y_val))
        if fast_witness and label not in witness_labels:
            continue
        exact = brute_theta_exact_f(X, Y)
        est_k3, _ = solve_k3_circle_fft(X, Y, DX, r0=0.14, M_cheb=16)
        err_k3 = max(abs(est_k3[a] - exact[a]) for a in range(1 << s))
        est_k2, min_gap2, max_J2 = solve_k2_tiebreak_circle_fft(X, Y, DX, DY, r0=0.14, M_cheb=16)
        err_k2 = max(abs(est_k2[a] - exact[a]) for a in range(1 << s))
        assert err_k3 < 1e-11 and err_k2 < 1e-11
        e2e[label] = (err_k3, err_k2, min_gap2, max_J2, K_Y_val)

    # 7. Obs 6.3(2) diagonal perturbation no-go on 2*Omega_2
    rng5 = random.Random(seed + 5)
    Y_om = [[2.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
    X_om = [[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.5], [0.0, 0.0, 0.5, 0.0]]
    diag_vals = [rng5.uniform(-0.4, 0.4) for _ in range(4)]
    max_diag = 0.0
    for zeta in (-0.4, -0.17, 0.13, 0.37):
        for tau in (1.0, 2.0, 4.0):
            X_d = [[X_om[i][j] + (zeta * diag_vals[i] if i == j else 0.0) for j in range(4)] for i in range(4)]
            Y_d = [[tau * Y_om[i][j] for j in range(4)] for i in range(4)]
            max_diag = max(max_diag, abs(brute_theta_exact_f(X_d, Y_d, R2_pad=10.0)[15]))
    assert max_diag < 1e-14

    return {
        "ties_Z4_sum": sum(ties_Z4),
        "th_w24_real": th_w24.real,
        "hkz_12": hkz_12,
        "real_zero_raw_val": raw_val1,
        "real_zero_circ_err": err_o86_2,
        "err_outward": err_outward,
        "err_inward": err_inward,
        "vr_checked": vr_checked,
        "frob_checked_pairs": frob_checked_pairs,
        "frob_max_err": frob_max_err,
        "frob_min_ratio": frob_min_ratio,
        "e2e": e2e,
        "max_diag_nogo": max_diag,
    }


__all__ = [
    "brute_second_shortest_gap_f",
    "brute_theta_exact_f",
    "cholesky_f",
    "circle_cauchy_sqrt_extract",
    "compute_voronoi_relevant_f",
    "coset_min_and_lam1_f",
    "exact_cartan_level_Q",
    "exact_shell_log2_E",
    "fast_mod4_near_ties_f",
    "fft_radix2",
    "make_goe_matrix",
    "make_test_lattices",
    "make_y_compat_goe",
    "mat_mul_vec_T",
    "exact_tie_counts",
    "cartan_inner_bits",
    "ps_eval",
    "ps_sqrt_raw",
    "quad_form_f",
    "solve_k2_tiebreak_circle_fft",
    "solve_k3_circle_fft",
    "solve_tau_circle_fft_node",
    "voronoi_gap_cert_f",
    "verify_core_benchmarks",
]
