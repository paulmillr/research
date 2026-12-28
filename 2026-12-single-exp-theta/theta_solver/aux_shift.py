"""Algorithm A.2 (Theorem 3.4): M = 1 Quasi-Linear-B Six-Point Auxiliary-Shift Prototype.

Pure-Python small-s verification prototype illustrating the M = 1 (zero Omega-
perturbation, zero Chebyshev interpolation) six-point Riemann addition ladder
using a single W_unit-scaled auxiliary shift z_t = u_t + i w_t
(w_t = L_{W_unit}^T a_w, ||a_w||_2 <= mu / (16 (s + 4))):
  - Stage 0: LLL + quasi-periodicity reduction, W_unit, coset minimizers & VR gaps
    across the shifted auxiliary targets {t_1, 2 t_1, t' + t_1, t' + 2 t_1}.
  - Stage 1: Zero-oracle Circle-FFT sign-locking ONLY on the shifted auxiliary points
    m in {1, 2, 4, 5}, recovering g_{a,j}(0; h) purely algebraically by division by
    g_{a,j}(2 z_t; h) in O(2^s) space (ZERO square roots at z = 0 — handles 2^s exact
    ties and Omega_m cascading-zero matrices where g_{a,j}(0) == 0 identically!).
  - Stage 2: Single M = 1 high-precision Decimal pass initialized at level J + 1 with
    exact exponent-separated mantissa/exponent weights (zero exp() inside 2^{2s} loops),
    recovering g_{a,0}(z') = N_{a,0} / g_{a,0}(z' + 2 z_t) (and arbitrary b in {0,1}^s
    under the Mumford/FLINT convention theta_{a,b}(z, Omega) = theta_{a,0}(z + b/2, Omega)).
(Certified outward-rounded Arb ball arithmetic lives in c_solver/.)
"""

from __future__ import annotations

import cmath
from decimal import Decimal, getcontext, localcontext
from fractions import Fraction
import math
import random

from .core import fft_radix2, ps_eval, circle_cauchy_sqrt_extract
from .wunit import _lll_reduce_gram_d
from .shifted import (
    _mat_inv_frac,
    _mat_inv_dec,
    _quad_dec,
    _compute_vr_dec,
    _build_W_unit_dec,
    find_shifted_coset_mins_dec,
    brute_normalized_shifted_dec,
    _dec_mod2_pi_float,
    _cached_pi_decimal,
)


def _dec_cos_sin_pi(x_dec, pi_d):
    """Compute (cos(pi * x_dec), sin(pi * x_dec)) to full current Decimal precision."""
    # Reduce x_dec modulo 2 into [-1, 1]
    two = Decimal(2)
    q = (x_dec / two).to_integral_value()
    r = x_dec - two * q
    # Further reduce using symmetry into [-1/2, 1/2]
    sign_c = Decimal(1)
    sign_s = Decimal(1)
    if r > Decimal("0.5"):
        r = Decimal(1) - r
        sign_c = Decimal(-1)
    elif r < Decimal("-0.5"):
        r = Decimal(-1) - r
        sign_c = Decimal(-1)
    if r < 0:
        r = -r
        sign_s = Decimal(-1)
    th = pi_d * r
    th2 = th * th
    # Taylor series for cos(th) and sin(th) on th in [0, pi/2]
    prec = getcontext().prec
    tol = Decimal(1) / (Decimal(10) ** (prec + 4))
    c_acc = Decimal(1)
    c_term = Decimal(1)
    s_acc = th
    s_term = th
    k = 1
    while True:
        c_term = -c_term * th2 / Decimal((2 * k - 1) * (2 * k))
        s_term = -s_term * th2 / Decimal((2 * k) * (2 * k + 1))
        c_acc += c_term
        s_acc += s_term
        if abs(c_term) < tol and abs(s_term) < tol:
            break
        k += 1
    return sign_c * c_acc, sign_s * s_acc


def _dec_complex_mul(a, b):
    return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])


def _dec_complex_div(a, b):
    den = b[0] * b[0] + b[1] * b[1]
    return ((a[0] * b[0] + a[1] * b[1]) / den, (a[1] * b[0] - a[0] * b[1]) / den)


def _dec_complex_abs(a):
    return (a[0] * a[0] + a[1] * a[1]).sqrt()


def _dec_complex_sqrt_lock(G, hint):
    """Exact Decimal complex square root locked into the half-plane of `hint`."""
    re, im = G
    mag = (re * re + im * im).sqrt()
    if mag == 0:
        raise ValueError("Zero encountered during Stage-2 square-root lock")
    two = Decimal(2)
    if re >= 0:
        u = ((mag + re) / two).sqrt()
        v = im / (two * u) if u != 0 else Decimal(0)
    else:
        v_abs = ((mag - re) / two).sqrt()
        v = v_abs if im >= 0 else -v_abs
        u = im / (two * v) if v != 0 else Decimal(0)
    # Lock sign against hint (tuple of Decimal or float complex) and enforce >= 3/4 cosine guard
    if isinstance(hint, complex):
        hr, hi = Decimal(repr(hint.real)), Decimal(repr(hint.imag))
    else:
        hr, hi = hint
    h_abs = (hr * hr + hi * hi).sqrt()
    if h_abs == 0:
        raise ValueError("Zero hint encountered during Stage-2 square-root lock")
    dot = u * hr + v * hi
    if dot < 0:
        u, v = -u, -v
        dot = -dot
    w_abs = (u * u + v * v).sqrt()
    if dot * Decimal(4) < Decimal(3) * w_abs * h_abs:
        raise ValueError("Hint alignment cosine below 3/4 during Stage-2 square-root lock")
    return (u, v)


def _exp_sep_base(d_dec, pi_d, ln2_d):
    """Exact exponent-separated factorization of exp(-pi * d_dec) = 2^{-k} * m with m in (1/2, 1]."""
    x = pi_d * d_dec
    if x == 0:
        return 0, Decimal(1)
    k = int(x / ln2_d)
    r = x - Decimal(k) * ln2_d
    while r < 0:
        k -= 1
        r += ln2_d
    while r >= ln2_d:
        k += 1
        r -= ln2_d
    m = (-r).exp()
    return k, m


def _exp_sep_square(k, m, two_d):
    """Square (2^{-k} * m) -> (2^{-k2} * m2) keeping m2 in (1/2, 1]."""
    k2 = 2 * k
    m2 = m * m
    if m2 <= Decimal("0.5"):
        m2 *= two_d
        k2 += 1
    return k2, m2


def _exp_sep_weight_dec(k1, m1, k2, m2, k3, m3, k4, m4, two_d, max_shift_bits):
    """Evaluate 2^{-(k1+k2-k3-k4)} * (m1 * m2) / (m3 * m4) without overflow/underflow."""
    dk = (k1 + k2) - (k3 + k4)
    if dk > max_shift_bits:
        return Decimal(0)
    ratio = (m1 * m2) / (m3 * m4)
    if dk == 0:
        return ratio
    if dk > 0:
        return ratio / (two_d ** dk)
    return ratio * (two_d ** (-dk))


def _stage1_six_point_circle_fft(
    d_by_m,
    top_eval_by_m,
    active_ms,
    J_gap,
    d_ord=18,
    ratio=0.75,
    N_fft=64,
):
    """Zero-oracle Stage-1 sign-locking for Algorithm A.2 on shifted points m in active_ms.

    NEVER takes a square root of g_{a,j}(0; h): at every level j = J_top down to 0,
    recovers g_{a,j}(0; h) purely algebraically by pointwise division N_{a,j}(h) / g_{a,j}(2 z_t; h)
    using the certified non-vanishing shifted table m = 2 (2 z_t), using O(2^s) space.
    """
    N2 = len(d_by_m[0])
    J_init = J_gap + 2
    tau_0 = float(1 << J_init)
    J_den = max(1, J_init)
    r_out = [1.20 + 0.25 * j / J_den for j in range(J_init + 2)]
    d_G = min(N_fft // 2, max(24, d_ord + 6))
    unit_out = [cmath.exp(2j * math.pi * q / N_fft) for q in range(N_fft)]
    h_out_all = [[r_out[j] * u for u in unit_out] for j in range(J_init + 2)]
    inv_N = 1.0 / N_fft
    half_N = N_fft >> 1

    # Keep only O(2^s) fixed-point integer-scaled distance vectors (scaled by 2^(J_gap + 64)
    # so even subnormal lam1^2 = 10^-95 retains 64 bits below delta_min with zero float64
    # cancellation even at K_Y = 2.5e39, O(2^s) space, and fast on both CPython & PyPy).
    scale_exp = max(64, J_gap + 64)
    scale_d = Decimal(1 << scale_exp)
    d_i_by_m = {
        m: [int((val * scale_d).to_integral_value()) for val in d_by_m[m]]
        for m in ({0, 1, 2} | set(active_ms))
        if m in d_by_m
    }
    d0_i = d_i_by_m[0]
    d1_i = d_i_by_m[1]
    d2_i = d_i_by_m[2]

    def fast_circle_sqrt(G_circ, sign0, r_hi, r_lo):
        G_fft = fft_radix2(G_circ, inverse=False)
        inv_r_hi = 1.0 / r_hi
        G_poly = []
        rp = inv_N
        for k in range(d_G):
            G_poly.append(G_fft[k] * rp)
            rp *= inv_r_hi
        ray_pos = [r_hi * (k / 8.0) for k in range(1, 9)]
        ray_neg = [-r_hi * (k / 8.0) for k in range(1, 9)]
        for q_start, ray in ((0, ray_pos), (half_N, ray_neg)):
            cur = sign0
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
                return f_lo_out, val_at_1, r_hi, vals
        eval_G = lambda h, gp=G_poly: ps_eval(gp, h)
        r_cands = (
            r_hi,
            0.85 * r_hi + 0.15 * r_lo,
            0.70 * r_hi + 0.30 * r_lo,
            0.55 * r_hi + 0.45 * r_lo,
            0.40 * r_hi + 0.60 * r_lo,
            0.25 * r_hi + 0.75 * r_lo,
            r_lo,
        )
        f_poly, r_star, _, _ = circle_cauchy_sqrt_extract(
            eval_G, sign0, d_ord, r_cand_list=r_cands, N_fft=N_fft, neg_tol=1e-6
        )
        modes_lo = [0j] * N_fft
        modes_star = [0j] * N_fft
        rp_lo = float(N_fft)
        rp_star = float(N_fft)
        for k in range(d_ord):
            modes_lo[k] = f_poly[k] * rp_lo
            modes_star[k] = f_poly[k] * rp_star
            rp_lo *= r_lo
            rp_star *= r_star
        return (
            fft_radix2(modes_lo, inverse=True),
            ps_eval(f_poly, 1.0),
            r_star,
            fft_radix2(modes_star, inverse=True),
        )

    def _recover_g0_circ(g1_hi_circ, g2_star_info, j_lvl, t_cur, dt, r_hi, r_lo):
        """Algebraically recover g_{a,j}(0; h) on |h|=r_lo via per-coset certified circle r_*(a, 2).

        Computes holomorphic numerator N_{a,j}(h) on |h|=r_hi, inward-transfers N_{a,j} onto
        g_{a,j}(2 z_t; h)'s certified zero-avoiding circle |h|=r_*(a, 2) in [r_lo, r_hi],
        divides pointwise where |g_{a,j}(2 z_t; h)| is certified non-vanishing, and
        inward-transfers the holomorphic quotient g_{a,j}(0; h) to |h|=r_lo.
        """
        h_hi = [r_hi * u for u in unit_out]
        min_re_tau = t_cur - abs(dt) * r_hi
        shift_j = j_lvl - scale_exp
        g0_lo = []
        for a in range(N2):
            num_hi = [0j] * N_fft
            d0a_plus_d2a = d0_i[a] + d2_i[a]
            for c in range(N2):
                gap_i = ((d1_i[c] + d1_i[c ^ a]) << 1) - d0a_plus_d2a
                if gap_i <= 0:
                    gap_sc = 0.0
                else:
                    try:
                        gap_sc = math.ldexp(gap_i, shift_j)
                    except OverflowError:
                        continue
                if min_re_tau > 0.0 and math.pi * min_re_tau * gap_sc > 45.0:
                    continue
                g1c = g1_hi_circ[c]
                g1ca = g1_hi_circ[c ^ a]
                wb = -math.pi * gap_sc
                if abs(wb) < 1e-15:
                    for q in range(N_fft):
                        num_hi[q] += g1c[q] * g1ca[q]
                else:
                    e0 = math.exp(wb * t_cur)
                    w_dt = wb * dt
                    for q in range(N_fft):
                        num_hi[q] += (e0 * cmath.exp(w_dt * h_hi[q])) * g1c[q] * g1ca[q]
            r_star_a, den_star_a = g2_star_info[a]
            # Inward-transfer holomorphic numerator N_{a,j} from r_hi -> r_star_a
            if abs(r_star_a - r_hi) <= 1e-14 * r_hi:
                num_star = num_hi
            else:
                n_fft = fft_radix2(num_hi, inverse=False)
                ratio_ns = r_star_a / r_hi
                modes_ns = [0j] * N_fft
                rp = 1.0
                for k in range(d_ord):
                    modes_ns[k] = n_fft[k] * rp
                    rp *= ratio_ns
                num_star = fft_radix2(modes_ns, inverse=True)
            q_star = [0j] * N_fft
            for q in range(N_fft):
                if abs(den_star_a[q]) < 1e-12:
                    raise RuntimeError("Near-zero denominator g_{a,j}(2 z_t; h) on certified Stage-1 circle")
                q_star[q] = num_star[q] / den_star_a[q]
            # Inward-transfer holomorphic quotient g_{a,j}(0; h) from r_star_a -> r_lo
            if abs(r_star_a - r_lo) <= 1e-14 * r_star_a:
                g0_lo.append(q_star)
            else:
                q_fft = fft_radix2(q_star, inverse=False)
                ratio_ql = r_lo / r_star_a
                modes_ql = [0j] * N_fft
                rp = 1.0
                for k in range(d_ord):
                    modes_ql[k] = q_fft[k] * rp
                    rp *= ratio_ql
                g0_lo.append(fft_radix2(modes_ql, inverse=True))
        return g0_lo

    taus = [tau_0]
    while taus[-1] > 1.0 + 1e-12:
        taus.append(max(1.0, taus[-1] * ratio))

    hints = {m: [top_eval_by_m[m](j, tau_0) for j in range(J_init + 2)] for m in active_ms}
    for step_idx in range(len(taus) - 1):
        t_cur = taus[step_idx]
        t_nxt = taus[step_idx + 1]
        dt = t_nxt - t_cur
        j_top = min(J_init, max(1, math.ceil(J_init - math.log2(max(1.0, t_nxt))) + 1))

        nxt_hints = {m: [None] * (J_init + 2) for m in active_ms}
        for m in active_ms:
            for j in range(j_top, J_init + 2):
                nxt_hints[m][j] = top_eval_by_m[m](j, t_nxt)

        # Initialize levels j_top + 1 and j_top on their circles
        cur_m = {}
        for m in active_ms:
            v_top = top_eval_by_m[m](j_top, t_cur)
            cur_m[m] = [[v_top[a]] * N_fft for a in range(N2)]
        v1_hi = top_eval_by_m[1](j_top + 1, t_cur)
        g1_hi_init = [[v1_hi[a]] * N_fft for a in range(N2)]
        g2_top_star = [(r_out[j_top], cur_m[2][a]) for a in range(N2)]
        cur_0 = _recover_g0_circ(g1_hi_init, g2_top_star, j_top, t_cur, dt, r_out[j_top + 1], r_out[j_top])

        for j in range(j_top - 1, -1, -1):
            shift_next = (j + 1) - scale_exp
            r_hi, r_lo = r_out[j + 1], r_out[j]
            h_hi = h_out_all[j + 1]
            min_re_tau = t_cur - abs(dt) * r_hi
            nxt_m = {}
            g2_star_j = None
            for m in active_ms:
                nxt_circ_m = []
                nxt_h_m = []
                star_m = []
                dm_vec = d_i_by_m[m]
                for a in range(N2):
                    G_circ = [0j] * N_fft
                    dma = dm_vec[a]
                    for c in range(N2):
                        gap_i = dm_vec[c] + d0_i[c ^ a] - dma
                        if gap_i <= 0:
                            gap_sc = 0.0
                        else:
                            try:
                                gap_sc = math.ldexp(gap_i, shift_next)
                            except OverflowError:
                                continue
                        if min_re_tau > 0.0 and math.pi * min_re_tau * gap_sc > 45.0:
                            continue
                        cm = cur_m[m][c]
                        c0 = cur_0[c ^ a]
                        wb = -math.pi * gap_sc
                        if abs(wb) < 1e-15:
                            for q in range(N_fft):
                                G_circ[q] += cm[q] * c0[q]
                        else:
                            e0 = math.exp(wb * t_cur)
                            w_dt = wb * dt
                            for q in range(N_fft):
                                G_circ[q] += (e0 * cmath.exp(w_dt * h_hi[q])) * cm[q] * c0[q]
                    f_lo, f_1, r_st, f_st = fast_circle_sqrt(G_circ, hints[m][j][a], r_hi, r_lo)
                    nxt_circ_m.append(f_lo)
                    nxt_h_m.append(f_1)
                    if m == 2:
                        star_m.append((r_st, f_st))
                nxt_m[m] = nxt_circ_m
                nxt_hints[m][j] = nxt_h_m
                if m == 2:
                    g2_star_j = star_m
            if j > 0:
                cur_0 = _recover_g0_circ(cur_m[1], g2_star_j, j, t_cur, dt, r_hi, r_lo)
            cur_m = nxt_m
        hints = nxt_hints

    return {m: hints[m][: J_gap + 1] for m in active_ms}


def solve_aux_shift_m1_dec(
    X_in,
    Y_in,
    u_in=None,
    w_in=None,
    B_bits=128,
    b_char=None,
    seed=2026263,
    max_trials=8,
):
    """Execute Algorithm A.2 (Theorem 3.4, M = 1) pure-Python Decimal prototype.

    Evaluates normalized g_{a,b}(z, Omega) across all 2^s cosets a in {0,1}^s (and
    optional arbitrary characteristic b in {0,1}^s) with M = 1 (zero Omega-perturbation,
    zero Chebyshev interpolation) and exponent-separated Stage-2 weights.

    Returns (g_out_dec, diag_dict) where g_out_dec[a] = (re_dec, im_dec).
    """
    s = len(Y_in)
    if s < 1 or len(X_in) != s or any(len(row) != s for row in X_in) or any(len(row) != s for row in Y_in):
        raise ValueError(f"X_in and Y_in must be nonempty {s}x{s} square matrices")
    if not isinstance(B_bits, int) or isinstance(B_bits, bool) or B_bits < 1:
        raise ValueError(f"B_bits must be a positive integer, got {B_bits!r}")
    N2 = 1 << s
    if u_in is None:
        u_in = [0] * s
    if w_in is None:
        w_in = [0] * s
    if b_char is None:
        b_char = [0] * s
    if len(b_char) != s or any(b not in (0, 1) or isinstance(b, bool) for b in b_char):
        raise ValueError(f"b_char must be a length-{s} binary vector in {{0,1}}^{s}, got {b_char!r}")

    # Standard Mumford/FLINT convention: theta_{a,b}(z, Omega) = theta_{a,0}(z + b/2, Omega).
    X_f = [[Fraction(X_in[i][j]) for j in range(s)] for i in range(s)]
    Y_f = [[Fraction(Y_in[i][j]) for j in range(s)] for i in range(s)]
    for i in range(s):
        for j in range(i + 1, s):
            if X_f[i][j] != X_f[j][i]:
                raise ValueError(f"X_in must be symmetric: X[{i}][{j}]={X_f[i][j]} != X[{j}][{i}]={X_f[j][i]}")
            if Y_f[i][j] != Y_f[j][i]:
                raise ValueError(f"Y_in must be symmetric: Y[{i}][{j}]={Y_f[i][j]} != Y[{j}][{i}]={Y_f[j][i]}")
    # Exact rational LDL^T check that Y_in is strictly positive definite
    L_chk = [[Fraction(0)] * s for _ in range(s)]
    D_chk = [Fraction(0)] * s
    for i in range(s):
        piv = Y_f[i][i] - sum(L_chk[i][k] * L_chk[i][k] * D_chk[k] for k in range(i))
        if piv <= 0:
            raise ValueError(f"Y_in must be strictly positive definite (LDL^T pivot {i} = {piv} <= 0)")
        D_chk[i] = piv
        L_chk[i][i] = Fraction(1)
        for j in range(i + 1, s):
            L_chk[j][i] = (Y_f[j][i] - sum(L_chk[j][k] * L_chk[i][k] * D_chk[k] for k in range(i))) / piv
    u_f = [Fraction(u_in[i]) + Fraction(b_char[i], 2) for i in range(s)]
    w_f = [Fraction(w_in[i]) for i in range(s)]

    # Exact Stage-0 LLL reduction (precision scaled to input bit-length) + mod-2 X + quasi-periodicity
    max_y_digits = max(
        1,
        max(
            int(math.ceil((abs(fr.numerator).bit_length() + fr.denominator.bit_length()) * 0.30103))
            for row in Y_f
            for fr in row
        ),
    )
    lll_prec = max(90, 4 * max_y_digits + 20 * s + 64)
    with localcontext() as ctx:
        ctx.prec = lll_prec
        Y_d_init = [[Decimal(Y_f[i][j].numerator) / Decimal(Y_f[i][j].denominator) for j in range(s)] for i in range(s)]
        U_lll, _ = _lll_reduce_gram_d(Y_d_init)
    tmp_y = [[sum(Y_f[i][k] * U_lll[k][j] for k in range(s)) for j in range(s)] for i in range(s)]
    Y_red_f = [[sum(U_lll[k][i] * tmp_y[k][j] for k in range(s)) for j in range(s)] for i in range(s)]
    tmp_x = [[sum(X_f[i][k] * U_lll[k][j] for k in range(s)) for j in range(s)] for i in range(s)]
    X_red_f = [[sum(U_lll[k][i] * tmp_x[k][j] for k in range(s)) for j in range(s)] for i in range(s)]
    K_sym = [[0] * s for _ in range(s)]
    for i in range(s):
        k_ii = round(X_red_f[i][i] / 2)
        K_sym[i][i] = k_ii
        X_red_f[i][i] -= 2 * k_ii
        for j in range(i + 1, s):
            k_ij = round(X_red_f[i][j] / 2)
            K_sym[i][j] = K_sym[j][i] = k_ij
            X_red_f[i][j] -= 2 * k_ij
            X_red_f[j][i] -= 2 * k_ij

    u_work_f = [sum(U_lll[k][i] * u_f[k] for k in range(s)) for i in range(s)]
    w_work_f = [sum(U_lll[k][i] * w_f[k] for k in range(s)) for i in range(s)]
    red_to_orig = [0] * N2
    for a_red in range(N2):
        a_orig = 0
        for i in range(s):
            bi = sum(U_lll[i][j] * ((a_red >> j) & 1) for j in range(s)) & 1
            a_orig |= bi << i
        red_to_orig[a_red] = a_orig

    Y_inv_f = _mat_inv_frac(Y_red_f)
    t_orig_f = [-sum(Y_inv_f[i][j] * w_work_f[j] for j in range(s)) for i in range(s)]
    m_red = [round(t_orig_f[i]) for i in range(s)]
    w_red_f = [w_work_f[i] + sum(Y_red_f[i][j] * m_red[j] for j in range(s)) for i in range(s)]
    u_shift_f = [u_work_f[i] + sum(X_red_f[i][j] * m_red[j] for j in range(s)) for i in range(s)]
    k_red = [round(u_shift_f[i]) for i in range(s)]
    u_red_f = [u_shift_f[i] - k_red[i] for i in range(s)]
    t_z_f = [t_orig_f[i] - m_red[i] for i in range(s)]
    qp_phase_f = (
        sum(m_red[i] * X_red_f[i][j] * m_red[j] for i in range(s) for j in range(s))
        + 2 * sum(m_red[i] * u_work_f[i] for i in range(s))
    )

    is_unshifted_z = all(x == 0 for x in u_red_f) and all(x == 0 for x in t_z_f)
    active_ms = (1, 2) if is_unshifted_z else (1, 2, 4, 5)

    diag_pos = [Y_red_f[i][i] for i in range(s) if Y_red_f[i][i] > 0]
    d_hi, d_lo = max(diag_pos), min(diag_pos)
    dyn_digits = max(0, int(math.ceil((d_hi.numerator.bit_length() - d_hi.denominator.bit_length()
                                       - (d_lo.numerator.bit_length() - d_lo.denominator.bit_length())) * 0.30103)))
    hi_digits = max(0, int(math.ceil((d_hi.numerator.bit_length() - d_hi.denominator.bit_length()) * 0.30103)))
    # Working Decimal precision: target_dec + range-reduction hi_digits + dynamic-range + two-regime guard
    target_dec = int(math.ceil(B_bits * 0.30103))
    s_log_b = int(math.ceil(s * math.log2(s + 2.0) * math.log2(max(4.0, B_bits))))
    work_dec = max(
        60,
        target_dec + hi_digits + dyn_digits + 48 + 4 * s + int(math.ceil(s_log_b * 0.31)),
    )
    rng = random.Random(seed)

    with localcontext() as ctx:
        ctx.prec = work_dec
        pi_d = _cached_pi_decimal(work_dec + 16)
        ln2_d = Decimal(2).ln()
        two_d = Decimal(2)

        def _f2d(fr):
            return Decimal(fr.numerator) / Decimal(fr.denominator)

        X_d = [[_f2d(X_red_f[i][j]) for j in range(s)] for i in range(s)]
        Y_d = [[_f2d(Y_red_f[i][j]) for j in range(s)] for i in range(s)]
        Y_inv_d = _mat_inv_dec(Y_d)
        u_z_d = [_f2d(u_red_f[i]) for i in range(s)]
        t_z_d = [_f2d(t_z_f[i]) for i in range(s)]

        vr_Y = _compute_vr_dec(Y_d, box=3)
        L_W, _, _, _ = _build_W_unit_dec(Y_d, vr_Y)
        lam1_sq_f = min(float(_quad_dec(Y_d, [Decimal(x) for x in v])) for v in vr_Y)
        mu_f = math.sqrt(min(math.sqrt(3.0) / 2.0, lam1_sq_f))
        aw_cap = mu_f / (16.0 * (s + 4.0))

        # Exact unshifted coset distances d_a(Y; 0) and shifted d_a(Y; t')
        _, d_0_dec, _, d_z_dec, _, _ = find_shifted_coset_mins_dec(Y_d, t_z_d, vr_Y)

        for trial in range(1, max_trials + 1):
            # Draw random a_w uniformly in the l2 ball ||a_w||_2 <= mu / (16 (s + 4)) and u_t ~ Haar(T^s)
            raw_aw = [rng.gauss(0.0, 1.0) for _ in range(s)]
            nrm_aw = math.sqrt(sum(x * x for x in raw_aw)) or 1.0
            rad_aw = aw_cap * (rng.random() ** (1.0 / s))
            aw_digits = max(10, int(math.ceil(-math.log10(max(1e-300, aw_cap)))) + 10)
            a_w_d = [Decimal(f"{raw_aw[i] * rad_aw / nrm_aw:.{aw_digits}g}") for i in range(s)]
            u_t_d = [Decimal(str(round(rng.random() - 0.5, 10))) for _ in range(s)]

            w_t_d = [sum(L_W[k][i] * a_w_d[k] for k in range(s)) for i in range(s)]
            t_1_d = [-sum(Y_inv_d[i][j] * w_t_d[j] for j in range(s)) for i in range(s)]

            # Six target offsets: 0=0, 1=z_t, 2=2 z_t, 3=z', 4=z'+z_t, 5=z'+2 z_t
            t_by_m = {
                0: [Decimal(0)] * s,
                1: t_1_d,
                2: [two_d * t_1_d[i] for i in range(s)],
                3: t_z_d,
                4: [t_z_d[i] + t_1_d[i] for i in range(s)],
                5: [t_z_d[i] + two_d * t_1_d[i] for i in range(s)],
            }
            u_by_m = {
                0: [Decimal(0)] * s,
                1: u_t_d,
                2: [two_d * u_t_d[i] for i in range(s)],
                3: u_z_d,
                4: [u_z_d[i] + u_t_d[i] for i in range(s)],
                5: [u_z_d[i] + two_d * u_t_d[i] for i in range(s)],
            }

            d_by_m = {0: d_0_dec, 3: d_z_dec}
            v_by_m = {}
            gaps_m = {}
            for m in active_ms:
                _, _, v_m, d_m, _, g_m = find_shifted_coset_mins_dec(Y_d, t_by_m[m], vr_Y)
                v_by_m[m] = v_m
                d_by_m[m] = d_m
                gaps_m[m] = g_m

            delta_min_f = min(float(gaps_m[m]) for m in active_ms)
            mu_sq_f = mu_f * mu_f
            delta_thr = mu_sq_f / (8000.0 * math.sqrt(s) * (s + 4) * (1 << (3 * s)))
            if delta_min_f < delta_thr:
                continue
            delta_min = delta_min_f

            # B-independent J_gap = O(s) and Stage-2 top level J = J_gap + O(log B)
            # including two-regime precision amplification guard (high-regime s log s log B + low-regime J_gap guard)
            c_seed = 4.0 * s * math.log2(s + 2.0) + 16.0
            J_gap = max(2, math.ceil(math.log2(max(2.0, c_seed / delta_min))))
            stage2_guard = 32.0 + 4.0 * s + 2.0 * s * math.log2(s + 2.0) * math.log2(max(4.0, B_bits)) + 4.0 * J_gap * (s + 4.0)
            J_hi = max(J_gap, math.ceil(math.log2(max(2.0, 2.0 * (B_bits + stage2_guard) / delta_min))))
            # Ensure Decimal working precision includes J_hi + range-reduction hi_digits
            need_dec = target_dec + hi_digits + dyn_digits + int(math.ceil((stage2_guard + J_hi) * 0.32)) + 32
            if need_dec > ctx.prec:
                ctx.prec = need_dec
                pi_d = _cached_pi_decimal(need_dec + 16)
                ln2_d = Decimal(2).ln()
                X_d = [[_f2d(X_red_f[i][j]) for j in range(s)] for i in range(s)]
                Y_d = [[_f2d(Y_red_f[i][j]) for j in range(s)] for i in range(s)]
                Y_inv_d = _mat_inv_dec(Y_d)
                u_z_d = [_f2d(u_red_f[i]) for i in range(s)]
                t_z_d = [_f2d(t_z_f[i]) for i in range(s)]
                w_t_d = [sum(L_W[k][i] * a_w_d[k] for k in range(s)) for i in range(s)]
                t_1_d = [-sum(Y_inv_d[i][j] * w_t_d[j] for j in range(s)) for i in range(s)]
                t_by_m = {
                    0: [Decimal(0)] * s,
                    1: t_1_d,
                    2: [two_d * t_1_d[i] for i in range(s)],
                    3: t_z_d,
                    4: [t_z_d[i] + t_1_d[i] for i in range(s)],
                    5: [t_z_d[i] + two_d * t_1_d[i] for i in range(s)],
                }
                _, d_0_dec, _, d_z_dec, _, _ = find_shifted_coset_mins_dec(Y_d, t_z_d, vr_Y)
                d_by_m = {0: d_0_dec, 3: d_z_dec}
                for m in active_ms:
                    _, _, v_m, d_m, _, _ = find_shifted_coset_mins_dec(Y_d, t_by_m[m], vr_Y)
                    v_by_m[m] = v_m
                    d_by_m[m] = d_m
                work_dec = need_dec

            # Leading phases qX_m[a] = v_*(a; t_m)^T X v_*(a; t_m) + 2 v_*(a; t_m)^T u_m
            qX_by_m = {}
            for m in active_ms:
                um = u_by_m[m]
                vm = v_by_m[m]
                qX_by_m[m] = [
                    _quad_dec(X_d, vm[a]) + two_d * sum(vm[a][i] * um[i] for i in range(s))
                    for a in range(N2)
                ]

            def make_top_eval(m_id):
                qXm = qX_by_m[m_id]
                cache = {}
                def _ev(j_lvl, tau_c):
                    if j_lvl in cache:
                        return cache[j_lvl]
                    sc = Decimal(1 << j_lvl)
                    out_v = [cmath.exp(1j * _dec_mod2_pi_float(sc * qXm[a])) for a in range(N2)]
                    cache[j_lvl] = out_v
                    return out_v
                return _ev

            top_eval_by_m = {m: make_top_eval(m) for m in active_ms}

            # Stage 1: Zero-oracle 6-point auxiliary sign-locking (j = 0..J_gap)
            d_ord_s1 = min(48, max(18, 2 * J_gap))
            n_fft_s1 = 1 << max(6, int(math.ceil(math.log2(4 * d_ord_s1))))
            try:
                hints_s1 = _stage1_six_point_circle_fft(
                    d_by_m, top_eval_by_m, active_ms, J_gap=J_gap, d_ord=d_ord_s1, ratio=0.75, N_fft=n_fft_s1
                )
            except RuntimeError:
                continue

            # Stage 2: Single M = 1 exponent-separated Decimal pass initialized at level J_hi + 1
            # Precompute exponent-separated base weights exp(-pi * 2^j * d_a(Y; t_m)) for j = 0..J_hi+1
            all_ms = (0, 1, 2) if is_unshifted_z else (0, 1, 2, 3, 4, 5)
            k_lvl = {m: [None] * (J_hi + 2) for m in all_ms}
            m_lvl = {m: [None] * (J_hi + 2) for m in all_ms}
            for m in all_ms:
                k0_vec = []
                m0_vec = []
                for a in range(N2):
                    ka, ma = _exp_sep_base(d_by_m[m][a], pi_d, ln2_d)
                    k0_vec.append(ka)
                    m0_vec.append(ma)
                k_lvl[m][0] = k0_vec
                m_lvl[m][0] = m0_vec
                for j in range(1, J_hi + 2):
                    kp, mp = k_lvl[m][j - 1], m_lvl[m][j - 1]
                    kc, mc = [], []
                    for a in range(N2):
                        k2, m2 = _exp_sep_square(kp[a], mp[a], two_d)
                        kc.append(k2)
                        mc.append(m2)
                    k_lvl[m][j] = kc
                    m_lvl[m][j] = mc

            max_shift_bits = int(work_dec * 3.4) + 32

            def _lead_dec(m_id, j_lvl):
                sc = Decimal(1 << j_lvl)
                qXm = qX_by_m[m_id]
                return [_dec_cos_sin_pi(sc * qXm[a], pi_d) for a in range(N2)]

            def _recover_g0_dec(g1_hi, g2_cur, j_lvl):
                """Exact level-j algebraic recovery of g_{a,j}(0) = N_a / g_{a,j}(2 z_t)."""
                k1_hi, m1_hi = k_lvl[1][j_lvl + 1], m_lvl[1][j_lvl + 1]
                k0_cur, m0_cur = k_lvl[0][j_lvl], m_lvl[0][j_lvl]
                k2_cur, m2_cur = k_lvl[2][j_lvl], m_lvl[2][j_lvl]
                out_0 = []
                min_div_local = float("inf")
                for a in range(N2):
                    nr, ni = Decimal(0), Decimal(0)
                    for c in range(N2):
                        ca = c ^ a
                        w = _exp_sep_weight_dec(
                            k1_hi[c], m1_hi[c], k1_hi[ca], m1_hi[ca],
                            k0_cur[a], m0_cur[a], k2_cur[a], m2_cur[a],
                            two_d, max_shift_bits,
                        )
                        if w == 0:
                            continue
                        pr, pi_v = _dec_complex_mul(g1_hi[c], g1_hi[ca])
                        nr += w * pr
                        ni += w * pi_v
                    d_abs = float(_dec_complex_abs(g2_cur[a]))
                    if d_abs < min_div_local:
                        min_div_local = d_abs
                    if d_abs < 1e-12:
                        raise ValueError("Zero denominator g_{a,j}(2 z_t) in Stage 2")
                    out_0.append(_dec_complex_div((nr, ni), g2_cur[a]))
                return out_0, min_div_local

            # Initialize level J_hi + 1 and J_hi for m in active_ms (r18 F4 fix!)
            cur_m_dec = {m: _lead_dec(m, J_hi) for m in active_ms}
            g1_top_plus1 = _lead_dec(1, J_hi + 1)
            try:
                cur_0_dec, min_div = _recover_g0_dec(g1_top_plus1, cur_m_dec[2], J_hi)
            except ValueError:
                continue

            # Backward 6-point ladder j = J_hi - 1 down to 1 (and level 0 for target)
            s2_ok = True
            for j in range(J_hi - 1, 0, -1):
                nxt_m_dec = {}
                k0_hi, m0_hi = k_lvl[0][j + 1], m_lvl[0][j + 1]
                for m in active_ms:
                    km_hi, mm_hi = k_lvl[m][j + 1], m_lvl[m][j + 1]
                    km_cur, mm_cur = k_lvl[m][j], m_lvl[m][j]
                    lead_j = _lead_dec(m, j) if j > J_gap else None
                    out_m = []
                    for a in range(N2):
                        gr, gi = Decimal(0), Decimal(0)
                        for c in range(N2):
                            ca = c ^ a
                            # Doubling weight exp(-pi 2^j (2 d_c(t_m) + 2 d_{a^c}(0) - 2 d_a(t_m)))
                            # = [exp(-pi 2^{j+1} d_c(t_m)) exp(-pi 2^{j+1} d_{a^c}(0))] / [exp(-pi 2^j d_a(t_m))^2]
                            w = _exp_sep_weight_dec(
                                km_hi[c], mm_hi[c], k0_hi[ca], m0_hi[ca],
                                km_cur[a], mm_cur[a], km_cur[a], mm_cur[a],
                                two_d, max_shift_bits,
                            )
                            if w == 0:
                                continue
                            pr, pi_v = _dec_complex_mul(cur_m_dec[m][c], cur_0_dec[ca])
                            gr += w * pr
                            gi += w * pi_v
                        hint_a = hints_s1[m][j][a] if j <= J_gap else lead_j[a]
                        try:
                            out_m.append(_dec_complex_sqrt_lock((gr, gi), hint_a))
                        except ValueError:
                            s2_ok = False
                            break
                    if not s2_ok:
                        break
                    nxt_m_dec[m] = out_m
                if not s2_ok:
                    break
                try:
                    cur_0_dec, md_j = _recover_g0_dec(cur_m_dec[1], nxt_m_dec[2], j)
                    if md_j < min_div:
                        min_div = md_j
                except ValueError:
                    s2_ok = False
                    break
                cur_m_dec = nxt_m_dec

            if not s2_ok:
                continue

            # Step 5: Level-0 target recovery (for m_den = 2 if unshifted z=0, else m_den = 5)
            m_den = 2 if is_unshifted_z else 5
            m_num_left = 1 if is_unshifted_z else 4
            m_tgt = 0 if is_unshifted_z else 3

            # Compute g_{a,0}(x_{m_den}) via sign-locked doubling at j = 0
            k0_1, m0_1 = k_lvl[0][1], m_lvl[0][1]
            kden_1, mden_1 = k_lvl[m_den][1], m_lvl[m_den][1]
            kden_0, mden_0 = k_lvl[m_den][0], m_lvl[m_den][0]
            g_den_0 = []
            den0_ok = True
            for a in range(N2):
                gr, gi = Decimal(0), Decimal(0)
                for c in range(N2):
                    ca = c ^ a
                    w = _exp_sep_weight_dec(
                        kden_1[c], mden_1[c], k0_1[ca], m0_1[ca],
                        kden_0[a], mden_0[a], kden_0[a], mden_0[a],
                        two_d, max_shift_bits,
                    )
                    if w == 0:
                        continue
                    pr, pi_v = _dec_complex_mul(cur_m_dec[m_den][c], cur_0_dec[ca])
                    gr += w * pr
                    gi += w * pi_v
                try:
                    g_den_0.append(_dec_complex_sqrt_lock((gr, gi), hints_s1[m_den][0][a]))
                except ValueError:
                    den0_ok = False
                    break
            if not den0_ok:
                continue

            # Compute N_a = sum_c exp(-pi Gamma_{a,c}) g_{c,1}(x_{m_num_left}) g_{a^c,1}(z_t)
            # and divide by g_{a,0}(x_{m_den})
            kl_1, ml_1 = k_lvl[m_num_left][1], m_lvl[m_num_left][1]
            k1_1, m1_1 = k_lvl[1][1], m_lvl[1][1]
            ktgt_0, mtgt_0 = k_lvl[m_tgt][0], m_lvl[m_tgt][0]
            g_red_0 = []
            for a in range(N2):
                nr, ni = Decimal(0), Decimal(0)
                for c in range(N2):
                    ca = c ^ a
                    w = _exp_sep_weight_dec(
                        kl_1[c], ml_1[c], k1_1[ca], m1_1[ca],
                        ktgt_0[a], mtgt_0[a], kden_0[a], mden_0[a],
                        two_d, max_shift_bits,
                    )
                    if w == 0:
                        continue
                    pr, pi_v = _dec_complex_mul(cur_m_dec[m_num_left][c], cur_m_dec[1][ca])
                    nr += w * pr
                    ni += w * pi_v
                d_abs = float(_dec_complex_abs(g_den_0[a]))
                if d_abs < min_div:
                    min_div = d_abs
                g_red_0.append(_dec_complex_div((nr, ni), g_den_0[a]))

            # Undo Stage-0 quasi-periodicity, mod-2 X shift, LLL coset map, and b_char phase
            qp_rot = _dec_cos_sin_pi(_f2d(qp_phase_f), pi_d)
            mod2_phases = ((Decimal(1), Decimal(0)), (Decimal(0), Decimal(1)),
                           (Decimal(-1), Decimal(0)), (Decimal(0), Decimal(-1)))
            out_orig = [None] * N2
            for a_red in range(N2):
                parity_ak = sum(((a_red >> i) & 1) * k_red[i] for i in range(s)) & 1
                aKa = sum(((a_red >> i) & 1) * ((a_red >> j) & 1) * K_sym[i][j]
                          for i in range(s) for j in range(s))
                val = _dec_complex_mul(mod2_phases[aKa & 3], _dec_complex_mul(qp_rot, g_red_0[a_red]))
                if parity_ak:
                    val = (-val[0], -val[1])
                a_orig = red_to_orig[a_red]
                # Standard Mumford/FLINT convention: theta_{a,b}(z, Omega) = theta_{a,0}(z + b/2, Omega)
                out_orig[a_orig] = val

            return out_orig, {
                "trials": trial,
                "M_nodes": 1,
                "J_gap": J_gap,
                "J_hi": J_hi,
                "delta_min": delta_min,
                "min_div": min_div,
                "work_dec": work_dec,
            }

    raise RuntimeError("Algorithm A.2 auxiliary-shift trials exhausted")


def run_aux_shift_verification(seed=2026263, run_ladder=True):
    """Live Algorithm A.5 (Theorem 4.5, M = 1) witness suite & high-precision ladder (Seed 2026263)."""
    results = {}

    def _err_vs_brute(X, Y, u, w, g_est, b_char=None):
        s = len(Y)
        u_eff = [Fraction(u[i]) + (Fraction(b_char[i], 2) if b_char else Fraction(0)) for i in range(s)]
        with localcontext() as ctx:
            ctx.prec = 70
            Xd = [[Decimal(Fraction(X[i][j]).numerator) / Decimal(Fraction(X[i][j]).denominator) for j in range(s)] for i in range(s)]
            Yd = [[Decimal(Fraction(Y[i][j]).numerator) / Decimal(Fraction(Y[i][j]).denominator) for j in range(s)] for i in range(s)]
            ud = [Decimal(u_eff[i].numerator) / Decimal(u_eff[i].denominator) for i in range(s)]
            wd = [Decimal(Fraction(w[i]).numerator) / Decimal(Fraction(w[i]).denominator) for i in range(s)]
            ref = brute_normalized_shifted_dec(Xd, Yd, ud, wd)
        # Standard Mumford/FLINT convention: theta_{a,b}(z, Omega) = theta_{a,0}(z + b/2, Omega)
        mx = 0.0
        for a, rv in enumerate(ref):
            est_c = complex(float(g_est[a][0]), float(g_est[a][1]))
            err = abs(est_c - rv)
            if err > mx:
                mx = err
        return mx

    # 1. Arbitrary characteristic b = 1 at s = 1, Omega = i (regression for r17 F1!)
    g_b1, diag_b1 = solve_aux_shift_m1_dec([[0]], [[1]], [0], [0], B_bits=128, b_char=[1], seed=seed)
    err_b1 = _err_vs_brute([[0]], [[1]], [0], [0], g_b1, b_char=[1])
    assert err_b1 < 1e-14, f"Alg A.5 b=1 check failed: err={err_b1}"
    results["s1_b1"] = (err_b1, diag_b1)

    # 2. Dense F_2 shifted (s = 2)
    X2 = [[Fraction(1, 5), Fraction(-1, 7)], [Fraction(-1, 7), Fraction(3, 11)]]
    Y2 = [[Fraction(11, 8), Fraction(1, 5)], [Fraction(1, 5), Fraction(15, 8)]]
    u2 = [Fraction(2, 7), Fraction(-3, 11)]
    w2 = [Fraction(1, 6), Fraction(-2, 9)]
    g_f2, diag_f2 = solve_aux_shift_m1_dec(X2, Y2, u2, w2, B_bits=128, seed=seed)
    err_f2 = _err_vs_brute(X2, Y2, u2, w2, g_f2)
    assert err_f2 < 1e-14, f"Alg A.5 F_2 shifted failed: err={err_f2}"
    results["F2_shifted"] = (err_f2, diag_f2)

    # 3. Dense F_3 shifted (s = 3)
    X3 = [
        [Fraction(-1, 7), Fraction(1, 6), Fraction(1, 7)],
        [Fraction(1, 6), Fraction(1, 7), Fraction(1, 6)],
        [Fraction(1, 7), Fraction(1, 6), Fraction(-1, 7)],
    ]
    Y3 = [
        [Fraction(10, 8), Fraction(-1, 7), Fraction(1, 9)],
        [Fraction(-1, 7), Fraction(13, 8), Fraction(-1, 8)],
        [Fraction(1, 9), Fraction(-1, 8), Fraction(16, 8)],
    ]
    u3 = [Fraction(-1, 7), Fraction(0), Fraction(1, 7)]
    w3 = [Fraction(-1, 9), Fraction(1, 9), Fraction(3, 9)]
    g_f3, diag_f3 = solve_aux_shift_m1_dec(X3, Y3, u3, w3, B_bits=128, seed=seed)
    err_f3 = _err_vs_brute(X3, Y3, u3, w3, g_f3)
    assert err_f3 < 1e-14, f"Alg A.5 F_3 shifted failed: err={err_f3}"
    results["F3_shifted"] = (err_f3, diag_f3)

    # 4. Cascading-Zero Omega_2 (s = 4, exact 2^s ties + g_{a,1}(0) = g_{a,2}(0) = 0 identically!)
    X_o2 = [
        [Fraction(0), Fraction(1, 2), Fraction(0), Fraction(0)],
        [Fraction(1, 2), Fraction(0), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(0), Fraction(1, 4)],
        [Fraction(0), Fraction(0), Fraction(1, 4), Fraction(0)],
    ]
    Y_o2 = [[Fraction(1) if i == j else Fraction(0) for j in range(4)] for i in range(4)]
    g_o2, diag_o2 = solve_aux_shift_m1_dec(X_o2, Y_o2, None, None, B_bits=128, seed=seed)
    # Exact tensor product reference on Omega_2 (two independent 2D blocks)
    B1_X = [[Fraction(0), Fraction(1, 2)], [Fraction(1, 2), Fraction(0)]]
    B2_X = [[Fraction(0), Fraction(1, 4)], [Fraction(1, 4), Fraction(0)]]
    I2_d = [[Decimal(1), Decimal(0)], [Decimal(0), Decimal(1)]]
    with localcontext() as ctx:
        ctx.prec = 60
        ref1 = brute_normalized_shifted_dec([[Decimal(0), Decimal("0.5")], [Decimal("0.5"), Decimal(0)]], I2_d, [Decimal(0), Decimal(0)], [Decimal(0), Decimal(0)])
        ref2 = brute_normalized_shifted_dec([[Decimal(0), Decimal("0.25")], [Decimal("0.25"), Decimal(0)]], I2_d, [Decimal(0), Decimal(0)], [Decimal(0), Decimal(0)])
    err_o2 = 0.0
    for a in range(16):
        rv = ref1[a & 3] * ref2[(a >> 2) & 3]
        est_c = complex(float(g_o2[a][0]), float(g_o2[a][1]))
        err_o2 = max(err_o2, abs(est_c - rv))
    assert err_o2 < 1e-14, f"Alg A.5 Omega_2 failed: err={err_o2}"
    results["Omega2_s4"] = (err_o2, diag_o2)

    # 5. Ultra-Skew diag(1, 1e20, 1e40) (K_Y = 2.5e39, exact 1D tensor product!)
    X_us = [[Fraction(0)] * 3 for _ in range(3)]
    Y_us = [
        [Fraction(1), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(10 ** 20), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(10 ** 40)],
    ]
    g_us, diag_us = solve_aux_shift_m1_dec(X_us, Y_us, None, None, B_bits=128, seed=seed)
    with localcontext() as ctx:
        ctx.prec = 70
        ref1d = brute_normalized_shifted_dec([[Decimal(0)]], [[Decimal(1)]], [Decimal(0)], [Decimal(0)])
    err_us = 0.0
    for a in range(8):
        # For Y_ii >= 1e20, g_0 = 1 and g_1 = 2 to > 10^{-10^{19}}
        rv = ref1d[a & 1] * (2.0 if (a & 2) else 1.0) * (2.0 if (a & 4) else 1.0)
        est_c = complex(float(g_us[a][0]), float(g_us[a][1]))
        err_us = max(err_us, abs(est_c - rv))
    assert err_us < 1e-14, f"Alg A.5 Ultra-Skew failed: err={err_us}"
    results["UltraSkew_1e40"] = (err_us, diag_us)

    # 6. High-Precision M = 1 Ladder on dense F_2 (B = 200 -> 500 -> 1000 -> 2000 bits)
    ladder = {}
    if run_ladder:
        g_ref_hi, _ = solve_aux_shift_m1_dec(X2, Y2, u2, w2, B_bits=2400, seed=seed + 1)
        for B_cur in (200, 500, 1000, 2000):
            g_b, diag_b = solve_aux_shift_m1_dec(X2, Y2, u2, w2, B_bits=B_cur, seed=seed)
            with localcontext() as ctx:
                ctx.prec = int(math.ceil(B_cur * 0.30103)) + 80
                mx_d = Decimal(0)
                for a in range(4):
                    dr = g_b[a][0] - g_ref_hi[a][0]
                    di = g_b[a][1] - g_ref_hi[a][1]
                    ed = (dr * dr + di * di).sqrt()
                    if ed > mx_d:
                        mx_d = ed
                log2_err = float(mx_d.ln() / Decimal(2).ln()) if mx_d > 0 else -float(B_cur + 200)
            assert log2_err < -B_cur, f"Alg A.5 ladder B={B_cur} exceeded 2^-B: 2^{log2_err:.1f}"
            ladder[B_cur] = (log2_err, diag_b)
    results["ladder"] = ladder
    return results
