"""Shifted O~(2^s)-space complex theta solver, Decimal helpers, and Shared-Arc sign-locking (Sec. 4)."""
import cmath
from decimal import Decimal, getcontext
from fractions import Fraction
from itertools import product
import math
import random
import sys

from .core import (
    circle_cauchy_sqrt_extract,
    exact_shell_log2_E,
    fft_radix2,
    make_goe_matrix,
    ps_eval,
)
from .wunit import (
    _mod2_col_masks,
    _pi_decimal,
    build_scale_flattened_metric_d,
    coset_min_voronoi_d,
)

MU_SQ = math.sqrt(3.0) / 2.0


# ==============================================================================
# Shared Exact Decimal & Small-Rank Arithmetic Helpers
# ==============================================================================
_PI_CACHE = {}


def _cached_pi_decimal(prec: int) -> Decimal:
    v = _PI_CACHE.get(prec)
    if v is None:
        v = _pi_decimal(prec)
        _PI_CACHE[prec] = v
    return v


def _dec_cos_sin(theta: Decimal):
    pi_d = _cached_pi_decimal(getcontext().prec + 12)
    two_pi = 2 * pi_d
    k = (theta / two_pi).to_integral_value()
    x = theta - k * two_pi
    halves = 0
    while abs(x) > Decimal("0.05"):
        x /= 2
        halves += 1
    x2 = x * x
    c_val = Decimal(1)
    s_val = x
    tc = Decimal(1)
    ts = x
    eps = Decimal(10) ** (-(getcontext().prec - 5))
    n = 1
    while abs(tc) > eps or abs(ts) > eps:
        tc = -tc * x2 / Decimal((2 * n - 1) * (2 * n))
        ts = -ts * x2 / Decimal((2 * n) * (2 * n + 1))
        c_val += tc
        s_val += ts
        n += 1
    for _ in range(halves):
        c_val, s_val = c_val * c_val - s_val * s_val, 2 * c_val * s_val
    return c_val, s_val


def _dec_cexp(re_x: Decimal, im_x: Decimal):
    er = re_x.exp()
    cv, sv = _dec_cos_sin(im_x)
    return er * cv, er * sv


def _dec_cmul(a, b):
    return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])


def _dec_cadd(a, b):
    return (a[0] + b[0], a[1] + b[1])


def _dec_cabs(a):
    return (a[0] * a[0] + a[1] * a[1]).sqrt()


def _dec_csqrt_locked(G, hint, min_cos=0.75):
    """Exact high-precision complex square root locked to hint with A.4(iv) cosine >= min_cos check."""
    re_g, im_g = G
    r = (re_g * re_g + im_g * im_g).sqrt()
    if r == 0:
        if min_cos > 0:
            raise ValueError("Zero G encountered in sign-locked square root (invariant (iv) violated)")
        return (Decimal(0), Decimal(0))
    half = Decimal("0.5")
    if re_g >= 0:
        u = ((r + re_g) * half).sqrt()
        v = im_g / (2 * u) if u != 0 else Decimal(0)
    else:
        v_abs = ((r - re_g) * half).sqrt()
        v = v_abs if im_g >= 0 else -v_abs
        u = abs(im_g) / (2 * v_abs) if v_abs != 0 else Decimal(0)
    if isinstance(hint, complex):
        h_re, h_im = Decimal(str(hint.real)), Decimal(str(hint.imag))
    else:
        h_re, h_im = hint[0], hint[1]
    dot = u * h_re + v * h_im
    if dot < 0:
        u, v, dot = -u, -v, -dot
    if min_cos > 0:
        h_norm = (h_re * h_re + h_im * h_im).sqrt()
        w_norm = (u * u + v * v).sqrt()
        if h_norm == 0 or dot < Decimal(str(min_cos)) * w_norm * h_norm:
            raise ValueError(
                f"Sign-lock cosine check failed: dot={float(dot):.6g}, "
                f"threshold={min_cos}*{float(w_norm * h_norm):.6g}"
            )
    return (u, v)


def _quad_f(M, v):
    s = len(v)
    return sum(v[i] * M[i][j] * v[j] for i in range(s) for j in range(s))


def _quad_dec(M, v):
    s = len(v)
    tot = Decimal(0)
    for i in range(s):
        vi = v[i]
        if vi == 0:
            continue
        row = M[i]
        for j in range(s):
            vj = v[j]
            if vj != 0:
                tot += vi * row[j] * vj
    return tot


def _mat_inv_f(A):
    n = len(A)
    M = [row[:] + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(A)]
    for i in range(n):
        piv = max(range(i, n), key=lambda r: abs(M[r][i]))
        M[i], M[piv] = M[piv], M[i]
        d = M[i][i]
        M[i] = [x / d for x in M[i]]
        for r in range(n):
            if r != i:
                f = M[r][i]
                M[r] = [M[r][c] - f * M[i][c] for c in range(2 * n)]
    return [row[n:] for row in M]


def _check_spd_float(M):
    n = len(M)
    A = [row[:] for row in M]
    min_piv = float("inf")
    for i in range(n):
        p = A[i][i]
        if p <= 0.0:
            return False, p
        if p < min_piv:
            min_piv = p
        for j in range(i + 1, n):
            fac = A[j][i] / p
            for k in range(i + 1, n):
                A[j][k] -= fac * A[i][k]
    return True, min_piv


def _compute_vr_small(Y, box=3):
    """Exact VR(Y) via LLL + Cholesky sphere enumeration with exact rational leaf comparisons (zero box cutoff)."""
    old_p = getcontext().prec
    getcontext().prec = max(60, old_p)
    try:
        Y_d = [[Decimal(repr(float(x))) for x in row] for row in Y]
        _, _, _, vr, _, _ = coset_min_voronoi_d(Y_d)
        return vr
    finally:
        getcontext().prec = old_p


def _mat_inv_dec(A):
    n = len(A)
    M = [[Decimal(x) for x in row] + [Decimal(1 if i == j else 0) for j in range(n)] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        d = M[col][col]
        M[col] = [x / d for x in M[col]]
        for r in range(n):
            if r != col and M[r][col] != 0:
                f = M[r][col]
                M[r] = [M[r][c] - f * M[col][c] for c in range(2 * n)]
    return [row[n:] for row in M]


def _compute_vr_dec(Y_dec, box=3):
    """VR(Y) via LLL + approximate Cholesky sphere pruning with exact integer/Fraction leaf comparisons
    (zero tolerance, zero coordinate box cutoff)."""
    _, _, _, vr, _, _ = coset_min_voronoi_d(Y_dec)
    return vr


def _build_W_unit_dec(Y_dec, vr):
    """Build Thm 3.1 Unit-Capped Successive-Minima Metric W_unit = L_W^T L_W via auto-escalating
    exact-Fraction-sorted `build_scale_flattened_metric_d` (zero hardcoded 1e-50 Gram-Schmidt cutoff)."""
    _, lam_sq, mu_sq, _, _, L_W, W_unit = build_scale_flattened_metric_d(Y_dec, vr)
    old_p = getcontext().prec
    old_lim = sys.get_int_max_str_digits() if hasattr(sys, "get_int_max_str_digits") else None
    try:
        if old_lim is not None and old_lim > 0:
            sys.set_int_max_str_digits(0)
        # Ensure sqrt(lam_sq) and sqrt(mu_sq) are evaluated cleanly at precision matching L_W
        getcontext().prec = max(old_p, 80)
        lams = [lsq.sqrt() for lsq in lam_sq]
        mu = mu_sq.sqrt()
        return L_W, W_unit, lams, mu
    finally:
        getcontext().prec = old_p
        if old_lim is not None:
            sys.set_int_max_str_digits(old_lim)


def stage1_shifted_circle_fft(da_z_dec, da_0_dec, top_eval_z_fn, top_eval_0_fn, J, d_ord=18, ratio=0.80, N_fft=64, return_cert=False, lam1_sq_cert=None):
    """Small-s prototype Stage-1 Inward Circle-Cauchy-FFT for 0-table and shifted z-table
    without 2^{2s} gap tables (O(2^s)-capped weight cache; exact Decimal gap subtraction;
    asymptotic O~(2^s)-space MV13/Arb implementation lives in c_solver/).

    When return_cert=True, also returns online invariant (iii) diagnostics: min_circ_mod (min |G|),
    max_step_ratio, branch_closed, continuous polynomial-square residual max_poly_sq_err,
    and Blaschke-Harnack diagnostic max_bh_ratio using an INDEPENDENT analytic theta-series
    outer-circle majorant (`exact_shell_log2_E` on |h| = R_an_cert, not truncated G_poly alone).
    Note: global branch sign is anchored inductively at h = 0 from the caller-supplied top seed.
    """
    N2 = len(da_0_dec)
    s_cert = max(1, (N2 - 1).bit_length())
    if lam1_sq_cert is None:
        nz_da = [float(d) * 4.0 for d in da_0_dec[1:] if float(d) > 0.0]
        lam1_sq_cert = min(nz_da) if nz_da else 0.5
    tau_0 = float(1 << J)
    J_den = max(1, J)
    r_out = [1.25 + 0.25 * j / J_den for j in range(J + 1)]
    d_G = min(N_fft // 2, max(24, 2 * d_ord) if return_cert else 24)
    R_an_cert = (1.0 - 0.10) / max(1e-6, 1.0 - ratio)
    cert = (
        dict(
            min_circ_mod=float("inf"),
            max_step_ratio=0.0,
            branch_closed=True,
            max_poly_sq_err=0.0,
            max_eps_tail=0.0,
            max_bh_ratio=0.0,
        )
        if return_cert
        else None
    )
    ang_out = [2.0 * math.pi * q / N_fft for q in range(N_fft)]
    unit_out = [cmath.exp(1j * th) for th in ang_out]
    h_out_all = [[r_out[j] * u for u in unit_out] for j in range(J + 1)]
    inv_N = 1.0 / N_fft
    half_N = N_fft >> 1
    ray_fracs = [m / 8.0 for m in range(1, 9)]
    lvl_pre = []
    for j in range(J):
        r_hi, r_lo = r_out[j + 1], r_out[j]
        inv_r_hi = 1.0 / r_hi
        ratio_in = r_lo * inv_r_hi
        lvl_pre.append((
            r_hi, r_lo,
            [inv_N * (inv_r_hi ** k) for k in range(d_G)],
            [ratio_in ** k for k in range(d_ord)],
            [inv_N * (inv_r_hi ** k) for k in range(d_ord)],
            [r_hi * f for f in ray_fracs],
            [-r_hi * f for f in ray_fracs],
        ))

    def fast_circle_sqrt(G_circ, sign0, pre_j, log2_M_G_an_j=-1000.0):
        r_hi, r_lo, g_scales, lo_scales, one_scales, ray_pos, ray_neg = pre_j
        G_fft = fft_radix2(G_circ, inverse=False)
        G_poly = [G_fft[k] * g_scales[k] for k in range(d_G)]
        for q_start, ray in ((0, ray_pos), (half_N, ray_neg)):
            cur = sign0
            cr, ci = cur.real, cur.imag
            ac2 = cr * cr + ci * ci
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
                dr, di = rr - cr, ri - ci
                if dr * dr + di * di >= 0.2025 * (ac2 if ac2 >= ar2 else ar2):
                    ok = False
                    break
                cr, ci, ac2 = rr, ri, ar2
            if not ok:
                continue
            vals = [0j] * N_fft
            vals[q_start] = complex(cr, ci)
            prev_r, prev_i, prev_a2 = cr, ci, ac2
            ok_c = True
            for step in range(1, N_fft):
                q = (q_start + step) % N_fft
                r1 = cmath.sqrt(G_circ[q])
                rr, ri = r1.real, r1.imag
                ar2 = rr * rr + ri * ri
                if ar2 < 1e-22:
                    ok_c = False
                    break
                if rr * prev_r + ri * prev_i < 0.0:
                    rr, ri = -rr, -ri
                dr, di = rr - prev_r, ri - prev_i
                if dr * dr + di * di >= 0.2025 * (prev_a2 if prev_a2 >= ar2 else ar2):
                    ok_c = False
                    break
                vals[q] = complex(rr, ri)
                prev_r, prev_i, prev_a2 = rr, ri, ar2
            if ok_c:
                dr, di = prev_r - cr, prev_i - ci
                if dr * dr + di * di < 0.2025 * (ac2 if ac2 >= prev_a2 else prev_a2):
                    f_fft = fft_radix2(vals, inverse=False)
                    if abs(f_fft[0] * inv_N - sign0) >= 0.25 * abs(sign0):
                        continue
                    f_scale = max(1e-15, max(abs(z) for z in vals))
                    if max(abs(f_fft[k]) * inv_N for k in range(half_N, N_fft)) > 1e-5 * f_scale:
                        continue
                    val_at_1 = 0j
                    modes_lo = [0j] * N_fft
                    for k in range(d_ord):
                        fk = f_fft[k]
                        val_at_1 += fk * one_scales[k]
                        modes_lo[k] = fk * lo_scales[k]
                    f_lo_chk = fft_radix2(modes_lo, inverse=True)
                    g_modes_lo = [G_fft[k] * lo_scales[k] if k < d_ord else 0j for k in range(N_fft)]
                    g_lo_chk = fft_radix2(g_modes_lo, inverse=True)
                    g_lo_scale = max(1e-15, max(abs(z) for z in g_lo_chk))
                    if max(abs(f_lo_chk[q] * f_lo_chk[q] - g_lo_chk[q]) for q in range(N_fft)) > 1e-4 * g_lo_scale:
                        continue
                    if return_cert:
                        m_g = min(abs(z) for z in G_circ)
                        if m_g < cert["min_circ_mod"]:
                            cert["min_circ_mod"] = m_g
                        # Track max ray + circle + closure step ratio
                        cur_c = sign0
                        for hp in ray:
                            r1 = cmath.sqrt(ps_eval(G_poly, hp))
                            if r1.real * cur_c.real + r1.imag * cur_c.imag < 0.0:
                                r1 = -r1
                            rat = abs(r1 - cur_c) / max(abs(r1), abs(cur_c))
                            if rat > cert["max_step_ratio"]:
                                cert["max_step_ratio"] = rat
                            cur_c = r1
                        for step_c in range(N_fft):
                            q0 = (q_start + step_c) % N_fft
                            q1 = (q_start + step_c + 1) % N_fft
                            rat = abs(vals[q1] - vals[q0]) / max(abs(vals[q1]), abs(vals[q0]))
                            if rat > cert["max_step_ratio"]:
                                cert["max_step_ratio"] = rat
                        # Float64 numerical prototype diagnostic of the continuous polynomial-square &
                        # Blaschke-Harnack inequality on |h| <= r_lo (r_lo >= 1.25 > 1):
                        #   sup_{|h| <= r_lo} |p(h)^2 - G(h)| <= sum_k |e_k| r_lo^k + eps_tail, and
                        #   (eps_tot / M_tot) * (M_tot / m_0)^((r_lo + 1)/(r_lo - 1)) <= m_1 / 8
                        # using actual m_0 = |p(0) + g(0)|, m_1 = |g(1)|, and a Cauchy l1 series majorant
                        # M_G_maj = sum_k |G_k| r_lo^k + eps_tail for sup_{|h| <= r_lo} |G(h)|
                        # (theoretical zero-error certification evaluates this bound in ball arithmetic).
                        p_coeffs = [f_fft[k] * one_scales[k] for k in range(d_ord)]
                        p2_len = 2 * d_ord - 1
                        p2 = [0j] * p2_len
                        p_l1 = 0.0
                        pr_p = 1.0
                        for i_p in range(d_ord):
                            pi_v = p_coeffs[i_p]
                            p_l1 += abs(pi_v) * pr_p
                            pr_p *= r_lo
                            for j_p in range(d_ord):
                                p2[i_p + j_p] += pi_v * p_coeffs[j_p]
                        res_sup = 0.0
                        g_l1 = 0.0
                        pr = 1.0
                        for k_p in range(max(p2_len, d_G)):
                            v_p2 = p2[k_p] if k_p < p2_len else 0j
                            v_g = G_poly[k_p] if k_p < d_G else 0j
                            res_sup += abs(v_p2 - v_g) * pr
                            if k_p < d_G:
                                g_l1 += abs(v_g) * pr
                            pr *= r_lo
                        # Independent outer-circle analytic Cauchy majorant on |h| = R_an_cert in log2-space
                        # (no cap at 2^300!), combining Theorem 2.2 theta-series shell majorant log2_M_G_an_j
                        # with circle max, G_poly l1 majorant, Taylor tail (r_lo/R_an)^d_G, and DFT aliasing (r_hi/R_an)^N_fft.
                        M_G_circ = max(abs(z) for z in G_circ)
                        pr_out = 1.0
                        g_out_sum = 0.0
                        for k_p in range(d_G):
                            g_out_sum += abs(G_poly[k_p]) * pr_out
                            pr_out *= R_an_cert
                        log2_M_G_outer = max(
                            log2_M_G_an_j,
                            math.log2(max(1e-300, M_G_circ)),
                            math.log2(max(1e-300, g_out_sum)),
                        )
                        q_an = r_lo / R_an_cert
                        q_hi = r_hi / R_an_cert
                        log2_tail_tr = log2_M_G_outer + d_G * math.log2(q_an) - math.log2(max(1e-12, 1.0 - q_an))
                        log2_tail_al = log2_M_G_outer + N_fft * math.log2(q_hi) - math.log2(max(1e-12, 1.0 - q_hi))
                        eps_tr = (2.0 ** log2_tail_tr) if log2_tail_tr < 900.0 else float("inf")
                        eps_al = (2.0 ** log2_tail_al) if log2_tail_al < 900.0 else float("inf")
                        eps_tail = eps_tr + eps_al
                        M_an = math.sqrt(g_l1 + eps_tail)
                        M_tot = M_an + p_l1
                        eps_tot = res_sup + eps_tail
                        # Actual m_0 = |p(0) + g(0)| where g(0) is the sign-aligned root of G_poly[0]
                        g0_root = cmath.sqrt(G_poly[0])
                        if g0_root.real * sign0.real + g0_root.imag * sign0.imag < 0.0:
                            g0_root = -g0_root
                        m_0 = abs(p_coeffs[0] + g0_root)
                        g1_root = cmath.sqrt(ps_eval(G_poly, 1.0))
                        if g1_root.real * val_at_1.real + g1_root.imag * val_at_1.imag < 0.0:
                            g1_root = -g1_root
                        m_1 = abs(g1_root)
                        # Float64 W=4 prototype h=1 sign-lock Blaschke-Harnack diagnostic (exponent (r_lo+1)/(r_lo-1));
                        # full arbitrary-precision Alg. A.2/A.4 uses (r_*+r_out[j])/(r_*-r_out[j]) with O(J_seed^2) P_sign.
                        bh_exp = (r_lo + 1.0) / (r_lo - 1.0)
                        if m_0 > 0.0 and m_1 > 0.0 and M_tot > 0.0:
                            ratio_m = max(1.0, M_tot / m_0)
                            bh_err = (eps_tot / M_tot) * (ratio_m ** bh_exp)
                            bh_ratio = bh_err / (m_1 / 8.0)
                        else:
                            bh_ratio = float("inf")
                        if res_sup > cert["max_poly_sq_err"]:
                            cert["max_poly_sq_err"] = res_sup
                        if eps_tail > cert["max_eps_tail"]:
                            cert["max_eps_tail"] = eps_tail
                        if bh_ratio > cert["max_bh_ratio"]:
                            cert["max_bh_ratio"] = bh_ratio
                        # Genuinely evaluate branch_closed from circle modulus, step ratio, residual, BH bound,
                        # and half-plane alignment at h = 1 (never vacuously hardcoded True).
                        cos_h1 = (
                            (val_at_1.real * g1_root.real + val_at_1.imag * g1_root.imag) / (abs(val_at_1) * m_1)
                            if (abs(val_at_1) > 0.0 and m_1 > 0.0)
                            else -1.0
                        )
                        if (
                            m_g < 1e-22
                            or cert["max_step_ratio"] >= 0.45
                            or res_sup > 1e-6
                            or bh_ratio > 1.0
                            or cos_h1 < 0.75
                        ):
                            cert["branch_closed"] = False
                    return fft_radix2(modes_lo, inverse=True), val_at_1
        eval_G = lambda h, gp=G_poly: ps_eval(gp, h)
        r_cands = (r_hi, 0.5 * (r_lo + r_hi), r_lo + 0.75 * (r_hi - r_lo), r_lo + 0.25 * (r_hi - r_lo), r_lo)
        try:
            coeffs, r_fb, _, min_m_fb = circle_cauchy_sqrt_extract(
                eval_G, sign0, d_ord, r_cand_list=r_cands, N_fft=N_fft, neg_tol=1e-6
            )
        except (ValueError, RuntimeError):
            if return_cert:
                cert["branch_closed"] = False
                cert["min_circ_mod"] = 0.0
                cert["max_step_ratio"] = max(cert["max_step_ratio"], 1.0)
                cert["max_poly_sq_err"] = float("inf")
                cert["max_bh_ratio"] = float("inf")
                return [0j] * N_fft, 0j
            raise
        val_at_1 = sum(coeffs)
        if return_cert:
            min_g_fb = min_m_fb * min_m_fb  # circle_cauchy_sqrt_extract returns min |sqrt(G)|; square for min |G|
            if min_g_fb < cert["min_circ_mod"]:
                cert["min_circ_mod"] = min_g_fb
            p2_len = 2 * d_ord - 1
            p2 = [0j] * p2_len
            p_l1 = 0.0
            pr_p = 1.0
            for i_p in range(d_ord):
                pi_v = coeffs[i_p]
                p_l1 += abs(pi_v) * pr_p
                pr_p *= r_lo
                for j_p in range(d_ord):
                    p2[i_p + j_p] += pi_v * coeffs[j_p]
            res_sup = 0.0
            g_l1 = 0.0
            pr = 1.0
            for k_p in range(max(p2_len, d_G)):
                v_p2 = p2[k_p] if k_p < p2_len else 0j
                v_g = G_poly[k_p] if k_p < d_G else 0j
                res_sup += abs(v_p2 - v_g) * pr
                if k_p < d_G:
                    g_l1 += abs(v_g) * pr
                pr *= r_lo
            M_G_circ_fb = max(abs(z) for z in G_circ)
            g_out_fb = sum(abs(G_poly[k_p]) * (R_an_cert ** k_p) for k_p in range(d_G))
            log2_M_G_outer = max(
                log2_M_G_an_j,
                math.log2(max(1e-300, M_G_circ_fb)),
                math.log2(max(1e-300, g_out_fb)),
            )
            q_an = r_lo / R_an_cert
            q_hi = r_hi / R_an_cert
            log2_tail_tr = log2_M_G_outer + d_G * math.log2(q_an) - math.log2(max(1e-12, 1.0 - q_an))
            log2_tail_al = log2_M_G_outer + N_fft * math.log2(q_hi) - math.log2(max(1e-12, 1.0 - q_hi))
            eps_tr = (2.0 ** log2_tail_tr) if log2_tail_tr < 900.0 else float("inf")
            eps_al = (2.0 ** log2_tail_al) if log2_tail_al < 900.0 else float("inf")
            eps_tail = eps_tr + eps_al
            M_tot = math.sqrt(g_l1 + eps_tail) + p_l1
            eps_tot = res_sup + eps_tail
            g0_root = cmath.sqrt(G_poly[0])
            if g0_root.real * sign0.real + g0_root.imag * sign0.imag < 0.0:
                g0_root = -g0_root
            m_0 = abs(coeffs[0] + g0_root)
            g1_root = cmath.sqrt(ps_eval(G_poly, 1.0))
            if g1_root.real * val_at_1.real + g1_root.imag * val_at_1.imag < 0.0:
                g1_root = -g1_root
            m_1 = abs(g1_root)
            # Float64 W=4 prototype h=1 sign-lock Blaschke-Harnack diagnostic (exponent (r_lo+1)/(r_lo-1)).
            bh_exp = (r_lo + 1.0) / (r_lo - 1.0)
            bh_ratio = ((eps_tot / M_tot) * (max(1.0, M_tot / m_0) ** bh_exp)) / (m_1 / 8.0) if (m_0 > 0.0 and m_1 > 0.0 and M_tot > 0.0) else float("inf")
            cert["max_poly_sq_err"] = max(cert["max_poly_sq_err"], res_sup)
            cert["max_eps_tail"] = max(cert["max_eps_tail"], eps_tail)
            cert["max_bh_ratio"] = max(cert["max_bh_ratio"], bh_ratio)
            cos_h1 = (
                (val_at_1.real * g1_root.real + val_at_1.imag * g1_root.imag) / (abs(val_at_1) * m_1)
                if (abs(val_at_1) > 0.0 and m_1 > 0.0)
                else -1.0
            )
            if min_m_fb < 1e-22 or res_sup > 1e-6 or bh_ratio > 1.0 or cos_h1 < 0.75:
                cert["branch_closed"] = False
        modes_lo = [0j] * N_fft
        p_r = 1.0
        for k in range(d_ord):
            modes_lo[k] = coeffs[k] * p_r * N_fft
            p_r *= r_lo
        return fft_radix2(modes_lo, inverse=True), val_at_1

    taus = [tau_0]
    t = tau_0
    while t > 1.0 + 1e-12:
        t = max(1.0, t * ratio)
        taus.append(t)

    hints_0 = [top_eval_0_fn(j, tau_0) for j in range(J + 1)]
    hints_z = [top_eval_z_fn(j, tau_0) for j in range(J + 1)] if top_eval_z_fn is not None else None
    neg_pi = -math.pi

    for step_idx in range(len(taus) - 1):
        t_cur, t_nxt = taus[step_idx], taus[step_idx + 1]
        dt = t_nxt - t_cur
        j_top = min(J, max(0, math.ceil(J - math.log2(max(1.0, t_nxt))) + 1))

        nxt_hints_0 = [None] * (J + 1)
        for j in range(j_top, J + 1):
            nxt_hints_0[j] = top_eval_0_fn(j, t_nxt)
        h_top = h_out_all[j_top]
        cols_top_0 = [top_eval_0_fn(j_top, t_cur + dt * h_top[q]) for q in range(N_fft)]
        cur_circ_0 = [[cols_top_0[q][a] for q in range(N_fft)] for a in range(N2)]

        if hints_z is not None:
            nxt_hints_z = [None] * (J + 1)
            for j in range(j_top, J + 1):
                nxt_hints_z[j] = top_eval_z_fn(j, t_nxt)
            cols_top_z = [top_eval_z_fn(j_top, t_cur + dt * h_top[q]) for q in range(N_fft)]
            cur_circ_z = [[cols_top_z[q][a] for q in range(N_fft)] for a in range(N2)]
        else:
            nxt_hints_z, cur_circ_z = None, None

        for j in range(j_top - 1, -1, -1):
            sc_next = float(1 << (j + 1))
            pre_j = lvl_pre[j]
            h_hi = h_out_all[j + 1]
            r_hi = r_out[j + 1]
            min_re_tau = t_cur - abs(dt) * r_hi
            neg_pi_sc = neg_pi * sc_next
            if return_cert:
                an_log2 = exact_shell_log2_E(s_cert, 0.10 * float(1 << j) * t_cur * lam1_sq_cert)
                log2_M_G_an_j = 2.0 * an_log2
            else:
                log2_M_G_an_j = -1000.0

            w_cache_0 = {}
            nxt_circ_0, nxt_h_0 = [], []
            for a in range(N2):
                G_circ = [0j] * N_fft
                da_0a = da_0_dec[a]
                for c in range(N2):
                    ca = c ^ a
                    gap = float(da_0_dec[c] + da_0_dec[ca] - da_0a)
                    if min_re_tau > 0.0 and math.pi * sc_next * min_re_tau * gap > 45.0:
                        continue
                    cc, cca = cur_circ_0[c], cur_circ_0[ca]
                    w_base = neg_pi_sc * gap
                    if abs(w_base) < 1e-15:
                        for q in range(N_fft):
                            G_circ[q] += cc[q] * cca[q]
                    else:
                        w_vec = w_cache_0.get(gap)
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
                            if len(w_cache_0) < N2:
                                w_cache_0[gap] = w_vec
                        for q in range(N_fft):
                            G_circ[q] += w_vec[q] * cc[q] * cca[q]
                f_lo, f_1 = fast_circle_sqrt(G_circ, hints_0[j][a], pre_j, log2_M_G_an_j)
                nxt_circ_0.append(f_lo)
                nxt_h_0.append(f_1)

            if hints_z is not None:
                w_cache_z = {}
                nxt_circ_z, nxt_h_z = [], []
                for a in range(N2):
                    G_circ = [0j] * N_fft
                    da_za = da_z_dec[a]
                    for c in range(N2):
                        ca = c ^ a
                        gap = float(da_z_dec[ca] + da_0_dec[c] - da_za)
                        if min_re_tau > 0.0 and math.pi * sc_next * min_re_tau * gap > 45.0:
                            continue
                        cz, c0 = cur_circ_z[ca], cur_circ_0[c]
                        w_base = neg_pi_sc * gap
                        if abs(w_base) < 1e-15:
                            for q in range(N_fft):
                                G_circ[q] += cz[q] * c0[q]
                        else:
                            w_vec = w_cache_z.get(gap)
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
                                if len(w_cache_z) < N2:
                                    w_cache_z[gap] = w_vec
                            for q in range(N_fft):
                                G_circ[q] += w_vec[q] * cz[q] * c0[q]
                    f_lo, f_1 = fast_circle_sqrt(G_circ, hints_z[j][a], pre_j, log2_M_G_an_j)
                    nxt_circ_z.append(f_lo)
                    nxt_h_z.append(f_1)
                cur_circ_z = nxt_circ_z
                nxt_hints_z[j] = nxt_h_z

            cur_circ_0 = nxt_circ_0
            nxt_hints_0[j] = nxt_h_0

        hints_0 = nxt_hints_0
        if hints_z is not None:
            hints_z = nxt_hints_z

    if return_cert:
        return hints_z, hints_0, cert
    return hints_z, hints_0


def _inv_unimodular_int(U):
    """Exact Fraction Gauss-Jordan inverse of a unimodular integer matrix U in GL_s(Z)."""
    s = len(U)
    M = [[Fraction(U[i][j]) for j in range(s)] + [Fraction(1 if i == j else 0) for j in range(s)] for i in range(s)]
    for col in range(s):
        piv = next(r for r in range(col, s) if M[r][col] != 0)
        M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        M[col] = [x / pv for x in M[col]]
        for r in range(s):
            if r != col and M[r][col] != 0:
                fac = M[r][col]
                M[r] = [M[r][c] - fac * M[col][c] for c in range(2 * s)]
    out = []
    for i in range(s):
        row = []
        for j in range(s):
            val = M[i][s + j]
            assert val.denominator == 1, f"Non-unimodular inverse entry {val}"
            row.append(val.numerator)
        out.append(row)
    return out


def _barycentric_weights_at_zero_dec(rnodes_dec):
    """Exact Decimal barycentric weights at zeta = 0 for small-s prototype runs (O(M^2) helper;
    O~(M M(P_hi + M)) product-tree + fast multipoint evaluation runs in c_solver/src/params.c)."""
    M = len(rnodes_dec)
    w_raw = []
    for k in range(M):
        rk = rnodes_dec[k]
        denom = -rk
        for j in range(M):
            if j != k:
                denom *= (rk - rnodes_dec[j])
        w_raw.append(Decimal(1) / denom)
    w_sum = sum(w_raw)
    return [w / w_sum for w in w_raw]


def find_shifted_coset_mins_dec(Ym_dec, tm_dec, vr_m):
    """Unshifted & shifted coset minimizers via LLL + auto-escalating Cholesky sphere pruning
    with exact Fraction unimodular inversion, exact Fraction leaf comparisons, and exact Fraction
    gap subtractions (zero coordinate box cutoff; exact even at low ambient Decimal precision)."""
    s = len(Ym_dec)
    N2 = 1 << s
    old_prec = getcontext().prec
    old_lim = sys.get_int_max_str_digits() if hasattr(sys, "get_int_max_str_digits") else None
    try:
        if old_lim is not None and old_lim > 0:
            sys.set_int_max_str_digits(0)
        Y_frac = [[Fraction(x) for x in row] for row in Ym_dec]
        t_frac = [Fraction(x) for x in tm_dec]

        def _quad_frac(v_f):
            tot = Fraction(0)
            for ii in range(s):
                vi = v_f[ii]
                if vi:
                    row = Y_frac[ii]
                    for jj in range(s):
                        vj = v_f[jj]
                        if vj:
                            tot += vi * vj * row[jj]
            return tot

        # Determine required Decimal precision from Y and t dynamic range & exact Fraction denominators
        diag_nz = [abs(Ym_dec[i][i]) for i in range(s) if Ym_dec[i][i] != 0]
        exp_span = (max(d.adjusted() for d in diag_nz) - min(d.adjusted() for d in diag_nz)) if diag_nz else 0
        den_lcm = 1
        max_num = 1
        for i in range(s):
            tf = t_frac[i]
            den_lcm = math.lcm(den_lcm, tf.denominator)
            max_num = max(max_num, abs(tf.numerator))
            for j in range(s):
                yf = Y_frac[i][j]
                den_lcm = math.lcm(den_lcm, yf.denominator)
                max_num = max(max_num, abs(yf.numerator))
        den_digits = int(den_lcm.bit_length() * 0.30103) + 2
        num_digits = int(max_num.bit_length() * 0.30103) + 2
        need_prec = max(old_prec, 60, exp_span + 60, 2 * den_digits + 40, 2 * num_digits + 40)
        getcontext().prec = need_prec

        D_min_0, v0_rep_0, _, _, U_lll, R_ch = coset_min_voronoi_d(Ym_dec)
        v0_0_frac = [[Fraction(x, 2) for x in v0_rep_0[a]] for a in range(N2)]
        d_0_frac = [_quad_frac(v0_0_frac[a]) for a in range(N2)]
        v0_0 = [[Decimal(x) / Decimal(2) for x in v0_rep_0[a]] for a in range(N2)]
        d_0 = [Decimal(f.numerator) / Decimal(f.denominator) for f in d_0_frac]

        U_inv_int = _inv_unimodular_int(U_lll)
        # Re-check Cholesky precision margin against need_prec (R_ch may have been computed at higher prec inside coset_min_voronoi_d)
        r00_sq = R_ch[0][0] * R_ch[0][0]
        rel_prune = Decimal(10) ** (-max(12, min(need_prec - 12, 48)))
        D0_loc = Decimal(0)
        DHALF_loc = Decimal("0.5")
        HALF_F = Fraction(1, 2)

        v0_z = [None] * N2
        v0_z_frac = [None] * N2
        d_z_frac = [Fraction(0)] * N2
        d_z = [Decimal(0)] * N2
        for a in range(N2):
            a_half_f = [HALF_F if ((a >> i) & 1) else Fraction(0) for i in range(s)]
            a_half_d = [DHALF_loc if ((a >> i) & 1) else D0_loc for i in range(s)]
            target_f = [t_frac[i] - a_half_f[i] for i in range(s)]
            c_red_f = [sum(U_inv_int[i][j] * target_f[j] for j in range(s)) for i in range(s)]
            c_red = [Decimal(cf.numerator) / Decimal(cf.denominator) for cf in c_red_f]

            # Backward Babai nearest-plane initial bound in LLL basis
            y_bab = [0] * s
            for i in range(s - 1, -1, -1):
                sh = sum(R_ch[i][j] * (Decimal(y_bab[j]) - c_red[j]) for j in range(i + 1, s))
                cen = c_red[i] - sh / R_ch[i][i]
                y_bab[i] = int((cen + DHALF_loc).to_integral_value(rounding="ROUND_FLOOR"))
            n_bab = [sum(U_lll[r][c] * y_bab[c] for c in range(s)) for r in range(s)]
            v_bab_f = [Fraction(n_bab[i]) + a_half_f[i] for i in range(s)]
            best_qf = [_quad_frac([v_bab_f[i] - t_frac[i] for i in range(s)])]
            best_qd = [Decimal(best_qf[0].numerator) / Decimal(best_qf[0].denominator)]
            best_vf = [v_bab_f]
            cur_y = [0] * s

            def rec_sh(i, acc):
                if i < 0:
                    n_orig = [sum(U_lll[r][c] * cur_y[c] for c in range(s)) for r in range(s)]
                    v_cand_f = [Fraction(n_orig[r]) + a_half_f[r] for r in range(s)]
                    q_cand_f = _quad_frac([v_cand_f[r] - t_frac[r] for r in range(s)])
                    if q_cand_f < best_qf[0]:
                        best_qf[0] = q_cand_f
                        best_qd[0] = Decimal(q_cand_f.numerator) / Decimal(q_cand_f.denominator)
                        best_vf[0] = v_cand_f
                    return
                sh = sum(R_ch[i][j] * (Decimal(cur_y[j]) - c_red[j]) for j in range(i + 1, s))
                bn = best_qd[0]
                lim = bn * (Decimal(1) + rel_prune) + min(bn, r00_sq) * rel_prune
                rem = lim - acc
                if rem < D0_loc:
                    return
                rii = R_ch[i][i]
                cen = c_red[i] - sh / rii
                y0_c = int((cen + DHALF_loc).to_integral_value(rounding="ROUND_FLOOR"))
                step_dir = 1 if cen >= Decimal(y0_c) else -1
                if i == 0:
                    # 1D strictly convex quadratic in y_0: minimum lies at floor(cen) or ceil(cen)
                    # (testing {y0_c, y0_c + step_dir, y0_c - step_dir} gives O(1) leaves with 1-ULP guard).
                    for y_i in (y0_c, y0_c + step_dir, y0_c - step_dir):
                        d_i = rii * (Decimal(y_i) - c_red[0]) + sh
                        bn_now = best_qd[0]
                        lim_now = bn_now * (Decimal(1) + rel_prune) + min(bn_now, r00_sq) * rel_prune
                        if acc + d_i * d_i <= lim_now:
                            cur_y[0] = y_i
                            rec_sh(-1, acc + d_i * d_i)
                    return
                # Schnorr-Euchner zigzag around y0_c in strictly non-decreasing |y_i - cen| order:
                # first y_i exceeding lim_now guarantees all subsequent y_i exceed lim_now -> break!
                k_step = 0
                while True:
                    if k_step == 0:
                        y_i = y0_c
                    elif k_step & 1:
                        y_i = y0_c + ((k_step + 1) >> 1) * step_dir
                    else:
                        y_i = y0_c - (k_step >> 1) * step_dir
                    d_i = rii * (Decimal(y_i) - c_red[i]) + sh
                    new_acc = acc + d_i * d_i
                    bn_now = best_qd[0]
                    lim_now = bn_now * (Decimal(1) + rel_prune) + min(bn_now, r00_sq) * rel_prune
                    if new_acc > lim_now:
                        break
                    cur_y[i] = y_i
                    rec_sh(i - 1, new_acc)
                    k_step += 1

            rec_sh(s - 1, D0_loc)
            d_z_frac[a] = best_qf[0]
            d_z[a] = Decimal(best_qf[0].numerator) / Decimal(best_qf[0].denominator)
            v0_z_frac[a] = best_vf[0]
            v0_z[a] = [Decimal(vf.numerator) / Decimal(vf.denominator) for vf in best_vf[0]]

        gap_0_f = None
        gap_z_f = None
        for a in range(N2):
            v0f = v0_0_frac[a]
            vzf = v0_z_frac[a]
            d0f = d_0_frac[a]
            dzf = d_z_frac[a]
            for r in vr_m:
                v_cand_f = [v0f[i] + Fraction(r[i]) for i in range(s)]
                if any(v_cand_f[i] + v0f[i] != 0 for i in range(s)):
                    g0f = _quad_frac(v_cand_f) - d0f
                    if gap_0_f is None or g0f < gap_0_f:
                        gap_0_f = g0f
                vz_c_f = [vzf[i] + Fraction(r[i]) - t_frac[i] for i in range(s)]
                gzf = _quad_frac(vz_c_f) - dzf
                if gap_z_f is None or gzf < gap_z_f:
                    gap_z_f = gzf
        gap_0 = gap_0_f if gap_0_f is not None else float("inf")
        gap_z = gap_z_f if gap_z_f is not None else float("inf")
        return v0_0, d_0, v0_z, d_z, gap_0, gap_z
    finally:
        getcontext().prec = old_prec
        if old_lim is not None:
            sys.set_int_max_str_digits(old_lim)


def _mat_inv_frac(M):
    """Exact Gauss-Jordan inverse of a nonsingular Fraction matrix."""
    n = len(M)
    aug = [
        [M[i][j] for j in range(n)] + [Fraction(1) if i == j else Fraction(0) for j in range(n)]
        for i in range(n)
    ]
    for col in range(n):
        piv = col
        for r in range(col, n):
            if aug[r][col] != 0:
                piv = r
                break
        if aug[piv][col] == 0:
            raise ValueError("Singular Fraction matrix in _mat_inv_frac")
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        for j in range(2 * n):
            aug[col][j] /= pv
        for r in range(n):
            if r != col and aug[r][col] != 0:
                fac = aug[r][col]
                for j in range(2 * n):
                    aug[r][j] -= fac * aug[col][j]
    return [row[n:] for row in aug]


def _dec_mod2_pi_float(val):
    """Reduce Decimal/Fraction val modulo 2 into [0, 2) via exact Fraction arithmetic (zero cancellation)."""
    f = Fraction(val)
    q = f.numerator // (2 * f.denominator)
    rem = f - 2 * q
    return float(rem) * math.pi


def solve_shifted_zero_oracle(X_dec, Y_dec, u_dec, w_dec, rng, M_cheb=16, d_ord=18, r0=0.12, max_trials=None):
    """Small-s Python prototype of Thm 4.3(1) K_Y-free Shifted Complex Riemann Theta Solver
    (stores explicit Stage-0 small-s sphere/VR lists; asymptotic O~(2^s)-space MV13/Arb
    certification lives in c_solver/).

    Applies Algorithm A.1's internal exact-Fraction LLL reduction + characteristic remap and
    exact mod-2 reduction of X_work into [-1, 1] (eliminating Decimal cancellation and %
    quotient overflow on arbitrarily sheared SPD matrices), auto-escalates working Decimal
    precision for both diagonal dynamic range AND absolute lam_1 scale (preserving O(1)
    W_unit perturbations against arbitrarily large Y), computes exact barycentric weights for
    the ACTUAL rounded nodes, and uses the full centered holomorphic family H_a^{cent}(zeta).
    """
    s = len(Y_dec)
    N2 = 1 << s
    old_prec = getcontext().prec
    old_lim = sys.get_int_max_str_digits() if hasattr(sys, "get_int_max_str_digits") else None
    try:
        if old_lim is not None and old_lim > 0:
            sys.set_int_max_str_digits(0)

        # Algorithm A.1 Step 1: Exact rational LLL basis reduction + characteristic remap + mod-2 X_work
        _, _, _, _, U_lll, _ = coset_min_voronoi_d(Y_dec)
        red_to_orig, _ = _mod2_col_masks(U_lll)
        X_f = [[Fraction(X_dec[i][j]) for j in range(s)] for i in range(s)]
        Y_f = [[Fraction(Y_dec[i][j]) for j in range(s)] for i in range(s)]
        u_f = [Fraction(u_dec[i]) for i in range(s)]
        w_f = [Fraction(w_dec[i]) for i in range(s)]

        X_work_f = [[sum(U_lll[p][i] * X_f[p][q] * U_lll[q][j] for p in range(s) for q in range(s)) for j in range(s)] for i in range(s)]
        Y_work_f = [[sum(U_lll[p][i] * Y_f[p][q] * U_lll[q][j] for p in range(s) for q in range(s)) for j in range(s)] for i in range(s)]
        u_work_f = [sum(U_lll[p][i] * u_f[p] for p in range(s)) for i in range(s)]
        w_work_f = [sum(U_lll[p][i] * w_f[p] for p in range(s)) for i in range(s)]

        # Exact mod-2 reduction: X_work = X_red + 2 K_sym (X_red in [-1, 1], K_sym in Sym_s(Z));
        # theta_a(z, X_red + 2 K_sym + i Y) = exp(+i pi (a^T K_sym a) / 2) theta_a(z, X_red + i Y) with ZERO z-shift!
        K_sym = [[0] * s for _ in range(s)]
        X_red_f = [[Fraction(0)] * s for _ in range(s)]
        for i in range(s):
            for j in range(i, s):
                k_ij = int((X_work_f[i][j] + Fraction(1)) // 2)
                K_sym[i][j] = K_sym[j][i] = k_ij
                xr_ij = X_work_f[i][j] - 2 * k_ij
                X_red_f[i][j] = X_red_f[j][i] = xr_ij

        # Exact Fraction quasi-periodicity reduction (immune to Decimal cancellation & % overflow)
        Yi_f = _mat_inv_frac(Y_work_f)
        t_orig_f = [-sum(Yi_f[i][j] * w_work_f[j] for j in range(s)) for i in range(s)]
        m_red = [int((x + Fraction(1, 2)) // 1) for x in t_orig_f]
        u_sh_f = [u_work_f[i] + sum(X_red_f[i][j] * m_red[j] for j in range(s)) for i in range(s)]
        w_red_f = [w_work_f[i] + sum(Y_work_f[i][j] * m_red[j] for j in range(s)) for i in range(s)]
        k_red = [int((x + Fraction(1, 2)) // 1) for x in u_sh_f]
        u_red_f = [u_sh_f[i] - k_red[i] for i in range(s)]
        t_dec_f = [t_orig_f[i] - m_red[i] for i in range(s)]
        qp_phase_f_frac = (
            sum(m_red[i] * X_red_f[i][j] * m_red[j] for i in range(s) for j in range(s))
            + 2 * sum(m_red[i] * u_work_f[i] for i in range(s))
        )
        qp_rem_f = qp_phase_f_frac - 2 * (qp_phase_f_frac // 2)
        qp_phase_f = float(qp_rem_f) * math.pi

        # Escalate working Decimal precision based on BOTH LLL-reduced Y_work dynamic range
        # (d_hi / d_lo) AND absolute scale max(d_hi, 1/d_lo) so O(1) W_unit perturbations zk * DY
        # retain full working digits even when Y = 10^{100} * I_s (ratio = 1, huge lam_1).
        diag_pos = [Y_work_f[i][i] for i in range(s) if Y_work_f[i][i] > 0]
        if diag_pos:
            d_hi, d_lo = max(diag_pos), min(diag_pos)
            rat = d_hi / d_lo
            dyn_digits = max(0, int(math.ceil((rat.numerator.bit_length() - rat.denominator.bit_length()) * 0.30103)))
            hi_digits = max(0, int(math.ceil((d_hi.numerator.bit_length() - d_hi.denominator.bit_length()) * 0.30103)))
            lo_inv_digits = max(0, int(math.ceil((d_lo.denominator.bit_length() - d_lo.numerator.bit_length()) * 0.30103)))
            scale_digits = max(dyn_digits, hi_digits, lo_inv_digits)
        else:
            scale_digits = 0
        need_prec = max(old_prec, 55, scale_digits + 55)
        getcontext().prec = need_prec
        pi_d = _cached_pi_decimal(need_prec + 12)

        def _f2d(fr):
            return Decimal(fr.numerator) / Decimal(fr.denominator)

        X_work = [[_f2d(X_red_f[i][j]) for j in range(s)] for i in range(s)]
        Y_work = [[_f2d(Y_work_f[i][j]) for j in range(s)] for i in range(s)]
        u_red = [_f2d(u_red_f[i]) for i in range(s)]
        w_red = [_f2d(w_red_f[i]) for i in range(s)]
        t_dec = [_f2d(t_dec_f[i]) for i in range(s)]
        tYt_dec = _quad_dec(Y_work, t_dec)

        vr_Y = _compute_vr_dec(Y_work, box=3)
        L_W, _, _, _ = _build_W_unit_dec(Y_work, vr_Y)
        _find_coset_mins = find_shifted_coset_mins_dec

        _, _, _, d_z_base, _, _ = _find_coset_mins(Y_work, t_dec, vr_Y)
        lam1_sq_f = min(float(_quad_dec(Y_work, [Decimal(x) for x in v])) for v in vr_Y)
        mu_sq_f = min(math.sqrt(3.0) / 2.0, lam1_sq_f)

        if not isinstance(M_cheb, int) or isinstance(M_cheb, bool) or M_cheb < 2 or (M_cheb % 2) != 0:
            raise ValueError("M_cheb must be an even integer >= 2")
        delta_floor = mu_sq_f / (1500.0 * (s + 2.0) * (2.0 * math.sqrt(2.0 * s) + 6.0) * (M_cheb ** 2) * (1 << (3 * s)))
        nodes = [r0 * math.cos((2 * k + 1) * math.pi / (2 * M_cheb)) for k in range(M_cheb)]
        # Enforce B_draw >= ceil(2 log2 M) + 12 equivalent decimal precision so adjacent endpoint
        # Chebyshev nodes (spacing ~ pi^2 / (4 M^2)) remain strictly pairwise distinct for ALL M_cheb.
        ndig = max(12, math.ceil(2.0 * math.log10(max(2, M_cheb))) + 6)
        q_step = Decimal(10) ** (-ndig)
        rnodes = [Decimal(repr(nodes[k])).quantize(q_step) for k in range(M_cheb)]
        if len(set(rnodes)) != M_cheb:
            rnodes = [Decimal(repr(nodes[k])) for k in range(M_cheb)]
        wts = [float(w) for w in _barycentric_weights_at_zero_dec(rnodes)]

        # Algorithm A.4 Table 5 certified perturbation scales (satisfy Invariant (i) &
        # Appendix D.3(1) confinement across ALL ranks s >= 1)
        sig_X = 1.0 / (4.0 * (2.0 * math.sqrt(2.0 * s) + 6.0))
        sig_Y = 1.0 / (4.0 * (s + 2.0) * (2.0 * math.sqrt(2.0 * s) + 6.0))
        sig_u = math.sqrt(2.0) * sig_X
        sig_w = sig_Y / math.sqrt(2.0)

        def _sym_spec_norm(M_mat):
            """Exact spectral norm ||M||_2 of a small symmetric float matrix via Jacobi rotation."""
            A_loc = [list(row) for row in M_mat]
            for _ in range(30 * s * s):
                p, q, mx = 0, 1, 0.0
                for i in range(s):
                    for j in range(i + 1, s):
                        v = abs(A_loc[i][j])
                        if v > mx:
                            mx, p, q = v, i, j
                if mx <= 1e-14:
                    break
                app, aqq, apq = A_loc[p][p], A_loc[q][q], A_loc[p][q]
                tau = (aqq - app) / (2.0 * apq)
                t_val = (1.0 / (tau + math.hypot(1.0, tau))) if tau >= 0.0 else (-1.0 / (-tau + math.hypot(1.0, tau)))
                c_val = 1.0 / math.hypot(1.0, t_val)
                s_val = t_val * c_val
                for k in range(s):
                    if k != p and k != q:
                        akp, akq = A_loc[k][p], A_loc[k][q]
                        A_loc[k][p] = A_loc[p][k] = c_val * akp - s_val * akq
                        A_loc[k][q] = A_loc[q][k] = s_val * akp + c_val * akq
                A_loc[p][p] = app - t_val * apq
                A_loc[q][q] = aqq + t_val * apq
                A_loc[p][q] = A_loc[q][p] = 0.0
            return max(abs(A_loc[i][i]) for i in range(s))

        def _lwt_mat_lw(A_m):
            tmp = [[sum(A_m[i][k] * L_W[k][j] for k in range(s)) for j in range(s)] for i in range(s)]
            return [[sum(L_W[k][i] * tmp[k][j] for k in range(s)) for j in range(s)] for i in range(s)]

        def _lwt_vec(a_v):
            return [sum(L_W[k][i] * a_v[k] for k in range(s)) for i in range(s)]

        _trial = 0
        while max_trials is None or _trial < max_trials:
            _trial += 1
            A_X_f = make_goe_matrix(s, rng, sig_X)
            A_Y_f = make_goe_matrix(s, rng, sig_Y)
            a_u_f = [rng.gauss(0.0, sig_u) for _ in range(s)]
            a_w_f = [rng.gauss(0.0, sig_w) for _ in range(s)]

            # Invariant (i) spectral & l2 norm bounds on the rounded draws
            A_X = [[Decimal(str(round(A_X_f[i][j], 8))) for j in range(s)] for i in range(s)]
            A_Y = [[Decimal(str(round(A_Y_f[i][j], 8))) for j in range(s)] for i in range(s)]
            a_u = [Decimal(str(round(x, 8))) for x in a_u_f]
            a_w = [Decimal(str(round(x, 8))) for x in a_w_f]

            A_X_r = [[float(A_X[i][j]) for j in range(s)] for i in range(s)]
            A_Y_r = [[float(A_Y[i][j]) for j in range(s)] for i in range(s)]
            if _sym_spec_norm(A_X_r) > 0.25 or _sym_spec_norm(A_Y_r) > 0.25 / (s + 2.0):
                continue
            if math.sqrt(sum(float(x) ** 2 for x in a_u)) > (math.sqrt(s) + 6.0) * sig_u:
                continue
            if math.sqrt(sum(float(x) ** 2 for x in a_w)) > (math.sqrt(s) + 6.0) * sig_w:
                continue

            DX = _lwt_mat_lw(A_X)
            DY = _lwt_mat_lw(A_Y)
            Lw_au = _lwt_vec(a_u)
            Lw_aw = _lwt_vec(a_w)
            DX_t = [sum(DX[i][j] * t_dec[j] for j in range(s)) for i in range(s)]
            DY_t = [sum(DY[i][j] * t_dec[j] for j in range(s)) for i in range(s)]
            Du = [Lw_au[i] - DX_t[i] for i in range(s)]
            Dw = [Lw_aw[i] - DY_t[i] for i in range(s)]
            # Exact centered holomorphic prefactor scalars for H_a^{cent}(zeta):
            # real part: -pi * zeta * (t'^T DY t' - 2 t'^T L_W^T a_w)
            # imag part: +i pi * zeta * (t'^T DX t' - 2 t'^T L_W^T a_u)
            cent_real_coeff = _quad_dec(DY, t_dec) - Decimal(2) * sum(t_dec[i] * Lw_aw[i] for i in range(s))
            cent_imag_coeff = _quad_dec(DX, t_dec) - Decimal(2) * sum(t_dec[i] * Lw_au[i] for i in range(s))

            acc_z = [0j] * N2
            min_gap_z_all = float("inf")
            max_J_all = 0
            trial_ok = True
            cur_step_ratio = 0.75

            for k in range(M_cheb):
                zk = rnodes[k]
                Xk = [[X_work[i][j] + zk * DX[i][j] for j in range(s)] for i in range(s)]
                Yk = [[Y_work[i][j] + zk * DY[i][j] for j in range(s)] for i in range(s)]
                uk = [u_red[i] + zk * Du[i] for i in range(s)]
                wk = [w_red[i] + zk * Dw[i] for i in range(s)]

                Yki = _mat_inv_dec(Yk)
                tk = [-sum(Yki[i][j] * wk[j] for j in range(s)) for i in range(s)]
                tkYktk = _quad_dec(Yk, tk)
                vr_k = _compute_vr_dec(Yk, box=3)
                v0_0, d_0_k, v0_z, d_z_k, g0_k, gz_k = _find_coset_mins(Yk, tk, vr_k)
                gap_k = min(g0_k, gz_k)
                if gap_k < delta_floor:
                    trial_ok = False
                    break
                min_gap_z_all = min(min_gap_z_all, float(gap_k))
                c_seed = 4.0 * s * math.log2(s + 2.0) + 16.0
                J_k = max(4, math.ceil(math.log2(c_seed / float(gap_k))))
                max_J_all = max(max_J_all, J_k)

                qX_0 = [_quad_dec(Xk, v0_0[a]) for a in range(N2)]
                qX_z = [_quad_dec(Xk, v0_z[a]) + 2 * sum(v0_z[a][i] * uk[i] for i in range(s)) for a in range(N2)]

                cache_0, cache_z = {}, {}

                def top_eval_0(j_lvl, tau_c, _q0=qX_0, _c=cache_0):
                    if j_lvl in _c:
                        return _c[j_lvl]
                    sc = Decimal(1 << j_lvl)
                    out_v = [1.0 + 0j]
                    for a in range(1, N2):
                        ang = _dec_mod2_pi_float(sc * _q0[a])
                        out_v.append(2.0 * cmath.exp(1j * ang))
                    _c[j_lvl] = out_v
                    return out_v

                def top_eval_z(j_lvl, tau_c, _qz=qX_z, _c=cache_z):
                    if j_lvl in _c:
                        return _c[j_lvl]
                    sc = Decimal(1 << j_lvl)
                    out_v = []
                    for a in range(N2):
                        ang = _dec_mod2_pi_float(sc * _qz[a])
                        out_v.append(cmath.exp(1j * ang))
                    _c[j_lvl] = out_v
                    return out_v

                s1_ok_node = False
                ratios_to_try = (0.75, 15.0 / 16.0) if cur_step_ratio < 0.85 else (15.0 / 16.0,)
                for step_ratio in ratios_to_try:
                    try:
                        hints_z, _, bh_cert = stage1_shifted_circle_fft(
                            d_z_k, d_0_k, top_eval_z, top_eval_0,
                            J=J_k, d_ord=d_ord, ratio=step_ratio,
                            return_cert=True, lam1_sq_cert=mu_sq_f,
                        )
                    except RuntimeError:
                        continue
                    if bh_cert.get("branch_closed", False):
                        cur_step_ratio = step_ratio
                        s1_ok_node = True
                        break
                if not s1_ok_node:
                    trial_ok = False
                    break
                w_b = wts[k]
                imag_ang = _dec_mod2_pi_float(zk * cent_imag_coeff)
                imag_rot = cmath.exp(1j * imag_ang)
                for a in range(N2):
                    shift_exp = float(pi_d * ((d_z_base[a] - tYt_dec) - zk * cent_real_coeff - (d_z_k[a] - tkYktk)))
                    acc_z[a] += w_b * math.exp(shift_exp) * imag_rot * hints_z[0][a]

            if trial_ok:
                out_red = [0j] * N2
                base_rot = cmath.exp(1j * qp_phase_f)
                mod2_phases = (1.0 + 0j, 1j, -1.0 + 0j, -1j)
                for a in range(N2):
                    parity_ak = sum(((a >> i) & 1) * k_red[i] for i in range(s)) & 1
                    sgn = -1.0 if parity_ak else 1.0
                    aKa = sum(((a >> i) & 1) * ((a >> j) & 1) * K_sym[i][j] for i in range(s) for j in range(s))
                    out_red[a] = sgn * mod2_phases[aKa & 3] * base_rot * acc_z[a]
                # Map LLL-reduced cosets back 1-to-1 to original cosets: a_orig = U_lll * a_red mod 2
                out_orig = [0j] * N2
                for a_red in range(N2):
                    out_orig[red_to_orig[a_red]] = out_red[a_red]
                return out_orig, min_gap_z_all, max_J_all
        raise RuntimeError("Las Vegas shifted tie-breaking restart exhausted without certifying gap >= Delta_floor")
    finally:
        getcontext().prec = old_prec
        if old_lim is not None:
            sys.set_int_max_str_digits(old_lim)


def brute_normalized_shifted_dec(X_dec, Y_dec, u_dec, w_dec):
    """Exact LLL + Cholesky ellipsoid reference for g_a(z, Omega) = exp(pi*(d_a(Y;t) - t^T Y t)) * theta_a(z, Omega).

    Enumerates ALL lattice points in the exact ellipsoid (v - t)^T Y (v - t) <= d_a + 60/pi
    using LLL reduction + Cholesky sphere search (zero coordinate box cutoff; exact even on
    arbitrarily sheared SPD matrices such as [[1, 10], [10, 101]]).
    """
    s = len(Y_dec)
    N2 = 1 << s
    old_p = getcontext().prec
    try:
        # Compute exact Fraction inverse of Y_dec and exact integer inverse of U_lll
        # (eliminates Decimal under-sizing & InvalidOperation on sheared matrices like U=[[N,N+1],[N-1,N]]).
        def _inv_frac_mat(M_fr):
            n = len(M_fr)
            aug = [list(M_fr[i]) + [Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]
            for col in range(n):
                piv = next((r for r in range(col, n) if aug[r][col] != 0), None)
                if piv is None:
                    raise ValueError("Singular matrix in exact Fraction inversion")
                if piv != col:
                    aug[col], aug[piv] = aug[piv], aug[col]
                pv = aug[col][col]
                aug[col] = [x / pv for x in aug[col]]
                for r in range(n):
                    if r != col and aug[r][col] != 0:
                        f = aug[r][col]
                        aug[r] = [aug[r][c] - f * aug[col][c] for c in range(2 * n)]
            return [row[n:] for row in aug]

        _, _, _, _, U_lll, R_ch = coset_min_voronoi_d(Y_dec)
        U_inv_fr = _inv_frac_mat([[Fraction(int(x)) for x in row] for row in U_lll])
        U_inv_int = []
        for i in range(s):
            row_i = []
            for j in range(s):
                if U_inv_fr[i][j].denominator != 1:
                    raise ValueError("Non-unimodular LLL transform U_lll")
                row_i.append(int(U_inv_fr[i][j].numerator))
            U_inv_int.append(row_i)
        # Verify U_inv_int * U_lll == I exactly
        for i in range(s):
            for j in range(s):
                if sum(U_inv_int[i][k] * int(U_lll[k][j]) for k in range(s)) != (1 if i == j else 0):
                    raise ValueError("U_inv_int * U_lll != I")

        Y_fr = [[Fraction(Y_dec[i][j]) for j in range(s)] for i in range(s)]
        X_fr = [[Fraction(X_dec[i][j]) for j in range(s)] for i in range(s)]
        u_fr = [Fraction(u_dec[i]) for i in range(s)]
        Yi_fr = _inv_frac_mat(Y_fr)
        w_fr = [Fraction(w_dec[i]) for i in range(s)]
        t_fr = [-sum(Yi_fr[i][j] * w_fr[j] for j in range(s)) for i in range(s)]

        all_nz = [abs(Y_dec[i][j]) for i in range(s) for j in range(s) if Y_dec[i][j] != 0]
        all_nz += [abs(X_dec[i][j]) for i in range(s) for j in range(s) if X_dec[i][j] != 0]
        all_nz += [abs(u_dec[i]) for i in range(s) if u_dec[i] != 0]
        all_nz += [abs(w_dec[i]) for i in range(s) if w_dec[i] != 0]
        exp_span = (max(d.adjusted() for d in all_nz) - min(d.adjusted() for d in all_nz)) if all_nz else 0
        max_abs_exp = max((abs(d.adjusted()) for d in all_nz), default=0)
        t_digits = max(
            (max(len(str(abs(tf.numerator))), len(str(abs(tf.denominator)))) for tf in t_fr),
            default=1,
        )
        u_digits = max((len(str(abs(int(x)))) for row in U_lll for x in row), default=1)
        getcontext().prec = max(old_p, 2 * max_abs_exp + exp_span + 2 * u_digits + 2 * t_digits + 64)
        pi_d = _cached_pi_decimal(getcontext().prec + 12)
        t_dec = [Decimal(tf.numerator) / Decimal(tf.denominator) for tf in t_fr]
        prec_cur = getcontext().prec
        rel_prune = Decimal(10) ** (-max(12, prec_cur - 12))
        r00_sq = R_ch[0][0] * R_ch[0][0]
        D0_loc = Decimal(0)
        DHALF_loc = Decimal("0.5")
        cut_margin = Decimal(60) / pi_d

        out = [0j] * N2
        for a in range(N2):
            a_half = [DHALF_loc if ((a >> i) & 1) else D0_loc for i in range(s)]
            target_orig = [t_dec[i] - a_half[i] for i in range(s)]
            c_red = [sum(Decimal(U_inv_int[i][j]) * target_orig[j] for j in range(s)) for i in range(s)]

            # Step 1: exact shifted coset minimum d_a via Babai + Cholesky sphere search
            y_bab = [0] * s
            for i in range(s - 1, -1, -1):
                sh = sum(R_ch[i][j] * (Decimal(y_bab[j]) - c_red[j]) for j in range(i + 1, s))
                cen = c_red[i] - sh / R_ch[i][i]
                y_bab[i] = int((cen + DHALF_loc).to_integral_value(rounding="ROUND_FLOOR"))
            n_bab = [sum(U_lll[r][c] * y_bab[c] for c in range(s)) for r in range(s)]
            v_bab = [Decimal(n_bab[i]) + a_half[i] for i in range(s)]
            best_q = [_quad_dec(Y_dec, [v_bab[i] - t_dec[i] for i in range(s)])]
            cur_y = [0] * s

            def rec_min(i, acc):
                if i < 0:
                    n_orig = [sum(U_lll[r][c] * cur_y[c] for c in range(s)) for r in range(s)]
                    v_cand = [Decimal(n_orig[r]) + a_half[r] for r in range(s)]
                    q_cand = _quad_dec(Y_dec, [v_cand[r] - t_dec[r] for r in range(s)])
                    if q_cand < best_q[0]:
                        best_q[0] = q_cand
                    return
                sh = sum(R_ch[i][j] * (Decimal(cur_y[j]) - c_red[j]) for j in range(i + 1, s))
                bn = best_q[0]
                rem = bn * (Decimal(1) + rel_prune) + min(bn, r00_sq) * rel_prune - acc
                if rem < D0_loc:
                    return
                rii = R_ch[i][i]
                rad = rem.sqrt() / rii
                cen = c_red[i] - sh / rii
                lo = int((cen - rad).to_integral_value(rounding="ROUND_CEILING"))
                hi = int((cen + rad).to_integral_value(rounding="ROUND_FLOOR"))
                for y_i in range(lo, hi + 1):
                    cur_y[i] = y_i
                    d_i = rii * (Decimal(y_i) - c_red[i]) + sh
                    rec_min(i - 1, acc + d_i * d_i)

            rec_min(s - 1, D0_loc)
            d_a = best_q[0]
            R2_cut = d_a + cut_margin

            # Step 2: sum over EVERY lattice point in the exact ellipsoid (v - t)^T Y (v - t) <= d_a + 60/pi
            tot = [0j]

            def rec_sum(i, acc):
                if i < 0:
                    n_orig = [sum(U_lll[r][c] * cur_y[c] for c in range(s)) for r in range(s)]
                    v = [Decimal(n_orig[r]) + a_half[r] for r in range(s)]
                    q = _quad_dec(Y_dec, [v[r] - t_dec[r] for r in range(s)])
                    ex = -pi_d * (q - d_a)
                    if ex < Decimal("-60"):
                        return
                    v_fr = [Fraction(2 * n_orig[r] + ((a >> r) & 1), 2) for r in range(s)]
                    ph_fr = Fraction(0)
                    for r1 in range(s):
                        vr1 = v_fr[r1]
                        if vr1:
                            ph_fr += X_fr[r1][r1] * vr1 * vr1 + 2 * vr1 * u_fr[r1]
                            for r2 in range(r1 + 1, s):
                                vr2 = v_fr[r2]
                                if vr2:
                                    ph_fr += 2 * X_fr[r1][r2] * vr1 * vr2
                    q_mod = ph_fr.numerator // (2 * ph_fr.denominator)
                    ph_f = float(ph_fr - 2 * q_mod) * math.pi
                    tot[0] += math.exp(float(ex)) * cmath.exp(1j * ph_f)
                    return
                sh = sum(R_ch[i][j] * (Decimal(cur_y[j]) - c_red[j]) for j in range(i + 1, s))
                rem = R2_cut * (Decimal(1) + rel_prune) + r00_sq * rel_prune - acc
                if rem < D0_loc:
                    return
                rii = R_ch[i][i]
                rad = rem.sqrt() / rii
                cen = c_red[i] - sh / rii
                lo = int((cen - rad).to_integral_value(rounding="ROUND_CEILING"))
                hi = int((cen + rad).to_integral_value(rounding="ROUND_FLOOR"))
                for y_i in range(lo, hi + 1):
                    cur_y[i] = y_i
                    d_i = rii * (Decimal(y_i) - c_red[i]) + sh
                    rec_sum(i - 1, acc + d_i * d_i)

            rec_sum(s - 1, D0_loc)
            out[a] = tot[0]
        return out
    finally:
        getcontext().prec = old_p


def _jacobi_sym_eigh(M):
    """Pure-Python Jacobi eigenvalue solver for small real symmetric matrices (returns sorted eigenvalues)."""
    n = len(M)
    A = [row[:] for row in M]
    for _ in range(80 * n * n):
        p, q, max_off = 0, 1, 0.0
        for i in range(n):
            for j in range(i + 1, n):
                if abs(A[i][j]) > max_off:
                    max_off = abs(A[i][j])
                    p, q = i, j
        if max_off < 1e-13:
            break
        tau = (A[q][q] - A[p][p]) / (2.0 * A[p][q])
        t = (1.0 / (tau + math.sqrt(1.0 + tau * tau))) if tau >= 0.0 else (-1.0 / (-tau + math.sqrt(1.0 + tau * tau)))
        c = 1.0 / math.sqrt(1.0 + t * t)
        s_rot = t * c
        app, aqq, apq = A[p][p], A[q][q], A[p][q]
        A[p][p] = app - t * apq
        A[q][q] = aqq + t * apq
        A[p][q] = A[q][p] = 0.0
        for k in range(n):
            if k != p and k != q:
                akp, akq = A[k][p], A[k][q]
                A[k][p] = A[p][k] = c * akp - s_rot * akq
                A[k][q] = A[q][k] = s_rot * akp + c * akq
    return sorted(A[i][i] for i in range(n))


# ==============================================================================
# 1. Sec. 3-4 Thm 4.3(3) Shared-Arc Scalar Sign-Locking (d=1, N_fft=1) & Thm 3.2/4.3 Unified Solver
# ==============================================================================
def shared_arc_scalar_sign_lock(da_dec, qX_dec, J_lo, n_steps_ray=48, th1=0.75, th2=2.35):
    """Fixed-ray d = 1 scalar sign-locking prototype witness (48 uniform steps/ray, 55-neper cutoff).

    Steps tau from 2^{J_lo} down to 1 with W = 16 (ratio 15/16) along a single fixed two-ray
    path 0 -> z_mid -> 1 strictly inside |h| <= 2, storing only unit-normalized scalar hints.
    Distinct from Algorithm A.3's certified geometric-mesh arbitrary-B ball-arithmetic mode
    (N_tot, p_fail, eta_geo, r_end, P_arc), which is implemented and verified in c_solver/.
    """
    N2 = len(da_dec)
    d_sin = math.sin(th2 - th1)
    r1 = math.sin(th2) / d_sin
    r2 = math.sin(th1) / d_sin
    z_mid = r1 * cmath.exp(1j * th1)
    assert abs(z_mid - (1.0 + r2 * cmath.exp(1j * th2))) < 1e-12
    assert abs(z_mid) <= 2.0

    path_h = [(i / n_steps_ray) * z_mid for i in range(1, n_steps_ray + 1)]
    path_h += [z_mid + (i / n_steps_ray) * (1.0 - z_mid) for i in range(1, n_steps_ray + 1)]

    def top_seed(j_lvl):
        sc_d = Decimal(1 << j_lvl)
        return [
            1.0 + 0j if a == 0 else 2.0 * cmath.exp(1j * float((sc_d * qX_dec[a]) % Decimal(2)) * math.pi)
            for a in range(N2)
        ]

    eta = 1.0 / 16.0
    K = max(4, math.ceil(J_lo * math.log(2.0) / (-math.log(1.0 - eta))))
    taus = [(1.0 - eta) ** (m - K) for m in range(K + 1)]
    taus[-1] = 1.0

    def _unit_hint(z, m_min=1e-12):
        az = abs(z)
        if az < m_min:
            raise ValueError(f"Shared-Arc modulus guard violated: |w|={az:.3e} < {m_min:.3e}")
        return z / az

    hints = [[_unit_hint(z) for z in top_seed(j)] for j in range(J_lo + 1)]
    min_step_mod = float("inf")
    m_min_guard = 1e-12
    cos_min_guard = 0.75

    for step_idx in range(K):
        t_cur, t_nxt = taus[step_idx], taus[step_idx + 1]
        dt = t_nxt - t_cur
        j_top = min(J_lo, max(0, math.ceil(J_lo - math.log2(max(1.0, t_nxt))) + 1))
        cur_hints = [list(hints[j]) for j in range(J_lo + 1)]
        for h_pt in path_h:
            tau_c = t_cur + dt * h_pt
            g_above = top_seed(j_top)
            for j in range(j_top - 1, -1, -1):
                sc2 = float(1 << (j + 1))
                g_cur = [0j] * N2
                for a in range(N2):
                    da_a = da_dec[a]
                    acc = 0j
                    for c in range(N2):
                        gap = float(da_dec[a ^ c] + da_dec[c] - da_a)
                        if gap < -1e-12:
                            raise ValueError(
                                f"Negative doubling gap {gap:.6g} violates Voronoi subadditivity (a={a}, c={c})"
                            )
                        ex_re = -math.pi * sc2 * tau_c.real * gap
                        if ex_re < -55.0:
                            continue
                        acc += cmath.exp(-math.pi * sc2 * tau_c * gap) * g_above[a ^ c] * g_above[c]
                    r_val = cmath.sqrt(acc)
                    ar = abs(r_val)
                    if ar < m_min_guard:
                        raise ValueError(
                            f"Shared-Arc Step-3 modulus guard failed (step={step_idx}, j={j}, a={a}): |w|={ar:.3e}"
                        )
                    h_prev = cur_hints[j][a]
                    dot = r_val.real * h_prev.real + r_val.imag * h_prev.imag
                    if dot < 0.0:
                        r_val = -r_val
                        dot = -dot
                    if dot < cos_min_guard * ar * abs(h_prev):
                        raise ValueError(
                            f"Shared-Arc Step-3 cosine guard failed (step={step_idx}, j={j}, a={a}): cos={dot / (ar * abs(h_prev)):.4f} < {cos_min_guard}"
                        )
                    g_cur[a] = r_val
                    if ar < min_step_mod:
                        min_step_mod = ar
                cur_hints[j] = [_unit_hint(z, m_min_guard) for z in g_cur]
                g_above = g_cur
        hints = cur_hints
    return hints, min_step_mod


