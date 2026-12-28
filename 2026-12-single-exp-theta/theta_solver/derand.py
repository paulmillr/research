"""Derandomization primitives: LLL bounds, Kronecker Delta_Y, and Adleman accounting (Sec. 6)."""
import cmath
from decimal import Decimal, getcontext
from itertools import product
import math

from ._math import (
    TIE_OVERHEAD_BITS,
    bitops_mv13,
    cartan_inner_bits,
    exact_cartan_level_Q,
    log2_add,
)
from .core import (
    cholesky_f,
    compute_voronoi_relevant_f,
    coset_min_and_lam1_f,
    quad_form_f,
)
from .wunit import (
    D0,
    D1,
    D2,
    D4,
    DHALF,
    _PI_DEC,
    _cached_shell_log2_E,
    _ceil_dec,
    _cholesky_upper_d,
    _floor_dec,
    _quad_int_d,
)
from .cartan_costs import (
    exact_tight_level_Qpt,
    find_B0_tight,
)

# ==============================================================================
# Section 4: Sec. 6 Derandomization Primitives & Cost / Advice Accounting
# ==============================================================================

def _cholesky_upper_f(G):
    L = cholesky_f(G)
    n = len(G)
    return [[L[j][i] for j in range(n)] for i in range(n)]


def _min_eigenvalue_jacobi_f(Y):
    s = len(Y)
    A = [list(row) for row in Y]
    for _ in range(80):
        p, q, mx = 0, 1, 0.0
        for i in range(s):
            for j in range(i + 1, s):
                if abs(A[i][j]) > mx:
                    mx = abs(A[i][j])
                    p, q = i, j
        if mx < 1e-15:
            break
        th = 0.25 * math.pi if abs(A[p][p] - A[q][q]) < 1e-15 else 0.5 * math.atan2(2.0 * A[p][q], A[q][q] - A[p][p])
        c, sn = math.cos(th), math.sin(th)
        for i in range(s):
            if i != p and i != q:
                aip, aiq = A[i][p], A[i][q]
                A[i][p] = A[p][i] = c * aip - sn * aiq
                A[i][q] = A[q][i] = sn * aip + c * aiq
        app, aqq, apq = A[p][p], A[q][q], A[p][q]
        A[p][p] = c * c * app - 2.0 * c * sn * apq + sn * sn * aqq
        A[q][q] = sn * sn * app + 2.0 * c * sn * apq + c * c * aqq
        A[p][q] = A[q][p] = 0.0
    return min(A[i][i] for i in range(s))


def _lll_check_and_gso_bounds(Y):
    s = len(Y)
    R = _cholesky_upper_f(Y)
    is_lll = True
    for i in range(s):
        for j in range(i + 1, s):
            if abs(R[i][j]) > 0.500001 * R[i][i]:
                is_lll = False
    for i in range(s - 1):
        if R[i][i] ** 2 > 2.000001 * (R[i + 1][i + 1] ** 2):
            is_lll = False
    v2_univ = 2.0 * (2.0 ** (0.5 * s)) * ((1.5) ** (s - 1))
    M_max_univ = math.ceil(2.0 * v2_univ * v2_univ)
    lam1_ub = min(Y[i][i] for i in range(s))
    U_bound = [0.0] * s
    prefix_R2 = 0.0
    for k in range(s):
        prefix_R2 += R[k][k] ** 2
        U_bound[k] = math.sqrt(0.25 * prefix_R2 + lam1_ub) / R[k][k]
    v_adapt = [0.0] * s
    for k in range(s - 1, -1, -1):
        acc = U_bound[k]
        for j in range(k + 1, s):
            acc += abs(R[k][j] / R[k][k]) * v_adapt[j]
        v_adapt[k] = acc
    v2_adapt = 2.0 * max(v_adapt)
    M_max_adapt = max(2, math.ceil(2.0 * v2_adapt * v2_adapt))
    return is_lll, R, v2_univ, M_max_univ, v2_adapt, M_max_adapt


def build_kronecker_delta_y_dec(s: int, Q_int: int, eps_scale_dec: Decimal, off_diag_first: bool = True):
    """Thm 6.1(2) 100%-deterministic Kronecker Base-Q symmetric perturbation matrix Delta_Y in exact Decimal."""
    Q_dec = Decimal(Q_int)
    DY = [[D0 for _ in range(s)] for _ in range(s)]
    if off_diag_first:
        pairs = [(i, j) for i in range(s) for j in range(i + 1, s)] + [(i, i) for i in range(s)]
    else:
        pairs = [(i, j) for i in range(s) for j in range(i, s)]
    q_pow = D1
    for i, j in pairs:
        if i == j:
            DY[i][i] = eps_scale_dec / q_pow
        else:
            val = DHALF * eps_scale_dec / q_pow
            DY[i][j] = val
            DY[j][i] = val
        q_pow *= Q_dec
    return DY, len(pairs)


def _cholesky_upper_d(A_dec):
    """Exact high-precision Decimal upper Cholesky factor U with U^T U = A_dec."""
    n = len(A_dec)
    U = [[Decimal(0)] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            acc = A_dec[i][j] - sum(U[k][i] * U[k][j] for k in range(i))
            if i == j:
                if acc <= Decimal(0):
                    raise ValueError(f"Non-SPD Decimal matrix at pivot {i}: {acc}")
                U[i][i] = acc.sqrt()
            else:
                U[i][j] = acc / U[i][i]
    return U


def decimal_voronoi_and_gap_cert(Y_dec, Y_float_ref=None):
    """Exact high-precision Decimal VR(L_{Y_dec}) + Thm 4.2 gap certification + brute-force verification."""
    s = len(Y_dec)
    N2 = 1 << s
    try:
        if Y_float_ref is None:
            raise ValueError("use decimal path")
        U_f = _cholesky_upper_f(Y_float_ref)
        D_min_f, _, lam1_f = coset_min_and_lam1_f(Y_float_ref)
        use_dec_enum = False
    except ValueError:
        use_dec_enum = True

    if not use_dec_enum:
        U = U_f
        R2_cov = sum(U[i][i] ** 2 for i in range(s)) + 4.0 * lam1_f + 1.0
        R2_search = max(R2_cov, max(D_min_f) + 8.5 * lam1_f + 1.0)
        best_norm = [None] * N2
        best_vecs = [[] for _ in range(N2)]
        all_vecs_by_a = [[] for _ in range(N2)]
        cur = [0] * s

        def rec(i, acc_f):
            if i < 0:
                v = tuple(cur)
                mask = 0
                for k in range(s):
                    if v[k] & 1:
                        mask |= (1 << k)
                if acc_f > D_min_f[mask] + 8.5 * lam1_f + 0.5:
                    return
                qd = _quad_int_d(Y_dec, v)
                all_vecs_by_a[mask].append((v, qd))
                if best_norm[mask] is None or qd < best_norm[mask]:
                    best_norm[mask] = qd
                    best_vecs[mask] = [v]
                elif qd == best_norm[mask]:
                    best_vecs[mask].append(v)
                return
            sh = sum(U[i][j] * cur[j] for j in range(i + 1, s))
            rem = R2_search - acc_f
            if rem < 0.0:
                return
            rad = math.sqrt(rem) / U[i][i]
            cen = -sh / U[i][i]
            for z in range(math.ceil(cen - rad), math.floor(cen + rad) + 1):
                cur[i] = z
                d = U[i][i] * z + sh
                rec(i - 1, acc_f + d * d)

        rec(s - 1, 0.0)
    else:
        U_d = _cholesky_upper_d(Y_dec)
        # Estimate covering & lam1 in exact Decimal from Gram-Schmidt diagonal
        diag_sq = [U_d[i][i] * U_d[i][i] for i in range(s)]
        lam1_ub_d = min(Y_dec[i][i] for i in range(s))
        # First pass: find exact coset minima within covering radius
        R2_cov_d = sum(diag_sq) + Decimal(9) * lam1_ub_d + Decimal(1)
        best_norm = [None] * N2
        best_vecs = [[] for _ in range(N2)]
        all_vecs_by_a = [[] for _ in range(N2)]
        cur = [0] * s

        def rec_d(i, acc_d):
            if i < 0:
                v = tuple(cur)
                mask = 0
                for k in range(s):
                    if v[k] & 1:
                        mask |= (1 << k)
                qd = _quad_int_d(Y_dec, v)
                all_vecs_by_a[mask].append((v, qd))
                if best_norm[mask] is None or qd < best_norm[mask]:
                    best_norm[mask] = qd
                    best_vecs[mask] = [v]
                elif qd == best_norm[mask]:
                    best_vecs[mask].append(v)
                return
            sh = sum(U_d[i][j] * Decimal(cur[j]) for j in range(i + 1, s))
            rem = R2_cov_d - acc_d
            if rem < Decimal(0):
                return
            rad = rem.sqrt() / U_d[i][i]
            cen = -sh / U_d[i][i]
            lo_z = int((cen - rad).to_integral_value(rounding="ROUND_CEILING"))
            hi_z = int((cen + rad).to_integral_value(rounding="ROUND_FLOOR"))
            for z in range(lo_z, hi_z + 1):
                cur[i] = z
                d = U_d[i][i] * Decimal(z) + sh
                rec_d(i - 1, acc_d + d * d)

        rec_d(s - 1, Decimal(0))
    vr = []
    for a in range(1, N2):
        if len(best_vecs[a]) == 2:
            v1, v2 = best_vecs[a]
            assert all(v1[k] == -v2[k] for k in range(s))
            vr.append(v1)
            vr.append(v2)
    v0_rep = [best_vecs[a][0] for a in range(N2)]
    quarter = D1 / D4
    gaps_brute = [None] * N2
    for a in range(N2):
        v0 = v0_rep[a]
        neg_v0 = tuple(-x for x in v0)
        d0 = best_norm[a]
        for v, qd in all_vecs_by_a[a]:
            if v == v0 or v == neg_v0:
                continue
            ex = quarter * (qd - d0)
            if gaps_brute[a] is None or ex < gaps_brute[a]:
                gaps_brute[a] = ex
    gaps_vr = [None] * N2
    evals = 0
    for a in range(N2):
        v0 = v0_rep[a]
        neg_v0 = tuple(-x for x in v0)
        d0 = best_norm[a]
        for r in vr:
            cand = tuple(v0[k] + 2 * r[k] for k in range(s))
            evals += 1
            if cand == neg_v0:
                continue
            ex = quarter * (_quad_int_d(Y_dec, cand) - d0)
            if gaps_vr[a] is None or ex < gaps_vr[a]:
                gaps_vr[a] = ex
    return best_norm, v0_rep, vr, min(gaps_brute), min(gaps_vr), gaps_brute, gaps_vr, evals


def _brute_theta_diff_exact(Y_orig_dec, Y_det_dec, Y_float_ref, R2_pad=12.0):
    """Cancellation-free Decimal evaluation of theta_a(0, i*Y_orig) - theta_a(0, i*Y_det)."""
    s = len(Y_orig_dec)
    dY_dec = [[Y_det_dec[i][j] - Y_orig_dec[i][j] for j in range(s)] for i in range(s)]
    U = _cholesky_upper_f(Y_float_ref)
    R2 = sum(U[i][i] ** 2 for i in range(s)) * 0.25 + R2_pad
    diffs = [0.0] * (1 << s)
    cur = [0] * s

    def rec(i, acc):
        if i < 0:
            mask = 0
            for k in range(s):
                if cur[k] & 1:
                    mask |= (1 << k)
            dq_f = float(_quad_int_d(dY_dec, cur)) * 0.25
            diffs[mask] += math.exp(-math.pi * acc) * (-math.expm1(-math.pi * dq_f))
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
    return diffs


def _brute_g_norm_exact_f(X, Y, D_min, R2_pad=10.0):
    s = len(Y)
    U = _cholesky_upper_f(Y)
    R2 = max(D_min) * 0.25 + R2_pad
    vals = [0j] * (1 << s)
    cur = [0] * s

    def rec(i, acc):
        if i < 0:
            mask = 0
            for k in range(s):
                if cur[k] & 1:
                    mask |= (1 << k)
            ex = acc - 0.25 * D_min[mask]
            if ex <= R2_pad:
                v = [0.5 * cur[k] for k in range(s)]
                vals[mask] += math.exp(-math.pi * ex) * cmath.exp(1j * math.pi * quad_form_f(X, v))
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


def adleman_advice_accounting(
    s: int,
    B: int,
    L: int,
    K_max=None,
    K_Y_mult: float = 0.5,
    ky_free_cartan: bool = False,
    well_cond: bool = True,
):
    """Thm 6.2(1) parallel-repetition Adleman advice accounting on relaxed Siegel domain F_s^{rel}.

    Matches Theorem 6.2(1) & App. E.5(1): snaps inputs to p_snap bits (R_in = O(s^2 p_snap)
    quantized inputs) and draws T_Adl = ceil((R_in + 2) / log2(100)) = O(R_in) independent
    self-certifying candidate tuples (A_X, A_Y, a_u, a_w) rounded to B_A bits/entry.
    """
    lam1_sq = 0.85  # Relaxed Siegel domain F_s^{rel} threshold (mu^2 = 0.85)
    # Under Thm 3.1 W_unit, backward Babai + Abel summation gives universal K_{W_unit} = s / 4 (independent of K_Y)
    K_cap = 0.25 * s if ky_free_cartan else (K_Y_mult * s if K_max is None else float(K_max))
    log2_E0 = _cached_shell_log2_E(s, 0.5 * lam1_sq)
    M = math.ceil((B + log2_E0 + 5.0) / math.log2(2.0 + math.sqrt(3.0)))
    M += M % 2
    g_lam = math.ceil(math.log2((2.0 / math.pi) * math.log(max(2, M)) + 2.0))
    J = 4 * s + math.ceil(4.0 * math.log2(1500.0 * 40.0 * (s ** 4) * M * (B + g_lam + s + 16.0) / lam1_sq))
    K = max(4, math.ceil(J * math.log(2.0) / math.log(16.0 / 15.0)))
    _, Q_pt_single, _, _ = exact_cartan_level_Q(s, 0, M, K, J, K_Y=K_cap, lam1_sq=lam1_sq)
    # Snapping precision p_snap = Theta(s^2 L + B + Q_pt + log(1/Delta_floor) + log(1/lam_min(Y)))
    # (general-rational L' = O(s^2 L) matching Thm 6.2(1) & App. E.5(1); well_cond=True uses O(1) lam_min bits)
    lam_min_bits = 4 if well_cond else math.ceil(math.log2(s) + (s - 1) * math.log2(4.5) - math.log2(lam1_sq))
    L_prime = s * s * L
    p_snap = L_prime + B + math.ceil(Q_pt_single) + J + lam_min_bits + 16
    N_tri = s * (s + 1) // 2
    # Quantized inputs (X_snap, Y_snap, u'_snap, t'_snap) in F_s^{rel} (|X_{ij}| <= 1): O(s^2 p_snap) bits
    R_in = (2 * N_tri + 2 * s) * (p_snap + L_prime + 2) + N_tri
    T_Adl = math.ceil((R_in + 2.0) / math.log2(100.0))
    d_max_bits = L_prime + math.ceil(math.log2(max(2, s)))
    B_A = math.ceil(J + Q_pt_single + log2_E0 + math.log2(s) + d_max_bits + 6)
    # Total advice bits across T_Adl tuples (A_X, A_Y, a_u, a_w)
    advice_bits = T_Adl * (2 * N_tri + 2 * s) * B_A
    return dict(
        s=s, B=B, L=L, K_max=K_cap, p_snap=p_snap, R_in=R_in, T_Adl=T_Adl, J=J,
        Q_pt_single=Q_pt_single, B_A=B_A, advice_bits=advice_bits,
    )


def derand_inner_bits(
    s: int,
    B_prec: float,
    mode: str = "det_ay_adaptive",
    extra_calls_bits: float = 0.0,
    K_Y_mult: float = 0.5,
    L_dyadic=None,
    ky_free_cartan: bool = False,
):
    """Sec. 6 inner rank-s theta bit-ops for Thm 6.1(2) (Det-A_Y) and Thm 6.2(1) (Parallel-Rep Adleman)."""
    if mode == "cartan_lv_k2":
        return cartan_inner_bits(s, B_prec, "k2", "cartan_certified", extra_calls_bits, K_Y_mult=K_Y_mult)

    K_Y = 0.25 * s if ky_free_cartan else K_Y_mult * s
    lam1_eff = 0.85 if mode in ("nonunif_full_det", "nonunif_full_det_wc") else (math.sqrt(3.0) / 2.0)
    log2_E0 = _cached_shell_log2_E(s, 0.5 * lam1_eff)
    M = math.ceil((B_prec + log2_E0) / math.log2(2.0 + math.sqrt(3.0)))
    M += M % 2

    N_tri = s * (s + 1) // 2
    L_in = 64 if L_dyadic is None else int(L_dyadic)
    is_wc = mode in ("det_ay_worst_lll", "nonunif_full_det_wc")
    is_adl = mode in ("nonunif_full_det", "nonunif_full_det_wc")
    if is_wc:
        q_bits = int(math.ceil(2.17 * s + 4.0))
    else:
        M_eig = math.ceil(8.0 * (K_Y + 1.0))
        q_bits = int(max(6, math.ceil(math.log2(2.0 * M_eig + 2.0))))

    # General L-bit rational Y has denominator <= 2^{s^2 L} (dyadic Y has L + 2);
    # e_confine includes +L_in from lam_s^2(Y) <= 2^L in 1 / lam_min(W_unit) (App. E.4(2)).
    B_eff = (s * s) * L_in + 2
    e_nocancel = B_eff + q_bits + 3
    e_confine = (
        math.ceil(math.log2(max(2.0, 16.0 * (2.0 * K_Y + 1.0))))
        + math.ceil(math.log2(s) + (s - 1) * math.log2(4.5) - math.log2(lam1_eff))
        + L_in
    )
    e_scale = int(max(e_nocancel, e_confine))
    base_J = int(e_scale + (N_tri - 1) * q_bits + math.ceil(math.log2(4.0 * M)))

    # Parallel-repetition Adleman tests at most T_Adl = poly(s, L, B) tuples sequentially until certified
    if is_adl:
        adl_info = adleman_advice_accounting(s, int(math.ceil(B_prec)), L_in, ky_free_cartan=ky_free_cartan, well_cond=not is_wc)
        adl_mult_bits = math.log2(max(1, adl_info["T_Adl"]))
    else:
        adl_mult_bits = 0.0

    J = base_J + 12
    for _ in range(6):
        K = float(max(4, math.ceil(J * math.log(2.0) / math.log(16.0 / 15.0))))

        def level_Q_derand(j, _K=K, _J=J):
            lE, Q_pt, _, _ = exact_cartan_level_Q(s, j, M, _K, _J, K_Y=K_Y, lam1_sq=lam1_eff)
            N_a = (Q_pt + lE) * math.log(2.0) / math.log(14.4 / 2.58)
            Q_circ = 13.0 * (Q_pt + lE) + N_a * math.log2(3.5 * ((16.0 * math.e * _J) ** 4))
            return lE, Q_pt, Q_circ, N_a

        _, Q0, Qc0, N_a0 = level_Q_derand(0)
        sum_loss = 0.0
        for j in range(min(J, 12)):
            lE, _, Qc, _ = level_Q_derand(j)
            sum_loss += Qc + s + lE + 6.0
        if J > 12:
            lE12, _, Qc12, _ = level_Q_derand(12)
            sum_loss += (J - 12) * (Qc12 + s + lE12 + 6.0)
        P_init = B_prec + sum_loss
        J_new = base_J + math.ceil(math.log2(max(2.0, P_init + log2_E0))) + 4
        if J_new == J:
            break
        J = J_new

    d = math.ceil((P_init + log2_E0) / math.log2(14.4 / 2.08))
    P_mv = max(B_prec, float(J) + 64.0)
    vor_mult = math.log2(M)
    stage0 = vor_mult + 2.0 * s + extra_calls_bits + adl_mult_bits + TIE_OVERHEAD_BITS + bitops_mv13(s, P_mv)
    stage1 = vor_mult + 2.0 * s + extra_calls_bits + adl_mult_bits + 2.0 + 2.0 * math.log2(s) + math.log2(P_mv) + math.log2(math.log2(P_mv))
    prep = log2_add(stage0, stage1)

    stage3a_mults = 16.0 * d + 8.0 * d * math.log2(4.0 * d) + 16.0 * d * math.log2(P_init)
    stage3a = (
        2.0 * s + extra_calls_bits + adl_mult_bits + math.log2(M) + math.log2(K) + math.log2(J)
        + math.log2(stage3a_mults) + math.log2(P_init) + math.log2(math.log2(P_init))
    )
    steps_3b = max(16.0, 20.0 * (Q0 + N_a0))
    d_loc = max(16.0, math.ceil(5.0 * Qc0))
    stage3b = (
        1.0 * s + extra_calls_bits + adl_mult_bits + math.log2(M) + math.log2(K) + math.log2(J)
        + math.log2(8.0 * steps_3b * d_loc * math.log2(d_loc))
        + math.log2(P_init) + math.log2(math.log2(P_init))
    )
    return log2_add(prep, log2_add(stage3a, stage3b)), J


