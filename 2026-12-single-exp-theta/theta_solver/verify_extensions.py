"""Deterministic live verification suite for Sec. 3-5 solver and hardness extensions."""
import cmath
from decimal import Decimal, getcontext
from itertools import product
import math
import random

from .core import (
    circle_cauchy_sqrt_extract,
    fft_radix2,
    make_goe_matrix,
    ps_eval,
)
from .hardness import build_symplectic_gram
from .cartan_costs import exact_tight_level_Qpt
from .shifted import (
    MU_SQ,
    _cached_pi_decimal,
    _check_spd_float,
    _compute_vr_small,
    _dec_cabs,
    _dec_cadd,
    _dec_cexp,
    _dec_cmul,
    _dec_cos_sin,
    _dec_csqrt_locked,
    _jacobi_sym_eigh,
    _mat_inv_dec,
    _mat_inv_f,
    _quad_dec,
    _quad_f,
    brute_normalized_shifted_dec,
    find_shifted_coset_mins_dec,
    shared_arc_scalar_sign_lock,
    solve_shifted_zero_oracle,
    stage1_shifted_circle_fft,
)
from .multidim_costs import (
    _cached_shell_log2_E,
    exact_qpt_signed_path_laplacian,
    exact_qpt_wunit_metric,
    exact_qpt_y_metric,
    exact_qpt_zero_coset_integer_B,
    exact_tight_zero_coset_Qpt,
    unified_inner_bits,
)
from .fwht import xor_conv_fwht_dec

def verify_extensions(fast_witness: bool = False):
    """Run deterministic live verifications for all Sec. 3-5 solver and hardness extensions."""
    old_prec_top = getcontext().prec
    try:
        return _verify_extensions_impl(fast_witness=fast_witness)
    finally:
        getcontext().prec = old_prec_top


def _verify_extensions_impl(fast_witness: bool = False):
    out = {}

    # ------------------------------------------------------------------
    # [Sec. 4-5] Shifted duplication, odd-char Obs 4.4(1), sign-locked decoupling,
    #        Complex-Phase HS (s=6->3+3), Siegel escape (s=5..7), Obs 5.3(1)
    # ------------------------------------------------------------------
    rng95 = random.Random(2026095)
    # Thm 4.2(1): Shifted duplication & non-negative damping exponent (s=2, 3)
    max_dup_err = 0.0
    min_gap_exp = float("inf")
    for s in (2, 3):
        R = [[rng95.gauss(0, 0.45) for _ in range(s)] for _ in range(s)]
        Y = [[sum(R[k][i] * R[k][j] for k in range(s)) + (1.25 if i == j else 0.0) for j in range(s)] for i in range(s)]
        X = [[0.0] * s for _ in range(s)]
        for i in range(s):
            for j in range(i, s):
                X[i][j] = X[j][i] = rng95.uniform(-0.45, 0.45)
        u = [rng95.uniform(-0.45, 0.45) for _ in range(s)]
        w = [rng95.uniform(-0.7, 0.7) for _ in range(s)]
        Yi = _mat_inv_f(Y)
        t = [-sum(Yi[i][j] * w[j] for j in range(s)) for i in range(s)]

        def _brute_sh(Xm, Ym, um, wm, box=4):
            res = [0j] * (1 << s)
            for a in range(1 << s):
                tot = 0j
                for n in product(range(-box, box + 1), repeat=s):
                    v = [n[i] + 0.5 * ((a >> i) & 1) for i in range(s)]
                    re_e = -math.pi * (_quad_f(Ym, v) + 2.0 * sum(v[i] * wm[i] for i in range(s)))
                    im_e = math.pi * (_quad_f(Xm, v) + 2.0 * sum(v[i] * um[i] for i in range(s)))
                    tot += cmath.exp(complex(re_e, im_e))
                res[a] = tot
            return res

        th_z = _brute_sh(X, Y, u, w, 4)
        th_2z = _brute_sh([[2 * x for x in r] for r in X], [[2 * y for y in r] for r in Y], [2 * x for x in u], [2 * x for x in w], 4)
        th_0 = _brute_sh([[2 * x for x in r] for r in X], [[2 * y for y in r] for r in Y], [0.0] * s, [0.0] * s, 4)
        for a in range(1 << s):
            lhs = th_z[a] ** 2
            rhs = sum(th_2z[a ^ c] * th_0[c] for c in range(1 << s))
            max_dup_err = max(max_dup_err, abs(lhs - rhs) / max(1.0, abs(lhs)))
        da_t = [min(_quad_f(Y, [n[i] + 0.5 * ((a >> i) & 1) - t[i] for i in range(s)]) for n in product(range(-3, 4), repeat=s)) for a in range(1 << s)]
        da_0 = [min(_quad_f(Y, [n[i] + 0.5 * ((a >> i) & 1) for i in range(s)]) for n in product(range(-3, 4), repeat=s)) for a in range(1 << s)]
        for a in range(1 << s):
            for c in range(1 << s):
                min_gap_exp = min(min_gap_exp, da_t[a ^ c] + da_0[c] - da_t[a])
    assert max_dup_err < 1e-13 and min_gap_exp >= -1e-12

    # Thm 4.2(1): Shifted Voronoi relevance + rank-(s+1) Kannan slice check on HKZ_3
    R3 = [[1.0, -0.5, -0.5], [0.0, 1.0, -0.5], [0.0, 0.0, 1.0]]
    Y_hkz3 = [[sum(R3[k][i] * R3[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    t_k = [0.37, -0.41, 0.28]
    vr3 = set(_compute_vr_small(Y_hkz3, box=3))
    M_sq = 0.5 * sum(Y_hkz3[i][i] for i in range(3)) + 2.0
    for a in range(8):
        cands = sorted(
            (_quad_f(Y_hkz3, [n[i] + 0.5 * ((a >> i) & 1) - t_k[i] for i in range(3)]), n)
            for n in product(range(-3, 4), repeat=3)
        )
        diff = tuple(cands[1][1][i] - cands[0][1][i] for i in range(3))
        assert diff in vr3
        best_sh = cands[0][0]
        best_un = min(_quad_f(Y_hkz3, [n[i] + 0.5 * ((a >> i) & 1) for i in range(3)]) for n in product(range(-3, 4), repeat=3))
        kan_odd = min(_quad_f(Y_hkz3, [2 * n[i] + ((a >> i) & 1) - 2 * m * t_k[i] for i in range(3)]) + m * m * M_sq for m in (-3, -1, 1, 3) for n in product(range(-3, 4), repeat=3))
        kan_even = min(_quad_f(Y_hkz3, [2 * n[i] + ((a >> i) & 1) - 2 * m * t_k[i] for i in range(3)]) + m * m * M_sq for m in (-2, 0, 2) for n in product(range(-3, 4), repeat=3))
        assert abs((kan_odd - M_sq) / 4.0 - best_sh) < 1e-11 and abs(kan_even / 4.0 - best_un) < 1e-11

    # Obs 4.4(1): Odd-characteristic antipodal cancellation across 20 dense GOE draws
    Y_o = [[1.2, 0.1, -0.05], [0.1, 1.5, 0.2], [-0.05, 0.2, 1.8]]
    X_o = [[0.2, -0.1, 0.3], [-0.1, 0.4, -0.2], [0.3, -0.2, 0.1]]
    max_odd_theta = 0.0
    for _ in range(10 if fast_witness else 20):
        DX = make_goe_matrix(3, rng95, 0.12)
        DY = make_goe_matrix(3, rng95, 0.05)
        Xp = [[X_o[i][j] + DX[i][j] for j in range(3)] for i in range(3)]
        Yp = [[Y_o[i][j] + DY[i][j] for j in range(3)] for i in range(3)]
        tot = 0j
        for n in product(range(-4, 5), repeat=3):
            v = [n[0] + 0.5, float(n[1]), float(n[2])]
            tot += cmath.exp(complex(-math.pi * _quad_f(Yp, v), math.pi * (_quad_f(Xp, v) + v[0])))
        max_odd_theta = max(max_odd_theta, abs(tot))
    assert max_odd_theta < 1e-14

    # Thm 4.3(1): Live ZERO-ORACLE K_Y-free Shifted Solver in O~(2^s) space (all 8 Table 2 suites!)
    old_prec_ext = getcontext().prec
    getcontext().prec = 80
    rng_sh_sol = random.Random(2026095 + 100)

    def _to_dec_mat(M):
        return [[Decimal(str(x)) for x in row] for row in M]

    def _to_dec_vec(v):
        return [Decimal(str(x)) for x in v]

    shifted_suites = [
        ("Random dense F_2 + complex z",
         [[0.23, -0.31], [-0.31, 0.17]],
         [[1.15, 0.25], [0.25, 1.35]],
         [0.19, -0.33], [0.27, -0.41]),
        ("Random dense F_3 + complex z",
         [[0.21, -0.34, 0.12], [-0.34, 0.15, -0.28], [0.12, -0.28, -0.19]],
         [[1.25, 0.20, -0.10], [0.20, 1.40, 0.15], [-0.10, 0.15, 1.60]],
         [0.31, -0.17, 0.24], [-0.22, 0.35, -0.18]),
        ("Odd-Char Killer z=(0.5,0,0)",
         [[0.20, -0.10, 0.30], [-0.10, 0.40, -0.20], [0.30, -0.20, 0.10]],
         [[1.20, 0.10, -0.05], [0.10, 1.50, 0.20], [-0.05, 0.20, 1.80]],
         [0.50, 0.00, 0.00], [0.00, 0.00, 0.00]),
        ("Purely Real Shift (w=0, F_3)",
         [[0.18, 0.27, -0.14], [0.27, -0.22, 0.31], [-0.14, 0.31, 0.09]],
         [[1.10, 0.15, 0.05], [0.15, 1.30, -0.12], [0.05, -0.12, 1.45]],
         [0.25, -0.37, 0.13], [0.00, 0.00, 0.00]),
        ("Cascading-Zero Omega_2 (s=4) + z",
         [[0.0, 0.5, 0.0, 0.0], [0.5, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.25], [0.0, 0.0, 0.25, 0.0]],
         [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)],
         [0.14, -0.29, 0.37, -0.11], [0.18, -0.21, 0.15, -0.26]),
        ("Ultra-Skew diag(1,1e20,1e40) + z",
         [[0.25, 0.30, -0.20], [0.30, -0.15, 0.40], [-0.20, 0.40, 0.10]],
         [[1.0, 0.0, 0.0], [0.0, "1e20", 0.0], [0.0, 0.0, "1e40"]],
         [0.23, -0.41, 0.17], [0.31, "2e19", "-3e39"]),
        ("Large-lam1 1e40*I_3 + z",
         [[0.22, -0.18, 0.33], [-0.18, 0.14, -0.27], [0.33, -0.27, 0.09]],
         [["1e40", 0.0, 0.0], [0.0, "1e40", 0.0], [0.0, 0.0, "1e40"]],
         [0.19, -0.31, 0.27], ["1.5e39", "-2.2e39", "0.8e39"]),
        ("Unreduced Large-Shift w=(50,50)",
         [[0.27, -0.19], [-0.19, 0.31]],
         [[1.0, 0.0], [0.0, 1.0]],
         [17.3, -29.4], [50.0, 50.0]),
    ]
    witness_shifted_names = {
        "Random dense F_2 + complex z",
        "Odd-Char Killer z=(0.5,0,0)",
        "Ultra-Skew diag(1,1e20,1e40) + z",
    }
    shifted_e2e = {}
    for sname, Xm, Ym, um, wm in shifted_suites:
        if fast_witness and sname not in witness_shifted_names:
            continue
        Xd, Yd, ud, wd = _to_dec_mat(Xm), _to_dec_mat(Ym), _to_dec_vec(um), _to_dec_vec(wm)
        ref = brute_normalized_shifted_dec(Xd, Yd, ud, wd)
        m_ch = 12 if len(Ym) >= 4 else 14
        got, mgap, mJ = solve_shifted_zero_oracle(Xd, Yd, ud, wd, rng_sh_sol, M_cheb=m_ch, d_ord=16, r0=0.12)
        err_sh = max(abs(got[a] - ref[a]) for a in range(len(ref)))
        assert err_sh < 1e-10, f"Shifted solver failed {sname}: err={err_sh}"
        shifted_e2e[sname] = (len(Ym), err_sh, mgap, mJ)

    # Thm 4.3(2): Live 130-digit Sign-Locked Precision Decoupling (Skewed s=3 all 8 cosets + Omega_2 s=4 cosets 0 & 15)
    getcontext().prec = 75 if fast_witness else 130
    pi_d = _cached_pi_decimal(getcontext().prec + 12)
    rng_dec = random.Random(2026095 + 400)
    dec_cases = [
        ("Skewed diag(1, 50, 2500) (s=3)",
         [[0.25, 0.5, -0.3], [0.5, -0.1, 0.4], [-0.3, 0.4, 0.2]],
         [[1.0, 0.0, 0.0], [0.0, 50.0, 0.0], [0.0, 0.0, 2500.0]],
         (9, 2, 1) if fast_witness else (14, 3, 2)),
        ("Cascading-Zero Omega_2 (s=4)",
         [[0.0, 0.5, 0.0, 0.0], [0.5, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.25], [0.0, 0.0, 0.25, 0.0]],
         [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)],
         (12, 12, 12, 12)),
    ]
    decoupled_res = {}
    for cname, X_base, Y_base, box_lims in dec_cases:
        s = len(Y_base)
        N2 = 1 << s
        A_X = make_goe_matrix(s, rng_dec, 0.08)
        A_Y = make_goe_matrix(s, rng_dec, 0.02)
        if fast_witness and s >= 4:
            continue
        X_dec = [[Decimal(str(X_base[i][j])) + Decimal(str(round(A_X[i][j], 6))) for j in range(s)] for i in range(s)]
        Y_dec = [[Decimal(str(Y_base[i][j])) + Decimal(str(round(A_Y[i][j], 6))) for j in range(s)] for i in range(s)]
        v0 = [None] * N2
        da_dec = [Decimal(0)] * N2
        min_gap = float("inf")
        for a in range(N2):
            cands = []
            for n in product(range(-2, 3), repeat=s):
                v = [Decimal(n[i]) + (Decimal("0.5") if ((a >> i) & 1) else Decimal(0)) for i in range(s)]
                cands.append((_quad_dec(Y_dec, v), v))
            cands.sort(key=lambda t: t[0])
            da_dec[a], v0[a] = cands[0]
            for qv, v in cands[1:]:
                if any(v[i] != -v0[a][i] for i in range(s)):
                    min_gap = min(min_gap, float(qv - da_dec[a]))
                    break
        qX_dec = [_quad_dec(X_dec, v0[a]) for a in range(N2)]
        J_lo = max(6, math.ceil(math.log2(16.0 / min_gap)))
        J_hi = max(J_lo + 2, math.ceil(math.log2((90.0 if fast_witness else 140.0) / min_gap)))

        def _top_f(j_lvl, tau_c, _q=qX_dec, _N2=N2):
            sc_d = Decimal(1 << j_lvl)
            return [1.0 + 0j if a == 0 else 2.0 * cmath.exp(1j * float((sc_d * _q[a]) % Decimal(2)) * math.pi)
                    for a in range(_N2)]

        _, g_lo_levels = stage1_shifted_circle_fft(None, da_dec, None, _top_f, J_lo, d_ord=18, ratio=0.80, N_fft=64)
        g_hi = [None] * N2
        g_hi[0] = (Decimal(1), Decimal(0))
        sc_top = Decimal(1 << J_hi)
        for a in range(1, N2):
            cv, sv = _dec_cos_sin(pi_d * sc_top * qX_dec[a])
            g_hi[a] = (2 * cv, 2 * sv)
        ex_cut = Decimal("-190") if fast_witness else Decimal("-310")
        for j_lvl in range(J_hi - 1, -1, -1):
            sc2 = Decimal(1 << (j_lvl + 1))
            g_next = [None] * N2
            for a in range(N2):
                acc = (Decimal(0), Decimal(0))
                for c in range(N2):
                    gap = da_dec[a ^ c] + da_dec[c] - da_dec[a]
                    ex = -pi_d * sc2 * gap
                    if ex < ex_cut:
                        continue
                    w = ex.exp()
                    pc = _dec_cmul(g_hi[a ^ c], g_hi[c])
                    acc = _dec_cadd(acc, (w * pc[0], w * pc[1]))
                hint = (g_lo_levels[j_lvl][a] if j_lvl <= J_lo
                        else (1.0 + 0j if a == 0 else 2.0 * cmath.exp(1j * float((Decimal(1 << j_lvl) * qX_dec[a]) % Decimal(2)) * math.pi)))
                g_next[a] = _dec_csqrt_locked(acc, hint)
            g_hi = g_next

        check_cosets = range(N2) if s == 3 else (0, 15)
        max_e = Decimal(0)
        ranges_b = [range(-b, b + 1) for b in box_lims]
        for a in check_cosets:
            tot = (Decimal(0), Decimal(0))
            if s == 3:
                for n in product(*ranges_b):
                    v = [Decimal(n[i]) + (Decimal("0.5") if ((a >> i) & 1) else Decimal(0)) for i in range(s)]
                    ex = -pi_d * (_quad_dec(Y_dec, v) - da_dec[a])
                    if ex < ex_cut:
                        continue
                    tot = _dec_cadd(tot, _dec_cexp(ex, pi_d * _quad_dec(X_dec, v)))
            else:
                # Exact even symmetry v <-> -v cuts the 130-digit brute-force sphere check in half with zero approximation
                for n0 in range(0, 11):
                    v0c = Decimal(n0) + (Decimal("0.5") if (a & 1) else Decimal(0))
                    r0_sq = float(v0c * v0c)
                    if r0_sq > 105.0:
                        continue
                    for n1 in range(-10, 11):
                        v1c = Decimal(n1) + (Decimal("0.5") if ((a >> 1) & 1) else Decimal(0))
                        if v0c == 0 and v1c < 0:
                            continue
                        r1_sq = r0_sq + float(v1c * v1c)
                        if r1_sq > 105.0:
                            continue
                        b2 = int(math.sqrt(max(0.0, 105.0 - r1_sq))) + 1
                        for n2 in range(-b2, b2 + 1):
                            v2c = Decimal(n2) + (Decimal("0.5") if ((a >> 2) & 1) else Decimal(0))
                            if v0c == 0 and v1c == 0 and v2c < 0:
                                continue
                            r2_sq = r1_sq + float(v2c * v2c)
                            if r2_sq > 105.0:
                                continue
                            b3 = int(math.sqrt(max(0.0, 105.0 - r2_sq))) + 1
                            for n3 in range(-b3, b3 + 1):
                                v3c = Decimal(n3) + (Decimal("0.5") if ((a >> 3) & 1) else Decimal(0))
                                if v0c == 0 and v1c == 0 and v2c == 0 and v3c < 0:
                                    continue
                                v = [v0c, v1c, v2c, v3c]
                                ex = -pi_d * (_quad_dec(Y_dec, v) - da_dec[a])
                                if ex < Decimal("-305"):
                                    continue
                                term = _dec_cexp(ex, pi_d * _quad_dec(X_dec, v))
                                mult = Decimal(1) if (v0c == 0 and v1c == 0 and v2c == 0 and v3c == 0) else Decimal(2)
                                tot = _dec_cadd(tot, (mult * term[0], mult * term[1]))
            err_a = _dec_cabs((g_hi[a][0] - tot[0], g_hi[a][1] - tot[1]))
            if err_a > max_e:
                max_e = err_a
        assert max_e < (Decimal("1e-55") if fast_witness else Decimal("1e-120"))
        decoupled_res[cname] = (J_lo, J_hi, float(max_e))

    # Auxiliary finite-instance numerical check (not claimed as a general theorem in Thm 4.3): delta = 2^{-11}, M_0=30 on 2*Omega_1
    getcontext().prec = 120
    pi_d = _cached_pi_decimal(getcontext().prec + 12)
    M0_shr = 30
    delta_shr = Decimal(2) ** (-11)
    X_z = [[Decimal(0), Decimal(1)], [Decimal(1), Decimal(0)]]
    DX_z = [[Decimal("0.13"), Decimal("0.29")], [Decimal("0.29"), Decimal("-0.17")]]
    da_z = [Decimal(0), Decimal("0.5"), Decimal("0.5"), Decimal(1)]
    shells_z = [
        [(Decimal(0), Decimal(0))],
        [(Decimal("0.5"), Decimal(0)), (Decimal("-0.5"), Decimal(0))],
        [(Decimal(0), Decimal("0.5")), (Decimal(0), Decimal("-0.5"))],
        [(Decimal("0.5"), Decimal("0.5")), (Decimal("-0.5"), Decimal("-0.5")),
         (Decimal("0.5"), Decimal("-0.5")), (Decimal("-0.5"), Decimal("0.5"))],
    ]
    nodes_d, wts_d = [], []
    for k in range(M0_shr):
        ang = pi_d * Decimal(2 * k + 1) / Decimal(2 * M0_shr)
        ck, sk = _dec_cos_sin(ang)
        nodes_d.append(delta_shr * ck)
        sign_k = Decimal(1) if (k % 2 == 0) else Decimal(-1)
        wts_d.append(sign_k * sk / (-nodes_d[-1]))
    wsum_d = sum(wts_d)
    wts_d = [w / wsum_d for w in wts_d]
    J_lo_shr, J_hi_shr = 4, 6
    acc_shr = (Decimal(0), Decimal(0))
    for k in range(M0_shr):
        zk = nodes_d[k]
        Xk = [[X_z[i][j] + zk * DX_z[i][j] for j in range(2)] for i in range(2)]

        def _top_shr(j_lvl, tau_c, _Xk=Xk):
            sc_d = Decimal(1 << j_lvl)
            out_v = []
            for a in range(4):
                sv = 0j
                for v in shells_z[a]:
                    qx = _Xk[0][0] * v[0] * v[0] + 2 * _Xk[0][1] * v[0] * v[1] + _Xk[1][1] * v[1] * v[1]
                    sv += cmath.exp(1j * float((sc_d * qx) % Decimal(2)) * math.pi)
                out_v.append(sv)
            return out_v

        _, g_lo_k = stage1_shifted_circle_fft(None, da_z, None, _top_shr, J_lo_shr, d_ord=16, ratio=0.80, N_fft=64)
        g_hi_k = []
        sc_top_k = Decimal(1 << J_hi_shr)
        for a in range(4):
            s_re, s_im = Decimal(0), Decimal(0)
            for v in shells_z[a]:
                qx = Xk[0][0] * v[0] * v[0] + 2 * Xk[0][1] * v[0] * v[1] + Xk[1][1] * v[1] * v[1]
                cv, sv = _dec_cos_sin(pi_d * sc_top_k * qx)
                s_re += cv
                s_im += sv
            g_hi_k.append((s_re, s_im))
        for j_lvl in range(J_hi_shr - 1, -1, -1):
            sc2 = Decimal(1 << (j_lvl + 1))
            g_nxt = [None] * 4
            for a in range(4):
                acc = (Decimal(0), Decimal(0))
                for c in range(4):
                    gap = da_z[a ^ c] + da_z[c] - da_z[a]
                    ex = -pi_d * sc2 * gap
                    if ex < Decimal("-290"):
                        continue
                    w = ex.exp()
                    pc = _dec_cmul(g_hi_k[a ^ c], g_hi_k[c])
                    acc = _dec_cadd(acc, (w * pc[0], w * pc[1]))
                hint = g_lo_k[j_lvl][a] if j_lvl <= J_lo_shr else _top_shr(j_lvl, 1.0)[a]
                g_nxt[a] = _dec_csqrt_locked(acc, hint)
            g_hi_k = g_nxt
        sc_un = (-pi_d * da_z[3]).exp()
        val_k = (sc_un * g_hi_k[3][0], sc_un * g_hi_k[3][1])
        acc_shr = _dec_cadd(acc_shr, (wts_d[k] * val_k[0], wts_d[k] * val_k[1]))
    err_shrunk_k3 = float(_dec_cabs(acc_shr))
    assert err_shrunk_k3 < 1e-115

    # Obs 5.3(3): Rank-s Fredman-Chebyshev (s=4, deg=140, 65-digit Dec) + Complex-Phase HS (45d Dec s=4 & f64 s=6->3+3)
    getcontext().prec = 65
    pi_d = _cached_pi_decimal(getcontext().prec + 12)
    rng_fc = random.Random(2026095 + 500)
    s_fc, N2_fc, s1_fc, N1_fc = 4, 16, 2, 4
    Y_fc = [[1.0 + 0.1 * i if i == j else 0.08 * ((i + j) % 3 - 1) for j in range(s_fc)] for i in range(s_fc)]
    da_fc = [Decimal(str(min(_quad_f(Y_fc, [n[i] + 0.5 * ((a >> i) & 1) for i in range(s_fc)])
                             for n in product(range(-2, 3), repeat=s_fc)))) for a in range(N2_fc)]
    g_fc = [(Decimal(str(round(rng_fc.uniform(-1.5, 1.5), 6))), Decimal(str(round(rng_fc.uniform(-1.5, 1.5), 6)))) for _ in range(N2_fc)]
    tau_fc = Decimal(2)
    Delta_gate = Decimal(130) / (pi_d * tau_fc)
    G_fc_exact = []
    for a in range(N2_fc):
        acc = (Decimal(0), Decimal(0))
        for c in range(N2_fc):
            w = (-pi_d * tau_fc * (da_fc[a ^ c] + da_fc[c] - da_fc[a])).exp()
            pc = _dec_cmul(g_fc[a ^ c], g_fc[c])
            acc = _dec_cadd(acc, (w * pc[0], w * pc[1]))
        G_fc_exact.append(acc)
    D_cheb = 140
    N_cp = D_cheb + 1
    alpha_c = pi_d * tau_fc * Delta_gate / Decimal(2)
    f_vals_fc = []
    for j in range(N_cp):
        cj, _ = _dec_cos_sin(pi_d * Decimal(2 * j + 1) / Decimal(2 * N_cp))
        f_vals_fc.append((-alpha_c * (cj + Decimal(1))).exp())
    cheb_c = []
    for m in range(D_cheb + 1):
        s_m = Decimal(0)
        for j in range(N_cp):
            cmj, _ = _dec_cos_sin(pi_d * Decimal(m * (2 * j + 1)) / Decimal(2 * N_cp))
            s_m += f_vals_fc[j] * cmj
        cheb_c.append((Decimal(2) / Decimal(N_cp)) * s_m)
    cheb_c[0] /= Decimal(2)

    def _eval_cheb_exp(excess_d):
        u = Decimal(2) * excess_d / Delta_gate - Decimal(1)
        u2 = Decimal(2) * u
        b1 = b2 = Decimal(0)
        for m in range(D_cheb, 0, -1):
            b0 = cheb_c[m] + u2 * b1 - b2
            b2, b1 = b1, b0
        return cheb_c[0] + u * b1 - b2

    G_fc_rect = [(Decimal(0), Decimal(0)) for _ in range(N2_fc)]
    for b1 in range(N1_fc):
        for i in range(N1_fc):
            for j in range(N1_fc):
                a = i | (j << s1_fc)
                D_G = min(da_fc[(i ^ b1) | (k << s1_fc)] + da_fc[b1 | ((k ^ j) << s1_fc)] for k in range(N1_fc))
                acc = (Decimal(0), Decimal(0))
                for k in range(N1_fc):
                    idx_A = (i ^ b1) | (k << s1_fc)
                    idx_B = b1 | ((k ^ j) << s1_fc)
                    excess = da_fc[idx_A] + da_fc[idx_B] - D_G
                    if excess <= Delta_gate:
                        w_loc = _eval_cheb_exp(excess)
                        pc = _dec_cmul(g_fc[idx_A], g_fc[idx_B])
                        acc = _dec_cadd(acc, (w_loc * pc[0], w_loc * pc[1]))
                w_shift = (-pi_d * tau_fc * (D_G - da_fc[a])).exp()
                G_fc_rect[a] = _dec_cadd(G_fc_rect[a], (w_shift * acc[0], w_shift * acc[1]))
    err_fredman = float(max(_dec_cabs((G_fc_exact[a][0] - G_fc_rect[a][0], G_fc_exact[a][1] - G_fc_rect[a][1])) for a in range(N2_fc)))
    assert err_fredman < 1e-40

    # Complex-Phase HS: sharp s=2 boundary det(Y_eff)=0 + 45d Dec s=4 + float64 s=6->3+3
    Y_bnd = [[1.0, -0.5], [-0.5, 1.0]]
    Y_eff_bnd = [[Y_bnd[i][j] - 0.5 * 0.5 for j in range(2)] for i in range(2)]
    det_bnd = Y_eff_bnd[0][0] * Y_eff_bnd[1][1] - Y_eff_bnd[0][1] * Y_eff_bnd[1][0]
    assert abs(det_bnd) < 1e-15

    getcontext().prec = 45
    pi_d = _cached_pi_decimal(getcontext().prec + 12)
    Y11 = [[Decimal("2.1"), Decimal("0.15")], [Decimal("0.15"), Decimal("2.2")]]
    Y22 = [[Decimal("2.3"), Decimal("-0.20")], [Decimal("-0.20"), Decimal("2.0")]]
    X11 = [[Decimal("0.30"), Decimal("-0.20")], [Decimal("-0.20"), Decimal("0.10")]]
    X22 = [[Decimal("-0.25"), Decimal("0.15")], [Decimal("0.15"), Decimal("0.35")]]
    alpha_hs, beta_hs = Decimal("0.35"), Decimal("0.40")
    p_v, q_v = [Decimal("0.8"), Decimal("-0.5")], [Decimal("0.6"), Decimal("0.7")]
    r_v, w_v = [Decimal("0.7"), Decimal("0.4")], [Decimal("-0.5"), Decimal("0.8")]
    Y_4 = [[Decimal(0)] * 4 for _ in range(4)]
    X_4 = [[Decimal(0)] * 4 for _ in range(4)]
    for i in range(2):
        for j in range(2):
            Y_4[i][j], Y_4[i + 2][j + 2] = Y11[i][j], Y22[i][j]
            X_4[i][j], X_4[i + 2][j + 2] = X11[i][j], X22[i][j]
            Y_4[i][j + 2] = Y_4[j + 2][i] = alpha_hs * p_v[i] * q_v[j]
            X_4[i][j + 2] = X_4[j + 2][i] = beta_hs * r_v[i] * w_v[j]
    rw4 = [float(x) for x in r_v] + [float(x) for x in w_v]
    Y_eff4 = [[float(Y_4[i][j]) - 0.5 * float(beta_hs) * rw4[i] * rw4[j] for j in range(4)] for i in range(4)]
    ok_spd4, min_piv4 = _check_spd_float(Y_eff4)
    assert ok_spd4 and min_piv4 > 0.5
    c4_chk = (0, 5, 10, 15)
    err_hs_dec = None
    if not fast_witness:
        th4_dir = {}
        for a in c4_chk:
            tot = (Decimal(0), Decimal(0))
            for n in product(range(-4, 5), repeat=4):
                v = [Decimal(n[i]) + (Decimal("0.5") if ((a >> i) & 1) else Decimal(0)) for i in range(4)]
                ex = -pi_d * _quad_dec(Y_4, v)
                if ex < Decimal("-85"):
                    continue
                tot = _dec_cadd(tot, _dec_cexp(ex, pi_d * _quad_dec(X_4, v)))
            th4_dir[a] = tot
        Y11_p = [[Y11[i][j] + alpha_hs * p_v[i] * p_v[j] for j in range(2)] for i in range(2)]
        Y22_p = [[Y22[i][j] + alpha_hs * q_v[i] * q_v[j] for j in range(2)] for i in range(2)]
        X11_p = [[X11[i][j] - beta_hs * r_v[i] * r_v[j] for j in range(2)] for i in range(2)]
        X22_p = [[X22[i][j] - beta_hs * w_v[i] * w_v[j] for j in range(2)] for i in range(2)]
        Y11_pi, Y22_pi = _mat_inv_dec(Y11_p), _mat_inv_dec(Y22_p)

        def _shifted_2d_dec(Xm, Ym, Ymi, um, wm):
            c0 = int((-sum(Ymi[0][j] * wm[j] for j in range(2))).to_integral_value())
            c1 = int((-sum(Ymi[1][j] * wm[j] for j in range(2))).to_integral_value())
            out_v = [(Decimal(0), Decimal(0)) for _ in range(4)]
            for a in range(4):
                tot = (Decimal(0), Decimal(0))
                for n0 in range(c0 - 4, c0 + 5):
                    v0c = Decimal(n0) + (Decimal("0.5") if (a & 1) else Decimal(0))
                    for n1 in range(c1 - 4, c1 + 5):
                        v = [v0c, Decimal(n1) + (Decimal("0.5") if ((a >> 1) & 1) else Decimal(0))]
                        ex = -pi_d * (_quad_dec(Ym, v) + 2 * (v[0] * wm[0] + v[1] * wm[1]))
                        if ex < Decimal("-85"):
                            continue
                        tot = _dec_cadd(tot, _dec_cexp(ex, pi_d * (_quad_dec(Xm, v) + 2 * (v[0] * um[0] + v[1] * um[1]))))
                out_v[a] = tot
            return out_v

        h_d = Decimal("0.20")
        sqrt_a = alpha_hs.sqrt()
        half_sqrt_2b = (2 * beta_hs).sqrt() / Decimal(2)
        ts_d = [Decimal(k) * h_d for k in range(-24, 25)]
        th4_dec = {a: (Decimal(0), Decimal(0)) for a in c4_chk}
        # Exact even symmetry (t1, t2) <-> (-t1, -t2) cuts 2D HS quadrature in half with zero approximation
        for idx1, t1 in enumerate(ts_d):
            if t1 < 0:
                continue
            w1_t = (-pi_d * t1 * t1).exp() * h_d
            sa = sqrt_a * t1
            for t2 in ts_d:
                if t1 == 0 and t2 < 0:
                    continue
                w12 = w1_t * (-pi_d * t2 * t2).exp() * h_d
                if w12 < Decimal("1e-34"):
                    continue
                mult_hs = Decimal(1) if (t1 == 0 and t2 == 0) else Decimal(2)
                w12_m = mult_hs * w12
                sb = half_sqrt_2b * t2
                u1 = [sb * r_v[i] for i in range(2)]
                w1 = [-sa * p_v[i] - sb * r_v[i] for i in range(2)]
                u2 = [sb * w_v[i] for i in range(2)]
                w2 = [sa * q_v[i] - sb * w_v[i] for i in range(2)]
                th1 = _shifted_2d_dec(X11_p, Y11_p, Y11_pi, u1, w1)
                th2 = _shifted_2d_dec(X22_p, Y22_p, Y22_pi, u2, w2)
                for a in c4_chk:
                    pc = _dec_cmul(th1[a & 3], th2[a >> 2])
                    th4_dec[a] = _dec_cadd(th4_dec[a], (w12_m * pc[0], w12_m * pc[1]))
        err_hs_dec = float(max(_dec_cabs((th4_dir[a][0] - th4_dec[a][0], th4_dir[a][1] - th4_dec[a][1])) for a in c4_chk))
        assert err_hs_dec < 1e-24

    # Rank-6 (3+3) float64 live verification
    Y11_3 = [[2.2 if i == j else 0.12 for j in range(3)] for i in range(3)]
    Y22_3 = [[2.1 if i == j else -0.10 for j in range(3)] for i in range(3)]
    X11_3 = [[0.2 if i == j else -0.15 for j in range(3)] for i in range(3)]
    X22_3 = [[-0.2 if i == j else 0.18 for j in range(3)] for i in range(3)]
    p3, q3 = [0.6, -0.4, 0.5], [0.5, 0.6, -0.3]
    r3, w3 = [0.5, 0.4, -0.5], [-0.4, 0.6, 0.4]
    a3, b3 = 0.30, 0.35
    Y6 = [[0.0] * 6 for _ in range(6)]
    X6 = [[0.0] * 6 for _ in range(6)]
    for i in range(3):
        for j in range(3):
            Y6[i][j], Y6[i + 3][j + 3] = Y11_3[i][j], Y22_3[i][j]
            X6[i][j], X6[i + 3][j + 3] = X11_3[i][j], X22_3[i][j]
            Y6[i][j + 3] = Y6[j + 3][i] = a3 * p3[i] * q3[j]
            X6[i][j + 3] = X6[j + 3][i] = b3 * r3[i] * w3[j]
    rw6 = r3 + w3
    Y_eff6 = [[Y6[i][j] - 0.5 * b3 * rw6[i] * rw6[j] for j in range(6)] for i in range(6)]
    ok_spd6, min_piv6 = _check_spd_float(Y_eff6)
    assert ok_spd6 and min_piv6 > 0.5
    c6_chk = (0, 21, 42, 63)
    dir6 = {}
    for a in c6_chk:
        tot = 0j
        for n in product(range(-3, 4), repeat=6):
            v = [n[i] + 0.5 * ((a >> i) & 1) for i in range(6)]
            qy = _quad_f(Y6, v)
            if qy > 14.0:
                continue
            tot += cmath.exp(complex(-math.pi * qy, math.pi * _quad_f(X6, v)))
        dir6[a] = tot
    Y11_3p = [[Y11_3[i][j] + a3 * p3[i] * p3[j] for j in range(3)] for i in range(3)]
    Y22_3p = [[Y22_3[i][j] + a3 * q3[i] * q3[j] for j in range(3)] for i in range(3)]
    X11_3p = [[X11_3[i][j] - b3 * r3[i] * r3[j] for j in range(3)] for i in range(3)]
    X22_3p = [[X22_3[i][j] - b3 * w3[i] * w3[j] for j in range(3)] for i in range(3)]
    h6 = 0.25
    ts6 = [k * h6 for k in range(-18, 19)]
    dec6 = {a: 0j for a in c6_chk}
    for t1 in ts6:
        w1_t = math.exp(-math.pi * t1 * t1) * h6
        sa = math.sqrt(a3) * t1
        for t2 in ts6:
            w12 = w1_t * math.exp(-math.pi * t2 * t2) * h6
            if w12 < 1e-18:
                continue
            sb = 0.5 * math.sqrt(2.0 * b3) * t2
            u1 = [sb * r3[i] for i in range(3)]
            w1 = [-sa * p3[i] - sb * r3[i] for i in range(3)]
            u2 = [sb * w3[i] for i in range(3)]
            w2v = [sa * q3[i] - sb * w3[i] for i in range(3)]
            th1 = [0j] * 8
            th2 = [0j] * 8
            for a3i in range(8):
                t1v = t2v = 0j
                for n in product(range(-3, 4), repeat=3):
                    v = [n[i] + 0.5 * ((a3i >> i) & 1) for i in range(3)]
                    t1v += cmath.exp(complex(-math.pi * (_quad_f(Y11_3p, v) + 2 * sum(v[i] * w1[i] for i in range(3))),
                                             math.pi * (_quad_f(X11_3p, v) + 2 * sum(v[i] * u1[i] for i in range(3)))))
                    t2v += cmath.exp(complex(-math.pi * (_quad_f(Y22_3p, v) + 2 * sum(v[i] * w2v[i] for i in range(3))),
                                             math.pi * (_quad_f(X22_3p, v) + 2 * sum(v[i] * u2[i] for i in range(3)))))
                th1[a3i], th2[a3i] = t1v, t2v
            for a in c6_chk:
                dec6[a] += w12 * th1[a & 7] * th2[a >> 3]
    err_hs6 = max(abs(dir6[a] - dec6[a]) for a in c6_chk)
    assert err_hs6 < 1e-13

    # Thm 5.1(2) Minkowski-reduced Siegel large-coordinate escape (s=5,6,7)
    # Explicitly apply diagonal unimodular sign-flip U = diag((-1)^k) in GL_s(Z) so Y'_{k,k+1} = +eps > 0!
    escape_res = {}
    for s in (5, 6, 7):
        R = float(s)
        eps = 1.0 / (s * s)
        u_flip = [1.0 if (k % 2 == 0) else -1.0 for k in range(s)]
        Y_raw = [[(R * R if i == j else -eps) for j in range(s)] for i in range(s)]
        X_raw = [[0.5 for _ in range(s)] for _ in range(s)]
        Y = [[u_flip[i] * Y_raw[i][j] * u_flip[j] for j in range(s)] for i in range(s)]
        X = [[u_flip[i] * X_raw[i][j] * u_flip[j] for j in range(s)] for i in range(s)]
        assert all(Y[k][k + 1] > 0.0 for k in range(s - 1)), "Minkowski Y'_{k,k+1} >= 0 violated!"
        assert _jacobi_sym_eigh(Y)[0] > 1.0
        S = build_symplectic_gram(X, Y)
        best_c = best_t = float("inf")
        best_p = None
        for q in product((-1, 1), repeat=s):
            Xq = [sum(X[i][j] * q[j] for j in range(s)) for i in range(s)]
            pc = [1 if Xq[i] >= 0 else -1 for i in range(s)]
            best_c = min(best_c, _quad_f(S, pc + list(q)))
            po = [2 * int(round((Xq[i] - 1.0) / 2.0)) + 1 for i in range(s)]
            vt = _quad_f(S, po + list(q))
            if vt < best_t:
                best_t, best_p = vt, po
        assert best_t < best_c - 1e-4 and all(abs(x) >= 3 for x in best_p)
        escape_res[s] = (best_c, best_t, best_p)

    # Obs 5.3(1): Diagonal-Y O*(6^s) collapse across all 64 cosets (s=3) + sharp s=6 zero-diagonal X & s=5 X_{11}=1/2 check
    Y_diag3 = [[9.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 15.0]]
    X_diag3 = [[0.2, -0.45, 0.35], [-0.45, -0.3, 0.4], [0.35, 0.4, 0.15]]
    S_diag3 = build_symplectic_gram(X_diag3, Y_diag3)
    diag_y_max_err = 0.0
    for a_mask in range(64):
        ap = [(a_mask >> i) & 1 for i in range(3)]
        aq = [(a_mask >> (3 + i)) & 1 for i in range(3)]
        best_wide = float("inf")
        best_6s = float("inf")
        for q in product(range(-2, 3), repeat=3):
            if any(((q[i] & 1) != aq[i]) for i in range(3)):
                continue
            Xq = [sum(X_diag3[i][j] * q[j] for j in range(3)) for i in range(3)]
            p_opt = [2 * int(round((Xq[i] - ap[i]) / 2.0)) + ap[i] for i in range(3)]
            val = _quad_f(S_diag3, p_opt + list(q))
            if val < best_wide:
                best_wide = val
            if all(abs(q[i]) <= 1 for i in range(3)) and val < best_6s:
                best_6s = val
        diag_y_max_err = max(diag_y_max_err, abs(best_6s - best_wide))
    assert diag_y_max_err < 1e-13

    # Sharpness of 4 d_k > sum d_i^{-1} for zero-diagonal X at s=6, Y=I_6 (Q(q=2)=4.0 < Q(q=0)=5.0)
    # and with nonzero diagonal X_{11} = 1/2 already at s=5, Y=I_5 (Q(q=2)=4.0 < Q(q=0)=5.0)
    Y_ce = [[1.0 if i == j else 0.0 for j in range(6)] for i in range(6)]
    X_ce = [[0.0] * 6 for _ in range(6)]
    for j in range(1, 6):
        X_ce[0][j] = X_ce[j][0] = 0.5
    S_ce = build_symplectic_gram(X_ce, Y_ce)
    assert abs(_quad_f(S_ce, [0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0]) - 5.0) < 1e-12
    assert abs(_quad_f(S_ce, [0, 1, 1, 1, 1, 1, 2, 0, 0, 0, 0, 0]) - 4.0) < 1e-12
    Y_ce5 = [[1.0 if i == j else 0.0 for j in range(5)] for i in range(5)]
    X_ce5 = [[0.5 if (i == 0 or j == 0) else 0.0 for j in range(5)] for i in range(5)]
    S_ce5 = build_symplectic_gram(X_ce5, Y_ce5)
    assert abs(_quad_f(S_ce5, [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]) - 5.0) < 1e-12
    assert abs(_quad_f(S_ce5, [1, 1, 1, 1, 1, 2, 0, 0, 0, 0]) - 4.0) < 1e-12

    out["shifted"] = dict(
        max_dup_err=max_dup_err,
        min_gap_exp=min_gap_exp,
        max_odd_theta=max_odd_theta,
        shifted_e2e=shifted_e2e,
        decoupled_130d=decoupled_res,
        shrunk_k3_err=err_shrunk_k3,
        fredman_err=err_fredman,
        hs_dec_err=err_hs_dec,
        hs_s4_min_piv=min_piv4,
        hs_err=err_hs6,
        hs_min_piv=min_piv6,
        escape=escape_res,
        diag_y_collapse_err=diag_y_max_err,
    )

    # ------------------------------------------------------------------
    # [Sec. 3-4] Thm 4.3(3) Shared-Arc d=1 Stage-1 -> 120d Stage-2 (Skewed s=3 & Omega_2 s=4)
    #        + RAM Compression Factors + Honest Matched a=0 Anchor Speedups
    # ------------------------------------------------------------------
    rng_arc = random.Random(2026099 + 200)
    getcontext().prec = 75 if fast_witness else 120
    pi_d = _cached_pi_decimal(getcontext().prec + 12)
    arc_cases = [
        ("Skewed diag(1, 50, 2500) (s=3)",
         [[0.25, 0.5, -0.3], [0.5, -0.1, 0.4], [-0.3, 0.4, 0.2]],
         [[1.0, 0.0, 0.0], [0.0, 50.0, 0.0], [0.0, 0.0, 2500.0]],
         (9, 2, 1) if fast_witness else (13, 3, 2)),
        ("Cascading-Zero Omega_2 (s=4)",
         [[0.0, 0.5, 0.0, 0.0], [0.5, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.25], [0.0, 0.0, 0.25, 0.0]],
         [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)],
         (10, 10, 10, 10)),
    ]
    arc_results = {}
    for cname, Xb, Yb, blim in arc_cases:
        s = len(Yb)
        N2 = 1 << s
        AX = [[0.0] * s for _ in range(s)]
        AY = [[0.0] * s for _ in range(s)]
        for i in range(s):
            AX[i][i] = rng_arc.gauss(0.0, 0.08 * math.sqrt(2.0))
            AY[i][i] = rng_arc.gauss(0.0, 0.02 * math.sqrt(2.0))
            for j in range(i + 1, s):
                AX[i][j] = AX[j][i] = rng_arc.gauss(0.0, 0.08)
                AY[i][j] = AY[j][i] = rng_arc.gauss(0.0, 0.02)
        if fast_witness and s >= 4:
            continue
        X_dec = [[Decimal(str(Xb[i][j])) + Decimal(str(round(AX[i][j], 6))) for j in range(s)] for i in range(s)]
        Y_dec = [[Decimal(str(Yb[i][j])) + Decimal(str(round(AY[i][j], 6))) for j in range(s)] for i in range(s)]
        v0 = [None] * N2
        da_dec = [Decimal(0)] * N2
        min_gap_a = float("inf")
        for a in range(N2):
            cands = sorted(
                (_quad_dec(Y_dec, [Decimal(n[i]) + (Decimal("0.5") if ((a >> i) & 1) else Decimal(0)) for i in range(s)]),
                 [Decimal(n[i]) + (Decimal("0.5") if ((a >> i) & 1) else Decimal(0)) for i in range(s)])
                for n in product(range(-2, 3), repeat=s)
            )
            da_dec[a], v0[a] = cands[0]
            for qv, v in cands[1:]:
                if any(v[i] != -v0[a][i] for i in range(s)):
                    min_gap_a = min(min_gap_a, float(qv - da_dec[a]))
                    break
        qX_dec = [_quad_dec(X_dec, v0[a]) for a in range(N2)]
        J_lo_a = max(6, math.ceil(math.log2(16.0 / min_gap_a)))
        J_hi_a = max(J_lo_a + 3, math.ceil(math.log2((90.0 if fast_witness else 130.0) / min_gap_a)))
        hints_arc, min_mod_a = shared_arc_scalar_sign_lock(da_dec, qX_dec, J_lo_a, n_steps_ray=24 if fast_witness else 48)
        g_hi = [None] * N2
        g_hi[0] = (Decimal(1), Decimal(0))
        sc_top = Decimal(1 << J_hi_a)
        for a in range(1, N2):
            cv, sv = _dec_cos_sin(pi_d * sc_top * qX_dec[a])
            g_hi[a] = (2 * cv, 2 * sv)
        ex_cut_a = Decimal("-190") if fast_witness else Decimal("-290")
        for j_lvl in range(J_hi_a - 1, -1, -1):
            sc2 = Decimal(1 << (j_lvl + 1))
            g_nxt = [None] * N2
            for a in range(N2):
                acc = (Decimal(0), Decimal(0))
                for c in range(N2):
                    gap = da_dec[a ^ c] + da_dec[c] - da_dec[a]
                    ex = -pi_d * sc2 * gap
                    if ex < ex_cut_a:
                        continue
                    w = ex.exp()
                    pc = _dec_cmul(g_hi[a ^ c], g_hi[c])
                    acc = _dec_cadd(acc, (w * pc[0], w * pc[1]))
                hint = (hints_arc[j_lvl][a] if j_lvl <= J_lo_a
                        else (1.0 + 0j if a == 0 else 2.0 * cmath.exp(1j * float((Decimal(1 << j_lvl) * qX_dec[a]) % Decimal(2)) * math.pi)))
                g_nxt[a] = _dec_csqrt_locked(acc, hint)
            g_hi = g_nxt
        check_cosets = range(N2) if s == 3 else (0, 15)
        max_ea = Decimal(0)
        for a in check_cosets:
            tot = (Decimal(0), Decimal(0))
            if s == 3:
                for n in product(*[range(-b, b + 1) for b in blim]):
                    v = [Decimal(n[i]) + (Decimal("0.5") if ((a >> i) & 1) else Decimal(0)) for i in range(s)]
                    ex = -pi_d * (_quad_dec(Y_dec, v) - da_dec[a])
                    if ex < ex_cut_a:
                        continue
                    tot = _dec_cadd(tot, _dec_cexp(ex, pi_d * _quad_dec(X_dec, v)))
            else:
                # Exact even symmetry v <-> -v cuts the 120-digit brute-force sphere check in half with zero approximation
                for n0 in range(0, 11):
                    v0c = Decimal(n0) + (Decimal("0.5") if (a & 1) else Decimal(0))
                    r0_sq = float(v0c * v0c)
                    if r0_sq > 98.0:
                        continue
                    for n1 in range(-10, 11):
                        v1c = Decimal(n1) + (Decimal("0.5") if ((a >> 1) & 1) else Decimal(0))
                        if v0c == 0 and v1c < 0:
                            continue
                        r1_sq = r0_sq + float(v1c * v1c)
                        if r1_sq > 98.0:
                            continue
                        b2 = int(math.sqrt(max(0.0, 98.0 - r1_sq))) + 1
                        for n2 in range(-b2, b2 + 1):
                            v2c = Decimal(n2) + (Decimal("0.5") if ((a >> 2) & 1) else Decimal(0))
                            if v0c == 0 and v1c == 0 and v2c < 0:
                                continue
                            r2_sq = r1_sq + float(v2c * v2c)
                            if r2_sq > 98.0:
                                continue
                            b3 = int(math.sqrt(max(0.0, 98.0 - r2_sq))) + 1
                            for n3 in range(-b3, b3 + 1):
                                v3c = Decimal(n3) + (Decimal("0.5") if ((a >> 3) & 1) else Decimal(0))
                                if v0c == 0 and v1c == 0 and v2c == 0 and v3c < 0:
                                    continue
                                v = [v0c, v1c, v2c, v3c]
                                ex = -pi_d * (_quad_dec(Y_dec, v) - da_dec[a])
                                if ex < Decimal("-285"):
                                    continue
                                term = _dec_cexp(ex, pi_d * _quad_dec(X_dec, v))
                                mult = Decimal(1) if (v0c == 0 and v1c == 0 and v2c == 0 and v3c == 0) else Decimal(2)
                                tot = _dec_cadd(tot, (mult * term[0], mult * term[1]))
            ea = _dec_cabs((g_hi[a][0] - tot[0], g_hi[a][1] - tot[1]))
            if ea > max_ea:
                max_ea = ea
        assert max_ea < (Decimal("1e-55") if fast_witness else Decimal("1e-114"))
        arc_results[cname] = (float(max_ea), min_mod_a)

    # Certified Stage-1 RAM Compression (Thm 4.3(3) & App. D.3(3)) at ranks s_sub in {10, 11, 12}:
    # Uses the exact proved R_bc = 4.0, R_an^(2) = 13.4, p_fail = 0.001 / (M K) deterministic
    # angular-good-event Jensen + Harnack formula (zero Markov / independent-factor assumption!).
    ram_compression = {}
    R_bc = 4.0
    R_an_ray2 = 13.4
    C_harn_bc = (R_bc + 2.0) / (R_bc - 2.0)  # = 3.0 on |h| <= 2 inside R_bc = 4.0
    for mode_r, r1 in (("k2", 10), ("k2", 11), ("k3", 10), ("k3", 12)):
        _, info_s1 = unified_inner_bits(r1, 64.0, mode_r, metric="wunit", shrunk_k3=False, return_info=True)
        P_s1 = info_s1["P_s1"]
        J_s1 = info_s1["J"]
        M_s1 = info_s1["M"]
        K_s1 = info_s1["K"]
        d_s1 = math.ceil((P_s1 + 20.0) / math.log2(14.4 / 2.08))
        # Certified Stage-1 RAM Compression (Thm 4.3(3)) in binary GiB (1024^3 bytes)
        naive_gb = (3 * (1 << r1) * d_s1 * 2 * math.ceil(P_s1 / 8.0)) / (1024 ** 3)
        # App. D.3(3) deterministic angular-good-event bound on R_bc = 4.0 inside D(1, 13.4):
        Q_0_arc = info_s1["Q0"] + _cached_shell_log2_E(r1, 0.10 * MU_SQ)
        N_bc = Q_0_arc * math.log(2.0) / math.log(R_an_ray2 / R_bc)
        N_tot_arc = (1 << (r1 + 1)) * J_s1 * N_bc
        p_fail_arc = 0.001 / (M_s1 * K_s1)
        delta_ang_arc = (math.pi * p_fail_arc) / (48.0 * N_tot_arc)
        # -log2 |g(h)| <= C_harn_bc * Q_0 + N_bc * log2(3 pi / (4 delta_ang)) + Q_0
        Q_arc_bits = (C_harn_bc + 1.0) * Q_0_arc + N_bc * math.log2((3.0 * math.pi) / (4.0 * delta_ang_arc))
        factor_arc = max(1.0, Q_arc_bits / info_s1["Qc0"])
        P_arc = P_s1 * factor_arc
        ram_arc = 4 * (1 << r1) * 2 * math.ceil(P_arc / 8.0)
        ram_vr = (1 << (r1 + 2)) * (r1 + 1) * 8 if mode_r == "k2" else (1 << (2 * r1)) * (r1 + 1) * 4
        # Full P_arc-bit certified branch hints for BOTH unshifted and shifted tables: 2 * 2^s * J * 2 * ceil(P_arc / 8) bytes
        ram_hints = 2 * (1 << r1) * J_s1 * 2 * math.ceil(P_arc / 8.0)
        arc_gb = (ram_arc + ram_vr + ram_hints) / (1024 ** 3)
        comp = naive_gb / arc_gb
        assert comp > 500.0
        ram_compression[(mode_r, r1)] = (naive_gb, arc_gb, comp)

    # Honest apples-to-apples a=0 vs nonzero-coset W_unit ratio (same metric W_unit!)
    qpt_a0_vs_nonzero_wunit = {}
    qpt_a0_y_vs_wunit = {}
    for s_chk in (16, 41, 210):
        M_c, J_c = 1000, 3 * s_chk + 40
        K_c = math.ceil(J_c * math.log(2.0) / math.log(16.0 / 15.0))
        q_w_all = exact_qpt_wunit_metric(s_chk, 0, M_c, K_c, J_c, zero_coset_only=False)
        q_w_z = exact_qpt_wunit_metric(s_chk, 0, M_c, K_c, J_c, zero_coset_only=True)
        q_y_z = exact_tight_zero_coset_Qpt(s_chk, 0, M_c, K_c, J_c)
        qpt_a0_vs_nonzero_wunit[s_chk] = q_w_all / q_w_z
        qpt_a0_y_vs_wunit[s_chk] = q_y_z / q_w_z
    assert qpt_a0_vs_nonzero_wunit[16] > 5.0 and qpt_a0_vs_nonzero_wunit[41] > 4.4 and qpt_a0_vs_nonzero_wunit[210] > 3.7

    first_arc = arc_results["Skewed diag(1, 50, 2500) (s=3)"]
    out["shared_arc"] = dict(
        shared_arc_err=first_arc[0],
        shared_arc_min_mod=first_arc[1],
        arc_results=arc_results,
        ram_compression=ram_compression,
        a0_qpt_ratios=qpt_a0_vs_nonzero_wunit,
        a0_y_vs_wunit=qpt_a0_y_vs_wunit,
    )

    # ------------------------------------------------------------------
    # [Sec. 3] Thm 3.3(1) Signed Path-Laplacian O(s^2) on unperturbed diagonal Y (k=3)
    #        Explicitly decomposes total gain into:
    #        (i) pure integer-q Signed Path-Laplacian geometry gain (IDENTICAL mod-2r envelope)
    #        (ii) combined gain with diagonal product envelope (O(s) vs O(s log s))
    # ------------------------------------------------------------------
    multidim_qpt_speedups = {}
    multidim_qpt_same_env = {}
    for s_c in (10, 41, 210):
        J_c = max(40, 3 * s_c + 20)
        q_base = exact_tight_level_Qpt(s_c, 0, 1200, 400, J_c, K_Y=0.5 * s_c, lam1_sq=MU_SQ, tau_min=16.0 / 15.0)
        q_pl_same = exact_qpt_signed_path_laplacian(s_c, 0, 1200, 400, J_c, tau_min=16.0 / 15.0, use_diag_envelope=False)
        q_pl_diag = exact_qpt_signed_path_laplacian(s_c, 0, 1200, 400, J_c, tau_min=16.0 / 15.0, use_diag_envelope=True)
        multidim_qpt_same_env[s_c] = (q_base, q_pl_same, q_base / q_pl_same)
        multidim_qpt_speedups[s_c] = (q_base, q_pl_diag, q_base / q_pl_diag)
    assert multidim_qpt_same_env[10][2] > 3.5 and multidim_qpt_same_env[41][2] > 10.0 and multidim_qpt_same_env[210][2] > 40.0
    assert multidim_qpt_speedups[10][2] > 6.9 and multidim_qpt_speedups[41][2] > 25.0 and multidim_qpt_speedups[210][2] > 130.0

    # Closed-form lattice-scaling comparisons on mu^2-normalized E_8 (s=8) & Leech Lambda_24 (s=24)
    # Gram metrics (lam_1^2(Y) = sqrt(3)/2, SAME universal mod-2r envelope; NOT claimed as Siegel F_s with X=0!)
    unimod_speedups = {}
    for name, s_u, C_B_u, bf_u in (("E_8", 8, 2.0 / MU_SQ, math.sqrt(8.0) * 2.0 / MU_SQ),
                                   ("Leech", 24, 4.0 / MU_SQ, math.sqrt(24.0) * 4.0 / MU_SQ)):
        q_base_0 = exact_tight_zero_coset_Qpt(s_u, 0, 1200, 400, 80)
        q_pl_0 = exact_qpt_zero_coset_integer_B(s_u, 0, 1200, 400, 80, C_B_u, 0.5, bf_u)
        unimod_speedups[name] = (q_base_0, q_pl_0, q_base_0 / q_pl_0)
    assert unimod_speedups["E_8"][2] > 5.6 and unimod_speedups["Leech"][2] > 5.9

    # Explicit D_4 counterexample confirming Thm 3.3(1) requires diagonal Y:
    v0_d4 = [-0.5, -0.5, -1.0, -0.5]
    ba_v0_d4 = v0_d4[2] ** 2 + (v0_d4[0] - v0_d4[1]) ** 2 + (v0_d4[1] - v0_d4[3]) ** 2
    assert abs(ba_v0_d4 - 1.0) < 1e-12

    out["multidim"] = dict(
        diag_y_qpt=multidim_qpt_speedups,
        diag_y_qpt_same_env=multidim_qpt_same_env,
        unimod_a0=unimod_speedups,
        d4_counterexample_val=ba_v0_d4,
    )

    # ------------------------------------------------------------------
    # [Sec. 4-5] Thm 4.1 Exact 120-digit Low-Scale FWHT on an actual Siegel-reduced Omega in F_4
    #        (actual coset distances d_a(Y) and actual 120-digit theta values g_a at real tau=16 & complex tau_c)
    #        & Thm 5.2(2) Minkowski-Signed Dense Non-Orthogonal Siegel #Max-Cut (s=4..12 + 80d theta_1)
    # ------------------------------------------------------------------
    getcontext().prec = 120
    pi_d = _cached_pi_decimal(132)
    X_fw4 = [
        [Decimal("0.20"), Decimal("-0.35"), Decimal("0.15"), Decimal("-0.25")],
        [Decimal("-0.35"), Decimal("-0.10"), Decimal("0.30"), Decimal("0.20")],
        [Decimal("0.15"), Decimal("0.30"), Decimal("0.25"), Decimal("-0.40")],
        [Decimal("-0.25"), Decimal("0.20"), Decimal("-0.40"), Decimal("0.10")],
    ]
    Y_fw4 = [
        [Decimal("1.10"), Decimal("0.15"), Decimal("-0.10"), Decimal("0.08")],
        [Decimal("0.15"), Decimal("1.25"), Decimal("0.12"), Decimal("-0.11")],
        [Decimal("-0.10"), Decimal("0.12"), Decimal("1.35"), Decimal("0.14")],
        [Decimal("0.08"), Decimal("-0.11"), Decimal("0.14"), Decimal("1.45")],
    ]
    assert _jacobi_sym_eigh([[float(x) for x in row] for row in Y_fw4])[0] > 0.866
    # Compute exact coset distances d_a(Y_fw4) for all 16 cosets of Omega in F_4
    da16 = []
    for a in range(16):
        best_q = None
        for n in product(range(-2, 3), repeat=4):
            v = [Decimal(n[i]) + (Decimal("0.5") if ((a >> i) & 1) else Decimal(0)) for i in range(4)]
            q = _quad_dec(Y_fw4, v)
            if best_q is None or q < best_q:
                best_q = q
        da16.append(best_q)
    c_ang, s_ang = _dec_cos_sin(Decimal("0.73"))
    fwht_errs = {}
    for lbl_t, (tau_re, tau_im) in (
        ("real_tau16", (Decimal(16), Decimal(0))),
        ("complex_tau", (Decimal(16) * (Decimal(1) - Decimal("0.13") * c_ang), Decimal(-16) * Decimal("0.13") * s_ang)),
    ):
        # Evaluate actual 120-digit normalized theta values g_a(0, X_fw4 + i tau_c Y_fw4) for all 16 cosets
        g16 = []
        for a in range(16):
            tot = (Decimal(0), Decimal(0))
            for n in product(range(-3, 4), repeat=4):
                v = [Decimal(n[i]) + (Decimal("0.5") if ((a >> i) & 1) else Decimal(0)) for i in range(4)]
                dq = _quad_dec(Y_fw4, v) - da16[a]
                ex_re = -pi_d * tau_re * dq
                if ex_re < Decimal("-290"):
                    continue
                ex_im = pi_d * (_quad_dec(X_fw4, v) - tau_im * dq)
                tot = _dec_cadd(tot, _dec_cexp(ex_re, ex_im))
            g16.append(tot)
        G_dir = []
        for a in range(16):
            acc = (Decimal(0), Decimal(0))
            for c in range(16):
                gap = da16[a ^ c] + da16[c] - da16[a]
                acc = _dec_cadd(acc, _dec_cmul(_dec_cexp(-pi_d * tau_re * gap, -pi_d * tau_im * gap), _dec_cmul(g16[a ^ c], g16[c])))
            G_dir.append(acc)
        f_un = [_dec_cmul(_dec_cexp(-pi_d * tau_re * da16[c], -pi_d * tau_im * da16[c]), g16[c]) for c in range(16)]
        conv_un = xor_conv_fwht_dec(f_un, f_un)
        G_fwht = [_dec_cmul(_dec_cexp(pi_d * tau_re * da16[a], pi_d * tau_im * da16[a]), conv_un[a]) for a in range(16)]
        err_c = max(_dec_cabs((G_dir[a][0] - G_fwht[a][0], G_dir[a][1] - G_fwht[a][1])) for a in range(16))
        assert err_c < Decimal("1e-95")
        fwht_errs[lbl_t] = float(err_c)

    # Thm 5.2(2) Minkowski-signed dense non-orthogonal Siegel #Max-Cut across s = 4, 6, 8, 10, 12
    # Non-circular Decimal partition-function recovery (uncentered Z_tot without peeking at best_E!)
    getcontext().prec = 80
    pi_mc = _cached_pi_decimal(92)
    rng_mc = random.Random(2026103 + 400)
    mc_ranks = (4, 6) if fast_witness else (4, 6, 8, 10, 12)
    mc_table = {}
    for s_mc in mc_ranks:
        W_mc = [[0] * s_mc for _ in range(s_mc)]
        for i in range(s_mc):
            for j in range(i + 1, s_mc):
                val = rng_mc.choice([-2, -1, 1, 2])
                W_mc[i][j] = W_mc[j][i] = val
        M_W = 2
        beta0 = s_mc + 4
        lam_mc = (s_mc * s_mc + 4 * s_mc) * M_W * beta0 + 2
        u_sgn = [1] * s_mc
        for k in range(s_mc - 1):
            if u_sgn[k] * W_mc[k][k + 1] < 0:
                u_sgn[k + 1] = -1
        Wp = [[u_sgn[i] * W_mc[i][j] * u_sgn[j] for j in range(s_mc)] for i in range(s_mc)]
        assert all(Wp[k][k + 1] >= 0 for k in range(s_mc - 1))
        Y_mc = [[float(lam_mc if i == j else beta0 * Wp[i][j]) for j in range(s_mc)] for i in range(s_mc)]
        X_mc = [[0.0] * s_mc for _ in range(s_mc)]
        off_nz = sum(1 for i in range(s_mc) for j in range(i + 1, s_mc) if abs(Y_mc[i][j]) > 0.0)
        assert off_nz == s_mc * (s_mc - 1) // 2
        rho_dd = max(2.0 * sum(abs(Y_mc[k][j]) for j in range(s_mc) if j != k) / Y_mc[k][k] for k in range(s_mc))
        evals_mc = _jacobi_sym_eigh(Y_mc)
        assert rho_dd < 0.5 and evals_mc[0] > 1.5
        S_mc = build_symplectic_gram(X_mc, Y_mc)
        s_diff = max(abs(S_mc[i][j] - (1.0 if i == j else 0.0)) for i in range(2 * s_mc) for j in range(2 * s_mc))
        assert s_diff > lam_mc - 2.0
        best_E = 10 ** 9
        cnt_min = 0
        alpha_d = (pi_mc * Decimal(beta0)) / Decimal(2)
        Z_uncentered = Decimal(0)
        for mask in range(1 << s_mc):
            sig = [1 if ((mask >> i) & 1) else -1 for i in range(s_mc)]
            E_val = sum(Wp[i][j] * sig[i] * sig[j] for i in range(s_mc) for j in range(i + 1, s_mc))
            Z_uncentered += (-alpha_d * Decimal(E_val)).exp()
            if E_val < best_E:
                best_E = E_val
                cnt_min = 1
            elif E_val == best_E:
                cnt_min += 1
        ln_Z = Z_uncentered.ln()
        rec_E = math.ceil(float(-ln_Z / alpha_d))
        z_ratio = Z_uncentered * (alpha_d * Decimal(rec_E)).exp()
        rec_ising_cnt = int(z_ratio.to_integral_value(rounding="ROUND_HALF_EVEN"))
        assert rec_E == best_E and rec_ising_cnt == cnt_min and (rec_ising_cnt % 2 == 0)
        # Unordered cuts #MaxCut(W) = (1/2) #IsingMin(W) = round(g_1) / 2 by sigma <-> -sigma symmetry
        rec_maxcut_cnt = rec_ising_cnt // 2
        assert 2 * rec_maxcut_cnt == cnt_min
        mc_table[s_mc] = (rec_E, rec_ising_cnt, float(z_ratio - Decimal(rec_ising_cnt)), evals_mc[0], rho_dd)

    # Direct 80-digit Decimal theta_1(0, i Y') evaluation at s = 4 over ALL m in {-2,-1,0,1}^4 (256 points incl. out-of-HC shells!)
    # Plus rigorous infinite-shell analytic tail upper bound exp(-pi*lam/2) * (2.01)^s < 1/16.
    getcontext().prec = 80
    pi_d = _cached_pi_decimal(92)
    ln2_d = Decimal(2).ln()
    s4 = 4
    W4 = [[0, 1, -2, 1], [1, 0, 2, -1], [-2, 2, 0, 2], [1, -1, 2, 0]]
    u4 = [1, 1, 1, 1]
    for k in range(s4 - 1):
        if u4[k] * W4[k][k + 1] < 0:
            u4[k + 1] = -1
    W4_p = [[u4[i] * W4[i][j] * u4[j] for j in range(s4)] for i in range(s4)]
    beta0_d = Decimal(s4 + 4)
    lam4_d = Decimal((s4 * s4 + 4 * s4) * 2 * (s4 + 4) + 2)
    Y4_mc = [[(lam4_d if i == j else beta0_d * Decimal(W4_p[i][j])) for j in range(s4)] for i in range(s4)]
    half = Decimal("0.5")
    base_shift = pi_d * lam4_d * Decimal(s4) / Decimal(4)
    hc_sum = Decimal(0)
    out_sum = Decimal(0)
    max_hc_q = Decimal(0)
    min_out_q = Decimal("1e99")
    for m in product((-2, -1, 0, 1), repeat=s4):
        v = [Decimal(m[i]) + half for i in range(s4)]
        qv = _quad_dec(Y4_mc, v)
        if all(x in (-1, 0) for x in m):
            if qv > max_hc_q:
                max_hc_q = qv
            hc_sum += (base_shift - pi_d * qv).exp()
        else:
            if qv < min_out_q:
                min_out_q = qv
            ex_out = base_shift - pi_d * qv
            if ex_out > Decimal("-4000"):
                out_sum += ex_out.exp()
    theta_scaled_total = hc_sum + out_sum
    alpha4_d = pi_d * beta0_d / Decimal(2)
    ln_th = theta_scaled_total.ln()
    rec_E4 = math.ceil(float(-ln_th / alpha4_d))
    z_ratio4 = theta_scaled_total * (alpha4_d * Decimal(rec_E4)).exp()
    rec_cnt4 = int(z_ratio4.to_integral_value(rounding="ROUND_HALF_EVEN"))
    e4_vals = [sum(W4[i][j] * (1 if ((mask >> i) & 1) else -1) * (1 if ((mask >> j) & 1) else -1)
                   for i in range(s4) for j in range(i + 1, s4)) for mask in range(1 << s4)]
    true_E4 = min(e4_vals)
    true_cnt4 = sum(1 for e in e4_vals if e == true_E4)
    gap_out = min_out_q - max_hc_q
    tail_bits_s4 = float(pi_d * gap_out / ln2_d)
    # Rigorous infinite-shell analytic tail upper bound for Z_out * exp(alpha * E_min)
    inf_tail_bound = (-pi_d * lam4_d / Decimal(2)).exp() * (Decimal("2.01") ** s4)
    inf_tail_bits_s4 = float(-inf_tail_bound.ln() / ln2_d)
    assert out_sum * (alpha4_d * Decimal(true_E4)).exp() <= inf_tail_bound < Decimal(1) / Decimal(16)
    assert rec_E4 == true_E4 and rec_cnt4 == true_cnt4 and gap_out > lam4_d
    assert z_ratio4 - Decimal(true_cnt4) < Decimal("0.125")

    getcontext().prec = old_prec_ext
    out["fwht_maxcut"] = dict(
        fwht_real_err=fwht_errs["real_tau16"],
        fwht_complex_err=fwht_errs["complex_tau"],
        maxcut_s6=mc_table[6][:3],
        maxcut_table=mc_table,
        theta1_s4_80d=(rec_E4, rec_cnt4, float(gap_out), float(lam4_d), tail_bits_s4, inf_tail_bits_s4),
    )

    return out
