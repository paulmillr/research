"""Mandatory formula & boundary stress tests (HS Schur, H_a^{cent}, h_sh, Kronecker, mod-2, F_s^{rel})."""
import cmath
from decimal import Decimal, getcontext
from fractions import Fraction
from itertools import product
import math
import random

from ._math import blichfeldt_rho_upper, exact_shell_log2_E
from .core import (
    brute_theta_exact_f,
    cholesky_f,
    circle_cauchy_sqrt_extract,
    compute_voronoi_relevant_f,
    coset_min_and_lam1_f,
    fast_mod4_near_ties_f,
    fft_radix2,
    make_goe_matrix,
    ps_eval,
    ps_sqrt_raw,
    quad_form_f,
    solve_k2_tiebreak_circle_fft,
    voronoi_gap_cert_f,
)
from .wunit import (
    _cached_shell_log2_E as _upg_cached_shell,
    _solve_tau_circle_fft_node_d,
    build_scale_flattened_metric_d,
    coset_min_voronoi_d,
    greedy_successive_minima_from_vr_d,
    solve_k2_ky_free,
)
from .cartan_costs import (
    exact_tight_level_Qpt,
    solve_wider_disk_factored_node,
)
from .derand import build_kronecker_delta_y_dec
from .shifted import (
    _barycentric_weights_at_zero_dec,
    _build_W_unit_dec,
    _cached_pi_decimal,
    _compute_vr_dec,
    _jacobi_sym_eigh,
    _mat_inv_dec,
    _quad_dec,
    _quad_f,
    brute_normalized_shifted_dec,
    find_shifted_coset_mins_dec,
    solve_shifted_zero_oracle,
    stage1_shifted_circle_fft,
)
from .multidim_costs import _cached_shell_log2_E as _ext_cached_shell


def verify_formula_stress_regressions(rng, mu_sq):
    old_p_f = getcontext().prec
    getcontext().prec = 55
    try:
        return _verify_formula_stress_regressions_impl(rng, mu_sq)
    finally:
        getcontext().prec = old_p_f


def _verify_formula_stress_regressions_impl(rng, mu_sq):
    # Regression 12 (Round-7 mandatory formula stress tests & code regressions):
    # (12a) App E.3 real-HS coercive square completion & exact Schur-complement decay rate c_HS
    #       Tests all 4 counterexamples: Y=[[1,5],[5,100]] (gamma=5), Y=[[0.1,0.2],[0.2,1]] (gamma=0.2),
    #       complex-phase HS Y=2*I_2 (beta=1 -> c_HS=1/2) & Y=10*I_2 (beta=5 -> c_HS=1/2 < lam_min(Y_eff)=5),
    #       and Y=2*I_2 (beta=1/2 -> c_HS=3/4).
    for (y11, y12, y22) in ((1.0, 5.0, 100.0), (0.1, 0.2, 1.0)):
        gam = abs(y12)
        sgn_ab = -1.0 if y12 > 0 else 1.0  # +2*gam*a*b -> (a - b), -2*gam*a*b -> (a + b)
        # Verify diagonal blocks strictly increase: y11 + gam > y11, y22 + gam > y22
        assert (y11 + gam) > y11 > 0.0 and (y22 + gam) > y22 > 0.0
        # Verify exact coercive square-completion identity on asymmetric (a, b, t)
        a_hs, b_hs, t_hs = 1.3, -0.7, 0.45
        lhs_hs = y11 * a_hs * a_hs + 2.0 * y12 * a_hs * b_hs + y22 * b_hs * b_hs + (t_hs - math.sqrt(gam) * (a_hs + sgn_ab * b_hs)) ** 2
        rhs_hs = t_hs * t_hs - 2.0 * math.sqrt(gam) * t_hs * (a_hs + sgn_ab * b_hs) + (y11 + gam) * a_hs * a_hs + (y22 + gam) * b_hs * b_hs
        assert abs(lhs_hs - rhs_hs) < 1e-13
        # Verify exact Schur complement S_Y = (1 + u_Y^T Y^{-1} u_Y)^{-1} > 0
        det_y = y11 * y22 - y12 * y12
        u0_y, u1_y = math.sqrt(gam), sgn_ab * math.sqrt(gam)
        uYi_u = (y22 * u0_y * u0_y - 2.0 * y12 * u0_y * u1_y + y11 * u1_y * u1_y) / det_y
        S_Y_val = 1.0 / (1.0 + uYi_u)
        assert 0.0 < S_Y_val <= 1.0
        # Verify joint min_v E_Y(v, t_R) == S_Y * t_R^2
        y_aug_11, y_aug_22 = y11 + gam, y22 + gam
        v_opt_0 = (u0_y * t_hs) / y_aug_11
        v_opt_1 = (u1_y * t_hs) / y_aug_22
        e_min_y = t_hs * t_hs - 2.0 * t_hs * (u0_y * v_opt_0 + u1_y * v_opt_1) + y_aug_11 * v_opt_0 * v_opt_0 + y_aug_22 * v_opt_1 * v_opt_1
        assert abs(e_min_y - S_Y_val * t_hs * t_hs) < 1e-13

    for (y_sc, beta_hs, exp_c_hs) in ((2.0, 1.0, 0.5), (10.0, 5.0, 0.5), (2.0, 0.5, 0.75)):
        # U_X = sqrt(beta/2) * [1; 1], S_X = 1 - U_X^T Y^{-1} U_X = 1 - beta / y_sc
        c_hs_val = 1.0 - beta_hs / y_sc
        assert abs(c_hs_val - exp_c_hs) < 1e-15 and 0.0 < c_hs_val <= 1.0
        # Check complex strip lower bound E_X(v, t_R, t_I) >= (c_HS/2) t_R^2 - (4/c_HS) t_I^2
        u_x = math.sqrt(beta_hs / 2.0)
        for (tR, tI) in ((1.7, 0.15), (-2.3, 0.25)):
            # min_v E_X = tR^2 - tI^2 - (tR - tI)^2 * (U_X^T Y^{-1} U_X)
            a_x = beta_hs / y_sc
            e_min_x = tR * tR - tI * tI - ((tR - tI) ** 2) * a_x
            lb_x = 0.5 * c_hs_val * (tR ** 2) - (4.0 / c_hs_val) * (tI ** 2)
            assert e_min_x >= lb_x - 1e-14

    # (12b) Shared-Arc second Blaschke term at exact 7c point (R=14.4, theta=pi/6, delta=0.01, h=2 e^{i theta}, z=e^{i(theta+delta)})
    R_bl = 14.4
    th_bl = math.pi / 6.0
    h_bl = 2.0 * cmath.exp(1j * th_bl)
    z_bl = 1.0 * cmath.exp(1j * (th_bl + 0.01))
    bl_log_deriv = abs(1.0 / (h_bl - z_bl) + z_bl.conjugate() / (R_bl * R_bl - z_bl.conjugate() * h_bl))
    assert abs(z_bl.conjugate() / (R_bl * R_bl - z_bl.conjugate() * h_bl)) < 1.0 / 75.0
    assert bl_log_deriv <= 1.0 / abs(h_bl - z_bl) + 1.0 / 75.0
    assert (1.0 / 7.0 + 1.0 / 30.0 + 1.0 / 100.0) < 0.25  # superseded by R_bc=4.0 bound 985/4200 < 1/4 in (13c)

    # (12c) Exact Fraction voronoi_gap_cert_f on well-conditioned near-tie [[1e12, 1e-9], [1e-9, 1e12]]
    Y_7d2 = [[1e12, 1e-9], [1e-9, 1e12]]
    D_7d2, v0_7d2, _ = coset_min_and_lam1_f(Y_7d2)
    vr_7d2 = compute_voronoi_relevant_f(Y_7d2)
    gap_7d2, _, _ = voronoi_gap_cert_f(Y_7d2, D_7d2, v0_7d2, vr_7d2)
    assert abs(gap_7d2 - 1e-9) <= 1e-15 * 1e-9, f"7d A2 gap cancellation regression failed: {gap_7d2}"

    # (12d) High caller Decimal precision (4005 > 4000) in coset_min_voronoi_d + exact prec restoration
    saved_p_7d = getcontext().prec
    try:
        getcontext().prec = 4005
        _, _, lam_4005, vr_4005, _, _ = coset_min_voronoi_d([[Decimal(2), Decimal(0)], [Decimal(0), Decimal(3)]])
        assert lam_4005 == Decimal(2) and getcontext().prec == 4005
        # Verify solve_k2_tiebreak_circle_fft restores arbitrary caller precision (prec=37)
        getcontext().prec = 37
        rng_p37 = random.Random(70037)
        DX_37 = make_goe_matrix(2, rng_p37, 0.04)
        DY_37 = make_goe_matrix(2, rng_p37, 0.01)
        solve_k2_tiebreak_circle_fft([[0.1, 0.05], [0.05, -0.1]], [[1.2, 0.1], [0.1, 1.3]], DX_37, DY_37, M_cheb=4, d_ord=8)
        assert getcontext().prec == 37, f"solve_k2_tiebreak_circle_fft leaked prec={getcontext().prec}"
    finally:
        getcontext().prec = saved_p_7d

    # (12e) Exact ellipsoid brute_normalized_shifted_dec on sheared SPD Y=[[1,10],[10,101]] (U=[[1,-10],[0,1]], U^T Y U = I_2)
    Y_sh7 = [[Decimal(1), Decimal(10)], [Decimal(10), Decimal(101)]]
    X_sh7 = [[Decimal("0.1"), Decimal(0)], [Decimal(0), Decimal("0.2")]]
    u_sh7 = [Decimal("0.15"), Decimal("-0.25")]
    w_sh7 = [Decimal("0.3"), Decimal("-0.4")]
    g_sh7 = brute_normalized_shifted_dec(X_sh7, Y_sh7, u_sh7, w_sh7)
    # Transform by unimodular U=[[1,-10],[0,1]] -> Y'=I_2, X'=U^T X U, u'=U^T u, w'=U^T w (same cosets mod 2 since 10 is even!)
    U_7 = [[Decimal(1), Decimal(-10)], [Decimal(0), Decimal(1)]]
    Y_tr7 = [[Decimal(1), Decimal(0)], [Decimal(0), Decimal(1)]]
    X_tr7 = [[sum(U_7[p][i] * X_sh7[p][q] * U_7[q][j] for p in range(2) for q in range(2)) for j in range(2)] for i in range(2)]
    u_tr7 = [sum(U_7[p][i] * u_sh7[p] for p in range(2)) for i in range(2)]
    w_tr7 = [sum(U_7[p][i] * w_sh7[p] for p in range(2)) for i in range(2)]
    g_tr7 = brute_normalized_shifted_dec(X_tr7, Y_tr7, u_tr7, w_tr7)
    assert max(abs(g_sh7[a] - g_tr7[a]) for a in range(4)) < 1e-13

    # (12f) App D.3 centered holomorphic prefactor H_a^{cent}(zeta) with w(zeta)=-Y(zeta) t' + zeta L_W^T a_w
    #       on 7d's HKZ family (R_ii=1, R_ij=-0.5, s=2..8) and worst-case box t'=(-0.5, 0.5, ..., 0.5):
    #       verify BOTH forms of (1/pi) ln c_{k,a}^{cent} agree to < 1e-12 AND |ln c_{k,a}^{cent}| < 1.0 = O(1)!
    rng_cent = random.Random(70010)
    for s_c in range(2, 9):
        R_c = [[1.0 if i == j else (-0.5 if i < j else 0.0) for j in range(s_c)] for i in range(s_c)]
        Y_c = [[sum(R_c[k][i] * R_c[k][j] for k in range(s_c)) for j in range(s_c)] for i in range(s_c)]
        Y_cd = [[Decimal(repr(x)) for x in row] for row in Y_c]
        _, _, _, vr_cd, _, _ = coset_min_voronoi_d(Y_cd)
        _, _, _, _, _, L_W_cd, W_cd = build_scale_flattened_metric_d(Y_cd, vr_cd)
        L_Wc = [[float(x) for x in row] for row in L_W_cd]
        sig_yc = 1.0 / (4.0 * (s_c + 2.0) * (2.0 * math.sqrt(2.0 * s_c) + 6.0))
        AY_c = make_goe_matrix(s_c, rng_cent, sig_yc)
        M1_c = [[sum(AY_c[i][k] * L_Wc[k][j] for k in range(s_c)) for j in range(s_c)] for i in range(s_c)]
        DY_c = [[sum(L_Wc[k][i] * M1_c[k][j] for k in range(s_c)) for j in range(s_c)] for i in range(s_c)]
        aw_c = [rng_cent.gauss(0.0, sig_yc / math.sqrt(2.0)) for _ in range(s_c)]
        Dw_c = [sum(L_Wc[k][i] * aw_c[k] for k in range(s_c)) for i in range(s_c)]
        tp_c = [(-0.5 if i == 0 else 0.5) for i in range(s_c)]
        zk_c = 0.25
        # Verify exact algebraic cancellation: for any v = u + t',
        # (v^T Y_k v + 2 v^T w_k) - (-t'^T Y t' - zk (t'^T DY t' - 2 t'^T Dw)) == u^T Y_k u + 2 zk u^T Dw
        Yk_c = [[Y_c[i][j] + zk_c * DY_c[i][j] for j in range(s_c)] for i in range(s_c)]
        wk_c = [-sum(Yk_c[i][j] * tp_c[j] for j in range(s_c)) + zk_c * Dw_c[i] for i in range(s_c)]
        n_bab_c = [0] * s_c
        for i in range(s_c - 1, -1, -1):
            sh_c = sum(R_c[i][j] * (n_bab_c[j] - tp_c[j]) for j in range(i + 1, s_c))
            n_bab_c[i] = round(tp_c[i] - sh_c / R_c[i][i])
        u0_c = [n_bab_c[i] - tp_c[i] for i in range(s_c)]
        v0_c = [float(n_bab_c[i]) for i in range(s_c)]
        lhs_c = (
            quad_form_f(Yk_c, v0_c)
            + 2.0 * sum(v0_c[i] * wk_c[i] for i in range(s_c))
            + quad_form_f(Y_c, tp_c)
            + zk_c * (quad_form_f(DY_c, tp_c) - 2.0 * sum(tp_c[i] * Dw_c[i] for i in range(s_c)))
        )
        rhs_c = quad_form_f(Yk_c, u0_c) + 2.0 * zk_c * sum(u0_c[i] * Dw_c[i] for i in range(s_c))
        assert abs(lhs_c - rhs_c) < 1e-12
        # Centered variational bound |ln c_{k,a}^{cent}| <= pi * |zk (u0^T DY u0 + 2 u0^T Dw)| < 1.0 = O(1)
        ln_c_cent_ub = math.pi * zk_c * abs(quad_form_f(DY_c, u0_c) + 2.0 * sum(u0_c[i] * Dw_c[i] for i in range(s_c)))
        assert ln_c_cent_ub < 1.0, f"Centered prefactor blew up at s={s_c}: {ln_c_cent_ub}"
        # Check BOTH sides of the variational sandwich q_0(u_0) - q_k(u_0) <= d_0 - d_k <= q_0(u_k) - q_k(u_k)
        # on exact coset minimizers u_0, u_k for s <= 4 (where brute enumeration over {-1,0,1}^s around Babai is exact):
        if s_c <= 4:
            def _q0_fn(u_v):
                return quad_form_f(Y_c, u_v)
            def _qk_fn(u_v):
                return quad_form_f(Yk_c, u_v) + 2.0 * zk_c * sum(u_v[i] * Dw_c[i] for i in range(s_c))
            cand_u = [[n_bab_c[i] + dn[i] - tp_c[i] for i in range(s_c)] for dn in product((-1, 0, 1), repeat=s_c)]
            u0_min = min(cand_u, key=_q0_fn)
            uk_min = min(cand_u, key=_qk_fn)
            d0_ex = _q0_fn(u0_min)
            dk_ex = _qk_fn(uk_min)
            lo_sand = _q0_fn(u0_min) - _qk_fn(u0_min)
            hi_sand = _q0_fn(uk_min) - _qk_fn(uk_min)
            assert lo_sand - 1e-12 <= (d0_ex - dk_ex) <= hi_sand + 1e-12, (
                f"Variational sandwich violated at s={s_c}: {lo_sand} <= {d0_ex - dk_ex} <= {hi_sand}"
            )
            assert abs(d0_ex - dk_ex) <= max(abs(lo_sand), abs(hi_sand)) + 1e-12

    # Regression 13 (Round-8 mandatory formula stress tests & ALL 8 code counterexamples):
    # (13a) Shifted Cartan anchor h_sh(z) with prefactor exp(+i pi zeta_k z ||L_W v_*||^2):
    #       Tests 8c (s=1, t'=1/4, v_*=0, B_0=8), 8f (s=1, t'=0.4, v_*=0, B_0=8), and
    #       rank-2 nonzero v_*=(0.5,-0.5), t'=(0.3,-0.4), B_0=16!
    for tp_1d in (0.25, 0.4):
        zk_sh, B0_sh, mu2_sh = 0.25, 8.0, math.sqrt(3.0) / 2.0
        # v_* = 0, a = 0, Y = [[1]], W = [[mu2_sh]], z = i * B0 / zk => i*pi*zk*z = -pi*B0
        d_a_1d = tp_1d * tp_1d
        h_sh_val = 0.0
        for n_sh in range(-6, 7):
            v_sh = float(n_sh)
            # v^T W v - 2 v^T W v_* + ||L_W v_*||^2 = ||L_W(v - v_*)||^2
            ex_sh = -math.pi * ((v_sh - tp_1d) ** 2 - d_a_1d) - math.pi * B0_sh * mu2_sh * (v_sh ** 2)
            h_sh_val += math.exp(ex_sh)
        assert abs(h_sh_val) >= 0.95, f"1D shifted anchor failed at t'={tp_1d}: {h_sh_val}"
    # Rank-2 nonzero v_*=(0.5,-0.5), t'=(0.3,-0.4), B_0=16, W = mu^2 I_2
    tp_2d = (0.3, -0.4)
    vs_2d = (0.5, -0.5)
    mu2_sh = math.sqrt(3.0) / 2.0
    d_a_2d = (vs_2d[0] - tp_2d[0]) ** 2 + (vs_2d[1] - tp_2d[1]) ** 2
    h_sh_2d = 0.0
    for n0 in range(-4, 5):
        for n1 in range(-4, 5):
            v0_s, v1_s = n0 + 0.5, n1 + 0.5
            # Verify exact identity: v^T W v - 2 v^T W v_* == ||L_W(v - v_*)||^2 - ||L_W v_*||^2
            lhs_id = mu2_sh * (v0_s * v0_s + v1_s * v1_s - 2.0 * (v0_s * vs_2d[0] + v1_s * vs_2d[1]))
            rhs_id = mu2_sh * ((v0_s - vs_2d[0]) ** 2 + (v1_s - vs_2d[1]) ** 2 - (vs_2d[0] ** 2 + vs_2d[1] ** 2))
            assert abs(lhs_id - rhs_id) < 1e-14
            ex_2d = -math.pi * (((v0_s - tp_2d[0]) ** 2 + (v1_s - tp_2d[1]) ** 2) - d_a_2d) - math.pi * 16.0 * mu2_sh * ((v0_s - vs_2d[0]) ** 2 + (v1_s - vs_2d[1]) ** 2)
            h_sh_2d += math.exp(ex_2d)
    assert abs(h_sh_2d) >= 0.95, f"2D shifted anchor failed: {h_sh_2d}"

    # (13b) Parity-absorption single 2^{2s}-coset table on Lambda / 2 Lambda (s=1: 4 cosets, s=2: 16 cosets)
    for s_pa in (1, 2):
        D_pa = 2 * s_pa
        G_pa = [[(1.2 + 0.1 * i) if i == j else (0.15 if abs(i - j) == 1 else 0.0) for j in range(D_pa)] for i in range(D_pa)]
        coset_tbl = {}
        for x in product(range(-3, 4), repeat=D_pa):
            key_c = tuple(xi & 1 for xi in x)
            coset_tbl[key_c] = coset_tbl.get(key_c, 0.0) + math.exp(-math.pi * quad_form_f(G_pa, x))
        assert len(coset_tbl) == (1 << (2 * s_pa))
        for rho_pa in product((0, 1), repeat=s_pa):
            # Direct S_rho^{(0)} vs single-table recombination
            s0_dir = sum(
                ((-1.0) ** (sum(x[i] * rho_pa[i] for i in range(s_pa)) & 1)) * math.exp(-math.pi * quad_form_f(G_pa, x))
                for x in product(range(-3, 4), repeat=D_pa)
            )
            s0_tbl = sum(((-1.0) ** (sum(c[i] * rho_pa[i] for i in range(s_pa)) & 1)) * val for c, val in coset_tbl.items())
            assert abs(s0_dir - s0_tbl) < 1e-14
            # Direct S_{rho, i0=0}^{(1)} vs single-table recombination
            s1_dir = sum(
                ((-1.0) ** ((sum(x[i] * rho_pa[i] for i in range(s_pa)) + x[s_pa]) & 1)) * math.exp(-math.pi * quad_form_f(G_pa, x))
                for x in product(range(-3, 4), repeat=D_pa)
            )
            s1_tbl = sum(((-1.0) ** ((sum(c[i] * rho_pa[i] for i in range(s_pa)) + c[s_pa]) & 1)) * val for c, val in coset_tbl.items())
            assert abs(s1_dir - s1_tbl) < 1e-14

    # (13c) Shared-Arc R_bc = 4.0 outer-zero elimination (g(h) = h - 3) & exact 985/4200 < 1/4 step bound
    R_bc = 4.0
    z_out3 = 3.0 + 0j
    assert abs(z_out3) < R_bc  # z=3 is strictly inside D(0, R_bc=4.0), factored into B_{4.0}!
    for ang_c in (0.0, math.pi / 6.0, math.pi / 3.0, math.pi):
        h_c = 2.0 * cmath.exp(1j * ang_c)
        refl_term = abs(z_out3.conjugate() / (R_bc * R_bc - z_out3.conjugate() * h_c))
        assert refl_term <= 0.5 + 1e-15
        # g(h) / B_{4.0}(h) = (R_bc^2 - conj(3)*h) / R_bc is zero-free on |h| < 4.0
        outer_val = (R_bc * R_bc - z_out3.conjugate() * h_c) / R_bc
        assert abs(outer_val) >= (16.0 - 6.0) / 4.0 - 1e-12
    assert (1.0 / 7.0 + 1.0 / 40.0 + 1.0 / 15.0) < 0.25  # 985/4200 = 0.2345 < 1/4

    # (13d) ALL 8 Round-8 code counterexamples:
    #   (1-2) Near-tie float64 coset_min_and_lam1_f + voronoi_gap_cert_f (must NEVER return negative gap!)
    for Y_nt8 in (
        [[2.0, -1.0], [-1.0, 0.9999999999999999]],
        [[2.0000000000000004, 0.9999999999999999], [0.9999999999999999, 0.9999999999999998]],
    ):
        D_8, v0_8, _ = coset_min_and_lam1_f(Y_nt8)
        vr_8 = compute_voronoi_relevant_f(Y_nt8)
        gap_8, _, _ = voronoi_gap_cert_f(Y_nt8, D_8, v0_8, vr_8)
        assert gap_8 >= 0.0, f"Negative gap on near-tie {Y_nt8}: {gap_8}"
    #   (3) Exact boundary tie in fast_mod4_near_ties_f on [[19, 9], [9, 6]] at eps_ratio = 0.5
    Y_8b3 = [[19.0, 9.0], [9.0, 6.0]]
    D_8b3, v0_8b3, lam_8b3 = coset_min_and_lam1_f(Y_8b3)
    nt_8b3 = fast_mod4_near_ties_f(Y_8b3, D_8b3, v0_8b3, lam_8b3, eps_ratio=0.5)
    found_vecs_8b3 = {entry[0] for entry in nt_8b3.values()}
    for excl_v in ((1, 0), (-1, 0), (1, -3), (-1, 3)):
        assert excl_v not in found_vecs_8b3, f"Boundary tie {excl_v} leaked into fast_mod4_near_ties_f!"
    #   (4-5) Extreme nearly-singular coset_min_voronoi_d & exact Fraction linear independence in greedy_successive_minima
    saved_p8 = getcontext().prec
    try:
        # Exact non-singular Decimal("1 - 1e-3000") constructed as string literal (zero caller rounding!)
        off_3000 = Decimal("0." + "9" * 3000)
        Y_3000 = [[Decimal(1), off_3000], [off_3000, Decimal(1)]]
        getcontext().prec = 60
        _, _, lam_3000, vr_3000, _, _ = coset_min_voronoi_d(Y_3000)
        assert lam_3000 == Decimal("2e-3000") and (1, -1) in set(vr_3000)
        # N=1e20, det=1e-60 constructed exactly, then called at ambient prec=60 -> must auto-escalate & return 2 independent minima!
        getcontext().prec = 100
        N20 = Decimal("1e20")
        a20 = Decimal(1) - Decimal(1) / N20
        Y_8e2 = [[Decimal(1), a20], [a20, a20 * a20 + Decimal(1) / (N20 ** 3)]]
        getcontext().prec = 60
        _, _, _, vr_8e2, _, _ = coset_min_voronoi_d(Y_8e2)
        getcontext().prec = 260
        sm_8e2, _, _ = greedy_successive_minima_from_vr_d(Y_8e2, vr_8e2)
        assert len(sm_8e2) == 2 and (sm_8e2[0][0] * sm_8e2[1][1] - sm_8e2[0][1] * sm_8e2[1][0]) != 0
    finally:
        getcontext().prec = saved_p8
    #   (6-8) Extreme _math.py domain boundary values (1e308, 1e-300) — must return finite valid floats!
    e_big8 = exact_shell_log2_E(4, 1e308)
    assert math.isfinite(e_big8) and e_big8 >= 4.0
    b_tiny8 = blichfeldt_rho_upper(4, 1e-300)
    b_huge8 = blichfeldt_rho_upper(4, 1e308)
    assert math.isfinite(b_tiny8) and b_tiny8 >= 0.0 and math.isfinite(b_huge8) and b_huge8 > 0.0

    # Regression 14 (Pre-commit diff-gate mathematical & code stress tests):
    # (14a) Holomorphic shifted Cartan anchor h_sh(z) with |zeta_k| z & raw theta_a on negative zeta_k = -0.25
    tau_m14, vs14, tp14, Yk14, W14, zk14, B0_14 = 1.5, 0.5, 0.3, 1.0, math.sqrt(3.0) / 2.0, -0.25, 8.0
    azk14 = abs(zk14)
    da14 = (vs14 - tp14) ** 2 * Yk14
    wk14 = -Yk14 * tp14

    def _eval_h_sh(j_lvl, z_c):
        sc = float(1 << j_lvl)
        om_z = azk14 * z_c * W14 + 1j * tau_m14 * Yk14
        uz_z = -azk14 * z_c * W14 * vs14 + 1j * tau_m14 * wk14
        pref = cmath.exp(math.pi * sc * tau_m14 * (da14 - tp14 * Yk14 * tp14) + 1j * math.pi * sc * azk14 * z_c * W14 * (vs14 ** 2))
        tot = 0j
        for n14 in range(-8, 9):
            v14 = n14 + 0.5
            tot += cmath.exp(1j * math.pi * sc * (v14 * v14 * om_z + 2.0 * v14 * uz_z))
        return pref * tot

    for j14 in (0, 1, 2):
        # Cauchy-Riemann check (|dbar h_sh| == 0): (dh/dx + i dh/dy)/2 == 0
        z_cr = 0.1 + 0.2j
        eps_cr = 1e-6
        dh_dx = (_eval_h_sh(j14, z_cr + eps_cr) - _eval_h_sh(j14, z_cr - eps_cr)) / (2.0 * eps_cr)
        dh_dy = (_eval_h_sh(j14, z_cr + 1j * eps_cr) - _eval_h_sh(j14, z_cr - 1j * eps_cr)) / (2.0 * eps_cr)
        assert abs(0.5 * (dh_dx + 1j * dh_dy)) < 1e-8 * max(1.0, abs(dh_dx))
        # On R, |h_sh(x)| == |g_{a,j}(x)| identically
        x14 = 0.37
        sc = float(1 << j14)
        g_real = sum(
            cmath.exp(
                -math.pi * sc * tau_m14 * ((n14 + 0.5 - tp14) ** 2 * Yk14 - da14)
                + 1j * math.pi * sc * azk14 * x14 * W14 * ((n14 + 0.5) ** 2 - 2.0 * (n14 + 0.5) * vs14)
            )
            for n14 in range(-8, 9)
        )
        assert abs(abs(_eval_h_sh(j14, x14)) - abs(g_real)) < 1e-12
        # Anchor height beta = B_0 / (2^j |zeta_k|) gives |h_sh(0.1 + i beta)| >= 0.95
        beta14 = B0_14 / (sc * azk14)
        assert abs(_eval_h_sh(j14, 0.1 + 1j * beta14)) >= 0.95

    # (14b) Complex-phase centering factor exp(+i pi zeta (t'^T DX t' - 2 t'^T L_W^T a_u)) on H_a^{cent}(zeta)
    #       at complex zeta = 0.1 + 0.4i across HKZ family (s = 2..8)
    rng_cc = random.Random(80014)
    zeta_cx = 0.1 + 0.4j
    for s_c in range(2, 9):
        R_c = [[1.0 if i == j else (-0.5 if i < j else 0.0) for j in range(s_c)] for i in range(s_c)]
        Y_c = [[sum(R_c[k][i] * R_c[k][j] for k in range(s_c)) for j in range(s_c)] for i in range(s_c)]
        Y_cd = [[Decimal(repr(x)) for x in row] for row in Y_c]
        _, _, _, vr_cd, _, _ = coset_min_voronoi_d(Y_cd)
        _, _, _, _, _, L_W_cd, _ = build_scale_flattened_metric_d(Y_cd, vr_cd)
        L_Wc = [[float(x) for x in row] for row in L_W_cd]
        sig_xc = 1.0 / (4.0 * (2.0 * math.sqrt(2.0 * s_c) + 6.0))
        AX_c = make_goe_matrix(s_c, rng_cc, sig_xc)
        M1_x = [[sum(AX_c[i][k] * L_Wc[k][j] for k in range(s_c)) for j in range(s_c)] for i in range(s_c)]
        DX_c = [[sum(L_Wc[k][i] * M1_x[k][j] for k in range(s_c)) for j in range(s_c)] for i in range(s_c)]
        au_c = [rng_cc.gauss(0.0, math.sqrt(2.0) * sig_xc) for _ in range(s_c)]
        Du_c = [sum(L_Wc[k][i] * au_c[k] for k in range(s_c)) for i in range(s_c)]
        tp_c = [(-0.5 if i == 0 else 0.5) for i in range(s_c)]
        n_bab_c = [0] * s_c
        for i in range(s_c - 1, -1, -1):
            sh_c = sum(R_c[i][j] * (n_bab_c[j] - tp_c[j]) for j in range(i + 1, s_c))
            n_bab_c[i] = round(tp_c[i] - sh_c / R_c[i][i])
        u0_c = [n_bab_c[i] - tp_c[i] for i in range(s_c)]
        v0_c = [float(n_bab_c[i]) for i in range(s_c)]
        # Verify exact algebraic cancellation of t'-only terms in i*pi*zeta*(v^T DX v + 2 v^T (-DX t' + L_W^T a_u)) + i*pi*zeta*(t'^T DX t' - 2 t'^T L_W^T a_u)
        du_tot = [-sum(DX_c[i][j] * tp_c[j] for j in range(s_c)) + Du_c[i] for i in range(s_c)]
        lhs_x = (
            quad_form_f(DX_c, v0_c)
            + 2.0 * sum(v0_c[i] * du_tot[i] for i in range(s_c))
            + quad_form_f(DX_c, tp_c)
            - 2.0 * sum(tp_c[i] * Du_c[i] for i in range(s_c))
        )
        rhs_x = quad_form_f(DX_c, u0_c) + 2.0 * sum(u0_c[i] * Du_c[i] for i in range(s_c))
        assert abs(lhs_x - rhs_x) < 1e-12
        # Real-part contribution from complex zeta = 0.1 + 0.4i is bounded uniformly by O(s) (NOT growing with ||t'||_Y^2!)
        re_shift = abs(math.pi * zeta_cx.imag * rhs_x)
        assert re_shift < 2.0 * s_c, f"Complex-zeta centered phase blew up at s={s_c}: {re_shift}"

    # (14c) Upstream J_hi^{max} := 4*s + ceil(4 log2(1500 * 40 * s^4 * M * (B + g_lam + s + 16) / mu^2))
    #       strictly dominates max(J_seed^{max}, ceil(log2((B + g_lam + s + 16) / Delta_floor))) for ALL s=1..500, B!
    #       AND Deterministic Kronecker upstream cap J_hi^{max,det} dominates for arbitrary L (e.g., L=101, L=1000, q_bits=25)!
    mu2_chk = 0.85
    for s_j in range(1, 501):
        log2_Eb = s_j * math.log2(10.0 * s_j)
        for B_j in (1, 100, 10**6):
            M_j = 2 * math.ceil((B_j + log2_Eb + 5.0) / (2.0 * math.log2(2.0 + math.sqrt(3.0))))
            g_lam_j = math.ceil(math.log2((2.0 / math.pi) * math.log(M_j) + 2.0))
            log2_inv_Df = math.log2(1500.0 * (s_j + 2.0) * (2.0 * math.sqrt(2.0 * s_j) + 6.0) / mu2_chk) + 2.0 * math.log2(M_j) + 3.0 * s_j
            J_seed_m = math.ceil(math.log2(4.0 * s_j * math.log2(s_j + 2.0) + 16.0) + log2_inv_Df)
            J_hi_req = math.ceil(math.log2(B_j + g_lam_j + s_j + 16.0) + log2_inv_Df)
            J_hi_max = 4 * s_j + math.ceil(4.0 * math.log2(1500.0 * 40.0 * (s_j ** 4) * M_j * (B_j + g_lam_j + s_j + 16.0) / mu2_chk))
            assert J_hi_max >= max(J_seed_m, J_hi_req), (
                f"J_hi^max failed at s={s_j}, B={B_j}: {J_hi_max} < max({J_seed_m}, {J_hi_req})"
            )
    # Deterministic Kronecker upstream caps (Alg. A.4 Branch (b) exact formula + non-tautological live gap check!):
    for s_dk, L_dk, B_dk in ((2, 101, 100), (2, 1000, 100), (10, 40, 100)):
        log2_Eb_dk = s_dk * math.log2(10.0 * s_dk)
        M_dk = 2 * math.ceil((B_dk + log2_Eb_dk + 5.0) / (2.0 * math.log2(2.0 + math.sqrt(3.0))))
        g_lam_dk = math.ceil(math.log2((2.0 / math.pi) * math.log(M_dk) + 2.0))
        N_tri_dk = s_dk * (s_dk + 1) // 2
        M_max_dk = math.ceil((32.0 / 9.0) * (4.5 ** s_dk))
        q_bits_dk = math.ceil(math.log2(2 * M_max_dk + 2))
        B_eff_dk = L_dk + 2  # exact dyadic branch
        e_scale_dk = B_eff_dk + q_bits_dk + 3
        # Exact Alg. A.4 Branch (b): Delta_gap^{det} = min((3/4) 2^{-B_eff}, (sqrt(2)/(32 M)) 2^{-e_scale - (N-1) q_bits})
        log2_inv_Ddet = max(
            B_eff_dk - math.log2(0.75),
            e_scale_dk + (N_tri_dk - 1) * q_bits_dk + math.log2(32.0 * M_dk / math.sqrt(2.0)),
        )
        J_seed_det = max(0, math.ceil(math.log2(4.0 * s_dk * math.log2(s_dk + 2.0) + 16.0) + log2_inv_Ddet))
        J_hi_det = max(J_seed_det, math.ceil(math.log2(B_dk + g_lam_dk + s_dk + 16.0) + log2_inv_Ddet))
        assert J_hi_det >= J_seed_det
    # Non-tautological live Kronecker cap check on concrete L=2 dyadic Y = I_2 & diag(1, 2) at M = 16, B = 64:
    saved_p_dk = getcontext().prec
    try:
        getcontext().prec = 120
        s_k, L_k, B_k = 2, 2, 64
        M_k = 16
        g_lam_k = math.ceil(math.log2((2.0 / math.pi) * math.log(M_k) + 2.0))
        N_tri_k = s_k * (s_k + 1) // 2
        M_max_k = math.ceil((32.0 / 9.0) * (4.5 ** s_k))  # 72
        q_bits_k = math.ceil(math.log2(2 * M_max_k + 2))  # 8 (Q = 256)
        B_eff_k = L_k + 2
        e_scale_k = max(B_eff_k + q_bits_k + 3, 10)
        eps_k = Decimal(2) ** (-e_scale_k)
        DY_k, _ = build_kronecker_delta_y_dec(s_k, 1 << q_bits_k, eps_k)
        zeta_min_k = Decimal(str(round(0.25 * math.cos((2 * (M_k // 2 - 1) + 1) * math.pi / (2 * M_k)), 14)))
        log2_inv_Ddet_k = max(
            B_eff_k - math.log2(0.75),
            e_scale_k + (N_tri_k - 1) * q_bits_k + math.log2(32.0 * M_k / math.sqrt(2.0)),
        )
        J_seed_det_k = max(0, math.ceil(math.log2(4.0 * s_k * math.log2(s_k + 2.0) + 16.0) + log2_inv_Ddet_k))
        J_hi_det_k = max(J_seed_det_k, math.ceil(math.log2(B_k + g_lam_k + s_k + 16.0) + log2_inv_Ddet_k))
        for Y_base_k in ([[Decimal(1), Decimal(0)], [Decimal(0), Decimal(1)]], [[Decimal(1), Decimal(0)], [Decimal(0), Decimal(2)]]):
            Yp_k = [[Y_base_k[i][j] + zeta_min_k * DY_k[i][j] for j in range(s_k)] for i in range(s_k)]
            _, _, _, vr_pk, _, _ = coset_min_voronoi_d(Yp_k)
            _, _, _, _, gap_realized, _ = find_shifted_coset_mins_dec(Yp_k, [Decimal(0), Decimal(0)], vr_pk)
            assert gap_realized > 0
            J_hi_realized = math.ceil(math.log2((B_k + g_lam_k + s_k + 16.0) / float(gap_realized)))
            assert gap_realized >= (2.0 ** (-log2_inv_Ddet_k)) and J_hi_det_k >= J_hi_realized, (
                f"Kronecker non-tautological check failed: realized={gap_realized}, J_hi_real={J_hi_realized} > {J_hi_det_k}"
            )
    finally:
        getcontext().prec = saved_p_dk

    # Regression 15 (Round-9 mandatory math & code stress tests):
    # (15a) Mod-2 X' reduction via even symmetric M = 2 K = 2 [[0, 1], [1, 0]] on s=2, a=(1,1), Omega=i I_2:
    #       theta_a(z, Omega + 2 K) == exp(i pi a^t K a / 2) theta_a(z, Omega) with ZERO z-shift!
    def _eval_th2_char(a_vec, z_vec, om_mat):
        tot = 0j
        for n0 in range(-6, 7):
            for n1 in range(-6, 7):
                v0, v1 = n0 + 0.5 * a_vec[0], n1 + 0.5 * a_vec[1]
                q = om_mat[0][0] * v0 * v0 + 2.0 * om_mat[0][1] * v0 * v1 + om_mat[1][1] * v1 * v1
                lin = 2.0 * (v0 * z_vec[0] + v1 * z_vec[1])
                tot += cmath.exp(1j * math.pi * (q + lin))
        return tot
    K_mod2 = [[0, 1], [1, 0]]
    om_base2 = [[1j, 0.0], [0.0, 1j]]
    om_sh2 = [[1j + 2 * K_mod2[0][0], 2 * K_mod2[0][1]], [2 * K_mod2[1][0], 1j + 2 * K_mod2[1][1]]]
    z_m2 = [0.13 - 0.07j, -0.21 + 0.11j]
    a_m2 = (1, 1)
    aKa = sum(a_m2[i] * K_mod2[i][j] * a_m2[j] for i in range(2) for j in range(2))
    phase_m2 = cmath.exp(0.5j * math.pi * aKa)
    th_b2 = _eval_th2_char(a_m2, z_m2, om_base2)
    th_s2 = _eval_th2_char(a_m2, z_m2, om_sh2)
    assert abs(th_b2) > 1e-2 and abs(th_s2 - phase_m2 * th_b2) < 1e-13

    # (15b) 9b A1 sheared shifted counterexample: Y=[[0.866025,-385.966011],[-385.966011,217154.901866]], t=(0.5,0.5)
    saved_p15 = getcontext().prec
    try:
        getcontext().prec = 55
        Y_9b = [[Decimal("0.866025"), Decimal("-385.966011")], [Decimal("-385.966011"), Decimal("217154.901866")]]
        X_9b = [[Decimal("0.11"), Decimal("-0.23")], [Decimal("-0.23"), Decimal("0.17")]]
        t_9b = [Decimal("0.5"), Decimal("0.5")]
        u_9b = [Decimal("0.19"), Decimal("-0.31")]
        w_9b = [-sum(Y_9b[i][j] * t_9b[j] for j in range(2)) for i in range(2)]
        ref_9b = brute_normalized_shifted_dec(X_9b, Y_9b, u_9b, w_9b)
        sol_9b, _, _ = solve_shifted_zero_oracle(X_9b, Y_9b, u_9b, w_9b, random.Random(9001), M_cheb=16, d_ord=18)
        err_9b = max(abs(sol_9b[a] - ref_9b[a]) for a in range(4))
        assert err_9b < 1e-10, f"9b A1 sheared shifted solver failed: err={err_9b}"

        # (15c) 9f A2 exact rounded-node barycentric interpolation of H(zeta) = zeta^2 at 70-digit precision
        getcontext().prec = 75
        M_9f = 16
        r0_9f = Decimal("0.25")
        pi_75 = _cached_pi_decimal(80)
        rnodes_9f = []
        for k_9f in range(M_9f):
            ang_9f = float((Decimal(2 * k_9f + 1) * pi_75) / Decimal(2 * M_9f))
            rnodes_9f.append(Decimal(str(round(0.25 * math.cos(ang_9f), 10))))
        wts_9f = _barycentric_weights_at_zero_dec(rnodes_9f)
        interp_9f = sum(wts_9f[k_9f] * (rnodes_9f[k_9f] ** 2) for k_9f in range(M_9f))
        assert abs(interp_9f) < Decimal("1e-60"), f"9f A2 rounded-node barycentric err={interp_9f}"

        # (15d) User Code #2: extensions._build_W_unit_dec on Y_8e2 (N=1e20, det=1e-60) at prec=60
        getcontext().prec = 100
        N20_15 = Decimal("1e20")
        a20_15 = Decimal(1) - Decimal(1) / N20_15
        Y_15d = [[Decimal(1), a20_15], [a20_15, a20_15 * a20_15 + Decimal(1) / (N20_15 ** 3)]]
        getcontext().prec = 60
        vr_15d = _compute_vr_dec(Y_15d)
        L_W_15d, W_15d, _, _ = _build_W_unit_dec(Y_15d, vr_15d)
        getcontext().prec = 260
        det_W_15d = W_15d[0][0] * W_15d[1][1] - W_15d[0][1] * W_15d[1][0]
        D_15d = [[Y_15d[i][j] - W_15d[i][j] for j in range(2)] for i in range(2)]
        det_D_15d = D_15d[0][0] * D_15d[1][1] - D_15d[0][1] * D_15d[1][0]
        assert det_W_15d > Decimal(0) and D_15d[0][0] >= Decimal("-1e-40") and det_D_15d >= Decimal("-1e-40")

        # (15e) 9a A1 exact-precision find_shifted_coset_mins_dec on Y=[[1]], t=[0.4999...999] at ambient prec=10
        getcontext().prec = 10
        Y_9a = [[Decimal(1)]]
        t_9a = [Decimal("0.499999999999999999999999999999")]
        v0_0_9a, d0_9a, v0_z_9a, dz_9a, g0_9a, gz_9a = find_shifted_coset_mins_dec(Y_9a, t_9a, [(-1,), (1,)])
        assert v0_z_9a[0] == [Decimal(0)] and abs(gz_9a - 2e-30) < 1e-42 and getcontext().prec == 10

        # (15f) Skewed 3D find_shifted_coset_mins_dec O(1) i==0 + Schnorr-Euchner termination check
        getcontext().prec = 55
        Y_sk3 = [
            [Decimal("1e-20"), Decimal(0), Decimal(0)],
            [Decimal(0), Decimal(1), Decimal("0.5")],
            [Decimal(0), Decimal("0.5"), Decimal(1)],
        ]
        t_sk3 = [Decimal("0.2"), Decimal("0.25"), Decimal("0.49")]
        vr_sk3 = _compute_vr_dec(Y_sk3)
        _, _, v0z_sk3, dz_sk3, _, gz_sk3 = find_shifted_coset_mins_dec(Y_sk3, t_sk3, vr_sk3)
        # Verify coset a=0 exact minimum against direct enumeration over {-1,0,1}^3:
        best_sk3_0 = min(
            _quad_dec(Y_sk3, [Decimal(n0) - t_sk3[0], Decimal(n1) - t_sk3[1], Decimal(n2) - t_sk3[2]])
            for n0 in (-1, 0, 1) for n1 in (-1, 0, 1) for n2 in (-1, 0, 1)
        )
        assert abs(dz_sk3[0] - best_sk3_0) < Decimal("1e-45") and gz_sk3 > 0.0

        # (15g) Exact-Fraction LLL + mod-2 X_work in solve_shifted_zero_oracle on extreme shears:
        #       N = 1e15 at ambient prec=28 AND N = 1e20 at ambient prec=60!
        for N_sh_int, amb_p in ((10**15, 28), (10**20, 60)):
            getcontext().prec = 100
            N_d = Decimal(N_sh_int)
            Y_sh_ex = [[Decimal(1), N_d], [N_d, Decimal(N_sh_int * N_sh_int + 1)]]
            X_sh_ex = [[Decimal("0.15"), Decimal("-0.25")], [Decimal("-0.25"), Decimal("0.30")]]
            u_sh_ex = [Decimal("0.1"), Decimal("-0.2")]
            t_sh_ex = [Decimal("0.3"), Decimal("-0.4")]
            w_sh_ex = [-sum(Y_sh_ex[i][j] * t_sh_ex[j] for j in range(2)) for i in range(2)]
            # Independent exact ground truth via U_inv = [[1, -N], [0, 1]] (N even => same cosets mod 2, U_inv^T Y U_inv == I_2!)
            U_inv_f = [[1, -N_sh_int], [0, 1]]
            X_f_gt = [[Fraction(X_sh_ex[i][j]) for j in range(2)] for i in range(2)]
            u_f_gt = [Fraction(u_sh_ex[i]) for i in range(2)]
            w_f_gt = [Fraction(w_sh_ex[i]) for i in range(2)]
            X_gt_f = [[sum(U_inv_f[p][i] * X_f_gt[p][q] * U_inv_f[q][j] for p in range(2) for q in range(2)) for j in range(2)] for i in range(2)]
            u_gt_f = [sum(U_inv_f[p][i] * u_f_gt[p] for p in range(2)) for i in range(2)]
            w_gt_f = [sum(U_inv_f[p][i] * w_f_gt[p] for p in range(2)) for i in range(2)]
            # Reduce X_gt_f mod 8 (diagonal) / mod 4 (off-diag) -> ZERO phase change, exact I_2 brute ref!
            X_gt_d = [
                [
                    Decimal((X_gt_f[i][j] - (8 if i == j else 4) * (X_gt_f[i][j] // (8 if i == j else 4))).numerator)
                    / Decimal((X_gt_f[i][j] - (8 if i == j else 4) * (X_gt_f[i][j] // (8 if i == j else 4))).denominator)
                    for j in range(2)
                ]
                for i in range(2)
            ]
            u_gt_d = [Decimal((u_gt_f[i] - 2 * (u_gt_f[i] // 2)).numerator) / Decimal((u_gt_f[i] - 2 * (u_gt_f[i] // 2)).denominator) for i in range(2)]
            w_gt_d = [Decimal(w_gt_f[i].numerator) / Decimal(w_gt_f[i].denominator) for i in range(2)]
            ref_sh_ex = brute_normalized_shifted_dec(X_gt_d, [[Decimal(1), Decimal(0)], [Decimal(0), Decimal(1)]], u_gt_d, w_gt_d)
            # Now drop ambient precision to amb_p (28 or 60) and call solve_shifted_zero_oracle!
            getcontext().prec = amb_p
            sol_sh_ex, _, _ = solve_shifted_zero_oracle(X_sh_ex, Y_sh_ex, u_sh_ex, w_sh_ex, random.Random(9002), M_cheb=16, d_ord=18)
            assert getcontext().prec == amb_p
            err_sh_ex = max(abs(sol_sh_ex[a] - ref_sh_ex[a]) for a in range(4))
            assert err_sh_ex < 1e-10, f"15g sheared N={N_sh_int} prec={amb_p} failed: err={err_sh_ex}"
    finally:
        getcontext().prec = saved_p15

    # (14d) Relaxed Siegel domain F_s^{rel} threshold mu^2 = 0.85: check ALL THREE App. C.2(1) exact inequalities!
    mu2_rel = 0.85
    assert (63.0 / 64.0) * (math.sqrt(3.0) / 2.0) > mu2_rel
    # 1D tail on a != 0 (App. C.2(1) perturbed linear-step bound: rho_near >= 3967/4096, d_k >= 7/64):
    t_1d_rel = 2.0 * math.exp(-math.pi * (3967.0 / 4096.0) * mu2_rel) / (1.0 - math.exp(-math.pi * (7.0 / 64.0) * mu2_rel))
    assert (2.0 - t_1d_rel - 0.05) > 1.355 > 0.95, f"F_s^rel 1D anchor failed: {2.0 - t_1d_rel - 0.05}"
    # Far-slab weight sum (s >= 2 => delta_Y <= 1/64 => 1 - delta_Y >= 63/64; also <= 1.531 at 47/48 for s >= 1):
    far_slabs_rel = 2.0 * sum(math.exp(-0.75 * math.pi * (63.0 / 64.0) * mu2_rel * ((0.5 * m) ** 2)) for m in range(1, 50))
    far_slabs_s1 = 2.0 * sum(math.exp(-0.75 * math.pi * (47.0 / 48.0) * mu2_rel * ((0.5 * m) ** 2)) for m in range(1, 50))
    assert far_slabs_rel < far_slabs_s1 < 1.532 < 2.0, f"far_slabs at mu^2=0.85 failed: {far_slabs_rel}, {far_slabs_s1}"
    # Transverse Stieltjes tail (App. C.2(1) 4/sqrt(3) slab packing + exact analytical infinite tail above r_max=3.0)
    R0_rel = 4.0 / 9.0
    cc_rel = 4.0 / math.sqrt(3.0)
    for s_rel in (2, 3, 5, 10, 20):
        B0_rel = 8.0 * s_rel
        k_near_rel = math.ceil(2.0 * math.sqrt(s_rel)) + 1
        pref_rel = 2.0 * k_near_rel + 3.0
        bd_rel = pref_rel * ((cc_rel * R0_rel + 1.0) ** (s_rel - 1)) * math.exp(-math.pi * B0_rel * mu2_rel * R0_rel * R0_rel)
        n_rel, r_max_rel = 400, 3.0
        dr_rel = (r_max_rel - R0_rel) / n_rel
        int_rel = sum(
            pref_rel * ((cc_rel * (R0_rel + (k + 1) * dr_rel) + 1.0) ** (s_rel - 1))
            * (2.0 * math.pi * B0_rel * mu2_rel * (R0_rel + (k + 1) * dr_rel))
            * math.exp(-math.pi * B0_rel * mu2_rel * ((R0_rel + k * dr_rel) ** 2)) * dr_rel
            for k in range(n_rel)
        )
        alpha_inf_rel = 2.0 * math.pi * B0_rel * mu2_rel * r_max_rel - (s_rel - 1) * cc_rel / (cc_rel * r_max_rel + 1.0) - 1.0 / r_max_rel
        assert alpha_inf_rel > 1.0
        inf_tail_rel = (
            pref_rel * ((cc_rel * r_max_rel + 1.0) ** (s_rel - 1)) * (2.0 * math.pi * B0_rel * mu2_rel * r_max_rel)
            * math.exp(-math.pi * B0_rel * mu2_rel * r_max_rel * r_max_rel) / alpha_inf_rel
        )
        assert 1.09 * (bd_rel + int_rel + inf_tail_rel) < 0.0237 < 0.05, (
            f"F_s^rel mu^2=0.85 cylinder tail >= 0.0237 at s={s_rel}: {1.09 * (bd_rel + int_rel + inf_tail_rel)}"
        )

    # (14e) Pre-commit code regressions (Items 6-9):
    #   Item 6: exact binary Decimal(float(x)) agreement with Fraction(float(x)) on [[0.2, -1.0], [-1.0, 100000.0]]
    Y_it6 = [[0.2, -1.0], [-1.0, 100000.0]]
    D_it6, v0_it6, _ = coset_min_and_lam1_f(Y_it6)
    vr_it6 = compute_voronoi_relevant_f(Y_it6)
    gap_it6, _, _ = voronoi_gap_cert_f(Y_it6, D_it6, v0_it6, vr_it6)
    assert v0_it6[2] in ((4, 1), (-4, -1)) and gap_it6 > 0.0, f"Item 6 failed: v0={v0_it6[2]}, gap={gap_it6}"
    #   Item 7: fast_mod4_near_ties_f cancellation guard on M = 2^53
    M_it7 = float(1 << 53)
    Y_it7 = [[19.0, 9.0, 0.0], [9.0, M_it7 + 6.0, -M_it7], [0.0, -M_it7, M_it7]]
    D_it7, v0_it7, lam_it7 = coset_min_and_lam1_f(Y_it7)
    nt_it7 = fast_mod4_near_ties_f(Y_it7, D_it7, v0_it7, lam_it7, eps_ratio=0.5)
    found_it7 = {entry[0] for entry in nt_it7.values()}
    for excl_7 in ((1, -3, -3), (-1, 3, 3), (2, -3, -3), (-2, 3, 3)):
        assert excl_7 not in found_it7, f"Item 7 boundary tie {excl_7} leaked into fast_mod4_near_ties_f!"
    #   Items 8 & 9: greedy_successive_minima / build_scale_flattened_metric / coset_min_voronoi_d escalation & large int digits
    saved_p14 = getcontext().prec
    try:
        # Item 8a: 1 - 1e-60 at ambient prec=40
        off_60 = Decimal("0." + "9" * 60)
        Y_60 = [[Decimal(1), off_60], [off_60, Decimal(1)]]
        getcontext().prec = 40
        _, _, _, vr_60, _, _ = coset_min_voronoi_d(Y_60)
        sm_60, lsq_60, _, _, _, _, W_60 = build_scale_flattened_metric_d(Y_60, vr_60)
        assert len(sm_60) == 2 and lsq_60[0] == Decimal("2e-60") and getcontext().prec == 40
        # Item 8b: N=1e20 rank-2 at prec=60 and prec=75 (verify exact 2nd minimum and exact det(W_unit)!)
        getcontext().prec = 100
        N20_14 = Decimal("1e20")
        a20_14 = Decimal(1) - Decimal(1) / N20_14
        Y_n20 = [[Decimal(1), a20_14], [a20_14, a20_14 * a20_14 + Decimal(1) / (N20_14 ** 3)]]
        for p_test in (60, 75):
            getcontext().prec = p_test
            _, _, _, vr_n20, _, _ = coset_min_voronoi_d(Y_n20)
            sm_n20, lsq_n20, mu2_n20, _, _, _, W_n20 = build_scale_flattened_metric_d(Y_n20, vr_n20)
            assert len(sm_n20) == 2 and (sm_n20[0][0] * sm_n20[1][1] - sm_n20[0][1] * sm_n20[1][0]) != 0
            getcontext().prec = 260
            det_W_n20 = W_n20[0][0] * W_n20[1][1] - W_n20[0][1] * W_n20[1][0]
            assert det_W_n20 > Decimal(0), f"Item 8b det(W_unit) non-positive at prec={p_test}"
            getcontext().prec = p_test
        # Item 8c: 1 - 1e-20 at prec=5000 (ensures high caller prec > 4000 is preserved & restored!)
        off_20 = Decimal("0." + "9" * 20)
        Y_20 = [[Decimal(1), off_20], [off_20, Decimal(1)]]
        getcontext().prec = 5000
        _, _, _, vr_20, _, _ = coset_min_voronoi_d(Y_20)
        sm_20, lsq_20, _, _, _, _, _ = build_scale_flattened_metric_d(Y_20, vr_20)
        assert len(sm_20) == 2 and lsq_20[0] == Decimal("2e-20") and getcontext().prec == 5000
        # Item 9a: 1 - 1e-5000 (exceeds Python default 4300 int_max_str_digits when coset_min_voronoi_d runs!)
        import sys as _sys_h
        old_lim_h = _sys_h.get_int_max_str_digits() if hasattr(_sys_h, "get_int_max_str_digits") else None
        if old_lim_h is not None and old_lim_h > 0:
            _sys_h.set_int_max_str_digits(0)
        try:
            off_5000 = Decimal("0." + "9" * 5000)
            big_d = Decimal("1" + "0" * 4000)
            big_m1 = Decimal("9" * 4000)
        finally:
            if old_lim_h is not None:
                _sys_h.set_int_max_str_digits(old_lim_h)
        getcontext().prec = 60
        Y_5000 = [[Decimal(1), off_5000], [off_5000, Decimal(1)]]
        _, _, lam_5000, vr_5000, _, _ = coset_min_voronoi_d(Y_5000)
        assert lam_5000 == Decimal("2e-5000") and (1, -1) in set(vr_5000)
        # Item 9b: 4000-digit large integers [[10^4000, 10^4000 - 1], [10^4000 - 1, 10^4000]]
        Y_big4k = [[big_d, big_m1], [big_m1, big_d]]
        _, _, lam_4k, vr_4k, _, _ = coset_min_voronoi_d(Y_big4k)
        assert lam_4k == Decimal(2) and (1, -1) in set(vr_4k)
    finally:
        getcontext().prec = saved_p14
    # (d) Half-plane angle composition: Re(h conj(g)) >= 3/4 & Re(w conj(h)) >= 3/4 => Re(w conj(g)) >= 1/8 > 0
    assert math.cos(2.0 * math.acos(0.75)) >= 0.125 - 1e-15
    # (c) App E.1 exact Q(p_hc, 1^s) vs Q(p*, 1^s) with true denominator R^2 - (s - 1) eps (s=4 tight; s>=5 strict escape)
    for s_e1 in (4, 5, 6, 7, 8, 12, 25, 50):
        R_e1 = float(s_e1)
        eps_e1 = 1.0 / (s_e1 * s_e1)
        denom_e1 = R_e1 * R_e1 - (s_e1 - 1.0) * eps_e1
        p_star_0 = 2 * round((0.5 * s_e1 - 1.0) / 2.0) + 1
        q_base_e1 = s_e1 * denom_e1
        Q_hc_e1 = q_base_e1 + s_e1 * ((0.5 * s_e1 - 1.0) ** 2) / denom_e1
        Q_st_e1 = q_base_e1 + s_e1 * ((p_star_0 - 0.5 * s_e1) ** 2) / denom_e1
        Q_nonconst_lb = q_base_e1 + 4.0 * eps_e1 * (s_e1 - 1.0)
        if s_e1 == 4:
            assert p_star_0 == 1 and abs(Q_st_e1 - Q_hc_e1) < 1e-14
        else:
            assert abs(p_star_0) >= 3 and Q_st_e1 < Q_hc_e1 and Q_st_e1 < Q_nonconst_lb
    # (c) Thm 6.1 Kronecker eps_scale hypothesis: eps_scale = 100 violates SPD at zeta = -1/4, while certified eps_scale passes
    Y_kr_f = [[1.0, 0.0], [0.0, 1.0]]
    DY_bad_d, _ = build_kronecker_delta_y_dec(2, 16, Decimal(100))
    DY_bad_f = [[float(x) for x in row] for row in DY_bad_d]
    Y_bad_pert = [[Y_kr_f[i][j] - 0.25 * DY_bad_f[i][j] for j in range(2)] for i in range(2)]
    assert min(_jacobi_sym_eigh(Y_bad_pert)) < 0.0  # eps_scale = 100 breaks SPD as expected
    K_Y_kr = 0.5
    eps_cert_kr = 1.0 / (16.0 * (2.0 * K_Y_kr + 1.0))  # exact Thm 6.1 upper bound at lam_min = 1
    DY_ok_d, _ = build_kronecker_delta_y_dec(2, 16, Decimal(repr(eps_cert_kr)))
    DY_ok_f = [[float(x) for x in row] for row in DY_ok_d]
    for zeta_kr in (-0.25, 0.25, -1.0, 1.0):
        Y_ok_pert = [[Y_kr_f[i][j] + zeta_kr * DY_ok_f[i][j] for j in range(2)] for i in range(2)]
        assert min(_jacobi_sym_eigh(Y_ok_pert)) >= 0.875  # >= (1 - 1/8) * lam_min(Y) > 0

    return {}
