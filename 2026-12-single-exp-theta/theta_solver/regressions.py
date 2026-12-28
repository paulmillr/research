"""Adversarial exact-rational, Decimal, and cold-path numerical code regressions."""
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


def verify_code_regressions_early(rng, mu_sq):
    # Regression 1 (odd-zero rejection): G(h) = h - z_0 (|z_0| = 0.999999) MUST be rejected by circle_cauchy_sqrt_extract
    z0_odd = 0.9812916826995811 + 0.1925217740039409j
    odd_rejected = False
    try:
        circle_cauchy_sqrt_extract(
            lambda h: h - z0_odd,
            cmath.sqrt(-z0_odd),
            d_out=20,
            r_cand_list=(1.05, 1.15, 1.25, 1.35, 1.50),
            N_fft=64,
        )
    except RuntimeError:
        odd_rejected = True
    assert odd_rejected, "Odd-zero G(h) = h - z_0 was not rejected by circle_cauchy_sqrt_extract!"

    # Regression 1b (close-pair non-square rejection): G(h) = (h - 0.5)(h - 0.5001) MUST be rejected
    pair_rejected = False
    try:
        circle_cauchy_sqrt_extract(
            lambda h: (h - 0.5) * (h - 0.5001),
            cmath.sqrt(0.5 * 0.5001),
            d_out=14,
            N_fft=64,
        )
    except RuntimeError:
        pair_rejected = True
    assert pair_rejected, "Close-pair non-square (h-0.5)(h-0.5001) was not rejected by circle_cauchy_sqrt_extract!"

    # Regression 2 (exact Fraction VR with tol=0): [[1.1, 1e-32], [1e-32, 1.1]] and [[1e-32]]
    old_p_vr = getcontext().prec
    getcontext().prec = 60
    Y_tiny_off = [[Decimal("1.1"), Decimal("1e-32")], [Decimal("1e-32"), Decimal("1.1")]]
    _, _, _, vr_tiny_off, _, _ = coset_min_voronoi_d(Y_tiny_off)
    assert set(vr_tiny_off) == {(-1, 0), (1, 0), (0, -1), (0, 1), (1, -1), (-1, 1)}
    assert set(_compute_vr_dec(Y_tiny_off)) == {(-1, 0), (1, 0), (0, -1), (0, 1), (1, -1), (-1, 1)}
    Y_tiny_1d = [[Decimal("1e-32")]]
    _, _, _, vr_tiny_1d, _, _ = coset_min_voronoi_d(Y_tiny_1d)
    assert set(vr_tiny_1d) == {(-1,), (1,)}
    assert set(_compute_vr_dec(Y_tiny_1d)) == {(-1,), (1,)}
    getcontext().prec = old_p_vr

    # Regression 3 (Delta_floor + Las Vegas restart on near-tie matrix with zero initial DY)
    Y_nt3 = [[1.0, 1e-9, 2e-9], [1e-9, 1.01, 3e-9], [2e-9, 3e-9, 1.02]]
    X_nt3 = [[0.1, -0.2, 0.15], [-0.2, 0.05, -0.1], [0.15, -0.1, 0.2]]
    zero3 = [[0.0] * 3 for _ in range(3)]
    # Start with zero DY (which triggers Las Vegas restart) and check accuracy against brute_theta_exact_f
    vals_nt3, gap_nt3, _ = solve_k2_tiebreak_circle_fft(X_nt3, Y_nt3, zero3, zero3, r0=0.14, M_cheb=14, d_ord=18)
    ref_nt3 = brute_theta_exact_f(X_nt3, Y_nt3, R2_pad=12.0)
    err_nt3 = max(abs(vals_nt3[a] - ref_nt3[a]) for a in range(8))
    assert gap_nt3 > 0.0 and err_nt3 < 1e-10, f"Near-tie Las Vegas restart failed: gap={gap_nt3}, err={err_nt3}"

    # Regression 4 (Round-2 exact Cholesky sphere VR & shifted solver on sheared / non-box SPD matrices):
    old_p_r2 = getcontext().prec
    getcontext().prec = 60
    Y_r2_4d = [[Decimal(x) for x in r] for r in [[8, 1, -3, 1], [1, 8, 3, 0], [-3, 3, 9, 4], [1, 0, 4, 13]]]
    vr_r2_4d = set(_compute_vr_dec(Y_r2_4d))
    assert len(vr_r2_4d) == 28 and (1, -1, 2, -1) in vr_r2_4d and (-1, 1, -2, 1) in vr_r2_4d
    Y_r2_uni = [[Decimal(1), Decimal(3)], [Decimal(3), Decimal(10)]]
    vr_r2_uni = set(_compute_vr_dec(Y_r2_uni))
    assert vr_r2_uni == {(1, 0), (-1, 0), (3, -1), (-3, 1)}
    _, _, lams_r2_uni, _ = _build_W_unit_dec(Y_r2_uni, list(vr_r2_uni))
    assert all(abs(float(x) - 1.0) < 1e-12 for x in lams_r2_uni)
    Y_r2_sh = [[Decimal("10.1"), Decimal("-27.3")], [Decimal("-27.3"), Decimal("82.9")]]
    vr_r2_sh = set(_compute_vr_dec(Y_r2_sh))
    assert vr_r2_sh == {(1, 0), (-1, 0), (2, 1), (-2, -1), (3, 1), (-3, -1)}
    X_r2_sh = [[Decimal("0.15"), Decimal("-0.22")], [Decimal("-0.22"), Decimal("0.31")]]
    u_r2_sh = [Decimal("0.21"), Decimal("-0.34")]
    w_r2_sh = [Decimal("-0.18"), Decimal("0.29")]
    got_r2_sh, _, _ = solve_shifted_zero_oracle(X_r2_sh, Y_r2_sh, u_r2_sh, w_r2_sh, random.Random(20261220), M_cheb=16, d_ord=18, r0=0.12)
    _, _, _, _, U_r2_sh, _ = coset_min_voronoi_d(Y_r2_sh)
    Y_r2_sh_inv = _mat_inv_dec(Y_r2_sh)
    t_r2_sh = [-sum(Y_r2_sh_inv[i][j] * w_r2_sh[j] for j in range(2)) for i in range(2)]
    err_r2_sh = 0.0
    for a_r2 in range(4):
        ah = [Decimal("0.5") if ((a_r2 >> i) & 1) else Decimal(0) for i in range(2)]
        pts = []
        for y0 in range(-12, 13):
            for y1 in range(-12, 13):
                n0 = U_r2_sh[0][0] * y0 + U_r2_sh[0][1] * y1
                n1 = U_r2_sh[1][0] * y0 + U_r2_sh[1][1] * y1
                v = [Decimal(n0) + ah[0], Decimal(n1) + ah[1]]
                pts.append((_quad_dec(Y_r2_sh, [v[0] - t_r2_sh[0], v[1] - t_r2_sh[1]]), v))
        da_r2 = min(p[0] for p in pts)
        ref_a = 0j
        for qY, v in pts:
            ex = float(-math.pi * float(qY - da_r2))
            if ex > -60.0:
                ph = float((_quad_dec(X_r2_sh, v) + Decimal(2) * (v[0] * u_r2_sh[0] + v[1] * u_r2_sh[1])) % Decimal(2)) * math.pi
                ref_a += math.exp(ex) * complex(math.cos(ph), math.sin(ph))
        err_r2_sh = max(err_r2_sh, abs(got_r2_sh[a_r2] - ref_a))
    assert err_r2_sh < 1e-11, f"Sheared shifted solver failed: err={err_r2_sh}"
    getcontext().prec = old_p_r2

    # Regression 5 (Round-4 App C.2(1) elementary disjoint-ball longitudinal-slab packing + Stieltjes boundary term < 0.05 at B_0 = 8*s):
    # Near slabs: |k| <= K_near := ceil(2*sqrt(s)) + 1; far slabs: |k| > K_near (m := |k| - K_near >= 1).
    # Verify EVERY slab k in [-50, 50] for s = 1..20 satisfies exact far-slab bounds with zero off-by-one!
    mu_val_chk = math.sqrt(mu_sq)
    h_slab_chk = 0.5 * mu_val_chk
    for s_sl in range(1, 21):
        K_near_sl = math.ceil(2.0 * math.sqrt(s_sl)) + 1
        for k_sl in range(-50, 51):
            if abs(k_sl) > K_near_sl:
                m_sl = abs(k_sl) - K_near_sl
                assert m_sl >= 1
                # Minimum |t| over S_k = [k*h, (k+1)*h): (k)*h for k > 0, (|k|-1)*h for k < 0
                t_min_sl = (k_sl if k_sl > 0 else (-k_sl - 1)) * h_slab_chk
                assert t_min_sl >= math.sqrt(s_sl) * mu_val_chk
                assert t_min_sl * t_min_sl - 0.25 * s_sl * mu_sq >= 0.75 * t_min_sl * t_min_sl - 1e-15
                assert t_min_sl >= m_sl * h_slab_chk
    c_elem_wt = 4.0 / math.sqrt(3.0)
    x0_wt = 4.0 / 9.0
    # Analytic all-s bound check (App C.2(1)): 3.6*x^2 >= ln(c_elem*x + 1) for all x >= 4/9
    assert 3.6 * x0_wt * x0_wt > math.log(c_elem_wt * x0_wt + 1.0)
    assert 7.2 * x0_wt > 1.0 / x0_wt
    assert 4.0 * math.pi * math.sqrt(3.0) - 3.6 > 18.0
    analytic_s2_ub = (1.0 + 4.0 * math.pi * math.sqrt(3.0) / 18.0) * 11.0 * math.exp(-64.0 / 9.0)
    assert analytic_s2_ub < 0.02 < 0.05
    # Rigorous outward upper-Riemann sum + exact analytical tail beyond x_max = 5.0 across ALL s = 2..210!
    max_wt_tail = 0.0
    x_max_wt = 5.0
    n_q = 200
    dx_q = (x_max_wt - x0_wt) / n_q
    for s_wt in range(2, 211):
        bmu_wt = 8.0 * s_wt * mu_sq
        K_near_wt = math.ceil(2.0 * math.sqrt(s_wt)) + 1
        pref_wt = float(2 * K_near_wt + 1) + 2.0  # 2*K_near + 1 near slabs (wt <= 1) + < 2 far-slab geometric tail
        bdry_wt = pref_wt * math.exp((s_wt - 1) * math.log(c_elem_wt * x0_wt + 1.0) - math.pi * bmu_wt * x0_wt * x0_wt)
        # True outward upper bound on each subinterval [xa, xb]: increasing factors at xb, decreasing Gaussian at xa
        acc_q = 0.0
        for k_q in range(n_q):
            xa = x0_wt + k_q * dx_q
            xb = xa + dx_q
            ex_ub = (s_wt - 1) * math.log(c_elem_wt * xb + 1.0) - math.pi * bmu_wt * xa * xa
            if ex_ub > -700.0:
                acc_q += 2.0 * math.pi * bmu_wt * xb * math.exp(ex_ub) * dx_q
        # Exact closed-form upper bound on [x_max, inf) using ln(c*x + 1) <= c*x <= (c/x_max)*x^2
        rate_tail = math.pi * bmu_wt - (s_wt - 1) * (c_elem_wt / x_max_wt)
        assert rate_tail > 0.0
        ex_inf = -rate_tail * x_max_wt * x_max_wt
        inf_tail = ((math.pi * bmu_wt / rate_tail) * math.exp(ex_inf)) if ex_inf > -700.0 else 0.0
        tail_wt = bdry_wt + pref_wt * (acc_q + inf_tail)
        max_wt_tail = max(max_wt_tail, tail_wt)
    assert max_wt_tail < 0.015 < 0.05

    # Regression 7 (Round-3 forced cold-path Las Vegas retry in upgrades.solve_k2_ky_free):
    # Y = I_2 with zero initial DX/DY and NO precomputed_stage0 forces a tie on trial 0 and
    # exercises the cold retry path via build_scale_flattened_metric_d (asserting trials >= 2).
    old_p_r3 = getcontext().prec
    getcontext().prec = 55
    Y_i2_d = [[Decimal(1), Decimal(0)], [Decimal(0), Decimal(1)]]
    X_i2_d = [[Decimal("0.1"), Decimal("0.05")], [Decimal("0.05"), Decimal("-0.12")]]
    Z_i2_d = [[Decimal(0), Decimal(0)], [Decimal(0), Decimal(0)]]
    D_min_i2, _, _, _, _, _ = coset_min_voronoi_d(Y_i2_d)
    lv_retry_cnt = [0]
    vals_i2_lv, gap_i2_lv, _, _ = solve_k2_ky_free(
        X_i2_d, Y_i2_d, Z_i2_d, Z_i2_d, D_min_i2, r0=0.05, M_cheb=12, d_ord=14, retry_counter=lv_retry_cnt
    )
    ref_i2 = brute_theta_exact_f([[0.1, 0.05], [0.05, -0.12]], [[1.0, 0.0], [0.0, 1.0]], R2_pad=12.0)
    err_i2_lv = max(
        abs(vals_i2_lv[a] * math.exp(-math.pi * float(D_min_i2[a]) / 4.0) - ref_i2[a]) for a in range(4)
    )
    assert lv_retry_cnt[0] >= 2, f"Expected cold retry path to execute (trials >= 2), got {lv_retry_cnt[0]}"
    assert gap_i2_lv > 0.0 and err_i2_lv < 1e-10, f"Forced Las Vegas retry failed: gap={gap_i2_lv}, err={err_i2_lv}"

    # Regression 8 (Round-3 fixed-point de_int <= 0 on exact zero-gap triple at S = 2^128 + negative-gap rejection):
    scale_128 = float(1 << 128)
    da_zg128 = [0.0, 0.49 / scale_128, 0.49 / scale_128, 0.98 / scale_128]
    _, max_de_zg128 = solve_wider_disk_factored_node(
        da_zg128,
        lambda j_l, tc: [float(1 << (4 - j_l)) * (1.0 + 1e-6 * cmath.exp(-0.05 * tc))] * 4,
        J=4,
        W_inv_eta=16.0,
        d_ord=4,
        N_fft=16,
        return_stats=True,
    )
    assert max_de_zg128 <= 0, f"Zero-gap fixed-point overflow: max_de_int={max_de_zg128}"
    neg_gap_rejected = False
    try:
        solve_wider_disk_factored_node(
            [Decimal(0), Decimal("0.4"), Decimal("0.4"), Decimal("1.0")],
            lambda j_l, tc: [1.0 + 0j] * 4,
            J=2,
            W_inv_eta=16.0,
            d_ord=4,
            N_fft=16,
            return_stats=False,
        )
    except ValueError:
        neg_gap_rejected = True
    assert neg_gap_rejected, "Negative-gap da input was not rejected by solve_wider_disk_factored_node!"
    neg_gap_tau_rejected = False
    try:
        _solve_tau_circle_fft_node_d(
            [Decimal(0), Decimal("0.4"), Decimal("0.4"), Decimal("0.801")],
            lambda j_l, tc: [1.0 + 0j] * 4,
            J=2,
            d_ord=4,
            N_fft=16,
        )
    except ValueError:
        neg_gap_tau_rejected = True
    assert neg_gap_tau_rejected, "Negative-gap (-1e-3) da input was not rejected by _solve_tau_circle_fft_node_d!"

    # Regression 9 (Round-3 extreme-pivot & extreme-skew boundary fuzz in float64 & Decimal sphere enumeration):
    for eps_1d in (1e-100, 1e-300, 1e100):
        _, _, lam_1d = coset_min_and_lam1_f([[eps_1d]])
        vr_1d = set(compute_voronoi_relevant_f([[eps_1d]]))
        assert abs(lam_1d - eps_1d) <= 1e-12 * eps_1d and vr_1d == {(-1,), (1,)}
    for a_sk, b_sk in ((1.0, 1e-20), (1.0, 1e20), (1.0, 1e40), (1e-8, 1e8)):
        _, _, lam_sk = coset_min_and_lam1_f([[a_sk, 0.0], [0.0, b_sk]])
        vr_sk = set(compute_voronoi_relevant_f([[a_sk, 0.0], [0.0, b_sk]]))
        exp_lam = min(a_sk, b_sk)
        assert abs(lam_sk - exp_lam) <= 1e-12 * exp_lam
        assert vr_sk == {(-1, 0), (1, 0), (0, -1), (0, 1)}
    _, _, lam_d200, vr_d200, _, _ = coset_min_voronoi_d(
        [[Decimal("1e-100"), Decimal(0)], [Decimal(0), Decimal("1e100")]]
    )
    assert lam_d200 == Decimal("1e-100") and set(vr_d200) == {(-1, 0), (1, 0), (0, -1), (0, 1)}

    # Regression 10 (Guardrail 3 displayed-inequality edge checks):
    # (a) Shared-Arc whole-segment geometric step eta_geo = min(delta_ang / (4 pi Q_0), 1 / (12 M_log)):
    #     Interior zeros: |h - z_r| >= (7/8) d_r => <= (8/7)*(1/8) = 1/7.
    #     Outer harmonic Borel-Caratheodory bound: |H'(h)| <= 2 R_an (M_log - Re H(0)) / (R_an - 2)^2 <= (1/5) M_log
    #     at R_an = 14.4 => outer integral <= (2 / (12 M_log)) * (1/5) M_log = 1/30; total <= 1/7 + 1/30 = 37/210 < 1/4!
    delta_ang_chk = math.pi / 96.0
    Q0_chk = 1.0
    r_chk = 1.0
    R_chk = math.cos(delta_ang_chk)
    d_exact_chk = math.hypot(r_chk - R_chk * math.cos(delta_ang_chk), -R_chk * math.sin(delta_ang_chk))
    eta_geo_chk = delta_ang_chk / (4.0 * math.pi * Q0_chk)
    assert abs(d_exact_chk - r_chk * math.sin(delta_ang_chk)) < 1e-15
    assert eta_geo_chk * r_chk <= d_exact_chk / (8.0 * Q0_chk)
    R_an_bc = 14.4
    A_bc = 10.0
    # Test H(z) = -100 + (A_bc / R_an_bc) * z (negative Re H(0) = -100!) via H_tilde(z) = H(z) - H(0):
    # Re H_tilde(0) = 0 identically and sup_{|z|<=R_an} Re H_tilde(z) <= A_bc = M_log, so
    # |H'(h)| = |H_tilde'(h)| <= 2 R_an M_log / (R_an - 2)^2 < (1/5) M_log regardless of Re H(0)!
    bc_coef = (2.0 * R_an_bc) / ((R_an_bc - 2.0) ** 2)
    h0_neg = -100.0
    M_log_tilde = A_bc  # sup Re(H(z) - H(0)) on |z| <= R_an_bc
    assert h0_neg < 0.0 and bc_coef < 0.20 and (A_bc / R_an_bc) <= bc_coef * M_log_tilde <= 0.20 * M_log_tilde
    assert abs((1.0 / 7.0) + (1.0 / 30.0) - (37.0 / 210.0)) < 1e-15 and (37.0 / 210.0) < 0.25
    # (b) Round-5 integer-q single-valuedness for non-integer S_tot = 3/2 via theta = S_tot * t, q = exp(pi i S_tot t):
    #     s = 2, a = (1, 1), Y = I_2, B_a = [[1, -1], [-1, 1]], S_tot = 1.5 => F(t=0) == F(t=2/S_tot) identically,
    #     and u_q = mu^2 / 16 obeys S_tot*(v^T Y v - d_a) - u_q*(v^T B_a v) >= (S_tot - 1/2)*(v^T Y v - d_a) - (mu^2/16)*s!
    S_tot_q = 1.5
    u_q_r5 = mu_sq / 16.0
    def _eval_F_q(t_val, im_theta=0.0):
        tot = 0j
        for n0 in range(-6, 6):
            v0 = n0 + 0.5
            for n1 in range(-6, 6):
                v1 = n1 + 0.5
                dq_y = (v0 * v0 + v1 * v1) - 0.5
                vBv = (v0 - v1) ** 2  # integer in Z_{>= 0} for v in Z^2 + (1/2, 1/2)!
                assert abs(vBv - round(vBv)) < 1e-12
                # Verify exact damping inequality S_tot*dq_y - u_q*vBv >= (S_tot - 0.5)*dq_y - u_q*2
                assert S_tot_q * dq_y - u_q_r5 * vBv >= (S_tot_q - 0.5) * dq_y - u_q_r5 * 2.0 - 1e-12
                ex = -math.pi * (S_tot_q * dq_y + im_theta * vBv)
                if ex > -60.0:
                    ph = math.pi * (S_tot_q * t_val * vBv)
                    tot += math.exp(ex) * complex(math.cos(ph), math.sin(ph))
        return tot
    F_t0 = _eval_F_q(0.0)
    F_tper = _eval_F_q(2.0 / S_tot_q)
    assert abs(F_t0 - F_tper) < 1e-13 and abs(F_t0) > 3.9
    # Verify outer disk |q| = exp(pi * u_q) (im_theta = -u_q) obeys M_R <= exp(pi * u_q * 2) * C_odd(S_tot - 0.5)^2
    F_outer = _eval_F_q(0.0, im_theta=-u_q_r5)
    c_odd_half = 2.0 * sum(math.exp(-math.pi * (S_tot_q - 0.5) * k * (k + 1)) for k in range(0, 10))
    assert abs(F_outer) <= math.exp(math.pi * u_q_r5 * 2.0) * (c_odd_half ** 2) + 1e-12
    # (c) Round-5 & Round-6 ill-conditioned / cancelled-pivot float64 dispatch regressions (5c A2 + 6c A1)
    #     and dynamic Decimal precision escalation beyond 2000 digits (6a C3: diag(1e-971, 1e971)):
    Y_5c = [[1.0, 0.000542105449242625], [0.000542105449242625, 2.938783180997668e-7]]
    Y_5c_dec = [[Decimal("1"), Decimal("0.000542105449242625")], [Decimal("0.000542105449242625"), Decimal("2.938783180997668e-7")]]
    _, _, lam_5c_dec, vr_5c_dec, _, _ = coset_min_voronoi_d(Y_5c_dec)
    exact_lam_5c_dec = Decimal(106788321013) / Decimal(625000000000000000000)
    assert abs(lam_5c_dec - exact_lam_5c_dec) <= Decimal("1e-35") * exact_lam_5c_dec
    exact_lam_5c_bin = float(
        Fraction(Y_5c[0][0]) * 9
        + 2 * Fraction(Y_5c[0][1]) * 3 * (-5534)
        + Fraction(Y_5c[1][1]) * 5534 * 5534
    )
    _, _, lam_5c = coset_min_and_lam1_f(Y_5c)
    vr_5c = set(compute_voronoi_relevant_f(Y_5c))
    assert abs(lam_5c - exact_lam_5c_bin) <= 1e-15 * exact_lam_5c_bin, f"5c A2 pivot regression failed: {lam_5c} vs {exact_lam_5c_bin}"
    assert (3, -5534) in vr_5c and (-3, 5534) in vr_5c and (3, -5534) in set(vr_5c_dec)

    Y_6c1 = [[1.0, -1.574206076427909], [-1.574206076427909, 2.478124810132838]]
    D_6c1, v0_6c1, _ = coset_min_and_lam1_f(Y_6c1)
    vr_6c1 = set(compute_voronoi_relevant_f(Y_6c1))
    gap_6c1, _, _ = voronoi_gap_cert_f(Y_6c1, D_6c1, v0_6c1, list(vr_6c1))
    assert {(85, 54), (-85, -54), (74, 47), (-74, -47)} <= vr_6c1
    assert abs(gap_6c1 - 1.1381720965264464e-5) < 1e-12, f"6c A1 Y1 gap failed: {gap_6c1}"

    Y_6c2 = [[1.0, 1.6152263746247661], [1.6152263746247661, 2.6089562758184464]]
    D_6c2, v0_6c2, _ = coset_min_and_lam1_f(Y_6c2)
    vr_6c2 = set(compute_voronoi_relevant_f(Y_6c2))
    gap_6c2, _, _ = voronoi_gap_cert_f(Y_6c2, D_6c2, v0_6c2, list(vr_6c2))
    assert {(323, -200), (-323, 200), (344, -213), (-344, 213), (21, -13), (-21, 13)} <= vr_6c2
    assert abs(gap_6c2 - 3.3454503474139585e-6) < 1e-12, f"6c A1 Y2 gap failed: {gap_6c2}"

    _, _, lam_971, vr_971, _, _ = coset_min_voronoi_d(
        [[Decimal("1e-971"), Decimal(0)], [Decimal(0), Decimal("1e971")]]
    )
    assert lam_971 == Decimal("1e-971") and set(vr_971) == {(-1, 0), (1, 0), (0, -1), (0, 1)}

    # (c2) Adversarial broken-branch test for stage1_shifted_circle_fft(..., return_cert=True):
    #      Injecting a zero-crossing (non-square / broken branch) top evaluator MUST flip branch_closed to False!
    _, _, bad_cert = stage1_shifted_circle_fft(
        None,
        [Decimal(0), Decimal("0.25")],
        None,
        lambda j_l, tc: [1.0 + 0j, (tc - 1.5) if j_l == 1 else (1.0 + 0j)],
        J=1,
        d_ord=8,
        ratio=0.5,
        N_fft=32,
        return_cert=True,
    )
    assert bad_cert["branch_closed"] is False, f"Broken branch was not caught: {bad_cert}"

    getcontext().prec = old_p_r3
    return dict(
        odd_zero_rejected=odd_rejected,
        exact_frac_vr_ok=True,
        near_tie_lv_err=err_nt3,
        sheared_shifted_err=err_r2_sh,
        max_wt_tail=max_wt_tail,
        forced_retry_err=err_i2_lv,
        forced_retry_trials=lv_retry_cnt[0],
        zero_gap_fp_max_de=max_de_zg128,
        extreme_pivot_ok=True,
    )


def verify_code_regressions_late(rng, mu_sq):
    # Regression 11 (Round-4 code/boundary fuzz: nearly-singular Cholesky escalation, subnormal shell,
    # exact cache non-aliasing, and fft_radix2 / ps_sqrt_raw input validation):
    old_p_r11 = getcontext().prec
    getcontext().prec = 130
    eps_ns = Decimal("1e-100")
    Y_ns = [[Decimal(1), Decimal(1) - eps_ns], [Decimal(1) - eps_ns, Decimal(1)]]
    _, _, lam_ns, vr_ns, _, _ = coset_min_voronoi_d(Y_ns)
    assert lam_ns == Decimal(2) * eps_ns and (1, -1) in set(vr_ns) and (-1, 1) in set(vr_ns)
    e_subnorm = exact_shell_log2_E(1, 5e-324)
    assert math.isfinite(e_subnorm) and e_subnorm > 500.0
    assert _upg_cached_shell(4, 1e-7) != _upg_cached_shell(4, 1e-8)
    assert _ext_cached_shell(4, 1e-7) != _ext_cached_shell(4, 1e-8)
    for bad_call in (lambda: fft_radix2([1.0, 2.0, 3.0]), lambda: ps_sqrt_raw([1.0], 3, 1.0)):
        got_ve = False
        try:
            bad_call()
        except ValueError:
            got_ve = True
        assert got_ve, "Expected ValueError on invalid fft_radix2 / ps_sqrt_raw input"
    getcontext().prec = old_p_r11

    # Regression 6 (Round-2 App D.1 exact radial integral ln(4 e rho / L) & domain checks in _math.py):
    rho_t, L_t, D_t = 2.58, 0.37, 2.08
    # (1/L) int_{-L/2}^{L/2} ln(C / |u|) du == ln(2 e C / L); for C = 2*rho -> ln(4 e rho / L), for C = D_max -> ln(2 e D_max / L)
    # Substitute u = (L/2) t^6 so du = 3 L t^5 dt and (2/L) int_0^{L/2} ln(C/u) du = int_0^1 6 t^5 ln(2 C / (L t^6)) dt
    for C_rad, exp_rad in ((2.0 * rho_t, math.log(4.0 * math.e * rho_t / L_t)), (D_t, math.log(2.0 * math.e * D_t / L_t))):
        n_r = 200
        ht = 1.0 / n_r
        acc_r = 0.0
        for k_r in range(1, n_r + 1):
            t_r = k_r * ht
            ft_r = 6.0 * (t_r ** 5) * math.log(2.0 * C_rad / (L_t * (t_r ** 6)))
            wt_r = 1.0 if k_r == n_r else (4.0 if (k_r & 1) else 2.0)
            acc_r += wt_r * ft_r
        num_rad = (ht / 3.0) * acc_r
        assert abs(num_rad - exp_rad) < 1e-8

    for bad_val in (0.0, -1.0, float("nan"), float("inf")):
        for fn_dom in (lambda v: exact_shell_log2_E(4, v), lambda v: blichfeldt_rho_upper(4, v)):
            raised = False
            try:
                fn_dom(bad_val)
            except ValueError:
                raised = True
            assert raised, f"Domain check failed to raise ValueError on {bad_val!r}"
    # Tiny positive scale_lam1_sq = 1e-15 must NOT clamp to 1e-12 (true bound > 1e-12 value)
    e_tiny15 = exact_shell_log2_E(4, 1e-15)
    e_tiny12 = exact_shell_log2_E(4, 1e-12)
    assert e_tiny15 > e_tiny12 + 10.0

    # Polya bad-set measure bound check on P(v) = v^2 - 1 at H = 1: meas({|v^2 - 1| < 1}) = 2*sqrt(2) <= 4*H
    assert 2.0 * math.sqrt(2.0) < 4.0 * 1.0

    # App D.3(1) Certified Parameter Table -> shifted linear confinement eta_w <= mu / (16 * sqrt(s+2)) for all s >= 1
    mu_val = math.sqrt(mu_sq)
    for s_lin in (1, 2, 3, 4, 5, 10, 50, 200):
        sig0Y = 1.0 / (4.0 * (s_lin + 2.0) * (2.0 * math.sqrt(2.0 * s_lin) + 6.0))
        sigw = sig0Y / math.sqrt(2.0)
        eta_w_cert = 2.0 * 0.25 * (math.sqrt(s_lin) + 6.0) * sigw
        assert eta_w_cert <= mu_val / (16.0 * math.sqrt(s_lin + 2.0))

    # App D.2(3) Exact zero-slice bijection VR(Y) = {v : (v, 0) in VR(B_tilde)} on shifted lattices
    for s_vr in (2, 3):
        Y_vr = [[1.2 + 0.2 * i if i == j else 0.15 * ((i + j) % 2 - 0.5) for j in range(s_vr)] for i in range(s_vr)]
        t_vr = [0.23, -0.31, 0.19][:s_vr]
        M2_vr = 0.25 * sum(Y_vr[i][i] for i in range(s_vr)) + 1.0
        vr_orig = set(compute_voronoi_relevant_f(Y_vr))
        # Build extended rank-(s+1) Gram matrix [[Y, -2 Y t], [-2 t^T Y, 4 t^T Y t + M^2]]
        Yt = [sum(Y_vr[i][j] * t_vr[j] for j in range(s_vr)) for i in range(s_vr)]
        tYt = sum(t_vr[i] * Yt[i] for i in range(s_vr))
        G_ext = [[0.0] * (s_vr + 1) for _ in range(s_vr + 1)]
        for i in range(s_vr):
            for j in range(s_vr):
                G_ext[i][j] = Y_vr[i][j]
            G_ext[i][s_vr] = -2.0 * Yt[i]
            G_ext[s_vr][i] = -2.0 * Yt[i]
        G_ext[s_vr][s_vr] = 4.0 * tYt + M2_vr
        vr_ext = compute_voronoi_relevant_f(G_ext)
        vr_slice0 = {v[:s_vr] for v in vr_ext if v[s_vr] == 0}
        assert vr_slice0 == vr_orig

    # App C.3(3) Exact vanishing order mult_{2 Omega_all0}(theta_1(0, .)) = m:
    # Single 2x2 block at 2*B = [[2i, 1], [1, 2i]]: value = 0, d/dOmega_{12} != 0
    s_1d_odd = sum((n + 0.5) * ((-1) ** n) * math.exp(-2.0 * math.pi * ((n + 0.5) ** 2)) for n in range(-5, 6))
    assert abs(s_1d_odd) > 0.20  # guarantees (d/dOmega_{12}) theta_{(1,1)}(0, 2B) = 2 pi i * (i * s_1d_odd^2) != 0

    # Sec. 1 reduced-shift raw theta_1 lower bound: theta_1(-(i/2) 2^L, i 2^L) > exp(pi 2^{L-2})
    for L_raw in (1, 2):
        Y_raw = float(1 << L_raw)
        th1_raw = sum(
            math.exp(-math.pi * Y_raw * ((n + 0.5) ** 2) + 2.0 * math.pi * (n + 0.5) * (0.5 * Y_raw))
            for n in range(-8, 9)
        )
        assert th1_raw > math.exp(math.pi * (2.0 ** (L_raw - 2)))

    # Regression checks for exact VR & unclamped Cholesky on near-tied / small-pivot SPD inputs
    L_small = cholesky_f([[1e-20]])
    assert abs(L_small[0][0] - 1e-10) < 1e-22
    vr_nt = set(compute_voronoi_relevant_f([[1.0, 1e-12], [1e-12, 1.0]]))
    assert vr_nt == {(-1, 0), (1, 0), (0, -1), (0, 1), (1, -1), (-1, 1)}

    return {}
