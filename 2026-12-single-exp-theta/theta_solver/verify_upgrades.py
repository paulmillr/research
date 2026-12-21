"""Deterministic live verification suite for Sec. 3, Sec. 3-4, and Sec. 6 upgrades."""
import cmath
from decimal import Decimal, getcontext
from itertools import product
import math
import random

from ._math import exact_cartan_level_Q
from .core import (
    brute_theta_exact_f,
    cholesky_f,
    compute_voronoi_relevant_f,
    coset_min_and_lam1_f,
    fast_mod4_near_ties_f,
    make_goe_matrix,
    make_y_compat_goe,
    mat_mul_vec_T,
    voronoi_gap_cert_f,
)
from .wunit import (
    D0,
    D1,
    D2,
    D4,
    DHALF,
    _brute_norm_theta_exact_d,
    _cached_shell_log2_E,
    _make_unimodular_int_matrix,
    _make_w_compat_goe_d,
    _matmul_d,
    _quad_int_d,
    _to_dec_mat,
    _transpose_d,
    _voronoi_gap_cert_d,
    build_scale_flattened_metric_d,
    coset_min_voronoi_d,
    exact_wunit_level_Q,
    greedy_successive_minima_from_vr_d,
    solve_k2_ky_free,
)
from .cartan_costs import (
    exact_tight_level_Qpt,
    exact_wunit_tight_level_Qpt,
    find_B0_tight,
    solve_wider_disk_factored_node,
    tight_cartan_inner_bits,
)
from .derand import (
    _brute_g_norm_exact_f,
    _brute_theta_diff_exact,
    _lll_check_and_gso_bounds,
    _min_eigenvalue_jacobi_f,
    build_kronecker_delta_y_dec,
    decimal_voronoi_and_gap_cert,
)

def verify_upgrades(fast_witness: bool = False):
    """Run the deterministic live upgrade verification suite across Sec. 3, Sec. 3-4, and Sec. 6.

    Pure Python stdlib. Runs in < 3s when fast_witness=True and < 15s when fast_witness=False on pypy3.
    """
    old_prec = getcontext().prec
    try:
        return _verify_upgrades_impl(fast_witness=fast_witness)
    finally:
        getcontext().prec = old_prec


def _verify_upgrades_impl(fast_witness: bool = False):
    old_prec = getcontext().prec
    getcontext().prec = 100

    # --------------------------------------------------------------------------
    # 1. Sec. 3 (W_unit): Exact lam1^2(W_unit)=mu^2, K_W <= s/4, Abel bound,
    #    lam1-monotonicity, and live zero-oracle extreme-skew / large-lam1 E2E!
    # --------------------------------------------------------------------------
    rng92 = random.Random(2026092 + 405)
    U_rot = _make_unimodular_int_matrix(3, rng92, steps=5)
    U_d = [[Decimal(x) for x in row] for row in U_rot]
    D_rot = [[D1, D0, D0], [D0, Decimal("1e10"), D0], [D0, D0, Decimal("1e20")]]
    Y_rot = _matmul_d(_transpose_d(U_d), _matmul_d(D_rot, U_d))

    wunit_cases = [
        (
            "Ultra-Skew diag(1,1e20,1e40)",
            _to_dec_mat([[-0.21, 0.37, 0.49], [0.37, 0.11, -0.44], [0.49, -0.44, 0.33]]),
            [[D1, D0, D0], [D0, Decimal("1e20"), D0], [D0, D0, Decimal("1e40")]],
        ),
        (
            "Large lam1 1e40 * I_3",
            _to_dec_mat([[0.29, -0.41, 0.13], [-0.41, 0.37, 0.5], [0.13, 0.5, -0.23]]),
            [[Decimal("1e40"), D0, D0], [D0, Decimal("1e40"), D0], [D0, D0, Decimal("1e40")]],
        ),
        (
            "Large (1e20,1e30,1e40)",
            _to_dec_mat([[-0.18, 0.44, -0.27], [0.44, 0.09, 0.36], [-0.27, 0.36, 0.47]]),
            [[Decimal("1e20"), D0, D0], [D0, Decimal("1e30"), D0], [D0, D0, Decimal("1e40")]],
        ),
        (
            "Rotated U^T(1,1e10,1e20)U",
            _to_dec_mat([[0.12, -0.38, 0.27], [-0.38, 0.41, -0.15], [0.27, -0.15, -0.29]]),
            Y_rot,
        ),
    ]
    if not fast_witness:
        wunit_cases.extend([
            (
                "Obs 1.2(2) Omega_2 (s=4)",
                _to_dec_mat([[0, 0.5, 0, 0], [0.5, 0, 0, 0], [0, 0, 0, 0.25], [0, 0, 0.25, 0]]),
                [[D1 if i == j else D0 for j in range(4)] for i in range(4)],
            ),
            (
                "Skewed Obs 1.2(2) 4D (1e20)",
                _to_dec_mat([
                    [0.0, 0.25, 0.0, 0.0],
                    [0.25, 0.0, 0.5, 0.0],
                    [0.0, 0.5, 0.0, 0.25],
                    [0.0, 0.0, 0.25, 0.0],
                ]),
                [
                    [D1, D0, D0, D0],
                    [D0, Decimal("1e20"), D0, D0],
                    [D0, D0, Decimal("1e20"), D0],
                    [D0, D0, D0, Decimal("1e20")],
                ],
            ),
        ])

    rng92_e2e = random.Random(2026092 + 4)
    wunit_metric_summary = {}
    wunit_e2e_summary = {}
    mu_sq_siegel_d = Decimal(3).sqrt() / D2
    for label, X, Y in wunit_cases:
        s = len(Y)
        D_min_Y, v0_rep, lam1_y, vr_y, U_lll, R_lll = coset_min_voronoi_d(Y)
        _, _, mu_sq, _, _, L_W, W = build_scale_flattened_metric_d(Y, vr_y)
        _, _, lam1_w, _, _, _ = coset_min_voronoi_d(W)
        lam_ratio = float(lam1_w / mu_sq)
        assert abs(lam_ratio - 1.0) < 1e-12
        assert abs(float(mu_sq - mu_sq_siegel_d)) < 1e-15

        # Verify K_W <= s/4 and excess-aware Abel bound across all cosets & shifts
        K_Y_val = float((max(D_min_Y) / D4) / lam1_y)
        ratio_cap = mu_sq / lam1_y
        max_kw = D0
        max_abel = Decimal("-1e99")
        for a in range(1, 1 << s):
            v0 = v0_rep[a]
            r0 = (_quad_int_d(W, v0) / D4) / mu_sq
            if r0 > max_kw:
                max_kw = r0
            for r in [tuple([0] * s)] + vr_y:
                v_int = tuple(v0[k] + 2 * r[k] for k in range(s))
                dv = (_quad_int_d(Y, v_int) - D_min_Y[a]) / D4
                vW = _quad_int_d(W, v_int) / D4
                slack = (vW - ratio_cap * dv) / mu_sq - Decimal(s) / D4
                assert vW <= dv + (Decimal(s) / D4) * mu_sq + Decimal("1e-35") * max(D1, dv)
                if slack > max_abel:
                    max_abel = slack
        assert max_kw <= Decimal(s) / D4 + Decimal("1e-35")
        assert max_abel <= Decimal("1e-35")
        wunit_metric_summary[label] = dict(
            K_Y=K_Y_val, K_W=float(max_kw), lam1_W_ratio=lam_ratio, abel_max=float(max_abel)
        )

        # Live zero-oracle end-to-end Thm 4.3 solve (k=2, ZERO Mod-4 BFS!)
        wunit_witness_e2e = {"Ultra-Skew diag(1,1e20,1e40)", "Large lam1 1e40 * I_3"}
        if fast_witness and label not in wunit_witness_e2e:
            continue
        DX, _, _ = _make_w_compat_goe_d(L_W, rng92_e2e, max_norm=0.40)
        r0_val = 0.12
        M_ch = 12 if fast_witness else 16
        nodes_ch = [r0_val * math.cos((2 * k + 1) * math.pi / (2 * M_ch)) for k in range(M_ch)]
        while True:
            DY, _, _ = _make_w_compat_goe_d(L_W, rng92_e2e, max_norm=0.22 / (s + 2.0))
            ok_gap = True
            stage0_nodes = []
            for zk in nodes_ch:
                zk_d = Decimal(repr(zk))
                Yk_chk = [[Y[i][j] + zk_d * DY[i][j] for j in range(s)] for i in range(s)]
                Dkc, vkc, _, vrkc, _, _ = coset_min_voronoi_d(Yk_chk)
                g_chk, _, ev_chk = _voronoi_gap_cert_d(Yk_chk, Dkc, vkc, vrkc)
                assert ev_chk < 2 * (1 << (2 * s))
                if float(g_chk) < 1e-6:
                    ok_gap = False
                    break
                stage0_nodes.append((Dkc, vkc, g_chk))
            if ok_gap:
                break
        exact_norm = _brute_norm_theta_exact_d(X, Y, D_min_Y, U_lll, R_lll, R2_pad=14.0)
        est_norm, min_gap, max_J, max_shift = solve_k2_ky_free(
            X, Y, DX, DY, D_min_Y, r0=r0_val, M_cheb=M_ch, d_ord=20, precomputed_stage0=stage0_nodes
        )
        err = max(abs(est_norm[a] - exact_norm[a]) for a in range(1 << s))
        err_tol = 1e-11 if s <= 3 else 1e-9
        assert err < err_tol, f"Sec. 3 E2E error >= {err_tol} on {label}: {err}"
        assert max_shift < 0.25
        wunit_e2e_summary[label] = dict(K_Y=K_Y_val, err=err, min_gap=min_gap, max_J=max_J, max_shift=max_shift)

    # Verify strict non-increasing monotonicity of M, Q_pt, Q_circ across lam1^2 in {sqrt(3)/2, 10, 1e4, 1e8, 1e20}
    lam1_grid = (math.sqrt(3.0) / 2.0, 10.0, 1e4, 1e8, 1e20)
    for s_m in (3, 41, 100):
        dY_m = 1.0 / (16.0 * (s_m + 2.0))
        for j_m in (0, 5, 12):
            ms_l, qpt_l, qc_l = [], [], []
            for l1_val in lam1_grid:
                mu_v = min(math.sqrt(3.0) / 2.0, l1_val)
                log2_Eb = _cached_shell_log2_E(s_m, 0.75 * l1_val) + (math.pi * s_m * mu_v) / (16.0 * math.log(2.0))
                M_v = math.ceil((1000.0 + log2_Eb) / math.log2(2.0 + math.sqrt(3.0)))
                M_v += M_v % 2
                _, qpt_v, qc_v, _ = exact_wunit_level_Q(s_m, j_m, M_v, 200.0, 150, delta_Y=dY_m, lam1_sq=l1_val)
                ms_l.append(M_v)
                qpt_l.append(qpt_v)
                qc_l.append(qc_v)
            assert all(ms_l[i] >= ms_l[i + 1] for i in range(len(ms_l) - 1))
            assert all(qpt_l[i] >= qpt_l[i + 1] for i in range(len(qpt_l) - 1))
            assert all(qc_l[i] >= qc_l[i + 1] for i in range(len(qc_l) - 1))

    # --------------------------------------------------------------------------
    # 2. Sec. 3-4 (O(s^3 log s) Cartan + W=16 Zero-exp ldexp Circle-FFT)
    # --------------------------------------------------------------------------
    rng93_1 = random.Random(2026093 + 1)
    checked_id = 0
    max_id_err = 0.0
    min_w_ratio = float("inf")
    s_id_list = (2, 3, 4) if fast_witness else (2, 3, 4, 5)
    for s in s_id_list:
        Y_Z = [[1.0 if i == j else 0.0 for j in range(s)] for i in range(s)]
        Y_A = [[2.0 if i == j else 1.0 for j in range(s)] for i in range(s)]
        R_hkz = [[1.0 if i == j else (-0.5 if i < j else 0.0) for j in range(s)] for i in range(s)]
        Y_H = [[sum(R_hkz[k][i] * R_hkz[k][j] for k in range(s)) for j in range(s)] for i in range(s)]
        A_r = [[rng93_1.gauss(0, 1) for _ in range(s)] for _ in range(s)]
        Y_R = [[sum(A_r[k][i] * A_r[k][j] for k in range(s)) / s + (0.75 if i == j else 0.0) for j in range(s)] for i in range(s)]
        for Y in (Y_Z, Y_A, Y_H, Y_R):
            D_m, v0_r, lam1 = coset_min_and_lam1_f(Y)
            L = cholesky_f(Y)
            found = fast_mod4_near_ties_f(Y, D_m, v0_r, lam1, 0.999)
            for v, a_mask, _ in found.values():
                if a_mask == 0:
                    continue
                v0 = v0_r[a_mask]
                if v == v0 or all(v[k] == -v0[k] for k in range(s)):
                    continue
                u0 = mat_mul_vec_T(L, [0.5 * x for x in v0])
                uv = mat_mul_vec_T(L, [0.5 * x for x in v])
                da_v = sum(x * x for x in u0)
                Uv = sum(x * x for x in uv)
                Delta = Uv - da_v
                if Delta > lam1 + 1e-11:
                    continue
                D_ip = sum(uv[i] * u0[i] for i in range(s))
                w_sq = Uv - (D_ip * D_ip) / da_v
                x_nm = sum((uv[i] - u0[i]) ** 2 for i in range(s))
                y_np = sum((uv[i] + u0[i]) ** 2 for i in range(s))
                lhs = 4.0 * da_v * w_sq + Delta * Delta
                rhs = x_nm * y_np
                err = abs(lhs - rhs)
                if err > max_id_err:
                    max_id_err = err
                assert err < 1e-10 * max(1.0, rhs)
                assert w_sq >= 0.5 * (lam1 + max(0.0, Delta)) - 1e-10
                assert w_sq >= lam1 - (lam1 * lam1) / (4.0 * da_v) - 1e-10
                if w_sq / lam1 < min_w_ratio:
                    min_w_ratio = w_sq / lam1
                checked_id += 1
    assert checked_id > 200 and min_w_ratio >= 0.5 - 1e-10

    # B_0(0)/s drop, matched Q_pt(0) drops (both W_unit and Y-metric, same tau_min = 1.0),
    # and strictly apples-to-apples Q_circ / Q_pt drops (matched k=3 vs k=3 and k=2 vs k=2 at identical M, K, J)
    sq3_2 = math.sqrt(3.0) / 2.0
    b0_s16 = find_B0_tight(16, sq3_2, 1.0, 8.0) / 16.0
    b0_s280 = find_B0_tight(280, sq3_2, 1.0, 140.0) / 280.0
    old_b0_280 = (81.0 / (16.0 * math.pi * sq3_2)) * (_cached_shell_log2_E(280, sq3_2) * math.log(2.0) + 3.5)
    assert b0_s280 < b0_s16 and old_b0_280 / (b0_s280 * 280.0) > 4.5

    qpt_drops_wunit = {}
    qpt_drops_ymetric = {}
    qcirc_ratio_drops_k3 = {}
    qcirc_ratio_drops_k2 = {}
    for s_q, M_q, K_q, J_q, B_q in (
        (41, 2426, 200, 36, 4500.0),
        (50, 2704, 200, 37, 5000.0),
        (210, 137240, 2000, 730, 262144.0),
    ):
        # 1) Strictly matched W_unit metric (same delta_Y = 0.0, same tau_min = 1.0, same M, K, J)
        _, q0_wu_old, _, _ = exact_wunit_level_Q(s_q, 0, M_q, K_q, J_q, delta_Y=0.0)
        q0_wu_new = exact_wunit_tight_level_Qpt(s_q, 0, M_q, K_q, J_q, delta_Y=0.0, tau_min=1.0)
        drop_wu = q0_wu_old / q0_wu_new
        assert 12.0 < drop_wu < 25.0
        qpt_drops_wunit[s_q] = drop_wu

        # 2) Strictly matched Y-metric (K_Y = 0.5*s, same tau_min = 1.0, same M, K, J)
        _, q0_y_old, _, _ = exact_cartan_level_Q(s_q, 0, M_q, K_q, J_q, K_Y=0.5 * s_q, lam1_sq=sq3_2)
        q0_y_new = exact_tight_level_Qpt(s_q, 0, M_q, K_q, J_q, K_Y=0.5 * s_q, lam1_sq=sq3_2, tau_min=1.0)
        drop_y = q0_y_old / q0_y_new
        assert 12.0 < drop_y < 25.0
        qpt_drops_ymetric[s_q] = drop_y

        # 3) Strictly matched Q_circ / Q_pt ratio drops: k=3 vs k=3 and k=2 vs k=2 at identical (M, K, J)
        _, info_k3 = tight_cartan_inner_bits(s_q, B_q, "k3", 0.0, 0.5, 16.0, return_info=True)
        _, q0_old_k3, qc0_old_k3, _ = exact_cartan_level_Q(
            s_q, 0, info_k3["M"], info_k3["K"], info_k3["J"], K_Y=0.5 * s_q, lam1_sq=sq3_2
        )
        r_old_k3 = qc0_old_k3 / q0_old_k3
        r_new_k3 = info_k3["ratio"]
        drop_k3 = r_old_k3 / r_new_k3
        assert drop_k3 > 45.0
        qcirc_ratio_drops_k3[s_q] = (r_old_k3, r_new_k3, drop_k3)

        _, info_k2 = tight_cartan_inner_bits(s_q, B_q, "k2", 0.0, 0.5, 16.0, return_info=True)
        _, q0_old_k2, qc0_old_k2, _ = exact_cartan_level_Q(
            s_q, 0, info_k2["M"], info_k2["K"], info_k2["J"], K_Y=0.5 * s_q, lam1_sq=sq3_2
        )
        r_old_k2 = qc0_old_k2 / q0_old_k2
        r_new_k2 = info_k2["ratio"]
        drop_k2 = r_old_k2 / r_new_k2
        assert drop_k2 > 45.0
        qcirc_ratio_drops_k2[s_q] = (r_old_k2, r_new_k2, drop_k2)

    # Live zero-oracle W = 16 zero-exp ldexp solver (max_de_int == 0) on Obs 1.2(2) Omega_2, Obs 2.3(1-2) w*I_4, Skewed(1,50,2500)
    rng93_3 = random.Random(2026093 + 3)
    tight_cases = [
        (
            "Obs 1.2(2) Omega_2",
            [[0.0, 0.5, 0.0, 0.0], [0.5, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.25], [0.0, 0.0, 0.25, 0.0]],
            [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)],
        ),
        (
            "Obs 2.3(1-2) w*I_4",
            [[0.5 if i == j else 0.0 for j in range(4)] for i in range(4)],
            [[sq3_2 if i == j else 0.0 for j in range(4)] for i in range(4)],
        ),
        (
            "Skewed diag(1,50,2500)",
            [[0.25, 0.5, -0.25], [0.5, -0.3, 0.4], [-0.25, 0.4, 0.15]],
            [[1.0, 0.0, 0.0], [0.0, 50.0, 0.0], [0.0, 0.0, 2500.0]],
        ),
    ]
    M_cheb_93 = 12 if fast_witness else 14
    r0_93 = 0.14
    nodes_93 = [r0_93 * math.cos((2 * k + 1) * math.pi / (2 * M_cheb_93)) for k in range(M_cheb_93)]
    bw_93 = [((-1) ** k) * math.sin((2 * k + 1) * math.pi / (2 * M_cheb_93)) for k in range(M_cheb_93)]
    raw_93 = [bw_93[k] / (-nodes_93[k]) for k in range(M_cheb_93)]
    denom_93 = sum(raw_93)
    wts_93 = [r / denom_93 for r in raw_93]

    tight_solver_summary = {}
    tight_witness_labels = {"Skewed diag(1,50,2500)"}
    for label, X, Y in tight_cases:
        s = len(Y)
        N2 = 1 << s
        D_m, _, lam1_y = coset_min_and_lam1_f(Y)
        K_Y_val = (0.25 * max(D_m)) / lam1_y
        DX, _ = make_y_compat_goe(Y, rng93_3, max_norm=0.22)
        DY, _ = make_y_compat_goe(Y, rng93_3, max_norm=0.22 / max(1.0, K_Y_val))
        if fast_witness and label not in tight_witness_labels:
            continue
        exact = brute_theta_exact_f(X, Y)
        acc = [0j] * N2
        max_de_case = -10 ** 9
        for k, zk in enumerate(nodes_93):
            Xk = [[X[i][j] + zk * DX[i][j] for j in range(s)] for i in range(s)]
            Yk = [[Y[i][j] + zk * DY[i][j] for j in range(s)] for i in range(s)]
            Dk, v0k, _ = coset_min_and_lam1_f(Yk)
            vrk = compute_voronoi_relevant_f(Yk)
            gap_k, _, ev_k = voronoi_gap_cert_f(Yk, Dk, v0k, vrk)
            assert ev_k < 2 * (1 << (2 * s))
            J_gap = max(4, math.ceil(math.log2(14.0 / gap_k)))
            da_k = [0.25 * Dk[a] for a in range(N2)]
            getcontext().prec = 50
            zk_d = Decimal(repr(zk))
            Xk_d = [[Decimal(repr(X[i][j])) + zk_d * Decimal(repr(DX[i][j])) for j in range(s)] for i in range(s)]
            qX_dec = [_quad_int_d(Xk_d, v0k[a]) / D4 for a in range(N2)]
            _top_cache = {}

            def top_eval_k2(j_lvl, _tau_c, _qX=qX_dec, _c=_top_cache):
                hit = _c.get(j_lvl)
                if hit is not None:
                    return hit
                sc_d = Decimal(1 << j_lvl)
                out = [1.0 + 0j]
                for a in range(1, N2):
                    ph_mod2 = float((sc_d * _qX[a]) % D2)
                    out.append(2.0 * cmath.exp(1j * math.pi * ph_mod2))
                _c[j_lvl] = out
                return out

            vals_k, max_de_k = solve_wider_disk_factored_node(
                da_k, top_eval_k2, J=J_gap, W_inv_eta=16.0, d_ord=18, N_fft=32, return_stats=True
            )
            if max_de_k > max_de_case:
                max_de_case = max_de_k
            wk = wts_93[k]
            for a in range(N2):
                acc[a] += wk * vals_k[a]
        err = max(abs(acc[a] - exact[a]) for a in range(N2))
        assert max_de_case == 0, f"Expected max_de_int == 0 on {label}, got {max_de_case}"
        assert err < 1e-12, f"Sec. 3-4 W=16 zero-exp solver error >= 1e-12 on {label}: {err}"
        tight_solver_summary[label] = dict(err=err, max_de_int=max_de_case)

    # --------------------------------------------------------------------------
    # 3. Sec. 6 (Derandomization)
    # --------------------------------------------------------------------------
    getcontext().prec = 160
    B_tgt_94 = 40
    derand_kron_cases = [
        ("Obs 1.2(2) Omega_2", [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]),
        ("Skewed(1,50,2500)", [[1.0, 0.0, 0.0], [0.0, 50.0, 0.0], [0.0, 0.0, 2500.0]]),
    ]
    if not fast_witness:
        derand_kron_cases.append(("Obs 2.3(1-2) w*I_4", [[sq3_2 if i == j else 0.0 for j in range(4)] for i in range(4)]))

    derand_kron_summary = {}
    for name, Y in derand_kron_cases:
        s = len(Y)
        N_tri = s * (s + 1) // 2
        is_lll, _, _, _, _, M_adapt = _lll_check_and_gso_bounds(Y)
        assert is_lll
        D_min_f, _, lam1_f = coset_min_and_lam1_f(Y)
        K_Y = (0.25 * max(D_min_f)) / lam1_f
        lam_min = _min_eigenvalue_jacobi_f(Y)
        log2_E = _cached_shell_log2_E(s, 0.5 * lam1_f)
        B_in = B_tgt_94 + math.ceil(log2_E) + math.ceil(math.log2(max(1.0, s / lam_min))) + 6
        scale_in = Decimal(1 << B_in)
        Y_tilde = [[Decimal(int(round(Y[i][j] * (1 << B_in)))) / scale_in for j in range(s)] for i in range(s)]
        _, _, _, gap_unpert, _, _, _, _ = decimal_voronoi_and_gap_cert(Y_tilde, Y)
        assert gap_unpert == D0

        q_bits = math.ceil(math.log2(2 * M_adapt + 2))
        Q_int = 1 << q_bits
        e_scale = max(
            B_in + math.ceil(math.log2(8 * M_adapt)) + 1,
            math.ceil(math.log2(max(2.0, 16.0 * (2.0 * K_Y + 1.0) / lam_min))) + 1,
        )
        eps_dec = D1 / Decimal(1 << e_scale)
        DY_dec, n_entries = build_kronecker_delta_y_dec(s, Q_int, eps_dec)
        assert n_entries == N_tri
        Y_det = [[Y_tilde[i][j] + DY_dec[i][j] for j in range(s)] for i in range(s)]
        _, _, vr_det, gap_brute, gap_vr, _, _, evals = decimal_voronoi_and_gap_cert(Y_det, Y)
        assert gap_brute == gap_vr and evals < 2 * (1 << (2 * s))
        gap_lb = (eps_dec / Decimal(8)) / (Decimal(Q_int) ** (N_tri - 1))
        assert gap_vr >= gap_lb > D0

        if name == "Obs 2.3(1-2) w*I_4":
            sq3_2_d = Decimal(3).sqrt() / D2
            Y_orig_dec = [[sq3_2_d if i == j else D0 for j in range(s)] for i in range(s)]
        else:
            Y_orig_dec = [[Decimal(repr(Y[i][j])) for j in range(s)] for i in range(s)]
        max_th_diff = max(abs(x) for x in _brute_theta_diff_exact(Y_orig_dec, Y_det, Y, R2_pad=12.0))
        assert 0.0 < max_th_diff < 2.0 ** (-(B_tgt_94 + 3))
        derand_kron_summary[name] = dict(
            Delta_min=float(gap_vr), LB=float(gap_lb), Q=Q_int, evals=evals, vr_size=len(vr_det), d_th=max_th_diff
        )

    # (ii) Y = 2^40 * I_4 discretization test (B_rnd = 35 fails > 1.0, B_rnd = 75 passes < 1e-10)
    rng94 = random.Random(2026094 + 40)
    s4 = 4
    X_om2 = [[0.0, 0.5, 0.0, 0.0], [0.5, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.25], [0.0, 0.0, 0.25, 0.0]]
    A_cont = make_goe_matrix(s4, rng94, 0.10)
    L_scale = 40
    scale_Y_dec = Decimal(1 << L_scale)
    zeta0_dec = Decimal("0.13")
    A_hp = [[D0] * s4 for _ in range(s4)]
    for i in range(s4):
        for j in range(i, s4):
            fine = Decimal(rng94.randint(0, (1 << 60) - 1)) / Decimal(1 << 110)
            A_hp[i][j] = A_hp[j][i] = Decimal(repr(A_cont[i][j])) + fine

    def eval_g15_scaled_dec(A_mat_dec):
        X_eff_dec = [
            [Decimal(repr(X_om2[i][j])) + zeta0_dec * scale_Y_dec * A_mat_dec[i][j] for j in range(s4)]
            for i in range(s4)
        ]
        acc_g = 0j
        for v_int in product((-1, 1), repeat=4):
            ph = (_quad_int_d(X_eff_dec, v_int) / D2) % D2
            acc_g += cmath.exp(1j * math.pi * float(ph))
        return acc_g

    def round_mat_dec(A_mat_dec, bits_q):
        sc_d = Decimal(1 << bits_q)
        return [[(A_mat_dec[i][j] * sc_d).to_integral_value() / sc_d for j in range(s4)] for i in range(s4)]

    g_y40_exact = eval_g15_scaled_dec(A_hp)
    g_y40_b35 = eval_g15_scaled_dec(round_mat_dec(A_hp, 35))
    g_y40_b75 = eval_g15_scaled_dec(round_mat_dec(A_hp, 35 + L_scale))
    y40_rel_35 = abs(g_y40_b35 - g_y40_exact) / abs(g_y40_exact)
    y40_rel_75 = abs(g_y40_b75 - g_y40_exact) / abs(g_y40_exact)
    assert y40_rel_35 > 1.0 and y40_rel_75 < 1e-10

    # (iii) Snapped-vs-unsnapped X_adv reconciliation using actual W_unit conjugation L_W^T A_star L_W
    # (at Y_adv = I_4, L_W = mu * I_4 with mu^2 = sqrt(3)/2, so Delta_X = L_W^T A_star L_W = mu^2 * A_star)
    rng94_adl = random.Random(2026094 + 30)
    Y2_I4 = [[2.0 if i == j else 0.0 for j in range(s4)] for i in range(s4)]
    for _ in range(20):
        for i in range(s4):
            for j in range(i, s4):
                rng94_adl.randint(-8, 8)
    A_raw_adl = make_goe_matrix(s4, rng94_adl, 0.08)
    A_star = [[round(A_raw_adl[i][j] * 4096.0) / 4096.0 for j in range(s4)] for i in range(s4)]
    mu_sq_i4 = math.sqrt(3.0) / 2.0
    Delta_X_star = [[mu_sq_i4 * A_star[i][j] for j in range(s4)] for i in range(s4)]
    zeta0 = 0.13
    sgn12 = 1.0 if (zeta0 * Delta_X_star[0][1]) >= 0.0 else -1.0
    X_adv_unsnapped = [
        [(0.5 * sgn12 if ((i == 0 and j == 1) or (i == 1 and j == 0)) else 0.0) - zeta0 * Delta_X_star[i][j]
         for j in range(s4)]
        for i in range(s4)
    ]
    assert all(abs(X_adv_unsnapped[i][j]) <= 0.5 for i in range(s4) for j in range(s4))
    X_adv_snap = [[round(X_adv_unsnapped[i][j] * 16.0) / 16.0 for j in range(s4)] for i in range(s4)]
    th_unsnap = brute_theta_exact_f(
        [[2.0 * (X_adv_unsnapped[i][j] + zeta0 * Delta_X_star[i][j]) for j in range(s4)] for i in range(s4)],
        Y2_I4, R2_pad=8.0,
    )
    unsnapped_kill = max(abs(th_unsnap[m]) for m in (3, 7, 11, 15))
    th_snap = brute_theta_exact_f(
        [[2.0 * (X_adv_snap[i][j] + zeta0 * Delta_X_star[i][j]) for j in range(s4)] for i in range(s4)],
        Y2_I4, R2_pad=8.0,
    )
    snapped_min_g = min(abs(th_snap[a]) * math.exp(math.pi * 0.5 * bin(a).count("1")) for a in range(16))
    assert unsnapped_kill <= 1e-16 and snapped_min_g > 0.1

    # (iv) Tie-free near-zero 1D scalar hitting-grid escape (< 1e-4 -> > 0.1)
    Y_nz = [[1.0, 0.02, -0.015], [0.02, 1.05, 0.03], [-0.015, 0.03, 1.12]]
    X_nz = [[0.0, 0.012926, -0.457572], [0.012926, 0.0, 0.347816], [-0.457572, 0.347816, 0.0]]
    Y_nz_dec = [[Decimal(repr(Y_nz[i][j])) for j in range(3)] for i in range(3)]
    _, _, _, gap_nz_b, gap_nz_v, _, _, _ = decimal_voronoi_and_gap_cert(Y_nz_dec, Y_nz)
    assert gap_nz_b == gap_nz_v and gap_nz_v >= Decimal("0.015")
    Y2_nz = [[2.0 * Y_nz[i][j] for j in range(3)] for i in range(3)]
    D2_nz, _, _ = coset_min_and_lam1_f(Y2_nz)
    g_nz_0 = _brute_g_norm_exact_f([[2.0 * X_nz[i][j] for j in range(3)] for i in range(3)], Y2_nz, D2_nz, R2_pad=10.0)
    nz_t0_min = min(abs(g_nz_0[a]) for a in range(8))
    t_grid = [-0.24 + 0.48 * r / 15.0 for r in range(16)]
    best_nz_min = 0.0
    for t_val in t_grid:
        Xt2 = [[2.0 * (X_nz[i][j] + t_val * Y_nz[i][j]) for j in range(3)] for i in range(3)]
        g_nt = _brute_g_norm_exact_f(Xt2, Y2_nz, D2_nz, R2_pad=10.0)
        best_nz_min = max(best_nz_min, min(abs(g_nt[a]) for a in range(8)))
    assert nz_t0_min < 1e-4 and best_nz_min > 0.1

    getcontext().prec = old_prec
    return dict(
        wunit=dict(
            metrics=wunit_metric_summary,
            e2e=wunit_e2e_summary,
            monotonicity_ok=True,
        ),
        tight_cartan=dict(
            near_id_checked=checked_id,
            max_id_err=max_id_err,
            min_w_ratio=min_w_ratio,
            b0_over_s_16=b0_s16,
            b0_over_s_280=b0_s280,
            b0_gain_280=old_b0_280 / (b0_s280 * 280.0),
            qpt_drops=qpt_drops_wunit,
            qpt_drops_wunit=qpt_drops_wunit,
            qpt_drops_ymetric=qpt_drops_ymetric,
            qcirc_ratio_drops=qcirc_ratio_drops_k3,
            qcirc_ratio_drops_k3=qcirc_ratio_drops_k3,
            qcirc_ratio_drops_k2=qcirc_ratio_drops_k2,
            solver=tight_solver_summary,
        ),
        derand=dict(
            kronecker=derand_kron_summary,
            y40_rel_35=y40_rel_35,
            y40_rel_75=y40_rel_75,
            unsnapped_kill=unsnapped_kill,
            snapped_min_g=snapped_min_g,
            nz_gap=float(gap_nz_v),
            nz_t0_min=nz_t0_min,
            nz_grid_max_min=best_nz_min,
        ),
    )


