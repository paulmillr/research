"""Live small-rank Algorithm A.4 Las Vegas loop and Theorem 6.2(2) deterministic 1D-grid witnesses."""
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
from .proof_checks import _spec_norm_sym


def verify_live_las_vegas_loop():
    """Small-rank float64/Decimal prototype smoke witness of Algorithm A.4's Las Vegas restart loop.

    Exercises online invariants (i)-(iv) from Appendix A.4 on normalized g_a for a dense shifted s=3
    instance using the Certified Parameter Table formulas (sigma_0, sigma_{0,Y}, sigma_u, sigma_w, r_0),
    checking spectral/vector norm bounds AFTER dyadic rounding (on the actual rounded matrices/vectors
    passed to the solver) and verifying Stage-1 modulus floor, genuine branch_closed flag, and Stage-2
    half-plane alignment against a brute-force reference. Full arbitrary-B outward-rounded ball-arithmetic
    certification (rad(g_a) < 2^{-B}, rad(theta_tilde_a) < 2^{-B}, and modified/factored raw output
    emission) is implemented and certified in c_solver/.
    """
    old_p = getcontext().prec
    getcontext().prec = 55
    s = 3
    N2 = 1 << s
    pi_d = _cached_pi_decimal(65)
    X_dec = [
        [Decimal("0.18"), Decimal("-0.32"), Decimal("0.24")],
        [Decimal("-0.32"), Decimal("-0.14"), Decimal("0.37")],
        [Decimal("0.24"), Decimal("0.37"), Decimal("0.21")],
    ]
    Y_dec = [
        [Decimal("1.15"), Decimal("0.18"), Decimal("-0.12")],
        [Decimal("0.18"), Decimal("1.30"), Decimal("0.15")],
        [Decimal("-0.12"), Decimal("0.15"), Decimal("1.42")],
    ]
    u_dec = [Decimal("0.27"), Decimal("-0.41"), Decimal("0.19")]
    w_dec = [Decimal("-0.22"), Decimal("0.33"), Decimal("-0.17")]

    ref = brute_normalized_shifted_dec(X_dec, Y_dec, u_dec, w_dec)
    vr_Y = _compute_vr_dec(Y_dec, box=3)
    L_W, _, _, _ = _build_W_unit_dec(Y_dec, vr_Y)
    Yi_dec = _mat_inv_dec(Y_dec)
    t_dec = [-sum(Yi_dec[i][j] * w_dec[j] for j in range(s)) for i in range(s)]
    tYt_dec = _quad_dec(Y_dec, t_dec)

    # Exact Certified Parameter Table values from Appendix A.4
    sigma_0 = 1.0 / (4.0 * (2.0 * math.sqrt(2.0 * s) + 6.0))
    sigma_0Y = 1.0 / (4.0 * (s + 2.0) * (2.0 * math.sqrt(2.0 * s) + 6.0))
    sigma_u = math.sqrt(2.0) * sigma_0
    sigma_w = sigma_0Y / math.sqrt(2.0)
    r_0 = 0.25
    M_cheb = 18

    rng = random.Random(20261220 + 1)
    trials = 0
    max_err = None
    min_lock_cos = 1.0
    max_s1_poly_err = 0.0
    max_s1_bh_ratio = 0.0
    max_s1_step_ratio = 0.0
    min_s1_circ_mod = float("inf")
    while trials < 5:
        trials += 1
        A_X_f = make_goe_matrix(s, rng, sigma_0)
        A_Y_f = make_goe_matrix(s, rng, sigma_0Y)
        a_u_f = [rng.gauss(0.0, sigma_u) for _ in range(s)]
        a_w_f = [rng.gauss(0.0, sigma_w) for _ in range(s)]

        A_X = [[Decimal(str(round(A_X_f[i][j], 10))) for j in range(s)] for i in range(s)]
        A_Y = [[Decimal(str(round(A_Y_f[i][j], 10))) for j in range(s)] for i in range(s)]
        a_u = [Decimal(str(round(x, 10))) for x in a_u_f]
        a_w = [Decimal(str(round(x, 10))) for x in a_w_f]

        # Invariant (i): Check spectral & vector norm bounds AFTER rounding (on the actual matrices/vectors used!)
        A_X_hat_f = [[float(A_X[i][j]) for j in range(s)] for i in range(s)]
        A_Y_hat_f = [[float(A_Y[i][j]) for j in range(s)] for i in range(s)]
        a_u_hat_f = [float(x) for x in a_u]
        a_w_hat_f = [float(x) for x in a_w]
        if _spec_norm_sym(A_X_hat_f) > 0.25 or _spec_norm_sym(A_Y_hat_f) > 1.0 / (4.0 * (s + 2.0)):
            continue
        if math.sqrt(sum(x * x for x in a_u_hat_f)) > (math.sqrt(s) + 6.0) * sigma_u:
            continue
        if math.sqrt(sum(x * x for x in a_w_hat_f)) > (math.sqrt(s) + 6.0) * sigma_w:
            continue

        def _lwt_mat_lw(A_m):
            tmp = [[sum(A_m[i][k] * L_W[k][j] for k in range(s)) for j in range(s)] for i in range(s)]
            return [[sum(L_W[k][i] * tmp[k][j] for k in range(s)) for j in range(s)] for i in range(s)]

        def _lwt_vec(a_v):
            return [sum(L_W[k][i] * a_v[k] for k in range(s)) for i in range(s)]

        LWt_au = _lwt_vec(a_u)
        LWt_aw = _lwt_vec(a_w)
        DX = _lwt_mat_lw(A_X)
        DY = _lwt_mat_lw(A_Y)
        Du = [LWt_au[i] - sum(DX[i][j] * t_dec[j] for j in range(s)) for i in range(s)]
        Dw = [LWt_aw[i] - sum(DY[i][j] * t_dec[j] for j in range(s)) for i in range(s)]
        # Centered H_a^{cent}(zeta) quadratic+linear shift scalars (independent of a and k)
        c_real_lin = _quad_dec(DY, t_dec) - Decimal(2) * sum(t_dec[i] * LWt_aw[i] for i in range(s))
        c_imag_lin = _quad_dec(DX, t_dec) - Decimal(2) * sum(t_dec[i] * LWt_au[i] for i in range(s))

        _coset_mins = find_shifted_coset_mins_dec

        _, _, _, d_z_base, _, _ = _coset_mins(Y_dec, t_dec, vr_Y)
        nodes = [r_0 * math.cos((2 * k + 1) * math.pi / (2 * M_cheb)) for k in range(M_cheb)]
        ndig = max(12, math.ceil(2.0 * math.log10(max(2, M_cheb))) + 6)
        q_step = Decimal(10) ** (-ndig)
        rnodes = [Decimal(repr(nodes[k])).quantize(q_step) for k in range(M_cheb)]
        wts_dec = _barycentric_weights_at_zero_dec(rnodes)
        wts = [float(w) for w in wts_dec]

        acc_z = [0j] * N2
        trial_ok = True
        delta_floor = (math.sqrt(3.0) / 2.0) / (1500.0 * (s + 2.0) * (2.0 * math.sqrt(2.0 * s) + 6.0) * (M_cheb ** 2) * (1 << (3 * s)))
        for k in range(M_cheb):
            zk = rnodes[k]
            Xk = [[X_dec[i][j] + zk * DX[i][j] for j in range(s)] for i in range(s)]
            Yk = [[Y_dec[i][j] + zk * DY[i][j] for j in range(s)] for i in range(s)]
            uk = [u_dec[i] + zk * Du[i] for i in range(s)]
            wk = [w_dec[i] + zk * Dw[i] for i in range(s)]
            Yki = _mat_inv_dec(Yk)
            tk = [-sum(Yki[i][j] * wk[j] for j in range(s)) for i in range(s)]
            tkYktk = _quad_dec(Yk, tk)
            vr_k = _compute_vr_dec(Yk, box=3)
            v0_0, d_0_k, v0_z, d_z_k, g0_k, gz_k = _coset_mins(Yk, tk, vr_k)
            gap_k = min(g0_k, gz_k)
            # Invariant (ii): Certified tie-breaking gap >= Delta_floor
            if gap_k < delta_floor:
                trial_ok = False
                break
            c_seed = 4.0 * s * math.log2(s + 2.0) + 16.0
            J_k = max(4, math.ceil(math.log2(c_seed / float(gap_k))))
            qX_0 = [_quad_dec(Xk, v0_0[a]) for a in range(N2)]
            qX_z = [_quad_dec(Xk, v0_z[a]) + 2 * sum(v0_z[a][i] * uk[i] for i in range(s)) for a in range(N2)]

            def _top0(j_lvl, tau_c, _q0=qX_0):
                sc = Decimal(1 << j_lvl)
                return [1.0 + 0j] + [2.0 * cmath.exp(1j * float((sc * _q0[a]) % Decimal(2)) * math.pi) for a in range(1, N2)]

            def _topz(j_lvl, tau_c, _qz=qX_z):
                sc = Decimal(1 << j_lvl)
                return [cmath.exp(1j * float((sc * _qz[a]) % Decimal(2)) * math.pi) for a in range(N2)]

            # Invariant (iii): Stage-1 Circle-FFT sign locking + float64 prototype diagnostic checks of
            # circle modulus floor, branch closure (single-valuedness), ray/circle step ratio < 0.45,
            # continuous polynomial-square residual, AND Blaschke-Harnack diagnostic
            # (eps_tot / M_tot) * (M_tot / m_0)^((r_lo + 1)/(r_lo - 1)) <= m_1 / 8
            # using actual m_0 = |p(0)+g(0)|, m_1 = |g(1)|, and Cauchy l1 majorant M_an
            # (float64 prototype diagnostic here; certified ball arithmetic in the theoretical spec).
            hints_z, hints_0, s1_cert = stage1_shifted_circle_fft(
                d_z_k, d_0_k, _topz, _top0, J=J_k, d_ord=18, ratio=0.75, return_cert=True
            )
            min_s1_circ_mod = min(min_s1_circ_mod, s1_cert["min_circ_mod"])
            max_s1_step_ratio = max(max_s1_step_ratio, s1_cert["max_step_ratio"])
            max_s1_poly_err = max(max_s1_poly_err, s1_cert["max_poly_sq_err"])
            max_s1_bh_ratio = max(max_s1_bh_ratio, s1_cert["max_bh_ratio"])
            qpt_top = exact_tight_level_Qpt(s, 0, M_cheb, 16.0 * J_k, J_k, 0.25 * s, math.sqrt(3.0) / 2.0)
            s1_mod_floor = max(1e-22, 2.0 ** (-2.0 * qpt_top) if qpt_top < 400.0 else 0.0)
            if (
                not s1_cert["branch_closed"]
                or s1_cert["max_step_ratio"] >= 0.45
                or s1_cert["min_circ_mod"] < s1_mod_floor
                or s1_cert["max_poly_sq_err"] > 1e-6
                or s1_cert["max_bh_ratio"] > 1.0
            ):
                trial_ok = False
                break

            # Invariant (iv): Stage-2 scalar backward pass verifying |G_{j,a}| >= max(1e-24, 2^{-2 Q_pt(j)})
            # & Re(w conj(h)) >= 0.5 |w||h| (at s=3 in float64, 1e-24 is strictly stronger than 2^{-2 Q_pt(j)})
            g0_cur = _top0(J_k, 1.0)
            gz_cur = _topz(J_k, 1.0)
            for j_lvl in range(J_k - 1, -1, -1):
                qpt_j = exact_tight_level_Qpt(s, j_lvl, M_cheb, 16.0 * J_k, J_k, 0.25 * s, math.sqrt(3.0) / 2.0)
                mod_floor_j = max(1e-24, 2.0 ** (-2.0 * qpt_j) if qpt_j < 400.0 else 0.0)
                sc2 = float(1 << (j_lvl + 1))
                g0_nxt, gz_nxt = [], []
                for a in range(N2):
                    G0 = sum(
                        math.exp(-math.pi * sc2 * float(d_0_k[a ^ c] + d_0_k[c] - d_0_k[a])) * g0_cur[a ^ c] * g0_cur[c]
                        for c in range(N2)
                    )
                    Gz = sum(
                        math.exp(-math.pi * sc2 * float(d_z_k[a ^ c] + d_0_k[c] - d_z_k[a])) * gz_cur[a ^ c] * g0_cur[c]
                        for c in range(N2)
                    )
                    for Gv, hv, out_lst in ((G0, hints_0[j_lvl][a], g0_nxt), (Gz, hints_z[j_lvl][a], gz_nxt)):
                        if abs(Gv) < mod_floor_j or abs(hv) < 1e-12:
                            trial_ok = False
                            break
                        w_r = cmath.sqrt(Gv)
                        if w_r.real * hv.real + w_r.imag * hv.imag < 0.0:
                            w_r = -w_r
                        cos_ang = (w_r.real * hv.real + w_r.imag * hv.imag) / (abs(w_r) * abs(hv))
                        min_lock_cos = min(min_lock_cos, cos_ang)
                        if cos_ang < 0.75:
                            trial_ok = False
                            break
                        out_lst.append(w_r)
                    if not trial_ok:
                        break
                if not trial_ok:
                    break
                g0_cur, gz_cur = g0_nxt, gz_nxt
            if not trial_ok:
                break
            w_b = wts[k]
            imag_phase = cmath.exp(1j * float((zk * c_imag_lin) % Decimal(2)) * math.pi)
            for a in range(N2):
                shift_exp = float(pi_d * ((d_z_base[a] - tYt_dec) - (d_z_k[a] - tkYktk) - zk * c_real_lin))
                acc_z[a] += w_b * math.exp(shift_exp) * imag_phase * gz_cur[a]
        if trial_ok:
            max_err = max(abs(acc_z[a] - ref[a]) for a in range(N2))
            break

    getcontext().prec = old_p
    assert max_err is not None and max_err < 1e-11 and min_lock_cos > 0.99
    assert max_s1_step_ratio < 0.45 and max_s1_poly_err < 1e-6 and max_s1_bh_ratio <= 1.0 and min_s1_circ_mod > 1e-22
    return dict(
        trials=trials,
        max_err=max_err,
        min_lock_cos=min_lock_cos,
        min_s1_circ_mod=min_s1_circ_mod,
        max_s1_step_ratio=max_s1_step_ratio,
        max_s1_poly_err=max_s1_poly_err,
        max_s1_bh_ratio=max_s1_bh_ratio,
    )


def verify_live_det_1d_grid_continuation():
    """Live 100% deterministic (ZERO randomness) end-to-end witness for Theorem 6.2(2).

    Runs on the tie-free near-zero s=3 instance (Delta_min = 0.015, where t = 0 hits 7.24e-6):
    deterministically scans the 1D scalar grid t_0 in [-0.24, 0.24], then runs deterministic
    Chebyshev interpolation over real shifts zeta_k * t_0 with deterministic O(N_a) Circle-FFT
    radius selection from tau_0 = 2^J down to tau_K = 1, recovering exact theta_a(0, Omega) at t=0.
    """
    Y_nz = [[1.0, 0.02, -0.015], [0.02, 1.05, 0.03], [-0.015, 0.03, 1.12]]
    X_nz = [[0.0, 0.012926, -0.457572], [0.012926, 0.0, 0.347816], [-0.457572, 0.347816, 0.0]]
    s = 3
    N2 = 8
    D_min, v0_rep, _ = coset_min_and_lam1_f(Y_nz)
    vr = compute_voronoi_relevant_f(Y_nz)
    gap, _, _ = voronoi_gap_cert_f(Y_nz, D_min, v0_rep, vr)
    assert gap >= 0.014
    da_f = [0.25 * D_min[a] for a in range(N2)]
    da_d = [Decimal(repr(x)) for x in da_f]
    exact_0 = brute_theta_exact_f(X_nz, Y_nz, R2_pad=12.0)
    ref_g0 = [exact_0[a] * math.exp(math.pi * da_f[a]) for a in range(N2)]

    # 8-point unshifted (z = 0) deterministic 1D scalar hitting-grid smoke witness (ZERO randomness,
    # ZERO brute-force oracle): tries deterministic grid candidates t_0 directly via Circle-FFT
    # continuation and accepts the first t_0 maintaining min |g_{j,a}| >= 0.01.
    M_det = 14
    J_det = max(6, math.ceil(math.log2(18.0 / gap)))
    nodes = [math.cos((2 * k + 1) * math.pi / (2 * M_det)) for k in range(M_det)]
    w_raw = [((-1.0) ** k) * math.sin((2 * k + 1) * math.pi / (2 * M_det)) / (0.0 - nodes[k]) for k in range(M_det)]
    w_sum = sum(w_raw)
    wts = [w / w_sum for w in w_raw]

    t_grid = [0.20, -0.20, 0.24, -0.24, 0.16, -0.16, 0.12, -0.12]
    t0_chosen = None
    acc_final = None
    min_mod_cert = 0.0
    for t_cand in t_grid:
        acc = [0j] * N2
        cand_min = float("inf")
        ok = True
        for k in range(M_det):
            tk = nodes[k] * t_cand
            Xk = [[X_nz[i][j] + tk * Y_nz[i][j] for j in range(s)] for i in range(s)]
            qX_k = [0.25 * quad_form_f(Xk, v0_rep[a]) for a in range(N2)]

            def _top_det(j_lvl, tau_c, _q=qX_k):
                sc = float(1 << j_lvl)
                return [1.0 + 0j] + [2.0 * cmath.exp(1j * math.pi * ((sc * _q[a]) % 2.0)) for a in range(1, N2)]

            try:
                _, hints_0, cert_det = stage1_shifted_circle_fft(
                    None, da_d, None, _top_det, J=J_det, d_ord=18, ratio=0.75, N_fft=64, return_cert=True
                )
            except Exception:
                ok = False
                break
            if (
                not cert_det["branch_closed"]
                or cert_det["max_step_ratio"] >= 0.45
                or cert_det["max_poly_sq_err"] > 1e-6
                or cert_det["max_bh_ratio"] > 1.0
                or cert_det["min_circ_mod"] <= 1e-22
            ):
                ok = False
                break
            node_min = min(abs(hints_0[j][a]) for j in range(J_det + 1) for a in range(N2))
            cand_min = min(cand_min, node_min)
            if node_min < 0.01:
                ok = False
                break
            wk = wts[k]
            for a in range(N2):
                acc[a] += wk * hints_0[0][a]
        if ok:
            t0_chosen = t_cand
            acc_final = acc
            min_mod_cert = cand_min
            break

    assert t0_chosen is not None and acc_final is not None
    max_err = max(abs(acc_final[a] - ref_g0[a]) for a in range(N2))
    assert max_err < 1e-11, f"Deterministic 1D-grid continuation failed: err={max_err}"
    return dict(t0=t0_chosen, J=J_det, M=M_det, min_mod_cert=min_mod_cert, max_err=max_err)


