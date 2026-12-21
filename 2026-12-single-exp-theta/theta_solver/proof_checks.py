"""Automated appendix proof-identity, constant, and outward-rounding soundness checks."""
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


def _spec_norm_sym(M):
    evals = _jacobi_sym_eigh(M)
    return max(abs(evals[0]), abs(evals[-1]))


def verify_appendix_core_identities(rng, mu_sq):

    # ------------------------------------------------------------------
    # 1. App D.3 (A1): Quasi-periodicity +i*pi sign & real-part cancellation
    # ------------------------------------------------------------------
    max_qp_err = 0.0
    max_quad_id_err = 0.0
    for s in (2, 3):
        Y = [[1.4 + 0.15 * i if i == j else 0.12 * ((i + j) % 2 - 0.5) for j in range(s)] for i in range(s)]
        X = [[0.2 * ((i + j) % 3 - 1) for j in range(s)] for i in range(s)]
        Y_d = [[Decimal(str(x)) for x in row] for row in Y]
        Yi = [[float(x) for x in row] for row in _mat_inv_dec(Y_d)]
        u = [rng.uniform(-1.5, 1.5) for _ in range(s)]
        w = [rng.uniform(-1.5, 1.5) for _ in range(s)]
        t = [-sum(Yi[i][j] * w[j] for j in range(s)) for i in range(s)]
        m = [round(x) for x in t]
        u_s = [u[i] + sum(X[i][j] * m[j] for j in range(s)) for i in range(s)]
        w_p = [w[i] + sum(Y[i][j] * m[j] for j in range(s)) for i in range(s)]
        k = [round(x) for x in u_s]
        u_p = [u_s[i] - k[i] for i in range(s)]
        t_p = [t[i] - m[i] for i in range(s)]

        # Exact algebraic identity: m^t Y m + 2 m^t w == t'^t Y t' - t^t Y t
        lhs_real = _quad_f(Y, m) + 2.0 * sum(m[i] * w[i] for i in range(s))
        rhs_real = _quad_f(Y, t_p) - _quad_f(Y, t)
        max_quad_id_err = max(max_quad_id_err, abs(lhs_real - rhs_real))

        # Direct shifted theta sum verification of:
        #   theta_a(z, Omega) == exp(+i pi (m^t Omega m + 2 m^t z)) * (-1)^(a^t k) * theta_a(z', Omega)
        mXm = _quad_f(X, m)
        mYm = _quad_f(Y, m)
        mu_dot = sum(m[i] * u[i] for i in range(s))
        mw_dot = sum(m[i] * w[i] for i in range(s))
        pref_exp = cmath.exp(complex(-math.pi * (mYm + 2.0 * mw_dot), math.pi * (mXm + 2.0 * mu_dot)))

        box = 5
        for a in range(1 << s):
            th_z = 0j
            th_zp = 0j
            for n in product(range(-box, box + 1), repeat=s):
                v = [n[i] + (0.5 if ((a >> i) & 1) else 0.0) for i in range(s)]
                # Shift summation box for z around t so both sums converge to ~1e-15
                v_z = [v[i] + m[i] for i in range(s)]
                th_z += cmath.exp(
                    complex(
                        -math.pi * (_quad_f(Y, v_z) + 2.0 * sum(v_z[i] * w[i] for i in range(s))),
                        math.pi * (_quad_f(X, v_z) + 2.0 * sum(v_z[i] * u[i] for i in range(s))),
                    )
                )
                th_zp += cmath.exp(
                    complex(
                        -math.pi * (_quad_f(Y, v) + 2.0 * sum(v[i] * w_p[i] for i in range(s))),
                        math.pi * (_quad_f(X, v) + 2.0 * sum(v[i] * u_p[i] for i in range(s))),
                    )
                )
            sgn = -1.0 if (sum(((a >> i) & 1) * k[i] for i in range(s)) & 1) else 1.0
            rhs = pref_exp * sgn * th_zp
            rel = abs(th_z - rhs) / max(1.0, abs(th_z))
            max_qp_err = max(max_qp_err, rel)
    assert max_quad_id_err < 1e-13 and max_qp_err < 1e-12

    # ------------------------------------------------------------------
    # 2. App C.2 Constants: 31/64, 4/9 -> 1.3902 (exact telescoping bound), 235.1 < 500, GOE tails
    # ------------------------------------------------------------------
    assert (4.0 / 9.0) < (31.0 / 64.0) < 0.5
    # Exact analytic telescoping 1D cylinder tail under alpha=4/9 and delta_Y <= 1/(16*(s+2)):
    # rho_near(s) = 1 - delta_Y - (s/2)*delta_Y*(1 + delta_Y) >= 3967/4096 for all s >= 1;
    # dk(s) = (1 - delta_Y)/9 >= 7/64 for all s >= 2 (47/432 for s = 1).
    rho_min_all = 3967.0 / 4096.0
    dk_s2 = 7.0 / 64.0
    cyl_tail_wc = 2.0 * math.exp(-math.pi * mu_sq * rho_min_all) / (1.0 - math.exp(-math.pi * mu_sq * dk_s2))
    anchor_val = 2.0 - cyl_tail_wc - 0.05
    assert cyl_tail_wc < 0.5573 and anchor_val > 1.3927 > 1.3902 > 0.95
    # Also check s=1 boundary strictly exceeds 1.3902
    rho_s1 = 1.0 - 1.0 / 48.0 - 0.5 * (1.0 / 48.0) * (49.0 / 48.0)
    cyl_tail_s1 = 2.0 * math.exp(-math.pi * mu_sq * rho_s1) / (1.0 - math.exp(-math.pi * mu_sq * (47.0 / 432.0)))
    assert (2.0 - cyl_tail_s1 - 0.05) > 1.3902

    # Exact unified Frobenius union-bound denominator (unshifted + shifted = 5x pairs) at budget 0.0048:
    # 5 * 235.1 = 1175.4 < 1500 (unshifted alone: 235.1 < 500) across all even M >= 2 at r_0 = 1/4.
    for M_chk in (2, 4, 8, 20, 100, 1000):
        assert 0.25 * math.sin(math.pi / (2 * M_chk)) >= math.sqrt(2.0) / (4.0 * M_chk) - 1e-15
    denom_frob = 1.0 / (0.0048 * (math.sqrt(math.pi) / 2.0))
    assert 235.0 < denom_frob < 235.5 and 5.0 * denom_frob < 1500.0
    # Explicit Gordon + Borell-TIS GOE/Gaussian norm tail budget: 2 e^{-9} + 2 e^{-18} < 0.00025
    # Unified budget: 0.0024 (unshifted Cartan) + 0.0024 (shifted Cartan) + 0.0048 (combined tie) + 0.00025 < 0.01
    norm_tail_total = 2.0 * math.exp(-9.0) + 2.0 * math.exp(-18.0)
    assert norm_tail_total < 0.00025 and (0.0024 + 0.0024 + 0.0048 + norm_tail_total) < 0.01

    return dict(
        max_qp_err=max_qp_err,
        max_quad_id_err=max_quad_id_err,
        anchor_val=anchor_val,
        denom_frob=denom_frob,
    )


def verify_appendix_tail_and_rounding_checks(rng, mu_sq):
    # ------------------------------------------------------------------
    # 3. App C.3 Constants (D1 & B2): k(k+1)/2 >= k, exp(pi*3/2) > 60, heat eq
    # ------------------------------------------------------------------
    for k_i in range(1, 51):
        assert 4 * k_i * (k_i + 1) == (k_i * (k_i + 1) // 2) * 8 >= k_i * 8
    e_delta0 = math.exp(math.pi * 1.5)
    assert e_delta0 > 60.0 and (2.0 - 2.0 * (1.0 / 60.0) / (1.0 - 1.0 / 60.0)) > 1.95

    # Numerical check of Riemann theta heat equation on s=2 (symmetric upper-triangular coords j <= k):
    #   d^2 theta / (dz_j dz_k) == 2 pi i (1 + delta_jk) d theta / d Omega_jk
    def _eval_th2(z0, z1, om00, om01, om11):
        tot = 0j
        for n0 in range(-5, 6):
            for n1 in range(-5, 6):
                q = om00 * n0 * n0 + 2.0 * om01 * n0 * n1 + om11 * n1 * n1
                lin = 2.0 * (n0 * z0 + n1 * z1)
                tot += cmath.exp(1j * math.pi * (q + lin))
        return tot

    om00, om01, om11 = 0.2 + 1.3j, -0.15 + 0.2j, -0.1 + 1.4j
    h_fd = 1e-4
    # (j, k) = (0, 0): 2 pi i (1 + 1) = 4 pi i
    d2_z00 = (_eval_th2(h_fd, 0, om00, om01, om11) - 2.0 * _eval_th2(0, 0, om00, om01, om11) + _eval_th2(-h_fd, 0, om00, om01, om11)) / (h_fd * h_fd)
    d1_om00 = (_eval_th2(0, 0, om00 + h_fd, om01, om11) - _eval_th2(0, 0, om00 - h_fd, om01, om11)) / (2.0 * h_fd)
    err_heat_diag = abs(d2_z00 - (4j * math.pi) * d1_om00)
    # (j, k) = (0, 1): 2 pi i (1 + 0) = 2 pi i
    d2_z01 = (
        _eval_th2(h_fd, h_fd, om00, om01, om11)
        - _eval_th2(h_fd, -h_fd, om00, om01, om11)
        - _eval_th2(-h_fd, h_fd, om00, om01, om11)
        + _eval_th2(-h_fd, -h_fd, om00, om01, om11)
    ) / (4.0 * h_fd * h_fd)
    d1_om01 = (_eval_th2(0, 0, om00, om01 + h_fd, om11) - _eval_th2(0, 0, om00, om01 - h_fd, om11)) / (2.0 * h_fd)
    err_heat_off = abs(d2_z01 - (2j * math.pi) * d1_om01)
    assert err_heat_diag < 1e-6 and err_heat_off < 1e-6

    # ------------------------------------------------------------------
    # 4. App C.4 (A2), App D.1 (18% / 1.389), App D.3 (29/32, 5/8, C_0 = 3.9133)
    # ------------------------------------------------------------------
    for theta_pz in (0.0, 0.25, 0.5, 0.75, 1.0):
        assert 1.0 - ((1.0 - theta_pz) ** 2) / 2.0 >= 0.5
    assert abs((1.0 - 0.72 - 0.10) - 0.18) < 1e-15 and (1.0 / 0.72) <= 1.389
    assert (1.0 - 1.0 / 32.0 - 2.0 / 32.0) == (29.0 / 32.0)
    assert (1.0 / 8.0 + 1.0 / 8.0 + 1.0 / 4.0 + 1.0 / 8.0) == (5.0 / 8.0) < 1.0

    # Smooth substitution u = v^2 for C_0 = (12/pi) int_0^{pi/12} (sin u)^{-1/2} du
    v_max = math.sqrt(math.pi / 12.0)
    n_simp = 200
    h_s = v_max / n_simp
    s_acc = 2.0  # limit at v = 0 of 2 * sqrt(v^2 / sin(v^2)) is 2.0
    for idx in range(1, n_simp + 1):
        v = idx * h_s
        f_v = 2.0 * math.sqrt((v * v) / math.sin(v * v))
        w_s = 1.0 if idx == n_simp else (4.0 if (idx & 1) else 2.0)
        s_acc += w_s * f_v
    C_0_val = (12.0 / math.pi) * (h_s / 3.0) * s_acc
    assert 3.9132 < C_0_val < 3.9134 < 3.914

    # ------------------------------------------------------------------
    # 5. App E.2 (B4): Dense #Max-Cut infinite tail < 1/16 & raw precision B
    # ------------------------------------------------------------------
    for s_mc in (2, 4, 10, 50):
        for M_W in (1, 2, 10):
            beta0 = s_mc + 4
            lam = (s_mc * s_mc + 4 * s_mc) * M_W * beta0 + 2
            assert lam - s_mc * M_W * beta0 >= 0.5 * lam
            # log2 of infinite-shell upper bound exp(-pi*lam/2) * (2.01)^s
            log2_tail = -(math.pi * lam / 2.0) / math.log(2.0) + s_mc * math.log2(2.01)
            assert log2_tail < -2.0 * s_mc and log2_tail < -4.0
            q_max = 0.25 * s_mc * lam + 0.25 * beta0 * (s_mc ** 2) * M_W
            B_raw = math.ceil((math.pi / math.log(2.0)) * q_max) + 6
            assert -B_raw <= -6.0 - (math.pi * q_max) / math.log(2.0) + 1e-12

    # ------------------------------------------------------------------
    # 6. App E.3 (B3): Exact single-coordinate near-identity 3^D reduction
    # ------------------------------------------------------------------
    checked_coord_red = 0
    for s_ni in (2, 3, 4, 6):
        D = 2 * s_ni
        eps_max = 0.99 / (4.0 * s_ni)
        for _ in range(15):
            S = [[0.0] * D for _ in range(D)]
            for i in range(D):
                S[i][i] = 1.0 + rng.uniform(-eps_max, eps_max)
                for j in range(i + 1, D):
                    v = rng.uniform(-eps_max, eps_max)
                    S[i][j] = S[j][i] = v
            for _ in range(8):
                v = [rng.randint(-4, 4) for _ in range(D)]
                M_v = max(abs(x) for x in v)
                if M_v < 2:
                    v[0] = 2
                    M_v = 2
                k_max = max(range(D), key=lambda idx: abs(v[idx]))
                v_p = v[:]
                v_p[k_max] -= 2 if v[k_max] > 0 else -2
                diff_q = _quad_f(S, v) - _quad_f(S, v_p)
                assert diff_q > 0.0
                checked_coord_red += 1

    # ------------------------------------------------------------------
    # 7. Outward-rounding soundness of blichfeldt_rho_upper & exact_shell_log2_E
    # ------------------------------------------------------------------
    old_p = getcontext().prec
    getcontext().prec = 50
    pi_50 = _cached_pi_decimal(56)
    ln2_50 = Decimal(2).ln()
    sqrt2_50 = Decimal(2).sqrt()
    for s_sh, lam_sh in ((10, 0.433), (41, 0.433), (41, 0.866)):
        exact_dec = Decimal(0)
        lam_d = Decimal(str(lam_sh))
        for r in range(1, 120):
            ex = -pi_50 * lam_d * Decimal((r - 1) ** 2)
            if ex < Decimal("-140"):
                break
            exact_dec += (Decimal(2 * r) ** s_sh) * ex.exp()
        exact_log2 = float(exact_dec.ln() / ln2_50)
        outward_val = exact_shell_log2_E(s_sh, lam_sh)
        assert outward_val >= exact_log2, f"Outward shell bound failed at s={s_sh}: {outward_val} < {exact_log2}"
    for r_b, u_b in ((10, 0.5), (10, 1.5), (41, 0.8), (41, 2.0)):
        u_d = Decimal(str(u_b))
        u2_d = u_d * u_d
        pref_d = (Decimal(r_b + 2) / Decimal(2)) * (Decimal(2) * pi_50 / u2_d)
        r_pk = max(1.0, u_b * math.sqrt((r_b + 1.0) / (2.0 * math.pi)))
        r_hi = max(r_pk + 10.0 * u_b, 1.0 + 12.0 * u_b)
        n_q = 400
        dr_d = (Decimal(str(r_hi)) - Decimal(1)) / Decimal(n_q)
        acc_b = Decimal(0)
        for k_q in range(n_q):
            rm = Decimal(1) + (Decimal(k_q) + Decimal("0.5")) * dr_d
            ex = -pi_50 * rm * rm / u2_d
            if ex < Decimal("-140"):
                continue
            acc_b += rm * ex.exp() * ((sqrt2_50 * rm + Decimal(1)) ** r_b)
        exact_log2_b = float((Decimal(1) + pref_d * acc_b * dr_d).ln() / ln2_50)
        outward_b = blichfeldt_rho_upper(r_b, u_b)
        assert outward_b >= exact_log2_b, f"Outward Blichfeldt bound failed at r={r_b}, u={u_b}: {outward_b} < {exact_log2_b}"
    getcontext().prec = old_p

    return dict(
        C_0_val=C_0_val,
        err_heat_diag=err_heat_diag,
        err_heat_off=err_heat_off,
        checked_coord_red=checked_coord_red,
    )
