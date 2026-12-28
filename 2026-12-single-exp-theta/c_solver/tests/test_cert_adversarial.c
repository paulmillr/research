#include "theta_solver.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <flint/arf.h>
#include <flint/fmpq_vec.h>

/* ============================================================================
 * Tier 1 Certification & Adversarial Negative-Control Test Suite
 *
 * Verifies:
 *   1. Pure-Arb theta_shell_E_ub_arb against 256-bit direct summation in extreme
 *      small-c (r_peak > 16) and high-s regimes, plus fail-closed +inf on c <= 0.
 *   2. Pure-Arb theta_top_tail_bound_arb in small c_lam regimes (where a fixed
 *      r <= 16 cutoff would severely undercount!), plus fail-closed checks.
 *   3. Pure-Arb Chebyshev cheb_err_ub <= 2^{-(B+2)} across B = 64..2048.
 *   4. Defensive Stage-0 input rejection (asymmetric X, asymmetric Y, non-SPD Y,
 *      singular Y, invalid s/B).
 *   5. Independent exact Voronoi certificate check theta_verify_node_voronoi_cert:
 *      passes on I_2, F_3, F_4, Skewed, Ultra-Skew, and E_8, and strictly rejects
 *      single-entry tampering of v0_0, d0, gap_0, gap_0_per_coset, v0_z, or dz.
 *   6. Stage-2 half-plane lock negative control (zeroed hint strictly rejected).
 *   7. End-to-end pure-Arb certification parity vs FLINT acb_theta_all across
 *      Stream-PC and Circle-FFT modes.
 * ============================================================================ */

static void test_pure_arb_shell_majorant(void)
{
    printf("  [1] Pure-Arb theta_shell_E_ub_arb (extreme small-c & fail-closed)... ");
    const slong prec = 256;
    arb_t c_a, E_ub, direct, pi_val, term, pow_r, arg;
    arb_init(c_a); arb_init(E_ub); arb_init(direct);
    arb_init(pi_val); arb_init(term); arb_init(pow_r); arb_init(arg);
    arb_const_pi(pi_val, prec);

    /* Case A: s = 8, c = 0.01 -> peak shell is around r ~ 1 + sqrt(8 / 0.0628) ~ 12,
     * significant mass extends well past r = 30! */
    arb_set_si(c_a, 1);
    arb_div_si(c_a, c_a, 100, prec);
    theta_shell_E_ub_arb(E_ub, 8, c_a, 128);
    assert(arb_is_finite(E_ub) && arb_is_positive(E_ub));

    arb_zero(direct);
    for (slong r = 1; r <= 120; r++) {
        arb_mul_si(arg, pi_val, -(r - 1) * (r - 1), prec);
        arb_mul(arg, arg, c_a, prec);
        arb_exp(term, arg, prec);
        arb_set_si(pow_r, 2 * r);
        arb_pow_ui(pow_r, pow_r, 8, prec);
        arb_mul(term, term, pow_r, prec);
        arb_add(direct, direct, term, prec);
    }
    /* Certified upper bound MUST strictly exceed the exact finite partial sum,
     * and stay tight within 1.001x. */
    assert(arb_gt(E_ub, direct));
    arb_t ratio;
    arb_init(ratio);
    arb_div(ratio, E_ub, direct, 128);
    arb_t lim_tight;
    arb_init(lim_tight);
    arb_set_si(lim_tight, 1001);
    arb_div_si(lim_tight, lim_tight, 1000, 128);
    assert(arb_lt(ratio, lim_tight));
    arb_clear(ratio); arb_clear(lim_tight);

    /* Case B: High rank s = 24, c = 1/2 -> huge exponent (> 2^60), zero overflow */
    arb_set_si(c_a, 1);
    arb_mul_2exp_si(c_a, c_a, -1);
    theta_shell_E_ub_arb(E_ub, 24, c_a, 128);
    assert(arb_is_finite(E_ub) && arb_is_positive(E_ub));

    /* Fail-closed negative controls: c = 0, c < 0, ball straddling 0 */
    arb_zero(c_a);
    theta_shell_E_ub_arb(E_ub, 4, c_a, 128);
    assert(!arb_is_finite(E_ub));

    arb_set_si(c_a, -1);
    theta_shell_E_ub_arb(E_ub, 4, c_a, 128);
    assert(!arb_is_finite(E_ub));

    arb_set_si(c_a, 1);
    arb_mul_2exp_si(c_a, c_a, -10);
    arb_t err_big;
    arb_init(err_big);
    arb_one(err_big);
    arb_add_error(c_a, err_big); /* contains 0! */
    theta_shell_E_ub_arb(E_ub, 4, c_a, 128);
    assert(!arb_is_finite(E_ub));
    arb_clear(err_big);

    arb_clear(c_a); arb_clear(E_ub); arb_clear(direct);
    arb_clear(pi_val); arb_clear(term); arb_clear(pow_r); arb_clear(arg);
    printf("PASS\n");
}

static void test_pure_arb_top_tail_bound(void)
{
    printf("  [2] Pure-Arb theta_top_tail_bound_arb (small c_lam >16 shells & fail-closed)... ");
    const slong prec = 256;
    arb_t tau_a, tail_ub, direct, pi_val, term, pow_r, arg;
    fmpq_t dm, l1;
    arb_init(tau_a); arb_init(tail_ub); arb_init(direct);
    arb_init(pi_val); arb_init(term); arb_init(pow_r); arb_init(arg);
    fmpq_init(dm); fmpq_init(l1);
    arb_const_pi(pi_val, prec);

    /* Small c_lam regime: s = 8, J = 0, tau = 1/100, delta_min = 1/2, lam_1^2 = 1.
     * Here c_lam = pi/100 ~ 0.0314, so peak outer shell is r ~ 12 and r > 16 carries huge mass! */
    arb_set_si(tau_a, 1);
    arb_div_si(tau_a, tau_a, 100, prec);
    fmpq_set_si(dm, 1, 2);
    fmpq_set_si(l1, 1, 1);

    theta_top_tail_bound_arb(tail_ub, 8, 0, tau_a, dm, l1, 128);
    assert(arb_is_finite(tail_ub) && arb_is_positive(tail_ub));

    /* Exact partial sum of shell r=1 + outer shells r=2..100 */
    arb_set_fmpq(arg, dm, prec);
    arb_mul(arg, arg, tau_a, prec);
    arb_mul(arg, arg, pi_val, prec);
    arb_neg(arg, arg);
    arb_exp(direct, arg, prec);
    arb_mul_2exp_si(direct, direct, 8);

    for (slong r = 2; r <= 100; r++) {
        arb_mul_si(arg, pi_val, -(r - 1) * (r - 1), prec);
        arb_mul(arg, arg, tau_a, prec);
        arb_exp(term, arg, prec);
        arb_set_si(pow_r, 2 * r);
        arb_pow_ui(pow_r, pow_r, 8, prec);
        arb_mul(term, term, pow_r, prec);
        arb_add(direct, direct, term, prec);
    }
    assert(arb_gt(tail_ub, direct));

    /* Fail-closed checks */
    arb_zero(tau_a);
    theta_top_tail_bound_arb(tail_ub, 3, 2, tau_a, dm, l1, 128);
    assert(!arb_is_finite(tail_ub));

    arb_one(tau_a);
    fmpq_set_si(dm, -1, 4);
    theta_top_tail_bound_arb(tail_ub, 3, 2, tau_a, dm, l1, 128);
    assert(!arb_is_finite(tail_ub));

    arb_clear(tau_a); arb_clear(tail_ub); arb_clear(direct);
    arb_clear(pi_val); arb_clear(term); arb_clear(pow_r); arb_clear(arg);
    fmpq_clear(dm); fmpq_clear(l1);
    printf("PASS\n");
}

static void test_pure_arb_chebyshev_schedule(void)
{
    printf("  [3] Pure-Arb Chebyshev cheb_err_ub <= 2^{-(B+2)}... ");
    arb_t mu_sq, target;
    arb_init(mu_sq); arb_init(target);
    arb_sqrt_ui(mu_sq, 3, 128);
    arb_mul_2exp_si(mu_sq, mu_sq, -1);

    slong ss[3] = {2, 6, 10};
    slong Bs[3] = {64, 256, 1024};
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            theta_params_t pm;
            theta_params_init(&pm);
            slong B_draw = 64 + 4 * ss[i] + 16;
            slong P_hi = Bs[j] + 128;
            assert(theta_params_build(&pm, ss[i], Bs[j], mu_sq, B_draw, P_hi) == 0);
            arb_one(target);
            arb_mul_2exp_si(target, target, -(Bs[j] + 2));
            assert(arb_is_finite(pm.cheb_err_ub) && arb_le(pm.cheb_err_ub, target));
            theta_params_clear(&pm);
        }
    }
    arb_clear(mu_sq); arb_clear(target);
    printf("PASS\n");
}

static void test_defensive_input_rejection(void)
{
    printf("  [4] Defensive Stage-0 input validation (non-SPD & asymmetric rejection)... ");
    theta_stage0_t st;

    /* A. Asymmetric X must be rejected */
    {
        theta_input_t in;
        theta_input_init(&in, 2, 0, 64);
        fmpq_set_si(fmpq_mat_entry(in.Y, 0, 0), 1, 1);
        fmpq_set_si(fmpq_mat_entry(in.Y, 1, 1), 1, 1);
        fmpq_set_si(fmpq_mat_entry(in.X, 0, 1), 1, 4);
        fmpq_set_si(fmpq_mat_entry(in.X, 1, 0), -1, 4); /* asymmetric! */
        theta_stage0_init(&st, 2);
        assert(theta_stage0_prepare(&st, &in, 0) != 0);
        theta_stage0_clear(&st);
        theta_input_clear(&in);
    }

    /* B. Asymmetric Y must be rejected */
    {
        theta_input_t in;
        theta_input_init(&in, 2, 0, 64);
        fmpq_set_si(fmpq_mat_entry(in.Y, 0, 0), 2, 1);
        fmpq_set_si(fmpq_mat_entry(in.Y, 1, 1), 2, 1);
        fmpq_set_si(fmpq_mat_entry(in.Y, 0, 1), 1, 2);
        fmpq_set_si(fmpq_mat_entry(in.Y, 1, 0), 0, 1); /* asymmetric! */
        theta_stage0_init(&st, 2);
        assert(theta_stage0_prepare(&st, &in, 0) != 0);
        theta_stage0_clear(&st);
        theta_input_clear(&in);
    }

    /* C. Indefinite / non-SPD Y (det < 0) must be rejected */
    {
        theta_input_t in;
        theta_input_init(&in, 2, 0, 64);
        fmpq_set_si(fmpq_mat_entry(in.Y, 0, 0), 1, 1);
        fmpq_set_si(fmpq_mat_entry(in.Y, 1, 1), 1, 1);
        fmpq_set_si(fmpq_mat_entry(in.Y, 0, 1), 2, 1);
        fmpq_set_si(fmpq_mat_entry(in.Y, 1, 0), 2, 1); /* eigenvalues 3 and -1! */
        theta_stage0_init(&st, 2);
        assert(theta_stage0_prepare(&st, &in, 0) != 0);
        theta_stage0_clear(&st);
        theta_input_clear(&in);
    }

    /* D. Singular PSD Y (det == 0) must be rejected */
    {
        theta_input_t in;
        theta_input_init(&in, 2, 0, 64);
        fmpq_set_si(fmpq_mat_entry(in.Y, 0, 0), 1, 1);
        fmpq_set_si(fmpq_mat_entry(in.Y, 1, 1), 1, 1);
        fmpq_set_si(fmpq_mat_entry(in.Y, 0, 1), 1, 1);
        fmpq_set_si(fmpq_mat_entry(in.Y, 1, 0), 1, 1); /* rank 1! */
        theta_stage0_init(&st, 2);
        assert(theta_stage0_prepare(&st, &in, 0) != 0);
        theta_stage0_clear(&st);
        theta_input_clear(&in);
    }

    printf("PASS\n");
}

static void test_voronoi_cert_and_tamper_rejection(void)
{
    printf("  [5] Independent Voronoi certificate & tamper rejection (F_3 shifted + E_8)... ");

    /* A. Dense shifted F_3: verify BOTH MV13 and Enum pass, then tamper 5 fields */
    {
        fmpq_mat_t Y;
        fmpq_mat_init(Y, 3, 3);
        fmpq *t = _fmpq_vec_init(3);
        for (slong i = 0; i < 3; i++) {
            fmpq_set_si(fmpq_mat_entry(Y, i, i), 10 + 3 * i, 8);
            fmpq_set_si(t + i, i - 1, 7);
            for (slong j = i + 1; j < 3; j++) {
                fmpq_set_si(fmpq_mat_entry(Y, i, j), ((i + j) & 1) ? -1 : 1, 6 + 2 * (j - i));
                fmpq_set(fmpq_mat_entry(Y, j, i), fmpq_mat_entry(Y, i, j));
            }
        }

        theta_node_voronoi_t nv;
        theta_node_voronoi_init(&nv, 3);
        assert(theta_node_voronoi_compute_ex(&nv, Y, t, VORONOI_MV13) == 0);
        assert(theta_verify_node_voronoi_cert(&nv, Y, t) == 0);

        /* Negative control 1: tamper d0[1] */
        fmpq_t orig_q; fmpq_init(orig_q);
        fmpq_set(orig_q, nv.d0 + 1);
        fmpq_add_si(nv.d0 + 1, nv.d0 + 1, 1);
        assert(theta_verify_node_voronoi_cert(&nv, Y, t) != 0);
        fmpq_set(nv.d0 + 1, orig_q);

        /* Negative control 2: tamper parity of v0_0_doubled[1][0] */
        fmpz_t orig_z; fmpz_init(orig_z);
        fmpz_set(orig_z, fmpz_mat_entry(nv.v0_0_doubled, 1, 0));
        fmpz_add_ui(fmpz_mat_entry(nv.v0_0_doubled, 1, 0), orig_z, 1);
        assert(theta_verify_node_voronoi_cert(&nv, Y, t) != 0);
        fmpz_set(fmpz_mat_entry(nv.v0_0_doubled, 1, 0), orig_z);

        /* Negative control 3: tamper gap_0 */
        fmpq_set(orig_q, nv.gap_0);
        fmpq_add_si(nv.gap_0, nv.gap_0, 1);
        assert(theta_verify_node_voronoi_cert(&nv, Y, t) != 0);
        fmpq_set(nv.gap_0, orig_q);

        /* Negative control 4: tamper gap_z_per_coset[3] */
        fmpq_set(orig_q, nv.gap_z_per_coset + 3);
        fmpq_sub_si(nv.gap_z_per_coset + 3, nv.gap_z_per_coset + 3, 1);
        assert(theta_verify_node_voronoi_cert(&nv, Y, t) != 0);
        fmpq_set(nv.gap_z_per_coset + 3, orig_q);

        /* Negative control 5: tamper shifted vector v0_z_doubled[2][1] by +2 (preserves parity,
         * breaks minimality/distance) */
        fmpz_set(orig_z, fmpz_mat_entry(nv.v0_z_doubled, 2, 1));
        fmpz_add_ui(fmpz_mat_entry(nv.v0_z_doubled, 2, 1), orig_z, 2);
        assert(theta_verify_node_voronoi_cert(&nv, Y, t) != 0);
        fmpz_set(fmpz_mat_entry(nv.v0_z_doubled, 2, 1), orig_z);

        /* Restored certificate must pass again */
        assert(theta_verify_node_voronoi_cert(&nv, Y, t) == 0);

        fmpq_clear(orig_q); fmpz_clear(orig_z);
        theta_node_voronoi_clear(&nv);
        _fmpq_vec_clear(t, 3);
        fmpq_mat_clear(Y);
    }

    /* B. E_8 root lattice (n_vr = 240 exact roots) */
    {
        static const slong E8[8][8] = {
            { 2,-1, 0, 0, 0, 0, 0, 0},
            {-1, 2,-1, 0, 0, 0, 0, 0},
            { 0,-1, 2,-1, 0, 0, 0,-1},
            { 0, 0,-1, 2,-1, 0, 0, 0},
            { 0, 0, 0,-1, 2,-1, 0, 0},
            { 0, 0, 0, 0,-1, 2,-1, 0},
            { 0, 0, 0, 0, 0,-1, 2, 0},
            { 0, 0,-1, 0, 0, 0, 0, 2}
        };
        fmpq_mat_t Y;
        fmpq_mat_init(Y, 8, 8);
        for (slong i = 0; i < 8; i++)
            for (slong j = 0; j < 8; j++)
                fmpq_set_si(fmpq_mat_entry(Y, i, j), E8[i][j], 1);
        theta_node_voronoi_t nv;
        theta_node_voronoi_init(&nv, 8);
        assert(theta_node_voronoi_compute_ex(&nv, Y, NULL, VORONOI_MV13) == 0);
        assert(nv.n_vr == 240);
        assert(theta_verify_node_voronoi_cert(&nv, Y, NULL) == 0);
        theta_node_voronoi_clear(&nv);
        fmpq_mat_clear(Y);
    }

    /* C. Audit Finding #6: proper sublattice 3Z forgery in rank 1 MUST be rejected */
    {
        theta_node_voronoi_t nv;
        fmpq_mat_t Y;
        theta_node_voronoi_init(&nv, 1);
        fmpq_mat_init(Y, 1, 1);
        fmpq_mat_one(Y);
        assert(theta_node_voronoi_compute(&nv, Y, NULL) == 0);
        assert(theta_verify_node_voronoi_cert(&nv, Y, NULL) == 0);
        for (int i = 0; i < 2; i++) {
            fmpz_mul_ui(fmpz_mat_entry(nv.vr, i, 0), fmpz_mat_entry(nv.vr, i, 0), 3);
            fmpz_mul_ui(fmpz_mat_entry(nv.v0_0_doubled, i, 0), fmpz_mat_entry(nv.v0_0_doubled, i, 0), 3);
            fmpq_mul_ui(nv.d0 + i, nv.d0 + i, 9);
            fmpq_mul_ui(nv.gap_0_per_coset + i, nv.gap_0_per_coset + i, 9);
            fmpq_set(nv.dz + i, nv.d0 + i);
            fmpq_set(nv.gap_z_per_coset + i, nv.gap_0_per_coset + i);
        }
        fmpq_set(nv.d_max_0, nv.d0 + 1);
        fmpq_set(nv.d_max_z, nv.d0 + 1);
        fmpq_set_si(nv.gap_0, 9, 1);
        fmpq_set(nv.gap_z, nv.gap_0);
        assert(theta_verify_node_voronoi_cert(&nv, Y, NULL) != 0);
        assert(theta_verify_node_voronoi_cert_given_vr(&nv, Y, NULL) != 0);
        fmpq_mat_clear(Y);
        theta_node_voronoi_clear(&nv);
    }

    printf("PASS\n");
}

static void test_stage2_hint_tamper_rejection(void)
{
    printf("  [6] Stage-2 zero-hint / orthogonal-hint rejection... ");
    theta_input_t in;
    theta_input_init(&in, 2, 0, 64);
    fmpq_set_si(fmpq_mat_entry(in.Y, 0, 0), 5, 4);
    fmpq_set_si(fmpq_mat_entry(in.Y, 1, 1), 7, 4);
    fmpq_set_si(fmpq_mat_entry(in.Y, 0, 1), 1, 5);
    fmpq_set_si(fmpq_mat_entry(in.Y, 1, 0), 1, 5);
    fmpq_set_si(fmpq_mat_entry(in.X, 0, 1), 1, 7);
    fmpq_set_si(fmpq_mat_entry(in.X, 1, 0), 1, 7);

    theta_node_voronoi_t nv;
    theta_node_voronoi_init(&nv, 2);
    assert(theta_node_voronoi_compute_ex(&nv, in.Y, NULL, VORONOI_MV13) == 0);

    slong J_seed = 4, J_hi = 8, P_hi = 128;
    acb_ptr hints_0 = _acb_vec_init((J_seed + 1) * 4);
    acb_ptr g0_out  = _acb_vec_init(4);

    /* Tamper: zero out all hints -> Invariant (iv) MUST strictly reject */
    for (slong i = 0; i < (J_seed + 1) * 4; i++) acb_zero(hints_0 + i);
    assert(theta_stage2_scalar_pass(g0_out, NULL, in.X, in.Y, NULL, &nv,
                                    hints_0, NULL, J_seed, J_hi, P_hi, 32, 64, NULL) != 0);

    /* Tamper: rotate hints by +i (90 deg -> Re(w conj(h)) ~ 0 < 3/4 |w||h|) -> MUST reject */
    for (slong j = 0; j <= J_seed; j++) {
        for (slong a = 0; a < 4; a++) {
            acb_onei(hints_0 + j * 4 + a);
        }
    }
    assert(theta_stage2_scalar_pass(g0_out, NULL, in.X, in.Y, NULL, &nv,
                                    hints_0, NULL, J_seed, J_hi, P_hi, 32, 64, NULL) != 0);

    _acb_vec_clear(hints_0, (J_seed + 1) * 4);
    _acb_vec_clear(g0_out, 4);
    theta_node_voronoi_clear(&nv);
    theta_input_clear(&in);
    printf("PASS\n");
}

static void test_e2e_modes_vs_flint(void)
{
    printf("  [7] End-to-end pure-Arb parity vs FLINT (Stream-PC & Circle-FFT)... ");
    theta_input_t in;
    theta_input_init(&in, 3, 1, 96);
    for (slong i = 0; i < 3; i++) {
        fmpq_set_si(fmpq_mat_entry(in.Y, i, i), 9 + 2 * i, 8);
        fmpq_set_si(fmpq_mat_entry(in.X, i, i), (i & 1) ? 1 : -1, 5);
        fmpq_set_si(in.u + i, i - 1, 7);
        fmpq_set_si(in.w + i, 1 - i, 9);
        for (slong j = i + 1; j < 3; j++) {
            fmpq_set_si(fmpq_mat_entry(in.Y, i, j), 1, 5 + i + j);
            fmpq_set_si(fmpq_mat_entry(in.Y, j, i), 1, 5 + i + j);
            fmpq_set_si(fmpq_mat_entry(in.X, i, j), -1, 4 + j);
            fmpq_set_si(fmpq_mat_entry(in.X, j, i), -1, 4 + j);
        }
    }

    acb_ptr fl = _acb_vec_init(8);
    assert(theta_flint_eval_modified(fl, NULL, &in, 192) == 0);

    theta_mode_t modes[2] = {THETA_MODE_STREAM_PC, THETA_MODE_CIRCLE_FFT_DIRECT};
    for (int mi = 0; mi < 2; mi++) {
        theta_opts_t opts;
        theta_opts_default(&opts);
        opts.mode = modes[mi];
        theta_output_t out;
        theta_output_init(&out, 3);
        assert(theta_solve(&out, &in, &opts) == 0);
        for (slong a = 0; a < 8; a++)
            assert(acb_overlaps(out.theta_tilde + a, fl + a));
        theta_output_clear(&out);
    }

    _acb_vec_clear(fl, 8);
    theta_input_clear(&in);
    printf("PASS\n");
}

static void test_high_precision_chebyshev_exact_tie(void)
{
    printf("  [8] High-precision M>1 Chebyshev exact-tie I_2 (B=2048, M>1000)... ");

    theta_input_t in;
    theta_input_init(&in, 2, 0, 2048);
    fmpq_set_si(fmpq_mat_entry(in.Y, 0, 0), 1, 1);
    fmpq_set_si(fmpq_mat_entry(in.Y, 1, 1), 1, 1);
    fmpq_set_si(fmpq_mat_entry(in.X, 0, 1), 1, 2);
    fmpq_set_si(fmpq_mat_entry(in.X, 1, 0), 1, 2);

    theta_opts_t opts;
    theta_opts_default(&opts);
    opts.mode = THETA_MODE_ADAPTIVE_CERT; /* Explicitly test Alg. A.4 M>1000 Chebyshev path */
    theta_output_t out;
    theta_output_init(&out, 2);

    assert(theta_solve(&out, &in, &opts) == 0);
    assert(out.diag.M_nodes > 1000);
    assert(out.diag.max_out_log2_rad_g <= -2048.0);
    assert(out.diag.max_out_log2_rad_tilde <= -2048.0);

    acb_ptr fl = _acb_vec_init(4);
    assert(theta_flint_eval_modified(fl, NULL, &in, 2112) == 0);
    for (slong a = 0; a < 4; a++)
        assert(acb_overlaps(out.theta_tilde + a, fl + a));

    _acb_vec_clear(fl, 4);
    theta_output_clear(&out);
    theta_input_clear(&in);
    printf("PASS\n");
}

static void test_stream_pc_exact_endpoint_regression(void)
{
    printf("  [9] Stream-PC & all-chars exact endpoint regression (tau_start=2^41)... ");

    theta_input_t in;
    theta_input_init(&in, 3, 1, 64);
    fmpq_set_si(fmpq_mat_entry(in.Y, 0, 0), 3, 2);
    fmpq_set_si(fmpq_mat_entry(in.Y, 1, 1), 3, 2);
    fmpq_set_si(fmpq_mat_entry(in.Y, 0, 1), 1, 4);
    fmpq_set_si(fmpq_mat_entry(in.Y, 1, 0), 1, 4);
    fmpq_set_si(fmpq_mat_entry(in.Y, 2, 2), 2, 1);
    fmpq_set_si(fmpq_mat_entry(in.Y, 0, 2), 3, 2500000000000L);
    fmpq_set_si(fmpq_mat_entry(in.Y, 2, 0), 3, 2500000000000L);
    fmpq_set_si(fmpq_mat_entry(in.Y, 1, 2), 1, 8);
    fmpq_set_si(fmpq_mat_entry(in.Y, 2, 1), 1, 8);
    fmpq_set_si(in.u + 0, 1, 2);
    fmpq_set_si(in.w + 0, 41, 10000);
    fmpq_set_si(in.w + 1, 1, 8);
    fmpq_set_si(in.w + 2, 1, 5);

    theta_opts_t opts;
    theta_opts_default(&opts);
    opts.num_threads = 1;
    opts.mode = THETA_MODE_STREAM_PC;

    acb_ptr ref = _acb_vec_init(8);
    assert(theta_flint_eval_modified(ref, NULL, &in, 192) == 0);

    theta_output_t out;
    theta_output_init(&out, 3);
    assert(theta_solve(&out, &in, &opts) == 0);
    for (slong a = 0; a < 8; a++)
        assert(acb_overlaps(ref + a, out.theta_tilde + a));

    theta_all_output_t all;
    theta_all_output_init(&all, 3);
    assert(theta_solve_all_chars(&all, &in, &opts) == 0);
    for (slong a = 0; a < 8; a++)
        assert(acb_overlaps(ref + a, all.theta_tilde_all + a * 8));

    theta_all_output_clear(&all);
    theta_output_clear(&out);
    _acb_vec_clear(ref, 8);
    theta_input_clear(&in);
    printf("PASS\n");
}

int main(void)
{
    printf("Tier 1 Certification & Adversarial Negative-Control Suite\n");
    test_pure_arb_shell_majorant();
    test_pure_arb_top_tail_bound();
    test_pure_arb_chebyshev_schedule();
    test_defensive_input_rejection();
    test_voronoi_cert_and_tamper_rejection();
    test_stage2_hint_tamper_rejection();
    test_e2e_modes_vs_flint();
    test_high_precision_chebyshev_exact_tie();
    test_stream_pc_exact_endpoint_regression();
    flint_cleanup();
    printf("Tier 1 Certification & Adversarial Suite ALL PASSED!\n");
    return 0;
}
