#include "theta_solver.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <flint/arf.h>
#include <flint/fmpq_vec.h>
#include <flint/mag.h>

static double max_acb_diff(acb_srcptr a, acb_srcptr b, slong n, slong prec)
{
    acb_t d; arb_t r;
    acb_init(d); arb_init(r);
    double mx = 0.0;
    for (slong i = 0; i < n; i++) {
        acb_sub(d, a + i, b + i, prec);
        acb_abs(r, d, prec);
        double v = arf_get_d(arb_midref(r), ARF_RND_UP);
        if (v > mx) mx = v;
    }
    acb_clear(d); arb_clear(r);
    return mx;
}

static void verify_against_flint(
    const char *label,
    const theta_input_t *in,
    theta_mode_t mode,
    int check_flint)
{
    const slong s = in->s;
    const slong n_cosets = WORD(1) << s;
    theta_opts_t opts;
    theta_opts_default(&opts);
    opts.mode = mode;

    theta_output_t out;
    theta_output_init(&out, s);
    int rc = theta_solve(&out, in, &opts);
    assert(rc == 0);

    /* Verify certified output ball radius < 2^{-B} */
    double target = ldexp(1.0, -(int)in->B);
    assert(out.diag.max_out_rad_g < target);
    assert(out.diag.max_out_rad_tilde < target);

    double err_flint = -1.0;
    if (check_flint) {
        acb_ptr fl = _acb_vec_init(n_cosets);
        assert(theta_flint_eval_modified(fl, NULL, in, in->B + 64) == 0);
        for (slong a = 0; a < n_cosets; a++)
            assert(acb_overlaps(out.theta_tilde + a, fl + a));
        err_flint = max_acb_diff(out.theta_tilde, fl, n_cosets, in->B + 32);
        assert(err_flint < target);
        _acb_vec_clear(fl, n_cosets);
    }

    printf("  [table2] %-30s s=%ld B=%3ld M=%2ld J=%2ld/%2ld rad=%.2e bh=%.2e t=%6.1fms%s",
           label, s, in->B, out.diag.M_nodes, out.diag.max_J_seed, out.diag.max_J_hi,
           out.diag.max_out_rad_tilde, out.diag.max_bh_ratio, out.diag.time_total_ms,
           check_flint ? "" : " [no-flint-oracle]\n");
    if (check_flint)
        printf(" | flint_diff=%.2e [OVERLAP OK]\n", err_flint);
    fflush(stdout);

    theta_output_clear(&out);
}

int main(void)
{
    printf("Phase 4: Paper 1 Table 2 End-to-End Certified Solver Tests\n");

    /* 1. I_2 (pure tie lattice — exercises full Las Vegas perturbation!) */
    {
        theta_input_t in;
        theta_input_init(&in, 2, 0, 64);
        fmpq_set_si(fmpq_mat_entry(in.Y, 0, 0), 1, 1);
        fmpq_set_si(fmpq_mat_entry(in.Y, 1, 1), 1, 1);
        verify_against_flint("I_2 pure tie (64b)", &in, THETA_MODE_ADAPTIVE_CERT, 1);
        theta_input_clear(&in);
    }

    /* 2. Generic F_3 unshifted: both Alg A.4 Las Vegas and Direct Tie-Free (Thm 4.3(2)) */
    {
        theta_input_t in;
        theta_input_init(&in, 3, 0, 128);
        fmpq_set_si(fmpq_mat_entry(in.X, 0, 0), 1, 5);
        fmpq_set_si(fmpq_mat_entry(in.X, 0, 1), 1, 4);
        fmpq_set_si(fmpq_mat_entry(in.X, 1, 0), 1, 4);
        fmpq_set_si(fmpq_mat_entry(in.X, 1, 2), -1, 3);
        fmpq_set_si(fmpq_mat_entry(in.X, 2, 1), -1, 3);
        fmpq_set_si(fmpq_mat_entry(in.Y, 0, 0), 6, 5);
        fmpq_set_si(fmpq_mat_entry(in.Y, 0, 1), 1, 5);
        fmpq_set_si(fmpq_mat_entry(in.Y, 1, 0), 1, 5);
        fmpq_set_si(fmpq_mat_entry(in.Y, 0, 2), 1, 7);
        fmpq_set_si(fmpq_mat_entry(in.Y, 2, 0), 1, 7);
        fmpq_set_si(fmpq_mat_entry(in.Y, 1, 1), 9, 5);
        fmpq_set_si(fmpq_mat_entry(in.Y, 1, 2), 1, 4);
        fmpq_set_si(fmpq_mat_entry(in.Y, 2, 1), 1, 4);
        fmpq_set_si(fmpq_mat_entry(in.Y, 2, 2), 13, 5);
        verify_against_flint("F_3 generic Alg A.4 (128b)", &in, THETA_MODE_ADAPTIVE_CERT, 1);
        verify_against_flint("F_3 generic Direct (128b)", &in, THETA_MODE_DIRECT_TIEFREE, 1);
        theta_input_clear(&in);
    }

    /* 3. Odd-Characteristic Killer z = (1/2, 0, 0) on I_3 (Obs 4.4(1) bypass!) */
    {
        theta_input_t in;
        theta_input_init(&in, 3, 1, 64);
        for (slong i = 0; i < 3; i++)
            fmpq_set_si(fmpq_mat_entry(in.Y, i, i), 1, 1);
        fmpq_set_si(in.u + 0, 1, 2);
        verify_against_flint("Odd-Char Killer z=(1/2,0,0)", &in, THETA_MODE_ADAPTIVE_CERT, 1);
        theta_input_clear(&in);
    }

    /* 4. Large imaginary shift w = (50, 50) on F_2 (quasi-periodicity reduction!) */
    {
        theta_input_t in;
        theta_input_init(&in, 2, 1, 128);
        fmpq_set_si(fmpq_mat_entry(in.X, 0, 0), 1, 4);
        fmpq_set_si(fmpq_mat_entry(in.X, 0, 1), 1, 5);
        fmpq_set_si(fmpq_mat_entry(in.X, 1, 0), 1, 5);
        fmpq_set_si(fmpq_mat_entry(in.X, 1, 1), -1, 3);
        fmpq_set_si(fmpq_mat_entry(in.Y, 0, 0), 5, 4);
        fmpq_set_si(fmpq_mat_entry(in.Y, 0, 1), 1, 4);
        fmpq_set_si(fmpq_mat_entry(in.Y, 1, 0), 1, 4);
        fmpq_set_si(fmpq_mat_entry(in.Y, 1, 1), 7, 4);
        fmpq_set_si(in.u + 0, 3, 10);
        fmpq_set_si(in.u + 1, -2, 7);
        fmpq_set_si(in.w + 0, 50, 1);
        fmpq_set_si(in.w + 1, 50, 1);
        verify_against_flint("F_2 large shift w=(50,50)", &in, THETA_MODE_ADAPTIVE_CERT, 1);
        theta_input_clear(&in);
    }

    /* 5. Skewed diag(1, 50, 2500) at 256 bits (high precision sign-locked decoupling!) */
    {
        theta_input_t in;
        theta_input_init(&in, 3, 0, 256);
        fmpq_set_si(fmpq_mat_entry(in.Y, 0, 0), 1, 1);
        fmpq_set_si(fmpq_mat_entry(in.Y, 1, 1), 50, 1);
        fmpq_set_si(fmpq_mat_entry(in.Y, 2, 2), 2500, 1);
        verify_against_flint("Skewed diag(1,50,2500) 256b", &in, THETA_MODE_ADAPTIVE_CERT, 1);
        theta_input_clear(&in);
    }

    /* 6. Ultra-Skew diag(1, 1e20, 1e40) at 128 bits (K_Y = 2.5e39, check exact factorized g_a!) */
    {
        theta_input_t in;
        theta_input_init(&in, 3, 0, 128);
        fmpz_t e20, e40;
        fmpz_init(e20); fmpz_init(e40);
        fmpz_ui_pow_ui(e20, 10, 20);
        fmpz_ui_pow_ui(e40, 10, 40);
        fmpq_set_si(fmpq_mat_entry(in.Y, 0, 0), 1, 1);
        fmpq_set_fmpz(fmpq_mat_entry(in.Y, 1, 1), e20);
        fmpq_set_fmpz(fmpq_mat_entry(in.Y, 2, 2), e40);
        fmpz_clear(e20); fmpz_clear(e40);

        /* Verify normalized g_a against exact 1D product formula:
         * On diag(1, 1e20, 1e40), g_{(a0,a1,a2)} = g_{a0}(i) * (2 if a1 else 1) * (2 if a2 else 1)
         * up to exp(-pi*1e20) << 2^{-128}! */
        theta_opts_t opts;
        theta_opts_default(&opts);
        theta_output_t out;
        theta_output_init(&out, 3);
        assert(theta_solve(&out, &in, &opts) == 0);

        theta_input_t in1d;
        theta_input_init(&in1d, 1, 0, 128);
        fmpq_set_si(fmpq_mat_entry(in1d.Y, 0, 0), 1, 1);
        acb_ptr fl1d = _acb_vec_init(2);
        assert(theta_flint_eval_modified(fl1d, NULL, &in1d, 192) == 0);
        /* g_0(i) = theta_0(i), g_1(i) = exp(pi/4) * theta_1(i) */
        arb_t ep4; arb_init(ep4);
        arb_const_pi(ep4, 192);
        arb_mul_2exp_si(ep4, ep4, -2);
        arb_exp(ep4, ep4, 192);
        acb_mul_arb(fl1d + 1, fl1d + 1, ep4, 192);
        arb_clear(ep4);

        acb_t ref_a; acb_init(ref_a);
        for (slong a = 0; a < 8; a++) {
            acb_set(ref_a, fl1d + (a & 1));
            if (a & 2) acb_mul_2exp_si(ref_a, ref_a, 1);
            if (a & 4) acb_mul_2exp_si(ref_a, ref_a, 1);
            assert(acb_overlaps(out.g + a, ref_a));
        }
        printf("  [table2] %-30s s=3 B=128 M=%2ld J=%2ld/%2ld rad=%.2e bh=%.2e t=%6.1fms | exact-1D-prod [OVERLAP OK]\n",
               "Ultra-Skew diag(1,1e20,1e40)", out.diag.M_nodes, out.diag.max_J_seed, out.diag.max_J_hi,
               out.diag.max_out_rad_g, out.diag.max_bh_ratio, out.diag.time_total_ms);
        fflush(stdout);
        acb_clear(ref_a);
        _acb_vec_clear(fl1d, 2);
        theta_input_clear(&in1d);
        theta_output_clear(&out);
        theta_input_clear(&in);
    }

    /* 7. Large lam_1 = 1e40 * I_3 (g_0 = 1, g_a = 2 for a != 0 to 128+ bits!) */
    {
        theta_input_t in;
        theta_input_init(&in, 3, 0, 128);
        fmpz_t e40;
        fmpz_init(e40);
        fmpz_ui_pow_ui(e40, 10, 40);
        for (slong i = 0; i < 3; i++)
            fmpq_set_fmpz(fmpq_mat_entry(in.Y, i, i), e40);
        fmpz_clear(e40);

        theta_opts_t opts;
        theta_opts_default(&opts);
        theta_output_t out;
        theta_output_init(&out, 3);
        assert(theta_solve(&out, &in, &opts) == 0);
        /* On 1e40 * I_3, coset a has 2^{popcount(a)} equal minimizers (+/- 1/2 on active coords),
         * so g_a = 2^{popcount(a)} up to exp(-pi * 1e40) << 2^{-128}! */
        acb_t ref_c;
        acb_init(ref_c);
        for (slong a = 0; a < 8; a++) {
            slong wt = (a & 1) + ((a >> 1) & 1) + ((a >> 2) & 1);
            acb_set_si(ref_c, WORD(1) << wt);
            assert(acb_overlaps(out.g + a, ref_c));
        }
        printf("  [table2] %-30s s=3 B=128 M=%2ld J=%2ld/%2ld rad=%.2e bh=%.2e t=%6.1fms | exact-2^wt [OVERLAP OK]\n",
               "Large lam1 (1e40 * I_3)", out.diag.M_nodes, out.diag.max_J_seed, out.diag.max_J_hi,
               out.diag.max_out_rad_g, out.diag.max_bh_ratio, out.diag.time_total_ms);
        fflush(stdout);
        acb_clear(ref_c);
        theta_output_clear(&out);
        theta_input_clear(&in);
    }

    /* 8. s=4 Omega_2 cascading-zero matrix (64b) */
    {
        theta_input_t in;
        theta_input_init(&in, 4, 0, 64);
        for (slong i = 0; i < 4; i++)
            fmpq_set_si(fmpq_mat_entry(in.Y, i, i), 1, 1);
        fmpq_set_si(fmpq_mat_entry(in.X, 0, 1), 1, 2);
        fmpq_set_si(fmpq_mat_entry(in.X, 1, 0), 1, 2);
        fmpq_set_si(fmpq_mat_entry(in.X, 2, 3), 1, 4);
        fmpq_set_si(fmpq_mat_entry(in.X, 3, 2), 1, 4);
        verify_against_flint("s=4 Omega_2 cascading-zero", &in, THETA_MODE_ADAPTIVE_CERT, 1);
        theta_input_clear(&in);
    }

    /* 9. s=4 shifted F_4 generic at 64b (both Alg A.4 and Direct) */
    {
        theta_input_t in;
        theta_input_init(&in, 4, 1, 64);
        for (slong i = 0; i < 4; i++) {
            fmpq_set_si(fmpq_mat_entry(in.Y, i, i), 6 + 2 * i, 5);
            fmpq_set_si(fmpq_mat_entry(in.X, i, i), (i & 1) ? 1 : -1, 7);
            fmpq_set_si(in.u + i, i - 1, 7);
            fmpq_set_si(in.w + i, 1 - i, 9);
            for (slong j = i + 1; j < 4; j++) {
                slong ynum = ((i + j) % 2 == 0) ? 1 : -1;
                fmpq_set_si(fmpq_mat_entry(in.Y, i, j), ynum, 4 + 2 * (j - i) + i);
                fmpq_set_si(fmpq_mat_entry(in.Y, j, i), ynum, 4 + 2 * (j - i) + i);
                fmpq_set_si(fmpq_mat_entry(in.X, i, j), 1, 3 + (j - i));
                fmpq_set_si(fmpq_mat_entry(in.X, j, i), 1, 3 + (j - i));
            }
        }
        verify_against_flint("s=4 F_4 shifted Alg A.4 (64b)", &in, THETA_MODE_ADAPTIVE_CERT, 1);
        verify_against_flint("s=4 F_4 shifted Direct (64b)", &in, THETA_MODE_DIRECT_TIEFREE, 1);
        theta_input_clear(&in);
    }

    flint_cleanup();
    printf("Phase 4 Table 2 PASSED!\n");
    return 0;
}
