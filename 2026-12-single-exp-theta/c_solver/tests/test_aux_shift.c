/* The verification calls inside assert must also run in release builds. */
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "theta_solver.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <flint/arf.h>
#include <flint/fmpq_vec.h>
#include <flint/mag.h>

static double max_acb_diff(acb_srcptr a, acb_srcptr b, slong n, slong prec)
{
    acb_t d;
    arb_t r;
    acb_init(d);
    arb_init(r);
    double mx = 0.0;
    for (slong i = 0; i < n; i++) {
        acb_sub(d, a + i, b + i, prec);
        acb_abs(r, d, prec);
        double v = arf_get_d(arb_midref(r), ARF_RND_UP);
        if (v > mx) mx = v;
    }
    acb_clear(d);
    arb_clear(r);
    return mx;
}

static void verify_aux_against_flint(
    const char *label,
    const theta_input_t *in,
    int check_flint)
{
    const slong s = in->s;
    const slong n_cosets = WORD(1) << s;

    theta_opts_t opts;
    theta_opts_default(&opts);
    opts.mode = THETA_MODE_AUX_SHIFT;
    opts.seed = 2026263ULL;

    theta_output_t out;
    theta_output_init(&out, s);
    int rc = theta_solve(&out, in, &opts);
    if (rc != 0) {
        fprintf(stderr, "FAIL [%s]: theta_solve(THETA_MODE_AUX_SHIFT) returned rc=%d\n", label, rc);
        assert(rc == 0);
    }

    assert(out.diag.mode_used == THETA_MODE_AUX_SHIFT);
    assert(out.diag.M_nodes == 1);
    assert(out.diag.max_out_log2_rad_g < -(double)in->B);
    assert(out.diag.max_out_log2_rad_tilde < -(double)in->B);

    double err_flint = -1.0;
    if (check_flint) {
        acb_ptr fl = _acb_vec_init(n_cosets);
        assert(theta_flint_eval_modified(fl, NULL, in, in->B + 64) == 0);
        for (slong a = 0; a < n_cosets; a++) {
            if (!acb_overlaps(out.theta_tilde + a, fl + a)) {
                fprintf(stderr, "FAIL [%s]: acb_overlaps failed at coset a=%ld\n", label, (long)a);
                assert(0);
            }
        }
        err_flint = max_acb_diff(out.theta_tilde, fl, n_cosets, in->B + 32);
        _acb_vec_clear(fl, n_cosets);
    }

    printf("  [aux_shift] %-32s s=%ld B=%6ld M=%ld tr=%d J=%2ld/%2ld Ps=%3ld rad=2^%8.1f t=%7.1fms (s1=%.1f s2=%.1f)%s",
           label, (long)s, (long)in->B, (long)out.diag.M_nodes, out.diag.trials,
           (long)out.diag.max_J_seed, (long)out.diag.max_J_hi, (long)out.diag.P_sign_used,
           out.diag.max_out_log2_rad_tilde,
           out.diag.time_total_ms, out.diag.time_stage1_ms, out.diag.time_stage2_ms,
           check_flint ? "" : "\n");
    if (check_flint)
        printf(" | diff=%.2e [OVERLAP OK]\n", err_flint);
    fflush(stdout);

    theta_output_clear(&out);
}

static void verify_tie_ladder(const slong *rungs, size_t count)
{
    theta_input_t in;
    theta_input_init(&in, 2, 0, rungs[0]);
    fmpq_one(fmpq_mat_entry(in.Y, 0, 0));
    fmpq_one(fmpq_mat_entry(in.Y, 1, 1));
    for (size_t r = 0; r < count; r++) {
        in.B = rungs[r];
        char label[64];
        snprintf(label, sizeof label, "I_2 pure tie M=1 (%ldb)", (long)in.B);
        verify_aux_against_flint(label, &in, 1);
    }
    theta_input_clear(&in);
}

int main(int argc, char **argv)
{
    if (argc == 2 && strcmp(argv[1], "--tie-ladder") == 0) {
        /* Figure 2(b). Keep the multi-megabit runs out of the default test suite. */
        static const slong rungs[] = {100000, 1000000, 3321929, 10000000};
        verify_tie_ladder(rungs, sizeof rungs / sizeof *rungs);
        flint_cleanup();
        return 0;
    }
    if (argc != 1) {
        fprintf(stderr, "Usage: %s [--tie-ladder]\n", argv[0]);
        return 2;
    }
    printf("Algorithm A.2 (Theorem 3.4, M=1 Six-Point Auxiliary Shift) Certified FLINT Suite\n");

    /* 1. s = 1 shifted odd characteristic b = 1 (u = 1/2) on Omega = i */
    {
        theta_input_t in;
        theta_input_init(&in, 1, 1, 128);
        fmpq_set_si(fmpq_mat_entry(in.Y, 0, 0), 1, 1);
        fmpq_set_si(in.u + 0, 1, 2);
        verify_aux_against_flint("s=1 Omega=i u=1/2 (b=1)", &in, 1);
        theta_input_clear(&in);
    }

    /* 2. I_2 pure tie lattice (exact 2^s ties, gap_0 = 0!) */
    {
        theta_input_t in;
        theta_input_init(&in, 2, 0, 64);
        fmpq_set_si(fmpq_mat_entry(in.Y, 0, 0), 1, 1);
        fmpq_set_si(fmpq_mat_entry(in.Y, 1, 1), 1, 1);
        verify_aux_against_flint("I_2 pure tie (64b)", &in, 1);
        in.B = 512;
        verify_aux_against_flint("I_2 pure tie (512b)", &in, 1);
        theta_input_clear(&in);
    }

    /* 3. Odd-Characteristic Killer z = (1/2, 0, 0) on I_3 (exact odd-char zeros!) */
    {
        theta_input_t in;
        theta_input_init(&in, 3, 1, 128);
        for (slong i = 0; i < 3; i++)
            fmpq_set_si(fmpq_mat_entry(in.Y, i, i), 1, 1);
        fmpq_set_si(in.u + 0, 1, 2);
        verify_aux_against_flint("Odd-Char Killer z=(1/2,0,0)", &in, 1);
        theta_input_clear(&in);
    }

    /* 4. Large imaginary shift w = (50, 50) on F_2 (quasi-periodicity reduction) */
    {
        theta_input_t in;
        theta_input_init(&in, 2, 1, 256);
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
        verify_aux_against_flint("F_2 large shift w=(50,50)", &in, 1);
        theta_input_clear(&in);
    }

    /* 5. Skewed diag(1, 50, 2500) at 512 bits */
    {
        theta_input_t in;
        theta_input_init(&in, 3, 0, 512);
        fmpq_set_si(fmpq_mat_entry(in.Y, 0, 0), 1, 1);
        fmpq_set_si(fmpq_mat_entry(in.Y, 1, 1), 50, 1);
        fmpq_set_si(fmpq_mat_entry(in.Y, 2, 2), 2500, 1);
        verify_aux_against_flint("Skewed diag(1,50,2500) 512b", &in, 1);
        theta_input_clear(&in);
    }

    /* 6. Ultra-Skew diag(1, 1e20, 1e40) (K_Y = 2.5e39, exact 1D product check) */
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

        theta_opts_t opts;
        theta_opts_default(&opts);
        opts.mode = THETA_MODE_AUX_SHIFT;
        opts.seed = 2026263ULL;
        theta_output_t out;
        theta_output_init(&out, 3);
        assert(theta_solve(&out, &in, &opts) == 0);
        assert(out.diag.M_nodes == 1);

        theta_input_t in1d;
        theta_input_init(&in1d, 1, 0, 128);
        fmpq_set_si(fmpq_mat_entry(in1d.Y, 0, 0), 1, 1);
        acb_ptr fl1d = _acb_vec_init(2);
        assert(theta_flint_eval_modified(fl1d, NULL, &in1d, 192) == 0);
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
        printf("  [aux_shift] %-32s s=3 B=   128 M=%ld tr=%d J=%2ld/%2ld Ps=%3ld rad=2^%8.1f t=%7.1fms | exact-1D-prod [OVERLAP OK]\n",
               "Ultra-Skew diag(1,1e20,1e40)", (long)out.diag.M_nodes, out.diag.trials,
               (long)out.diag.max_J_seed, (long)out.diag.max_J_hi, (long)out.diag.P_sign_used,
               out.diag.max_out_log2_rad_g, out.diag.time_total_ms);
        fflush(stdout);
        acb_clear(ref_a);
        _acb_vec_clear(fl1d, 2);
        theta_input_clear(&in1d);
        theta_output_clear(&out);
        theta_input_clear(&in);
    }

    /* 7. Large lam_1 = 1e40 * I_3 (exact 2^{popcount(a)} check) */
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
        opts.mode = THETA_MODE_AUX_SHIFT;
        opts.seed = 2026263ULL;
        theta_output_t out;
        theta_output_init(&out, 3);
        assert(theta_solve(&out, &in, &opts) == 0);
        assert(out.diag.M_nodes == 1);

        acb_t ref_c; acb_init(ref_c);
        for (slong a = 0; a < 8; a++) {
            slong wt = (a & 1) + ((a >> 1) & 1) + ((a >> 2) & 1);
            acb_set_si(ref_c, WORD(1) << wt);
            assert(acb_overlaps(out.g + a, ref_c));
        }
        printf("  [aux_shift] %-32s s=3 B=   128 M=%ld tr=%d J=%2ld/%2ld Ps=%3ld rad=2^%8.1f t=%7.1fms | exact-2^wt [OVERLAP OK]\n",
               "Large lam1 (1e40 * I_3)", (long)out.diag.M_nodes, out.diag.trials,
               (long)out.diag.max_J_seed, (long)out.diag.max_J_hi, (long)out.diag.P_sign_used,
               out.diag.max_out_log2_rad_g, out.diag.time_total_ms);
        fflush(stdout);
        acb_clear(ref_c);
        theta_output_clear(&out);
        theta_input_clear(&in);
    }

    /* 8. s = 4 Omega_2 cascading-zero matrix (64b and 1024b!) */
    {
        theta_input_t in;
        theta_input_init(&in, 4, 0, 64);
        for (slong i = 0; i < 4; i++)
            fmpq_set_si(fmpq_mat_entry(in.Y, i, i), 1, 1);
        fmpq_set_si(fmpq_mat_entry(in.X, 0, 1), 1, 2);
        fmpq_set_si(fmpq_mat_entry(in.X, 1, 0), 1, 2);
        fmpq_set_si(fmpq_mat_entry(in.X, 2, 3), 1, 4);
        fmpq_set_si(fmpq_mat_entry(in.X, 3, 2), 1, 4);
        verify_aux_against_flint("s=4 Omega_2 cascading-zero (64b)", &in, 1);
        in.B = 1024;
        verify_aux_against_flint("s=4 Omega_2 cascading-zero (1kb)", &in, 1);
        theta_input_clear(&in);
    }

    /* 9. Dense shifted F_3, F_4 and unshifted F_5 (all verified against FLINT acb_theta_all) */
    for (slong s = 3; s <= 5; s++) {
        int is_sh = (s <= 4) ? 1 : 0;
        theta_input_t in;
        theta_input_init(&in, s, is_sh, 128);
        for (slong i = 0; i < s; i++) {
            fmpq_set_si(fmpq_mat_entry(in.Y, i, i), 10 + 3 * i, 8);
            fmpq_set_si(fmpq_mat_entry(in.X, i, i), (i & 1) ? 1 : -1, 7);
            if (is_sh) {
                fmpq_set_si(in.u + i, i - 1, 7);
                fmpq_set_si(in.w + i, 2 * i - 1, 9);
            }
            for (slong j = i + 1; j < s; j++) {
                slong ynum = ((i + j) % 2 == 0) ? 1 : -1;
                fmpq_set_si(fmpq_mat_entry(in.Y, i, j), ynum, 5 + 2 * (j - i) + i);
                fmpq_set_si(fmpq_mat_entry(in.Y, j, i), ynum, 5 + 2 * (j - i) + i);
                fmpq_set_si(fmpq_mat_entry(in.X, i, j), 1, 5 + (j - i));
                fmpq_set_si(fmpq_mat_entry(in.X, j, i), 1, 5 + (j - i));
            }
        }
        char lbl[64];
        snprintf(lbl, sizeof(lbl), "Dense F_%ld %s (128b)", (long)s, is_sh ? "shifted" : "unshifted");
        verify_aux_against_flint(lbl, &in, 1);
        theta_input_clear(&in);
    }

    /* 10. High-Precision M = 1 Quasi-Linear-B Ladder on PURE-TIE I_2 & CASCADING-ZERO Omega_2
     *     (where interpolation needs M = O(B) Chebyshev nodes, while Alg A.2 keeps M = 1 and
     *      constant B-independent J_seed / P_sign!) */
    printf("  --- High-Precision M = 1 Quasi-Linear-B Ladder on Tied / Vanishing Inputs ---\n");
    static const slong small_rungs[] = {1000, 10000, 100000};
    verify_tie_ladder(small_rungs, sizeof small_rungs / sizeof *small_rungs);
    {
        theta_input_t in;
        theta_input_init(&in, 4, 0, 10000);
        for (slong i = 0; i < 4; i++)
            fmpq_set_si(fmpq_mat_entry(in.Y, i, i), 1, 1);
        fmpq_set_si(fmpq_mat_entry(in.X, 0, 1), 1, 2);
        fmpq_set_si(fmpq_mat_entry(in.X, 1, 0), 1, 2);
        fmpq_set_si(fmpq_mat_entry(in.X, 2, 3), 1, 4);
        fmpq_set_si(fmpq_mat_entry(in.X, 3, 2), 1, 4);
        verify_aux_against_flint("s=4 Omega_2 M=1 (10kb)", &in, 1);
        theta_input_clear(&in);
    }

    printf("  --- Hybrid Default Dispatch (Direct Stream-PC -> Alg A.2 M=1 Fallback) & Cert ---\n");
    {
        /* Pure tie I_2 under default THETA_MODE_STREAM_PC MUST auto-fallback to Alg A.2 (M = 1) */
        theta_input_t in;
        theta_input_init(&in, 2, 0, 1024);
        fmpq_set_si(fmpq_mat_entry(in.Y, 0, 0), 1, 1);
        fmpq_set_si(fmpq_mat_entry(in.Y, 1, 1), 1, 1);

        theta_opts_t opts;
        theta_opts_default(&opts);
        opts.mode = THETA_MODE_STREAM_PC;

        theta_output_t out;
        theta_output_init(&out, 2);
        assert(theta_solve(&out, &in, &opts) == 0);
        assert(out.diag.mode_used == THETA_MODE_AUX_SHIFT);
        assert(out.diag.M_nodes == 1);
        assert(out.diag.max_out_log2_rad_tilde <= -1024.0);

        acb_ptr fl = _acb_vec_init(4);
        assert(theta_flint_eval_modified(fl, NULL, &in, 1088) == 0);
        for (slong a = 0; a < 4; a++)
            assert(acb_overlaps(out.theta_tilde + a, fl + a));
        printf("  [hybrid]    I_2 pure tie (1024b) -> auto Alg A.2 M=1 in %.1f ms [OVERLAP OK]\n",
               out.diag.time_total_ms);

        /* Also test Tier-2 JSON cert emission on pure tie I_2 via hybrid fallback */
        in.B = 64;
        char *cjson = NULL;
        assert(theta_solve_emit_cert_json(&out, &cjson, &in, &opts) == 0);
        assert(cjson != NULL && strstr(cjson, "\"aux_shift\"") != NULL);
        assert(out.diag.mode_used == THETA_MODE_AUX_SHIFT && out.diag.M_nodes == 1);
        printf("  [hybrid]    I_2 pure tie (64b) Tier-2 JSON cert emitted (%zu bytes) [OK]\n",
               strlen(cjson));
        theta_ffi_free_str(cjson);

        _acb_vec_clear(fl, 4);
        theta_output_clear(&out);
        theta_input_clear(&in);
    }
    {
        /* Smooth F_3 under default THETA_MODE_STREAM_PC MUST stay on Direct Stream-PC (M = 1) */
        theta_input_t in;
        theta_input_init(&in, 3, 0, 128);
        for (slong i = 0; i < 3; i++) {
            fmpq_set_si(fmpq_mat_entry(in.Y, i, i), 10 + 3 * i, 8);
            fmpq_set_si(fmpq_mat_entry(in.X, i, i), (i & 1) ? 1 : -1, 7);
            for (slong j = i + 1; j < 3; j++) {
                fmpq_set_si(fmpq_mat_entry(in.Y, i, j), 1, 5 + 2 * (j - i) + i);
                fmpq_set_si(fmpq_mat_entry(in.Y, j, i), 1, 5 + 2 * (j - i) + i);
            }
        }
        theta_opts_t opts;
        theta_opts_default(&opts);
        opts.mode = THETA_MODE_STREAM_PC;
        theta_output_t out;
        theta_output_init(&out, 3);
        assert(theta_solve(&out, &in, &opts) == 0);
        assert(out.diag.mode_used == THETA_MODE_STREAM_PC);
        assert(out.diag.M_nodes == 1);
        printf("  [hybrid]    Smooth F_3 (128b) -> stays Direct Stream-PC M=1 in %.1f ms [OK]\n",
               out.diag.time_total_ms);
        theta_output_clear(&out);
        theta_input_clear(&in);
    }

    printf("ALL Algorithm A.2 (Theorem 3.4, M=1) C11/FLINT tests PASSED!\n");
    flint_cleanup();
    return 0;
}
