#define _POSIX_C_SOURCE 200809L
#include "theta_solver.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static int verify_all_vs_flint(
    const char *label,
    const theta_input_t *in,
    const theta_opts_t *opts,
    int check_flint)
{
    const slong s = in->s;
    const slong n_all = WORD(1) << (2 * s);
    theta_all_output_t out;
    theta_all_output_init(&out, s);

    int rc = theta_solve_all_chars(&out, in, opts);
    if (rc != 0) {
        fprintf(stderr, "FAIL [%s]: theta_solve_all_chars rc=%d\n", label, rc);
        theta_all_output_clear(&out);
        return 1;
    }

    int fail = 0;
    double fl_ms = 0.0;
    double max_diff = 0.0;
    slong mismatches = 0;
    slong first_bad_a = -1, first_bad_b = -1;

    if (check_flint) {
        acb_ptr fl = _acb_vec_init(n_all);
        double t0 = now_ms();
        int rcf = theta_flint_eval_all_chars(fl, NULL, in, in->B + 64);
        fl_ms = now_ms() - t0;
        if (rcf != 0) {
            fprintf(stderr, "FAIL [%s]: FLINT acb_theta_all rc=%d\n", label, rcf);
            _acb_vec_clear(fl, n_all);
            theta_all_output_clear(&out);
            return 1;
        }
        acb_t diff; arb_t ad;
        acb_init(diff); arb_init(ad);
        const slong n_cosets = WORD(1) << s;
        for (slong a = 0; a < n_cosets; a++) {
            for (slong b = 0; b < n_cosets; b++) {
                slong idx = a * n_cosets + b;
                if (!acb_overlaps(out.theta_tilde_all + idx, fl + idx)) {
                    mismatches++;
                    if (first_bad_a < 0) { first_bad_a = a; first_bad_b = b; }
                }
                acb_sub(diff, out.theta_tilde_all + idx, fl + idx, in->B + 32);
                acb_abs(ad, diff, in->B + 32);
                double d = arf_get_d(arb_midref(ad), ARF_RND_UP);
                if (d > max_diff) max_diff = d;
            }
        }
        acb_clear(diff); arb_clear(ad);
        if (mismatches > 0) {
            fprintf(stderr, "FAIL [%s]: %ld/%ld char mismatches! first=(a=%ld,b=%ld)\n",
                    label, mismatches, n_all, first_bad_a, first_bad_b);
            slong bad_idx = first_bad_a * n_cosets + first_bad_b;
            fprintf(stderr, "  ours : "); acb_printd(out.theta_tilde_all + bad_idx, 12); fprintf(stderr, "\n");
            fprintf(stderr, "  flint: "); acb_printd(fl + bad_idx, 12); fprintf(stderr, "\n");
            fail = 1;
        }
        _acb_vec_clear(fl, n_all);
    }

    printf("[%s] %-26s s=%ld 4^s=%5ld B=%3ld  M=%2ld  arc=%4ld  t=%.1fms",
           fail ? "FAIL" : "PASS", label, s, n_all, in->B,
           out.diag.M_nodes, out.diag.stage1_arc_evals, out.diag.time_total_ms);
    if (check_flint) {
        double sp = (out.diag.time_total_ms > 0.0) ? (fl_ms / out.diag.time_total_ms) : 0.0;
        printf("  FLINT=%.1fms (%.2fx)  max_diff=%.2e", fl_ms, sp, max_diff);
    }
    printf("  rad=%.2e  bh=%.2f\n", out.diag.max_out_rad_tilde, out.diag.max_bh_ratio);

    theta_all_output_clear(&out);
    return fail;
}

static void fill_family_F(theta_input_t *in, slong s, int shifted, slong B)
{
    theta_input_init(in, s, shifted, B);
    for (slong i = 0; i < s; i++) {
        fmpq_set_si(fmpq_mat_entry(in->Y, i, i), 10 + 3 * i, 8);
        fmpq_set_si(fmpq_mat_entry(in->X, i, i), (i & 1) ? 1 : -1, 7);
        for (slong j = i + 1; j < s; j++) {
            slong ynum = ((i + j) % 2 == 0) ? 1 : -1;
            fmpq_set_si(fmpq_mat_entry(in->Y, i, j), ynum, 5 + 2 * (j - i) + i);
            fmpq_set_si(fmpq_mat_entry(in->Y, j, i), ynum, 5 + 2 * (j - i) + i);
            fmpq_set_si(fmpq_mat_entry(in->X, i, j), 1, 5 + (j - i));
            fmpq_set_si(fmpq_mat_entry(in->X, j, i), 1, 5 + (j - i));
        }
        if (shifted) {
            fmpq_set_si(in->u + i, i - 1, 7);
            fmpq_set_si(in->w + i, 2 * i - 1, 9);
        }
    }
}

int main(void)
{
    int fails = 0;
    theta_opts_t opts;
    theta_opts_default(&opts);
    opts.mode = THETA_MODE_STREAM_PC;
    opts.num_threads = 8;

    printf("=== Certified O~(4^s) All-Characteristics Suite vs. FLINT 3.6.0 acb_theta_all ===\n");

    /* 1. Pure Tie I_2 (M > 1 perturbed Chebyshev + exact odd-char zeros) */
    {
        theta_input_t in;
        theta_input_init(&in, 2, 0, 64);
        fmpq_set_si(fmpq_mat_entry(in.Y, 0, 0), 1, 1);
        fmpq_set_si(fmpq_mat_entry(in.Y, 1, 1), 1, 1);
        fails += verify_all_vs_flint("I_2 pure tie (unsh)", &in, &opts, 1);
        theta_input_clear(&in);
    }

    /* 2. F_3 unshifted (64 chars, B=128) */
    {
        theta_input_t in;
        fill_family_F(&in, 3, 0, 128);
        fails += verify_all_vs_flint("F_3 unshifted 128b", &in, &opts, 1);
        theta_input_clear(&in);
    }

    /* 3. F_3 shifted with large shift forcing non-trivial m_qp, k_qp (64 chars, B=128) */
    {
        theta_input_t in;
        fill_family_F(&in, 3, 1, 128);
        fmpq_set_si(in.u + 0, 13, 5);
        fmpq_set_si(in.w + 0, -17, 6);
        fmpq_set_si(in.u + 1, -11, 4);
        fmpq_set_si(in.w + 1, 19, 5);
        fmpq_set_si(in.u + 2, 7, 3);
        fmpq_set_si(in.w + 2, -13, 4);
        fails += verify_all_vs_flint("F_3 large shift 128b", &in, &opts, 1);
        theta_input_clear(&in);
    }

    /* 4. Unimodularly sheared s=3 (forces non-trivial LLL U != I with odd/even r_b signs!) */
    {
        theta_input_t base, in;
        fill_family_F(&base, 3, 1, 96);
        /* Build unimodular U_sh = [[1, 3, -2], [0, 1, 2], [0, 0, 1]] * [[1,0,0],[2,1,0],[-1,1,1]] */
        fmpq_mat_t A, B_m, U_sh, U_sh_T, tmp;
        fmpq_mat_init(A, 3, 3); fmpq_mat_init(B_m, 3, 3);
        fmpq_mat_init(U_sh, 3, 3); fmpq_mat_init(U_sh_T, 3, 3); fmpq_mat_init(tmp, 3, 3);
        fmpq_mat_one(A); fmpq_mat_one(B_m);
        fmpq_set_si(fmpq_mat_entry(A, 0, 1), 3, 1);
        fmpq_set_si(fmpq_mat_entry(A, 0, 2), -2, 1);
        fmpq_set_si(fmpq_mat_entry(A, 1, 2), 2, 1);
        fmpq_set_si(fmpq_mat_entry(B_m, 1, 0), 2, 1);
        fmpq_set_si(fmpq_mat_entry(B_m, 2, 0), -1, 1);
        fmpq_set_si(fmpq_mat_entry(B_m, 2, 1), 1, 1);
        fmpq_mat_mul(U_sh, A, B_m);
        fmpq_mat_transpose(U_sh_T, U_sh);

        theta_input_init(&in, 3, 1, 96);
        fmpq_mat_mul(tmp, U_sh_T, base.Y); fmpq_mat_mul(in.Y, tmp, U_sh);
        fmpq_mat_mul(tmp, U_sh_T, base.X); fmpq_mat_mul(in.X, tmp, U_sh);
        fmpq_set_si(in.u + 0, 9, 7); fmpq_set_si(in.w + 0, -11, 5);
        fmpq_set_si(in.u + 1, -5, 3); fmpq_set_si(in.w + 1, 8, 7);
        fmpq_set_si(in.u + 2, 4, 5); fmpq_set_si(in.w + 2, -9, 4);
        fails += verify_all_vs_flint("Sheared s=3 (LLL+QP)", &in, &opts, 1);

        theta_input_clear(&in);
        theta_input_clear(&base);
        fmpq_mat_clear(A); fmpq_mat_clear(B_m);
        fmpq_mat_clear(U_sh); fmpq_mat_clear(U_sh_T); fmpq_mat_clear(tmp);
    }

    /* 5. Head-to-head parity & speed vs. FLINT acb_theta_all for s = 4, 5, 6 */
    for (slong s = 4; s <= 6; s++) {
        theta_input_t in;
        fill_family_F(&in, s, 0, 64);
        char lbl[48];
        snprintf(lbl, sizeof(lbl), "F_%ld unshifted (4^%ld)", s, s);
        fails += verify_all_vs_flint(lbl, &in, &opts, 1);
        theta_input_clear(&in);
    }

    /* 6. Shifted F_5 (1,024 chars) head-to-head vs FLINT */
    {
        theta_input_t in;
        fill_family_F(&in, 5, 1, 64);
        fails += verify_all_vs_flint("F_5 shifted (4^5)", &in, &opts, 1);
        theta_input_clear(&in);
    }

    /* 7. High-precision M=1 exact-tie I_2 (all 16 chars, B=1024) via auto Alg A.5 fallback */
    {
        theta_input_t in;
        theta_input_init(&in, 2, 0, 1024);
        fmpq_set_si(fmpq_mat_entry(in.Y, 0, 0), 1, 1);
        fmpq_set_si(fmpq_mat_entry(in.Y, 1, 1), 1, 1);
        fails += verify_all_vs_flint("I_2 tie M=1 (1024b)", &in, &opts, 1);
        theta_input_clear(&in);
    }

    /* 8. Cascading-zero s=4 Omega_2 (all 256 chars, B=128) via auto Alg A.5 M=1 fallback */
    {
        theta_input_t in;
        theta_input_init(&in, 4, 0, 128);
        for (slong i = 0; i < 4; i++) fmpq_set_si(fmpq_mat_entry(in.Y, i, i), 1, 1);
        fmpq_set_si(fmpq_mat_entry(in.X, 0, 1), 1, 2);
        fmpq_set_si(fmpq_mat_entry(in.X, 1, 0), 1, 2);
        fmpq_set_si(fmpq_mat_entry(in.X, 2, 3), 1, 4);
        fmpq_set_si(fmpq_mat_entry(in.X, 3, 2), 1, 4);
        fails += verify_all_vs_flint("Omega_2 s=4 M=1 (256c)", &in, &opts, 1);
        theta_input_clear(&in);
    }

    /* 9. Forced Alg A.5 M=1 on shifted F_3 (all 64 chars, B=128) */
    {
        theta_input_t in;
        fill_family_F(&in, 3, 1, 128);
        theta_opts_t opts_a5 = opts;
        opts_a5.mode = THETA_MODE_AUX_SHIFT;
        fails += verify_all_vs_flint("F_3 shifted Alg A.5 M=1", &in, &opts_a5, 1);
        theta_input_clear(&in);
    }

    flint_cleanup();
    if (fails == 0) {
        printf("=== ALL %s PASSED (100%% 1-to-1 acb_overlaps across ALL 4^s chars!) ===\n", "test_all_chars");
    } else {
        printf("=== FAILED %d cases ===\n", fails);
    }
    return fails ? 1 : 0;
}
