#include "theta_solver.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <flint/arf.h>
#include <flint/fmpq_vec.h>

static void make_dense_fs(theta_input_t *in, slong s, int shifted, slong B)
{
    theta_input_init(in, s, shifted, B);
    for (slong i = 0; i < s; i++) {
        fmpq_set_si(fmpq_mat_entry(in->Y, i, i), 10 + 3 * i, 8);
        fmpq_set_si(fmpq_mat_entry(in->X, i, i), (i & 1) ? 1 : -1, 7);
        for (slong j = i + 1; j < s; j++) {
            slong num = ((i + j) % 2 == 0) ? 1 : -1;
            slong den = 6 + 3 * (j - i) + i;
            fmpq_set_si(fmpq_mat_entry(in->Y, i, j), num, den);
            fmpq_set_si(fmpq_mat_entry(in->Y, j, i), num, den);
            fmpq_set_si(fmpq_mat_entry(in->X, i, j), 1, 5 + (j - i));
            fmpq_set_si(fmpq_mat_entry(in->X, j, i), 1, 5 + (j - i));
        }
        if (shifted) {
            fmpq_set_si(in->u + i, (i % 3) - 1, 7);
            fmpq_set_si(in->w + i, (i % 5) - 2, 11);
        }
    }
}

static void check_shared_arc_case(
    const char *label,
    const theta_input_t *in,
    int compare_a2,
    int check_flint)
{
    const slong s = in->s;
    const slong n_cosets = WORD(1) << s;

    theta_opts_t opts_a3;
    theta_opts_default(&opts_a3);
    opts_a3.mode = THETA_MODE_SHARED_ARC;

    theta_output_t out_a3;
    theta_output_init(&out_a3, s);
    assert(theta_solve(&out_a3, in, &opts_a3) == 0);

    double target = ldexp(1.0, -(int)in->B);
    assert(out_a3.diag.max_out_rad_g < target);
    assert(out_a3.diag.max_out_rad_tilde < target);

    double ram_ratio = -1.0;
    double t_a2 = -1.0;
    if (compare_a2) {
        theta_opts_t opts_a2;
        theta_opts_default(&opts_a2);
        opts_a2.mode = (out_a3.diag.M_nodes == 1) ? THETA_MODE_CIRCLE_FFT_DIRECT : THETA_MODE_CIRCLE_FFT;
        theta_output_t out_a2;
        theta_output_init(&out_a2, s);
        assert(theta_solve(&out_a2, in, &opts_a2) == 0);
        for (slong a = 0; a < n_cosets; a++)
            assert(acb_overlaps(out_a3.theta_tilde + a, out_a2.theta_tilde + a));
        ram_ratio = (double)out_a2.diag.stage1_buf_bytes / (double)out_a3.diag.stage1_buf_bytes;
        t_a2 = out_a2.diag.time_total_ms;
        theta_output_clear(&out_a2);
    }

    double err_fl = -1.0;
    if (check_flint) {
        acb_ptr fl = _acb_vec_init(n_cosets);
        assert(theta_flint_eval_modified(fl, NULL, in, in->B + 64) == 0);
        acb_t d; arb_t ad;
        acb_init(d); arb_init(ad);
        err_fl = 0.0;
        for (slong a = 0; a < n_cosets; a++) {
            assert(acb_overlaps(out_a3.theta_tilde + a, fl + a));
            acb_sub(d, out_a3.theta_tilde + a, fl + a, in->B + 32);
            acb_abs(ad, d, in->B + 32);
            double v = arf_get_d(arb_midref(ad), ARF_RND_UP);
            if (v > err_fl) err_fl = v;
        }
        acb_clear(d); arb_clear(ad);
        _acb_vec_clear(fl, n_cosets);
        assert(err_fl < target);
    }

    printf("  [algA3] %-26s s=%ld B=%3ld M=%2ld s1_buf=%6.2fKB",
           label, s, in->B, out_a3.diag.M_nodes,
           (double)out_a3.diag.stage1_buf_bytes / 1024.0);
    if (ram_ratio > 0.0)
        printf(" (%.0fx RAM vs A2)", ram_ratio);
    printf(" t=%.1fms", out_a3.diag.time_total_ms);
    if (t_a2 > 0.0)
        printf(" (A2=%.1fms)", t_a2);
    if (check_flint)
        printf(" | flint=%.2e [PASS]\n", err_fl);
    else
        printf(" | rad=%.2e [CERT]\n", out_a3.diag.max_out_rad_tilde);
    fflush(stdout);

    theta_output_clear(&out_a3);
}

int main(void)
{
    printf("Phase 5: Algorithm A.3 Shared-Arc d=1 RAM-Compression Tests\n");

    /* 1. I_2 pure tie (64b) — exercises M-node Chebyshev + Alg A.3 Stage 1 */
    {
        theta_input_t in;
        theta_input_init(&in, 2, 0, 64);
        fmpq_set_si(fmpq_mat_entry(in.Y, 0, 0), 1, 1);
        fmpq_set_si(fmpq_mat_entry(in.Y, 1, 1), 1, 1);
        check_shared_arc_case("I_2 pure tie (64b)", &in, 1, 1);
        theta_input_clear(&in);
    }

    /* 2. F_3 generic unshifted (128b) & shifted (128b) */
    {
        theta_input_t in;
        make_dense_fs(&in, 3, 0, 128);
        check_shared_arc_case("F_3 unshifted (128b)", &in, 1, 1);
        theta_input_clear(&in);

        make_dense_fs(&in, 3, 1, 128);
        check_shared_arc_case("F_3 shifted (128b)", &in, 1, 1);
        theta_input_clear(&in);
    }

    /* 3. F_4 shifted (64b) & s=4 Omega_2 cascading-zero (64b) */
    {
        theta_input_t in;
        make_dense_fs(&in, 4, 1, 64);
        check_shared_arc_case("F_4 shifted (64b)", &in, 0, 1);
        theta_input_clear(&in);

        theta_input_init(&in, 4, 0, 64);
        for (slong i = 0; i < 4; i++)
            fmpq_set_si(fmpq_mat_entry(in.Y, i, i), 1, 1);
        fmpq_set_si(fmpq_mat_entry(in.X, 0, 1), 1, 2);
        fmpq_set_si(fmpq_mat_entry(in.X, 1, 0), 1, 2);
        fmpq_set_si(fmpq_mat_entry(in.X, 2, 3), 1, 4);
        fmpq_set_si(fmpq_mat_entry(in.X, 3, 2), 1, 4);
        check_shared_arc_case("s=4 Omega_2 zero (64b)", &in, 0, 1);
        theta_input_clear(&in);
    }

    /* 4. High-rank RAM compression: s=5, s=6 (vs A2 + FLINT), s=7..8 */
    for (slong s = 5; s <= 8; s++) {
        theta_input_t in;
        make_dense_fs(&in, s, 0, 64);
        char lbl[48];
        snprintf(lbl, sizeof(lbl), "F_%ld unshifted (64b)", s);
        check_shared_arc_case(lbl, &in, (s <= 6), (s <= 6));
        theta_input_clear(&in);
    }

    flint_cleanup();
    printf("Phase 5 Shared-Arc d=1 PASSED!\n");
    return 0;
}
