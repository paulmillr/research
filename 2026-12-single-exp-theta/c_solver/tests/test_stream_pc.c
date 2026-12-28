#include "theta_solver.h"
#include "../src/stage1_parseval.h"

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

static void check_stream_pc_case(
    const char *label,
    const theta_input_t *in,
    int compare_a2,
    int check_flint)
{
    const slong s = in->s;
    const slong n_cosets = WORD(1) << s;

    theta_opts_t opts_pc;
    theta_opts_default(&opts_pc);
    opts_pc.mode = THETA_MODE_STREAM_PC;

    theta_output_t out_pc;
    theta_output_init(&out_pc, s);
    assert(theta_solve(&out_pc, in, &opts_pc) == 0);

    double target = ldexp(1.0, -(int)in->B);
    assert(out_pc.diag.max_out_rad_g < target);
    assert(out_pc.diag.max_out_rad_tilde < target);
    assert(out_pc.diag.max_bh_ratio < 1.0); /* Strict < 1 Poisson-Cauchy zero-free cert! */

    double ram_ratio = -1.0;
    double t_a2 = -1.0;
    if (compare_a2) {
        theta_opts_t opts_a2;
        theta_opts_default(&opts_a2);
        opts_a2.mode = (out_pc.diag.M_nodes == 1) ? THETA_MODE_CIRCLE_FFT_DIRECT : THETA_MODE_CIRCLE_FFT;
        theta_output_t out_a2;
        theta_output_init(&out_a2, s);
        assert(theta_solve(&out_a2, in, &opts_a2) == 0);
        for (slong a = 0; a < n_cosets; a++)
            assert(acb_overlaps(out_pc.theta_tilde + a, out_a2.theta_tilde + a));
        ram_ratio = (double)out_a2.diag.stage1_buf_bytes / (double)out_pc.diag.stage1_buf_bytes;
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
            assert(acb_overlaps(out_pc.theta_tilde + a, fl + a));
            acb_sub(d, out_pc.theta_tilde + a, fl + a, in->B + 32);
            acb_abs(ad, d, in->B + 32);
            double v = arf_get_d(arb_midref(ad), ARF_RND_UP);
            if (v > err_fl) err_fl = v;
        }
        acb_clear(d); arb_clear(ad);
        _acb_vec_clear(fl, n_cosets);
        assert(err_fl < target);
    }

    printf("  [streamPC] %-25s s=%ld B=%3ld M=%2ld s1_buf=%6.2fKB",
           label, s, in->B, out_pc.diag.M_nodes,
           (double)out_pc.diag.stage1_buf_bytes / 1024.0);
    if (ram_ratio > 0.0)
        printf(" (%.0fx RAM vs A2)", ram_ratio);
    printf(" pc=%.2f t=%.1fms", out_pc.diag.max_bh_ratio, out_pc.diag.time_total_ms);
    if (t_a2 > 0.0)
        printf(" (A2=%.1fms)", t_a2);
    if (check_flint)
        printf(" | flint=%.2e [0%%-ERR PASS]\n", err_fl);
    else
        printf(" | rad=%.2e [0%%-ERR CERT]\n", out_pc.diag.max_out_rad_tilde);
    fflush(stdout);

    theta_output_clear(&out_pc);
}

/* For |G(center)| = 1, a unit first mode alone fits the inner budget
 * at alpha = 4/5 and exceeds the full-radius budget. */
static void check_sampling_radius(void)
{
    assert(s1_parseval_variation(1, 0, 8, 1, 1, 1) < 0.9375);
    assert(s1_parseval_variation(1, 1, 8, 1, 1, 1) >= 1);
    assert(s1_parseval_variation(0.25, 0, 8, 0, 0, 0) < 0.9375);
    assert(s1_parseval_variation(0.25, 1, 8, 0, 0, 0) >= sqrt(7.0) / 2);
    assert(s1_parseval_variation(0.25, 1, 8, 1, 0, 0) >= sqrt(6.0) / 2);

    arb_t one, rho, sample, delta, inner, outer, reference;
    arb_init(one); arb_init(rho); arb_init(sample); arb_init(delta);
    arb_init(inner); arb_init(outer); arb_init(reference);
    arb_one(one); arb_set_ui(rho, 7); arb_set_ui(sample, 10); arb_set_ui(delta, 20);
    s1_parseval_tail(inner, one, 0, rho, sample, delta, 8, 128);
    s1_parseval_tail(outer, one, 1, rho, sample, delta, 8, 128);
    /* p=q=1/2 gives 1/128 + 1/255. */
    arb_set_ui(reference, 383);
    arb_div_ui(reference, reference, 128 * 255, 128);
    assert(arb_lt(inner, outer) && arb_overlaps(outer, reference));
    arb_mul_2exp_si(reference, one, -2);
    s1_parseval_variation_arb(inner, reference, 0, 8, 0, 128);
    s1_parseval_variation_arb(outer, reference, 1, 8, 0, 128);
    assert(arb_lt(inner, outer) && arb_gt(outer, one));
    arb_clear(one); arb_clear(rho); arb_clear(sample); arb_clear(delta);
    arb_clear(inner); arb_clear(outer); arb_clear(reference);
}

int main(void)
{
    check_sampling_radius();
    printf("Streaming O(1)-Array Discrete Poisson-Cauchy Zero-Error Las Vegas Tests\n");

    /* 1. I_2 pure tie (64b) — full M=40 zero-error streaming Las Vegas */
    {
        theta_input_t in;
        theta_input_init(&in, 2, 0, 64);
        fmpq_set_si(fmpq_mat_entry(in.Y, 0, 0), 1, 1);
        fmpq_set_si(fmpq_mat_entry(in.Y, 1, 1), 1, 1);
        check_stream_pc_case("I_2 pure tie (64b)", &in, 1, 1);
        theta_input_clear(&in);
    }

    /* 2. F_3 unshifted & shifted (128b) */
    {
        theta_input_t in;
        make_dense_fs(&in, 3, 0, 128);
        check_stream_pc_case("F_3 unshifted (128b)", &in, 1, 1);
        theta_input_clear(&in);

        make_dense_fs(&in, 3, 1, 128);
        check_stream_pc_case("F_3 shifted (128b)", &in, 0, 1);
        theta_input_clear(&in);
    }

    /* 3. Odd-Characteristic Killer z = (1/2, 0, 0) on I_3 (64b) */
    {
        theta_input_t in;
        theta_input_init(&in, 3, 1, 64);
        for (slong i = 0; i < 3; i++)
            fmpq_set_si(fmpq_mat_entry(in.Y, i, i), 1, 1);
        fmpq_set_si(in.u + 0, 1, 2);
        check_stream_pc_case("Odd-Char Killer (64b)", &in, 0, 1);
        theta_input_clear(&in);
    }

    /* 4. s=4 Omega_2 cascading-zero (64b) */
    {
        theta_input_t in;
        theta_input_init(&in, 4, 0, 64);
        for (slong i = 0; i < 4; i++)
            fmpq_set_si(fmpq_mat_entry(in.Y, i, i), 1, 1);
        fmpq_set_si(fmpq_mat_entry(in.X, 0, 1), 1, 2);
        fmpq_set_si(fmpq_mat_entry(in.X, 1, 0), 1, 2);
        fmpq_set_si(fmpq_mat_entry(in.X, 2, 3), 1, 4);
        fmpq_set_si(fmpq_mat_entry(in.X, 3, 2), 1, 4);
        check_stream_pc_case("s=4 Omega_2 zero (64b)", &in, 0, 1);
        theta_input_clear(&in);
    }

    /* 5. High-rank zero-error RAM compression: F_5, F_6 (vs A2 + FLINT), F_7 */
    for (slong s = 5; s <= 7; s++) {
        theta_input_t in;
        make_dense_fs(&in, s, 0, 64);
        char lbl[48];
        snprintf(lbl, sizeof(lbl), "F_%ld unshifted (64b)", s);
        check_stream_pc_case(lbl, &in, (s <= 6), (s <= 6));
        theta_input_clear(&in);
    }

    flint_cleanup();
    printf("Streaming O(1)-Array Poisson-Cauchy Zero-Error LV PASSED!\n");
    return 0;
}
