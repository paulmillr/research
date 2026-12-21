#include "theta_solver.h"

#include <stdio.h>

/* Minimal standalone example of libthetasolver:
 * Evaluates a rank-3 complex Riemann theta function (both 2^s cosets and all 4^s
 * characteristics) to certified 128-bit precision (< 2^{-128}). */
int main(void)
{
    printf("libthetasolver v%s example\n", theta_solver_version());

    const slong s = 3;
    const slong B = 128;
    theta_input_t in;
    theta_input_init(&in, s, 0, B);

    for (slong i = 0; i < s; i++) {
        fmpq_set_si(fmpq_mat_entry(in.Y, i, i), 10 + 3 * i, 8);
        fmpq_set_si(fmpq_mat_entry(in.X, i, i), (i & 1) ? 1 : -1, 7);
        for (slong j = i + 1; j < s; j++) {
            slong ynum = ((i + j) % 2 == 0) ? 1 : -1;
            fmpq_set_si(fmpq_mat_entry(in.Y, i, j), ynum, 5 + 2 * (j - i) + i);
            fmpq_set_si(fmpq_mat_entry(in.Y, j, i), ynum, 5 + 2 * (j - i) + i);
            fmpq_set_si(fmpq_mat_entry(in.X, i, j), 1, 5 + (j - i));
            fmpq_set_si(fmpq_mat_entry(in.X, j, i), 1, 5 + (j - i));
        }
    }

    theta_opts_t opts;
    theta_opts_default(&opts);
    opts.mode = THETA_MODE_DIRECT_TIEFREE;

    /* 1. Evaluate all 2^s = 8 cosets (a, 0) */
    theta_output_t out;
    theta_output_init(&out, s);
    if (theta_solve(&out, &in, &opts) != 0) {
        fprintf(stderr, "theta_solve failed\n");
        return 1;
    }
    printf("2^3 cosets certified in %.1f ms (max_rad = 2^%.1f):\n",
           out.diag.time_total_ms, out.diag.max_out_log2_rad_tilde);
    printf("  theta[0,0] = ");
    acb_printn(out.theta_tilde + 0, 30, 0);
    printf("\n");

    /* 2. Evaluate all 4^s = 64 characteristics (a, b) */
    theta_all_output_t all_out;
    theta_all_output_init(&all_out, s);
    if (theta_solve_all_chars(&all_out, &in, &opts) != 0) {
        fprintf(stderr, "theta_solve_all_chars failed\n");
        return 2;
    }
    printf("4^3=64 chars certified in %.1f ms (max_rad = 2^%.1f):\n",
           all_out.diag.time_total_ms, all_out.diag.max_out_log2_rad_tilde);
    printf("  theta[0,1] = ");
    acb_printn(all_out.theta_tilde_all + 1, 30, 0);
    printf("\n");

    theta_all_output_clear(&all_out);
    theta_output_clear(&out);
    theta_input_clear(&in);
    flint_cleanup();
    return 0;
}
