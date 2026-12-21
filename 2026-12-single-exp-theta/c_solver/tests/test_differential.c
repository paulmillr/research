#include "theta_solver.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <flint/arf.h>

static void make_random_fs_instance(
    theta_input_t *in,
    slong s,
    int has_shift,
    slong B,
    theta_rng_t *rng)
{
    theta_input_init(in, s, has_shift, B);

    /* Build well-conditioned SPD Y = diag(y_i) + small symmetric perturbation */
    for (slong i = 0; i < s; i++) {
        slong d_num = 10 + (slong)(theta_rng_u32(rng) % 16) + 2 * i;
        fmpq_set_si(fmpq_mat_entry(in->Y, i, i), d_num, 8);
        slong x_num = (slong)(theta_rng_u32(rng) % 9) - 4;
        fmpq_set_si(fmpq_mat_entry(in->X, i, i), x_num, 10);
        for (slong j = i + 1; j < s; j++) {
            /* Nonzero off-diagonals so generic tie-free direct cases have positive VR gap */
            slong y_off = (slong)(theta_rng_u32(rng) % 4) - 2;
            if (y_off >= 0) y_off += 1;
            fmpq_set_si(fmpq_mat_entry(in->Y, i, j), y_off, 12 + 2 * (j - i));
            fmpq_set_si(fmpq_mat_entry(in->Y, j, i), y_off, 12 + 2 * (j - i));
            slong x_off = (slong)(theta_rng_u32(rng) % 9) - 4;
            fmpq_set_si(fmpq_mat_entry(in->X, i, j), x_off, 10);
            fmpq_set_si(fmpq_mat_entry(in->X, j, i), x_off, 10);
        }
        if (has_shift) {
            slong u_num = (slong)(theta_rng_u32(rng) % 19) - 9;
            slong w_num = (slong)(theta_rng_u32(rng) % 19) - 9;
            fmpq_set_si(in->u + i, u_num, 10);
            fmpq_set_si(in->w + i, w_num, 10);
        }
    }
}

int main(void)
{
    printf("Phase 4: Differential Fuzzing vs FLINT 3.6.0 acb_theta_all\n");
    theta_rng_t rng;
    theta_rng_seed(&rng, 0xF00DBAAD12345678ULL);

    struct {
        slong s;
        int shifted;
        slong B;
        theta_mode_t mode;
        int count;
    } cases[] = {
        {2, 0,  64, THETA_MODE_ADAPTIVE_CERT,  3},
        {2, 1, 128, THETA_MODE_ADAPTIVE_CERT,  3},
        {3, 0, 128, THETA_MODE_ADAPTIVE_CERT,  2},
        {3, 1,  64, THETA_MODE_ADAPTIVE_CERT,  2},
        {3, 1, 512, THETA_MODE_DIRECT_TIEFREE, 1},
        {4, 0,  64, THETA_MODE_DIRECT_TIEFREE, 2},
        {4, 1, 128, THETA_MODE_DIRECT_TIEFREE, 2},
        {5, 0,  64, THETA_MODE_DIRECT_TIEFREE, 1},
    };
    const int n_cases = (int)(sizeof(cases) / sizeof(cases[0]));

    for (int ci = 0; ci < n_cases; ci++) {
        for (int k = 0; k < cases[ci].count; k++) {
            theta_input_t in;
            make_random_fs_instance(&in, cases[ci].s, cases[ci].shifted, cases[ci].B, &rng);

            theta_opts_t opts;
            theta_opts_default(&opts);
            opts.mode = cases[ci].mode;
            opts.seed = 0x1000ULL + (uint64_t)ci * 100ULL + (uint64_t)k;

            theta_output_t out;
            theta_output_init(&out, cases[ci].s);
            int rc = theta_solve(&out, &in, &opts);
            assert(rc == 0);

            const slong n_cosets = WORD(1) << cases[ci].s;
            acb_ptr fl = _acb_vec_init(n_cosets);
            assert(theta_flint_eval_modified(fl, NULL, &in, cases[ci].B + 64) == 0);

            double max_diff = 0.0;
            acb_t diff; arb_t ad;
            acb_init(diff); arb_init(ad);
            for (slong a = 0; a < n_cosets; a++) {
                assert(acb_overlaps(out.theta_tilde + a, fl + a));
                acb_sub(diff, out.theta_tilde + a, fl + a, cases[ci].B + 32);
                acb_abs(ad, diff, cases[ci].B + 32);
                double v = arf_get_d(arb_midref(ad), ARF_RND_UP);
                if (v > max_diff) max_diff = v;
            }
            acb_clear(diff); arb_clear(ad);
            _acb_vec_clear(fl, n_cosets);

            double target = ldexp(1.0, -(int)cases[ci].B);
            assert(max_diff < target);
            assert(out.diag.max_out_rad_tilde < target);

            printf("  [fuzz] s=%ld %-9s B=%3ld mode=%d #%d: M=%2ld rad=%.2e diff=%.2e t=%6.1fms [PASS]\n",
                   cases[ci].s, cases[ci].shifted ? "shifted" : "unshifted",
                   cases[ci].B, out.diag.mode_used, k + 1,
                   out.diag.M_nodes, out.diag.max_out_rad_tilde, max_diff, out.diag.time_total_ms);
            fflush(stdout);

            theta_output_clear(&out);
            theta_input_clear(&in);
        }
    }

    flint_cleanup();
    printf("Phase 4 Differential Fuzzing PASSED!\n");
    return 0;
}
