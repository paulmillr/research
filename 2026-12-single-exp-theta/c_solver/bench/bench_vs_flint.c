#define _POSIX_C_SOURCE 200809L
#include "theta_solver.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/resource.h>
#include <time.h>
#include <flint/arf.h>

#define BENCH_CHECK(cond)                                                       \
    do {                                                                        \
        if (!(cond)) {                                                          \
            fprintf(stderr, "BENCH_CHECK failed at %s:%d: %s\n",                \
                    __FILE__, __LINE__, #cond);                                 \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

static double wall_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static double peak_rss_mb(void)
{
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return (double)ru.ru_maxrss / 1024.0;
}

static void make_bench_instance(theta_input_t *in, slong s, int shifted, slong B)
{
    theta_input_init(in, s, shifted, B);
    for (slong i = 0; i < s; i++) {
        /* Well-separated diagonal + dense tie-free symmetric off-diagonals inside F_s */
        fmpq_set_si(fmpq_mat_entry(in->Y, i, i), 10 + 3 * i, 8);
        fmpq_set_si(fmpq_mat_entry(in->X, i, i), (i & 1) ? 1 : -1, 7);
        for (slong j = i + 1; j < s; j++) {
            slong num = ((i + 2 * j) % 2 == 0) ? 1 : -1;
            slong den = 6 + 3 * (j - i) + i;
            fmpq_set_si(fmpq_mat_entry(in->Y, i, j), num, den);
            fmpq_set_si(fmpq_mat_entry(in->Y, j, i), num, den);
            slong xnum = ((i + j) % 3) - 1;
            if (xnum == 0) xnum = 1;
            fmpq_set_si(fmpq_mat_entry(in->X, i, j), xnum, 5 + (j - i));
            fmpq_set_si(fmpq_mat_entry(in->X, j, i), xnum, 5 + (j - i));
        }
        if (shifted) {
            fmpq_set_si(in->u + i, (i % 3) - 1, 7);
            fmpq_set_si(in->w + i, (i % 5) - 2, 11);
        }
    }
}

int main(void)
{
    printf("================================================================================\n");
    printf("Phase 6: Head-to-Head Benchmark — Single-Exp C/FLINT Solver vs FLINT 3.6.0 acb_theta\n");
    printf("================================================================================\n\n");

    /* Sweep 1: Fixed B = 64, growing dimension s = 2..7 (unshifted, Direct Tie-Free + Alg A.4) */
    printf("--- Sweep 1: Growing Dimension (B = 64 bits, unshifted F_s) ---\n");
    printf("  %2s | %12s | %12s | %12s | %8s | %s\n",
           "s", "FLINT (ms)", "Direct (ms)", "AlgA4 (ms)", "Speedup", "Overlap");
    printf("  ---+--------------+--------------+--------------+----------+---------\n");

    for (slong s = 2; s <= 7; s++) {
        theta_input_t in;
        make_bench_instance(&in, s, 0, 64);
        const slong n_cosets = WORD(1) << s;

        /* Benchmark Direct Tie-Free (Theorem 4.3(2)) first */
        theta_opts_t opts_dir;
        theta_opts_default(&opts_dir);
        opts_dir.mode = THETA_MODE_DIRECT_TIEFREE;
        theta_output_t out_dir;
        theta_output_init(&out_dir, s);
        int rcd = theta_solve(&out_dir, &in, &opts_dir);
        BENCH_CHECK(rcd == 0);
        double t_dir = out_dir.diag.time_total_ms;

        /* Benchmark FLINT acb_theta_all (s <= 6 by default; set RUN_FLINT_S7=1 for s = 7) */
        double t_flint = -1.0;
        acb_ptr fl = NULL;
        if (s <= 6 || getenv("RUN_FLINT_S7")) {
            fl = _acb_vec_init(n_cosets);
            double t0 = wall_ms();
            int rcf = theta_flint_eval_modified(fl, NULL, &in, 64 + 32);
            t_flint = wall_ms() - t0;
            BENCH_CHECK(rcf == 0);

            int ov = 1;
            for (slong a = 0; a < n_cosets; a++)
                if (!acb_overlaps(out_dir.theta_tilde + a, fl + a)) ov = 0;
            BENCH_CHECK(ov);
        }

        /* Benchmark full Alg A.4 Las Vegas up to s = 5 */
        double t_a4 = -1.0;
        if (s <= 5) {
            theta_opts_t opts_a4;
            theta_opts_default(&opts_a4);
            opts_a4.mode = THETA_MODE_ADAPTIVE_CERT;
            theta_output_t out_a4;
            theta_output_init(&out_a4, s);
            BENCH_CHECK(theta_solve(&out_a4, &in, &opts_a4) == 0);
            t_a4 = out_a4.diag.time_total_ms;
            if (fl) {
                for (slong a = 0; a < n_cosets; a++)
                    BENCH_CHECK(acb_overlaps(out_a4.theta_tilde + a, fl + a));
            }
            theta_output_clear(&out_a4);
        }

        double sp_dir = (t_dir > 0.0) ? (t_flint / t_dir) : 0.0;
        if (t_flint > 0.0 && t_a4 > 0.0)
            printf("  %2ld | %12.2f | %12.2f | %12.2f | %7.2fx | PASS (m=%d)\n",
                   s, t_flint, t_dir, t_a4, sp_dir, out_dir.diag.mode_used);
        else if (t_flint > 0.0)
            printf("  %2ld | %12.2f | %12.2f | %12s | %7.2fx | PASS (m=%d)\n",
                   s, t_flint, t_dir, "(skipped)", sp_dir, out_dir.diag.mode_used);
        else
            printf("  %2ld | %12s | %12.2f | %12s | %8s | CERT (m=%d, s2=%.1fms)\n",
                   s, "(skipped)", t_dir, "(skipped)", "-", out_dir.diag.mode_used,
                   out_dir.diag.time_stage2_ms);
        fflush(stdout);

        theta_output_clear(&out_dir);
        if (fl) _acb_vec_clear(fl, n_cosets);
        theta_input_clear(&in);
    }

    /* Sweep 2: Fixed s = 3, growing precision B = 64, 256, 1024, 2048 */
    printf("\n--- Sweep 2: Growing Precision (s = 3, unshifted F_3) ---\n");
    printf("  %5s | %12s | %12s | %12s | %10s | %s\n",
           "B", "FLINT (ms)", "Direct (ms)", "AlgA4 (ms)", "AlgA4 S2", "Overlap");
    printf("  ------+--------------+--------------+--------------+------------+---------\n");

    slong B_list[] = {64, 256, 1024, 2048};
    for (int bi = 0; bi < 4; bi++) {
        slong B = B_list[bi];
        theta_input_t in;
        make_bench_instance(&in, 3, 0, B);

        acb_ptr fl = _acb_vec_init(8);
        double t0 = wall_ms();
        BENCH_CHECK(theta_flint_eval_modified(fl, NULL, &in, B + 32) == 0);
        double t_flint = wall_ms() - t0;

        theta_opts_t opts_dir;
        theta_opts_default(&opts_dir);
        opts_dir.mode = THETA_MODE_DIRECT_TIEFREE;
        theta_output_t out_dir;
        theta_output_init(&out_dir, 3);
        BENCH_CHECK(theta_solve(&out_dir, &in, &opts_dir) == 0);
        for (slong a = 0; a < 8; a++)
            BENCH_CHECK(acb_overlaps(out_dir.theta_tilde + a, fl + a));

        double t_a4 = -1.0, t_a4_s2 = -1.0;
        if (B <= 1024) {
            theta_opts_t opts_a4;
            theta_opts_default(&opts_a4);
            opts_a4.mode = THETA_MODE_ADAPTIVE_CERT;
            theta_output_t out_a4;
            theta_output_init(&out_a4, 3);
            BENCH_CHECK(theta_solve(&out_a4, &in, &opts_a4) == 0);
            t_a4 = out_a4.diag.time_total_ms;
            t_a4_s2 = out_a4.diag.time_stage2_ms;
            for (slong a = 0; a < 8; a++)
                BENCH_CHECK(acb_overlaps(out_a4.theta_tilde + a, fl + a));
            theta_output_clear(&out_a4);
        }

        if (t_a4 > 0.0)
            printf("  %5ld | %12.2f | %12.2f | %12.2f | %8.2fms | PASS\n",
                   B, t_flint, out_dir.diag.time_total_ms, t_a4, t_a4_s2);
        else
            printf("  %5ld | %12.2f | %12.2f | %12s | %10s | PASS\n",
                   B, t_flint, out_dir.diag.time_total_ms, "(skipped)", "-");
        fflush(stdout);

        theta_output_clear(&out_dir);
        _acb_vec_clear(fl, 8);
        theta_input_clear(&in);
    }

    /* Sweep 3: Extreme Skewness K_Y invariance (s = 3, B = 64) */
    printf("\n--- Sweep 3: Extreme Skewness Invariance (s = 3, B = 64, diag(1, 10^k, 10^{2k})) ---\n");
    printf("  %8s | %12s | %6s | %6s | %10s | %s\n",
           "10^(2k)", "AlgA4 (ms)", "M", "J_hi", "max_rad", "Certified");
    printf("  ---------+--------------+--------+--------+------------+-----------\n");

    ulong ks[] = {2, 10, 20};
    for (int ki = 0; ki < 3; ki++) {
        theta_input_t in;
        theta_input_init(&in, 3, 0, 64);
        fmpz_t ek, e2k;
        fmpz_init(ek); fmpz_init(e2k);
        fmpz_ui_pow_ui(ek, 10, ks[ki]);
        fmpz_ui_pow_ui(e2k, 10, 2 * ks[ki]);
        fmpq_set_si(fmpq_mat_entry(in.Y, 0, 0), 1, 1);
        fmpq_set_fmpz(fmpq_mat_entry(in.Y, 1, 1), ek);
        fmpq_set_fmpz(fmpq_mat_entry(in.Y, 2, 2), e2k);
        fmpz_clear(ek); fmpz_clear(e2k);

        theta_opts_t opts;
        theta_opts_default(&opts);
        theta_output_t out;
        theta_output_init(&out, 3);
        BENCH_CHECK(theta_solve(&out, &in, &opts) == 0);
        printf("  10^%-5lu | %12.2f | %6ld | %6ld | %10.2e | PASS\n",
               2 * ks[ki], out.diag.time_total_ms, out.diag.M_nodes,
               out.diag.max_J_hi, out.diag.max_out_rad_g);
        fflush(stdout);

        theta_output_clear(&out);
        theta_input_clear(&in);
    }

    /* Sweep 4: Ultra-High Precision Multi-Core Stage 2 (B = 10,000 / 100,000 / optional 1,000,000) */
    printf("\n--- Sweep 4: Ultra-High Precision Multi-Core Stage 2 (B = 10k / 100k / 1M bits) ---\n");
    printf("  %2s | %9s | %12s | %12s | %10s | %14s | %s\n",
           "s", "B (bits)", "FLINT (ms)", "Ours (ms)", "Stage2 ms", "max_rad(tilde)", "Status");
    printf("  ---+-----------+--------------+--------------+------------+----------------+---------\n");

    struct { slong s; slong B; int check_flint; } ultra_cases[] = {
        {3,   10000, 1},
        {3,  100000, 1},
        {6,   10000, 1},
        {6,  100000, 0},
        {3, 1000000, 0}
    };
    int n_ultra = getenv("RUN_1M_BIT") ? 5 : 4;
    for (int ui = 0; ui < n_ultra; ui++) {
        slong s_u = ultra_cases[ui].s;
        slong B_u = ultra_cases[ui].B;
        const slong n_c = WORD(1) << s_u;
        theta_input_t in;
        make_bench_instance(&in, s_u, 0, B_u);

        theta_opts_t opts_u;
        theta_opts_default(&opts_u);
        opts_u.mode = THETA_MODE_STREAM_PC;
        opts_u.num_threads = 8;
        theta_output_t out_u;
        theta_output_init(&out_u, s_u);
        BENCH_CHECK(theta_solve(&out_u, &in, &opts_u) == 0);

        double t_fl = -1.0;
        if (ultra_cases[ui].check_flint) {
            acb_ptr fl = _acb_vec_init(n_c);
            double t0 = wall_ms();
            BENCH_CHECK(theta_flint_eval_modified(fl, NULL, &in, B_u + 64) == 0);
            t_fl = wall_ms() - t0;
            for (slong a = 0; a < n_c; a++)
                BENCH_CHECK(acb_overlaps(out_u.theta_tilde + a, fl + a));
            _acb_vec_clear(fl, n_c);
        }

        if (t_fl > 0.0)
            printf("  %2ld | %9ld | %12.1f | %12.1f | %8.1fms | 2^%-12.1f | PASS (%.2fx)\n",
                   s_u, B_u, t_fl, out_u.diag.time_total_ms, out_u.diag.time_stage2_ms,
                   out_u.diag.max_out_log2_rad_tilde,
                   (out_u.diag.time_total_ms > 0.0) ? (t_fl / out_u.diag.time_total_ms) : 0.0);
        else
            printf("  %2ld | %9ld | %12s | %12.1f | %8.1fms | 2^%-12.1f | CERT\n",
                   s_u, B_u, "(skipped)", out_u.diag.time_total_ms, out_u.diag.time_stage2_ms,
                   out_u.diag.max_out_log2_rad_tilde);
        fflush(stdout);

        theta_output_clear(&out_u);
        theta_input_clear(&in);
    }

    printf("\nPeak RSS: %.1f MB\n", peak_rss_mb());
    flint_cleanup();
    return 0;
}
