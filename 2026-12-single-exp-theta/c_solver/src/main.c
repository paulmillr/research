#define _POSIX_C_SOURCE 200809L
#include "theta_solver.h"

#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#if defined(__GLIBC__)
#include <malloc.h>
#endif

static int parse_slong_range(const char *arg, slong lo, slong hi, slong *out)
{
    if (!arg || !*arg) return -1;
    errno = 0;
    char *end = NULL;
    long long v = strtoll(arg, &end, 10);
    if (errno == ERANGE || end == arg || *end != '\0') return -1;
    if (v < (long long)lo || v > (long long)hi) return -1;
    *out = (slong)v;
    return 0;
}

static int parse_u64_arg(const char *arg, uint64_t *out)
{
    if (!arg || !*arg || arg[0] == '-') return -1;
    errno = 0;
    char *end = NULL;
    unsigned long long v = strtoull(arg, &end, 0);
    if (errno == ERANGE || end == arg || *end != '\0') return -1;
    *out = (uint64_t)v;
    return 0;
}

static int write_text_file_atomic(const char *path, const char *data, size_t len)
{
    if (!path || !*path || !data) return -1;
    size_t plen = strlen(path);
    char *tmpl = (char *)malloc(plen + 16);
    if (!tmpl) return -1;
    snprintf(tmpl, plen + 16, "%s.tmp.XXXXXX", path);
    int fd = mkstemp(tmpl);
    if (fd < 0) {
        free(tmpl);
        return -2;
    }
    FILE *fp = fdopen(fd, "wb");
    if (!fp) {
        close(fd);
        unlink(tmpl);
        free(tmpl);
        return -3;
    }
    int err = 0;
    if (len > 0 && fwrite(data, 1, len, fp) != len) err = -4;
    if (err == 0 && fflush(fp) != 0) err = -5;
    if (err == 0 && fsync(fileno(fp)) != 0 && errno != EINVAL && errno != EROFS) err = -6;
    if (fclose(fp) != 0) err = -7;
    if (err == 0 && rename(tmpl, path) != 0) err = -8;
    if (err != 0) unlink(tmpl);
    free(tmpl);
    return err;
}

static double cli_now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static void print_usage(const char *prog)
{
    printf("Usage: %s [options]\n", prog);
    printf("  --s N                  Rank s >= 1 (default: 3)\n");
    printf("  --B BITS               Target absolute precision in bits (default: 128)\n");
    printf("  --direct               Try Theorem 4.3(2) unperturbed tie-free fast path first\n");
    printf("  --stream-pc            Hybrid Direct Stream-PC -> Alg A.5 (M=1) fallback (default)\n");
    printf("  --circle-fft           Use classic Alg. A.2 Circle-Cauchy-FFT Stage 1\n");
    printf("  --aux-shift            Force Algorithm A.5 (Thm 4.5) M=1 six-point auxiliary-shift solver\n");
    printf("  --chebyshev            Force Algorithm A.4 perturbed Chebyshev M=O(B) solver\n");
    printf("  --all-chars            Evaluate ALL 4^s characteristics (a,b) in {0,1}^{2s} via O~(4^s) FWHT\n");
    printf("  --mv13                 Force exact Gram-matrix MV13 ComputeVoronoi in Stage 0\n");
    printf("  --shifted              Include a non-trivial complex shift z = u + i*w\n");
    printf("  --threads N            OpenMP thread count (default: auto)\n");
    printf("  --seed U64             Deterministic seed (default: 0x5EED123456789ABC)\n");
    printf("  --checkpoint-dir DIR   Enable atomic Stage-2 disk checkpoint/resume in DIR\n");
    printf("  --emit-cert F          Emit proof-carrying JSON certificate to file F (verify via verify_cert.py)\n");
    printf("  --dump-balls F         Dump certified output balls losslessly to file F\n");
    printf("  --verify-flint-balls F Skip solver; evaluate FLINT acb_theta_all and verify against F\n");
    printf("  --check-flint          Compare certified output against FLINT acb_theta_all\n");
}

int main(int argc, char **argv)
{
    slong s = 3;
    slong B = 128;
    int shifted = 0;
    int all_chars = 0;
    int check_flint = 0;
    const char *emit_cert_path = NULL;
    const char *dump_balls_path = NULL;
    const char *verify_flint_balls_path = NULL;
    theta_opts_t opts;
    theta_opts_default(&opts);
    opts.mode = THETA_MODE_STREAM_PC; /* Default: Direct Stream-PC -> Alg A.5 M=1 fallback */

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--s") == 0 && i + 1 < argc) {
            if (parse_slong_range(argv[++i], 1, THETA_MAX_RANK, &s) != 0) {
                fprintf(stderr, "Invalid --s value (require integer in [1, %d])\n", THETA_MAX_RANK);
                return 1;
            }
        } else if (strcmp(argv[i], "--B") == 0 && i + 1 < argc) {
            if (parse_slong_range(argv[++i], 1, THETA_MAX_PREC_BITS, &B) != 0) {
                fprintf(stderr, "Invalid --B value (require integer in [1, %ld])\n", (long)THETA_MAX_PREC_BITS);
                return 1;
            }
        } else if (strcmp(argv[i], "--direct") == 0) {
            opts.mode = THETA_MODE_DIRECT_TIEFREE;
        } else if (strcmp(argv[i], "--stream-pc") == 0) {
            opts.mode = THETA_MODE_STREAM_PC;
        } else if (strcmp(argv[i], "--circle-fft") == 0) {
            opts.mode = THETA_MODE_CIRCLE_FFT;
        } else if (strcmp(argv[i], "--aux-shift") == 0) {
            opts.mode = THETA_MODE_AUX_SHIFT;
        } else if (strcmp(argv[i], "--chebyshev") == 0) {
            opts.mode = THETA_MODE_ADAPTIVE_CERT;
        } else if (strcmp(argv[i], "--all-chars") == 0) {
            all_chars = 1;
        } else if (strcmp(argv[i], "--mv13") == 0) {
            opts.voronoi_backend = VORONOI_MV13;
        } else if (strcmp(argv[i], "--shifted") == 0) {
            shifted = 1;
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            slong thr = 0;
            if (parse_slong_range(argv[++i], 0, THETA_MAX_THREADS, &thr) != 0) {
                fprintf(stderr, "Invalid --threads value (require integer in [0, %d])\n", THETA_MAX_THREADS);
                return 1;
            }
            opts.num_threads = (int)thr;
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            if (parse_u64_arg(argv[++i], &opts.seed) != 0) {
                fprintf(stderr, "Invalid --seed value (require unsigned 64-bit integer)\n");
                return 1;
            }
        } else if (strcmp(argv[i], "--checkpoint-dir") == 0 && i + 1 < argc) {
            opts.checkpoint_dir = argv[++i];
        } else if (strcmp(argv[i], "--emit-cert") == 0 && i + 1 < argc) {
            emit_cert_path = argv[++i];
        } else if (strcmp(argv[i], "--dump-balls") == 0 && i + 1 < argc) {
            dump_balls_path = argv[++i];
        } else if (strcmp(argv[i], "--verify-flint-balls") == 0 && i + 1 < argc) {
            verify_flint_balls_path = argv[++i];
        } else if (strcmp(argv[i], "--check-flint") == 0) {
            check_flint = 1;
        } else {
            print_usage(argv[0]);
            return 1;
        }
    }

    if (all_chars && s > THETA_MAX_ALL_CHARS_RANK) {
        fprintf(stderr, "Invalid --s %ld for --all-chars (max %d)\n", (long)s, THETA_MAX_ALL_CHARS_RANK);
        return 1;
    }
    if ((check_flint || verify_flint_balls_path != NULL) && s > THETA_MAX_ALL_CHARS_RANK) {
        fprintf(stderr, "Invalid --s %ld for FLINT acb_theta_all check (max %d)\n", (long)s, THETA_MAX_ALL_CHARS_RANK);
        return 1;
    }

    theta_input_t in;
    theta_input_init(&in, s, shifted, B);
    for (slong i = 0; i < s; i++) {
        fmpq_set_si(fmpq_mat_entry(in.Y, i, i), 10 + 3 * i, 8);
        fmpq_set_si(fmpq_mat_entry(in.X, i, i), (i & 1) ? 1 : -1, 7);
        for (slong j = i + 1; j < s; j++) {
            slong ynum = (j == i + 1) ? 1 : (((i + j) % 2 == 0) ? 1 : -1);
            fmpq_set_si(fmpq_mat_entry(in.Y, i, j), ynum, 5 + 2 * (j - i) + i);
            fmpq_set_si(fmpq_mat_entry(in.Y, j, i), ynum, 5 + 2 * (j - i) + i);
            fmpq_set_si(fmpq_mat_entry(in.X, i, j), 1, 5 + (j - i));
            fmpq_set_si(fmpq_mat_entry(in.X, j, i), 1, 5 + (j - i));
        }
        if (shifted) {
            fmpq_set_si(in.u + i, i - 1, 7);
            fmpq_set_si(in.w + i, 2 * i - 1, 9);
        }
    }

    if (verify_flint_balls_path != NULL) {
        const slong n_cosets = WORD(1) << s;
        acb_ptr fl = _acb_vec_init(n_cosets);
        double t_fl0 = cli_now_ms();
        int rcf = theta_flint_eval_modified(fl, NULL, &in, B + 64);
        double fl_ms = cli_now_ms() - t_fl0;
        if (rcf != 0) {
            fprintf(stderr, "FLINT acb_theta_all failed (rc=%d)\n", rcf);
            _acb_vec_clear(fl, n_cosets);
            theta_input_clear(&in);
            flint_cleanup();
            return 3;
        }
        acb_ptr dumped = _acb_vec_init(n_cosets);
        int rcl = theta_acb_vec_load_file(dumped, n_cosets, s, B, verify_flint_balls_path);
        if (rcl != 0) {
            fprintf(stderr, "Failed to load dumped balls from %s (rc=%d)\n", verify_flint_balls_path, rcl);
            _acb_vec_clear(dumped, n_cosets);
            _acb_vec_clear(fl, n_cosets);
            theta_input_clear(&in);
            flint_cleanup();
            return 6;
        }
        int overlap_ok = 1;
        double mx = 0.0;
        acb_t diff; arb_t ad;
        acb_init(diff); arb_init(ad);
        for (slong a = 0; a < n_cosets; a++) {
            if (!acb_overlaps(dumped + a, fl + a)) overlap_ok = 0;
            acb_sub(diff, dumped + a, fl + a, B + 32);
            acb_abs(ad, diff, B + 32);
            double v = arf_get_d(arb_midref(ad), ARF_RND_UP);
            if (v > mx) mx = v;
        }
        acb_clear(diff); arb_clear(ad);
        _acb_vec_clear(dumped, n_cosets);
        _acb_vec_clear(fl, n_cosets);
        printf("  FLINT acb_theta_all check: overlap=%s max_diff=%.3e flint_time=%.1f ms\n",
               overlap_ok ? "ALL_PASS" : "MISMATCH", mx, fl_ms);
        theta_input_clear(&in);
        flint_cleanup();
        return overlap_ok ? 0 : 4;
    }

    if (all_chars) {
        theta_all_output_t out;
        theta_all_output_init(&out, s);
        int rc = theta_solve_all_chars(&out, &in, &opts);
        if (rc != 0) {
            fprintf(stderr, "theta_solve_all_chars failed with rc=%d\n", rc);
            theta_all_output_clear(&out);
            theta_input_clear(&in);
            flint_cleanup();
            return 2;
        }

        printf("Solved ALL 4^%ld=%ld chars B=%ld (%s): trials=%d M=%ld J_seed=%ld J_hi=%ld P_sign=%ld P_hi=%ld\n",
               s, out.n_all, B, shifted ? "shifted" : "unshifted",
               out.diag.trials, out.diag.M_nodes, out.diag.max_J_seed, out.diag.max_J_hi,
               out.diag.P_sign_used, out.diag.P_hi_used);
        printf("  max_rad(g)=%.3e (2^%.1f)  max_rad(tilde)=%.3e (2^%.1f)  max_bh=%.3e  s1_buf=%.1fKB  arc=%ld  fwht=%ld ldexp=%ld\n",
               out.diag.max_out_rad_g, out.diag.max_out_log2_rad_g,
               out.diag.max_out_rad_tilde, out.diag.max_out_log2_rad_tilde, out.diag.max_bh_ratio,
               (double)out.diag.stage1_buf_bytes / 1024.0, out.diag.stage1_arc_evals,
               out.diag.dbl_stats.fwht_calls, out.diag.dbl_stats.ldexp_calls);
        printf("  time: total=%.1f ms (stage0=%.1f, stage1=%.1f, stage2=%.1f)\n",
               out.diag.time_total_ms, out.diag.time_stage0_ms,
               out.diag.time_stage1_ms, out.diag.time_stage2_ms);

        if (check_flint) {
            const slong n_all = out.n_all;
            acb_ptr fl = _acb_vec_init(n_all);
            int rcf = theta_flint_eval_all_chars(fl, NULL, &in, B + 64);
            if (rcf != 0) {
                fprintf(stderr, "FLINT acb_theta_all failed\n");
                _acb_vec_clear(fl, n_all);
                theta_all_output_clear(&out);
                theta_input_clear(&in);
                return 3;
            }
            int overlap_ok = 1;
            slong mismatches = 0;
            double mx = 0.0;
            acb_t diff; arb_t ad;
            acb_init(diff); arb_init(ad);
            for (slong idx = 0; idx < n_all; idx++) {
                if (!acb_overlaps(out.theta_tilde_all + idx, fl + idx)) {
                    overlap_ok = 0;
                    mismatches++;
                }
                acb_sub(diff, out.theta_tilde_all + idx, fl + idx, B + 32);
                acb_abs(ad, diff, B + 32);
                double v = arf_get_d(arb_midref(ad), ARF_RND_UP);
                if (v > mx) mx = v;
            }
            acb_clear(diff); arb_clear(ad);
            _acb_vec_clear(fl, n_all);
            printf("  FLINT acb_theta_all (ALL %ld chars) check: overlap=%s (mismatches=%ld) max_diff=%.3e\n",
                   n_all, overlap_ok ? "ALL_PASS" : "MISMATCH", mismatches, mx);
            if (!overlap_ok) {
                theta_all_output_clear(&out);
                theta_input_clear(&in);
                flint_cleanup();
                return 4;
            }
        }

        theta_all_output_clear(&out);
        theta_input_clear(&in);
        flint_cleanup();
        return 0;
    }

    theta_output_t out;
    theta_output_init(&out, s);
    int rc;
    if (emit_cert_path != NULL) {
        char *cert_json = NULL;
        rc = theta_solve_emit_cert_json(&out, &cert_json, &in, &opts);
        if (rc == 0 && cert_json != NULL) {
            size_t clen = strlen(cert_json);
            if (write_text_file_atomic(emit_cert_path, cert_json, clen) != 0) {
                fprintf(stderr, "Failed to write certificate output path: %s\n", emit_cert_path);
                theta_ffi_free_str(cert_json);
                theta_output_clear(&out);
                theta_input_clear(&in);
                flint_cleanup();
                return 5;
            }
            printf("Wrote proof-carrying certificate (%zu bytes) to %s\n",
                   clen, emit_cert_path);
            theta_ffi_free_str(cert_json);
        }
    } else {
        rc = theta_solve(&out, &in, &opts);
    }
    if (rc != 0) {
        fprintf(stderr, "theta_solve failed with rc=%d\n", rc);
        theta_output_clear(&out);
        theta_input_clear(&in);
        flint_cleanup();
        return 2;
    }

    const char *env_pure_arb = getenv("THETA_STAGE1_PURE_ARB");
    const int pure_arb_s1 = (env_pure_arb != NULL && strcmp(env_pure_arb, "1") == 0);
    printf("Solved s=%ld B=%ld (%s, mode=%d, stage1_arith=%s): trials=%d M=%ld J_seed=%ld J_hi=%ld P_sign=%ld P_hi=%ld\n",
           s, B, shifted ? "shifted" : "unshifted", out.diag.mode_used,
           pure_arb_s1 ? "pure-arb" : "fast-double-ball+arb-fallback",
           out.diag.trials, out.diag.M_nodes, out.diag.max_J_seed, out.diag.max_J_hi,
           out.diag.P_sign_used, out.diag.P_hi_used);
    printf("  max_rad(g)=%.3e (2^%.1f)  max_rad(tilde)=%.3e (2^%.1f)  max_bh=%.3e  s1_buf=%.1fKB  arc=%ld  fwht=%ld ldexp=%ld\n",
           out.diag.max_out_rad_g, out.diag.max_out_log2_rad_g,
           out.diag.max_out_rad_tilde, out.diag.max_out_log2_rad_tilde, out.diag.max_bh_ratio,
           (double)out.diag.stage1_buf_bytes / 1024.0, out.diag.stage1_arc_evals,
           out.diag.dbl_stats.fwht_calls, out.diag.dbl_stats.ldexp_calls);
    printf("  time: total=%.1f ms (stage0=%.1f, stage1=%.1f, stage2=%.1f)\n",
           out.diag.time_total_ms, out.diag.time_stage0_ms,
           out.diag.time_stage1_ms, out.diag.time_stage2_ms);

    if (dump_balls_path != NULL) {
        int rcd = theta_acb_vec_dump_file(dump_balls_path, out.theta_tilde, out.n_cosets, s, B);
        if (rcd != 0) {
            fprintf(stderr, "Failed to dump certified balls to %s (rc=%d)\n", dump_balls_path, rcd);
            theta_output_clear(&out);
            theta_input_clear(&in);
            flint_cleanup();
            return 6;
        }
        printf("  Dumped %ld certified balls losslessly to %s\n", (long)out.n_cosets, dump_balls_path);
    }

    if (check_flint) {
        /* Release g and raw_log_scale + trim glibc arenas before FLINT to minimize peak RSS */
        if (out.g) { _acb_vec_clear(out.g, out.n_cosets); out.g = NULL; }
        if (out.raw_log_scale) { _arb_vec_clear(out.raw_log_scale, out.n_cosets); out.raw_log_scale = NULL; }
#if defined(__GLIBC__)
        malloc_trim(0);
#endif
        const slong n_cosets = WORD(1) << s;
        acb_ptr fl = _acb_vec_init(n_cosets);
        double t_fl0 = cli_now_ms();
        int rcf = theta_flint_eval_modified(fl, NULL, &in, B + 64);
        double fl_ms = cli_now_ms() - t_fl0;
        if (rcf != 0) {
            fprintf(stderr, "FLINT acb_theta_all failed\n");
            _acb_vec_clear(fl, n_cosets);
            theta_output_clear(&out);
            theta_input_clear(&in);
            flint_cleanup();
            return 3;
        }
        int overlap_ok = 1;
        double mx = 0.0;
        acb_t diff; arb_t ad;
        acb_init(diff); arb_init(ad);
        for (slong a = 0; a < n_cosets; a++) {
            if (!acb_overlaps(out.theta_tilde + a, fl + a)) overlap_ok = 0;
            acb_sub(diff, out.theta_tilde + a, fl + a, B + 32);
            acb_abs(ad, diff, B + 32);
            double v = arf_get_d(arb_midref(ad), ARF_RND_UP);
            if (v > mx) mx = v;
        }
        acb_clear(diff); arb_clear(ad);
        _acb_vec_clear(fl, n_cosets);
        printf("  FLINT acb_theta_all check: overlap=%s max_diff=%.3e flint_time=%.1f ms\n",
               overlap_ok ? "ALL_PASS" : "MISMATCH", mx, fl_ms);
        if (!overlap_ok) {
            theta_output_clear(&out);
            theta_input_clear(&in);
            flint_cleanup();
            return 4;
        }
    }

    theta_output_clear(&out);
    theta_input_clear(&in);
    flint_cleanup();
    return 0;
}
