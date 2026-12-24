#include "theta_solver.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void print_usage(const char *prog)
{
    printf("Usage: %s [options]\n", prog);
    printf("  --s N          Rank s >= 1 (default: 3)\n");
    printf("  --B BITS       Target absolute precision in bits (default: 128)\n");
    printf("  --direct       Try Theorem 4.3(2) unperturbed tie-free fast path first\n");
    printf("  --shared-arc   Use Algorithm A.3 Shared-Arc d=1 RAM-compression Stage 1\n");
    printf("  --stream-pc    Use O(1)-array Streaming Poisson-Cauchy zero-error LV Stage 1 (default)\n");
    printf("  --circle-fft   Use classic Alg. A.2 Circle-Cauchy-FFT Stage 1\n");
    printf("  --all-chars    Evaluate ALL 4^s characteristics (a,b) in {0,1}^{2s} via O~(4^s) FWHT\n");
    printf("  --mv13         Force exact Gram-matrix MV13 ComputeVoronoi in Stage 0\n");
    printf("  --shifted      Include a non-trivial complex shift z = u + i*w\n");
    printf("  --threads N    OpenMP thread count (default: auto)\n");
    printf("  --seed U64     Deterministic seed (default: 0x5EED123456789ABC)\n");
    printf("  --emit-cert F  Emit proof-carrying JSON certificate to file F (verify via verify_cert.py)\n");
    printf("  --check-flint  Compare certified output against FLINT acb_theta_all\n");
}

int main(int argc, char **argv)
{
    slong s = 3;
    slong B = 128;
    int shifted = 0;
    int all_chars = 0;
    int check_flint = 0;
    const char *emit_cert_path = NULL;
    theta_opts_t opts;
    theta_opts_default(&opts);

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--s") == 0 && i + 1 < argc) {
            s = atol(argv[++i]);
        } else if (strcmp(argv[i], "--B") == 0 && i + 1 < argc) {
            B = atol(argv[++i]);
        } else if (strcmp(argv[i], "--direct") == 0) {
            opts.mode = THETA_MODE_DIRECT_TIEFREE;
        } else if (strcmp(argv[i], "--shared-arc") == 0) {
            opts.mode = THETA_MODE_SHARED_ARC;
        } else if (strcmp(argv[i], "--stream-pc") == 0) {
            opts.mode = THETA_MODE_STREAM_PC;
        } else if (strcmp(argv[i], "--circle-fft") == 0) {
            opts.mode = THETA_MODE_CIRCLE_FFT;
        } else if (strcmp(argv[i], "--all-chars") == 0) {
            all_chars = 1;
        } else if (strcmp(argv[i], "--mv13") == 0) {
            opts.voronoi_backend = VORONOI_MV13;
        } else if (strcmp(argv[i], "--shifted") == 0) {
            shifted = 1;
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            opts.num_threads = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            opts.seed = strtoull(argv[++i], NULL, 0);
        } else if (strcmp(argv[i], "--emit-cert") == 0 && i + 1 < argc) {
            emit_cert_path = argv[++i];
        } else if (strcmp(argv[i], "--check-flint") == 0) {
            check_flint = 1;
        } else {
            print_usage(argv[0]);
            return 1;
        }
    }

    theta_input_t in;
    theta_input_init(&in, s, shifted, B);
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
        if (shifted) {
            fmpq_set_si(in.u + i, i - 1, 7);
            fmpq_set_si(in.w + i, 2 * i - 1, 9);
        }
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
            FILE *fp = fopen(emit_cert_path, "wb");
            if (!fp) {
                fprintf(stderr, "Failed to open certificate output path: %s\n", emit_cert_path);
                theta_ffi_free_str(cert_json);
                theta_output_clear(&out);
                theta_input_clear(&in);
                flint_cleanup();
                return 5;
            }
            fputs(cert_json, fp);
            fclose(fp);
            printf("Wrote proof-carrying certificate (%zu bytes) to %s\n",
                   strlen(cert_json), emit_cert_path);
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

    printf("Solved s=%ld B=%ld (%s, mode=%d): trials=%d M=%ld J_seed=%ld J_hi=%ld P_sign=%ld P_hi=%ld\n",
           s, B, shifted ? "shifted" : "unshifted", out.diag.mode_used,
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
        const slong n_cosets = WORD(1) << s;
        acb_ptr fl = _acb_vec_init(n_cosets);
        int rcf = theta_flint_eval_modified(fl, NULL, &in, B + 64);
        if (rcf != 0) {
            fprintf(stderr, "FLINT acb_theta_all failed\n");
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
        printf("  FLINT acb_theta_all check: overlap=%s max_diff=%.3e\n",
               overlap_ok ? "ALL_PASS" : "MISMATCH", mx);
        if (!overlap_ok) return 4;
    }

    theta_output_clear(&out);
    theta_input_clear(&in);
    flint_cleanup();
    return 0;
}
