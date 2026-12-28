#define _POSIX_C_SOURCE 200809L
#include "theta_solver.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static void build_f3_input(theta_input_t *in, slong s, int shifted, slong B)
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

static int file_exists(const char *path)
{
    struct stat st;
    return (stat(path, &st) == 0);
}

static int test_ckpt_roundtrip(int shifted, slong B, const char *tag)
{
    char dir_tmpl[] = "/tmp/theta_ckpt_test_XXXXXX";
    char *dir = mkdtemp(dir_tmpl);
    if (!dir) {
        fprintf(stderr, "FAIL [%s]: mkdtemp failed\n", tag);
        return 1;
    }

    char ckpt_file[256];
    snprintf(ckpt_file, sizeof(ckpt_file), "%s/stage2_ckpt.dat", dir);

    theta_input_t in;
    build_f3_input(&in, 3, shifted, B);

    theta_opts_t opts;
    theta_opts_default(&opts);
    opts.mode = THETA_MODE_STREAM_PC;
    opts.num_threads = 2;

    /* 1. Cold reference run (no checkpointing) */
    unsetenv("THETA_CKPT_STOP_AT_J");
    unsetenv("THETA_CKPT_EVERY_LEVEL");
    theta_output_t ref;
    theta_output_init(&ref, 3);
    if (theta_solve(&ref, &in, &opts) != 0) {
        fprintf(stderr, "FAIL [%s]: cold reference solve failed\n", tag);
        return 1;
    }

    /* 2. Simulated crash mid-Stage-2 (j = 5) with checkpointing enabled */
    opts.checkpoint_dir = dir;
    setenv("THETA_CKPT_EVERY_LEVEL", "1", 1);
    setenv("THETA_CKPT_STOP_AT_J", "5", 1);

    theta_output_t partial;
    theta_output_init(&partial, 3);
    int rc_stop = theta_solve(&partial, &in, &opts);
    theta_output_clear(&partial);

    if (rc_stop != -99) {
        fprintf(stderr, "FAIL [%s]: expected early stop rc=-99, got %d\n", tag, rc_stop);
        return 1;
    }
    if (!file_exists(ckpt_file)) {
        fprintf(stderr, "FAIL [%s]: expected checkpoint file %s to exist\n", tag, ckpt_file);
        return 1;
    }

    /* 3. Resume from checkpoint and assert bit-for-bit identical output & stats */
    unsetenv("THETA_CKPT_STOP_AT_J");
    theta_output_t resumed;
    theta_output_init(&resumed, 3);
    int rc_res = theta_solve(&resumed, &in, &opts);
    if (rc_res != 0) {
        fprintf(stderr, "FAIL [%s]: resumed solve failed (rc=%d)\n", tag, rc_res);
        return 1;
    }
    if (file_exists(ckpt_file)) {
        fprintf(stderr, "FAIL [%s]: checkpoint file %s should be removed after completion\n", tag, ckpt_file);
        return 1;
    }

    for (slong a = 0; a < ref.n_cosets; a++) {
        if (!acb_equal(ref.g + a, resumed.g + a)) {
            fprintf(stderr, "FAIL [%s]: g[%ld] differs between cold and resumed run!\n", tag, (long)a);
            return 1;
        }
        if (!acb_equal(ref.theta_tilde + a, resumed.theta_tilde + a)) {
            fprintf(stderr, "FAIL [%s]: theta_tilde[%ld] differs between cold and resumed run!\n", tag, (long)a);
            return 1;
        }
    }
    if (ref.diag.dbl_stats.fwht_calls != resumed.diag.dbl_stats.fwht_calls ||
        ref.diag.dbl_stats.ldexp_calls != resumed.diag.dbl_stats.ldexp_calls) {
        fprintf(stderr, "FAIL [%s]: doubling stats mismatch (ref fwht=%ld ldexp=%ld vs resumed %ld/%ld)\n",
                tag, (long)ref.diag.dbl_stats.fwht_calls, (long)ref.diag.dbl_stats.ldexp_calls,
                (long)resumed.diag.dbl_stats.fwht_calls, (long)resumed.diag.dbl_stats.ldexp_calls);
        return 1;
    }

    /* 4. Corrupted checkpoint file must be cleanly ignored and recomputed bit-for-bit */
    FILE *fp = fopen(ckpt_file, "wb");
    if (!fp) return 1;
    fputs("THETA_CKPT_V1 deadbeef00000000 3 8 0 1 10 1000 1000 5 1 0 0 0 0\nCORRUPT\n", fp);
    fclose(fp);

    theta_output_t recovered;
    theta_output_init(&recovered, 3);
    if (theta_solve(&recovered, &in, &opts) != 0) {
        fprintf(stderr, "FAIL [%s]: solve failed with corrupted checkpoint present\n", tag);
        return 1;
    }
    for (slong a = 0; a < ref.n_cosets; a++) {
        if (!acb_equal(ref.theta_tilde + a, recovered.theta_tilde + a)) {
            fprintf(stderr, "FAIL [%s]: recovered output differs after corrupt ckpt!\n", tag);
            return 1;
        }
    }

    /* 5. Lossless ball-vector dump/load round-trip + metadata mismatch rejection */
    char balls_file[256];
    snprintf(balls_file, sizeof(balls_file), "%s/balls.dat", dir);
    if (theta_acb_vec_dump_file(balls_file, ref.theta_tilde, ref.n_cosets, 3, B) != 0) {
        fprintf(stderr, "FAIL [%s]: theta_acb_vec_dump_file failed\n", tag);
        return 1;
    }
    acb_ptr loaded = _acb_vec_init(ref.n_cosets);
    if (theta_acb_vec_load_file(loaded, ref.n_cosets, 3, B, balls_file) != 0) {
        fprintf(stderr, "FAIL [%s]: theta_acb_vec_load_file failed\n", tag);
        return 1;
    }
    for (slong a = 0; a < ref.n_cosets; a++) {
        if (!acb_equal(ref.theta_tilde + a, loaded + a)) {
            fprintf(stderr, "FAIL [%s]: dumped/loaded ball[%ld] not bit-for-bit equal!\n", tag, (long)a);
            return 1;
        }
    }
    /* Mismatched B must fail cleanly */
    if (theta_acb_vec_load_file(loaded, ref.n_cosets, 3, B + 1, balls_file) == 0) {
        fprintf(stderr, "FAIL [%s]: expected load failure on mismatched B!\n", tag);
        return 1;
    }
    _acb_vec_clear(loaded, ref.n_cosets);

    remove(balls_file);
    remove(ckpt_file);
    rmdir(dir);

    theta_output_clear(&ref);
    theta_output_clear(&resumed);
    theta_output_clear(&recovered);
    theta_input_clear(&in);
    unsetenv("THETA_CKPT_EVERY_LEVEL");

    printf("  [PASS] %s: crash/resume bit-for-bit exact + corrupt recovery + lossless ball I/O\n", tag);
    return 0;
}

/* Regression test for C3 (Audit #2): valid checkpoint from w = +1/8 must NOT
 * be reused when solving with opposite imaginary shift w = -1/8 (identical
 * distances dz[a], conjugated phases). */
static int test_ckpt_opposite_w_rejection(void)
{
    char dir_tmpl[] = "/tmp/theta_ckpt_w_XXXXXX";
    char *dir = mkdtemp(dir_tmpl);
    if (!dir) return 1;

    theta_input_t in;
    theta_input_init(&in, 1, 1, 64);
    fmpq_one(fmpq_mat_entry(in.Y, 0, 0));
    fmpq_set_si(in.u, 1, 16);
    fmpq_set_si(in.w, 1, 8);

    theta_opts_t opts;
    theta_opts_default(&opts);
    opts.mode = THETA_MODE_STREAM_PC;
    opts.num_threads = 1;
    opts.checkpoint_dir = dir;

    theta_output_t partial, resumed, cold;
    theta_output_init(&partial, 1);
    theta_output_init(&resumed, 1);
    theta_output_init(&cold, 1);

    setenv("THETA_CKPT_STOP_AT_J", "1", 1);
    int rc = theta_solve(&partial, &in, &opts);
    unsetenv("THETA_CKPT_STOP_AT_J");
    if (rc != -99) {
        fprintf(stderr, "FAIL [opposite_w]: expected rc=-99, got %d\n", rc);
        return 1;
    }

    /* Flip imaginary shift sign w -> -w and reuse the same directory */
    fmpq_set_si(in.w, -1, 8);
    if (theta_solve(&resumed, &in, &opts) != 0) {
        fprintf(stderr, "FAIL [opposite_w]: resumed solve failed\n");
        return 1;
    }
    opts.checkpoint_dir = NULL;
    if (theta_solve(&cold, &in, &opts) != 0) {
        fprintf(stderr, "FAIL [opposite_w]: cold solve failed\n");
        return 1;
    }
    acb_ptr ref = _acb_vec_init(2);
    if (theta_flint_eval_modified(ref, NULL, &in, 160) != 0) {
        fprintf(stderr, "FAIL [opposite_w]: FLINT eval failed\n");
        return 1;
    }

    int fail = 0;
    for (int a = 0; a < 2; a++) {
        if (!acb_equal(cold.theta_tilde + a, resumed.theta_tilde + a) ||
            !acb_overlaps(ref + a, resumed.theta_tilde + a)) {
            fprintf(stderr, "FAIL [opposite_w]: stale w=+1/8 checkpoint contaminated w=-1/8 at a=%d\n", a);
            fail = 1;
        }
    }

    _acb_vec_clear(ref, 2);
    theta_output_clear(&partial);
    theta_output_clear(&resumed);
    theta_output_clear(&cold);
    theta_input_clear(&in);
    char ckpt_file[256];
    snprintf(ckpt_file, sizeof(ckpt_file), "%s/stage2_ckpt.dat", dir);
    remove(ckpt_file);
    rmdir(dir);
    if (!fail)
        printf("  [PASS] opposite-w (w=+1/8 -> w=-1/8): stale checkpoint rejected, bit-for-bit cold match + FLINT overlap\n");
    return fail;
}

/* Regression test for C3 (Audit #2): truncating a valid checkpoint at ANY line
 * prefix (including 3-line prefix overwriting cur_0[0]) or mid-file byte offset
 * must leave fresh Stage-2 initialization completely untouched. */
static int test_ckpt_truncation_matrix(void)
{
    char dir_tmpl[] = "/tmp/theta_ckpt_trunc_XXXXXX";
    char *dir = mkdtemp(dir_tmpl);
    if (!dir) return 1;
    char ckpt_file[256];
    snprintf(ckpt_file, sizeof(ckpt_file), "%s/stage2_ckpt.dat", dir);

    theta_input_t in;
    theta_input_init(&in, 1, 0, 64);
    fmpq_set_si(fmpq_mat_entry(in.Y, 0, 0), 10, 8);
    fmpq_set_si(fmpq_mat_entry(in.X, 0, 0), -1, 7);

    theta_opts_t opts;
    theta_opts_default(&opts);
    opts.mode = THETA_MODE_STREAM_PC;
    opts.num_threads = 1;

    theta_output_t cold;
    theta_output_init(&cold, 1);
    if (theta_solve(&cold, &in, &opts) != 0) return 1;

    acb_ptr ref = _acb_vec_init(2);
    if (theta_flint_eval_modified(ref, NULL, &in, 160) != 0) return 1;

    /* Produce a genuine full checkpoint file and read it into memory */
    opts.checkpoint_dir = dir;
    theta_output_t partial;
    theta_output_init(&partial, 1);
    setenv("THETA_CKPT_STOP_AT_J", "1", 1);
    int rc = theta_solve(&partial, &in, &opts);
    unsetenv("THETA_CKPT_STOP_AT_J");
    theta_output_clear(&partial);
    if (rc != -99) return 1;

    FILE *fp = fopen(ckpt_file, "rb");
    if (!fp) return 1;
    fseek(fp, 0, SEEK_END);
    long flen = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    char *raw = (char *)malloc((size_t)flen + 1);
    if (!raw || (long)fread(raw, 1, (size_t)flen, fp) != flen) {
        fclose(fp);
        free(raw);
        return 1;
    }
    raw[flen] = '\0';
    fclose(fp);

    /* Test every line-boundary truncation (1..N-1 lines) plus mid-line cuts */
    int fail = 0;
    int tested = 0;
    for (long pos = 0; pos < flen && !fail; pos++) {
        if (pos == 0 || raw[pos - 1] == '\n' || (pos % 37 == 0)) {
            FILE *wf = fopen(ckpt_file, "wb");
            if (!wf) { fail = 1; break; }
            if (pos > 0 && (long)fwrite(raw, 1, (size_t)pos, wf) != pos) { fclose(wf); fail = 1; break; }
            fclose(wf);

            theta_output_t out;
            theta_output_init(&out, 1);
            if (theta_solve(&out, &in, &opts) != 0) {
                fprintf(stderr, "FAIL [trunc pos=%ld]: solve failed\n", pos);
                fail = 1;
            } else {
                for (int a = 0; a < 2; a++) {
                    if (!acb_equal(cold.theta_tilde + a, out.theta_tilde + a) ||
                        !acb_overlaps(ref + a, out.theta_tilde + a)) {
                        fprintf(stderr, "FAIL [trunc pos=%ld]: corrupted output at a=%d\n", pos, a);
                        fail = 1;
                    }
                }
            }
            theta_output_clear(&out);
            tested++;
        }
    }

    free(raw);
    _acb_vec_clear(ref, 2);
    theta_output_clear(&cold);
    theta_input_clear(&in);
    remove(ckpt_file);
    rmdir(dir);
    if (!fail)
        printf("  [PASS] truncation sweep (%d prefix cuts across payload): all cleanly rejected, bit-for-bit cold match\n", tested);
    return fail;
}

int main(void)
{
    printf("=== test_checkpoint: Stage-2 Atomic Disk Checkpointing & Lossless Ball I/O ===\n");
    int fails = 0;
    fails += test_ckpt_roundtrip(0, 1024, "unshifted s=3 B=1024");
    fails += test_ckpt_roundtrip(1, 1024, "shifted   s=3 B=1024");
    fails += test_ckpt_opposite_w_rejection();
    fails += test_ckpt_truncation_matrix();
    flint_cleanup();
    if (fails == 0) {
        printf("=== test_checkpoint ALL PASSED ===\n");
    }
    return fails;
}
