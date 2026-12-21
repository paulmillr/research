#include "theta_solver.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

const char *theta_solver_version(void)
{
    return THETA_SOLVER_VERSION_STRING;
}

typedef struct {
    char *buf;
    size_t len;
    size_t cap;
    int oom;
} json_buf_t;

static void jb_init(json_buf_t *jb, size_t cap)
{
    jb->cap = cap > 256 ? cap : 256;
    jb->buf = (char *)malloc(jb->cap);
    jb->len = 0;
    jb->oom = (jb->buf == NULL);
    if (jb->buf) jb->buf[0] = '\0';
}

static void jb_reserve(json_buf_t *jb, size_t extra)
{
    if (jb->oom) return;
    if (jb->len + extra + 1 <= jb->cap) return;
    size_t ncap = jb->cap * 2;
    while (ncap < jb->len + extra + 1) ncap *= 2;
    char *nb = (char *)realloc(jb->buf, ncap);
    if (!nb) {
        free(jb->buf);
        jb->buf = NULL;
        jb->oom = 1;
        return;
    }
    jb->buf = nb;
    jb->cap = ncap;
}

static void jb_append_raw(json_buf_t *jb, const char *s)
{
    if (jb->oom || !s) return;
    size_t n = strlen(s);
    jb_reserve(jb, n);
    if (jb->oom) return;
    memcpy(jb->buf + jb->len, s, n + 1);
    jb->len += n;
}

static void jb_append_printf(json_buf_t *jb, const char *fmt, ...)
{
    if (jb->oom) return;
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int need = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (need < 0) {
        va_end(ap2);
        return;
    }
    jb_reserve(jb, (size_t)need);
    if (!jb->oom) {
        vsnprintf(jb->buf + jb->len, (size_t)need + 1, fmt, ap2);
        jb->len += (size_t)need;
    }
    va_end(ap2);
}

static void jb_append_escaped_str(json_buf_t *jb, const char *s)
{
    jb_append_raw(jb, "\"");
    if (s) {
        for (const char *p = s; *p; p++) {
            if (*p == '"' || *p == '\\') {
                char esc[3] = {'\\', *p, '\0'};
                jb_append_raw(jb, esc);
            } else if ((unsigned char)*p >= 0x20) {
                char c[2] = {*p, '\0'};
                jb_append_raw(jb, c);
            }
        }
    }
    jb_append_raw(jb, "\"");
}

static void jb_append_acb_pair(json_buf_t *jb, const acb_t z, slong digits)
{
    char *sr = arb_get_str(acb_realref(z), digits, 0);
    char *si = arb_get_str(acb_imagref(z), digits, 0);
    jb_append_raw(jb, "[");
    jb_append_escaped_str(jb, sr ? sr : "0");
    jb_append_raw(jb, ",");
    jb_append_escaped_str(jb, si ? si : "0");
    jb_append_raw(jb, "]");
    flint_free(sr);
    flint_free(si);
}

static char *make_error_json(int code, const char *msg)
{
    json_buf_t jb;
    jb_init(&jb, 256);
    jb_append_printf(&jb, "{\"ok\":false,\"error_code\":%d,\"error\":", code);
    jb_append_escaped_str(&jb, msg);
    jb_append_raw(&jb, "}");
    return jb.buf;
}

static int parse_fmpq_str(fmpq_t out, const char *s)
{
    if (!s || !*s) return -1;
    if (fmpq_set_str(out, s, 10) != 0) return -1;
    fmpq_canonicalise(out);
    return 0;
}

char *theta_ffi_eval_json(
    slong s,
    const char *const *X_flat,
    const char *const *Y_flat,
    const char *const *u_vec,
    const char *const *w_vec,
    slong B,
    int all_chars,
    int mode,
    int num_threads,
    uint64_t seed,
    slong digits)
{
    if (s < 1 || s > 20 || B < 1 || !X_flat || !Y_flat)
        return make_error_json(-1, "invalid arguments (require 1 <= s <= 20, B >= 1, non-NULL X/Y)");

    const int shifted = (u_vec != NULL && w_vec != NULL);
    theta_input_t in;
    theta_input_init(&in, s, shifted, B);

    for (slong i = 0; i < s; i++) {
        for (slong j = 0; j < s; j++) {
            if (parse_fmpq_str(fmpq_mat_entry(in.X, i, j), X_flat[i * s + j]) != 0 ||
                parse_fmpq_str(fmpq_mat_entry(in.Y, i, j), Y_flat[i * s + j]) != 0) {
                theta_input_clear(&in);
                return make_error_json(-2, "failed to parse rational entry in X or Y (expected 'p/q' or 'n')");
            }
        }
        if (shifted) {
            if (parse_fmpq_str(in.u + i, u_vec[i]) != 0 ||
                parse_fmpq_str(in.w + i, w_vec[i]) != 0) {
                theta_input_clear(&in);
                return make_error_json(-3, "failed to parse rational entry in u or w");
            }
        }
    }

    theta_opts_t opts;
    theta_opts_default(&opts);
    opts.mode = (theta_mode_t)mode;
    if (num_threads > 0) opts.num_threads = num_threads;
    if (seed != 0) opts.seed = seed;

    slong out_digits = (digits > 0) ? digits : (slong)ceil((double)B * 0.3010299956639812) + 4;
    if (out_digits < 12) out_digits = 12;

    json_buf_t jb;
    jb_init(&jb, 4096);

    if (all_chars) {
        theta_all_output_t out;
        theta_all_output_init(&out, s);
        int rc = theta_solve_all_chars(&out, &in, &opts);
        if (rc != 0) {
            theta_all_output_clear(&out);
            theta_input_clear(&in);
            free(jb.buf);
            return make_error_json(rc, "theta_solve_all_chars failed");
        }

        jb_append_printf(
            &jb,
            "{\"ok\":true,\"version\":\"%s\",\"s\":%ld,\"B\":%ld,\"shifted\":%s,\"all_chars\":true,"
            "\"count\":%ld,\"diag\":{\"mode_used\":%d,\"trials\":%d,\"M_nodes\":%ld,"
            "\"max_J_seed\":%ld,\"max_J_hi\":%ld,\"P_sign\":%ld,\"P_hi\":%ld,"
            "\"stage1_buf_bytes\":%zu,\"stage1_arc_evals\":%ld,"
            "\"max_log2_rad_g\":%.3f,\"max_log2_rad_tilde\":%.3f,"
            "\"time_stage0_ms\":%.3f,\"time_stage1_ms\":%.3f,\"time_stage2_ms\":%.3f,\"time_total_ms\":%.3f},"
            "\"theta_tilde\":[",
            THETA_SOLVER_VERSION_STRING, s, B, shifted ? "true" : "false", out.n_all,
            (int)out.diag.mode_used, out.diag.trials, out.diag.M_nodes,
            out.diag.max_J_seed, out.diag.max_J_hi, out.diag.P_sign_used, out.diag.P_hi_used,
            out.diag.stage1_buf_bytes, out.diag.stage1_arc_evals,
            out.diag.max_out_log2_rad_g, out.diag.max_out_log2_rad_tilde,
            out.diag.time_stage0_ms, out.diag.time_stage1_ms, out.diag.time_stage2_ms, out.diag.time_total_ms);

        for (slong i = 0; i < out.n_all; i++) {
            if (i > 0) jb_append_raw(&jb, ",");
            jb_append_acb_pair(&jb, out.theta_tilde_all + i, out_digits);
        }
        jb_append_raw(&jb, "],\"g\":[");
        for (slong i = 0; i < out.n_all; i++) {
            if (i > 0) jb_append_raw(&jb, ",");
            jb_append_acb_pair(&jb, out.g_all + i, out_digits);
        }
        jb_append_raw(&jb, "]}");
        theta_all_output_clear(&out);
    } else {
        theta_output_t out;
        theta_output_init(&out, s);
        int rc = theta_solve(&out, &in, &opts);
        if (rc != 0) {
            theta_output_clear(&out);
            theta_input_clear(&in);
            free(jb.buf);
            return make_error_json(rc, "theta_solve failed");
        }

        jb_append_printf(
            &jb,
            "{\"ok\":true,\"version\":\"%s\",\"s\":%ld,\"B\":%ld,\"shifted\":%s,\"all_chars\":false,"
            "\"count\":%ld,\"diag\":{\"mode_used\":%d,\"trials\":%d,\"M_nodes\":%ld,"
            "\"max_J_seed\":%ld,\"max_J_hi\":%ld,\"P_sign\":%ld,\"P_hi\":%ld,"
            "\"stage1_buf_bytes\":%zu,\"stage1_arc_evals\":%ld,"
            "\"max_log2_rad_g\":%.3f,\"max_log2_rad_tilde\":%.3f,"
            "\"time_stage0_ms\":%.3f,\"time_stage1_ms\":%.3f,\"time_stage2_ms\":%.3f,\"time_total_ms\":%.3f},"
            "\"theta_tilde\":[",
            THETA_SOLVER_VERSION_STRING, s, B, shifted ? "true" : "false", out.n_cosets,
            (int)out.diag.mode_used, out.diag.trials, out.diag.M_nodes,
            out.diag.max_J_seed, out.diag.max_J_hi, out.diag.P_sign_used, out.diag.P_hi_used,
            out.diag.stage1_buf_bytes, out.diag.stage1_arc_evals,
            out.diag.max_out_log2_rad_g, out.diag.max_out_log2_rad_tilde,
            out.diag.time_stage0_ms, out.diag.time_stage1_ms, out.diag.time_stage2_ms, out.diag.time_total_ms);

        for (slong i = 0; i < out.n_cosets; i++) {
            if (i > 0) jb_append_raw(&jb, ",");
            jb_append_acb_pair(&jb, out.theta_tilde + i, out_digits);
        }
        jb_append_raw(&jb, "],\"g\":[");
        for (slong i = 0; i < out.n_cosets; i++) {
            if (i > 0) jb_append_raw(&jb, ",");
            jb_append_acb_pair(&jb, out.g + i, out_digits);
        }
        jb_append_raw(&jb, "]}");
        theta_output_clear(&out);
    }

    theta_input_clear(&in);
    return jb.buf;
}

void theta_ffi_free_str(char *ptr)
{
    free(ptr);
}
