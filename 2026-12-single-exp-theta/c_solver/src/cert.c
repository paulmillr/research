#define _POSIX_C_SOURCE 200809L
#include "theta_solver.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <flint/arf.h>
#include <flint/fmpq_vec.h>
#include <flint/fmpz_vec.h>
#include <flint/mag.h>

/* Internal Stage-2 cached-k=0 exponential handoff (defined in src/stage2_interp.c) */
extern int theta_stage2_scalar_pass_cached(
    acb_ptr g0_out, acb_ptr gz_out,
    fmpz *e_k0_out, arb_ptr m_k0_out, int *k0_cached_out,
    const fmpq_mat_t X_k, const fmpq_mat_t Y_k, const fmpq *u_k,
    const theta_node_voronoi_t *nv, acb_srcptr hints_0, acb_srcptr hints_z,
    slong J_seed, slong J_hi, slong P_hi, slong L_bits, slong B_bits,
    theta_doubling_stats_t *stats);
extern int theta_stage2_finalize_output_cached(
    theta_output_t *out, acb_srcptr g_red_zprime,
    const theta_stage0_t *st, const theta_input_t *in, const arb_t cheb_err_ub,
    const fmpz *e_k0_cached, arb_srcptr m_k0_cached,
    slong P_hi, slong B_target);

/* ============================================================================
 * Tier 2: Proof-Carrying Certificate Emitter (libthetasolver-cert-v1)
 *
 * Emits a self-contained JSON certificate containing:
 *   1. Exact rational input (X, Y, u, w, B).
 *   2. Exact Stage-0 witnesses (U, U_inv, X_red, Y_red, red_to_orig,
 *      quasi-periodicity m_qp/k_qp/u'/w'/t'/phi_qp_exp, W_unit_hat/L_W_hat,
 *      and exact perturbation / Chebyshev schedule when M > 1).
 *   3. Per-node exact Voronoi witnesses (VR, v0_0_doubled, d0, gap_0,
 *      gap_0_per_coset, plus shifted counterparts), exact dyadic-rational
 *      Stage-1 Streaming Poisson-Cauchy disk chain, and locked Stage-2 hints.
 *   4. Final certified output balls (g, theta_tilde) as exact [re_mid, re_rad,
 *      im_mid, im_rad] decimal strings.
 *
 * Every node is also verified via theta_verify_node_voronoi_cert before export.
 * The standalone pure-Python verifier verify_cert.py independently re-checks
 * the entire derivation from scratch with zero libthetasolver/FLINT/OpenMP TCB.
 * ============================================================================ */

void theta_cert_s1_trace_init(theta_cert_s1_trace_t *tr)
{
    memset(tr, 0, sizeof(*tr));
    fmpq_init(tr->tau_start_re);
    fmpq_init(tr->tau_start_im);
    fmpq_init(tr->tau_end_re);
    fmpq_init(tr->tau_end_im);
}

void theta_cert_s1_trace_reset(theta_cert_s1_trace_t *tr)
{
    if (!tr) return;
    for (slong i = 0; i < tr->n_steps; i++) {
        fmpq_clear(tr->steps[i].t_cur_re);
        fmpq_clear(tr->steps[i].t_cur_im);
        fmpq_clear(tr->steps[i].t_nxt_re);
        fmpq_clear(tr->steps[i].t_nxt_im);
        fmpq_clear(tr->steps[i].rho);
        fmpq_clear(tr->steps[i].delta);
    }
    tr->n_steps = 0;
}

void theta_cert_s1_trace_clear(theta_cert_s1_trace_t *tr)
{
    if (!tr) return;
    theta_cert_s1_trace_reset(tr);
    free(tr->steps);
    fmpq_clear(tr->tau_start_re);
    fmpq_clear(tr->tau_start_im);
    fmpq_clear(tr->tau_end_re);
    fmpq_clear(tr->tau_end_im);
    memset(tr, 0, sizeof(*tr));
}

/* ----------------------------------------------------------------------------
 * Minimal growable JSON buffer & exact FLINT/Arb serializers
 * ---------------------------------------------------------------------------- */

typedef struct {
    char *buf;
    size_t len;
    size_t cap;
    int oom;
} cjson_t;

static void cj_init(cjson_t *cj, size_t cap)
{
    cj->cap = cap > 1024 ? cap : 1024;
    cj->buf = (char *)malloc(cj->cap);
    cj->len = 0;
    cj->oom = (cj->buf == NULL);
    if (cj->buf) cj->buf[0] = '\0';
}

static double cj_safe_double(double v)
{
    return isfinite(v) ? v : 0.0;
}

static void cj_reserve(cjson_t *cj, size_t extra)
{
    if (cj->oom) return;
    if (extra > SIZE_MAX - 1 || cj->len > SIZE_MAX - 1 - extra) {
        free(cj->buf);
        cj->buf = NULL;
        cj->oom = 1;
        return;
    }
    size_t need = cj->len + extra + 1;
    if (need <= cj->cap) return;
    size_t ncap = cj->cap;
    while (ncap < need) {
        if (ncap > SIZE_MAX / 2) {
            ncap = need;
            break;
        }
        ncap *= 2;
    }
    char *nb = (char *)realloc(cj->buf, ncap);
    if (!nb) {
        free(cj->buf);
        cj->buf = NULL;
        cj->oom = 1;
        return;
    }
    cj->buf = nb;
    cj->cap = ncap;
}

static void cj_raw(cjson_t *cj, const char *s)
{
    if (cj->oom || !s) return;
    size_t n = strlen(s);
    cj_reserve(cj, n);
    if (cj->oom) return;
    memcpy(cj->buf + cj->len, s, n + 1);
    cj->len += n;
}

static void cj_printf(cjson_t *cj, const char *fmt, ...)
{
    if (cj->oom) return;
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int need = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (need < 0) { va_end(ap2); return; }
    cj_reserve(cj, (size_t)need);
    if (!cj->oom) {
        vsnprintf(cj->buf + cj->len, (size_t)need + 1, fmt, ap2);
        cj->len += (size_t)need;
    }
    va_end(ap2);
}

static void cj_fmpz_str(cjson_t *cj, const fmpz_t z)
{
    char *s = fmpz_get_str(NULL, 10, z);
    cj_raw(cj, "\"");
    cj_raw(cj, s ? s : "0");
    cj_raw(cj, "\"");
    flint_free(s);
}

static void cj_fmpq_str(cjson_t *cj, const fmpq_t q)
{
    char *s = fmpq_get_str(NULL, 10, q);
    cj_raw(cj, "\"");
    cj_raw(cj, s ? s : "0");
    cj_raw(cj, "\"");
    flint_free(s);
}

static void cj_fmpq_vec(cjson_t *cj, const fmpq *v, slong n)
{
    cj_raw(cj, "[");
    for (slong i = 0; i < n; i++) {
        if (i > 0) cj_raw(cj, ",");
        cj_fmpq_str(cj, v + i);
    }
    cj_raw(cj, "]");
}

static void cj_fmpz_vec(cjson_t *cj, const fmpz *v, slong n)
{
    cj_raw(cj, "[");
    for (slong i = 0; i < n; i++) {
        if (i > 0) cj_raw(cj, ",");
        cj_fmpz_str(cj, v + i);
    }
    cj_raw(cj, "]");
}

static void cj_fmpq_mat(cjson_t *cj, const fmpq_mat_t M)
{
    slong r = fmpq_mat_nrows(M), c = fmpq_mat_ncols(M);
    cj_raw(cj, "[");
    for (slong i = 0; i < r; i++) {
        if (i > 0) cj_raw(cj, ",");
        cj_raw(cj, "[");
        for (slong j = 0; j < c; j++) {
            if (j > 0) cj_raw(cj, ",");
            cj_fmpq_str(cj, fmpq_mat_entry(M, i, j));
        }
        cj_raw(cj, "]");
    }
    cj_raw(cj, "]");
}

static void cj_fmpz_mat(cjson_t *cj, const fmpz_mat_t M, slong nrows_use)
{
    slong r = (nrows_use >= 0) ? nrows_use : fmpz_mat_nrows(M);
    slong c = fmpz_mat_ncols(M);
    cj_raw(cj, "[");
    for (slong i = 0; i < r; i++) {
        if (i > 0) cj_raw(cj, ",");
        cj_raw(cj, "[");
        for (slong j = 0; j < c; j++) {
            if (j > 0) cj_raw(cj, ",");
            cj_fmpz_str(cj, fmpz_mat_entry(M, i, j));
        }
        cj_raw(cj, "]");
    }
    cj_raw(cj, "]");
}

/* Format an arb_t ball strictly outward as decimal midpoint `sm` + certified upper-bound
 * decimal radius `sr` so that [Decimal(sm) - Decimal(sr), Decimal(sm) + Decimal(sr)]
 * mathematically encloses the entire in-memory Arb ball `x` (including both `rad(x)` and
 * the decimal rounding displacement `|mid(x) - Decimal(sm)|`). Optionally outputs the
 * certified upper bound on the serialized radius into `rad_mag_out`. Returns 0 on success. */
static int cj_format_arb_outward(
    char **sm_out,
    char **sr_out,
    mag_t rad_mag_out,
    const arb_t x,
    slong digits)
{
    if (!arb_is_finite(x)) return -1;
    slong d = (digits < 24) ? 24 : digits;
    slong parse_prec = (slong)((double)d * 3.4) + 192;

    arb_t mid_only, parsed_mid, diff_b, rad_b, parsed_rad;
    arf_t rad_arf;
    mag_t rad_mag;
    arb_init(mid_only); arb_init(parsed_mid); arb_init(diff_b);
    arb_init(rad_b); arb_init(parsed_rad);
    arf_init(rad_arf);
    mag_init(rad_mag);

    arb_set_arf(mid_only, arb_midref(x));
    char *sm = arb_get_str(mid_only, d, ARB_STR_NO_RADIUS);
    if (!sm || arb_set_str(parsed_mid, sm, parse_prec) != 0) {
        if (sm) flint_free(sm);
        arb_clear(mid_only); arb_clear(parsed_mid); arb_clear(diff_b);
        arb_clear(rad_b); arb_clear(parsed_rad);
        arf_clear(rad_arf); mag_clear(rad_mag);
        return -1;
    }

    /* Certified upper bound on sup_{v in x} |v - Decimal(sm)| */
    arb_sub(diff_b, x, parsed_mid, parse_prec);
    arb_get_mag(rad_mag, diff_b);

    char *sr = NULL;
    if (mag_is_zero(rad_mag)) {
        sr = (char *)flint_malloc(2);
        if (sr) { sr[0] = '0'; sr[1] = '\0'; }
        if (rad_mag_out) mag_zero(rad_mag_out);
    } else {
        arf_set_mag(rad_arf, rad_mag);
        arb_set_arf(rad_b, rad_arf); /* exact point ball [rad_mag, rad_mag] */
        arf_t try_arf;
        arb_t try_b;
        arf_init(try_arf); arb_init(try_b);
        arf_set(try_arf, rad_arf);
        int ok_rad = 0;
        for (int attempt = 0; attempt < 16; attempt++) {
            if (sr) { flint_free(sr); sr = NULL; }
            arb_set_arf(try_b, try_arf);
            sr = arb_get_str(try_b, 22, ARB_STR_NO_RADIUS);
            if (sr && arb_set_str(parsed_rad, sr, 256) == 0 && arb_ge(parsed_rad, rad_b)) {
                ok_rad = 1;
                if (rad_mag_out) arb_get_mag(rad_mag_out, parsed_rad);
                break;
            }
            /* Bump strictly upward by (1 + 1e-15) and retry */
            arf_mul_ui(try_arf, try_arf, 1000000001UL, 128, ARF_RND_CEIL);
            arf_div_ui(try_arf, try_arf, 1000000000UL, 128, ARF_RND_CEIL);
        }
        arf_clear(try_arf); arb_clear(try_b);
        if (!ok_rad) {
            if (sm) flint_free(sm);
            if (sr) flint_free(sr);
            arb_clear(mid_only); arb_clear(parsed_mid); arb_clear(diff_b);
            arb_clear(rad_b); arb_clear(parsed_rad);
            arf_clear(rad_arf); mag_clear(rad_mag);
            return -2;
        }
    }

    *sm_out = sm;
    *sr_out = sr;
    arb_clear(mid_only); arb_clear(parsed_mid); arb_clear(diff_b);
    arb_clear(rad_b); arb_clear(parsed_rad);
    arf_clear(rad_arf); mag_clear(rad_mag);
    return (sm && sr) ? 0 : -1;
}

/* Emit outward-rounded decimal midpoint + certified upper-bound radius for arb_t */
static void cj_arb_mid_rad(cjson_t *cj, const arb_t x, slong digits)
{
    char *sm = NULL, *sr = NULL;
    if (cj_format_arb_outward(&sm, &sr, NULL, x, digits) != 0) {
        cj->oom = 1;
        return;
    }
    cj_raw(cj, "[\"");
    cj_raw(cj, sm);
    cj_raw(cj, "\",\"");
    cj_raw(cj, sr);
    cj_raw(cj, "\"]");
    flint_free(sm);
    flint_free(sr);
}

/* Emit outward-rounded [re_mid, re_rad, im_mid, im_rad] for acb_t.
 * If lim_sq != NULL, also verifies that the SERIALIZED Euclidean radius satisfies
 * re_rad^2 + im_rad^2 < lim_sq (failing closed via cj->oom if exceeded). */
static void cj_acb_ball4_checked(cjson_t *cj, const acb_t z, slong digits, const mag_t lim_sq)
{
    char *s1 = NULL, *s2 = NULL, *s3 = NULL, *s4 = NULL;
    mag_t rr, ri, r2;
    mag_init(rr); mag_init(ri); mag_init(r2);
    if (cj_format_arb_outward(&s1, &s2, rr, acb_realref(z), digits) != 0 ||
        cj_format_arb_outward(&s3, &s4, ri, acb_imagref(z), digits) != 0) {
        if (s1) flint_free(s1);
        if (s2) flint_free(s2);
        if (s3) flint_free(s3);
        if (s4) flint_free(s4);
        mag_clear(rr); mag_clear(ri); mag_clear(r2);
        cj->oom = 1;
        return;
    }
    if (lim_sq != NULL) {
        mag_mul(rr, rr, rr);
        mag_mul(ri, ri, ri);
        mag_add(r2, rr, ri);
        if (mag_cmp(r2, lim_sq) >= 0) {
            flint_free(s1); flint_free(s2); flint_free(s3); flint_free(s4);
            mag_clear(rr); mag_clear(ri); mag_clear(r2);
            cj->oom = 1;
            return;
        }
    }
    cj_raw(cj, "[\"");
    cj_raw(cj, s1);
    cj_raw(cj, "\",\"");
    cj_raw(cj, s2);
    cj_raw(cj, "\",\"");
    cj_raw(cj, s3);
    cj_raw(cj, "\",\"");
    cj_raw(cj, s4);
    cj_raw(cj, "\"]");
    flint_free(s1); flint_free(s2); flint_free(s3); flint_free(s4);
    mag_clear(rr); mag_clear(ri); mag_clear(r2);
}

/* Emit [re_mid, im_mid] midpoint pair for hints */
static void cj_acb_mid2(cjson_t *cj, const acb_t z, slong digits)
{
    arb_t mr, mi;
    arb_init(mr); arb_init(mi);
    arb_set_arf(mr, arb_midref(acb_realref(z)));
    arb_set_arf(mi, arb_midref(acb_imagref(z)));
    char *s1 = arb_get_str(mr, digits, ARB_STR_NO_RADIUS);
    char *s2 = arb_get_str(mi, digits, ARB_STR_NO_RADIUS);
    cj_raw(cj, "[\"");
    cj_raw(cj, s1 ? s1 : "0");
    cj_raw(cj, "\",\"");
    cj_raw(cj, s2 ? s2 : "0");
    cj_raw(cj, "\"]");
    flint_free(s1); flint_free(s2);
    arb_clear(mr); arb_clear(mi);
}

static void cj_s1_trace(cjson_t *cj, const theta_cert_s1_trace_t *tr, const char *bound_mode)
{
    cj_printf(cj, "{\"bound\":\"%s\",\"J_seed\":%ld,\"J_init\":%ld,\"P_pc\":%ld,\"tau_start\":[",
              bound_mode ? bound_mode : "l1_n_minus_1", tr->J_seed, tr->J_init, tr->P_pc);
    cj_fmpq_str(cj, tr->tau_start_re);
    cj_raw(cj, ",");
    cj_fmpq_str(cj, tr->tau_start_im);
    cj_raw(cj, "],\"tau_end\":[");
    cj_fmpq_str(cj, tr->tau_end_re);
    cj_raw(cj, ",");
    cj_fmpq_str(cj, tr->tau_end_im);
    cj_raw(cj, "],\"steps\":[");
    for (slong i = 0; i < tr->n_steps; i++) {
        const theta_cert_step_t *st = &tr->steps[i];
        if (i > 0) cj_raw(cj, ",");
        cj_raw(cj, "{\"t_cur\":[");
        cj_fmpq_str(cj, st->t_cur_re);
        cj_raw(cj, ",");
        cj_fmpq_str(cj, st->t_cur_im);
        cj_raw(cj, "],\"t_nxt\":[");
        cj_fmpq_str(cj, st->t_nxt_re);
        cj_raw(cj, ",");
        cj_fmpq_str(cj, st->t_nxt_im);
        cj_raw(cj, "],\"rho\":");
        cj_fmpq_str(cj, st->rho);
        cj_raw(cj, ",\"delta\":");
        cj_fmpq_str(cj, st->delta);
        cj_printf(cj, ",\"N_use\":%ld,\"j_top\":%ld,\"J_act_top\":%ld,\"max_ratio\":%.12g}",
                  st->N_use, st->j_top, st->J_act_top, cj_safe_double(st->max_ratio));
    }
    cj_raw(cj, "]}");
}

static void cj_node_record(
    cjson_t *cj,
    slong k_idx,
    const fmpq_t zeta_k,          /* NULL for direct M=1 */
    const fmpq_mat_t X_k,
    const fmpq_mat_t Y_k,
    const fmpq *u_k,
    const fmpq *w_k,
    const fmpq *t_k,
    const theta_node_voronoi_t *nv,
    const theta_cert_s1_trace_t *tr,
    acb_srcptr hints_0,
    acb_srcptr hints_z,
    slong J_seed,
    slong J_hi,
    slong P_hi,
    slong hint_digits)
{
    const slong s = nv->s;
    const slong n_cosets = nv->n_cosets;
    const int is_shifted = (u_k != NULL && t_k != NULL && hints_z != NULL);

    cj_printf(cj, "{\"k\":%ld,\"zeta\":", k_idx);
    if (zeta_k != NULL) cj_fmpq_str(cj, zeta_k);
    else cj_raw(cj, "\"0\"");

    cj_raw(cj, ",\"X_k\":"); cj_fmpq_mat(cj, X_k);
    cj_raw(cj, ",\"Y_k\":"); cj_fmpq_mat(cj, Y_k);
    if (is_shifted) {
        cj_raw(cj, ",\"u_k\":"); cj_fmpq_vec(cj, u_k, s);
        cj_raw(cj, ",\"w_k\":"); cj_fmpq_vec(cj, w_k, s);
        cj_raw(cj, ",\"t_k\":"); cj_fmpq_vec(cj, t_k, s);
    }
    cj_raw(cj, ",\"voronoi\":{\"vr\":");
    cj_fmpz_mat(cj, nv->vr, nv->n_vr);
    cj_raw(cj, ",\"v0_0_doubled\":");
    cj_fmpz_mat(cj, nv->v0_0_doubled, n_cosets);
    cj_raw(cj, ",\"d0\":");
    cj_fmpq_vec(cj, nv->d0, n_cosets);
    cj_raw(cj, ",\"gap_0\":");
    cj_fmpq_str(cj, nv->gap_0);
    cj_raw(cj, ",\"gap_0_per_coset\":");
    cj_fmpq_vec(cj, nv->gap_0_per_coset, n_cosets);
    if (is_shifted) {
        cj_raw(cj, ",\"v0_z_doubled\":");
        cj_fmpz_mat(cj, nv->v0_z_doubled, n_cosets);
        cj_raw(cj, ",\"dz\":");
        cj_fmpq_vec(cj, nv->dz, n_cosets);
        cj_raw(cj, ",\"gap_z\":");
        cj_fmpq_str(cj, nv->gap_z);
        cj_raw(cj, ",\"gap_z_per_coset\":");
        cj_fmpq_vec(cj, nv->gap_z_per_coset, n_cosets);
    }
    cj_raw(cj, "},\"stage1\":");
    cj_s1_trace(cj, tr, "parseval_l2_7_10");

    cj_printf(cj, ",\"stage2\":{\"J_seed\":%ld,\"J_hi\":%ld,\"P_hi\":%ld,\"hints_0\":[",
              J_seed, J_hi, P_hi);
    for (slong j = 0; j <= J_seed; j++) {
        if (j > 0) cj_raw(cj, ",");
        cj_raw(cj, "[");
        for (slong a = 0; a < n_cosets; a++) {
            if (a > 0) cj_raw(cj, ",");
            cj_acb_mid2(cj, hints_0 + j * n_cosets + a, hint_digits);
        }
        cj_raw(cj, "]");
    }
    cj_raw(cj, "]");
    if (is_shifted) {
        cj_raw(cj, ",\"hints_z\":[");
        for (slong j = 0; j <= J_seed; j++) {
            if (j > 0) cj_raw(cj, ",");
            cj_raw(cj, "[");
            for (slong a = 0; a < n_cosets; a++) {
                if (a > 0) cj_raw(cj, ",");
                cj_acb_mid2(cj, hints_z + j * n_cosets + a, hint_digits);
            }
            cj_raw(cj, "]");
        }
        cj_raw(cj, "]");
    }
    cj_raw(cj, "}}");
}

static double cert_now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static double cert_fmpq_down(const fmpq_t q)
{
    arb_t a; arf_t lb;
    arb_init(a); arf_init(lb);
    arb_set_fmpq(a, q, 64);
    arb_get_lbound_arf(lb, a, 64);
    double v = arf_get_d(lb, ARF_RND_DOWN);
    arb_clear(a); arf_clear(lb);
    return v;
}

static slong cert_input_bits(const theta_input_t *in)
{
    slong mx = 1;
    for (slong i = 0; i < in->s; i++) {
        for (slong j = 0; j < in->s; j++) {
            slong bx = fmpz_bits(fmpq_numref(fmpq_mat_entry(in->X, i, j))) +
                       fmpz_bits(fmpq_denref(fmpq_mat_entry(in->X, i, j)));
            slong by = fmpz_bits(fmpq_numref(fmpq_mat_entry(in->Y, i, j))) +
                       fmpz_bits(fmpq_denref(fmpq_mat_entry(in->Y, i, j)));
            if (bx > mx) mx = bx;
            if (by > mx) mx = by;
        }
        if (in->has_shift) {
            slong bu = fmpz_bits(fmpq_numref(in->u + i)) + fmpz_bits(fmpq_denref(in->u + i));
            slong bw = fmpz_bits(fmpq_numref(in->w + i)) + fmpz_bits(fmpq_denref(in->w + i));
            if (bu > mx) mx = bu;
            if (bw > mx) mx = bw;
        }
    }
    return mx;
}

static int cert_run_s1_trace(
    acb_ptr *h0_ptr,
    acb_ptr *hz_ptr,
    slong *J_seed_out,
    slong *P_sign_out,
    theta_cert_s1_trace_t *tr_out,
    const fmpq_mat_t X_k,
    const fmpq_mat_t Y_k,
    const fmpq *u_k,
    const theta_node_voronoi_t *nv,
    double gap_d,
    slong L_bits,
    slong B_bits,
    uint64_t seed,
    theta_stage1_cert_t *cert_out,
    theta_doubling_stats_t *stats)
{
    const slong s = nv->s;
    const slong n_cosets = nv->n_cosets;
    const int is_shifted = (u_k != NULL && hz_ptr != NULL);

    slong J_seed = (slong)ceil(log2(fmax(2.0, 0.26 * (double)(s + 6) / gap_d)));
    if (J_seed < 1) J_seed = 1;
    slong dmax_bits = 0;
    if (!fmpq_is_zero(nv->d_max_0)) {
        slong b = (slong)fmpz_bits(fmpq_numref(nv->d_max_0)) - (slong)fmpz_bits(fmpq_denref(nv->d_max_0)) + 2;
        if (b > dmax_bits) dmax_bits = b;
    }
    if (is_shifted && !fmpq_is_zero(nv->d_max_z)) {
        slong b = (slong)fmpz_bits(fmpq_numref(nv->d_max_z)) - (slong)fmpz_bits(fmpq_denref(nv->d_max_z)) + 2;
        if (b > dmax_bits) dmax_bits = b;
    }
    slong P_pc = (dmax_bits <= 8 && J_seed <= 16) ? 64 : (dmax_bits + 2 * J_seed + 64);

    for (int esc = 0; esc < 4; esc++) {
        slong J_init = (slong)ceil(log2(fmax(2.0, 0.26 * (double)(P_pc + s + 24) / gap_d)));
        if (J_init < J_seed) J_init = J_seed;

        acb_ptr h0 = _acb_vec_init((J_seed + 1) * n_cosets);
        acb_ptr hz = is_shifted ? _acb_vec_init((J_seed + 1) * n_cosets) : NULL;
        theta_stage1_cert_t c;
        memset(&c, 0, sizeof(c));
        int rc = theta_stage1_stream_pc_sign_lock_trace(
            h0, hz, X_k, Y_k, u_k, nv, J_seed, J_init, P_pc, L_bits, B_bits,
            seed + (uint64_t)esc * 0x9E3779B9ULL, &c, tr_out, stats);
        if (rc == 0 && c.inv3_certified) {
            *h0_ptr = h0;
            if (is_shifted) *hz_ptr = hz;
            *J_seed_out = J_seed;
            *P_sign_out = P_pc;
            if (cert_out) *cert_out = c;
            return 0;
        }
        _acb_vec_clear(h0, (J_seed + 1) * n_cosets);
        if (hz) _acb_vec_clear(hz, (J_seed + 1) * n_cosets);
        P_pc = (P_pc * 3) / 2 + 16;
    }
    return -1;
}

static void emit_header_and_stage0(
    cjson_t *cj,
    const theta_input_t *in,
    const theta_stage0_t *st,
    const theta_perturb_t *pt,     /* NULL when M = 1 */
    const theta_params_t *pm,      /* NULL when M = 1 */
    slong M_nodes,
    slong out_digits)
{
    const slong s = in->s;
    const slong n_cosets = st->n_cosets;
    cj_printf(cj,
              "{\"format\":\"libthetasolver-cert-v1\",\"version\":\"%s\","
              "\"s\":%ld,\"B\":%ld,\"shifted\":%s,\"M_nodes\":%ld,",
              THETA_SOLVER_VERSION_STRING, s, in->B,
              in->has_shift ? "true" : "false", M_nodes);

    cj_raw(cj, "\"input\":{\"X\":"); cj_fmpq_mat(cj, in->X);
    cj_raw(cj, ",\"Y\":"); cj_fmpq_mat(cj, in->Y);
    if (in->has_shift) {
        cj_raw(cj, ",\"u\":"); cj_fmpq_vec(cj, in->u, s);
        cj_raw(cj, ",\"w\":"); cj_fmpq_vec(cj, in->w, s);
    }
    cj_raw(cj, "},\"stage0\":{\"U\":");
    cj_fmpz_mat(cj, st->U, s);
    cj_raw(cj, ",\"U_inv\":");
    cj_fmpz_mat(cj, st->U_inv, s);
    cj_raw(cj, ",\"X_red\":");
    cj_fmpq_mat(cj, st->X_red);
    cj_raw(cj, ",\"Y_red\":");
    cj_fmpq_mat(cj, st->Y_red);
    cj_raw(cj, ",\"red_to_orig\":[");
    for (slong a = 0; a < n_cosets; a++) {
        if (a > 0) cj_raw(cj, ",");
        cj_printf(cj, "%lu", (unsigned long)st->red_to_orig[a]);
    }
    cj_raw(cj, "]");
    if (st->has_shift) {
        cj_raw(cj, ",\"m_qp\":"); cj_fmpz_vec(cj, st->m_qp, s);
        cj_raw(cj, ",\"k_qp\":"); cj_fmpz_vec(cj, st->k_qp, s);
        cj_raw(cj, ",\"u_prime\":"); cj_fmpq_vec(cj, st->u_prime, s);
        cj_raw(cj, ",\"w_prime\":"); cj_fmpq_vec(cj, st->w_prime, s);
        cj_raw(cj, ",\"t_prime\":"); cj_fmpq_vec(cj, st->t_prime, s);
        cj_raw(cj, ",\"phi_qp_exp\":"); cj_fmpq_str(cj, st->phi_qp_exp);
    }
    cj_raw(cj, ",\"d0_red\":"); cj_fmpq_vec(cj, st->d0, n_cosets);
    if (st->has_shift) {
        cj_raw(cj, ",\"dz_red\":"); cj_fmpq_vec(cj, st->dz, n_cosets);
    }
    if (M_nodes > 1) {
        cj_raw(cj, ",\"base_voronoi\":{\"vr\":");
        cj_fmpz_mat(cj, st->vr, st->n_vr);
        cj_raw(cj, ",\"v0_0_doubled\":");
        cj_fmpz_mat(cj, st->v0_0_doubled, n_cosets);
        if (st->has_shift) {
            cj_raw(cj, ",\"v0_z_doubled\":");
            cj_fmpz_mat(cj, st->v0_z_doubled, n_cosets);
        }
        cj_raw(cj, "}");
    }
    cj_raw(cj, ",\"L_W_hat\":"); cj_fmpq_mat(cj, st->L_W_hat);
    cj_raw(cj, ",\"W_unit_hat\":"); cj_fmpq_mat(cj, st->W_unit_hat);
    cj_raw(cj, ",\"mu_sq\":"); cj_arb_mid_rad(cj, st->mu_sq, 40);
    if (pt != NULL && pm != NULL) {
        cj_raw(cj, ",\"perturb\":{\"Delta_X\":"); cj_fmpq_mat(cj, pt->Delta_X);
        cj_raw(cj, ",\"Delta_Y\":"); cj_fmpq_mat(cj, pt->Delta_Y);
        if (st->has_shift) {
            cj_raw(cj, ",\"Delta_u\":"); cj_fmpq_vec(cj, pt->Delta_u, s);
            cj_raw(cj, ",\"Delta_w\":"); cj_fmpq_vec(cj, pt->Delta_w, s);
        }
        cj_raw(cj, "},\"chebyshev\":{\"M\":");
        cj_printf(cj, "%ld,\"cheb_err_ub\":", pm->M);
        cj_arb_mid_rad(cj, pm->cheb_err_ub, 30);
        cj_raw(cj, ",\"zeta_nodes\":");
        cj_fmpq_vec(cj, pm->zeta_nodes, pm->M);
        cj_raw(cj, ",\"bary_w0\":[");
        slong bary_digits = (slong)ceil((double)(pm->P_hi + 32) * 0.3010299956639812) + 8;
        if (bary_digits < out_digits) bary_digits = out_digits;
        for (slong k = 0; k < pm->M; k++) {
            if (k > 0) cj_raw(cj, ",");
            cj_arb_mid_rad(cj, pm->bary_w0 + k, bary_digits);
        }
        cj_raw(cj, "]}");
    }
    cj_raw(cj, "}");
}

static void emit_output_balls(cjson_t *cj, const theta_output_t *out, slong B, slong out_digits)
{
    mag_t lim_sq;
    mag_init(lim_sq);
    mag_set_ui_2exp_si(lim_sq, 1, -2 * B);

    cj_raw(cj, ",\"output\":{\"g\":[");
    for (slong a = 0; a < out->n_cosets; a++) {
        if (a > 0) cj_raw(cj, ",");
        cj_acb_ball4_checked(cj, out->g + a, out_digits, lim_sq);
    }
    cj_raw(cj, "],\"theta_tilde\":[");
    for (slong a = 0; a < out->n_cosets; a++) {
        if (a > 0) cj_raw(cj, ",");
        cj_acb_ball4_checked(cj, out->theta_tilde + a, out_digits, lim_sq);
    }
    mag_clear(lim_sq);
    cj_printf(cj, "],\"max_log2_rad_g\":%.3f,\"max_log2_rad_tilde\":%.3f}}",
              cj_safe_double(out->diag.max_out_log2_rad_g),
              cj_safe_double(out->diag.max_out_log2_rad_tilde));
}

static void emit_aux_shift_section(
    cjson_t *cj,
    const theta_aux_shift_cert_t *ac,
    slong hint_digits)
{
    const slong s = ac->s;
    const slong n_cosets = ac->n_cosets;
    cj_printf(cj,
              ",\"aux_shift\":{\"is_unshifted_z\":%s,\"n_active\":%d,\"active_ms\":[",
              ac->is_unshifted_z ? "true" : "false", ac->n_active);
    for (int k = 0; k < ac->n_active; k++) {
        if (k > 0) cj_raw(cj, ",");
        cj_printf(cj, "%d", ac->active_ms[k]);
    }
    cj_printf(cj, "],\"J_seed\":%ld,\"J_hi\":%ld,\"P_hi\":%ld,",
              ac->J_seed, ac->J_hi, ac->P_hi);

    /* Base Stage-0 Voronoi witnesses so verifier checks d0_red/dz_red with zero Stage-0 trust */
    cj_raw(cj, "\"base_voronoi\":{\"vr\":");
    cj_fmpz_mat(cj, ac->st.vr, ac->st.n_vr);
    cj_raw(cj, ",\"v0_0_doubled\":");
    cj_fmpz_mat(cj, ac->st.v0_0_doubled, n_cosets);
    if (ac->st.has_shift) {
        cj_raw(cj, ",\"v0_z_doubled\":");
        cj_fmpz_mat(cj, ac->st.v0_z_doubled, n_cosets);
    }
    cj_raw(cj, "},\"slots\":[");
    for (int k = 0; k < ac->n_active; k++) {
        if (k > 0) cj_raw(cj, ",");
        const theta_node_voronoi_t *nv = &ac->nv_slot[k];
        cj_printf(cj, "{\"slot\":%d,\"m_id\":%d,\"t_m\":", k, ac->active_ms[k]);
        cj_fmpq_vec(cj, ac->t_slot[k], s);
        cj_raw(cj, ",\"u_m\":");
        cj_fmpq_vec(cj, ac->u_slot[k], s);
        cj_raw(cj, ",\"voronoi\":{\"vr\":");
        cj_fmpz_mat(cj, nv->vr, nv->n_vr);
        cj_raw(cj, ",\"v0_z_doubled\":");
        cj_fmpz_mat(cj, nv->v0_z_doubled, n_cosets);
        cj_raw(cj, ",\"dz\":");
        cj_fmpq_vec(cj, nv->dz, n_cosets);
        cj_raw(cj, ",\"gap_z\":");
        cj_fmpq_str(cj, nv->gap_z);
        cj_raw(cj, ",\"gap_z_per_coset\":");
        cj_fmpq_vec(cj, nv->gap_z_per_coset, n_cosets);
        cj_raw(cj, "},\"hints\":[");
        for (slong j = 0; j <= ac->J_seed; j++) {
            if (j > 0) cj_raw(cj, ",");
            cj_raw(cj, "[");
            for (slong a = 0; a < n_cosets; a++) {
                if (a > 0) cj_raw(cj, ",");
                cj_acb_mid2(cj, ac->hints_s1[k] + j * n_cosets + a, hint_digits);
            }
            cj_raw(cj, "]");
        }
        cj_raw(cj, "]}");
    }
    cj_raw(cj, "],\"stage1\":");
    cj_s1_trace(cj, &ac->trace, "l1_n_minus_1");
    cj_raw(cj, "}");
}

static int cert_emit_aux_shift(
    theta_output_t *out,
    char **cert_json_out,
    const theta_input_t *in,
    const theta_opts_t *opts,
    slong out_digits,
    slong hint_digits)
{
    theta_aux_shift_cert_t ac;
    theta_aux_shift_cert_init(&ac, in->s);
    int rc = theta_solve_aux_shift_capture(out, &ac, in, opts);
    if (rc != 0) {
        theta_aux_shift_cert_clear(&ac);
        return rc;
    }

    cjson_t cj;
    cj_init(&cj, 32768);
    emit_header_and_stage0(&cj, in, &ac.st, NULL, NULL, 1, out_digits);
    emit_aux_shift_section(&cj, &ac, hint_digits);
    emit_output_balls(&cj, out, in->B, out_digits);
    if (cj.oom) {
        free(cj.buf);
        *cert_json_out = NULL;
        theta_aux_shift_cert_clear(&ac);
        return -5;
    }
    *cert_json_out = cj.buf;

    theta_aux_shift_cert_clear(&ac);
    return 0;
}

int theta_solve_emit_cert_json(
    theta_output_t *out,
    char **cert_json_out,
    const theta_input_t *in,
    const theta_opts_t *opts_in)
{
    if (!out || !cert_json_out || !in) return -1;
    *cert_json_out = NULL;
    if (in->s < 1 || in->s > THETA_MAX_RANK ||
        in->B < 1 || in->B > THETA_MAX_PREC_BITS ||
        out->s != in->s)
        return -1;
    if (in->has_shift && (in->u == NULL || in->w == NULL))
        return -1;

    double t_all = cert_now_ms();
    theta_opts_t opts;
    if (opts_in) opts = *opts_in;
    else theta_opts_default(&opts);

    const slong s = in->s;
    const slong n_cosets = WORD(1) << s;
    const slong B = in->B;
    const slong L_bits = cert_input_bits(in);
    const slong out_digits = (slong)ceil((double)(B + 32) * 0.3010299956639812) + 6;
    const slong hint_digits = 28;

    /* 0. Explicit Algorithm A.5 (M = 1) proof-carrying certificate */
    if (opts.mode == THETA_MODE_AUX_SHIFT) {
        return cert_emit_aux_shift(out, cert_json_out, in, &opts, out_digits, hint_digits);
    }

    double t0_start = cert_now_ms();
    theta_stage0_t st;
    theta_stage0_init(&st, s);
    int rc0 = theta_stage0_prepare(&st, in, 0);
    double t0_ms = cert_now_ms() - t0_start;
    if (rc0 != 0) {
        theta_stage0_clear(&st);
        return -10 + rc0;
    }

    /* 1. Try Direct Tie-Free (M = 1) when requested/eligible */
    const int try_direct = (opts.mode == THETA_MODE_DIRECT_TIEFREE ||
                            opts.mode == THETA_MODE_STREAM_PC);
    if (try_direct) {
        theta_node_voronoi_t nv;
        theta_node_voronoi_init(&nv, s);
        if (theta_node_voronoi_compute_ex(&nv, st.Y_red, st.has_shift ? st.t_prime : NULL,
                                          opts.voronoi_backend) == 0 &&
            ((s <= 8) ? theta_verify_node_voronoi_cert(&nv, st.Y_red, st.has_shift ? st.t_prime : NULL)
                      : theta_verify_node_voronoi_cert_given_vr(&nv, st.Y_red, st.has_shift ? st.t_prime : NULL)) == 0) {
            double g0 = cert_fmpq_down(nv.gap_0);
            double gz = cert_fmpq_down(nv.gap_z);
            double gap_d = st.has_shift ? fmin(g0, gz) : g0;
            if (gap_d > 1e-12) {
                double t1_start = cert_now_ms();
                acb_ptr h0 = NULL, hz = NULL;
                slong J_seed = 0, P_sign = 0;
                theta_stage1_cert_t c1;
                memset(&c1, 0, sizeof(c1));
                theta_cert_s1_trace_t tr;
                theta_cert_s1_trace_init(&tr);
                theta_doubling_stats_t dstats = {0, 0, 0};

                if (cert_run_s1_trace(&h0, st.has_shift ? &hz : NULL,
                                      &J_seed, &P_sign, &tr,
                                      st.X_red, st.Y_red, st.has_shift ? st.u_prime : NULL,
                                      &nv, gap_d, L_bits, B, opts.seed, &c1, &dstats) == 0) {
                    double t1_ms = cert_now_ms() - t1_start;
                    double t2_start = cert_now_ms();
                    slong J_hi = (slong)ceil(log2(fmax(2.0, 0.23 * (double)(B + s + 32) / gap_d)));
                    if (J_hi < J_seed) J_hi = J_seed;
                    slong P_hi = B + 4 * J_hi + 2 * s + 64;

                    acb_ptr g0_res = _acb_vec_init(n_cosets);
                    acb_ptr gz_res = st.has_shift ? _acb_vec_init(n_cosets) : NULL;
                    fmpz *e_k0 = _fmpz_vec_init(n_cosets);
                    arb_ptr m_k0 = _arb_vec_init(n_cosets);
                    int ok = 0;
                    for (int esc = 0; esc < 4; esc++) {
                        int k0_cached = 0;
                        if (theta_stage2_scalar_pass_cached(
                                g0_res, gz_res, e_k0, m_k0, &k0_cached,
                                st.X_red, st.Y_red,
                                st.has_shift ? st.u_prime : NULL, &nv,
                                h0, hz, J_seed, J_hi, P_hi, L_bits, B, &dstats) == 0 &&
                            theta_stage2_finalize_output_cached(
                                out, st.has_shift ? gz_res : g0_res,
                                &st, in, NULL,
                                k0_cached ? e_k0 : NULL,
                                k0_cached ? m_k0 : NULL,
                                P_hi, B) == 0) {
                            ok = 1;
                            break;
                        }
                        P_hi += B / 2 + 128 + 4 * J_hi;
                    }
                    _fmpz_vec_clear(e_k0, n_cosets);
                    _arb_vec_clear(m_k0, n_cosets);
                    double t2_ms = cert_now_ms() - t2_start;

                    if (ok) {
                        out->diag.mode_used = THETA_MODE_STREAM_PC;
                        out->diag.trials = 1;
                        out->diag.M_nodes = 1;
                        out->diag.max_J_seed = J_seed;
                        out->diag.max_J_hi = J_hi;
                        out->diag.P_sign_used = P_sign;
                        out->diag.P_hi_used = P_hi;
                        out->diag.stage1_arc_evals = c1.arc_evals;
                        out->diag.stage1_buf_bytes = c1.stage1_buf_bytes;
                        out->diag.min_gap_0 = g0;
                        out->diag.min_gap_z = gz;
                        out->diag.max_bh_ratio = c1.max_bh_ratio;
                        out->diag.time_stage0_ms = t0_ms;
                        out->diag.time_stage1_ms = t1_ms;
                        out->diag.time_stage2_ms = t2_ms;
                        out->diag.time_total_ms = cert_now_ms() - t_all;
                        out->diag.dbl_stats = dstats;

                        cjson_t cj;
                        cj_init(&cj, 16384);
                        emit_header_and_stage0(&cj, in, &st, NULL, NULL, 1, out_digits);
                        cj_raw(&cj, ",\"nodes\":[");
                        cj_node_record(&cj, 0, NULL, st.X_red, st.Y_red,
                                       st.has_shift ? st.u_prime : NULL,
                                       st.has_shift ? st.w_prime : NULL,
                                       st.has_shift ? st.t_prime : NULL,
                                       &nv, &tr, h0, hz, J_seed, J_hi, P_hi, hint_digits);
                        cj_raw(&cj, "]");
                        emit_output_balls(&cj, out, B, out_digits);
                        if (cj.oom) { free(cj.buf); *cert_json_out = NULL; }
                        else *cert_json_out = cj.buf;

                        _acb_vec_clear(g0_res, n_cosets);
                        if (gz_res) _acb_vec_clear(gz_res, n_cosets);
                        _acb_vec_clear(h0, (J_seed + 1) * n_cosets);
                        if (hz) _acb_vec_clear(hz, (J_seed + 1) * n_cosets);
                        theta_cert_s1_trace_clear(&tr);
                        theta_node_voronoi_clear(&nv);
                        theta_stage0_clear(&st);
                        return cj.oom ? -5 : 0;
                    }
                    _acb_vec_clear(g0_res, n_cosets);
                    if (gz_res) _acb_vec_clear(gz_res, n_cosets);
                    _acb_vec_clear(h0, (J_seed + 1) * n_cosets);
                    if (hz) _acb_vec_clear(hz, (J_seed + 1) * n_cosets);
                }
                theta_cert_s1_trace_clear(&tr);
            }
        }
        theta_node_voronoi_clear(&nv);
        /* Hybrid canonical M = 1 fallback for --stream-pc / --direct on tied/vanishing inputs */
        if (cert_emit_aux_shift(out, cert_json_out, in, &opts, out_digits, hint_digits) == 0) {
            theta_stage0_clear(&st);
            return 0;
        }
    }

    /* 2. Full Algorithm A.4 Zero-Error Las Vegas Perturbed Chebyshev Loop with Trace Capture */
    theta_rng_t rng;
    theta_rng_seed(&rng, opts.seed);
    slong B_draw = 64 + 4 * s + (slong)ceil(log2((double)(B + 16)));
    slong P_hi = B + 12 * s + 192;

    theta_params_t pm;
    theta_params_init(&pm);
    if (theta_params_build(&pm, s, B, st.mu_sq, B_draw, P_hi) != 0) {
        theta_params_clear(&pm);
        theta_stage0_clear(&st);
        return -15;
    }
    const slong M = pm.M;
    if (M <= 0 || M > WORD_MAX / n_cosets) {
        theta_params_clear(&pm);
        theta_stage0_clear(&st);
        return -15;
    }
    int max_trials = (opts.max_trials > 0) ? opts.max_trials : 16;

    for (int trial = 1; trial <= max_trials; trial++) {
        theta_perturb_t pt;
        theta_perturb_init(&pt, s, st.has_shift);
        int inv1_ok = 0;
        for (int dr = 0; dr < 16; dr++) {
            if (theta_perturb_draw_and_certify(&pt, &st, &rng, B_draw) == 0) {
                inv1_ok = 1;
                break;
            }
        }
        if (!inv1_ok) { theta_perturb_clear(&pt); continue; }

        theta_node_voronoi_t *nvs = (theta_node_voronoi_t *)calloc((size_t)M, sizeof(theta_node_voronoi_t));
        theta_cert_s1_trace_t *trs = (theta_cert_s1_trace_t *)calloc((size_t)M, sizeof(theta_cert_s1_trace_t));
        fmpq_mat_t *X_ks = (fmpq_mat_t *)calloc((size_t)M, sizeof(fmpq_mat_t));
        fmpq_mat_t *Y_ks = (fmpq_mat_t *)calloc((size_t)M, sizeof(fmpq_mat_t));
        fmpq **u_ks = (fmpq **)calloc((size_t)M, sizeof(fmpq *));
        fmpq **w_ks = (fmpq **)calloc((size_t)M, sizeof(fmpq *));
        fmpq **t_ks = (fmpq **)calloc((size_t)M, sizeof(fmpq *));
        acb_ptr *h0_arr = (acb_ptr *)calloc((size_t)M, sizeof(acb_ptr));
        acb_ptr *hz_arr = (acb_ptr *)calloc((size_t)M, sizeof(acb_ptr));
        slong *J_seeds = (slong *)calloc((size_t)M, sizeof(slong));
        slong *J_his   = (slong *)calloc((size_t)M, sizeof(slong));
        slong *P_signs = (slong *)calloc((size_t)M, sizeof(slong));
        if (!nvs || !trs || !X_ks || !Y_ks || !u_ks || !w_ks || !t_ks ||
            !h0_arr || !hz_arr || !J_seeds || !J_his || !P_signs) {
            free(nvs); free(trs); free(X_ks); free(Y_ks);
            free(u_ks); free(w_ks); free(t_ks);
            free(h0_arr); free(hz_arr);
            free(J_seeds); free(J_his); free(P_signs);
            theta_perturb_clear(&pt);
            theta_params_clear(&pm);
            theta_stage0_clear(&st);
            return -5;
        }

        for (slong k = 0; k < M; k++) {
            theta_node_voronoi_init(&nvs[k], s);
            theta_cert_s1_trace_init(&trs[k]);
            fmpq_mat_init(X_ks[k], s, s);
            fmpq_mat_init(Y_ks[k], s, s);
            if (st.has_shift) {
                u_ks[k] = _fmpq_vec_init(s);
                w_ks[k] = _fmpq_vec_init(s);
                t_ks[k] = _fmpq_vec_init(s);
            }
        }

        double t1_start = cert_now_ms();
        int trial_ok = 1;
        theta_doubling_stats_t dstats = {0, 0, 0};

        for (slong k = 0; k < M && trial_ok; k++) {
            if (theta_perturb_build_node(X_ks[k], Y_ks[k], u_ks[k], w_ks[k], t_ks[k],
                                         &st, &pt, pm.zeta_nodes + k) != 0 ||
                theta_node_voronoi_compute_ex(&nvs[k], Y_ks[k], t_ks[k], opts.voronoi_backend) != 0 ||
                ((s <= 8) ? theta_verify_node_voronoi_cert(&nvs[k], Y_ks[k], t_ks[k])
                          : theta_verify_node_voronoi_cert_given_vr(&nvs[k], Y_ks[k], t_ks[k])) != 0) {
                trial_ok = 0;
                break;
            }
            double g0 = cert_fmpq_down(nvs[k].gap_0);
            double gz = cert_fmpq_down(nvs[k].gap_z);
            double gap_k = st.has_shift ? fmin(g0, gz) : g0;
            arb_t g0_a, gz_a;
            arb_init(g0_a); arb_init(gz_a);
            arb_set_fmpq(g0_a, nvs[k].gap_0, 128);
            int inv2_ok = arb_is_positive(g0_a) && arb_ge(g0_a, pm.delta_floor);
            if (inv2_ok && st.has_shift) {
                arb_set_fmpq(gz_a, nvs[k].gap_z, 128);
                inv2_ok = arb_is_positive(gz_a) && arb_ge(gz_a, pm.delta_floor);
            }
            arb_clear(g0_a); arb_clear(gz_a);
            if (!inv2_ok || !(gap_k > 0.0) || !isfinite(gap_k)) {
                trial_ok = 0;
                break;
            }
            theta_stage1_cert_t ck;
            memset(&ck, 0, sizeof(ck));
            if (cert_run_s1_trace(&h0_arr[k], st.has_shift ? &hz_arr[k] : NULL,
                                  &J_seeds[k], &P_signs[k], &trs[k],
                                  X_ks[k], Y_ks[k], u_ks[k], &nvs[k], gap_k, L_bits, B,
                                  opts.seed ^ ((uint64_t)trial << 32) ^ (uint64_t)k,
                                  &ck, &dstats) != 0) {
                trial_ok = 0;
                break;
            }
            slong jh = (slong)ceil(log2(fmax(2.0, 0.23 * (double)(B + pm.g_lam + s + 32) / gap_k)));
            if (jh < J_seeds[k]) jh = J_seeds[k];
            J_his[k] = jh;
        }
        double t1_ms = cert_now_ms() - t1_start;

        double t2_start = cert_now_ms();
        int stage2_ok = 0;
        slong P_hi_cur = P_hi;
        if (trial_ok) {
            slong max_Jhi = 0;
            for (slong k = 0; k < M; k++) if (J_his[k] > max_Jhi) max_Jhi = J_his[k];
            if (P_hi_cur < B + 6 * max_Jhi + 4 * s + pm.g_lam + 64)
                P_hi_cur = B + 6 * max_Jhi + 4 * s + pm.g_lam + 64;

            for (int esc2 = 0; esc2 < 4 && !stage2_ok; esc2++) {
                if (pm.P_hi < P_hi_cur) {
                    if (theta_params_build(&pm, s, B, st.mu_sq, B_draw, P_hi_cur) != 0 || pm.M != M)
                        break;
                }
                acb_ptr H_nodes = _acb_vec_init(M * n_cosets);
                int s2_ok = 1;
                for (slong k = 0; k < M && s2_ok; k++) {
                    acb_ptr g0_k = _acb_vec_init(n_cosets);
                    acb_ptr gz_k = st.has_shift ? _acb_vec_init(n_cosets) : NULL;
                    acb_ptr c_cent = _acb_vec_init(n_cosets);
                    if (theta_stage2_scalar_pass(g0_k, gz_k, X_ks[k], Y_ks[k], u_ks[k],
                                                 &nvs[k], h0_arr[k], hz_arr[k],
                                                 J_seeds[k], J_his[k], P_hi_cur,
                                                 L_bits, B, &dstats) != 0) {
                        s2_ok = 0;
                    } else {
                        theta_stage2_centered_factor(c_cent, &st, &pt, pm.zeta_nodes + k,
                                                     Y_ks[k], t_ks[k], &nvs[k], P_hi_cur);
                        acb_srcptr gu = st.has_shift ? gz_k : g0_k;
                        for (slong a = 0; a < n_cosets; a++)
                            acb_mul(H_nodes + k * n_cosets + a, c_cent + a, gu + a, P_hi_cur);
                    }
                    _acb_vec_clear(c_cent, n_cosets);
                    _acb_vec_clear(g0_k, n_cosets);
                    if (gz_k) _acb_vec_clear(gz_k, n_cosets);
                }
                if (s2_ok) {
                    acb_ptr g_red = _acb_vec_init(n_cosets);
                    acb_t term_b; acb_init(term_b);
                    for (slong a = 0; a < n_cosets; a++) {
                        acb_zero(g_red + a);
                        for (slong k = 0; k < M; k++) {
                            acb_mul_arb(term_b, H_nodes + k * n_cosets + a, pm.bary_w0 + k, P_hi_cur);
                            acb_add(g_red + a, g_red + a, term_b, P_hi_cur);
                        }
                    }
                    acb_clear(term_b);
                    if (theta_stage2_finalize_output(out, g_red, &st, in, pm.cheb_err_ub, P_hi_cur, B) == 0)
                        stage2_ok = 1;
                    _acb_vec_clear(g_red, n_cosets);
                }
                _acb_vec_clear(H_nodes, M * n_cosets);
                if (!stage2_ok) P_hi_cur += B / 2 + 128 + 6 * max_Jhi;
            }
        }
        double t2_ms = cert_now_ms() - t2_start;

        if (trial_ok && stage2_ok) {
            out->diag.mode_used = THETA_MODE_STREAM_PC;
            out->diag.trials = trial;
            out->diag.M_nodes = M;
            out->diag.P_hi_used = P_hi_cur;
            out->diag.time_stage0_ms = t0_ms;
            out->diag.time_stage1_ms = t1_ms;
            out->diag.time_stage2_ms = t2_ms;
            out->diag.time_total_ms = cert_now_ms() - t_all;
            out->diag.dbl_stats = dstats;

            cjson_t cj;
            cj_init(&cj, 65536);
            emit_header_and_stage0(&cj, in, &st, &pt, &pm, M, out_digits);
            cj_raw(&cj, ",\"nodes\":[");
            for (slong k = 0; k < M; k++) {
                if (k > 0) cj_raw(&cj, ",");
                cj_node_record(&cj, k, pm.zeta_nodes + k, X_ks[k], Y_ks[k],
                               u_ks[k], w_ks[k], t_ks[k],
                               &nvs[k], &trs[k], h0_arr[k], hz_arr[k],
                               J_seeds[k], J_his[k], P_hi_cur, hint_digits);
            }
            cj_raw(&cj, "]");
            emit_output_balls(&cj, out, B, out_digits);
            if (cj.oom) { free(cj.buf); *cert_json_out = NULL; }
            else *cert_json_out = cj.buf;
        }

        for (slong k = 0; k < M; k++) {
            theta_node_voronoi_clear(&nvs[k]);
            theta_cert_s1_trace_clear(&trs[k]);
            fmpq_mat_clear(X_ks[k]);
            fmpq_mat_clear(Y_ks[k]);
            if (u_ks[k]) _fmpq_vec_clear(u_ks[k], s);
            if (w_ks[k]) _fmpq_vec_clear(w_ks[k], s);
            if (t_ks[k]) _fmpq_vec_clear(t_ks[k], s);
            if (h0_arr[k]) _acb_vec_clear(h0_arr[k], (J_seeds[k] + 1) * n_cosets);
            if (hz_arr[k]) _acb_vec_clear(hz_arr[k], (J_seeds[k] + 1) * n_cosets);
        }
        free(nvs); free(trs); free(X_ks); free(Y_ks);
        free(u_ks); free(w_ks); free(t_ks);
        free(h0_arr); free(hz_arr);
        free(J_seeds); free(J_his); free(P_signs);
        theta_perturb_clear(&pt);

        if (trial_ok && stage2_ok) {
            theta_params_clear(&pm);
            theta_stage0_clear(&st);
            return (*cert_json_out != NULL) ? 0 : -5;
        }
    }

    theta_params_clear(&pm);
    theta_stage0_clear(&st);
    return -100;
}
