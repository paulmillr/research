#include "theta_solver.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <flint/arf.h>
#include <flint/fmpq_vec.h>
#include <flint/fmpz_vec.h>
#include <flint/mag.h>

#ifdef _OPENMP
#include <omp.h>
#endif

/* ============================================================================
 * Single-Circle Streaming Discrete Poisson-Cauchy Zero-Error Las Vegas Stage 1
 *
 * Theorem (Single-Circle Finite-DFT Zero-Error Streaming Certificate):
 *   Let G_{a,j}(t) = theta_tilde_a(2^j * t * Omega)^2 (entire on Re(t) > 0),
 *   with |G_{a,j}(t)| <= M_j on |t - t_0| <= delta < Re(t_0). For any integer
 *   N >= 3 and radius 0 < rho < delta, sample ONE circle w_m = t_0 + rho * e^{2*pi*i*m/N}
 *   (m = 0..N-1) in a single O(J)-depth top-down doubling pass per point and
 *   accumulate the real mean modulus D_bar_{a,j} = (1/N) sum_m |G_{a,j}(w_m) - G_{a,j}(t_0)|.
 *   Then for EVERY t in the closed disk |t - t_0| <= rho:
 *     |G_{a,j}(t) - G_{a,j}(t_0)| <= (N - 1) * D_bar_{a,j}
 *         + M_j * ( (rho/delta)^N / (1 - rho/delta)
 *                 + (rho/delta)^(N+1) / ((1 - rho/delta) * (1 - (rho/delta)^N)) ).
 *   By top-down induction from j = J_act_top down to 0, verifying strict inequality
 *   < (1 - gamma) * |G_{a,j}(t_0)| (gamma = 1/16) in outward-rounded Arb arithmetic
 *   across all active levels j and all cosets a simultaneously certifies every level
 *   0%-error zero-free and half-plane sign-locked on the entire closed disk |t - t_0| <= rho,
 *   with zero Circle-FFT/polynomial buffers (O(J * 2^s) real streaming RAM, O(N * J) work/step).
 * ============================================================================ */

static void exact_quad_doubled_fmpq(
    fmpq_t out,
    const fmpq_mat_t M,
    const fmpz_mat_t v_doubled,
    slong row,
    slong s)
{
    fmpq_zero(out);
    fmpq_t term;
    fmpz_t prod;
    fmpq_init(term);
    fmpz_init(prod);
    for (slong i = 0; i < s; i++) {
        const fmpz *vi = fmpz_mat_entry(v_doubled, row, i);
        if (fmpz_is_zero(vi)) continue;
        fmpz_mul(prod, vi, vi);
        fmpq_mul_fmpz(term, fmpq_mat_entry(M, i, i), prod);
        fmpq_add(out, out, term);
        for (slong j = i + 1; j < s; j++) {
            const fmpz *vj = fmpz_mat_entry(v_doubled, row, j);
            if (fmpz_is_zero(vj)) continue;
            fmpz_mul(prod, vi, vj);
            fmpz_mul_2exp(prod, prod, 1);
            fmpq_mul_fmpz(term, fmpq_mat_entry(M, i, j), prod);
            fmpq_add(out, out, term);
        }
    }
    fmpq_div_2exp(out, out, 2);
    fmpq_clear(term);
    fmpz_clear(prod);
}

static void exact_linear_doubled_fmpq(
    fmpq_t out,
    const fmpq *u,
    const fmpz_mat_t v_doubled,
    slong row,
    slong s)
{
    fmpq_zero(out);
    fmpq_t term;
    fmpq_init(term);
    for (slong i = 0; i < s; i++) {
        const fmpz *vi = fmpz_mat_entry(v_doubled, row, i);
        if (fmpz_is_zero(vi) || fmpq_is_zero(u + i)) continue;
        fmpq_mul_fmpz(term, u + i, vi);
        fmpq_add(out, out, term);
    }
    fmpq_clear(term);
}

static void eval_exp_i_pi_pow2_fmpq(acb_t out, const fmpq_t phase_q, slong j, slong prec)
{
    fmpq_t scaled, half, rem;
    fmpz_t q2;
    fmpq_init(scaled); fmpq_init(half); fmpq_init(rem);
    fmpz_init(q2);

    fmpq_mul_2exp(scaled, phase_q, j);
    fmpq_div_2exp(half, scaled, 1);
    fmpz_fdiv_q(q2, fmpq_numref(half), fmpq_denref(half));
    fmpq_set_fmpz(rem, q2);
    fmpq_mul_2exp(rem, rem, 1);
    fmpq_sub(scaled, scaled, rem);

    arb_t ang, s_v, c_v;
    arb_init(ang); arb_init(s_v); arb_init(c_v);
    arb_set_fmpq(ang, scaled, prec);
    arb_sin_cos_pi(s_v, c_v, ang, prec);
    acb_set_arb_arb(out, c_v, s_v);

    arb_clear(ang); arb_clear(s_v); arb_clear(c_v);
    fmpq_clear(scaled); fmpq_clear(half); fmpq_clear(rem);
    fmpz_clear(q2);
}

static void eval_leading_vec(
    acb_ptr out,
    const fmpq *q_phase,
    slong n_cosets,
    slong j,
    int is_shifted,
    slong prec)
{
    for (slong a = 0; a < n_cosets; a++) {
        if (!is_shifted && a == 0) {
            acb_one(out + 0);
        } else {
            eval_exp_i_pi_pow2_fmpq(out + a, q_phase + a, j, prec);
            if (!is_shifted)
                acb_mul_2exp_si(out + a, out + a, 1);
        }
    }
}

static void acb_sqrt_branch_safe(acb_t w_out, const acb_t G, slong prec)
{
    if (arf_sgn(arb_midref(acb_realref(G))) < 0) {
        acb_t neg_G;
        acb_init(neg_G);
        acb_neg(neg_G, G);
        acb_sqrt(w_out, neg_G, prec);
        acb_mul_onei(w_out, w_out);
        acb_clear(neg_G);
    } else {
        acb_sqrt(w_out, G, prec);
    }
}

/* Certified half-plane square root locked to `hint` (with Re(w * conj(hint)) > 0).
 * Returns 1 iff certified nonzero and strictly positive dot product. */
static int pc_sqrt_lock(acb_t w_out, const acb_t G, const acb_t hint, slong prec)
{
    if (acb_contains_zero(G))
        return 0;

    acb_sqrt_branch_safe(w_out, G, prec);

    arb_t dot, t1, t2;
    arb_init(dot); arb_init(t1); arb_init(t2);
    arb_mul(t1, acb_realref(w_out), acb_realref(hint), prec);
    arb_mul(t2, acb_imagref(w_out), acb_imagref(hint), prec);
    arb_add(dot, t1, t2, prec);

    int ok = 1;
    if (arb_is_negative(dot)) {
        acb_neg(w_out, w_out);
    } else if (!arb_is_positive(dot)) {
        ok = 0;
    }

    arb_clear(dot); arb_clear(t1); arb_clear(t2);
    return ok;
}

/* ============================================================================
 * Certified Sub-2^{2s} Doubling Helpers (Theorem 4.1(4) FWHT + Tropical Sparse)
 * ============================================================================ */

typedef struct {
    double d_approx;
    slong idx;
} pc_d_sort_key_t;

static int pc_cmp_d_sort_key(const void *a, const void *b)
{
    const pc_d_sort_key_t *ka = (const pc_d_sort_key_t *)a;
    const pc_d_sort_key_t *kb = (const pc_d_sort_key_t *)b;
    if (ka->d_approx < kb->d_approx) return -1;
    if (ka->d_approx > kb->d_approx) return 1;
    return (ka->idx < kb->idx) ? -1 : ((ka->idx > kb->idx) ? 1 : 0);
}

static slong pc_lower_bound_d0(const double *d0_lb, const slong *ord0, slong n, double thresh)
{
    slong lo = 0, hi = n;
    while (lo < hi) {
        slong mid = lo + ((hi - lo) >> 1);
        if (d0_lb[ord0[mid]] <= thresh)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

static void pc_fwht_inplace_acb(acb_ptr v, slong n, slong prec)
{
    acb_t u, w;
    acb_init(u);
    acb_init(w);
    for (slong h = 1; h < n; h <<= 1) {
        slong step = h << 1;
        for (slong i = 0; i < n; i += step) {
            for (slong j = i; j < i + h; j++) {
                acb_add(u, v + j, v + j + h, prec);
                acb_sub(w, v + j, v + j + h, prec);
                acb_set(v + j, u);
                acb_set(v + j + h, w);
            }
        }
    }
    acb_clear(u);
    acb_clear(w);
}

/* ============================================================================
 * Pure-Arb Precomputed Stage-1 Context & Zero-Allocation Bottom-Up acb_sqr Workspace
 *
 * Eliminates per-step heap churn, redundant pi/ln2/d_a conversions, redundant
 * theta_top_tail_bound_arb scans, and j_top-1 redundant arb_exp/sin_cos_pi/acb_inv
 * calls per circle point, while preserving 100% outward-rounded Arb certification.
 * ============================================================================ */

typedef struct {
    slong s;
    slong n_cosets;
    int is_shifted;
    slong J_cap;
    slong pre_prec;
    slong exp_prec;
    arb_t pi_val;
    arb_t ln2_val;
    arb_t pi_over_ln2;
    arb_ptr d0_arb;
    arb_ptr dz_arb;
    acb_ptr lead_0;      /* J_cap * n_cosets precomputed leading terms */
    acb_ptr lead_z;      /* J_cap * n_cosets, or NULL */
    arb_ptr S_thresh_0;  /* pure-Arb certified threshold: tail(s, 0, S, gap_0[a], lam1_sq) < 1/8 */
    arb_ptr S_thresh_z;
    arb_t S_thresh_max;
    arb_t S_top_thresh;  /* pure-Arb certified threshold: tail(s, 0, S, gap, lam1_sq) < 2^{-top_bits} */

    /* Certified outward-rounded sub-2^{2s} metadata (populated iff n_cosets >= 64) */
    int sparse_bounds_ok;
    slong stage1_eff_bits;
    double d_max_ub;
    double min_gap0_lb;
    double max_gap0_lb;
    double min_gapz_lb;
    double max_gapz_lb;
    double *d0_lb;
    double *d0_lb_ord;
    double *d0_ub;
    double *dz_lb;
    double *dz_ub;
    double *gap0_lb;
    double *gapz_lb;
    slong *ord0;
    slong *rank0;
} pc_fast_ctx_t;

typedef struct {
    slong n_cosets;
    slong J_cap;
    int is_shifted;
    arb_t tau0_re;       /* Re(2 * tau_pt) for exact level-l tau_l_re = 2^l * tau0_re */
    fmpz *e0_lvl;        /* J_cap * n_cosets */
    fmpz *ez_lvl;        /* J_cap * n_cosets, or NULL */
    slong *e0_si_lvl;    /* J_cap * n_cosets fast slong shadow when fits in <=50 bits */
    slong *ez_si_lvl;    /* J_cap * n_cosets, or NULL */
    uint8_t *e0_is_si;   /* J_cap flags */
    uint8_t *ez_is_si;   /* J_cap flags, or NULL */
    acb_ptr m0_lvl;      /* J_cap * n_cosets */
    acb_ptr inv_m0_lvl;  /* J_cap * n_cosets */
    acb_ptr mz_lvl;      /* J_cap * n_cosets, or NULL */
    acb_ptr inv_mz_lvl;  /* J_cap * n_cosets, or NULL */
    acb_ptr u0;          /* n_cosets */
    acb_ptr uz;          /* n_cosets, or NULL */
    mag_ptr mag_u0;      /* n_cosets */
    mag_ptr mag_uz;      /* n_cosets, or NULL */

    /* Sub-2^{2s} zero-alloc scratch (populated iff n_cosets >= 64) */
    acb_ptr fwht_f0;     /* n_cosets */
    acb_ptr fwht_fz;     /* n_cosets, or NULL */
    mag_ptr mag_g0;      /* n_cosets */
    mag_ptr mag_gz;      /* n_cosets, or NULL */
    mag_ptr suf_mag_g0;  /* n_cosets */
} pc_point_ws_t;

typedef struct {
    slong max_thr;
    slong n_cosets;
    slong h_len;
    int is_shifted;
    pc_point_ws_t *ws;
    acb_ptr *cur0;
    acb_ptr *curz;
    acb_ptr *tmp0;
    acb_ptr *tmpz;
    arb_ptr *D0;
    arb_ptr *Dz;
} pc_omp_pool_t;

static void pc_compute_tail_thresh_arb(
    arb_t S_out,
    slong s,
    const fmpq_t gap_a,
    const fmpq_t lam1_sq,
    slong neg_log2_lim)
{
    arb_t lo, hi, mid, tc, lim;
    arb_init(lo); arb_init(hi); arb_init(mid); arb_init(tc); arb_init(lim);
    arb_set_si(lim, 1);
    arb_mul_2exp_si(lim, lim, -neg_log2_lim);

    arb_one(hi);
    arb_zero(lo);
    for (int k = 0; k < 64; k++) {
        theta_top_tail_bound_arb(tc, s, 0, hi, gap_a, lam1_sq, 64);
        if (arb_lt(tc, lim)) break;
        arb_set(lo, hi);
        arb_mul_2exp_si(hi, hi, 1);
    }
    /* Tighten via 10 pure-Arb bisections while strictly maintaining tail(hi) < 2^{-neg_log2_lim} */
    for (int b = 0; b < 10; b++) {
        arb_add(mid, lo, hi, 64);
        arb_mul_2exp_si(mid, mid, -1);
        arf_t ub_m;
        arf_init(ub_m);
        arb_get_ubound_arf(ub_m, mid, 64);
        arb_set_arf(mid, ub_m);
        arf_clear(ub_m);
        if (!arb_is_positive(mid)) break;
        theta_top_tail_bound_arb(tc, s, 0, mid, gap_a, lam1_sq, 64);
        if (arb_lt(tc, lim))
            arb_set(hi, mid);
        else
            arb_set(lo, mid);
    }
    arb_set(S_out, hi);
    arb_clear(lo); arb_clear(hi); arb_clear(mid); arb_clear(tc); arb_clear(lim);
}

static void pc_fast_ctx_init(
    pc_fast_ctx_t *ctx,
    const theta_node_voronoi_t *nv,
    const fmpq *qX0,
    const fmpq *qXz,
    const fmpq_t lam1_sq,
    int is_shifted,
    slong J_init,
    slong P_pc,
    double tau_max_d)
{
    const slong n_cosets = nv->n_cosets;
    ctx->s = nv->s;
    ctx->n_cosets = n_cosets;
    ctx->is_shifted = is_shifted;
    ctx->J_cap = J_init + 2;

    slong max_d_bits = 1;
    for (slong a = 0; a < n_cosets; a++) {
        if (!fmpq_is_zero(nv->d0 + a)) {
            slong b = (slong)fmpz_bits(fmpq_numref(nv->d0 + a)) - (slong)fmpz_bits(fmpq_denref(nv->d0 + a)) + 2;
            if (b > max_d_bits) max_d_bits = b;
        }
        if (is_shifted && !fmpq_is_zero(nv->dz + a)) {
            slong bz = (slong)fmpz_bits(fmpq_numref(nv->dz + a)) - (slong)fmpz_bits(fmpq_denref(nv->dz + a)) + 2;
            if (bz > max_d_bits) max_d_bits = bz;
        }
    }
    slong max_tau_bits = (tau_max_d > 1.0 && isfinite(tau_max_d)) ? ((slong)ceil(log2(2.0 * tau_max_d)) + 2) : 4;
    /* Outward-rounded Arb tracks squaring error rigorously; keeping exp_prec at
     * single-limb 64 bits when P_pc == 64 avoids 2-limb overhead across all j_top levels. */
    ctx->exp_prec = (P_pc <= 64 && ctx->J_cap <= 18) ? 64 : (P_pc + ctx->J_cap + 8);
    ctx->pre_prec = ctx->exp_prec + max_d_bits + max_tau_bits + 16;

    arb_init(ctx->pi_val);
    arb_init(ctx->ln2_val);
    arb_init(ctx->pi_over_ln2);
    arb_const_pi(ctx->pi_val, ctx->pre_prec);
    arb_const_log2(ctx->ln2_val, ctx->pre_prec);
    arb_div(ctx->pi_over_ln2, ctx->pi_val, ctx->ln2_val, ctx->pre_prec);

    ctx->d0_arb = _arb_vec_init(n_cosets);
    ctx->dz_arb = is_shifted ? _arb_vec_init(n_cosets) : NULL;
    ctx->lead_0 = _acb_vec_init(ctx->J_cap * n_cosets);
    ctx->lead_z = is_shifted ? _acb_vec_init(ctx->J_cap * n_cosets) : NULL;
    ctx->S_thresh_0 = _arb_vec_init(n_cosets);
    ctx->S_thresh_z = is_shifted ? _arb_vec_init(n_cosets) : NULL;
    arb_init(ctx->S_thresh_max);
    arb_zero(ctx->S_thresh_max);
    arb_init(ctx->S_top_thresh);

    for (slong j = 0; j < ctx->J_cap; j++) {
        eval_leading_vec(ctx->lead_0 + j * n_cosets, qX0, n_cosets, j, 0, P_pc);
        if (is_shifted)
            eval_leading_vec(ctx->lead_z + j * n_cosets, qXz, n_cosets, j, 1, P_pc);
    }

    for (slong a = 0; a < n_cosets; a++) {
        arb_set_fmpq(ctx->d0_arb + a, nv->d0 + a, ctx->pre_prec);
        pc_compute_tail_thresh_arb(ctx->S_thresh_0 + a, nv->s, nv->gap_0_per_coset + a, lam1_sq, 3);
        arb_max(ctx->S_thresh_max, ctx->S_thresh_max, ctx->S_thresh_0 + a, 64);
        if (is_shifted) {
            arb_set_fmpq(ctx->dz_arb + a, nv->dz + a, ctx->pre_prec);
            pc_compute_tail_thresh_arb(ctx->S_thresh_z + a, nv->s, nv->gap_z_per_coset + a, lam1_sq, 3);
            arb_max(ctx->S_thresh_max, ctx->S_thresh_max, ctx->S_thresh_z + a, 64);
        }
    }

    ctx->sparse_bounds_ok = 0;
    ctx->stage1_eff_bits = (P_pc <= 64) ? 28 : P_pc;
    ctx->d_max_ub = 0.0;
    ctx->min_gap0_lb = 0.0;
    ctx->max_gap0_lb = 0.0;
    ctx->min_gapz_lb = 0.0;
    ctx->max_gapz_lb = 0.0;
    ctx->d0_lb = NULL;
    ctx->d0_lb_ord = NULL;
    ctx->d0_ub = NULL;
    ctx->dz_lb = NULL;
    ctx->dz_ub = NULL;
    ctx->gap0_lb = NULL;
    ctx->gapz_lb = NULL;
    ctx->ord0 = NULL;
    ctx->rank0 = NULL;

    if (n_cosets >= 64) {
        ctx->d0_lb     = (double *)malloc((size_t)n_cosets * sizeof(double));
        ctx->d0_lb_ord = (double *)malloc((size_t)n_cosets * sizeof(double));
        ctx->d0_ub     = (double *)malloc((size_t)n_cosets * sizeof(double));
        ctx->gap0_lb = (double *)malloc((size_t)n_cosets * sizeof(double));
        ctx->ord0    = (slong *)malloc((size_t)n_cosets * sizeof(slong));
        ctx->rank0   = (slong *)malloc((size_t)n_cosets * sizeof(slong));
        if (is_shifted) {
            ctx->dz_lb   = (double *)malloc((size_t)n_cosets * sizeof(double));
            ctx->dz_ub   = (double *)malloc((size_t)n_cosets * sizeof(double));
            ctx->gapz_lb = (double *)malloc((size_t)n_cosets * sizeof(double));
        }
        pc_d_sort_key_t *keys = (pc_d_sort_key_t *)malloc((size_t)n_cosets * sizeof(pc_d_sort_key_t));

        arb_t da_tmp;
        arf_t lb_a, ub_a;
        arb_init(da_tmp); arf_init(lb_a); arf_init(ub_a);
        double d_max_ub = 0.0;
        double min_g0 = 1e300, max_g0 = 0.0;
        double min_gz = 1e300, max_gz = 0.0;

        for (slong c = 0; c < n_cosets; c++) {
            arb_set_fmpq(da_tmp, nv->d0 + c, 64);
            arb_get_lbound_arf(lb_a, da_tmp, 64);
            arb_get_ubound_arf(ub_a, da_tmp, 64);
            ctx->d0_lb[c] = arf_get_d(lb_a, ARF_RND_DOWN);
            ctx->d0_ub[c] = arf_get_d(ub_a, ARF_RND_UP);
            if (ctx->d0_ub[c] > d_max_ub) d_max_ub = ctx->d0_ub[c];
            keys[c].d_approx = ctx->d0_lb[c];
            keys[c].idx = c;

            arb_set_fmpq(da_tmp, nv->gap_0_per_coset + c, 64);
            arb_get_lbound_arf(lb_a, da_tmp, 64);
            ctx->gap0_lb[c] = arf_get_d(lb_a, ARF_RND_DOWN);
            if (ctx->gap0_lb[c] < min_g0) min_g0 = ctx->gap0_lb[c];
            if (ctx->gap0_lb[c] > max_g0) max_g0 = ctx->gap0_lb[c];

            if (is_shifted) {
                arb_set_fmpq(da_tmp, nv->dz + c, 64);
                arb_get_lbound_arf(lb_a, da_tmp, 64);
                arb_get_ubound_arf(ub_a, da_tmp, 64);
                ctx->dz_lb[c] = arf_get_d(lb_a, ARF_RND_DOWN);
                ctx->dz_ub[c] = arf_get_d(ub_a, ARF_RND_UP);
                if (ctx->dz_ub[c] > d_max_ub) d_max_ub = ctx->dz_ub[c];

                arb_set_fmpq(da_tmp, nv->gap_z_per_coset + c, 64);
                arb_get_lbound_arf(lb_a, da_tmp, 64);
                ctx->gapz_lb[c] = arf_get_d(lb_a, ARF_RND_DOWN);
                if (ctx->gapz_lb[c] < min_gz) min_gz = ctx->gapz_lb[c];
                if (ctx->gapz_lb[c] > max_gz) max_gz = ctx->gapz_lb[c];
            }
        }
        arb_clear(da_tmp); arf_clear(lb_a); arf_clear(ub_a);

        ctx->d_max_ub = d_max_ub;
        ctx->min_gap0_lb = min_g0;
        ctx->max_gap0_lb = max_g0;
        ctx->min_gapz_lb = is_shifted ? min_gz : 0.0;
        ctx->max_gapz_lb = is_shifted ? max_gz : 0.0;
        ctx->sparse_bounds_ok = (d_max_ub > 0.0 && d_max_ub < 1e12 && isfinite(d_max_ub));
        /* On compact/structured lattices (d_max <= 2.5, e.g. E_8, D_s, I_s), keep 52-bit
         * ball sharpness so Tier-1 1-band FWHT fires cleanly on low-tau levels; on wide-spread
         * lattices (d_max > 2.5), tighten Stage-1 tail accuracy to 36 bits (still 100% outward-
         * rounded Arb, ~1e-11 rad) to cut tropical-slack eps_q by ~1.9x without risking Pass-2! */
        if (P_pc <= 64 && ctx->sparse_bounds_ok && d_max_ub <= 2.5)
            ctx->stage1_eff_bits = 52;

        qsort(keys, (size_t)n_cosets, sizeof(pc_d_sort_key_t), pc_cmp_d_sort_key);
        for (slong i = 0; i < n_cosets; i++) {
            ctx->ord0[i] = keys[i].idx;
            ctx->rank0[keys[i].idx] = i;
            ctx->d0_lb_ord[i] = ctx->d0_lb[keys[i].idx];
        }
        free(keys);
    }

    slong top_bits = (P_pc <= 64) ? (ctx->stage1_eff_bits + 8) : (P_pc - 16);
    if (top_bits < 32) top_bits = 32;
    if (top_bits > 80) top_bits = 80;
    pc_compute_tail_thresh_arb(ctx->S_top_thresh, nv->s, nv->gap_0, lam1_sq, top_bits);
    if (is_shifted) {
        arb_t stz;
        arb_init(stz);
        pc_compute_tail_thresh_arb(stz, nv->s, nv->gap_z, lam1_sq, top_bits);
        arb_max(ctx->S_top_thresh, ctx->S_top_thresh, stz, 64);
        arb_clear(stz);
    }
}

static void pc_fast_ctx_clear(pc_fast_ctx_t *ctx)
{
    arb_clear(ctx->pi_val);
    arb_clear(ctx->ln2_val);
    arb_clear(ctx->pi_over_ln2);
    arb_clear(ctx->S_thresh_max);
    arb_clear(ctx->S_top_thresh);
    _arb_vec_clear(ctx->d0_arb, ctx->n_cosets);
    _acb_vec_clear(ctx->lead_0, ctx->J_cap * ctx->n_cosets);
    _arb_vec_clear(ctx->S_thresh_0, ctx->n_cosets);
    if (ctx->is_shifted) {
        _arb_vec_clear(ctx->dz_arb, ctx->n_cosets);
        _acb_vec_clear(ctx->lead_z, ctx->J_cap * ctx->n_cosets);
        _arb_vec_clear(ctx->S_thresh_z, ctx->n_cosets);
    }
    if (ctx->d0_lb)     free(ctx->d0_lb);
    if (ctx->d0_lb_ord) free(ctx->d0_lb_ord);
    if (ctx->d0_ub)     free(ctx->d0_ub);
    if (ctx->dz_lb)   free(ctx->dz_lb);
    if (ctx->dz_ub)   free(ctx->dz_ub);
    if (ctx->gap0_lb) free(ctx->gap0_lb);
    if (ctx->gapz_lb) free(ctx->gapz_lb);
    if (ctx->ord0)    free(ctx->ord0);
    if (ctx->rank0)   free(ctx->rank0);
}

static void pc_point_ws_init(pc_point_ws_t *ws, slong n_cosets, slong J_cap, int is_shifted)
{
    const slong tot = J_cap * n_cosets;
    ws->n_cosets = n_cosets;
    ws->J_cap = J_cap;
    ws->is_shifted = is_shifted;
    arb_init(ws->tau0_re);
    arb_zero(ws->tau0_re);
    ws->e0_lvl = _fmpz_vec_init(tot);
    ws->e0_si_lvl = (slong *)malloc((size_t)tot * sizeof(slong));
    ws->e0_is_si = (uint8_t *)calloc((size_t)J_cap, sizeof(uint8_t));
    ws->m0_lvl = _acb_vec_init(tot);
    ws->inv_m0_lvl = _acb_vec_init(tot);
    ws->u0 = _acb_vec_init(n_cosets);
    ws->mag_u0 = (mag_ptr)flint_malloc((size_t)n_cosets * sizeof(mag_struct));
    for (slong a = 0; a < n_cosets; a++) mag_init(ws->mag_u0 + a);

    if (is_shifted) {
        ws->ez_lvl = _fmpz_vec_init(tot);
        ws->ez_si_lvl = (slong *)malloc((size_t)tot * sizeof(slong));
        ws->ez_is_si = (uint8_t *)calloc((size_t)J_cap, sizeof(uint8_t));
        ws->mz_lvl = _acb_vec_init(tot);
        ws->inv_mz_lvl = _acb_vec_init(tot);
        ws->uz = _acb_vec_init(n_cosets);
        ws->mag_uz = (mag_ptr)flint_malloc((size_t)n_cosets * sizeof(mag_struct));
        for (slong a = 0; a < n_cosets; a++) mag_init(ws->mag_uz + a);
    } else {
        ws->ez_lvl = NULL;
        ws->ez_si_lvl = NULL;
        ws->ez_is_si = NULL;
        ws->mz_lvl = NULL;
        ws->inv_mz_lvl = NULL;
        ws->uz = NULL;
        ws->mag_uz = NULL;
    }

    if (n_cosets >= 64) {
        ws->fwht_f0 = _acb_vec_init(n_cosets);
        ws->fwht_fz = is_shifted ? _acb_vec_init(n_cosets) : NULL;
        ws->mag_g0 = (mag_ptr)flint_malloc((size_t)n_cosets * sizeof(mag_struct));
        ws->suf_mag_g0 = (mag_ptr)flint_malloc((size_t)n_cosets * sizeof(mag_struct));
        for (slong a = 0; a < n_cosets; a++) {
            mag_init(ws->mag_g0 + a);
            mag_init(ws->suf_mag_g0 + a);
        }
        if (is_shifted) {
            ws->mag_gz = (mag_ptr)flint_malloc((size_t)n_cosets * sizeof(mag_struct));
            for (slong a = 0; a < n_cosets; a++) mag_init(ws->mag_gz + a);
        } else {
            ws->mag_gz = NULL;
        }
    } else {
        ws->fwht_f0 = NULL;
        ws->fwht_fz = NULL;
        ws->mag_g0 = NULL;
        ws->mag_gz = NULL;
        ws->suf_mag_g0 = NULL;
    }
}

static void pc_point_ws_clear(pc_point_ws_t *ws)
{
    const slong tot = ws->J_cap * ws->n_cosets;
    arb_clear(ws->tau0_re);
    _fmpz_vec_clear(ws->e0_lvl, tot);
    free(ws->e0_si_lvl);
    free(ws->e0_is_si);
    _acb_vec_clear(ws->m0_lvl, tot);
    _acb_vec_clear(ws->inv_m0_lvl, tot);
    _acb_vec_clear(ws->u0, ws->n_cosets);
    for (slong a = 0; a < ws->n_cosets; a++) mag_clear(ws->mag_u0 + a);
    flint_free(ws->mag_u0);
    if (ws->is_shifted) {
        _fmpz_vec_clear(ws->ez_lvl, tot);
        free(ws->ez_si_lvl);
        free(ws->ez_is_si);
        _acb_vec_clear(ws->mz_lvl, tot);
        _acb_vec_clear(ws->inv_mz_lvl, tot);
        _acb_vec_clear(ws->uz, ws->n_cosets);
        for (slong a = 0; a < ws->n_cosets; a++) mag_clear(ws->mag_uz + a);
        flint_free(ws->mag_uz);
    }
    if (ws->fwht_f0) _acb_vec_clear(ws->fwht_f0, ws->n_cosets);
    if (ws->fwht_fz) _acb_vec_clear(ws->fwht_fz, ws->n_cosets);
    if (ws->mag_g0) {
        for (slong a = 0; a < ws->n_cosets; a++) mag_clear(ws->mag_g0 + a);
        flint_free(ws->mag_g0);
    }
    if (ws->mag_gz) {
        for (slong a = 0; a < ws->n_cosets; a++) mag_clear(ws->mag_gz + a);
        flint_free(ws->mag_gz);
    }
    if (ws->suf_mag_g0) {
        for (slong a = 0; a < ws->n_cosets; a++) mag_clear(ws->suf_mag_g0 + a);
        flint_free(ws->suf_mag_g0);
    }
}

static void pc_omp_pool_init(pc_omp_pool_t *pool, slong max_thr, slong n_cosets, slong J_cap, slong h_len, int is_shifted)
{
    pool->max_thr = max_thr;
    pool->n_cosets = n_cosets;
    pool->h_len = h_len;
    pool->is_shifted = is_shifted;
    if (max_thr <= 0) {
        pool->ws = NULL; pool->cur0 = pool->curz = pool->tmp0 = pool->tmpz = NULL;
        pool->D0 = pool->Dz = NULL;
        return;
    }
    pool->ws   = (pc_point_ws_t *)malloc((size_t)max_thr * sizeof(pc_point_ws_t));
    pool->cur0 = (acb_ptr *)malloc((size_t)max_thr * sizeof(acb_ptr));
    pool->curz = is_shifted ? (acb_ptr *)malloc((size_t)max_thr * sizeof(acb_ptr)) : NULL;
    pool->tmp0 = (acb_ptr *)malloc((size_t)max_thr * sizeof(acb_ptr));
    pool->tmpz = is_shifted ? (acb_ptr *)malloc((size_t)max_thr * sizeof(acb_ptr)) : NULL;
    pool->D0   = (arb_ptr *)malloc((size_t)max_thr * sizeof(arb_ptr));
    pool->Dz   = is_shifted ? (arb_ptr *)malloc((size_t)max_thr * sizeof(arb_ptr)) : NULL;
    for (slong t = 0; t < max_thr; t++) {
        pc_point_ws_init(pool->ws + t, n_cosets, J_cap, is_shifted);
        pool->cur0[t] = _acb_vec_init(n_cosets);
        pool->tmp0[t] = _acb_vec_init(n_cosets);
        pool->D0[t]   = _arb_vec_init(h_len);
        if (is_shifted) {
            pool->curz[t] = _acb_vec_init(n_cosets);
            pool->tmpz[t] = _acb_vec_init(n_cosets);
            pool->Dz[t]   = _arb_vec_init(h_len);
        }
    }
}

static void pc_omp_pool_clear(pc_omp_pool_t *pool)
{
    if (pool->max_thr <= 0 || !pool->ws) return;
    for (slong t = 0; t < pool->max_thr; t++) {
        pc_point_ws_clear(pool->ws + t);
        _acb_vec_clear(pool->cur0[t], pool->n_cosets);
        _acb_vec_clear(pool->tmp0[t], pool->n_cosets);
        _arb_vec_clear(pool->D0[t], pool->h_len);
        if (pool->is_shifted) {
            _acb_vec_clear(pool->curz[t], pool->n_cosets);
            _acb_vec_clear(pool->tmpz[t], pool->n_cosets);
            _arb_vec_clear(pool->Dz[t], pool->h_len);
        }
    }
    free(pool->ws);
    free(pool->cur0); free(pool->tmp0); free(pool->D0);
    if (pool->is_shifted) {
        free(pool->curz); free(pool->tmpz); free(pool->Dz);
    }
}

/* Factor exp(-pi * tau_0 * d_a) = 2^{e_0} * m_0 once at l=0, then propagate to l=1..j_top-1
 * via exact bottom-up squaring m_l = m_{l-1}^2, inv_m_l = inv_m_{l-1}^2, e_l = 2*e_{l-1}
 * with exact power-of-2 bit-shift renormalization. Zero exp/sin_cos/inv for l >= 1! */
static void pc_factor_and_square_vec(
    fmpz *e_lvl,
    slong *e_si_lvl,
    uint8_t *e_is_si,
    acb_ptr m_lvl,
    acb_ptr inv_m_lvl,
    const fmpq *d_q,
    arb_srcptr d_arb,
    const acb_t tau_0,
    const pc_fast_ctx_t *ctx,
    slong j_top)
{
    const slong n_cosets = ctx->n_cosets;
    const slong pre_prec = ctx->pre_prec;
    const slong exp_prec = ctx->exp_prec;
    const int tau_is_real = arb_is_zero(acb_imagref(tau_0));

    for (slong l = 0; l < j_top; l++) e_is_si[l] = 1;

    arb_t td_re, x_log2, r_re, e_ln2, exp_re, phase_mod2, sin_v, cos_v;
    arb_init(td_re); arb_init(x_log2); arb_init(r_re); arb_init(e_ln2);
    arb_init(exp_re); arb_init(phase_mod2); arb_init(sin_v); arb_init(cos_v);
    mag_t mg;
    mag_init(mg);

    for (slong a = 0; a < n_cosets; a++) {
        if (fmpq_is_zero(d_q + a)) {
            for (slong l = 0; l < j_top; l++) {
                fmpz_zero(e_lvl + l * n_cosets + a);
                e_si_lvl[l * n_cosets + a] = 0;
                acb_one(m_lvl + l * n_cosets + a);
                acb_one(inv_m_lvl + l * n_cosets + a);
            }
            continue;
        }

        /* l = 0: compute exp(-pi * tau_0 * d_a) = 2^{e_0} * m_0 and inv_m_0 = 1 / m_0 */
        fmpz *e0 = e_lvl + a;
        acb_ptr m0 = m_lvl + a;
        acb_ptr im0 = inv_m_lvl + a;

        arb_mul(td_re, acb_realref(tau_0), d_arb + a, pre_prec);
        arb_mul(x_log2, td_re, ctx->pi_over_ln2, pre_prec);
        arb_neg(x_log2, x_log2);
        arf_get_fmpz(e0, arb_midref(x_log2), ARF_RND_FLOOR);
        if (fmpz_bits(e0) <= 50) {
            e_si_lvl[a] = fmpz_get_si(e0);
        } else {
            e_is_si[0] = 0;
            e_si_lvl[a] = 0;
        }

        arb_mul(r_re, td_re, ctx->pi_val, pre_prec);
        arb_neg(r_re, r_re);
        arb_mul_fmpz(e_ln2, ctx->ln2_val, e0, pre_prec);
        arb_sub(r_re, r_re, e_ln2, pre_prec);
        arb_exp(exp_re, r_re, pre_prec);

        if (tau_is_real) {
            acb_set_arb(m0, exp_re);
        } else {
            arb_mul(phase_mod2, acb_imagref(tau_0), d_arb + a, pre_prec);
            arb_neg(phase_mod2, phase_mod2);
            arb_sin_cos_pi(sin_v, cos_v, phase_mod2, pre_prec);
            arb_mul(cos_v, cos_v, exp_re, pre_prec);
            arb_mul(sin_v, sin_v, exp_re, pre_prec);
            acb_set_arb_arb(m0, cos_v, sin_v);
        }
        acb_set_round(m0, m0, exp_prec);
        acb_inv(im0, m0, exp_prec);

        /* l = 1 .. j_top - 1: pure bottom-up squaring + exact 2^k renormalization */
        for (slong l = 1; l < j_top; l++) {
            fmpz *ep = e_lvl + (l - 1) * n_cosets + a;
            fmpz *ec = e_lvl + l * n_cosets + a;
            acb_ptr mp = m_lvl + (l - 1) * n_cosets + a;
            acb_ptr mc = m_lvl + l * n_cosets + a;
            acb_ptr imp = inv_m_lvl + (l - 1) * n_cosets + a;
            acb_ptr imc = inv_m_lvl + l * n_cosets + a;

            fmpz_mul_2exp(ec, ep, 1);
            acb_sqr(mc, mp, exp_prec);
            acb_sqr(imc, imp, exp_prec);

            for (int r = 0; r < 3; r++) {
                acb_get_mag(mg, mc);
                if (mag_cmp_2exp_si(mg, 1) >= 0) {
                    acb_mul_2exp_si(mc, mc, -1);
                    acb_mul_2exp_si(imc, imc, 1);
                    fmpz_add_ui(ec, ec, 1);
                } else {
                    acb_get_mag_lower(mg, mc);
                    if (mag_cmp_2exp_si(mg, -1) < 0 && !mag_is_zero(mg)) {
                        acb_mul_2exp_si(mc, mc, 1);
                        acb_mul_2exp_si(imc, imc, -1);
                        fmpz_sub_ui(ec, ec, 1);
                    } else {
                        break;
                    }
                }
            }
            if (e_is_si[l] && fmpz_bits(ec) <= 50) {
                e_si_lvl[l * n_cosets + a] = fmpz_get_si(ec);
            } else {
                e_is_si[l] = 0;
                e_si_lvl[l * n_cosets + a] = 0;
            }
        }
    }

    mag_clear(mg);
    arb_clear(td_re); arb_clear(x_log2); arb_clear(r_re); arb_clear(e_ln2);
    arb_clear(exp_re); arb_clear(phase_mod2); arb_clear(sin_v); arb_clear(cos_v);
}

static void pc_ws_prepare_point(
    pc_point_ws_t *ws,
    const pc_fast_ctx_t *ctx,
    const theta_node_voronoi_t *nv,
    const acb_t tau_pt,
    slong j_top)
{
    if (j_top <= 0) return;
    acb_t tau_0;
    acb_init(tau_0);
    acb_mul_2exp_si(tau_0, tau_pt, 1); /* level l=0 uses 2 * tau_pt */
    arb_set(ws->tau0_re, acb_realref(tau_0));
    pc_factor_and_square_vec(ws->e0_lvl, ws->e0_si_lvl, ws->e0_is_si,
                             ws->m0_lvl, ws->inv_m0_lvl, nv->d0, ctx->d0_arb, tau_0, ctx, j_top);
    if (ctx->is_shifted)
        pc_factor_and_square_vec(ws->ez_lvl, ws->ez_si_lvl, ws->ez_is_si,
                                 ws->mz_lvl, ws->inv_mz_lvl, nv->dz, ctx->dz_arb, tau_0, ctx, j_top);
    acb_clear(tau_0);
}

/* Zero-allocation pure-Arb certified doubling step at level l using pre-squared factors in ws.
 * - For s <= 5 (n_cosets < 64): contiguous symmetric-folded 1-cycle slong ldexp (zero dispatch overhead).
 * - For s >= 6 (n_cosets >= 64): certified 3-tier sub-2^{2s} engine:
 *     (1) Tier 1: Certified 1-Band Exact FWHT (Theorem 4.1(4)) directly on u0/uz in O(s * 2^s),
 *     (2) Tier 0: Per-Coset / All-Cosets Certified Parallelogram-Gap O(1) Collapse,
 *     (3) Tier 2: Sorted-d_a Tropical-Slack Sparse with O(1) suffix mag_t enclosure & 1-cycle slong exponents.
 *   Automatic fallback to exact fmpz ldexp for extreme scales (e.g. Ultra-Skew 1e40). */
static int pc_doubling_step_from_ws(
    acb_ptr G_out,
    acb_srcptr g0_in,
    acb_srcptr gz_in,
    const pc_fast_ctx_t *ctx,
    pc_point_ws_t *ws,
    const theta_node_voronoi_t *nv,
    slong l,
    slong P_pc,
    theta_doubling_stats_t *stats)
{
    const slong n_cosets = ws->n_cosets;
    const slong off = l * n_cosets;
    const int is_shifted = (gz_in != NULL);
    const slong eff_bits = ctx->stage1_eff_bits;
    const slong skip_de_thresh = (P_pc <= 64) ? -(eff_bits + ctx->s + 4) : -(P_pc + 16);

    const fmpz *e0 = ws->e0_lvl + off;
    const slong *e0_si = ws->e0_si_lvl + off;
    acb_srcptr m0 = ws->m0_lvl + off;
    acb_srcptr inv_m0 = ws->inv_m0_lvl + off;
    acb_ptr u0 = ws->u0;
    mag_ptr mag_u0 = ws->mag_u0;

    const fmpz *ez = is_shifted ? (ws->ez_lvl + off) : NULL;
    const slong *ez_si = is_shifted ? (ws->ez_si_lvl + off) : NULL;
    acb_srcptr mz = is_shifted ? (ws->mz_lvl + off) : NULL;
    acb_srcptr inv_mz = is_shifted ? (ws->inv_mz_lvl + off) : NULL;
    acb_ptr uz = is_shifted ? ws->uz : NULL;
    mag_ptr mag_uz = is_shifted ? ws->mag_uz : NULL;

    int u_ready = 0;

    /* ========================================================================
     * Sub-2^{2s} Certified Tiers for s >= 6 (n_cosets >= 64)
     * ======================================================================== */
    if (n_cosets >= 64) {
        /* --------------------------------------------------------------------
         * Tier 1: Certified 1-Band Exact FWHT (Theorem 4.1(4)) in O(s * 2^s)
         * Uses already-precomputed m0/inv_m0 & e0_si (zero arb_exp / acb_div!).
         * -------------------------------------------------------------------- */
        if (ws->e0_is_si[l] && (!is_shifted || ws->ez_is_si[l])) {
            slong e0_min = e0_si[0], e0_max = e0_si[0];
            for (slong c = 1; c < n_cosets; c++) {
                if (e0_si[c] < e0_min) e0_min = e0_si[c];
                if (e0_si[c] > e0_max) e0_max = e0_si[c];
            }
            slong ez_min = 0, ez_max = 0;
            if (is_shifted) {
                ez_min = ez_si[0]; ez_max = ez_si[0];
                for (slong c = 1; c < n_cosets; c++) {
                    if (ez_si[c] < ez_min) ez_min = ez_si[c];
                    if (ez_si[c] > ez_max) ez_max = ez_si[c];
                }
            }
            slong max_amp = is_shifted ? (ez_max + e0_max - ez_min) : (2 * e0_max - e0_min);
            slong amp_pos = (max_amp > 0) ? max_amp : 0;
            slong P_fwht = P_pc + amp_pos + ctx->s + 16;

            /* Cost gate: only attempt 1-band FWHT when precision stays <= 2*P_pc + 64
             * and O(s * 2^s * (P_fwht/P_pc)^{1.5}) beats dense symmetric-folded cost. */
            if (P_fwht <= 2 * P_pc + 64) {
                double p_rat = (double)P_fwht / (double)P_pc;
                double fwht_cost = (is_shifted ? 3.0 : 2.0) * (double)ctx->s * (double)n_cosets * p_rat * sqrt(p_rat);
                double dense_cost = (is_shifted ? 1.0 : 0.5) * (double)n_cosets * (double)n_cosets;
                if (fwht_cost < 0.75 * dense_cost) {
                    /* Compute u0/uz once and check tight pure-mag_t sharp-ball guard using
                     * exact L1 norm sum_c |f0[c]| (up to 2^s x tighter than 2^s * max|u0|!). */
                    mag_t mx_rad_f0, mx_rad_fz, l1_f0, l1_fz, r_re, r_im, mag_f, test_rad, lim_rad;
                    mag_init(mx_rad_f0); mag_init(mx_rad_fz);
                    mag_init(l1_f0); mag_init(l1_fz);
                    mag_init(r_re); mag_init(r_im); mag_init(mag_f);
                    mag_init(test_rad); mag_init(lim_rad);
                    mag_zero(mx_rad_f0); mag_zero(mx_rad_fz);
                    mag_zero(l1_f0); mag_zero(l1_fz);

                    acb_ptr f0 = ws->fwht_f0;
                    acb_ptr fz = ws->fwht_fz;

                    for (slong c = 0; c < n_cosets; c++) {
                        acb_mul(u0 + c, g0_in + c, m0 + c, P_pc);
                        acb_get_mag(mag_u0 + c, u0 + c);
                        slong sh0 = e0_si[c] - e0_max;
                        acb_mul_2exp_si(f0 + c, u0 + c, sh0);
                        mag_mul_2exp_si(mag_f, mag_u0 + c, sh0);
                        mag_add(l1_f0, l1_f0, mag_f);
                        mag_set(r_re, arb_radref(acb_realref(f0 + c)));
                        mag_set(r_im, arb_radref(acb_imagref(f0 + c)));
                        mag_max(r_re, r_re, r_im);
                        mag_max(mx_rad_f0, mx_rad_f0, r_re);
                        if (is_shifted) {
                            acb_mul(uz + c, gz_in + c, mz + c, P_pc);
                            acb_get_mag(mag_uz + c, uz + c);
                            slong shz = ez_si[c] - ez_max;
                            acb_mul_2exp_si(fz + c, uz + c, shz);
                            mag_mul_2exp_si(mag_f, mag_uz + c, shz);
                            mag_add(l1_fz, l1_fz, mag_f);
                            mag_set(r_re, arb_radref(acb_realref(fz + c)));
                            mag_set(r_im, arb_radref(acb_imagref(fz + c)));
                            mag_max(r_re, r_re, r_im);
                            mag_max(mx_rad_fz, mx_rad_fz, r_re);
                        }
                    }
                    u_ready = 1;

                    if (is_shifted) {
                        mag_mul(test_rad, l1_f0, mx_rad_fz);
                        mag_mul(mag_f, l1_fz, mx_rad_f0);
                        mag_add(test_rad, test_rad, mag_f);
                        mag_mul_2exp_si(test_rad, test_rad, amp_pos + 2);
                    } else {
                        mag_mul(test_rad, l1_f0, mx_rad_f0);
                        mag_mul_2exp_si(test_rad, test_rad, amp_pos + 3);
                    }
                    slong target_bits = (P_pc <= 64) ? ((l == 0) ? 14 : 36) : (P_pc - 24);
                    mag_set_ui_2exp_si(lim_rad, 1, -target_bits);

                    int ball_sharp = (mag_cmp(test_rad, lim_rad) <= 0);
                    mag_clear(mx_rad_f0); mag_clear(mx_rad_fz);
                    mag_clear(l1_f0); mag_clear(l1_fz);
                    mag_clear(r_re); mag_clear(r_im); mag_clear(mag_f);
                    mag_clear(test_rad); mag_clear(lim_rad);

                    if (ball_sharp) {
                        pc_fwht_inplace_acb(f0, n_cosets, P_fwht);

                        acb_ptr conv;
                        if (is_shifted) {
                            pc_fwht_inplace_acb(fz, n_cosets, P_fwht);
                            for (slong i = 0; i < n_cosets; i++)
                                acb_mul(fz + i, fz + i, f0 + i, P_fwht);
                            pc_fwht_inplace_acb(fz, n_cosets, P_fwht);
                            conv = fz;
                        } else {
                            for (slong i = 0; i < n_cosets; i++)
                                acb_sqr(f0 + i, f0 + i, P_fwht);
                            pc_fwht_inplace_acb(f0, n_cosets, P_fwht);
                            conv = f0;
                        }

                        for (slong a = 0; a < n_cosets; a++) {
                            slong shift_a = (is_shifted ? (ez_max + e0_max - ez_si[a])
                                                        : (2 * e0_max - e0_si[a])) - ctx->s;
                            acb_mul_2exp_si(conv + a, conv + a, shift_a);
                            acb_mul(G_out + a, conv + a, is_shifted ? (inv_mz + a) : (inv_m0 + a), P_pc);
                        }
                        if (stats) stats->fwht_calls++;
                        return 0;
                    }
                }
            }
        }

        /* --------------------------------------------------------------------
         * Tier 0 + Tier 2: Pure-Arb Certified Parallelogram-Gap O(1) Collapse
         *                  + Sorted-d_a Tropical-Slack Sparse Doubling
         * -------------------------------------------------------------------- */
        if (ctx->sparse_bounds_ok && arb_is_positive(ws->tau0_re)) {
            const slong shift_bits = (P_pc <= 64) ? (eff_bits + ctx->s + 6) : (P_pc + ctx->s + 20);
            double eps_q = 0.0;
            int eps_cert_ok = 1;
            {
                /* Exact 96-bit Arb certification matching doubling.c:
                 * verifies pi * Re(2^l * tau0) * (eps_q - 2^{-45}*(3*d_max_ub + eps_q)) > shift_bits * ln(2). */
                arb_t pi_c, ln2_c, tau_l, req_c, denom_c, eps_a, cush_a, eff_a, lhs_c, rhs_c;
                arf_t ub_e;
                arb_init(pi_c); arb_init(ln2_c); arb_init(tau_l);
                arb_init(req_c); arb_init(denom_c); arb_init(eps_a);
                arb_init(cush_a); arb_init(eff_a); arb_init(lhs_c); arb_init(rhs_c);
                arf_init(ub_e);

                arb_const_pi(pi_c, 96);
                arb_const_log2(ln2_c, 96);
                arb_mul_2exp_si(tau_l, ws->tau0_re, l);
                arb_mul_si(rhs_c, ln2_c, shift_bits, 96);
                arb_mul_si(req_c, ln2_c, shift_bits + 2, 96);
                arb_mul(denom_c, pi_c, tau_l, 96);
                arb_div(eps_a, req_c, denom_c, 96);
                arb_set_d(cush_a, 3.0 * ctx->d_max_ub);
                arb_add(cush_a, cush_a, eps_a, 96);
                arb_mul_2exp_si(cush_a, cush_a, -44);
                arb_add(eps_a, eps_a, cush_a, 96);
                arb_get_ubound_arf(ub_e, eps_a, 96);
                eps_q = arf_get_d(ub_e, ARF_RND_UP);
                if (!isfinite(eps_q) || eps_q <= 0.0) {
                    eps_cert_ok = 0;
                } else {
                    arb_set_d(eps_a, eps_q);
                    arb_set_d(cush_a, 3.0 * ctx->d_max_ub + eps_q);
                    arb_mul_2exp_si(cush_a, cush_a, -45);
                    arb_sub(eff_a, eps_a, cush_a, 96);
                    arb_mul(lhs_c, denom_c, eff_a, 96);
                    if (!arb_gt(lhs_c, rhs_c)) eps_cert_ok = 0;
                }

                arf_clear(ub_e);
                arb_clear(pi_c); arb_clear(ln2_c); arb_clear(tau_l);
                arb_clear(req_c); arb_clear(denom_c); arb_clear(eps_a);
                arb_clear(cush_a); arb_clear(eff_a); arb_clear(lhs_c); arb_clear(rhs_c);
            }

            const double min_gap_lb = is_shifted ? ctx->min_gapz_lb : ctx->min_gap0_lb;
            const double max_gap_lb = is_shifted ? ctx->max_gapz_lb : ctx->max_gap0_lb;

            /* Fast Path 0: ALL cosets collapse in O(1) via Parallelogram-Gap!
             * Total level cost: O(2^s) with ZERO m0/inv_m0 multiplications! */
            if (eps_cert_ok && 0.5 * min_gap_lb > eps_q) {
                mag_t cs_gap_tail, m_sq, m_cs_sum, mg_c, max_mgz;
                mag_init(cs_gap_tail); mag_init(m_sq); mag_init(m_cs_sum);
                mag_init(mg_c); mag_init(max_mgz);
                mag_zero(m_cs_sum); mag_zero(max_mgz);

                if (is_shifted) {
                    for (slong c = 0; c < n_cosets; c++) {
                        acb_get_mag(mg_c, gz_in + c);
                        mag_max(max_mgz, max_mgz, mg_c);
                        if (c >= 1) {
                            acb_get_mag(mg_c, g0_in + c);
                            mag_add(m_cs_sum, m_cs_sum, mg_c);
                        }
                    }
                    mag_mul(cs_gap_tail, max_mgz, m_cs_sum);
                } else {
                    for (slong c = 1; c < n_cosets; c++) {
                        acb_get_mag(mg_c, g0_in + c);
                        mag_mul(m_sq, mg_c, mg_c);
                        mag_add(m_cs_sum, m_cs_sum, m_sq);
                    }
                    mag_set(cs_gap_tail, m_cs_sum);
                }
                mag_mul_2exp_si(cs_gap_tail, cs_gap_tail, -shift_bits);

                for (slong a = 0; a < n_cosets; a++) {
                    if (!is_shifted) {
                        if (a == 0) acb_sqr(G_out + 0, g0_in + 0, P_pc);
                        else {
                            acb_mul(G_out + a, g0_in + 0, g0_in + a, P_pc);
                            acb_mul_2exp_si(G_out + a, G_out + a, 1);
                        }
                    } else {
                        acb_mul(G_out + a, gz_in + a, g0_in + 0, P_pc);
                    }
                    mag_add(arb_radref(acb_realref(G_out + a)), arb_radref(acb_realref(G_out + a)), cs_gap_tail);
                    mag_add(arb_radref(acb_imagref(G_out + a)), arb_radref(acb_imagref(G_out + a)), cs_gap_tail);
                }

                mag_clear(cs_gap_tail); mag_clear(m_sq); mag_clear(m_cs_sum);
                mag_clear(mg_c); mag_clear(max_mgz);
                if (stats) {
                    stats->ldexp_calls++;
                    if (0 > stats->max_delta_exp) stats->max_delta_exp = 0;
                }
                return 0;
            }

            /* Fast Path 2: Mixed Per-Coset O(1) Collapse + Sorted-d_a Tropical-Slack Sparse
             * Only entered when pruning or collapse is actually possible! */
            if (eps_cert_ok && (eps_q < 2.0 * ctx->d_max_ub || eps_q < 0.5 * max_gap_lb)) {
                if (!u_ready) {
                    for (slong c = 0; c < n_cosets; c++) {
                        acb_mul(u0 + c, g0_in + c, m0 + c, P_pc);
                        acb_get_mag(mag_u0 + c, u0 + c);
                    }
                    if (is_shifted) {
                        for (slong c = 0; c < n_cosets; c++) {
                            acb_mul(uz + c, gz_in + c, mz + c, P_pc);
                            acb_get_mag(mag_uz + c, uz + c);
                        }
                    }
                    u_ready = 1;
                }

                const slong *ord0 = ctx->ord0;
                const slong *rank0 = ctx->rank0;
                const double *d0_lb = ctx->d0_lb;
                const double *d0_lb_ord = ctx->d0_lb_ord;
                const double *d0_ub = ctx->d0_ub;
                const double *dz_lb = ctx->dz_lb;
                const double *dz_ub = ctx->dz_ub;
                const double *gap_lb = is_shifted ? ctx->gapz_lb : ctx->gap0_lb;
                mag_ptr mag_g0 = ws->mag_g0;
                mag_ptr mag_gz = ws->mag_gz;
                mag_ptr suf_mag_g0 = ws->suf_mag_g0;

                for (slong c = 0; c < n_cosets; c++) {
                    acb_get_mag(mag_g0 + c, g0_in + c);
                    if (is_shifted) acb_get_mag(mag_gz + c, gz_in + c);
                }

                mag_t mg0_max, max_mag_gz, max_pair_tail, cs_gap_tail, m_sq, m_cs_sum;
                mag_init(mg0_max); mag_init(max_mag_gz);
                mag_init(max_pair_tail); mag_init(cs_gap_tail);
                mag_init(m_sq); mag_init(m_cs_sum);
                mag_zero(mg0_max); mag_zero(max_mag_gz); mag_zero(m_cs_sum);

                if (is_shifted) {
                    mag_set(suf_mag_g0 + (n_cosets - 1), mag_g0 + ord0[n_cosets - 1]);
                    mag_max(mg0_max, mg0_max, mag_g0 + ord0[n_cosets - 1]);
                    for (slong i = n_cosets - 2; i >= 0; i--) {
                        const mag_struct *cur_m = mag_g0 + ord0[i];
                        mag_add(suf_mag_g0 + i, suf_mag_g0 + (i + 1), cur_m);
                        mag_max(mg0_max, mg0_max, cur_m);
                    }
                    for (slong c = 0; c < n_cosets; c++) {
                        mag_max(max_mag_gz, max_mag_gz, mag_gz + c);
                        if (c >= 1) mag_add(m_cs_sum, m_cs_sum, mag_g0 + c);
                    }
                    mag_mul(max_pair_tail, mg0_max, max_mag_gz);
                    mag_mul(cs_gap_tail, max_mag_gz, m_cs_sum);
                } else {
                    /* Exact Cauchy-Schwarz suffix sum of squares:
                     * sum_{c, c^a in S} |g0[c]||g0[c^a]| <= sum_{c in S} |g0[c]|^2 (2^s x tighter than (sum |g0|)^2!) */
                    const mag_struct *last_m = mag_g0 + ord0[n_cosets - 1];
                    mag_mul(suf_mag_g0 + (n_cosets - 1), last_m, last_m);
                    mag_max(mg0_max, mg0_max, last_m);
                    for (slong i = n_cosets - 2; i >= 0; i--) {
                        const mag_struct *cur_m = mag_g0 + ord0[i];
                        mag_mul(m_sq, cur_m, cur_m);
                        mag_add(suf_mag_g0 + i, suf_mag_g0 + (i + 1), m_sq);
                        mag_max(mg0_max, mg0_max, cur_m);
                    }
                    for (slong c = 1; c < n_cosets; c++) {
                        mag_mul(m_sq, mag_g0 + c, mag_g0 + c);
                        mag_add(m_cs_sum, m_cs_sum, m_sq);
                    }
                    mag_mul(max_pair_tail, mg0_max, mg0_max);
                    mag_set(cs_gap_tail, m_cs_sum);
                }
                mag_mul_2exp_si(max_pair_tail, max_pair_tail, -shift_bits);
                mag_mul_2exp_si(cs_gap_tail, cs_gap_tail, -shift_bits);

                fmpq_t gap_chk;
                fmpz_t de;
                acb_t prod, acc_q;
                mag_t neg_err, tmag;
                fmpq_init(gap_chk); fmpz_init(de);
                acb_init(prod); acb_init(acc_q);
                mag_init(neg_err); mag_init(tmag);

                const int use_si = ws->e0_is_si[l] && (!is_shifted || ws->ez_is_si[l]);
                int gap_err = 0;
                slong max_de = -1000000000L;

                for (slong a = 0; a < n_cosets; a++) {
                    if (0.5 * gap_lb[a] > eps_q) {
                        if (!is_shifted) {
                            if (a == 0) acb_sqr(G_out + 0, g0_in + 0, P_pc);
                            else {
                                acb_mul(G_out + a, g0_in + 0, g0_in + a, P_pc);
                                acb_mul_2exp_si(G_out + a, G_out + a, 1);
                            }
                        } else {
                            acb_mul(G_out + a, gz_in + a, g0_in + 0, P_pc);
                        }
                        mag_add(arb_radref(acb_realref(G_out + a)), arb_radref(acb_realref(G_out + a)), cs_gap_tail);
                        mag_add(arb_radref(acb_imagref(G_out + a)), arb_radref(acb_imagref(G_out + a)), cs_gap_tail);
                        if (0 > max_de) max_de = 0;
                        continue;
                    }

                    acb_zero(acc_q);
                    mag_zero(neg_err);
                    ulong skipped_cnt = 0;

                    if (!is_shifted) {
                        double half_thresh = 0.5 * (d0_ub[a] + eps_q) * (1.0 + 1e-11);
                        slong k_half = pc_lower_bound_d0(d0_lb, ord0, n_cosets, half_thresh);

                        if (k_half < n_cosets) {
                            mag_mul_2exp_si(tmag, suf_mag_g0 + k_half, -shift_bits);
                            mag_add(neg_err, neg_err, tmag);
                        }

                        const double cut_a = d0_ub[a] + eps_q;
                        if (use_si) {
                            const slong ea = e0_si[a];
                            for (slong i = 0; i < k_half; i++) {
                                slong c = ord0[i];
                                slong ca = c ^ a;
                                if (rank0[ca] < k_half && c > ca) continue;

                                if (d0_lb_ord[i] + d0_lb[ca] > cut_a) {
                                    skipped_cnt += (c == ca) ? 1UL : 2UL;
                                    continue;
                                }

                                slong de_si = e0_si[ca] + e0_si[c] - ea;
                                if (de_si > 0) {
                                    fmpq_add(gap_chk, nv->d0 + ca, nv->d0 + c);
                                    fmpq_sub(gap_chk, gap_chk, nv->d0 + a);
                                    if (fmpq_sgn(gap_chk) < 0) gap_err = 1;
                                }
                                if (de_si > max_de) max_de = de_si;
                                if (de_si < skip_de_thresh) {
                                    mag_mul(tmag, mag_u0 + ca, mag_u0 + c);
                                    mag_mul_2exp_si(tmag, tmag, (c == ca) ? de_si : (de_si + 1));
                                    mag_add(arb_radref(acb_realref(acc_q)), arb_radref(acb_realref(acc_q)), tmag);
                                    mag_add(arb_radref(acb_imagref(acc_q)), arb_radref(acb_imagref(acc_q)), tmag);
                                    continue;
                                }
                                if (c == ca) {
                                    acb_sqr(prod, u0 + c, P_pc);
                                    if (de_si != 0) acb_mul_2exp_si(prod, prod, de_si);
                                } else {
                                    acb_mul(prod, u0 + ca, u0 + c, P_pc);
                                    acb_mul_2exp_si(prod, prod, de_si + 1);
                                }
                                acb_add(acc_q, acc_q, prod, P_pc);
                            }
                        } else {
                            const fmpz *ea = e0 + a;
                            for (slong i = 0; i < k_half; i++) {
                                slong c = ord0[i];
                                slong ca = c ^ a;
                                if (rank0[ca] < k_half && c > ca) continue;

                                if (d0_lb_ord[i] + d0_lb[ca] > cut_a) {
                                    skipped_cnt += (c == ca) ? 1UL : 2UL;
                                    continue;
                                }

                                fmpz_add(de, e0 + ca, e0 + c);
                                fmpz_sub(de, de, ea);
                                if (fmpz_sgn(de) > 0) {
                                    fmpq_add(gap_chk, nv->d0 + ca, nv->d0 + c);
                                    fmpq_sub(gap_chk, gap_chk, nv->d0 + a);
                                    if (fmpq_sgn(gap_chk) < 0) gap_err = 1;
                                }
                                if (fmpz_fits_si(de)) {
                                    slong de_si = fmpz_get_si(de);
                                    if (de_si > max_de) max_de = de_si;
                                }
                                if (fmpz_cmp_si(de, skip_de_thresh) < 0) {
                                    mag_mul(tmag, mag_u0 + ca, mag_u0 + c);
                                    if (c != ca) mag_mul_2exp_si(tmag, tmag, 1);
                                    mag_mul_2exp_fmpz(tmag, tmag, de);
                                    mag_add(arb_radref(acb_realref(acc_q)), arb_radref(acb_realref(acc_q)), tmag);
                                    mag_add(arb_radref(acb_imagref(acc_q)), arb_radref(acb_imagref(acc_q)), tmag);
                                    continue;
                                }
                                if (c == ca) {
                                    acb_sqr(prod, u0 + c, P_pc);
                                } else {
                                    acb_mul(prod, u0 + ca, u0 + c, P_pc);
                                    acb_mul_2exp_si(prod, prod, 1);
                                }
                                acb_mul_2exp_fmpz(prod, prod, de);
                                acb_add(acc_q, acc_q, prod, P_pc);
                            }
                        }

                        if (skipped_cnt > 0) {
                            mag_mul_ui(tmag, max_pair_tail, skipped_cnt);
                            mag_add(neg_err, neg_err, tmag);
                        }
                        acb_mul(G_out + a, acc_q, inv_m0 + a, P_pc);
                        if (!mag_is_zero(neg_err)) {
                            mag_add(arb_radref(acb_realref(G_out + a)), arb_radref(acb_realref(G_out + a)), neg_err);
                            mag_add(arb_radref(acb_imagref(G_out + a)), arb_radref(acb_imagref(G_out + a)), neg_err);
                        }
                    } else {
                        double full_thresh = (dz_ub[a] + eps_q) * (1.0 + 1e-11);
                        slong k_full = pc_lower_bound_d0(d0_lb, ord0, n_cosets, full_thresh);

                        if (k_full < n_cosets) {
                            mag_mul(tmag, suf_mag_g0 + k_full, max_mag_gz);
                            mag_mul_2exp_si(tmag, tmag, -shift_bits);
                            mag_add(neg_err, neg_err, tmag);
                        }

                        const double cut_za = dz_ub[a] + eps_q;
                        if (use_si) {
                            const slong ea = ez_si[a];
                            for (slong i = 0; i < k_full; i++) {
                                slong c = ord0[i];
                                slong ca = c ^ a;

                                if (dz_lb[ca] + d0_lb_ord[i] > cut_za) {
                                    skipped_cnt++;
                                    continue;
                                }

                                slong de_si = ez_si[ca] + e0_si[c] - ea;
                                if (de_si > 0) {
                                    fmpq_add(gap_chk, nv->dz + ca, nv->d0 + c);
                                    fmpq_sub(gap_chk, gap_chk, nv->dz + a);
                                    if (fmpq_sgn(gap_chk) < 0) gap_err = 1;
                                }
                                if (de_si > max_de) max_de = de_si;
                                if (de_si < skip_de_thresh) {
                                    mag_mul(tmag, mag_uz + ca, mag_u0 + c);
                                    mag_mul_2exp_si(tmag, tmag, de_si);
                                    mag_add(arb_radref(acb_realref(acc_q)), arb_radref(acb_realref(acc_q)), tmag);
                                    mag_add(arb_radref(acb_imagref(acc_q)), arb_radref(acb_imagref(acc_q)), tmag);
                                    continue;
                                }
                                acb_mul(prod, uz + ca, u0 + c, P_pc);
                                if (de_si != 0) acb_mul_2exp_si(prod, prod, de_si);
                                acb_add(acc_q, acc_q, prod, P_pc);
                            }
                        } else {
                            const fmpz *ea = ez + a;
                            for (slong i = 0; i < k_full; i++) {
                                slong c = ord0[i];
                                slong ca = c ^ a;

                                if (dz_lb[ca] + d0_lb_ord[i] > cut_za) {
                                    skipped_cnt++;
                                    continue;
                                }

                                fmpz_add(de, ez + ca, e0 + c);
                                fmpz_sub(de, de, ea);
                                if (fmpz_sgn(de) > 0) {
                                    fmpq_add(gap_chk, nv->dz + ca, nv->d0 + c);
                                    fmpq_sub(gap_chk, gap_chk, nv->dz + a);
                                    if (fmpq_sgn(gap_chk) < 0) gap_err = 1;
                                }
                                if (fmpz_fits_si(de)) {
                                    slong de_si = fmpz_get_si(de);
                                    if (de_si > max_de) max_de = de_si;
                                }
                                if (fmpz_cmp_si(de, skip_de_thresh) < 0) {
                                    mag_mul(tmag, mag_uz + ca, mag_u0 + c);
                                    mag_mul_2exp_fmpz(tmag, tmag, de);
                                    mag_add(arb_radref(acb_realref(acc_q)), arb_radref(acb_realref(acc_q)), tmag);
                                    mag_add(arb_radref(acb_imagref(acc_q)), arb_radref(acb_imagref(acc_q)), tmag);
                                    continue;
                                }
                                acb_mul(prod, uz + ca, u0 + c, P_pc);
                                acb_mul_2exp_fmpz(prod, prod, de);
                                acb_add(acc_q, acc_q, prod, P_pc);
                            }
                        }

                        if (skipped_cnt > 0) {
                            mag_mul_ui(tmag, max_pair_tail, skipped_cnt);
                            mag_add(neg_err, neg_err, tmag);
                        }
                        acb_mul(G_out + a, acc_q, inv_mz + a, P_pc);
                        if (!mag_is_zero(neg_err)) {
                            mag_add(arb_radref(acb_realref(G_out + a)), arb_radref(acb_realref(G_out + a)), neg_err);
                            mag_add(arb_radref(acb_imagref(G_out + a)), arb_radref(acb_imagref(G_out + a)), neg_err);
                        }
                    }
                }

                mag_clear(mg0_max); mag_clear(max_mag_gz);
                mag_clear(max_pair_tail); mag_clear(cs_gap_tail);
                mag_clear(m_sq); mag_clear(m_cs_sum);
                mag_clear(neg_err); mag_clear(tmag);
                acb_clear(prod); acb_clear(acc_q);
                fmpz_clear(de); fmpq_clear(gap_chk);

                if (stats) {
                    stats->ldexp_calls++;
                    if (max_de > stats->max_delta_exp)
                        stats->max_delta_exp = max_de;
                }
                return gap_err ? -1 : 0;
            }
        }
    }

    /* ========================================================================
     * Contiguous Dense Symmetric-Folded 1-Cycle slong / fmpz Path
     * (Always used for s <= 5; fallback for s >= 6 when neither FWHT nor sparse prunes)
     * ======================================================================== */
    if (!u_ready) {
        for (slong c = 0; c < n_cosets; c++) {
            acb_mul(u0 + c, g0_in + c, m0 + c, P_pc);
            acb_get_mag(mag_u0 + c, u0 + c);
        }
        if (is_shifted) {
            for (slong c = 0; c < n_cosets; c++) {
                acb_mul(uz + c, gz_in + c, mz + c, P_pc);
                acb_get_mag(mag_uz + c, uz + c);
            }
        }
    }

    fmpq_t gap_chk;
    acb_t prod;
    mag_t tmag;
    fmpq_init(gap_chk);
    acb_init(prod);
    mag_init(tmag);

    int gap_err = 0;
    slong max_de = -1000000000L;

    if (!is_shifted && ws->e0_is_si[l]) {
        for (slong a = 0; a < n_cosets; a++) {
            acb_zero(G_out + a);
            const slong ea = e0_si[a];
            for (slong c = 0; c < n_cosets; c++) {
                slong ca = c ^ a;
                if (c > ca) continue;
                slong de_si = e0_si[ca] + e0_si[c] - ea;
                if (de_si > 0) {
                    fmpq_add(gap_chk, nv->d0 + ca, nv->d0 + c);
                    fmpq_sub(gap_chk, gap_chk, nv->d0 + a);
                    if (fmpq_sgn(gap_chk) < 0) gap_err = 1;
                }
                if (de_si > max_de) max_de = de_si;
                if (de_si < skip_de_thresh) {
                    mag_mul(tmag, mag_u0 + ca, mag_u0 + c);
                    mag_mul_2exp_si(tmag, tmag, (c < ca) ? (de_si + 1) : de_si);
                    mag_add(arb_radref(acb_realref(G_out + a)), arb_radref(acb_realref(G_out + a)), tmag);
                    mag_add(arb_radref(acb_imagref(G_out + a)), arb_radref(acb_imagref(G_out + a)), tmag);
                    continue;
                }
                if (c == ca) {
                    acb_sqr(prod, u0 + c, P_pc);
                    if (de_si != 0) acb_mul_2exp_si(prod, prod, de_si);
                } else {
                    acb_mul(prod, u0 + ca, u0 + c, P_pc);
                    acb_mul_2exp_si(prod, prod, de_si + 1);
                }
                acb_add(G_out + a, G_out + a, prod, P_pc);
            }
            acb_mul(G_out + a, G_out + a, inv_m0 + a, P_pc);
        }
    } else if (is_shifted && ws->e0_is_si[l] && ws->ez_is_si[l]) {
        for (slong a = 0; a < n_cosets; a++) {
            acb_zero(G_out + a);
            const slong ea = ez_si[a];
            for (slong c = 0; c < n_cosets; c++) {
                slong ca = c ^ a;
                slong de_si = ez_si[ca] + e0_si[c] - ea;
                if (de_si > 0) {
                    fmpq_add(gap_chk, nv->dz + ca, nv->d0 + c);
                    fmpq_sub(gap_chk, gap_chk, nv->dz + a);
                    if (fmpq_sgn(gap_chk) < 0) gap_err = 1;
                }
                if (de_si > max_de) max_de = de_si;
                if (de_si < skip_de_thresh) {
                    mag_mul(tmag, mag_uz + ca, mag_u0 + c);
                    mag_mul_2exp_si(tmag, tmag, de_si);
                    mag_add(arb_radref(acb_realref(G_out + a)), arb_radref(acb_realref(G_out + a)), tmag);
                    mag_add(arb_radref(acb_imagref(G_out + a)), arb_radref(acb_imagref(G_out + a)), tmag);
                    continue;
                }
                acb_mul(prod, uz + ca, u0 + c, P_pc);
                if (de_si != 0) acb_mul_2exp_si(prod, prod, de_si);
                acb_add(G_out + a, G_out + a, prod, P_pc);
            }
            acb_mul(G_out + a, G_out + a, inv_mz + a, P_pc);
        }
    } else {
        fmpz_t de;
        fmpz_init(de);
        if (!is_shifted) {
            for (slong a = 0; a < n_cosets; a++) {
                acb_zero(G_out + a);
                const fmpz *ea = e0 + a;
                for (slong c = 0; c < n_cosets; c++) {
                    slong ca = c ^ a;
                    if (c > ca) continue;
                    fmpz_add(de, e0 + ca, e0 + c);
                    fmpz_sub(de, de, ea);
                    if (fmpz_sgn(de) > 0) {
                        fmpq_add(gap_chk, nv->d0 + ca, nv->d0 + c);
                        fmpq_sub(gap_chk, gap_chk, nv->d0 + a);
                        if (fmpq_sgn(gap_chk) < 0) gap_err = 1;
                    }
                    if (fmpz_fits_si(de)) {
                        slong de_si = fmpz_get_si(de);
                        if (de_si > max_de) max_de = de_si;
                    }
                    if (fmpz_cmp_si(de, skip_de_thresh) < 0) {
                        mag_mul(tmag, mag_u0 + ca, mag_u0 + c);
                        if (c < ca) mag_mul_2exp_si(tmag, tmag, 1);
                        mag_mul_2exp_fmpz(tmag, tmag, de);
                        mag_add(arb_radref(acb_realref(G_out + a)), arb_radref(acb_realref(G_out + a)), tmag);
                        mag_add(arb_radref(acb_imagref(G_out + a)), arb_radref(acb_imagref(G_out + a)), tmag);
                        continue;
                    }
                    if (c == ca) {
                        acb_sqr(prod, u0 + c, P_pc);
                    } else {
                        acb_mul(prod, u0 + ca, u0 + c, P_pc);
                        acb_mul_2exp_si(prod, prod, 1);
                    }
                    acb_mul_2exp_fmpz(prod, prod, de);
                    acb_add(G_out + a, G_out + a, prod, P_pc);
                }
                acb_mul(G_out + a, G_out + a, inv_m0 + a, P_pc);
            }
        } else {
            for (slong a = 0; a < n_cosets; a++) {
                acb_zero(G_out + a);
                const fmpz *ea = ez + a;
                for (slong c = 0; c < n_cosets; c++) {
                    slong ca = c ^ a;
                    fmpz_add(de, ez + ca, e0 + c);
                    fmpz_sub(de, de, ea);
                    if (fmpz_sgn(de) > 0) {
                        fmpq_add(gap_chk, nv->dz + ca, nv->d0 + c);
                        fmpq_sub(gap_chk, gap_chk, nv->dz + a);
                        if (fmpq_sgn(gap_chk) < 0) gap_err = 1;
                    }
                    if (fmpz_fits_si(de)) {
                        slong de_si = fmpz_get_si(de);
                        if (de_si > max_de) max_de = de_si;
                    }
                    if (fmpz_cmp_si(de, skip_de_thresh) < 0) {
                        mag_mul(tmag, mag_uz + ca, mag_u0 + c);
                        mag_mul_2exp_fmpz(tmag, tmag, de);
                        mag_add(arb_radref(acb_realref(G_out + a)), arb_radref(acb_realref(G_out + a)), tmag);
                        mag_add(arb_radref(acb_imagref(G_out + a)), arb_radref(acb_imagref(G_out + a)), tmag);
                        continue;
                    }
                    acb_mul(prod, uz + ca, u0 + c, P_pc);
                    acb_mul_2exp_fmpz(prod, prod, de);
                    acb_add(G_out + a, G_out + a, prod, P_pc);
                }
                acb_mul(G_out + a, G_out + a, inv_mz + a, P_pc);
            }
        }
        fmpz_clear(de);
    }

    mag_clear(tmag);
    acb_clear(prod);
    fmpq_clear(gap_chk);

    if (stats) {
        stats->ldexp_calls++;
        if (max_de > stats->max_delta_exp)
            stats->max_delta_exp = max_de;
    }
    return gap_err ? -1 : 0;
}

/* Single top-down scalar pass at tau_pt saving exact locked g_{a, l}(tau_pt) (into save_h0/hz)
 * AND/OR G_{a, l}(tau_pt) for all l = 0 .. J_act_top (into G0_all/Gz_all). */
static int pc_eval_point_all_levels(
    acb_ptr G0_all,            /* if non-NULL: store G0[l*n_cosets+a] for l = 0..J_act_top */
    acb_ptr Gz_all,            /* if non-NULL: store Gz[l*n_cosets+a] for l = 0..J_act_top */
    double *min_G_out,         /* if non-NULL: min_a |G_{a, l}(tau_pt)| lower bound for l = 0..J_act_top */
    acb_ptr save_h0,           /* if non-NULL: store certified locked g0[0..J_seed] */
    acb_ptr save_hz,           /* if non-NULL: store certified locked gz[0..J_seed] */
    acb_ptr cur_0,             /* scratch length n_cosets */
    acb_ptr cur_z,             /* scratch length n_cosets, or NULL */
    acb_ptr tmp_G0,            /* scratch length n_cosets */
    acb_ptr tmp_Gz,            /* scratch length n_cosets, or NULL */
    acb_srcptr lock_h0,        /* certified hints at t_0: length (J_seed + 1) * n_cosets */
    acb_srcptr lock_hz,        /* certified hints at t_0: length (J_seed + 1) * n_cosets, or NULL */
    const acb_t tau_pt,
    double tau_re_lb,
    const fmpq *qX0,
    const fmpq *qXz,
    const fmpq_t lam1_sq,
    const theta_node_voronoi_t *nv,
    const pc_fast_ctx_t *ctx,
    pc_point_ws_t *ws,
    slong j_top,
    slong J_act_top,
    slong J_seed,
    slong P_pc,
    slong L_bits,
    slong B_bits,
    theta_doubling_stats_t *stats)
{
    (void)tau_re_lb; (void)L_bits; (void)B_bits; (void)qX0; (void)qXz;
    const slong s = nv->s;
    const slong n_cosets = nv->n_cosets;
    const int is_shifted = (lock_hz != NULL && cur_z != NULL);

    _acb_vec_set(cur_0, ctx->lead_0 + j_top * n_cosets, n_cosets);
    arb_t tail_top;
    arb_init(tail_top);
    theta_top_tail_bound_arb(tail_top, s, j_top, acb_realref(tau_pt), nv->gap_0, lam1_sq, 64);
    for (slong a = 0; a < n_cosets; a++)
        acb_add_error_arb(cur_0 + a, tail_top);

    if (is_shifted) {
        _acb_vec_set(cur_z, ctx->lead_z + j_top * n_cosets, n_cosets);
        theta_top_tail_bound_arb(tail_top, s, j_top, acb_realref(tau_pt), nv->gap_z, lam1_sq, 64);
        for (slong a = 0; a < n_cosets; a++)
            acb_add_error_arb(cur_z + a, tail_top);
    }
    arb_clear(tail_top);

    if (save_h0 != NULL) {
        for (slong l = j_top; l <= J_seed; l++) {
            _acb_vec_set(save_h0 + l * n_cosets, ctx->lead_0 + l * n_cosets, n_cosets);
            if (is_shifted && save_hz)
                _acb_vec_set(save_hz + l * n_cosets, ctx->lead_z + l * n_cosets, n_cosets);
        }
    }

    pc_ws_prepare_point(ws, ctx, nv, tau_pt, j_top);

    arb_t abs_c;
    arb_init(abs_c);
    arf_t lb;
    arf_init(lb);
    int ok = 1;

    for (slong l = j_top - 1; l >= 0 && ok; l--) {
        if (pc_doubling_step_from_ws(tmp_G0, cur_0, NULL, ctx, ws, nv, l, P_pc, stats) != 0) {
            ok = 0; break;
        }
        if (is_shifted) {
            if (pc_doubling_step_from_ws(tmp_Gz, cur_0, cur_z, ctx, ws, nv, l, P_pc, stats) != 0) {
                ok = 0; break;
            }
        }

        if (l <= J_act_top) {
            if (G0_all != NULL) _acb_vec_set(G0_all + l * n_cosets, tmp_G0, n_cosets);
            if (is_shifted && Gz_all != NULL) _acb_vec_set(Gz_all + l * n_cosets, tmp_Gz, n_cosets);

            if (min_G_out != NULL) {
                double mg = 1e300;
                for (slong a = 0; a < n_cosets; a++) {
                    if (acb_contains_zero(tmp_G0 + a)) { ok = 0; break; }
                    acb_abs(abs_c, tmp_G0 + a, 64);
                    arb_get_lbound_arf(lb, abs_c, 64);
                    double v = arf_get_d(lb, ARF_RND_DOWN);
                    if (v < mg) mg = v;
                    if (is_shifted) {
                        if (acb_contains_zero(tmp_Gz + a)) { ok = 0; break; }
                        acb_abs(abs_c, tmp_Gz + a, 64);
                        arb_get_lbound_arf(lb, abs_c, 64);
                        v = arf_get_d(lb, ARF_RND_DOWN);
                        if (v < mg) mg = v;
                    }
                }
                if (!ok || !(mg > 0.0)) { ok = 0; break; }
                min_G_out[l] = mg;
            }
        }

        if (l == 0 && save_h0 == NULL)
            break;

        for (slong a = 0; a < n_cosets; a++) {
            if (l <= J_seed) {
                if (!pc_sqrt_lock(cur_0 + a, tmp_G0 + a, lock_h0 + l * n_cosets + a, P_pc)) {
                    ok = 0; break;
                }
                if (save_h0 != NULL)
                    acb_set(save_h0 + l * n_cosets + a, cur_0 + a);
                if (is_shifted) {
                    if (!pc_sqrt_lock(cur_z + a, tmp_Gz + a, lock_hz + l * n_cosets + a, P_pc)) {
                        ok = 0; break;
                    }
                    if (save_hz != NULL)
                        acb_set(save_hz + l * n_cosets + a, cur_z + a);
                }
            } else {
                if (!pc_sqrt_lock(cur_0 + a, tmp_G0 + a, ctx->lead_0 + l * n_cosets + a, P_pc)) {
                    ok = 0; break;
                }
                if (is_shifted) {
                    if (!pc_sqrt_lock(cur_z + a, tmp_Gz + a, ctx->lead_z + l * n_cosets + a, P_pc)) {
                        ok = 0; break;
                    }
                }
            }
        }
    }

    arf_clear(lb);
    arb_clear(abs_c);
    return ok ? 0 : -1;
}

/* Single top-down scalar streaming pass at circle point w_m accumulating
 *   D_sum[l * n_cosets + a] += |G_{a,l}(w_m) - G_{a,l}(t_0)|
 * for ALL active levels l = J_act_top .. 0 in ONE O(j_top) pass!
 * Optionally returns max_rel_out = max_{l,a} |G_{a,l}(w_m) - G_{a,l}(t_0)| / |G_{a,l}(t_0)|
 * for instant first-point pre-screen at m = N/2 (w = t_0 - rho). */
static int pc_stream_circle_point(
    arb_ptr D_sum_0,           /* length (J_act_top + 1) * n_cosets, accumulated += */
    arb_ptr D_sum_z,           /* length (J_act_top + 1) * n_cosets, or NULL */
    double *max_rel_out,       /* if non-NULL: max relative variation observed at this point */
    const uint8_t *act0,       /* per-coset active mask (0 = already constant-disk certified!) */
    const uint8_t *actz,       /* shifted active mask, or NULL */
    acb_srcptr G0_all,         /* center G0[l*n_cosets+a] */
    acb_srcptr Gz_all,         /* center Gz[l*n_cosets+a], or NULL */
    acb_ptr cur_0,             /* thread-local scratch length n_cosets */
    acb_ptr cur_z,             /* thread-local scratch length n_cosets, or NULL */
    acb_ptr tmp_G0,            /* thread-local scratch length n_cosets */
    acb_ptr tmp_Gz,            /* thread-local scratch length n_cosets, or NULL */
    acb_srcptr lock_h0,
    acb_srcptr lock_hz,
    const acb_t w_m,
    double w_re_lb,
    const fmpq *qX0,
    const fmpq *qXz,
    const fmpq_t lam1_sq,
    const theta_node_voronoi_t *nv,
    const pc_fast_ctx_t *ctx,
    pc_point_ws_t *ws,
    const arb_t pre_tail0,
    const arb_t pre_tailz,
    slong j_top,
    slong J_act_top,
    slong J_seed,
    slong P_pc,
    slong L_bits,
    slong B_bits,
    theta_doubling_stats_t *stats)
{
    (void)w_re_lb; (void)L_bits; (void)B_bits; (void)qX0; (void)qXz; (void)lam1_sq;
    const slong n_cosets = nv->n_cosets;
    const int is_shifted = (lock_hz != NULL && cur_z != NULL && D_sum_z != NULL);

    _acb_vec_set(cur_0, ctx->lead_0 + j_top * n_cosets, n_cosets);
    for (slong a = 0; a < n_cosets; a++)
        acb_add_error_arb(cur_0 + a, pre_tail0);

    if (is_shifted) {
        _acb_vec_set(cur_z, ctx->lead_z + j_top * n_cosets, n_cosets);
        for (slong a = 0; a < n_cosets; a++)
            acb_add_error_arb(cur_z + a, pre_tailz);
    }

    pc_ws_prepare_point(ws, ctx, nv, w_m, j_top);

    acb_t diff_c;
    acb_init(diff_c);
    arb_t diff_abs, g_abs;
    arb_init(diff_abs); arb_init(g_abs);
    double max_rel = 0.0;
    int ok = 1;

    for (slong l = j_top - 1; l >= 0 && ok; l--) {
        if (pc_doubling_step_from_ws(tmp_G0, cur_0, NULL, ctx, ws, nv, l, P_pc, stats) != 0) {
            ok = 0; break;
        }
        if (is_shifted) {
            if (pc_doubling_step_from_ws(tmp_Gz, cur_0, cur_z, ctx, ws, nv, l, P_pc, stats) != 0) {
                ok = 0; break;
            }
        }

        if (l <= J_act_top) {
            const slong off = l * n_cosets;
            for (slong a = 0; a < n_cosets; a++) {
                if (act0 == NULL || act0[off + a]) {
                    acb_sub(diff_c, tmp_G0 + a, G0_all + off + a, P_pc);
                    acb_abs(diff_abs, diff_c, P_pc);
                    arb_add(D_sum_0 + off + a, D_sum_0 + off + a, diff_abs, P_pc);
                    if (max_rel_out) {
                        acb_abs(g_abs, G0_all + off + a, 64);
                        double dd = arf_get_d(arb_midref(diff_abs), ARF_RND_UP);
                        double gg = arf_get_d(arb_midref(g_abs), ARF_RND_DOWN);
                        if (gg > 0.0 && dd / gg > max_rel) max_rel = dd / gg;
                    }
                }
                if (is_shifted && (actz == NULL || actz[off + a])) {
                    acb_sub(diff_c, tmp_Gz + a, Gz_all + off + a, P_pc);
                    acb_abs(diff_abs, diff_c, P_pc);
                    arb_add(D_sum_z + off + a, D_sum_z + off + a, diff_abs, P_pc);
                    if (max_rel_out) {
                        acb_abs(g_abs, Gz_all + off + a, 64);
                        double dd = arf_get_d(arb_midref(diff_abs), ARF_RND_UP);
                        double gg = arf_get_d(arb_midref(g_abs), ARF_RND_DOWN);
                        if (gg > 0.0 && dd / gg > max_rel) max_rel = dd / gg;
                    }
                }
            }
        }

        if (l == 0) break;

        for (slong a = 0; a < n_cosets; a++) {
            if (l <= J_seed) {
                if (!pc_sqrt_lock(cur_0 + a, tmp_G0 + a, lock_h0 + l * n_cosets + a, P_pc)) {
                    ok = 0; break;
                }
                if (is_shifted) {
                    if (!pc_sqrt_lock(cur_z + a, tmp_Gz + a, lock_hz + l * n_cosets + a, P_pc)) {
                        ok = 0; break;
                    }
                }
            } else {
                if (!pc_sqrt_lock(cur_0 + a, tmp_G0 + a, ctx->lead_0 + l * n_cosets + a, P_pc)) {
                    ok = 0; break;
                }
                if (is_shifted) {
                    if (!pc_sqrt_lock(cur_z + a, tmp_Gz + a, ctx->lead_z + l * n_cosets + a, P_pc)) {
                        ok = 0; break;
                    }
                }
            }
        }
    }

    if (max_rel_out) *max_rel_out = max_rel;
    arb_clear(diff_abs); arb_clear(g_abs);
    acb_clear(diff_c);
    return ok ? 0 : -1;
}

/* Exact outward-rounded single-circle aliasing tail on |t - t_0| <= rho < delta:
 *   T_alias(rho, delta, N, M_j) = M_j * ( q^N / (1 - q) + q^(N+1) / ((1 - q) * (1 - q^N)) )
 * where q = rho / delta. */
static void pc_aliasing_tail_arb(
    arb_t tail_out,
    const arb_t M_j,
    double rho,
    double delta,
    slong N,
    slong prec)
{
    arb_t r_a, dl, q, qN, one_m_q, one_m_qN, t1, t2;
    arb_init(r_a); arb_init(dl); arb_init(q); arb_init(qN);
    arb_init(one_m_q); arb_init(one_m_qN); arb_init(t1); arb_init(t2);

    arb_set_d(r_a, rho);
    arb_set_d(dl, delta);
    arb_div(q, r_a, dl, prec);
    arb_pow_ui(qN, q, (ulong)N, prec);

    arb_sub_si(one_m_q, q, 1, prec);
    arb_neg(one_m_q, one_m_q); /* 1 - q */

    arb_sub_si(one_m_qN, qN, 1, prec);
    arb_neg(one_m_qN, one_m_qN); /* 1 - q^N */

    arb_div(t1, qN, one_m_q, prec); /* q^N / (1 - q) */

    arb_mul(t2, qN, q, prec);       /* q^(N+1) */
    arb_mul(one_m_qN, one_m_qN, one_m_q, prec);
    arb_div(t2, t2, one_m_qN, prec);

    arb_add(tail_out, t1, t2, prec);
    arb_mul(tail_out, tail_out, M_j, prec);

    arb_clear(r_a); arb_clear(dl); arb_clear(q); arb_clear(qN);
    arb_clear(one_m_q); arb_clear(one_m_qN); arb_clear(t1); arb_clear(t2);
}

/* Certify the closed disk |t - t_0| <= rho simultaneously for ALL active levels j = J_act_top .. 0
 * using ONE circle of N_use points (O(N_use * J) work, O(J * 2^s) real D_sum RAM, 0% sign error).
 * Returns:
 *   0  iff 100%-certified zero-free on |t - t_0| <= rho (setting *step_ratio_out)
 *  -2  if first-point pre-screen at m=N/2 (t_0 - rho) predicts overshoot (setting *suggest_scale_out)
 *  -1  if full check failed (shrink rho). */
static int pc_certify_single_circle(
    double *step_ratio_out,
    double *suggest_scale_out,
    slong *N_use_out,
    double *delta_out,
    slong *J_act_top_out,
    const acb_t t_0,
    double t0_re,
    double rho,
    acb_srcptr lock_h0,
    acb_srcptr lock_hz,
    acb_ptr G0_all,            /* reused (J_seed + 1) * n_cosets buffer */
    acb_ptr Gz_all,            /* reused (J_seed + 1) * n_cosets buffer, or NULL */
    int *center_valid_io,
    slong *center_J_act_io,
    double *min_G_cache,       /* length J_seed + 1 */
    acb_ptr cur_0,
    acb_ptr cur_z,
    acb_ptr tmp_G0,
    acb_ptr tmp_Gz,
    arb_ptr D_sum_0,           /* length (J_seed + 1) * n_cosets */
    arb_ptr D_sum_z,           /* length (J_seed + 1) * n_cosets, or NULL */
    const fmpq *qX0,
    const fmpq *qXz,
    const fmpq_t lam1_sq,
    double lam1_sq_d,
    const theta_node_voronoi_t *nv,
    const pc_fast_ctx_t *ctx,
    pc_point_ws_t *ws,
    pc_omp_pool_t *omp_pool,
    slong j_top,
    slong J_seed,
    slong P_pc,
    slong L_bits,
    slong B_bits,
    slong *stream_evals_io,
    double *max_ratio_io,
    theta_doubling_stats_t *stats)
{
    (void)lam1_sq_d;
    const slong s = nv->s;
    const slong n_cosets = nv->n_cosets;
    const int is_shifted = (lock_hz != NULL && cur_z != NULL);

    /* Choose analyticity radius delta < Re(t_0) balancing rho/delta vs majorant M_j,
     * and certify strictly in Arb that Re(t_0) - delta > 0 and Re(t_0) - rho > 0. */
    double delta = fmin(0.76 * t0_re, fmax(2.40 * rho, 0.50 * t0_re));
    if (rho >= 0.48 * delta || t0_re - delta <= 0.10 * t0_re)
        return -1;

    arb_t rho_a, delta_a, min_re_disk_a, min_re_an_a;
    arb_init(rho_a); arb_init(delta_a); arb_init(min_re_disk_a); arb_init(min_re_an_a);
    arb_set_d(rho_a, rho);
    arb_set_d(delta_a, delta);
    arb_sub(min_re_disk_a, acb_realref(t_0), rho_a, P_pc);
    arb_sub(min_re_an_a, acb_realref(t_0), delta_a, P_pc);
    if (!arb_is_positive(min_re_disk_a) || !arb_is_positive(min_re_an_a) || !arb_lt(rho_a, delta_a)) {
        arb_clear(rho_a); arb_clear(delta_a); arb_clear(min_re_disk_a); arb_clear(min_re_an_a);
        return -1;
    }

    /* Find highest level J_act_top <= J_seed not already constant-disk certified (< 1/8 tail)
     * via O(1) pure-Arb comparison against precomputed S_thresh_max! */
    slong J_act_top = -1;
    arb_t sc_j;
    arb_init(sc_j);
    for (slong j = J_seed; j >= 0; j--) {
        arb_mul_2exp_si(sc_j, min_re_disk_a, j);
        if (!arb_ge(sc_j, ctx->S_thresh_max)) {
            J_act_top = j;
            break;
        }
    }

    /* If ALL levels 0..J_seed are constant-disk certified, zero samples needed! */
    if (J_act_top < 0) {
        arb_clear(sc_j);
        arb_clear(rho_a); arb_clear(delta_a); arb_clear(min_re_disk_a); arb_clear(min_re_an_a);
        if (step_ratio_out) *step_ratio_out = 0.05;
        if (N_use_out) *N_use_out = 0;
        if (delta_out) *delta_out = delta;
        if (J_act_top_out) *J_act_top_out = -1;
        return 0;
    }

    const slong L_act = J_act_top + 1;
    const slong tot_entries = L_act * n_cosets;

    /* Per-Coset Adaptive Constant-Disk Masking in O(L_act * 2^s) pure-Arb comparisons:
     * Certifies via precomputed S_thresh[a] which (a, j) pairs ALREADY satisfy tail < 1/8
     * across |t - t_0| <= rho (zero DFT sampling or modulus checks!). */
    uint8_t *act0 = (uint8_t *)calloc((size_t)tot_entries, sizeof(uint8_t));
    uint8_t *actz = is_shifted ? (uint8_t *)calloc((size_t)tot_entries, sizeof(uint8_t)) : NULL;
    uint8_t *lvl_act = (uint8_t *)calloc((size_t)L_act, sizeof(uint8_t));
    for (slong j = 0; j < L_act; j++) {
        arb_mul_2exp_si(sc_j, min_re_disk_a, j);
        const slong off = j * n_cosets;
        for (slong a = 0; a < n_cosets; a++) {
            if (!arb_ge(sc_j, ctx->S_thresh_0 + a)) {
                act0[off + a] = 1;
                lvl_act[j] = 1;
            }
            if (is_shifted && !arb_ge(sc_j, ctx->S_thresh_z + a)) {
                actz[off + a] = 1;
                lvl_act[j] = 1;
            }
        }
    }
    arb_clear(sc_j);

    int any_active = 0;
    for (slong j = 0; j < L_act; j++) if (lvl_act[j]) any_active = 1;
    if (!any_active) {
        arb_clear(rho_a); arb_clear(delta_a); arb_clear(min_re_disk_a); arb_clear(min_re_an_a);
        free(act0); if (actz) free(actz); free(lvl_act);
        if (step_ratio_out) *step_ratio_out = 0.05;
        if (N_use_out) *N_use_out = 0;
        if (delta_out) *delta_out = delta;
        if (J_act_top_out) *J_act_top_out = -1;
        return 0;
    }

    /* 1. Compute exact G_{a, l}(t_0) for ALL l = 0..J_act_top ONCE per t_0 */
    if (!(*center_valid_io) || *center_J_act_io < J_act_top) {
        if (pc_eval_point_all_levels(
                G0_all, is_shifted ? Gz_all : NULL, min_G_cache,
                NULL, NULL, cur_0, cur_z, tmp_G0, tmp_Gz,
                lock_h0, lock_hz, t_0, t0_re, qX0, qXz, lam1_sq, nv, ctx, ws,
                j_top, J_act_top, J_seed, P_pc, L_bits, B_bits, stats) != 0) {
            arb_clear(rho_a); arb_clear(delta_a); arb_clear(min_re_disk_a); arb_clear(min_re_an_a);
            free(act0); if (actz) free(actz); free(lvl_act);
            return -1;
        }
        if (stream_evals_io) (*stream_evals_io)++;
        *center_valid_io = 1;
        *center_J_act_io = J_act_top;
    }

    /* Compute active-only minimum modulus min_G_act[j] so already-locked cosets don't inflate N_use */
    double *min_G_act = (double *)malloc((size_t)L_act * sizeof(double));
    {
        arb_t abs_t; arf_t lb_t;
        arb_init(abs_t); arf_init(lb_t);
        for (slong j = 0; j < L_act; j++) {
            double mg = 1e300;
            const slong off = j * n_cosets;
            for (slong a = 0; a < n_cosets; a++) {
                if (act0[off + a]) {
                    acb_abs(abs_t, G0_all + off + a, 64);
                    arb_get_lbound_arf(lb_t, abs_t, 64);
                    double v = arf_get_d(lb_t, ARF_RND_DOWN);
                    if (v < mg) mg = v;
                }
                if (is_shifted && actz[off + a]) {
                    acb_abs(abs_t, Gz_all + off + a, 64);
                    arb_get_lbound_arf(lb_t, abs_t, 64);
                    double v = arf_get_d(lb_t, ARF_RND_DOWN);
                    if (v < mg) mg = v;
                }
            }
            min_G_act[j] = mg;
        }
        arb_clear(abs_t); arf_clear(lb_t);
    }

    /* 2. Choose minimal N_use in {3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64} so aliasing tail
     *    T_alias(rho, delta, N_use, M_j) <= 0.14 * (15/16) * min_G_act[j] for ALL active j!
     *    Majorant M_arr[j] = E(s, 2^j * (Re(t_0) - delta) * lam_1^2)^2 computed in pure Arb. */
    static const slong N_sched[11] = {3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64};
    arb_ptr M_arr = _arb_vec_init(L_act);
    arb_ptr tail_arr = _arb_vec_init(L_act);
    arb_t t_cap, l1_arb, scale_an_a, E_an_a;
    arb_init(t_cap); arb_init(l1_arb); arb_init(scale_an_a); arb_init(E_an_a);
    arb_set_fmpq(l1_arb, lam1_sq, 64);

    for (slong j = 0; j < L_act; j++) {
        if (!lvl_act[j]) {
            arb_zero(M_arr + j);
            continue;
        }
        arb_mul(scale_an_a, min_re_an_a, l1_arb, 64);
        arb_mul_2exp_si(scale_an_a, scale_an_a, j);
        theta_shell_E_ub_arb(E_an_a, s, scale_an_a, 64);
        arb_sqr(M_arr + j, E_an_a, 64);
        arf_t ub_m;
        arf_init(ub_m);
        arb_get_ubound_arf(ub_m, M_arr + j, 64);
        arb_set_arf(M_arr + j, ub_m);
        arf_clear(ub_m);
    }
    arb_t pre_tail0, pre_tailz;
    arb_init(pre_tail0); arb_init(pre_tailz);
    theta_top_tail_bound_arb(pre_tail0, s, j_top, min_re_disk_a, nv->gap_0, lam1_sq, 64);
    if (is_shifted)
        theta_top_tail_bound_arb(pre_tailz, s, j_top, min_re_disk_a, nv->gap_z, lam1_sq, 64);
    else
        arb_zero(pre_tailz);

    arb_clear(l1_arb); arb_clear(scale_an_a); arb_clear(E_an_a);
    arb_clear(rho_a); arb_clear(delta_a); arb_clear(min_re_disk_a); arb_clear(min_re_an_a);

    slong N_use = -1;
    for (int ni = 0; ni < 11; ni++) {
        slong Nc = N_sched[ni];
        int tail_ok = 1;
        for (slong j = 0; j < L_act; j++) {
            if (!lvl_act[j]) continue;
            pc_aliasing_tail_arb(tail_arr + j, M_arr + j, rho, delta, Nc, 64);
            arb_set_d(t_cap, 0.22 * 0.9375 * min_G_act[j]);
            if (!arb_lt(tail_arr + j, t_cap)) {
                tail_ok = 0;
                break;
            }
        }
        if (tail_ok) {
            N_use = Nc;
            break;
        }
    }
    arb_clear(t_cap);
    free(min_G_act);

    if (N_use < 0) {
        arb_clear(pre_tail0); arb_clear(pre_tailz);
        free(act0); if (actz) free(actz); free(lvl_act);
        _arb_vec_clear(M_arr, L_act);
        _arb_vec_clear(tail_arr, L_act);
        if (suggest_scale_out) *suggest_scale_out = 0.55;
        return -2;
    }

    /* Recompute exact certified aliasing tails at full P_pc precision */
    for (slong j = 0; j < L_act; j++)
        if (lvl_act[j]) pc_aliasing_tail_arb(tail_arr + j, M_arr + j, rho, delta, N_use, P_pc);
    _arb_vec_clear(M_arr, L_act);

    /* Zero real streaming accumulators D_sum[0..L_act*n_cosets - 1] */
    for (slong idx = 0; idx < tot_entries; idx++) {
        arb_zero(D_sum_0 + idx);
        if (is_shifted) arb_zero(D_sum_z + idx);
    }

    /* 3. Zero-waste first-point evaluation at m_first = N_use / 2 (exact w_{m_first}):
     *    Accumulates straight into D_sum AND predicts if rho is oversized before evaluating N_use - 1 points! */
    const slong m_first = N_use / 2;
    acb_t w_first;
    arb_t r_arb;
    acb_init(w_first);
    arb_init(r_arb);
    arb_set_d(r_arb, rho);
    if ((N_use & 1) == 0) {
        acb_sub_arb(w_first, t_0, r_arb, P_pc);
    } else {
        arb_t ang_f, sv_f, cv_f;
        arb_init(ang_f); arb_init(sv_f); arb_init(cv_f);
        arb_set_si(ang_f, 2 * m_first);
        arb_div_si(ang_f, ang_f, N_use, P_pc);
        arb_sin_cos_pi(sv_f, cv_f, ang_f, P_pc);
        arb_mul(cv_f, cv_f, r_arb, P_pc);
        arb_mul(sv_f, sv_f, r_arb, P_pc);
        acb_set_arb_arb(w_first, cv_f, sv_f);
        acb_add(w_first, w_first, t_0, P_pc);
        arb_clear(ang_f); arb_clear(sv_f); arb_clear(cv_f);
    }

    arf_t lb_re;
    arf_init(lb_re);
    arb_get_lbound_arf(lb_re, acb_realref(w_first), 64);
    double w_first_re = arf_get_d(lb_re, ARF_RND_DOWN);
    arf_clear(lb_re);

    double first_max_rel = 0.0;
    int ok = (pc_stream_circle_point(
        D_sum_0, is_shifted ? D_sum_z : NULL, &first_max_rel,
        act0, actz,
        G0_all, is_shifted ? Gz_all : NULL,
        cur_0, cur_z, tmp_G0, tmp_Gz,
        lock_h0, lock_hz, w_first, w_first_re,
        qX0, qXz, lam1_sq, nv, ctx, ws, pre_tail0, pre_tailz,
        j_top, J_act_top, J_seed, P_pc, L_bits, B_bits, stats) == 0);
    if (stream_evals_io) (*stream_evals_io)++;
    acb_clear(w_first);

    if (!ok) {
        arb_clear(pre_tail0); arb_clear(pre_tailz);
        free(act0); if (actz) free(actz); free(lvl_act);
        arb_clear(r_arb);
        _arb_vec_clear(tail_arr, L_act);
        if (suggest_scale_out) *suggest_scale_out = 0.50;
        return -2;
    }

    /* Fast pre-screen: m_first is on the left edge (worst-case Re), so allow 1.55x before shrinking */
    double pred_r = ((double)(N_use - 1) * first_max_rel) / 0.9375;
    if (pred_r > 1.55) {
        double sc = 0.85 / pred_r;
        if (sc > 0.72) sc = 0.72;
        if (sc < 0.25) sc = 0.25;
        if (suggest_scale_out) *suggest_scale_out = sc;
        arb_clear(pre_tail0); arb_clear(pre_tailz);
        free(act0); if (actz) free(actz); free(lvl_act);
        arb_clear(r_arb);
        _arb_vec_clear(tail_arr, L_act);
        return -2;
    }

    /* 4. Stream remaining N_use - 1 circle points (parallelized with persistent pool when s >= 4!) */
    int use_omp = 0;
#ifdef _OPENMP
    if (omp_pool && omp_pool->max_thr > 1 && !omp_in_parallel() && n_cosets >= 16 && N_use >= 3)
        use_omp = 1;
#endif

    if (use_omp) {
#ifdef _OPENMP
        int par_ok = 1;
        slong par_evals = 0;
        slong n_thr = N_use - 1;
        if (n_thr > omp_pool->max_thr) n_thr = omp_pool->max_thr;
        #pragma omp parallel num_threads(n_thr)
        {
            const int tid = omp_get_thread_num();
            pc_point_ws_t *l_ws = omp_pool->ws + tid;
            acb_ptr l_cur0 = omp_pool->cur0[tid];
            acb_ptr l_curz = is_shifted ? omp_pool->curz[tid] : NULL;
            acb_ptr l_tmp0 = omp_pool->tmp0[tid];
            acb_ptr l_tmpz = is_shifted ? omp_pool->tmpz[tid] : NULL;
            arb_ptr l_D0   = omp_pool->D0[tid];
            arb_ptr l_Dz   = is_shifted ? omp_pool->Dz[tid] : NULL;
            for (slong i = 0; i < tot_entries; i++) {
                arb_zero(l_D0 + i);
                if (is_shifted) arb_zero(l_Dz + i);
            }

            acb_t w_m; acb_init(w_m);
            arb_t ang, sv, cv, r_loc;
            arb_init(ang); arb_init(sv); arb_init(cv); arb_init(r_loc);
            arb_set_d(r_loc, rho);
            arf_t lb_loc; arf_init(lb_loc);
            theta_doubling_stats_t l_stats = {0, 0, 0};
            slong l_evals = 0;
            int t_ok = 1;

            #pragma omp for schedule(static)
            for (slong m = 0; m < N_use; m++) {
                if (m == m_first) continue;
                int cur_ok;
                #pragma omp atomic read
                cur_ok = par_ok;
                if (!cur_ok || !t_ok) continue;

                arb_set_si(ang, 2 * m);
                arb_div_si(ang, ang, N_use, P_pc);
                arb_sin_cos_pi(sv, cv, ang, P_pc);
                arb_mul(cv, cv, r_loc, P_pc);
                arb_mul(sv, sv, r_loc, P_pc);
                acb_set_arb_arb(w_m, cv, sv);
                acb_add(w_m, w_m, t_0, P_pc);

                arb_get_lbound_arf(lb_loc, acb_realref(w_m), 64);
                double w_re_lb = arf_get_d(lb_loc, ARF_RND_DOWN);

                if (pc_stream_circle_point(
                        l_D0, l_Dz, NULL, act0, actz,
                        G0_all, is_shifted ? Gz_all : NULL,
                        l_cur0, l_curz, l_tmp0, l_tmpz,
                        lock_h0, lock_hz, w_m, w_re_lb,
                        qX0, qXz, lam1_sq, nv, ctx, l_ws, pre_tail0, pre_tailz,
                        j_top, J_act_top, J_seed, P_pc, L_bits, B_bits, &l_stats) != 0) {
                    t_ok = 0;
                    #pragma omp atomic write
                    par_ok = 0;
                }
                l_evals++;
            }

            #pragma omp critical(pc_stream_reduce)
            {
                if (t_ok && par_ok) {
                    for (slong i = 0; i < tot_entries; i++) {
                        arb_add(D_sum_0 + i, D_sum_0 + i, l_D0 + i, P_pc);
                        if (is_shifted)
                            arb_add(D_sum_z + i, D_sum_z + i, l_Dz + i, P_pc);
                    }
                }
                par_evals += l_evals;
                if (stats) {
                    stats->fwht_calls += l_stats.fwht_calls;
                    stats->ldexp_calls += l_stats.ldexp_calls;
                    if (l_stats.max_delta_exp > stats->max_delta_exp)
                        stats->max_delta_exp = l_stats.max_delta_exp;
                }
            }

            arf_clear(lb_loc);
            arb_clear(ang); arb_clear(sv); arb_clear(cv); arb_clear(r_loc);
            acb_clear(w_m);
        }
        if (stream_evals_io) *stream_evals_io += par_evals;
        ok = par_ok;
#endif
    } else {
        acb_t w_m; acb_init(w_m);
        arb_t ang, sv, cv;
        arb_init(ang); arb_init(sv); arb_init(cv);
        arf_t lb_loc; arf_init(lb_loc);

        for (slong m = 0; m < N_use && ok; m++) {
            if (m == m_first) continue;

            arb_set_si(ang, 2 * m);
            arb_div_si(ang, ang, N_use, P_pc);
            arb_sin_cos_pi(sv, cv, ang, P_pc);
            arb_mul(cv, cv, r_arb, P_pc);
            arb_mul(sv, sv, r_arb, P_pc);
            acb_set_arb_arb(w_m, cv, sv);
            acb_add(w_m, w_m, t_0, P_pc);

            arb_get_lbound_arf(lb_loc, acb_realref(w_m), 64);
            double w_re_lb = arf_get_d(lb_loc, ARF_RND_DOWN);

            if (pc_stream_circle_point(
                    D_sum_0, is_shifted ? D_sum_z : NULL, NULL, act0, actz,
                    G0_all, is_shifted ? Gz_all : NULL,
                    cur_0, cur_z, tmp_G0, tmp_Gz,
                    lock_h0, lock_hz, w_m, w_re_lb,
                    qX0, qXz, lam1_sq, nv, ctx, ws, pre_tail0, pre_tailz,
                    j_top, J_act_top, J_seed, P_pc, L_bits, B_bits, stats) != 0) {
                ok = 0;
                break;
            }
            if (stream_evals_io) (*stream_evals_io)++;
        }

        arf_clear(lb_loc);
        arb_clear(ang); arb_clear(sv); arb_clear(cv);
        acb_clear(w_m);
    }

    arb_clear(pre_tail0); arb_clear(pre_tailz);
    arb_clear(r_arb);
    if (!ok) {
        free(act0); if (actz) free(actz); free(lvl_act);
        _arb_vec_clear(tail_arr, L_act);
        return -1;
    }

    /* 5. Strict full-P_pc outward-rounded Arb verification across ALL active levels j = J_act_top .. 0
     *    and ALL cosets a = 0..2^s-1:
     *      ((N_use - 1) / N_use) * D_sum[j, a] + T_alias(rho, delta, N_use, M_j) < (15/16) * |G_{a,j}(t_0)| */
    arb_t coeff, one_minus_gamma, lhs_b, rhs_b, abs_c, rat_b;
    arb_init(coeff); arb_init(one_minus_gamma);
    arb_init(lhs_b); arb_init(rhs_b); arb_init(abs_c); arb_init(rat_b);

    arb_set_si(coeff, N_use - 1);
    arb_div_si(coeff, coeff, N_use, P_pc);
    arb_set_si(one_minus_gamma, 15);
    arb_mul_2exp_si(one_minus_gamma, one_minus_gamma, -4); /* 15/16 */

    double step_max_r = 0.0;
    arf_t ub;
    arf_init(ub);

    for (slong j = J_act_top; j >= 0 && ok; j--) {
        if (!lvl_act[j]) continue;
        const slong off = j * n_cosets;
        for (slong a = 0; a < n_cosets; a++) {
            if (act0[off + a]) {
                arb_mul(lhs_b, D_sum_0 + off + a, coeff, P_pc);
                arb_add(lhs_b, lhs_b, tail_arr + j, P_pc);

                acb_abs(abs_c, G0_all + off + a, P_pc);
                arb_mul(rhs_b, abs_c, one_minus_gamma, P_pc);

                if (!arb_lt(lhs_b, rhs_b)) {
                    ok = 0;
                    break;
                }
                arb_div(rat_b, lhs_b, rhs_b, 64);
                arb_get_ubound_arf(ub, rat_b, 64);
                double r_d = arf_get_d(ub, ARF_RND_UP);
                if (r_d > step_max_r) step_max_r = r_d;
                if (max_ratio_io && r_d > *max_ratio_io) *max_ratio_io = r_d;
            }

            if (is_shifted && actz[off + a]) {
                arb_mul(lhs_b, D_sum_z + off + a, coeff, P_pc);
                arb_add(lhs_b, lhs_b, tail_arr + j, P_pc);

                acb_abs(abs_c, Gz_all + off + a, P_pc);
                arb_mul(rhs_b, abs_c, one_minus_gamma, P_pc);

                if (!arb_lt(lhs_b, rhs_b)) {
                    ok = 0;
                    break;
                }
                arb_div(rat_b, lhs_b, rhs_b, 64);
                arb_get_ubound_arf(ub, rat_b, 64);
                double r_d = arf_get_d(ub, ARF_RND_UP);
                if (r_d > step_max_r) step_max_r = r_d;
                if (max_ratio_io && r_d > *max_ratio_io) *max_ratio_io = r_d;
            }
        }
    }

    free(act0);
    if (actz) free(actz);
    free(lvl_act);

    arf_clear(ub);
    arb_clear(coeff); arb_clear(one_minus_gamma);
    arb_clear(lhs_b); arb_clear(rhs_b); arb_clear(abs_c); arb_clear(rat_b);
    _arb_vec_clear(tail_arr, L_act);

    if (ok) {
        if (step_ratio_out) *step_ratio_out = step_max_r;
        if (N_use_out) *N_use_out = N_use;
        if (delta_out) *delta_out = delta;
        if (J_act_top_out) *J_act_top_out = J_act_top;
        return 0;
    }
    return -1;
}

static void pc_fmpq_from_double_exact(fmpq_t out, double v)
{
    arf_t a;
    arf_init(a);
    arf_set_d(a, v);
    arf_get_fmpq(out, a);
    arf_clear(a);
}

static void pc_trace_append_step(
    theta_cert_s1_trace_t *tr,
    const fmpq_t tcur_re, const fmpq_t tcur_im,
    const fmpq_t tnxt_re, const fmpq_t tnxt_im,
    double rho_d, double delta_d,
    slong N_use, slong j_top, slong J_act_top, double max_ratio)
{
    if (!tr) return;
    if (tr->n_steps >= tr->cap_steps) {
        slong ncap = (tr->cap_steps > 0) ? (tr->cap_steps * 2) : 32;
        tr->steps = (theta_cert_step_t *)realloc(tr->steps, (size_t)ncap * sizeof(theta_cert_step_t));
        tr->cap_steps = ncap;
    }
    theta_cert_step_t *st = &tr->steps[tr->n_steps++];
    fmpq_init(st->t_cur_re); fmpq_init(st->t_cur_im);
    fmpq_init(st->t_nxt_re); fmpq_init(st->t_nxt_im);
    fmpq_init(st->rho);      fmpq_init(st->delta);
    fmpq_set(st->t_cur_re, tcur_re);
    fmpq_set(st->t_cur_im, tcur_im);
    fmpq_set(st->t_nxt_re, tnxt_re);
    fmpq_set(st->t_nxt_im, tnxt_im);
    pc_fmpq_from_double_exact(st->rho, rho_d);
    pc_fmpq_from_double_exact(st->delta, delta_d);
    st->N_use = N_use;
    st->j_top = j_top;
    st->J_act_top = J_act_top;
    st->max_ratio = max_ratio;
}

/* Walk a certified zero-error streaming Poisson-Cauchy linear segment from tau_start -> tau_end. */
static int pc_walk_certified_segment(
    acb_ptr hints_0,
    acb_ptr hints_z,
    acb_ptr next_h0,
    acb_ptr next_hz,
    acb_ptr cur_0,
    acb_ptr cur_z,
    acb_ptr tmp_G0,
    acb_ptr tmp_Gz,
    arb_ptr D_sum_0,
    arb_ptr D_sum_z,
    const fmpq_t tau_start_re, const fmpq_t tau_start_im,
    const fmpq_t tau_end_re,   const fmpq_t tau_end_im,
    const fmpq *qX0,
    const fmpq *qXz,
    const fmpq_t lam1_sq,
    double lam1_sq_d,
    const theta_node_voronoi_t *nv,
    const pc_fast_ctx_t *ctx,
    pc_point_ws_t *ws,
    pc_omp_pool_t *omp_pool,
    slong J_seed,
    slong J_init,
    slong P_pc,
    slong L_bits,
    slong B_bits,
    slong *K_steps_io,
    slong *stream_evals_io,
    double *max_ratio_io,
    theta_cert_s1_trace_t *trace_io,
    theta_doubling_stats_t *stats)
{
    const slong n_cosets = nv->n_cosets;
    const slong h_len = (J_seed + 1) * n_cosets;
    const int is_shifted = (hints_z != NULL);

    acb_t tau_start, tau_end, t_cur, t_nxt, dir_seg, step_vec;
    acb_init(tau_start); acb_init(tau_end);
    acb_init(t_cur); acb_init(t_nxt); acb_init(dir_seg); acb_init(step_vec);
    arb_set_fmpq(acb_realref(tau_start), tau_start_re, P_pc);
    arb_set_fmpq(acb_imagref(tau_start), tau_start_im, P_pc);
    arb_set_fmpq(acb_realref(tau_end),   tau_end_re,   P_pc);
    arb_set_fmpq(acb_imagref(tau_end),   tau_end_im,   P_pc);
    acb_set(t_cur, tau_start);
    acb_sub(dir_seg, tau_end, tau_start, P_pc);

    fmpq_t cur_re_q, cur_im_q, nxt_re_q, nxt_im_q, dir_re_q, dir_im_q, frac_q;
    fmpq_init(cur_re_q); fmpq_init(cur_im_q);
    fmpq_init(nxt_re_q); fmpq_init(nxt_im_q);
    fmpq_init(dir_re_q); fmpq_init(dir_im_q);
    fmpq_init(frac_q);
    fmpq_set(cur_re_q, tau_start_re);
    fmpq_set(cur_im_q, tau_start_im);
    fmpq_sub(dir_re_q, tau_end_re, tau_start_re);
    fmpq_sub(dir_im_q, tau_end_im, tau_start_im);

    arb_t len_a, frac_a;
    arb_init(len_a); arb_init(frac_a);
    acb_abs(len_a, dir_seg, 64);
    double total_len = arf_get_d(arb_midref(len_a), ARF_RND_NEAR);
    if (total_len < 1e-14) {
        fmpq_clear(cur_re_q); fmpq_clear(cur_im_q);
        fmpq_clear(nxt_re_q); fmpq_clear(nxt_im_q);
        fmpq_clear(dir_re_q); fmpq_clear(dir_im_q);
        fmpq_clear(frac_q);
        acb_clear(tau_start); acb_clear(tau_end);
        acb_clear(t_cur); acb_clear(t_nxt); acb_clear(dir_seg); acb_clear(step_vec);
        arb_clear(len_a); arb_clear(frac_a);
        return 0;
    }

    double *min_G_cache = (double *)malloc((size_t)(J_seed + 1) * sizeof(double));
    if (!min_G_cache) {
        fmpq_clear(cur_re_q); fmpq_clear(cur_im_q);
        fmpq_clear(nxt_re_q); fmpq_clear(nxt_im_q);
        fmpq_clear(dir_re_q); fmpq_clear(dir_im_q);
        fmpq_clear(frac_q);
        acb_clear(tau_start); acb_clear(tau_end);
        acb_clear(t_cur); acb_clear(t_nxt); acb_clear(dir_seg); acb_clear(step_vec);
        arb_clear(len_a); arb_clear(frac_a);
        return -1;
    }

    double s_pos = 0.0;
    double rho_hint_frac = 0.32; /* fraction of t0_re (max 0.35 * t0_re) */
    slong seg_steps = 0;
    const slong max_seg_steps = 512;
    int seg_ok = 1;

    while (s_pos < total_len - 1e-13 * (1.0 + total_len) && seg_ok) {
        if (seg_steps >= max_seg_steps) {
            seg_ok = 0;
            break;
        }
        double rem_len = total_len - s_pos;

        arf_t lb_re;
        arf_init(lb_re);
        arb_get_lbound_arf(lb_re, acb_realref(t_cur), 64);
        double t0_re = arf_get_d(lb_re, ARF_RND_DOWN);
        arf_clear(lb_re);
        if (t0_re <= 0.05) {
            seg_ok = 0;
            break;
        }

        double rho_max = 0.35 * t0_re;
        double rho = fmin(rho_max, rho_hint_frac * t0_re);
        if (rho > 1.05 * rem_len)
            rho = fmin(rho_max, 1.05 * rem_len);
        if (rho < 1e-9 * t0_re) {
            seg_ok = 0;
            break;
        }

        double min_re_disk = t0_re - rho;
        arb_t mrd_a, sc_top;
        arb_init(mrd_a); arb_init(sc_top);
        arb_set_d(mrd_a, min_re_disk > 1e-12 ? min_re_disk : 1e-12);
        slong j_top = J_init;
        for (slong jt = 0; jt <= J_init; jt++) {
            arb_mul_2exp_si(sc_top, mrd_a, jt);
            if (arb_ge(sc_top, ctx->S_top_thresh)) { j_top = jt; break; }
        }

        int certified = 0;
        int center_valid = 0;
        slong center_J_act = -1;
        double step_ratio = 0.80;
        slong step_N_use = 0;
        double step_delta = 0.0;
        slong step_J_act = -1;

        for (int b_try = 0; b_try < 28 && !certified; b_try++) {
            if (rho < 1e-8 * t0_re)
                break;

            double suggest_sc = 0.55;
            int rc_c = pc_certify_single_circle(
                &step_ratio, &suggest_sc,
                &step_N_use, &step_delta, &step_J_act,
                t_cur, t0_re, rho,
                hints_0, hints_z,
                next_h0, is_shifted ? next_hz : NULL,
                &center_valid, &center_J_act, min_G_cache,
                cur_0, cur_z, tmp_G0, tmp_Gz,
                D_sum_0, D_sum_z, qX0, qXz, lam1_sq, lam1_sq_d, nv, ctx, ws, omp_pool,
                j_top, J_seed, P_pc, L_bits, B_bits,
                stream_evals_io, max_ratio_io, stats);
            if (rc_c == 0) {
                certified = 1;
                break;
            }
            rho *= (rc_c == -2) ? suggest_sc : 0.60;
            min_re_disk = t0_re - rho;
            arb_set_d(mrd_a, min_re_disk > 1e-12 ? min_re_disk : 1e-12);
            j_top = J_init;
            for (slong jt = 0; jt <= J_init; jt++) {
                arb_mul_2exp_si(sc_top, mrd_a, jt);
                if (arb_ge(sc_top, ctx->S_top_thresh)) { j_top = jt; break; }
            }
        }
        arb_clear(mrd_a); arb_clear(sc_top);

        if (!certified) {
            seg_ok = 0;
            break;
        }

        /* Advance to an EXACT dyadic-rational point t_nxt inside the certified closed disk
         * |t_nxt - t_cur| <= rho, explicitly certified in outward-rounded Arb! */
        double advance = (rem_len <= rho * (1.0 - 1e-9)) ? rem_len : (0.98 * rho);
        double s_nxt = s_pos + advance;
        if (s_nxt >= total_len - 1e-13 * (1.0 + total_len)) {
            s_nxt = total_len;
            fmpq_set(nxt_re_q, tau_end_re);
            fmpq_set(nxt_im_q, tau_end_im);
        } else {
            pc_fmpq_from_double_exact(frac_q, s_nxt / total_len);
            fmpq_mul(nxt_re_q, dir_re_q, frac_q);
            fmpq_add(nxt_re_q, tau_start_re, nxt_re_q);
            fmpq_mul(nxt_im_q, dir_im_q, frac_q);
            fmpq_add(nxt_im_q, tau_start_im, nxt_im_q);
        }
        arb_set_fmpq(acb_realref(t_nxt), nxt_re_q, P_pc);
        arb_set_fmpq(acb_imagref(t_nxt), nxt_im_q, P_pc);

        /* Explicit Arb disk containment check: |t_nxt - t_cur| <= rho */
        {
            acb_t diff_step;
            arb_t dist_step, rho_chk;
            acb_init(diff_step); arb_init(dist_step); arb_init(rho_chk);
            acb_sub(diff_step, t_nxt, t_cur, P_pc);
            acb_abs(dist_step, diff_step, P_pc);
            arb_set_d(rho_chk, rho);
            if (!arb_le(dist_step, rho_chk)) {
                if (s_nxt == total_len) {
                    s_nxt = s_pos + 0.95 * rho;
                    pc_fmpq_from_double_exact(frac_q, s_nxt / total_len);
                    fmpq_mul(nxt_re_q, dir_re_q, frac_q);
                    fmpq_add(nxt_re_q, tau_start_re, nxt_re_q);
                    fmpq_mul(nxt_im_q, dir_im_q, frac_q);
                    fmpq_add(nxt_im_q, tau_start_im, nxt_im_q);
                    arb_set_fmpq(acb_realref(t_nxt), nxt_re_q, P_pc);
                    arb_set_fmpq(acb_imagref(t_nxt), nxt_im_q, P_pc);
                    acb_sub(diff_step, t_nxt, t_cur, P_pc);
                    acb_abs(dist_step, diff_step, P_pc);
                }
                if (!arb_le(dist_step, rho_chk)) {
                    acb_clear(diff_step); arb_clear(dist_step); arb_clear(rho_chk);
                    seg_ok = 0;
                    break;
                }
            }
            acb_clear(diff_step); arb_clear(dist_step); arb_clear(rho_chk);
        }

        arf_init(lb_re);
        arb_get_lbound_arf(lb_re, acb_realref(t_nxt), 64);
        double tnxt_re = arf_get_d(lb_re, ARF_RND_DOWN);
        arf_clear(lb_re);

        /* Lock exact certified hints at t_nxt (guaranteed 0%-error analytic branch!) */
        if (pc_eval_point_all_levels(
                NULL, NULL, NULL,
                next_h0, is_shifted ? next_hz : NULL,
                cur_0, cur_z, tmp_G0, tmp_Gz,
                hints_0, hints_z, t_nxt, tnxt_re, qX0, qXz, lam1_sq, nv, ctx, ws,
                j_top, 0, J_seed, P_pc, L_bits, B_bits, stats) != 0) {
            seg_ok = 0;
            break;
        }
        if (stream_evals_io) (*stream_evals_io)++;

        if (trace_io) {
            pc_trace_append_step(trace_io, cur_re_q, cur_im_q, nxt_re_q, nxt_im_q,
                                 rho, step_delta, step_N_use, j_top, step_J_act, step_ratio);
        }

        _acb_vec_set(hints_0, next_h0, h_len);
        if (is_shifted) _acb_vec_set(hints_z, next_hz, h_len);
        acb_set(t_cur, t_nxt);
        fmpq_set(cur_re_q, nxt_re_q);
        fmpq_set(cur_im_q, nxt_im_q);
        s_pos = s_nxt;
        seg_steps++;
        if (K_steps_io) (*K_steps_io)++;

        /* Smooth proportional step-size controller targeting step_ratio ~ 0.82 */
        double ctrl = (step_ratio > 0.08) ? (0.82 / step_ratio) : 1.50;
        if (ctrl > 1.45) ctrl = 1.45;
        if (ctrl < 0.72) ctrl = 0.72;
        rho_hint_frac = fmin(0.35, (rho / t0_re) * ctrl);
    }

    free(min_G_cache);
    fmpq_clear(cur_re_q); fmpq_clear(cur_im_q);
    fmpq_clear(nxt_re_q); fmpq_clear(nxt_im_q);
    fmpq_clear(dir_re_q); fmpq_clear(dir_im_q);
    fmpq_clear(frac_q);
    acb_clear(tau_start); acb_clear(tau_end);
    acb_clear(t_cur); acb_clear(t_nxt); acb_clear(dir_seg); acb_clear(step_vec);
    arb_clear(len_a); arb_clear(frac_a);
    return seg_ok ? 0 : -1;
}

/* ============================================================================
 * Public Streaming Discrete Poisson-Cauchy Zero-Error Las Vegas API
 * ============================================================================ */

int theta_stage1_stream_pc_sign_lock_trace(
    acb_ptr hints_0_out,
    acb_ptr hints_z_out,
    const fmpq_mat_t X_k,
    const fmpq_mat_t Y_k,
    const fmpq *u_k,
    const theta_node_voronoi_t *nv,
    slong J_seed,
    slong J_init,
    slong P_pc,
    slong L_bits,
    slong B_bits,
    uint64_t detour_seed,
    theta_stage1_cert_t *cert,
    theta_cert_s1_trace_t *trace_out,
    theta_doubling_stats_t *stats)
{
    const slong s = nv->s;
    const slong n_cosets = nv->n_cosets;
    const int is_shifted = (hints_z_out != NULL && u_k != NULL);

    if (J_init < J_seed) J_init = J_seed;
    const slong h_len = (J_seed + 1) * n_cosets;

    fmpq *qX0 = _fmpq_vec_init(n_cosets);
    fmpq *qXz = is_shifted ? _fmpq_vec_init(n_cosets) : NULL;
    fmpq_t lin_t;
    fmpq_init(lin_t);
    for (slong a = 0; a < n_cosets; a++) {
        exact_quad_doubled_fmpq(qX0 + a, X_k, nv->v0_0_doubled, a, s);
        if (is_shifted) {
            exact_quad_doubled_fmpq(qXz + a, X_k, nv->v0_z_doubled, a, s);
            exact_linear_doubled_fmpq(lin_t, u_k, nv->v0_z_doubled, a, s);
            fmpq_add(qXz + a, qXz + a, lin_t);
        }
    }
    fmpq_clear(lin_t);

    fmpq_t lam1_sq;
    fmpq_init(lam1_sq);
    fmpq_mul_2exp(lam1_sq, nv->d0 + 1, 2);
    for (slong a = 2; a < n_cosets; a++) {
        fmpq_t c;
        fmpq_init(c);
        fmpq_mul_2exp(c, nv->d0 + a, 2);
        if (fmpq_cmp(c, lam1_sq) < 0) fmpq_set(lam1_sq, c);
        fmpq_clear(c);
    }
    arb_t l1_a;
    arb_init(l1_a);
    arb_set_fmpq(l1_a, lam1_sq, 64);
    double lam1_sq_d = arf_get_d(arb_midref(l1_a), ARF_RND_DOWN);
    arb_clear(l1_a);

    /* Zero Circle-FFT/polynomial buffers: only scalar cur/tmp + real D_sum streaming accumulator */
    acb_ptr hints_0 = _acb_vec_init(h_len);
    acb_ptr hints_z = is_shifted ? _acb_vec_init(h_len) : NULL;
    acb_ptr next_h0 = _acb_vec_init(h_len);
    acb_ptr next_hz = is_shifted ? _acb_vec_init(h_len) : NULL;
    acb_ptr bak_h0  = _acb_vec_init(h_len);
    acb_ptr bak_hz  = is_shifted ? _acb_vec_init(h_len) : NULL;

    acb_ptr cur_0   = _acb_vec_init(n_cosets);
    acb_ptr cur_z   = is_shifted ? _acb_vec_init(n_cosets) : NULL;
    acb_ptr tmp_G0  = _acb_vec_init(n_cosets);
    acb_ptr tmp_Gz  = is_shifted ? _acb_vec_init(n_cosets) : NULL;
    arb_ptr D_sum_0 = _arb_vec_init(h_len);
    arb_ptr D_sum_z = is_shifted ? _arb_vec_init(h_len) : NULL;

    for (slong j = 0; j <= J_seed; j++) {
        eval_leading_vec(hints_0 + j * n_cosets, qX0, n_cosets, j, 0, P_pc);
        if (is_shifted)
            eval_leading_vec(hints_z + j * n_cosets, qXz, n_cosets, j, 1, P_pc);
    }

    fmpq_t tstart_re, tstart_im, tend_re, tend_im, tmid_re, tmid_im;
    fmpq_init(tstart_re); fmpq_init(tstart_im);
    fmpq_init(tend_re);   fmpq_init(tend_im);
    fmpq_init(tmid_re);   fmpq_init(tmid_im);
    fmpq_one(tstart_re);
    fmpq_mul_2exp(tstart_re, tstart_re, J_seed);
    fmpq_zero(tstart_im);
    fmpq_one(tend_re);
    fmpq_zero(tend_im);

    /* Explicitly certify in pure Arb that at t_start, every level j >= 0 has
     * Theorem 2.2 tail < 1/8 (guaranteeing initial leading-term hints are exact
     * half-plane locked to the true theta functions!). Double if needed, then
     * tighten by halving while tail < 1/8 still holds strictly (cutting wasted N=0 steps). */
    {
        arb_t ts_a, tail_seed, lim_seed;
        arb_init(ts_a); arb_init(tail_seed); arb_init(lim_seed);
        arb_set_si(lim_seed, 1);
        arb_mul_2exp_si(lim_seed, lim_seed, -3); /* 1/8 */
        for (int s_bump = 0; s_bump < 16; s_bump++) {
            arb_set_fmpq(ts_a, tstart_re, 96);
            theta_top_tail_bound_arb(tail_seed, s, 0, ts_a, nv->gap_0, lam1_sq, 96);
            int seed_ok = arb_lt(tail_seed, lim_seed);
            if (seed_ok && is_shifted) {
                theta_top_tail_bound_arb(tail_seed, s, 0, ts_a, nv->gap_z, lam1_sq, 96);
                seed_ok = arb_lt(tail_seed, lim_seed);
            }
            if (seed_ok) break;
            fmpq_mul_2exp(tstart_re, tstart_re, 1);
        }
        fmpq_t half_ts;
        fmpq_init(half_ts);
        for (int s_sh = 0; s_sh < 16; s_sh++) {
            fmpq_div_2exp(half_ts, tstart_re, 1);
            if (fmpq_cmp_si(half_ts, 1) < 0) break;
            arb_set_fmpq(ts_a, half_ts, 96);
            theta_top_tail_bound_arb(tail_seed, s, 0, ts_a, nv->gap_0, lam1_sq, 96);
            int seed_ok = arb_lt(tail_seed, lim_seed);
            if (seed_ok && is_shifted) {
                theta_top_tail_bound_arb(tail_seed, s, 0, ts_a, nv->gap_z, lam1_sq, 96);
                seed_ok = arb_lt(tail_seed, lim_seed);
            }
            if (!seed_ok) break;
            fmpq_set(tstart_re, half_ts);
        }
        fmpq_clear(half_ts);
        arb_clear(ts_a); arb_clear(tail_seed); arb_clear(lim_seed);
    }

    double tau_0_d = fmpq_get_d(tstart_re);
    if (tau_0_d < 1.0) tau_0_d = 1.0;

    pc_fast_ctx_t ctx;
    pc_point_ws_t ws;
    pc_omp_pool_t omp_pool;
    pc_fast_ctx_init(&ctx, nv, qX0, qXz, lam1_sq, is_shifted, J_init, P_pc, tau_0_d);
    pc_point_ws_init(&ws, n_cosets, ctx.J_cap, is_shifted);
    slong pool_thr = 0;
#ifdef _OPENMP
    if (!omp_in_parallel() && n_cosets >= 16 && omp_get_max_threads() > 1) {
        pool_thr = omp_get_max_threads();
        if (pool_thr > 16) pool_thr = 16;
    }
#endif
    pc_omp_pool_init(&omp_pool, pool_thr, n_cosets, ctx.J_cap, h_len, is_shifted);

    if (trace_out) {
        theta_cert_s1_trace_reset(trace_out);
        trace_out->J_seed = J_seed;
        trace_out->J_init = J_init;
        trace_out->P_pc = P_pc;
        fmpq_set(trace_out->tau_start_re, tstart_re);
        fmpq_set(trace_out->tau_start_im, tstart_im);
        fmpq_set(trace_out->tau_end_re, tend_re);
        fmpq_set(trace_out->tau_end_im, tend_im);
    }

    slong K_steps = 0;
    slong stream_evals = 0;
    double max_ratio = 0.0;

    _acb_vec_set(bak_h0, hints_0, h_len);
    if (is_shifted) _acb_vec_set(bak_hz, hints_z, h_len);

    int ok = (pc_walk_certified_segment(
        hints_0, hints_z, next_h0, next_hz,
        cur_0, cur_z, tmp_G0, tmp_Gz,
        D_sum_0, D_sum_z,
        tstart_re, tstart_im, tend_re, tend_im,
        qX0, qXz, lam1_sq, lam1_sq_d, nv, &ctx, &ws, &omp_pool,
        J_seed, J_init, P_pc, L_bits, B_bits,
        &K_steps, &stream_evals, &max_ratio, trace_out, stats) == 0);

    if (!ok) {
        theta_rng_t rng;
        theta_rng_seed(&rng, detour_seed ^ 0x5151CACC12345678ULL);
        for (int dtry = 0; dtry < 3 && !ok; dtry++) {
            _acb_vec_set(hints_0, bak_h0, h_len);
            if (is_shifted) _acb_vec_set(hints_z, bak_hz, h_len);
            if (trace_out) theta_cert_s1_trace_reset(trace_out);

            double mid_re = 0.5 * (tau_0_d + 1.0);
            if (mid_re > 4.0) mid_re = 2.0 + 2.0 * theta_rng_uniform01(&rng);
            double sgn = (dtry & 1) ? -1.0 : 1.0;
            double mid_im = sgn * (0.4 + 0.5 * theta_rng_uniform01(&rng)) * mid_re;
            pc_fmpq_from_double_exact(tmid_re, mid_re);
            pc_fmpq_from_double_exact(tmid_im, mid_im);

            if (pc_walk_certified_segment(
                    hints_0, hints_z, next_h0, next_hz,
                    cur_0, cur_z, tmp_G0, tmp_Gz,
                    D_sum_0, D_sum_z,
                    tstart_re, tstart_im, tmid_re, tmid_im,
                    qX0, qXz, lam1_sq, lam1_sq_d, nv, &ctx, &ws, &omp_pool,
                    J_seed, J_init, P_pc, L_bits, B_bits,
                    &K_steps, &stream_evals, &max_ratio, trace_out, stats) == 0) {
                if (pc_walk_certified_segment(
                        hints_0, hints_z, next_h0, next_hz,
                        cur_0, cur_z, tmp_G0, tmp_Gz,
                        D_sum_0, D_sum_z,
                        tmid_re, tmid_im, tend_re, tend_im,
                        qX0, qXz, lam1_sq, lam1_sq_d, nv, &ctx, &ws, &omp_pool,
                        J_seed, J_init, P_pc, L_bits, B_bits,
                        &K_steps, &stream_evals, &max_ratio, trace_out, stats) == 0) {
                    ok = 1;
                }
            }
        }
    }

    pc_omp_pool_clear(&omp_pool);
    pc_point_ws_clear(&ws);
    pc_fast_ctx_clear(&ctx);

    fmpq_clear(tstart_re); fmpq_clear(tstart_im);
    fmpq_clear(tend_re);   fmpq_clear(tend_im);
    fmpq_clear(tmid_re);   fmpq_clear(tmid_im);

    if (ok) {
        _acb_vec_set(hints_0_out, hints_0, h_len);
        if (is_shifted)
            _acb_vec_set(hints_z_out, hints_z, h_len);
    }

    if (cert != NULL) {
        size_t limbs = (size_t)((P_pc + 63) / 64);
        size_t acb_bytes = sizeof(acb_struct) + 2 * limbs * sizeof(mp_limb_t);
        size_t arb_bytes = sizeof(arb_struct) + limbs * sizeof(mp_limb_t);
        size_t n_tables = is_shifted ? 2 : 1;
        cert->inv3_certified = ok;
        cert->K_steps = K_steps;
        cert->J_seed = J_seed;
        cert->J_init = J_init;
        cert->P_sign = P_pc;
        cert->d_ord = 1;
        cert->N_fft = 1;
        cert->arc_evals = stream_evals;
        /* Streaming working buffers: 2 scalar acb vectors + 1 real (J_seed+1)*2^s D_sum accumulator */
        cert->stage1_buf_bytes = n_tables * (2 * (size_t)n_cosets * acb_bytes
                                           + (size_t)h_len * arb_bytes);
        cert->max_bh_ratio = max_ratio;
        cert->max_step_ratio = max_ratio;
    }

    _arb_vec_clear(D_sum_0, h_len);
    _acb_vec_clear(cur_0, n_cosets);
    _acb_vec_clear(tmp_G0, n_cosets);
    _acb_vec_clear(hints_0, h_len);
    _acb_vec_clear(next_h0, h_len);
    _acb_vec_clear(bak_h0, h_len);
    if (is_shifted) {
        _arb_vec_clear(D_sum_z, h_len);
        _acb_vec_clear(cur_z, n_cosets);
        _acb_vec_clear(tmp_Gz, n_cosets);
        _acb_vec_clear(hints_z, h_len);
        _acb_vec_clear(next_hz, h_len);
        _acb_vec_clear(bak_hz, h_len);
        _fmpq_vec_clear(qXz, n_cosets);
    }
    fmpq_clear(lam1_sq);
    _fmpq_vec_clear(qX0, n_cosets);

    return ok ? 0 : -1;
}

int theta_stage1_stream_pc_sign_lock(
    acb_ptr hints_0_out,
    acb_ptr hints_z_out,
    const fmpq_mat_t X_k,
    const fmpq_mat_t Y_k,
    const fmpq *u_k,
    const theta_node_voronoi_t *nv,
    slong J_seed,
    slong J_init,
    slong P_pc,
    slong L_bits,
    slong B_bits,
    uint64_t detour_seed,
    theta_stage1_cert_t *cert,
    theta_doubling_stats_t *stats)
{
    return theta_stage1_stream_pc_sign_lock_trace(
        hints_0_out, hints_z_out, X_k, Y_k, u_k, nv,
        J_seed, J_init, P_pc, L_bits, B_bits, detour_seed,
        cert, NULL, stats);
}
