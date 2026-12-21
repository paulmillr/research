#include "theta_solver.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <flint/acb_theta.h>
#include <flint/arb_mat.h>
#include <flint/arf.h>
#include <flint/fmpq_vec.h>
#include <flint/fmpz_vec.h>

/* ============================================================================
 * Input / Options Lifecycle Helpers
 * ============================================================================ */

void theta_input_init(theta_input_t *in, slong s, int has_shift, slong B)
{
    in->s = s;
    fmpq_mat_init(in->X, s, s);
    fmpq_mat_init(in->Y, s, s);
    in->has_shift = has_shift ? 1 : 0;
    if (in->has_shift) {
        in->u = _fmpq_vec_init(s);
        in->w = _fmpq_vec_init(s);
    } else {
        in->u = NULL;
        in->w = NULL;
    }
    in->B = B;
}

void theta_input_clear(theta_input_t *in)
{
    fmpq_mat_clear(in->X);
    fmpq_mat_clear(in->Y);
    if (in->u != NULL) _fmpq_vec_clear(in->u, in->s);
    if (in->w != NULL) _fmpq_vec_clear(in->w, in->s);
    in->u = NULL;
    in->w = NULL;
    in->s = 0;
    in->has_shift = 0;
}

void theta_opts_default(theta_opts_t *opts)
{
    opts->mode = THETA_MODE_ADAPTIVE_CERT;
    opts->voronoi_backend = VORONOI_AUTO;
    opts->seed = 0x5EED123456789ABCULL;
    opts->num_threads = 0;
    opts->max_trials = 32;
}

/* ============================================================================
 * Characteristic Bit-Order Bridge (LSB-first Paper 1 <-> MSB-first FLINT)
 * ============================================================================ */

static ulong reverse_bits_s(ulong a, slong s)
{
    ulong r = 0;
    for (slong i = 0; i < s; i++) {
        if ((a >> i) & 1UL)
            r |= (1UL << (s - 1 - i));
    }
    return r;
}

/* Compute exact rational w^t Y^{-1} w. Returns 0 on success, -1 if Y singular. */
static int exact_w_yinv_w(fmpq_t out, const fmpq_mat_t Y, const fmpq *w, slong s)
{
    fmpq_mat_t rhs, sol;
    fmpq_mat_init(rhs, s, 1);
    fmpq_mat_init(sol, s, 1);
    for (slong i = 0; i < s; i++)
        fmpq_set(fmpq_mat_entry(rhs, i, 0), w + i);

    int ok = fmpq_mat_solve(sol, Y, rhs);
    if (!ok) {
        fmpq_mat_clear(rhs);
        fmpq_mat_clear(sol);
        return -1;
    }

    fmpq_zero(out);
    fmpq_t term;
    fmpq_init(term);
    for (slong i = 0; i < s; i++) {
        fmpq_mul(term, w + i, fmpq_mat_entry(sol, i, 0));
        fmpq_add(out, out, term);
    }
    fmpq_clear(term);
    fmpq_mat_clear(rhs);
    fmpq_mat_clear(sol);
    return 0;
}

/* ============================================================================
 * FLINT acb_theta_all Convention Bridge
 * ============================================================================ */

int theta_flint_eval_modified(
    acb_ptr theta_tilde_out,
    acb_ptr raw_theta_out,
    const theta_input_t *in,
    slong prec)
{
    const slong s = in->s;
    const slong n_cosets = WORD(1) << s;
    const slong n_all = WORD(1) << (2 * s);

    if (s <= 0 || s > 20)
        return -1;

    /* Compute extra precision if shift w^t Y^-1 w is large so raw * exp(-pi w^t Y^-1 w)
     * retains full target precision. */
    fmpq_t wyinvw;
    fmpq_init(wyinvw);
    fmpq_zero(wyinvw);
    if (in->has_shift) {
        if (exact_w_yinv_w(wyinvw, in->Y, in->w, s) != 0) {
            fmpq_clear(wyinvw);
            return -2;
        }
    }

    slong work_prec = prec + 32;
    if (in->has_shift && !fmpq_is_zero(wyinvw)) {
        arb_t tmp_q;
        arb_init(tmp_q);
        arb_set_fmpq(tmp_q, wyinvw, 64);
        double val = arf_get_d(arb_midref(tmp_q), ARF_RND_UP);
        arb_clear(tmp_q);
        if (val > 0.0 && isfinite(val)) {
            slong extra = (slong)ceil(val * 4.532360141827194) + 32; /* pi / ln 2 */
            if (extra > 0) work_prec += extra;
        }
    }

    acb_mat_t tau;
    acb_mat_init(tau, s, s);
    arb_t re_v, im_v;
    arb_init(re_v);
    arb_init(im_v);
    for (slong i = 0; i < s; i++) {
        for (slong j = 0; j < s; j++) {
            arb_set_fmpq(re_v, fmpq_mat_entry(in->X, i, j), work_prec);
            arb_set_fmpq(im_v, fmpq_mat_entry(in->Y, i, j), work_prec);
            acb_set_arb_arb(acb_mat_entry(tau, i, j), re_v, im_v);
        }
    }

    acb_ptr z = _acb_vec_init(s);
    if (in->has_shift) {
        for (slong i = 0; i < s; i++) {
            arb_set_fmpq(re_v, in->u + i, work_prec);
            arb_set_fmpq(im_v, in->w + i, work_prec);
            acb_set_arb_arb(z + i, re_v, im_v);
        }
    }

    acb_ptr th_all = _acb_vec_init(n_all);
    acb_theta_all(th_all, z, tau, 0, work_prec);

    /* Compute damping factor exp(-pi w^t Y^-1 w) for modified theta_tilde */
    arb_t damp, pi_val, exp_arg;
    arb_init(damp);
    arb_init(pi_val);
    arb_init(exp_arg);
    arb_const_pi(pi_val, work_prec);
    if (in->has_shift && !fmpq_is_zero(wyinvw)) {
        arb_set_fmpq(exp_arg, wyinvw, work_prec);
        arb_mul(exp_arg, exp_arg, pi_val, work_prec);
        arb_neg(exp_arg, exp_arg);
        arb_exp(damp, exp_arg, work_prec);
    } else {
        arb_one(damp);
    }

    for (slong a = 0; a < n_cosets; a++) {
        ulong a_flint = reverse_bits_s((ulong)a, s);
        ulong ab = a_flint << s; /* b = 0 */
        if (raw_theta_out != NULL) {
            acb_set_round(raw_theta_out + a, th_all + ab, prec);
        }
        if (theta_tilde_out != NULL) {
            acb_mul_arb(theta_tilde_out + a, th_all + ab, damp, work_prec);
            acb_set_round(theta_tilde_out + a, theta_tilde_out + a, prec);
        }
    }

    arb_clear(damp);
    arb_clear(pi_val);
    arb_clear(exp_arg);
    arb_clear(re_v);
    arb_clear(im_v);
    _acb_vec_clear(th_all, n_all);
    _acb_vec_clear(z, s);
    acb_mat_clear(tau);
    fmpq_clear(wyinvw);
    return 0;
}

int theta_flint_eval_all_chars(
    acb_ptr theta_tilde_all_out,
    acb_ptr raw_theta_all_out,
    const theta_input_t *in,
    slong prec)
{
    const slong s = in->s;
    const slong n_cosets = WORD(1) << s;
    const slong n_all = WORD(1) << (2 * s);

    if (s <= 0 || s > 14)
        return -1;

    fmpq_t wyinvw;
    fmpq_init(wyinvw);
    fmpq_zero(wyinvw);
    if (in->has_shift) {
        if (exact_w_yinv_w(wyinvw, in->Y, in->w, s) != 0) {
            fmpq_clear(wyinvw);
            return -2;
        }
    }

    slong work_prec = prec + 32;
    if (in->has_shift && !fmpq_is_zero(wyinvw)) {
        arb_t tmp_q;
        arb_init(tmp_q);
        arb_set_fmpq(tmp_q, wyinvw, 64);
        double val = arf_get_d(arb_midref(tmp_q), ARF_RND_UP);
        arb_clear(tmp_q);
        if (val > 0.0 && isfinite(val)) {
            slong extra = (slong)ceil(val * 4.532360141827194) + 32;
            if (extra > 0) work_prec += extra;
        }
    }

    acb_mat_t tau;
    acb_mat_init(tau, s, s);
    arb_t re_v, im_v;
    arb_init(re_v); arb_init(im_v);
    for (slong i = 0; i < s; i++) {
        for (slong j = 0; j < s; j++) {
            arb_set_fmpq(re_v, fmpq_mat_entry(in->X, i, j), work_prec);
            arb_set_fmpq(im_v, fmpq_mat_entry(in->Y, i, j), work_prec);
            acb_set_arb_arb(acb_mat_entry(tau, i, j), re_v, im_v);
        }
    }

    acb_ptr z = _acb_vec_init(s);
    if (in->has_shift) {
        for (slong i = 0; i < s; i++) {
            arb_set_fmpq(re_v, in->u + i, work_prec);
            arb_set_fmpq(im_v, in->w + i, work_prec);
            acb_set_arb_arb(z + i, re_v, im_v);
        }
    }

    acb_ptr th_all = _acb_vec_init(n_all);
    acb_theta_all(th_all, z, tau, 0, work_prec);

    arb_t damp, pi_val, exp_arg;
    arb_init(damp); arb_init(pi_val); arb_init(exp_arg);
    arb_const_pi(pi_val, work_prec);
    if (in->has_shift && !fmpq_is_zero(wyinvw)) {
        arb_set_fmpq(exp_arg, wyinvw, work_prec);
        arb_mul(exp_arg, exp_arg, pi_val, work_prec);
        arb_neg(exp_arg, exp_arg);
        arb_exp(damp, exp_arg, work_prec);
    } else {
        arb_one(damp);
    }

    for (slong a = 0; a < n_cosets; a++) {
        ulong a_flint = reverse_bits_s((ulong)a, s);
        for (slong b = 0; b < n_cosets; b++) {
            ulong b_flint = reverse_bits_s((ulong)b, s);
            ulong ab = (a_flint << s) | b_flint;
            slong dst = a * n_cosets + b;
            if (raw_theta_all_out != NULL)
                acb_set_round(raw_theta_all_out + dst, th_all + ab, prec);
            if (theta_tilde_all_out != NULL) {
                acb_mul_arb(theta_tilde_all_out + dst, th_all + ab, damp, work_prec);
                acb_set_round(theta_tilde_all_out + dst, theta_tilde_all_out + dst, prec);
            }
        }
    }

    arb_clear(damp); arb_clear(pi_val); arb_clear(exp_arg);
    arb_clear(re_v); arb_clear(im_v);
    _acb_vec_clear(th_all, n_all);
    _acb_vec_clear(z, s);
    acb_mat_clear(tau);
    fmpq_clear(wyinvw);
    return 0;
}

/* ============================================================================
 * Independent Direct Ellipsoid Summation Oracle (Small s, Zero Circularity)
 * ============================================================================ */

typedef struct {
    slong s;
    slong prec;
    const fmpq_mat_t *X;
    const fmpq_mat_t *Y;
    const fmpq *u;
    const fmpq *t;      /* t = -Y^-1 w (NULL if !has_shift) */
    int has_shift;
    double **R_up;      /* upper-triangular Cholesky of Y: Y = R_up^T R_up */
    double *t_d;
    double R2_lim;
    const fmpq *da;     /* exact d_a(Y; t) */
    slong a_mask;
    slong *cur_n;       /* integer vector n in Z^s */
    acb_t acc;
    arb_t pi_val;
    fmpq_t qy_tmp, qx_tmp, lin_tmp, diff_tmp;
    fmpq *v_tmp;
    fmpq *vt_tmp;
    arb_t re_exp, im_ang;
    acb_t term;
} direct_sum_ctx_t;

static void direct_sum_eval_quad(fmpq_t out, const fmpq_mat_t M, const fmpq *v, slong s, fmpq_t tmp)
{
    fmpq_zero(out);
    for (slong i = 0; i < s; i++) {
        if (fmpq_is_zero(v + i)) continue;
        for (slong j = 0; j < s; j++) {
            if (fmpq_is_zero(v + j)) continue;
            fmpq_mul(tmp, v + i, v + j);
            fmpq_mul(tmp, tmp, fmpq_mat_entry(M, i, j));
            fmpq_add(out, out, tmp);
        }
    }
}

static void direct_sum_rec(direct_sum_ctx_t *ctx, slong idx, double acc_r2)
{
    const slong s = ctx->s;
    if (idx < 0) {
        /* Exact v = n + a/2 */
        for (slong i = 0; i < s; i++) {
            fmpq_set_si(ctx->v_tmp + i, 2 * ctx->cur_n[i] + ((ctx->a_mask >> i) & 1), 2);
            if (ctx->has_shift)
                fmpq_sub(ctx->vt_tmp + i, ctx->v_tmp + i, ctx->t + i);
            else
                fmpq_set(ctx->vt_tmp + i, ctx->v_tmp + i);
        }

        /* Exact dq = (v - t)^t Y (v - t) - d_a(Y; t) >= 0 */
        direct_sum_eval_quad(ctx->qy_tmp, *ctx->Y, ctx->vt_tmp, s, ctx->diff_tmp);
        fmpq_sub(ctx->qy_tmp, ctx->qy_tmp, ctx->da);
        /* Exact phase = v^t X v + 2 v^t u */
        direct_sum_eval_quad(ctx->qx_tmp, *ctx->X, ctx->v_tmp, s, ctx->diff_tmp);
        if (ctx->has_shift) {
            fmpq_zero(ctx->lin_tmp);
            for (slong i = 0; i < s; i++) {
                fmpq_mul(ctx->diff_tmp, ctx->v_tmp + i, ctx->u + i);
                fmpq_add(ctx->lin_tmp, ctx->lin_tmp, ctx->diff_tmp);
            }
            fmpq_mul_2exp(ctx->lin_tmp, ctx->lin_tmp, 1);
            fmpq_add(ctx->qx_tmp, ctx->qx_tmp, ctx->lin_tmp);
        }

        /* Reduce phase mod 2 into [-1, 1] before multiplying by pi */
        fmpz_t q2;
        fmpz_init(q2);
        fmpq_t half_qx, rem_qx;
        fmpq_init(half_qx);
        fmpq_init(rem_qx);
        fmpq_div_2exp(half_qx, ctx->qx_tmp, 1);
        fmpz_fdiv_q(q2, fmpq_numref(half_qx), fmpq_denref(half_qx));
        fmpq_set_fmpz(rem_qx, q2);
        fmpq_mul_2exp(rem_qx, rem_qx, 1);
        fmpq_sub(ctx->qx_tmp, ctx->qx_tmp, rem_qx);
        fmpz_clear(q2);
        fmpq_clear(half_qx);
        fmpq_clear(rem_qx);

        /* term = exp(-pi * dq + i * pi * phase) */
        arb_set_fmpq(ctx->re_exp, ctx->qy_tmp, ctx->prec);
        arb_mul(ctx->re_exp, ctx->re_exp, ctx->pi_val, ctx->prec);
        arb_neg(ctx->re_exp, ctx->re_exp);

        arb_set_fmpq(ctx->im_ang, ctx->qx_tmp, ctx->prec);
        arb_mul(ctx->im_ang, ctx->im_ang, ctx->pi_val, ctx->prec);

        acb_t loc_term;
        acb_init(loc_term);
        acb_set_arb_arb(loc_term, ctx->re_exp, ctx->im_ang);
        acb_exp(loc_term, loc_term, ctx->prec);
        acb_add(ctx->acc, ctx->acc, loc_term, ctx->prec);
        acb_clear(loc_term);
        return;
    }

    double rem = ctx->R2_lim - acc_r2;
    if (rem < 0.0) return;

    double sh = 0.0;
    for (slong j = idx + 1; j < s; j++) {
        double vj = (double)ctx->cur_n[j] + 0.5 * ((ctx->a_mask >> j) & 1) - ctx->t_d[j];
        sh += ctx->R_up[idx][j] * vj;
    }
    double rii = ctx->R_up[idx][idx];
    double half_a = 0.5 * ((ctx->a_mask >> idx) & 1);
    double cen = ctx->t_d[idx] - half_a - sh / rii;
    double rad = sqrt(rem) / rii + 1e-9;
    slong lo = (slong)floor(cen - rad);
    slong hi = (slong)ceil(cen + rad);
    for (slong n_i = lo; n_i <= hi; n_i++) {
        double vi = (double)n_i + half_a - ctx->t_d[idx];
        double d = rii * vi + sh;
        double nxt = acc_r2 + d * d;
        if (nxt <= ctx->R2_lim + 1e-9) {
            ctx->cur_n[idx] = n_i;
            direct_sum_rec(ctx, idx - 1, nxt);
        }
    }
}

int theta_direct_sum_eval(
    acb_ptr g_out,
    acb_ptr theta_tilde_out,
    const theta_input_t *in,
    const fmpq *da_z,
    double R2_pad,
    slong prec)
{
    const slong s = in->s;
    const slong n_cosets = WORD(1) << s;
    const slong work_prec = prec + 32;

    /* Compute exact t = -Y^-1 w */
    fmpq *t_vec = NULL;
    if (in->has_shift) {
        t_vec = _fmpq_vec_init(s);
        fmpq_mat_t rhs, sol;
        fmpq_mat_init(rhs, s, 1);
        fmpq_mat_init(sol, s, 1);
        for (slong i = 0; i < s; i++)
            fmpq_neg(fmpq_mat_entry(rhs, i, 0), in->w + i);
        int ok = fmpq_mat_solve(sol, in->Y, rhs);
        for (slong i = 0; i < s; i++)
            fmpq_set(t_vec + i, fmpq_mat_entry(sol, i, 0));
        fmpq_mat_clear(rhs);
        fmpq_mat_clear(sol);
        if (!ok) {
            _fmpq_vec_clear(t_vec, s);
            return -1;
        }
    }

    /* Double-precision upper Cholesky R_up of Y for ellipsoid enumeration */
    double **R_up = (double **)calloc((size_t)s, sizeof(double *));
    double *t_d = (double *)calloc((size_t)s, sizeof(double));
    arb_t tmp_a;
    arb_init(tmp_a);
    for (slong i = 0; i < s; i++) {
        R_up[i] = (double *)calloc((size_t)s, sizeof(double));
        if (in->has_shift) {
            arb_set_fmpq(tmp_a, t_vec + i, 64);
            t_d[i] = arf_get_d(arb_midref(tmp_a), ARF_RND_NEAR);
        }
    }
    for (slong i = 0; i < s; i++) {
        for (slong j = i; j < s; j++) {
            arb_set_fmpq(tmp_a, fmpq_mat_entry(in->Y, i, j), 64);
            double acc = arf_get_d(arb_midref(tmp_a), ARF_RND_NEAR);
            for (slong k = 0; k < i; k++)
                acc -= R_up[k][i] * R_up[k][j];
            if (i == j) {
                if (acc <= 0.0) {
                    arb_clear(tmp_a);
                    for (slong r = 0; r < s; r++) free(R_up[r]);
                    free(R_up);
                    free(t_d);
                    if (t_vec) _fmpq_vec_clear(t_vec, s);
                    return -2;
                }
                R_up[i][i] = sqrt(acc);
            } else {
                R_up[i][j] = acc / R_up[i][i];
            }
        }
    }

    direct_sum_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.s = s;
    ctx.prec = work_prec;
    ctx.X = &in->X;
    ctx.Y = &in->Y;
    ctx.u = in->u;
    ctx.t = t_vec;
    ctx.has_shift = in->has_shift;
    ctx.R_up = R_up;
    ctx.t_d = t_d;
    ctx.cur_n = (slong *)calloc((size_t)s, sizeof(slong));
    acb_init(ctx.acc);
    arb_init(ctx.pi_val);
    arb_const_pi(ctx.pi_val, work_prec);
    fmpq_init(ctx.qy_tmp);
    fmpq_init(ctx.qx_tmp);
    fmpq_init(ctx.lin_tmp);
    fmpq_init(ctx.diff_tmp);
    ctx.v_tmp = _fmpq_vec_init(s);
    ctx.vt_tmp = _fmpq_vec_init(s);
    arb_init(ctx.re_exp);
    arb_init(ctx.im_ang);
    acb_init(ctx.term);

    arb_t da_arb, damp;
    arb_init(da_arb);
    arb_init(damp);

    for (slong a = 0; a < n_cosets; a++) {
        ctx.a_mask = a;
        ctx.da = da_z + a;
        arb_set_fmpq(tmp_a, da_z + a, 64);
        double da_d = arf_get_d(arb_midref(tmp_a), ARF_RND_UP);
        ctx.R2_lim = da_d + R2_pad;
        acb_zero(ctx.acc);
        direct_sum_rec(&ctx, s - 1, 0.0);

        if (g_out != NULL)
            acb_set_round(g_out + a, ctx.acc, prec);
        if (theta_tilde_out != NULL) {
            arb_set_fmpq(da_arb, da_z + a, work_prec);
            arb_mul(da_arb, da_arb, ctx.pi_val, work_prec);
            arb_neg(da_arb, da_arb);
            arb_exp(damp, da_arb, work_prec);
            acb_mul_arb(theta_tilde_out + a, ctx.acc, damp, work_prec);
            acb_set_round(theta_tilde_out + a, theta_tilde_out + a, prec);
        }
    }

    arb_clear(da_arb);
    arb_clear(damp);
    arb_clear(tmp_a);
    acb_clear(ctx.acc);
    arb_clear(ctx.pi_val);
    fmpq_clear(ctx.qy_tmp);
    fmpq_clear(ctx.qx_tmp);
    fmpq_clear(ctx.lin_tmp);
    fmpq_clear(ctx.diff_tmp);
    _fmpq_vec_clear(ctx.v_tmp, s);
    _fmpq_vec_clear(ctx.vt_tmp, s);
    arb_clear(ctx.re_exp);
    arb_clear(ctx.im_ang);
    acb_clear(ctx.term);
    free(ctx.cur_n);
    for (slong r = 0; r < s; r++) free(R_up[r]);
    free(R_up);
    free(t_d);
    if (t_vec) _fmpq_vec_clear(t_vec, s);
    return 0;
}
