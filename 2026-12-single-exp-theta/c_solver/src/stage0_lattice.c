#include "theta_solver.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <flint/arf.h>
#include <flint/fmpq_vec.h>
#include <flint/fmpz_lll.h>
#include <flint/fmpz_vec.h>

#ifdef _OPENMP
#include <omp.h>
#else
static inline int omp_in_parallel(void) { return 0; }
#endif

/* ============================================================================
 * Internal Exact Arithmetic & Vector Utilities
 * ============================================================================ */

static void round_fmpq_nearest(fmpz_t out, const fmpq_t q)
{
    /* floor(q + 1/2) = floor((2*num + den) / (2*den)) */
    fmpz_t num2, den2;
    fmpz_init(num2);
    fmpz_init(den2);
    fmpz_mul_2exp(num2, fmpq_numref(q), 1);
    fmpz_add(num2, num2, fmpq_denref(q));
    fmpz_mul_2exp(den2, fmpq_denref(q), 1);
    fmpz_fdiv_q(out, num2, den2);
    fmpz_clear(num2);
    fmpz_clear(den2);
}

static void mat_to_exact_int(fmpz_mat_t G_int, fmpz_t den_lcm, const fmpq_mat_t Y)
{
    const slong s = fmpq_mat_nrows(Y);
    fmpz_one(den_lcm);
    for (slong i = 0; i < s; i++) {
        for (slong j = 0; j < s; j++) {
            fmpz_lcm(den_lcm, den_lcm, fmpq_denref(fmpq_mat_entry(Y, i, j)));
        }
    }
    fmpz_t mult;
    fmpz_init(mult);
    for (slong i = 0; i < s; i++) {
        for (slong j = 0; j < s; j++) {
            fmpz_divexact(mult, den_lcm, fmpq_denref(fmpq_mat_entry(Y, i, j)));
            fmpz_mul(fmpz_mat_entry(G_int, i, j), fmpq_numref(fmpq_mat_entry(Y, i, j)), mult);
        }
    }
    fmpz_clear(mult);
}

static void quad_form_fmpz_vec(fmpz_t out, const fmpz_mat_t G, const fmpz *v, slong s, fmpz_t tmp)
{
    fmpz_zero(out);
    for (slong i = 0; i < s; i++) {
        if (fmpz_is_zero(v + i)) continue;
        /* Diagonal term */
        fmpz_mul(tmp, v + i, v + i);
        fmpz_addmul(out, tmp, fmpz_mat_entry(G, i, i));
        /* Off-diagonal symmetric pairs */
        for (slong j = i + 1; j < s; j++) {
            if (fmpz_is_zero(v + j)) continue;
            fmpz_mul(tmp, v + i, v + j);
            fmpz_mul_2exp(tmp, tmp, 1);
            fmpz_addmul(out, tmp, fmpz_mat_entry(G, i, j));
        }
    }
}

static void quad_form_fmpq_vec(fmpq_t out, const fmpq_mat_t M, const fmpq *v, slong s, fmpq_t tmp)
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

static void inner_fmpq_vec(fmpq_t out, const fmpq_mat_t M, const fmpq *u, const fmpq *v, slong s, fmpq_t tmp)
{
    fmpq_zero(out);
    for (slong i = 0; i < s; i++) {
        if (fmpq_is_zero(u + i)) continue;
        for (slong j = 0; j < s; j++) {
            if (fmpq_is_zero(v + j)) continue;
            fmpq_mul(tmp, u + i, v + j);
            fmpq_mul(tmp, tmp, fmpq_mat_entry(M, i, j));
            fmpq_add(out, out, tmp);
        }
    }
}

/* Compute exact unimodular integer inverse U_inv = U^{-1} for |det(U)| == 1. */
static int inv_unimodular_fmpz_mat(fmpz_mat_t U_inv, const fmpz_mat_t U)
{
    const slong s = fmpz_mat_nrows(U);
    fmpq_mat_t Uq, Uq_inv;
    fmpq_mat_init(Uq, s, s);
    fmpq_mat_init(Uq_inv, s, s);
    fmpq_mat_set_fmpz_mat(Uq, U);
    int ok = fmpq_mat_inv(Uq_inv, Uq);
    if (!ok) {
        fmpq_mat_clear(Uq);
        fmpq_mat_clear(Uq_inv);
        return -1;
    }
    for (slong i = 0; i < s; i++) {
        for (slong j = 0; j < s; j++) {
            if (!fmpz_is_one(fmpq_denref(fmpq_mat_entry(Uq_inv, i, j)))) {
                fmpq_mat_clear(Uq);
                fmpq_mat_clear(Uq_inv);
                return -2;
            }
            fmpz_set(fmpz_mat_entry(U_inv, i, j), fmpq_numref(fmpq_mat_entry(Uq_inv, i, j)));
        }
    }
    fmpq_mat_clear(Uq);
    fmpq_mat_clear(Uq_inv);
    return 0;
}

/* Exact integer Gram-matrix LLL: finds unimodular U (column basis) such that
 * G_red = U^T * G_orig * U is LLL-reduced, plus U_inv = U^{-1}. */
static int exact_gram_lll(
    fmpz_mat_t G_red,
    fmpz_mat_t U,
    fmpz_mat_t U_inv,
    const fmpz_mat_t G_orig)
{
    const slong s = fmpz_mat_nrows(G_orig);
    fmpz_mat_t U_row;
    fmpz_mat_init(U_row, s, s);
    fmpz_mat_one(U_row);
    fmpz_mat_set(G_red, G_orig);

    if (s > 1) {
        fmpz_lll_t fl;
        fmpz_lll_context_init(fl, 0.99, 0.501, GRAM, EXACT);
        fmpz_lll(G_red, U_row, fl);
    }

    /* FLINT GRAM LLL produces G_red = U_row * G_orig * U_row^T, so U = U_row^T
     * satisfies G_red = U^T * G_orig * U. */
    fmpz_mat_transpose(U, U_row);

    /* Verify exact unimodularity and G_red == U^T G_orig U */
    fmpz_t det;
    fmpz_init(det);
    fmpz_mat_det(det, U);
    int det_ok = fmpz_is_pm1(det);
    fmpz_clear(det);
    if (!det_ok) {
        fmpz_mat_clear(U_row);
        return -1;
    }

    fmpz_mat_t chk1, chk2;
    fmpz_mat_init(chk1, s, s);
    fmpz_mat_init(chk2, s, s);
    fmpz_mat_mul(chk1, U_row, G_orig);
    fmpz_mat_mul(chk2, chk1, U);
    int eq_ok = fmpz_mat_equal(chk2, G_red);
    fmpz_mat_clear(chk1);
    fmpz_mat_clear(chk2);
    fmpz_mat_clear(U_row);
    if (!eq_ok) return -2;

    return inv_unimodular_fmpz_mat(U_inv, U);
}

static void build_mod2_perm(uint64_t *red_to_orig, uint64_t *orig_to_red, const fmpz_mat_t U)
{
    const slong s = fmpz_mat_nrows(U);
    if (s < 1 || s > THETA_MAX_RANK || !red_to_orig || !orig_to_red) return;
    const slong n_cosets = WORD(1) << s;
    uint64_t col_masks[THETA_MAX_RANK];
    for (slong j = 0; j < s; j++) {
        uint64_t m = 0;
        for (slong i = 0; i < s; i++) {
            if (fmpz_is_odd(fmpz_mat_entry(U, i, j)))
                m |= (UINT64_C(1) << i);
        }
        col_masks[j] = m;
    }
    for (slong b = 0; b < n_cosets; b++) {
        uint64_t om = 0;
        for (slong j = 0; j < s; j++) {
            if ((b >> j) & 1)
                om ^= col_masks[j];
        }
        red_to_orig[b] = om;
        orig_to_red[om] = (uint64_t)b;
    }
}

/* Auto-escalating certified arb_t Cholesky: computes upper-triangular R = L^T
 * where L L^T = G_red, returning the working precision used (> 0) or -1 on error. */
static slong certified_upper_cholesky(arb_mat_t R_up, const fmpz_mat_t G_red)
{
    const slong s = fmpz_mat_nrows(G_red);
    slong max_bits = 1;
    for (slong i = 0; i < s; i++) {
        for (slong j = 0; j < s; j++) {
            slong b = fmpz_bits(fmpz_mat_entry(G_red, i, j));
            if (b > max_bits) max_bits = b;
        }
    }

    slong prec = max_bits * 2 + 256;
    if (prec < 256) prec = 256;
    const slong max_prec = max_bits * 8 + 16384;

    arb_mat_t G_arb, L_low;
    arb_mat_init(G_arb, s, s);
    arb_mat_init(L_low, s, s);

    slong ok_prec = -1;
    while (prec <= max_prec) {
        arb_mat_set_fmpz_mat(G_arb, G_red);
        if (arb_mat_cho(L_low, G_arb, prec)) {
            int pivots_good = 1;
            slong need_acc = max_bits + 64;
            for (slong i = 0; i < s; i++) {
                if (!arb_is_positive(arb_mat_entry(L_low, i, i)) ||
                    arb_rel_accuracy_bits(arb_mat_entry(L_low, i, i)) < need_acc) {
                    pivots_good = 0;
                    break;
                }
            }
            if (pivots_good) {
                arb_mat_transpose(R_up, L_low);
                ok_prec = prec;
                break;
            }
        }
        prec *= 2;
    }

    arb_mat_clear(G_arb);
    arb_mat_clear(L_low);
    return ok_prec;
}

/* ============================================================================
 * Exact-Leaf Schnorr-Euchner Enumeration in arb_t + Exact fmpz_t Comparisons
 * ============================================================================ */

static void arb_nearest_int_parity(fmpz_t out, const arb_t x, int parity, slong prec)
{
    /* k = floor((x - parity + 1) / 2), out = 2*k + parity */
    arb_t t;
    arf_t mid;
    arb_init(t);
    arf_init(mid);
    arb_sub_si(t, x, parity - 1, prec);
    arb_mul_2exp_si(t, t, -1);
    arf_set(mid, arb_midref(t));
    arf_get_fmpz(out, mid, ARF_RND_FLOOR);
    fmpz_mul_2exp(out, out, 1);
    fmpz_add_si(out, out, parity);
    arb_clear(t);
    arf_clear(mid);
}

static void arb_nearest_int(fmpz_t out, const arb_t x, slong prec)
{
    /* floor(x + 1/2) = floor((2*x + 1)/2) */
    arb_t t;
    arf_t mid;
    arb_init(t);
    arf_init(mid);
    arb_mul_2exp_si(t, x, 1);
    arb_add_si(t, t, 1, prec);
    arb_mul_2exp_si(t, t, -1);
    arf_set(mid, arb_midref(t));
    arf_get_fmpz(out, mid, ARF_RND_FLOOR);
    arb_clear(t);
    arf_clear(mid);
}

/* Dynamic list of exact fmpz vectors (each of length s) */
typedef struct {
    slong s;
    slong len;
    slong cap;
    fmpz *data; /* flat len * s */
} fmpz_veclist_t;

static void veclist_init(fmpz_veclist_t *vl, slong s, slong init_cap)
{
    vl->s = s;
    vl->len = 0;
    vl->cap = init_cap > 0 ? init_cap : 8;
    vl->data = _fmpz_vec_init(vl->cap * s);
}

static void veclist_clear(fmpz_veclist_t *vl)
{
    _fmpz_vec_clear(vl->data, vl->cap * vl->s);
    vl->data = NULL;
    vl->len = 0;
    vl->cap = 0;
}

static void veclist_reset(fmpz_veclist_t *vl)
{
    vl->len = 0;
}

static int veclist_contains(const fmpz_veclist_t *vl, const fmpz *v)
{
    const slong s = vl->s;
    for (slong i = 0; i < vl->len; i++) {
        if (_fmpz_vec_equal(vl->data + i * s, v, s))
            return 1;
    }
    return 0;
}

static void veclist_push_unique(fmpz_veclist_t *vl, const fmpz *v)
{
    if (veclist_contains(vl, v)) return;
    const slong s = vl->s;
    if (vl->len == vl->cap) {
        slong new_cap = vl->cap * 2;
        fmpz *new_data = _fmpz_vec_init(new_cap * s);
        _fmpz_vec_set(new_data, vl->data, vl->len * s);
        _fmpz_vec_clear(vl->data, vl->cap * s);
        vl->data = new_data;
        vl->cap = new_cap;
    }
    _fmpz_vec_set(vl->data + vl->len * s, v, s);
    vl->len++;
}

typedef struct {
    slong s;
    slong prec;
    const fmpz_mat_t *G_red;
    const arb_mat_t *R_up;
    slong b_mask;
    fmpz *cur_y;
    fmpz_t best_q;
    arb_t best_lim;       /* upper bound on best_q * (1 + rel_slack) */
    arb_t rel_mult;       /* 1 + 2^{-min(prec/2, 48)} */
    arb_t r00_pad;        /* tiny additive safety pad */
    fmpz_veclist_t found;
    fmpz_t q_tmp, tmp_z;
    /* Per-level scratch arrays (indexed by level 0..s-1) */
    arb_ptr sh_arr;
    arb_ptr rem_arr;
    arb_ptr rad_arr;
    arb_ptr cen_arr;
    arb_ptr d_arr;
    arb_ptr acc_nxt_arr;
    fmpz *lo_arr;
    fmpz *hi_arr;
    fmpz *z_arr;
} unshifted_enum_ctx_t;

static void unshifted_update_lim(unshifted_enum_ctx_t *ctx)
{
    /* Exact integer bound in arb_t: ball radii of R_up and acc provide rigorous outward slack */
    arb_set_fmpz(ctx->best_lim, ctx->best_q);
}

static void unshifted_enum_rec(unshifted_enum_ctx_t *ctx, slong idx, const arb_t acc)
{
    const slong s = ctx->s;
    const slong prec = ctx->prec;

    if (idx < 0) {
        quad_form_fmpz_vec(ctx->q_tmp, *ctx->G_red, ctx->cur_y, s, ctx->tmp_z);
        int cmp = fmpz_cmp(ctx->q_tmp, ctx->best_q);
        if (cmp < 0) {
            fmpz_set(ctx->best_q, ctx->q_tmp);
            unshifted_update_lim(ctx);
            veclist_reset(&ctx->found);
            veclist_push_unique(&ctx->found, ctx->cur_y);
        } else if (cmp == 0 && ctx->found.len < 3) {
            /* Only len == 2 (unique antipodal pair {+v, -v}) is Voronoi-relevant;
             * capping at 3 avoids quadratic O(2^{2k}) list scans on high-tie cosets. */
            veclist_push_unique(&ctx->found, ctx->cur_y);
        }
        return;
    }

    arb_ptr rem = ctx->rem_arr + idx;
    arb_sub(rem, ctx->best_lim, acc, prec);
    /* Only prune if rem is CERTAINLY negative (upper bound < 0)! */
    if (arb_is_negative(rem))
        return;

    /* Compute sh = sum_{j=idx+1}^{s-1} R[idx][j] * cur_y[j] */
    arb_ptr sh = ctx->sh_arr + idx;
    arb_zero(sh);
    arb_t term;
    arb_init(term);
    for (slong j = idx + 1; j < s; j++) {
        if (!fmpz_is_zero(ctx->cur_y + j)) {
            arb_mul_fmpz(term, arb_mat_entry(*ctx->R_up, idx, j), ctx->cur_y + j, prec);
            arb_add(sh, sh, term, prec);
        }
    }

    /* Upper bound on sqrt(max(0, rem)) / R[idx][idx] */
    arf_t rem_ub, rii_lb, rad_ub, cen_lb, cen_ub, bound_lo, bound_hi;
    arf_init(rem_ub);
    arf_init(rii_lb);
    arf_init(rad_ub);
    arf_init(cen_lb);
    arf_init(cen_ub);
    arf_init(bound_lo);
    arf_init(bound_hi);

    arb_get_ubound_arf(rem_ub, rem, prec);
    if (arf_sgn(rem_ub) < 0) {
        arb_clear(term);
        arf_clear(rem_ub); arf_clear(rii_lb); arf_clear(rad_ub);
        arf_clear(cen_lb); arf_clear(cen_ub); arf_clear(bound_lo); arf_clear(bound_hi);
        return;
    }

    arb_srcptr rii = arb_mat_entry(*ctx->R_up, idx, idx);
    arb_ptr cen = ctx->cen_arr + idx;
    arb_neg(cen, sh);
    arb_div(cen, cen, rii, prec);

    arb_get_lbound_arf(rii_lb, rii, prec);
    arf_sqrt(rad_ub, rem_ub, prec, ARF_RND_UP);
    arf_div(rad_ub, rad_ub, rii_lb, prec, ARF_RND_UP);

    arb_get_lbound_arf(cen_lb, cen, prec);
    arb_get_ubound_arf(cen_ub, cen, prec);
    arf_sub(bound_lo, cen_lb, rad_ub, prec, ARF_RND_FLOOR);
    arf_add(bound_hi, cen_ub, rad_ub, prec, ARF_RND_CEIL);

    fmpz *lo = ctx->lo_arr + idx;
    fmpz *hi = ctx->hi_arr + idx;
    arf_get_fmpz(lo, bound_lo, ARF_RND_FLOOR);
    arf_get_fmpz(hi, bound_hi, ARF_RND_CEIL);

    int parity = (int)((ctx->b_mask >> idx) & 1);
    if ((int)fmpz_is_odd(lo) != parity)
        fmpz_add_si(lo, lo, 1);

    /* Center-outward Schnorr-Euchner ordering on [lo, hi] with step 2 */
    fmpz *z0 = ctx->z_arr + idx;
    arb_nearest_int_parity(z0, cen, parity, prec);
    if (fmpz_cmp(z0, lo) < 0) fmpz_set(z0, lo);
    if (fmpz_cmp(z0, hi) > 0) fmpz_set(z0, hi);
    if ((int)fmpz_is_odd(z0) != parity) fmpz_sub_si(z0, z0, 1);

    /* Determine initial step direction toward cen */
    arb_sub_fmpz(term, cen, z0, prec);
    int step_dir = arf_sgn(arb_midref(term)) >= 0 ? 1 : -1;

    fmpz_t cand;
    fmpz_init(cand);
    arb_ptr d_val = ctx->d_arr + idx;
    arb_ptr acc_nxt = ctx->acc_nxt_arr + idx;

    for (slong step = 0; ; step++) {
        if (step == 0) {
            fmpz_set(cand, z0);
        } else if (step & 1) {
            fmpz_add_si(cand, z0, ((step + 1) >> 1) * 2 * step_dir);
        } else {
            fmpz_add_si(cand, z0, -(step >> 1) * 2 * step_dir);
        }
        int out_lo = fmpz_cmp(cand, lo) < 0;
        int out_hi = fmpz_cmp(cand, hi) > 0;
        if (out_lo || out_hi) {
            /* Check if BOTH sides are now past [lo, hi] */
            fmpz_t other;
            fmpz_init(other);
            if (step == 0) {
                fmpz_clear(other);
                break;
            }
            if (step & 1)
                fmpz_add_si(other, z0, -((step + 1) >> 1) * 2 * step_dir);
            else
                fmpz_add_si(other, z0, ((step >> 1) + 1) * 2 * step_dir);
            int other_out = (fmpz_cmp(other, lo) < 0) || (fmpz_cmp(other, hi) > 0);
            fmpz_clear(other);
            if (other_out) break;
            continue;
        }

        arb_mul_fmpz(d_val, rii, cand, prec);
        arb_add(d_val, d_val, sh, prec);
        arb_sqr(d_val, d_val, prec);
        arb_add(acc_nxt, acc, d_val, prec);

        /* Re-check dynamic bound (best_lim may have tightened!) */
        arb_sub(term, ctx->best_lim, acc_nxt, prec);
        if (!arb_is_negative(term)) {
            fmpz_set(ctx->cur_y + idx, cand);
            unshifted_enum_rec(ctx, idx - 1, acc_nxt);
        }
    }

    fmpz_clear(cand);
    arb_clear(term);
    arf_clear(rem_ub); arf_clear(rii_lb); arf_clear(rad_ub);
    arf_clear(cen_lb); arf_clear(cen_ub); arf_clear(bound_lo); arf_clear(bound_hi);
}

/* Shifted enumeration context: minimizes (y - c_red)^T Y_red (y - c_red) over y in Z^s,
 * using cleared exact integer denominator D_c so (D_c * y - c_num)^T G_red (D_c * y - c_num)
 * is pure fmpz_t integer arithmetic at every leaf! */
typedef struct {
    slong s;
    slong prec;
    const fmpz_mat_t *G_red;
    const arb_mat_t *R_up;
    const fmpz *c_num;    /* length s: exact c_red[i] = c_num[i] / D_c */
    fmpz_t D_c;           /* common denominator of c_red */
    arb_ptr c_arb;        /* length s: c_red in arb_t */
    fmpz *cur_y;          /* length s */
    fmpz *diff_int;       /* length s: D_c * cur_y - c_num */
    fmpz *best_y;         /* length s */
    fmpz_t best_q_scaled; /* exact min (D_c*y - c_num)^T G_red (D_c*y - c_num) */
    arb_t inv_Dc_sq;      /* 1 / D_c^2 */
    arb_t best_lim;
    arb_t rel_mult;
    arb_t r00_pad;
    fmpz_t q_tmp, tmp_z;
    arb_ptr sh_arr;
    arb_ptr rem_arr;
    arb_ptr cen_arr;
    arb_ptr d_arr;
    arb_ptr acc_nxt_arr;
    fmpz *lo_arr;
    fmpz *hi_arr;
    fmpz *z_arr;
} shifted_enum_ctx_t;

static void shifted_update_lim(shifted_enum_ctx_t *ctx)
{
    /* Exact rational bound in arb_t: ball arithmetic tracks rounding outward automatically */
    arb_set_fmpz(ctx->best_lim, ctx->best_q_scaled);
    arb_mul(ctx->best_lim, ctx->best_lim, ctx->inv_Dc_sq, ctx->prec);
}

static void shifted_enum_rec(shifted_enum_ctx_t *ctx, slong idx, const arb_t acc)
{
    const slong s = ctx->s;
    const slong prec = ctx->prec;

    if (idx < 0) {
        for (slong i = 0; i < s; i++) {
            fmpz_mul(ctx->diff_int + i, ctx->cur_y + i, ctx->D_c);
            fmpz_sub(ctx->diff_int + i, ctx->diff_int + i, ctx->c_num + i);
        }
        quad_form_fmpz_vec(ctx->q_tmp, *ctx->G_red, ctx->diff_int, s, ctx->tmp_z);
        if (fmpz_cmp(ctx->q_tmp, ctx->best_q_scaled) < 0) {
            fmpz_set(ctx->best_q_scaled, ctx->q_tmp);
            _fmpz_vec_set(ctx->best_y, ctx->cur_y, s);
            shifted_update_lim(ctx);
        }
        return;
    }

    arb_ptr rem = ctx->rem_arr + idx;
    arb_sub(rem, ctx->best_lim, acc, prec);
    if (arb_is_negative(rem))
        return;

    arb_ptr sh = ctx->sh_arr + idx;
    arb_zero(sh);
    arb_t term, yc;
    arb_init(term);
    arb_init(yc);
    for (slong j = idx + 1; j < s; j++) {
        arb_set_fmpz(yc, ctx->cur_y + j);
        arb_sub(yc, yc, ctx->c_arb + j, prec);
        arb_mul(term, arb_mat_entry(*ctx->R_up, idx, j), yc, prec);
        arb_add(sh, sh, term, prec);
    }

    arf_t rem_ub, rii_lb, rad_ub, cen_lb, cen_ub, bound_lo, bound_hi;
    arf_init(rem_ub); arf_init(rii_lb); arf_init(rad_ub);
    arf_init(cen_lb); arf_init(cen_ub); arf_init(bound_lo); arf_init(bound_hi);

    arb_get_ubound_arf(rem_ub, rem, prec);
    if (arf_sgn(rem_ub) < 0) {
        arb_clear(term); arb_clear(yc);
        arf_clear(rem_ub); arf_clear(rii_lb); arf_clear(rad_ub);
        arf_clear(cen_lb); arf_clear(cen_ub); arf_clear(bound_lo); arf_clear(bound_hi);
        return;
    }

    arb_srcptr rii = arb_mat_entry(*ctx->R_up, idx, idx);
    arb_ptr cen = ctx->cen_arr + idx;
    arb_div(term, sh, rii, prec);
    arb_sub(cen, ctx->c_arb + idx, term, prec);

    arb_get_lbound_arf(rii_lb, rii, prec);
    arf_sqrt(rad_ub, rem_ub, prec, ARF_RND_UP);
    arf_div(rad_ub, rad_ub, rii_lb, prec, ARF_RND_UP);

    arb_get_lbound_arf(cen_lb, cen, prec);
    arb_get_ubound_arf(cen_ub, cen, prec);
    arf_sub(bound_lo, cen_lb, rad_ub, prec, ARF_RND_FLOOR);
    arf_add(bound_hi, cen_ub, rad_ub, prec, ARF_RND_CEIL);

    fmpz *lo = ctx->lo_arr + idx;
    fmpz *hi = ctx->hi_arr + idx;
    arf_get_fmpz(lo, bound_lo, ARF_RND_FLOOR);
    arf_get_fmpz(hi, bound_hi, ARF_RND_CEIL);

    fmpz *z0 = ctx->z_arr + idx;
    arb_nearest_int(z0, cen, prec);
    if (fmpz_cmp(z0, lo) < 0) fmpz_set(z0, lo);
    if (fmpz_cmp(z0, hi) > 0) fmpz_set(z0, hi);

    arb_sub_fmpz(term, cen, z0, prec);
    int step_dir = arf_sgn(arb_midref(term)) >= 0 ? 1 : -1;

    fmpz_t cand;
    fmpz_init(cand);
    arb_ptr d_val = ctx->d_arr + idx;
    arb_ptr acc_nxt = ctx->acc_nxt_arr + idx;

    for (slong step = 0; ; step++) {
        if (step == 0) {
            fmpz_set(cand, z0);
        } else if (step & 1) {
            fmpz_add_si(cand, z0, ((step + 1) >> 1) * step_dir);
        } else {
            fmpz_add_si(cand, z0, -(step >> 1) * step_dir);
        }
        int out_lo = fmpz_cmp(cand, lo) < 0;
        int out_hi = fmpz_cmp(cand, hi) > 0;
        if (out_lo || out_hi) {
            fmpz_t other;
            fmpz_init(other);
            if (step == 0) {
                fmpz_clear(other);
                break;
            }
            if (step & 1)
                fmpz_add_si(other, z0, -((step + 1) >> 1) * step_dir);
            else
                fmpz_add_si(other, z0, ((step >> 1) + 1) * step_dir);
            int other_out = (fmpz_cmp(other, lo) < 0) || (fmpz_cmp(other, hi) > 0);
            fmpz_clear(other);
            if (other_out) break;
            continue;
        }

        arb_set_fmpz(yc, cand);
        arb_sub(yc, yc, ctx->c_arb + idx, prec);
        arb_mul(d_val, rii, yc, prec);
        arb_add(d_val, d_val, sh, prec);
        arb_sqr(d_val, d_val, prec);
        arb_add(acc_nxt, acc, d_val, prec);

        arb_sub(term, ctx->best_lim, acc_nxt, prec);
        if (!arb_is_negative(term)) {
            fmpz_set(ctx->cur_y + idx, cand);
            shifted_enum_rec(ctx, idx - 1, acc_nxt);
        }
    }

    fmpz_clear(cand);
    arb_clear(term);
    arb_clear(yc);
    arf_clear(rem_ub); arf_clear(rii_lb); arf_clear(rad_ub);
    arf_clear(cen_lb); arf_clear(cen_ub); arf_clear(bound_lo); arf_clear(bound_hi);
}

/* Core exact Voronoi + unshifted/shifted coset minimizer solver on an arbitrary
 * exact rational SPD matrix Y (and optional shift target t in Q^s). */
static int solve_voronoi_and_mins_core(
    fmpz_mat_t vr_out,
    slong *n_vr_out,
    fmpz_mat_t v0_0_doubled_out, /* 2^s x s in original coords of Y */
    fmpq *d0_out,                /* length 2^s */
    fmpz_mat_t v0_z_doubled_out, /* 2^s x s, or NULL if t == NULL */
    fmpq *dz_out,                /* length 2^s, or NULL if t == NULL */
    const fmpq_mat_t Y,
    const fmpq *t)
{
    const slong s = fmpq_mat_nrows(Y);
    if (s < 1 || s > THETA_MAX_RANK || fmpq_mat_ncols(Y) != s)
        return -1;
    const slong n_cosets = WORD(1) << s;

    fmpz_mat_t G_orig, G_red, U, U_inv;
    fmpz_t den_lcm;
    fmpz_mat_init(G_orig, s, s);
    fmpz_mat_init(G_red, s, s);
    fmpz_mat_init(U, s, s);
    fmpz_mat_init(U_inv, s, s);
    fmpz_init(den_lcm);

    mat_to_exact_int(G_orig, den_lcm, Y);
    int rc = exact_gram_lll(G_red, U, U_inv, G_orig);
    if (rc != 0) {
        fmpz_mat_clear(G_orig); fmpz_mat_clear(G_red);
        fmpz_mat_clear(U); fmpz_mat_clear(U_inv); fmpz_clear(den_lcm);
        return -10 + rc;
    }

    arb_mat_t R_up;
    arb_mat_init(R_up, s, s);
    slong chol_prec = certified_upper_cholesky(R_up, G_red);
    if (chol_prec < 0) {
        arb_mat_clear(R_up);
        fmpz_mat_clear(G_orig); fmpz_mat_clear(G_red);
        fmpz_mat_clear(U); fmpz_mat_clear(U_inv); fmpz_clear(den_lcm);
        return -20;
    }

    uint64_t *red_to_orig = (uint64_t *)calloc((size_t)n_cosets, sizeof(uint64_t));
    uint64_t *orig_to_red = (uint64_t *)calloc((size_t)n_cosets, sizeof(uint64_t));
    if (!red_to_orig || !orig_to_red) {
        free(red_to_orig); free(orig_to_red);
        arb_mat_clear(R_up);
        fmpz_mat_clear(G_orig); fmpz_mat_clear(G_red);
        fmpz_mat_clear(U); fmpz_mat_clear(U_inv); fmpz_clear(den_lcm);
        return -5;
    }
    build_mod2_perm(red_to_orig, orig_to_red, U);

    /* ---------- Unshifted cosets & VR(Y) ---------- */
    fmpq_zero(d0_out + 0);
    for (slong i = 0; i < s; i++)
        fmpz_zero(fmpz_mat_entry(v0_0_doubled_out, 0, i));

    fmpz_veclist_t vr_list;
    veclist_init(&vr_list, s, 2 * n_cosets);

    fmpz_t den4;
    fmpz_init(den4);
    fmpz_mul_2exp(den4, den_lcm, 2);

    #pragma omp parallel if (!omp_in_parallel() && n_cosets >= 64)
    {
        unshifted_enum_ctx_t l_uctx;
        l_uctx.s = s;
        l_uctx.prec = chol_prec;
        l_uctx.G_red = &G_red;
        l_uctx.R_up = &R_up;
        l_uctx.cur_y = _fmpz_vec_init(s);
        fmpz_init(l_uctx.best_q);
        arb_init(l_uctx.best_lim);
        arb_init(l_uctx.rel_mult);
        arb_init(l_uctx.r00_pad);
        veclist_init(&l_uctx.found, s, 8);
        fmpz_init(l_uctx.q_tmp);
        fmpz_init(l_uctx.tmp_z);
        l_uctx.sh_arr = _arb_vec_init(s);
        l_uctx.rem_arr = _arb_vec_init(s);
        l_uctx.rad_arr = _arb_vec_init(s);
        l_uctx.cen_arr = _arb_vec_init(s);
        l_uctx.d_arr = _arb_vec_init(s);
        l_uctx.acc_nxt_arr = _arb_vec_init(s);
        l_uctx.lo_arr = _fmpz_vec_init(s);
        l_uctx.hi_arr = _fmpz_vec_init(s);
        l_uctx.z_arr = _fmpz_vec_init(s);

        arb_one(l_uctx.rel_mult);
        arb_t eps_rel;
        arb_init(eps_rel);
        arb_set_si(eps_rel, 1);
        arb_mul_2exp_si(eps_rel, eps_rel, -32);
        arb_add(l_uctx.rel_mult, l_uctx.rel_mult, eps_rel, chol_prec);
        arb_sqr(l_uctx.r00_pad, arb_mat_entry(R_up, 0, 0), chol_prec);
        arb_mul(l_uctx.r00_pad, l_uctx.r00_pad, eps_rel, chol_prec);
        arb_clear(eps_rel);

        fmpz *l_y_bab = _fmpz_vec_init(s);
        fmpz *l_v_orig = _fmpz_vec_init(s);
        arb_t l_zero_arb, l_bab_sh, l_bab_cen, l_bab_t;
        arb_init(l_zero_arb); arb_zero(l_zero_arb);
        arb_init(l_bab_sh); arb_init(l_bab_cen); arb_init(l_bab_t);
        fmpz_veclist_t loc_vr;
        veclist_init(&loc_vr, s, 64);

        #pragma omp for schedule(dynamic, 16)
        for (slong b_mask = 1; b_mask < n_cosets; b_mask++) {
            l_uctx.b_mask = b_mask;

            /* Backward Babai nearest-plane initial vector */
            for (slong i = s - 1; i >= 0; i--) {
                arb_zero(l_bab_sh);
                for (slong j = i + 1; j < s; j++) {
                    arb_mul_fmpz(l_bab_t, arb_mat_entry(R_up, i, j), l_y_bab + j, chol_prec);
                    arb_add(l_bab_sh, l_bab_sh, l_bab_t, chol_prec);
                }
                arb_neg(l_bab_cen, l_bab_sh);
                arb_div(l_bab_cen, l_bab_cen, arb_mat_entry(R_up, i, i), chol_prec);
                arb_nearest_int_parity(l_y_bab + i, l_bab_cen, (int)((b_mask >> i) & 1), chol_prec);
            }

            quad_form_fmpz_vec(l_uctx.best_q, G_red, l_y_bab, s, l_uctx.tmp_z);
            unshifted_update_lim(&l_uctx);
            veclist_reset(&l_uctx.found);
            veclist_push_unique(&l_uctx.found, l_y_bab);

            unshifted_enum_rec(&l_uctx, s - 1, l_zero_arb);

            slong om = (slong)red_to_orig[b_mask];
            fmpq_set_fmpz_frac(d0_out + om, l_uctx.best_q, den4);

            /* Map first minimizer y -> v_orig = U * y */
            for (slong r = 0; r < s; r++) {
                fmpz_zero(l_v_orig + r);
                for (slong c = 0; c < s; c++)
                    fmpz_addmul(l_v_orig + r, fmpz_mat_entry(U, r, c), l_uctx.found.data + c);
                fmpz_set(fmpz_mat_entry(v0_0_doubled_out, om, r), l_v_orig + r);
            }

            /* Voronoi relevance: unique antipodal pair {v, -v} */
            if (l_uctx.found.len == 2) {
                for (slong k = 0; k < 2; k++) {
                    const fmpz *yk = l_uctx.found.data + k * s;
                    for (slong r = 0; r < s; r++) {
                        fmpz_zero(l_v_orig + r);
                        for (slong c = 0; c < s; c++)
                            fmpz_addmul(l_v_orig + r, fmpz_mat_entry(U, r, c), yk + c);
                    }
                    veclist_push_unique(&loc_vr, l_v_orig);
                }
            }
        }

        #pragma omp critical(stage0_vr_merge)
        {
            for (slong i = 0; i < loc_vr.len; i++)
                veclist_push_unique(&vr_list, loc_vr.data + i * s);
        }

        veclist_clear(&loc_vr);
        arb_clear(l_zero_arb); arb_clear(l_bab_sh); arb_clear(l_bab_cen); arb_clear(l_bab_t);
        _fmpz_vec_clear(l_y_bab, s);
        _fmpz_vec_clear(l_v_orig, s);
        _fmpz_vec_clear(l_uctx.cur_y, s);
        fmpz_clear(l_uctx.best_q);
        arb_clear(l_uctx.best_lim);
        arb_clear(l_uctx.rel_mult);
        arb_clear(l_uctx.r00_pad);
        veclist_clear(&l_uctx.found);
        fmpz_clear(l_uctx.q_tmp);
        fmpz_clear(l_uctx.tmp_z);
        _arb_vec_clear(l_uctx.sh_arr, s);
        _arb_vec_clear(l_uctx.rem_arr, s);
        _arb_vec_clear(l_uctx.rad_arr, s);
        _arb_vec_clear(l_uctx.cen_arr, s);
        _arb_vec_clear(l_uctx.d_arr, s);
        _arb_vec_clear(l_uctx.acc_nxt_arr, s);
        _fmpz_vec_clear(l_uctx.lo_arr, s);
        _fmpz_vec_clear(l_uctx.hi_arr, s);
        _fmpz_vec_clear(l_uctx.z_arr, s);
    }

    /* Export VR(Y) matrix */
    fmpz_mat_clear(vr_out);
    fmpz_mat_init(vr_out, vr_list.len, s);
    for (slong i = 0; i < vr_list.len; i++) {
        for (slong j = 0; j < s; j++)
            fmpz_set(fmpz_mat_entry(vr_out, i, j), vr_list.data + i * s + j);
    }
    *n_vr_out = vr_list.len;

    veclist_clear(&vr_list);
    fmpz *y_bab = _fmpz_vec_init(s);
    fmpz *v_orig = _fmpz_vec_init(s);
    arb_t zero_arb, bab_sh, bab_cen, bab_t;
    arb_init(zero_arb); arb_zero(zero_arb);
    arb_init(bab_sh); arb_init(bab_cen); arb_init(bab_t);

    /* ---------- Shifted coset minimizers (optional) ---------- */
    if (t != NULL && v0_z_doubled_out != NULL && dz_out != NULL) {
        shifted_enum_ctx_t sctx;
        memset(&sctx, 0, sizeof(sctx));
        sctx.s = s;
        sctx.prec = chol_prec;
        sctx.G_red = &G_red;
        sctx.R_up = &R_up;
        fmpz *c_num = _fmpz_vec_init(s);
        sctx.c_num = c_num;
        fmpz_init(sctx.D_c);
        sctx.c_arb = _arb_vec_init(s);
        sctx.cur_y = _fmpz_vec_init(s);
        sctx.diff_int = _fmpz_vec_init(s);
        sctx.best_y = _fmpz_vec_init(s);
        fmpz_init(sctx.best_q_scaled);
        arb_init(sctx.inv_Dc_sq);
        arb_init(sctx.best_lim);
        arb_init(sctx.rel_mult);
        arb_init(sctx.r00_pad);
        fmpz_init(sctx.q_tmp);
        fmpz_init(sctx.tmp_z);
        sctx.sh_arr = _arb_vec_init(s);
        sctx.rem_arr = _arb_vec_init(s);
        sctx.cen_arr = _arb_vec_init(s);
        sctx.d_arr = _arb_vec_init(s);
        sctx.acc_nxt_arr = _arb_vec_init(s);
        sctx.lo_arr = _fmpz_vec_init(s);
        sctx.hi_arr = _fmpz_vec_init(s);
        sctx.z_arr = _fmpz_vec_init(s);

        arb_one(sctx.rel_mult);
        arb_t eps_rel2;
        arb_init(eps_rel2);
        arb_set_si(eps_rel2, 1);
        arb_mul_2exp_si(eps_rel2, eps_rel2, -32);
        arb_add(sctx.rel_mult, sctx.rel_mult, eps_rel2, chol_prec);
        arb_sqr(sctx.r00_pad, arb_mat_entry(R_up, 0, 0), chol_prec);
        arb_mul(sctx.r00_pad, sctx.r00_pad, eps_rel2, chol_prec);
        arb_clear(eps_rel2);

        fmpq *target_q = _fmpq_vec_init(s);
        fmpq *c_red_q = _fmpq_vec_init(s);
        fmpq_t q_tmp, half_q;
        fmpq_init(q_tmp);
        fmpq_init(half_q);
        fmpq_set_si(half_q, 1, 2);
        fmpz_t mult_z, dz_den;
        fmpz_init(mult_z);
        fmpz_init(dz_den);

        for (slong a = 0; a < n_cosets; a++) {
            /* target = t - a/2, c_red = U_inv * target */
            for (slong i = 0; i < s; i++) {
                if ((a >> i) & 1)
                    fmpq_sub(target_q + i, t + i, half_q);
                else
                    fmpq_set(target_q + i, t + i);
            }
            fmpz_one(sctx.D_c);
            for (slong i = 0; i < s; i++) {
                fmpq_zero(c_red_q + i);
                for (slong j = 0; j < s; j++) {
                    if (!fmpz_is_zero(fmpz_mat_entry(U_inv, i, j))) {
                        fmpq_mul_fmpz(q_tmp, target_q + j, fmpz_mat_entry(U_inv, i, j));
                        fmpq_add(c_red_q + i, c_red_q + i, q_tmp);
                    }
                }
                fmpz_lcm(sctx.D_c, sctx.D_c, fmpq_denref(c_red_q + i));
                arb_set_fmpq(sctx.c_arb + i, c_red_q + i, chol_prec);
            }
            for (slong i = 0; i < s; i++) {
                fmpz_divexact(mult_z, sctx.D_c, fmpq_denref(c_red_q + i));
                fmpz_mul(c_num + i, fmpq_numref(c_red_q + i), mult_z);
            }
            arb_set_fmpz(sctx.inv_Dc_sq, sctx.D_c);
            arb_sqr(sctx.inv_Dc_sq, sctx.inv_Dc_sq, chol_prec);
            arb_inv(sctx.inv_Dc_sq, sctx.inv_Dc_sq, chol_prec);

            /* Backward Babai initial bound */
            for (slong i = s - 1; i >= 0; i--) {
                arb_zero(bab_sh);
                for (slong j = i + 1; j < s; j++) {
                    arb_set_fmpz(bab_t, y_bab + j);
                    arb_sub(bab_t, bab_t, sctx.c_arb + j, chol_prec);
                    arb_mul(bab_t, arb_mat_entry(R_up, i, j), bab_t, chol_prec);
                    arb_add(bab_sh, bab_sh, bab_t, chol_prec);
                }
                arb_div(bab_t, bab_sh, arb_mat_entry(R_up, i, i), chol_prec);
                arb_sub(bab_cen, sctx.c_arb + i, bab_t, chol_prec);
                arb_nearest_int(y_bab + i, bab_cen, chol_prec);
            }

            _fmpz_vec_set(sctx.best_y, y_bab, s);
            for (slong i = 0; i < s; i++) {
                fmpz_mul(sctx.diff_int + i, y_bab + i, sctx.D_c);
                fmpz_sub(sctx.diff_int + i, sctx.diff_int + i, c_num + i);
            }
            quad_form_fmpz_vec(sctx.best_q_scaled, G_red, sctx.diff_int, s, sctx.tmp_z);
            shifted_update_lim(&sctx);

            shifted_enum_rec(&sctx, s - 1, zero_arb);

            /* dz[a] = best_q_scaled / (den_lcm * D_c^2) */
            fmpz_mul(dz_den, sctx.D_c, sctx.D_c);
            fmpz_mul(dz_den, dz_den, den_lcm);
            fmpq_set_fmpz_frac(dz_out + a, sctx.best_q_scaled, dz_den);

            /* v0_z_doubled[a] = 2*(U * best_y) + a */
            for (slong r = 0; r < s; r++) {
                fmpz_zero(v_orig + r);
                for (slong c = 0; c < s; c++)
                    fmpz_addmul(v_orig + r, fmpz_mat_entry(U, r, c), sctx.best_y + c);
                fmpz_mul_2exp(v_orig + r, v_orig + r, 1);
                if ((a >> r) & 1)
                    fmpz_add_si(v_orig + r, v_orig + r, 1);
                fmpz_set(fmpz_mat_entry(v0_z_doubled_out, a, r), v_orig + r);
            }
        }

        _fmpq_vec_clear(target_q, s);
        _fmpq_vec_clear(c_red_q, s);
        fmpq_clear(q_tmp);
        fmpq_clear(half_q);
        fmpz_clear(mult_z);
        fmpz_clear(dz_den);

        _fmpz_vec_clear(c_num, s);
        fmpz_clear(sctx.D_c);
        _arb_vec_clear(sctx.c_arb, s);
        _fmpz_vec_clear(sctx.cur_y, s);
        _fmpz_vec_clear(sctx.diff_int, s);
        _fmpz_vec_clear(sctx.best_y, s);
        fmpz_clear(sctx.best_q_scaled);
        arb_clear(sctx.inv_Dc_sq);
        arb_clear(sctx.best_lim);
        arb_clear(sctx.rel_mult);
        arb_clear(sctx.r00_pad);
        fmpz_clear(sctx.q_tmp);
        fmpz_clear(sctx.tmp_z);
        _arb_vec_clear(sctx.sh_arr, s);
        _arb_vec_clear(sctx.rem_arr, s);
        _arb_vec_clear(sctx.cen_arr, s);
        _arb_vec_clear(sctx.d_arr, s);
        _arb_vec_clear(sctx.acc_nxt_arr, s);
        _fmpz_vec_clear(sctx.lo_arr, s);
        _fmpz_vec_clear(sctx.hi_arr, s);
        _fmpz_vec_clear(sctx.z_arr, s);
    }

    arb_clear(zero_arb); arb_clear(bab_sh); arb_clear(bab_cen); arb_clear(bab_t);
    fmpz_clear(den4);
    _fmpz_vec_clear(y_bab, s);
    _fmpz_vec_clear(v_orig, s);
    free(red_to_orig);
    free(orig_to_red);
    arb_mat_clear(R_up);
    fmpz_mat_clear(G_orig);
    fmpz_mat_clear(G_red);
    fmpz_mat_clear(U);
    fmpz_mat_clear(U_inv);
    fmpz_clear(den_lcm);
    return 0;
}

/* ============================================================================
 * Public Stage 0 Lifecycle & Algorithm A.1 Implementation
 * ============================================================================ */

void theta_stage0_init(theta_stage0_t *st, slong s)
{
    memset(st, 0, sizeof(*st));
    if (s < 1 || s > THETA_MAX_RANK) return;
    st->s = s;
    st->n_cosets = WORD(1) << s;
    fmpz_mat_init(st->U, s, s);
    fmpz_mat_init(st->U_inv, s, s);
    fmpq_mat_init(st->X_red, s, s);
    fmpq_mat_init(st->Y_red, s, s);
    st->red_to_orig = (uint64_t *)calloc((size_t)st->n_cosets, sizeof(uint64_t));
    st->orig_to_red = (uint64_t *)calloc((size_t)st->n_cosets, sizeof(uint64_t));
    st->m_qp = _fmpz_vec_init(s);
    st->k_qp = _fmpz_vec_init(s);
    st->u_prime = _fmpq_vec_init(s);
    st->w_prime = _fmpq_vec_init(s);
    st->t_prime = _fmpq_vec_init(s);
    fmpq_init(st->phi_qp_exp);
    fmpz_mat_init(st->vr, 0, s);
    fmpz_mat_init(st->v0_0_doubled, st->n_cosets, s);
    st->d0 = _fmpq_vec_init(st->n_cosets);
    fmpq_init(st->lam1_sq);
    fmpz_mat_init(st->v0_z_doubled, st->n_cosets, s);
    st->dz = _fmpq_vec_init(st->n_cosets);
    fmpz_mat_init(st->sm_vecs, s, s);
    st->lam_sq = _fmpq_vec_init(s);
    arb_init(st->mu_sq);
    fmpq_mat_init(st->L_W_hat, s, s);
    fmpq_mat_init(st->W_unit_hat, s, s);
}

void theta_stage0_clear(theta_stage0_t *st)
{
    fmpz_mat_clear(st->U);
    fmpz_mat_clear(st->U_inv);
    fmpq_mat_clear(st->X_red);
    fmpq_mat_clear(st->Y_red);
    free(st->red_to_orig);
    free(st->orig_to_red);
    _fmpz_vec_clear(st->m_qp, st->s);
    _fmpz_vec_clear(st->k_qp, st->s);
    _fmpq_vec_clear(st->u_prime, st->s);
    _fmpq_vec_clear(st->w_prime, st->s);
    _fmpq_vec_clear(st->t_prime, st->s);
    fmpq_clear(st->phi_qp_exp);
    fmpz_mat_clear(st->vr);
    fmpz_mat_clear(st->v0_0_doubled);
    _fmpq_vec_clear(st->d0, st->n_cosets);
    fmpq_clear(st->lam1_sq);
    fmpz_mat_clear(st->v0_z_doubled);
    _fmpq_vec_clear(st->dz, st->n_cosets);
    fmpz_mat_clear(st->sm_vecs);
    _fmpq_vec_clear(st->lam_sq, st->s);
    arb_clear(st->mu_sq);
    fmpq_mat_clear(st->L_W_hat);
    fmpq_mat_clear(st->W_unit_hat);
    memset(st, 0, sizeof(*st));
}

/* Helper struct for sorting VR vectors by exact fmpz norm */
typedef struct {
    slong idx;
    fmpz_t norm;
} vr_sort_item_t;

static int cmp_vr_sort(const void *a, const void *b)
{
    const vr_sort_item_t *ia = (const vr_sort_item_t *)a;
    const vr_sort_item_t *ib = (const vr_sort_item_t *)b;
    int c = fmpz_cmp(ia->norm, ib->norm);
    if (c != 0) return c;
    return (ia->idx < ib->idx) ? -1 : (ia->idx > ib->idx);
}

/* Construct exact successive minima v_1..v_s, exact rational Y-Gram-Schmidt,
 * dyadic L_W_hat, and certify (1 - 2*eps_W)^2 W_unit <= W_unit_hat <= W_unit <= Y_red. */
static int build_certified_w_unit(theta_stage0_t *st, slong p_W_req)
{
    const slong s = st->s;
    const slong n_vr = st->n_vr;
    if (n_vr < s) return -1;

    fmpz_mat_t G_int;
    fmpz_t den_lcm, tmp_z;
    fmpz_mat_init(G_int, s, s);
    fmpz_init(den_lcm);
    fmpz_init(tmp_z);
    mat_to_exact_int(G_int, den_lcm, st->Y_red);

    /* Score and sort VR(Y_red) by exact integer norm */
    vr_sort_item_t *items = (vr_sort_item_t *)malloc((size_t)n_vr * sizeof(vr_sort_item_t));
    if (!items) {
        fmpz_mat_clear(G_int);
        fmpz_clear(den_lcm);
        fmpz_clear(tmp_z);
        return -5;
    }
    fmpz *v_row = _fmpz_vec_init(s);
    for (slong i = 0; i < n_vr; i++) {
        items[i].idx = i;
        fmpz_init(items[i].norm);
        for (slong j = 0; j < s; j++)
            fmpz_set(v_row + j, fmpz_mat_entry(st->vr, i, j));
        quad_form_fmpz_vec(items[i].norm, G_int, v_row, s, tmp_z);
    }
    qsort(items, (size_t)n_vr, sizeof(vr_sort_item_t), cmp_vr_sort);

    /* Greedy exact RREF selection of s linearly independent successive minima */
    slong *piv_cols = (slong *)malloc((size_t)s * sizeof(slong));
    fmpq **rref_rows = (fmpq **)malloc((size_t)s * sizeof(fmpq *));
    if (!piv_cols || !rref_rows) {
        free(piv_cols);
        free(rref_rows);
        for (slong i = 0; i < n_vr; i++) fmpz_clear(items[i].norm);
        free(items);
        _fmpz_vec_clear(v_row, s);
        fmpz_mat_clear(G_int);
        fmpz_clear(den_lcm);
        fmpz_clear(tmp_z);
        return -5;
    }
    for (slong i = 0; i < s; i++) rref_rows[i] = _fmpq_vec_init(s);
    fmpq *cand_row = _fmpq_vec_init(s);
    fmpq_t q_tmp, inv_p;
    fmpq_init(q_tmp);
    fmpq_init(inv_p);

    slong chosen = 0;
    for (slong idx = 0; idx < n_vr && chosen < s; idx++) {
        slong vr_i = items[idx].idx;
        for (slong j = 0; j < s; j++)
            fmpq_set_fmpz(cand_row + j, fmpz_mat_entry(st->vr, vr_i, j));

        for (slong r = 0; r < chosen; r++) {
            slong pc = piv_cols[r];
            if (!fmpq_is_zero(cand_row + pc)) {
                fmpq_t fac;
                fmpq_init(fac);
                fmpq_set(fac, cand_row + pc);
                for (slong k = pc; k < s; k++) {
                    fmpq_mul(q_tmp, fac, rref_rows[r] + k);
                    fmpq_sub(cand_row + k, cand_row + k, q_tmp);
                }
                fmpq_clear(fac);
            }
        }
        slong piv = -1;
        for (slong j = 0; j < s; j++) {
            if (!fmpq_is_zero(cand_row + j)) {
                piv = j;
                break;
            }
        }
        if (piv < 0) continue;

        fmpq_inv(inv_p, cand_row + piv);
        for (slong j = 0; j < s; j++)
            fmpq_mul(rref_rows[chosen] + j, cand_row + j, inv_p);
        piv_cols[chosen] = piv;

        for (slong j = 0; j < s; j++)
            fmpz_set(fmpz_mat_entry(st->sm_vecs, chosen, j), fmpz_mat_entry(st->vr, vr_i, j));
        fmpq_set_fmpz_frac(st->lam_sq + chosen, items[idx].norm, den_lcm);
        chosen++;
    }

    for (slong i = 0; i < n_vr; i++) fmpz_clear(items[i].norm);
    free(items);
    for (slong i = 0; i < s; i++) _fmpq_vec_clear(rref_rows[i], s);
    free(rref_rows);
    free(piv_cols);
    _fmpq_vec_clear(cand_row, s);
    _fmpz_vec_clear(v_row, s);
    fmpz_mat_clear(G_int);
    fmpz_clear(den_lcm);
    fmpz_clear(tmp_z);
    fmpq_clear(inv_p);

    if (chosen != s) {
        fmpq_clear(q_tmp);
        return -2;
    }

    /* Exact rational unnormalized Y-Gram-Schmidt:
     *   e_tilde[i] = v_i - sum_{k < i} (<v_i, e_tilde[k]>_Y / N_k) * e_tilde[k]
     *   N_i = <e_tilde[i], e_tilde[i]>_Y > 0 (exact fmpq, zero rounding loss!). */
    fmpq **e_tilde = (fmpq **)malloc((size_t)s * sizeof(fmpq *));
    fmpq **Ye_tilde = (fmpq **)malloc((size_t)s * sizeof(fmpq *));
    if (!e_tilde || !Ye_tilde) {
        free(e_tilde);
        free(Ye_tilde);
        fmpq_clear(q_tmp);
        return -5;
    }
    fmpq *N_sq = _fmpq_vec_init(s);
    fmpq_t ip, ratio;
    fmpq_init(ip);
    fmpq_init(ratio);

    for (slong i = 0; i < s; i++) {
        e_tilde[i] = _fmpq_vec_init(s);
        Ye_tilde[i] = _fmpq_vec_init(s);
        for (slong j = 0; j < s; j++)
            fmpq_set_fmpz(e_tilde[i] + j, fmpz_mat_entry(st->sm_vecs, i, j));
        for (slong k = 0; k < i; k++) {
            inner_fmpq_vec(ip, st->Y_red, e_tilde[i], e_tilde[k], s, q_tmp);
            fmpq_div(ratio, ip, N_sq + k);
            for (slong j = 0; j < s; j++) {
                fmpq_mul(q_tmp, ratio, e_tilde[k] + j);
                fmpq_sub(e_tilde[i] + j, e_tilde[i] + j, q_tmp);
            }
        }
        quad_form_fmpq_vec(N_sq + i, st->Y_red, e_tilde[i], s, q_tmp);
        /* Precompute row vector Ye_tilde[i] = Y_red * e_tilde[i] */
        for (slong j = 0; j < s; j++) {
            fmpq_zero(Ye_tilde[i] + j);
            for (slong p = 0; p < s; p++) {
                fmpq_mul(q_tmp, fmpq_mat_entry(st->Y_red, j, p), e_tilde[i] + p);
                fmpq_add(Ye_tilde[i] + j, Ye_tilde[i] + j, q_tmp);
            }
        }
    }

    /* Compute dynamic range of lam_sq, N_sq, Ye_tilde to pick safe auto p_W */
    slong range_bits = 64;
    for (slong i = 0; i < s; i++) {
        slong b1 = fmpz_bits(fmpq_numref(st->lam_sq + i)) + fmpz_bits(fmpq_denref(st->lam_sq + i));
        slong b2 = fmpz_bits(fmpq_numref(N_sq + i)) + fmpz_bits(fmpq_denref(N_sq + i));
        if (b1 > range_bits) range_bits = b1;
        if (b2 > range_bits) range_bits = b2;
        for (slong j = 0; j < s; j++) {
            slong b3 = fmpz_bits(fmpq_numref(Ye_tilde[i] + j)) + fmpz_bits(fmpq_denref(Ye_tilde[i] + j));
            if (b3 > range_bits) range_bits = b3;
        }
    }

    slong p_W = (p_W_req > 0) ? p_W_req : (range_bits + 64 + 8 * s);
    if (p_W < 96) p_W = 96;
    const slong max_pW = range_bits * 6 + 4096;
    st->w_unit_certified = 0;

    arb_mat_t L_W_arb, W_unit_arb, W_hat_arb, diff_mat, chol_tmp, Y_arb;
    arb_mat_init(L_W_arb, s, s);
    arb_mat_init(W_unit_arb, s, s);
    arb_mat_init(W_hat_arb, s, s);
    arb_mat_init(diff_mat, s, s);
    arb_mat_init(chol_tmp, s, s);
    arb_mat_init(Y_arb, s, s);

    arb_t mu_cap, lam1_arb, scale_i, entry_a, one_m_eps, low_fac;
    arb_init(mu_cap); arb_init(lam1_arb); arb_init(scale_i);
    arb_init(entry_a); arb_init(one_m_eps); arb_init(low_fac);
    fmpz_t q_round, pow2_pW;
    fmpz_init(q_round);
    fmpz_init(pow2_pW);

    while (p_W <= max_pW) {
        slong work_prec = p_W + range_bits + 128;

        /* mu^2 = min(sqrt(3)/2, lam_1^2) */
        arb_sqrt_ui(mu_cap, 3, work_prec);
        arb_mul_2exp_si(mu_cap, mu_cap, -1);
        arb_set_fmpq(lam1_arb, st->lam_sq + 0, work_prec);
        arb_min(st->mu_sq, mu_cap, lam1_arb, work_prec);

        /* eps_W = 2^{-12}, (1 - eps_W), (1 - 2*eps_W)^2 */
        arb_set_si(one_m_eps, 4095);
        arb_mul_2exp_si(one_m_eps, one_m_eps, -12);
        arb_set_si(low_fac, 2047);
        arb_mul_2exp_si(low_fac, low_fac, -11);
        arb_sqr(low_fac, low_fac, work_prec);

        /* Row i of L_W = sqrt(mu^2 / (lam_i^2 * N_i)) * (Y_red * e_tilde_i)^T */
        fmpz_one(pow2_pW);
        fmpz_mul_2exp(pow2_pW, pow2_pW, p_W);

        for (slong i = 0; i < s; i++) {
            arb_t lsq_a, nsq_a;
            arb_init(lsq_a); arb_init(nsq_a);
            arb_set_fmpq(lsq_a, st->lam_sq + i, work_prec);
            arb_set_fmpq(nsq_a, N_sq + i, work_prec);
            arb_mul(scale_i, lsq_a, nsq_a, work_prec);
            arb_div(scale_i, st->mu_sq, scale_i, work_prec);
            arb_sqrt(scale_i, scale_i, work_prec);
            arb_clear(lsq_a); arb_clear(nsq_a);

            for (slong j = 0; j < s; j++) {
                arb_set_fmpq(entry_a, Ye_tilde[i] + j, work_prec);
                arb_mul(arb_mat_entry(L_W_arb, i, j), scale_i, entry_a, work_prec);

                /* Round (1 - eps_W) * L_W[i,j] to exact dyadic 2^{-p_W} Z */
                arb_mul(entry_a, arb_mat_entry(L_W_arb, i, j), one_m_eps, work_prec);
                arb_mul_2exp_si(entry_a, entry_a, p_W);
                arf_get_fmpz(q_round, arb_midref(entry_a), ARF_RND_NEAR);
                fmpq_set_fmpz_frac(fmpq_mat_entry(st->L_W_hat, i, j), q_round, pow2_pW);
            }
        }

        /* Exact W_unit_hat = L_W_hat^T * L_W_hat */
        fmpq_mat_t L_W_hat_T;
        fmpq_mat_init(L_W_hat_T, s, s);
        fmpq_mat_transpose(L_W_hat_T, st->L_W_hat);
        fmpq_mat_mul(st->W_unit_hat, L_W_hat_T, st->L_W_hat);
        fmpq_mat_clear(L_W_hat_T);

        /* Rigorously certify in arb_t via SPD Cholesky:
         *   (1) W_unit - W_unit_hat > 0
         *   (2) W_unit_hat - (1 - 2*eps_W)^2 W_unit > 0
         *   (3) Y_red - W_unit_hat > 0
         */
        arb_mat_t L_W_arb_T;
        arb_mat_init(L_W_arb_T, s, s);
        arb_mat_transpose(L_W_arb_T, L_W_arb);
        arb_mat_mul(W_unit_arb, L_W_arb_T, L_W_arb, work_prec);
        arb_mat_clear(L_W_arb_T);

        for (slong i = 0; i < s; i++) {
            for (slong j = 0; j < s; j++) {
                arb_set_fmpq(arb_mat_entry(W_hat_arb, i, j), fmpq_mat_entry(st->W_unit_hat, i, j), work_prec);
                arb_set_fmpq(arb_mat_entry(Y_arb, i, j), fmpq_mat_entry(st->Y_red, i, j), work_prec);
            }
        }

        /* Check (1): W_unit - W_unit_hat SPD */
        arb_mat_sub(diff_mat, W_unit_arb, W_hat_arb, work_prec);
        int ok1 = arb_mat_cho(chol_tmp, diff_mat, work_prec);

        /* Check (2): W_unit_hat - (1 - 2*eps_W)^2 * W_unit SPD */
        arb_mat_scalar_mul_arb(diff_mat, W_unit_arb, low_fac, work_prec);
        arb_mat_sub(diff_mat, W_hat_arb, diff_mat, work_prec);
        int ok2 = ok1 && arb_mat_cho(chol_tmp, diff_mat, work_prec);

        /* Check (3): Y_red - W_unit_hat SPD */
        arb_mat_sub(diff_mat, Y_arb, W_hat_arb, work_prec);
        int ok3 = ok2 && arb_mat_cho(chol_tmp, diff_mat, work_prec);

        if (ok1 && ok2 && ok3) {
            st->p_W = p_W;
            st->w_unit_certified = 1;
            break;
        }
        p_W *= 2;
    }

    arb_mat_clear(L_W_arb); arb_mat_clear(W_unit_arb); arb_mat_clear(W_hat_arb);
    arb_mat_clear(diff_mat); arb_mat_clear(chol_tmp); arb_mat_clear(Y_arb);
    arb_clear(mu_cap); arb_clear(lam1_arb); arb_clear(scale_i);
    arb_clear(entry_a); arb_clear(one_m_eps); arb_clear(low_fac);
    fmpz_clear(q_round); fmpz_clear(pow2_pW);

    for (slong i = 0; i < s; i++) {
        _fmpq_vec_clear(e_tilde[i], s);
        _fmpq_vec_clear(Ye_tilde[i], s);
    }
    free(e_tilde);
    free(Ye_tilde);
    _fmpq_vec_clear(N_sq, s);
    fmpq_clear(ip);
    fmpq_clear(ratio);
    fmpq_clear(q_tmp);

    return st->w_unit_certified ? 0 : -3;
}

/* Certify exact symmetry and strict positive definiteness of rational s x s matrix Y
 * via outward-rounded Arb Cholesky (escalating precision for extreme condition numbers). */
static int certify_fmpq_mat_symm_spd(const fmpq_mat_t Y)
{
    const slong s = fmpq_mat_nrows(Y);
    if (s < 1 || s > THETA_MAX_RANK || fmpq_mat_ncols(Y) != s)
        return 0;

    slong max_bits = 16;
    for (slong i = 0; i < s; i++) {
        if (fmpz_sgn(fmpq_denref(fmpq_mat_entry(Y, i, i))) <= 0 ||
            fmpq_sgn(fmpq_mat_entry(Y, i, i)) <= 0)
            return 0;
        for (slong j = i; j < s; j++) {
            if (fmpz_sgn(fmpq_denref(fmpq_mat_entry(Y, i, j))) <= 0 ||
                fmpz_sgn(fmpq_denref(fmpq_mat_entry(Y, j, i))) <= 0)
                return 0;
            if (j > i && !fmpq_equal(fmpq_mat_entry(Y, i, j), fmpq_mat_entry(Y, j, i)))
                return 0;
            slong b = (slong)fmpz_bits(fmpq_numref(fmpq_mat_entry(Y, i, j))) +
                      (slong)fmpz_bits(fmpq_denref(fmpq_mat_entry(Y, i, j)));
            if (b > max_bits) max_bits = b;
        }
    }

    arb_mat_t Ya, La;
    arb_mat_init(Ya, s, s);
    arb_mat_init(La, s, s);
    int ok = 0;
    slong wp = max_bits * 2 + 128;
    const slong max_wp = max_bits * 8 + 4096;
    while (wp <= max_wp) {
        for (slong i = 0; i < s; i++)
            for (slong j = 0; j < s; j++)
                arb_set_fmpq(arb_mat_entry(Ya, i, j), fmpq_mat_entry(Y, i, j), wp);
        if (arb_mat_cho(La, Ya, wp)) {
            ok = 1;
            break;
        }
        wp *= 2;
    }
    arb_mat_clear(Ya);
    arb_mat_clear(La);
    return ok;
}

int theta_stage0_prepare(theta_stage0_t *st, const theta_input_t *in, slong p_W)
{
    if (st == NULL || in == NULL || in->s < 1 || in->s > THETA_MAX_RANK ||
        in->B < 1 || in->B > THETA_MAX_PREC_BITS)
        return -1;
    const slong s = in->s;
    if (st->s != s || st->red_to_orig == NULL || st->orig_to_red == NULL)
        return -1;
    if (fmpq_mat_nrows(in->X) != s || fmpq_mat_ncols(in->X) != s ||
        fmpq_mat_nrows(in->Y) != s || fmpq_mat_ncols(in->Y) != s)
        return -1;
    if (in->has_shift && (in->u == NULL || in->w == NULL))
        return -1;
    st->has_shift = in->has_shift ? 1 : 0;

    /* Defensive entry certification: canonical denominators, exact symmetry of X, exact symmetry + SPD of Y */
    for (slong i = 0; i < s; i++) {
        if (in->has_shift) {
            if (fmpz_sgn(fmpq_denref(in->u + i)) <= 0 ||
                fmpz_sgn(fmpq_denref(in->w + i)) <= 0)
                return -1;
        }
        for (slong j = 0; j < s; j++) {
            if (fmpz_sgn(fmpq_denref(fmpq_mat_entry(in->X, i, j))) <= 0)
                return -1;
        }
        for (slong j = i + 1; j < s; j++) {
            if (!fmpq_equal(fmpq_mat_entry(in->X, i, j), fmpq_mat_entry(in->X, j, i)))
                return -1;
        }
    }
    if (!certify_fmpq_mat_symm_spd(in->Y))
        return -1;

    /* Step 1: Exact rational LLL on Y */
    fmpz_mat_t G_orig, G_red;
    fmpz_t den_lcm;
    fmpz_mat_init(G_orig, s, s);
    fmpz_mat_init(G_red, s, s);
    fmpz_init(den_lcm);

    mat_to_exact_int(G_orig, den_lcm, in->Y);
    int rc = exact_gram_lll(G_red, st->U, st->U_inv, G_orig);
    fmpz_mat_clear(G_orig);
    fmpz_mat_clear(G_red);
    fmpz_clear(den_lcm);
    if (rc != 0) return -1;

    build_mod2_perm(st->red_to_orig, st->orig_to_red, st->U);

    /* X_red = U^T X U, Y_red = U^T Y U */
    fmpq_mat_t Uq, Uq_T, tmp_m;
    fmpq_mat_init(Uq, s, s);
    fmpq_mat_init(Uq_T, s, s);
    fmpq_mat_init(tmp_m, s, s);
    fmpq_mat_set_fmpz_mat(Uq, st->U);
    fmpq_mat_transpose(Uq_T, Uq);

    fmpq_mat_mul(tmp_m, Uq_T, in->X);
    fmpq_mat_mul(st->X_red, tmp_m, Uq);
    fmpq_mat_mul(tmp_m, Uq_T, in->Y);
    fmpq_mat_mul(st->Y_red, tmp_m, Uq);
    fmpq_mat_clear(Uq);
    fmpq_mat_clear(Uq_T);
    fmpq_mat_clear(tmp_m);

    /* Quasi-periodicity reduction in reduced coordinates (Alg A.1 Step 1) */
    fmpq_zero(st->phi_qp_exp);
    if (st->has_shift) {
        fmpq *u_red = _fmpq_vec_init(s);
        fmpq *w_red = _fmpq_vec_init(s);
        fmpq *t_red = _fmpq_vec_init(s);
        fmpq *u_s   = _fmpq_vec_init(s);
        fmpq_t q_tmp;
        fmpq_init(q_tmp);

        /* u_red = U^T u, w_red = U^T w */
        for (slong i = 0; i < s; i++) {
            fmpq_zero(u_red + i);
            fmpq_zero(w_red + i);
            for (slong j = 0; j < s; j++) {
                fmpq_mul_fmpz(q_tmp, in->u + j, fmpz_mat_entry(st->U, j, i));
                fmpq_add(u_red + i, u_red + i, q_tmp);
                fmpq_mul_fmpz(q_tmp, in->w + j, fmpz_mat_entry(st->U, j, i));
                fmpq_add(w_red + i, w_red + i, q_tmp);
            }
        }

        /* Solve Y_red * t_red = -w_red */
        fmpq_mat_t rhs, sol;
        fmpq_mat_init(rhs, s, 1);
        fmpq_mat_init(sol, s, 1);
        for (slong i = 0; i < s; i++)
            fmpq_neg(fmpq_mat_entry(rhs, i, 0), w_red + i);
        int ok = fmpq_mat_solve(sol, st->Y_red, rhs);
        for (slong i = 0; i < s; i++)
            fmpq_set(t_red + i, fmpq_mat_entry(sol, i, 0));
        fmpq_mat_clear(rhs);
        fmpq_mat_clear(sol);
        if (!ok) {
            _fmpq_vec_clear(u_red, s); _fmpq_vec_clear(w_red, s);
            _fmpq_vec_clear(t_red, s); _fmpq_vec_clear(u_s, s);
            fmpq_clear(q_tmp);
            return -2;
        }

        /* m = round(t_red), t' = t_red - m, w' = w_red + Y_red m, u_s = u_red + X_red m */
        for (slong i = 0; i < s; i++) {
            round_fmpq_nearest(st->m_qp + i, t_red + i);
            fmpq_sub_fmpz(st->t_prime + i, t_red + i, st->m_qp + i);
        }
        for (slong i = 0; i < s; i++) {
            fmpq_set(st->w_prime + i, w_red + i);
            fmpq_set(u_s + i, u_red + i);
            for (slong j = 0; j < s; j++) {
                fmpq_mul_fmpz(q_tmp, fmpq_mat_entry(st->Y_red, i, j), st->m_qp + j);
                fmpq_add(st->w_prime + i, st->w_prime + i, q_tmp);
                fmpq_mul_fmpz(q_tmp, fmpq_mat_entry(st->X_red, i, j), st->m_qp + j);
                fmpq_add(u_s + i, u_s + i, q_tmp);
            }
            round_fmpq_nearest(st->k_qp + i, u_s + i);
            fmpq_sub_fmpz(st->u_prime + i, u_s + i, st->k_qp + i);
        }

        /* phi_qp_exp = m^T X_red m + 2 m^T u_red */
        fmpq *m_q = _fmpq_vec_init(s);
        for (slong i = 0; i < s; i++) fmpq_set_fmpz(m_q + i, st->m_qp + i);
        quad_form_fmpq_vec(st->phi_qp_exp, st->X_red, m_q, s, q_tmp);
        for (slong i = 0; i < s; i++) {
            fmpq_mul(q_tmp, m_q + i, u_red + i);
            fmpq_mul_2exp(q_tmp, q_tmp, 1);
            fmpq_add(st->phi_qp_exp, st->phi_qp_exp, q_tmp);
        }
        _fmpq_vec_clear(m_q, s);
        _fmpq_vec_clear(u_red, s);
        _fmpq_vec_clear(w_red, s);
        _fmpq_vec_clear(t_red, s);
        _fmpq_vec_clear(u_s, s);
        fmpq_clear(q_tmp);
    } else {
        for (slong i = 0; i < s; i++) {
            fmpz_zero(st->m_qp + i);
            fmpz_zero(st->k_qp + i);
            fmpq_zero(st->u_prime + i);
            fmpq_zero(st->w_prime + i);
            fmpq_zero(st->t_prime + i);
        }
    }

    /* Step 2: Exact VR(Y_red) and unshifted/shifted coset minimizers */
    rc = solve_voronoi_and_mins_core(
        st->vr, &st->n_vr,
        st->v0_0_doubled, st->d0,
        st->has_shift ? st->v0_z_doubled : NULL,
        st->has_shift ? st->dz : NULL,
        st->Y_red,
        st->has_shift ? st->t_prime : NULL);
    if (rc != 0) return -3;

    if (!st->has_shift) {
        fmpz_mat_set(st->v0_z_doubled, st->v0_0_doubled);
        for (slong a = 0; a < st->n_cosets; a++)
            fmpq_set(st->dz + a, st->d0 + a);
    }

    /* lam1_sq = min_{a != 0} 4 d0[a] */
    fmpq_mul_2exp(st->lam1_sq, st->d0 + 1, 2);
    fmpq_t cand_l;
    fmpq_init(cand_l);
    for (slong a = 2; a < st->n_cosets; a++) {
        fmpq_mul_2exp(cand_l, st->d0 + a, 2);
        if (fmpq_cmp(cand_l, st->lam1_sq) < 0)
            fmpq_set(st->lam1_sq, cand_l);
    }
    fmpq_clear(cand_l);

    /* Steps 3-4: Exact successive minima, W_unit, certified dyadic L_W_hat */
    rc = build_certified_w_unit(st, p_W);
    if (rc != 0) return -4;

    return 0;
}

/* ============================================================================
 * Per-Node Voronoi & Theorem 4.2 Gap Certifier
 * ============================================================================ */

void theta_node_voronoi_init(theta_node_voronoi_t *nv, slong s)
{
    memset(nv, 0, sizeof(*nv));
    if (s < 1 || s > THETA_MAX_RANK) return;
    nv->s = s;
    nv->n_cosets = WORD(1) << s;
    fmpz_mat_init(nv->vr, 0, s);
    fmpz_mat_init(nv->v0_0_doubled, nv->n_cosets, s);
    nv->d0 = _fmpq_vec_init(nv->n_cosets);
    fmpz_mat_init(nv->v0_z_doubled, nv->n_cosets, s);
    nv->dz = _fmpq_vec_init(nv->n_cosets);
    fmpq_init(nv->gap_0);
    fmpq_init(nv->gap_z);
    nv->gap_0_per_coset = _fmpq_vec_init(nv->n_cosets);
    nv->gap_z_per_coset = _fmpq_vec_init(nv->n_cosets);
    fmpq_init(nv->d_max_0);
    fmpq_init(nv->d_max_z);
}

void theta_node_voronoi_clear(theta_node_voronoi_t *nv)
{
    fmpz_mat_clear(nv->vr);
    fmpz_mat_clear(nv->v0_0_doubled);
    _fmpq_vec_clear(nv->d0, nv->n_cosets);
    fmpz_mat_clear(nv->v0_z_doubled);
    _fmpq_vec_clear(nv->dz, nv->n_cosets);
    fmpq_clear(nv->gap_0);
    fmpq_clear(nv->gap_z);
    if (nv->gap_0_per_coset) _fmpq_vec_clear(nv->gap_0_per_coset, nv->n_cosets);
    if (nv->gap_z_per_coset) _fmpq_vec_clear(nv->gap_z_per_coset, nv->n_cosets);
    fmpq_clear(nv->d_max_0);
    fmpq_clear(nv->d_max_z);
    memset(nv, 0, sizeof(*nv));
}

int theta_node_voronoi_compute(
    theta_node_voronoi_t *nv,
    const fmpq_mat_t Y_k,
    const fmpq *t_k)
{
    return theta_node_voronoi_compute_ex(nv, Y_k, t_k, VORONOI_AUTO);
}

static int node_voronoi_finalize_gaps(
    theta_node_voronoi_t *nv,
    const fmpq_mat_t Y_k,
    const fmpq *t_k);

int theta_node_voronoi_from_stage0(
    theta_node_voronoi_t *nv,
    const theta_stage0_t *st)
{
    if (nv == NULL || st == NULL || nv->s != st->s || nv->n_cosets != st->n_cosets)
        return -1;
    const slong s = st->s;
    const slong n_cosets = st->n_cosets;

    nv->n_vr = st->n_vr;
    fmpz_mat_clear(nv->vr);
    fmpz_mat_init(nv->vr, st->n_vr, s);
    for (slong r = 0; r < st->n_vr; r++)
        for (slong c = 0; c < s; c++)
            fmpz_set(fmpz_mat_entry(nv->vr, r, c), fmpz_mat_entry(st->vr, r, c));

    fmpz_mat_set(nv->v0_0_doubled, st->v0_0_doubled);
    for (slong a = 0; a < n_cosets; a++)
        fmpq_set(nv->d0 + a, st->d0 + a);

    if (st->has_shift) {
        fmpz_mat_set(nv->v0_z_doubled, st->v0_z_doubled);
        for (slong a = 0; a < n_cosets; a++)
            fmpq_set(nv->dz + a, st->dz + a);
    } else {
        fmpz_mat_set(nv->v0_z_doubled, st->v0_0_doubled);
        for (slong a = 0; a < n_cosets; a++)
            fmpq_set(nv->dz + a, st->d0 + a);
    }

    return node_voronoi_finalize_gaps(nv, st->Y_red, st->has_shift ? st->t_prime : NULL);
}

int theta_node_voronoi_compute_ex(
    theta_node_voronoi_t *nv,
    const fmpq_mat_t Y_k,
    const fmpq *t_k,
    theta_voronoi_backend_t backend)
{
    if (nv == NULL || nv->s < 1 || nv->s > THETA_MAX_RANK) return -1;
    const slong s = nv->s;
    const slong n_cosets = nv->n_cosets;
    if (n_cosets != (WORD(1) << s) || fmpq_mat_nrows(Y_k) != s || !certify_fmpq_mat_symm_spd(Y_k))
        return -1;
    if (t_k != NULL) {
        for (slong i = 0; i < s; i++) {
            if (fmpz_sgn(fmpq_denref(t_k + i)) <= 0) return -1;
        }
    }

    int use_mv13 = (backend != VORONOI_ENUM);
    int rc = use_mv13
        ? theta_mv13_solve_voronoi_and_mins(
              nv->vr, &nv->n_vr,
              nv->v0_0_doubled, nv->d0,
              t_k != NULL ? nv->v0_z_doubled : NULL,
              t_k != NULL ? nv->dz : NULL,
              Y_k,
              t_k)
        : solve_voronoi_and_mins_core(
              nv->vr, &nv->n_vr,
              nv->v0_0_doubled, nv->d0,
              t_k != NULL ? nv->v0_z_doubled : NULL,
              t_k != NULL ? nv->dz : NULL,
              Y_k,
              t_k);
    if (rc != 0) return rc;

    if (t_k == NULL) {
        fmpz_mat_set(nv->v0_z_doubled, nv->v0_0_doubled);
        for (slong a = 0; a < n_cosets; a++)
            fmpq_set(nv->dz + a, nv->d0 + a);
    }

    return node_voronoi_finalize_gaps(nv, Y_k, t_k);
}

static int node_voronoi_finalize_gaps(
    theta_node_voronoi_t *nv,
    const fmpq_mat_t Y_k,
    const fmpq *t_k)
{
    const slong s = nv->s;
    const slong n_cosets = nv->n_cosets;

    /* Compute d_max_0 and d_max_z */
    fmpq_zero(nv->d_max_0);
    fmpq_zero(nv->d_max_z);
    for (slong a = 0; a < n_cosets; a++) {
        if (fmpq_cmp(nv->d0 + a, nv->d_max_0) > 0) fmpq_set(nv->d_max_0, nv->d0 + a);
        if (fmpq_cmp(nv->dz + a, nv->d_max_z) > 0) fmpq_set(nv->d_max_z, nv->dz + a);
    }

    /* Theorem 4.2 exact VR gap certification (< 2 * 2^{2s} evaluations) using the exact
     * bilinear expansion:
     *   (v_a + 2*u_r)^T G (v_a + 2*u_r) - v_a^T G v_a = 4*(u_r^T G u_r) + 4*(G v_a)^T u_r
     * with precomputed q_u[r] = u_r^T G u_r, OpenMP over cosets, and bit-exact __int128 fast path. */
    fmpz_mat_t G_int;
    fmpz_t den_lcm, den4, tmp_z;
    fmpz_mat_init(G_int, s, s);
    fmpz_init(den_lcm); fmpz_init(den4); fmpz_init(tmp_z);
    mat_to_exact_int(G_int, den_lcm, Y_k);
    fmpz_mul_2exp(den4, den_lcm, 2);

    const slong n_vr = nv->n_vr;
    nv->vr_gap_evals = n_cosets * n_vr;

    /* Precompute exact u_r^T G u_r once for all r = 0..n_vr-1 */
    fmpz *qu_vec = _fmpz_vec_init(n_vr);
    slong max_g_bits = 1, max_u_bits = 1, max_v0_bits = 1;
    for (slong i = 0; i < s; i++)
        for (slong j = 0; j < s; j++) {
            slong b = (slong)fmpz_bits(fmpz_mat_entry(G_int, i, j));
            if (b > max_g_bits) max_g_bits = b;
        }
    for (slong r = 0; r < n_vr; r++) {
        for (slong i = 0; i < s; i++) {
            slong b = (slong)fmpz_bits(fmpz_mat_entry(nv->vr, r, i));
            if (b > max_u_bits) max_u_bits = b;
        }
    }
    for (slong a = 0; a < n_cosets; a++) {
        for (slong i = 0; i < s; i++) {
            slong b = (slong)fmpz_bits(fmpz_mat_entry(nv->v0_0_doubled, a, i));
            if (b > max_v0_bits) max_v0_bits = b;
        }
    }

    #pragma omp parallel if (!omp_in_parallel() && n_vr >= 256)
    {
        fmpz *u_tmp = _fmpz_vec_init(s);
        fmpz_t q_loc, t_loc;
        fmpz_init(q_loc); fmpz_init(t_loc);
        #pragma omp for schedule(static)
        for (slong r = 0; r < n_vr; r++) {
            for (slong i = 0; i < s; i++)
                fmpz_set(u_tmp + i, fmpz_mat_entry(nv->vr, r, i));
            quad_form_fmpz_vec(q_loc, G_int, u_tmp, s, t_loc);
            fmpz_set(qu_vec + r, q_loc);
        }
        fmpz_clear(q_loc); fmpz_clear(t_loc);
        _fmpz_vec_clear(u_tmp, s);
    }

    /* Check if unshifted 4*u^T G u + 4*(G v_a)^T u fits provably without overflow in signed __int128 */
    slong s_bits = 1;
    while ((WORD(1) << s_bits) < s) s_bits++;
    int use_i128_0 = (n_vr > 0 && max_g_bits <= 58 && max_u_bits <= 30 && max_v0_bits <= 30 &&
                      (max_g_bits + max_u_bits + ((max_u_bits > max_v0_bits) ? max_u_bits : max_v0_bits) + 2 * s_bits + 8) <= 122);

    fmpz *best_a0_arr = _fmpz_vec_init(n_cosets);
    int  *has_a0_arr  = (int *)calloc((size_t)n_cosets, sizeof(int));
    if (!has_a0_arr) {
        _fmpz_vec_clear(best_a0_arr, n_cosets);
        _fmpz_vec_clear(qu_vec, n_vr);
        fmpz_mat_clear(G_int);
        fmpz_clear(den_lcm); fmpz_clear(den4); fmpz_clear(tmp_z);
        return -5;
    }

    int i128_alloc_ok = 0;
    if (use_i128_0) {
        int64_t *G64 = (int64_t *)malloc((size_t)s * (size_t)s * sizeof(int64_t));
        int64_t *U64 = (int64_t *)malloc((size_t)n_vr * (size_t)s * sizeof(int64_t));
        __int128 *qu4_128 = (__int128 *)malloc((size_t)n_vr * sizeof(__int128));
        uint8_t *is_pair = (uint8_t *)malloc((size_t)n_vr * sizeof(uint8_t));
        if (G64 && U64 && qu4_128 && is_pair) {
            i128_alloc_ok = 1;
            for (slong i = 0; i < s; i++)
                for (slong j = 0; j < s; j++)
                    G64[i * s + j] = (int64_t)fmpz_get_si(fmpz_mat_entry(G_int, i, j));
            slong n_comp = 0;
            for (slong r = 0; r < n_vr; r++) {
                int64_t *dst = U64 + n_comp * s;
                for (slong i = 0; i < s; i++)
                    dst[i] = (int64_t)fmpz_get_si(fmpz_mat_entry(nv->vr, r, i));
                fmpz_t hi_z, lo_z;
                fmpz_init(hi_z); fmpz_init(lo_z);
                fmpz_tdiv_q_2exp(hi_z, qu_vec + r, 60);
                fmpz_tdiv_r_2exp(lo_z, qu_vec + r, 60);
                __int128 q128 = (((__int128)fmpz_get_si(hi_z)) << 60) + (__int128)fmpz_get_si(lo_z);
                qu4_128[n_comp] = q128 * 4;
                fmpz_clear(hi_z); fmpz_clear(lo_z);

                int paired = 0;
                if (r + 1 < n_vr) {
                    paired = 1;
                    for (slong i = 0; i < s; i++) {
                        if (dst[i] + (int64_t)fmpz_get_si(fmpz_mat_entry(nv->vr, r + 1, i)) != 0) {
                            paired = 0;
                            break;
                        }
                    }
                }
                is_pair[n_comp] = (uint8_t)paired;
                n_comp++;
                if (paired) r++;
            }

            #pragma omp parallel if (!omp_in_parallel() && n_cosets >= 64)
            {
                int64_t va64[THETA_MAX_RANK];
                __int128 ya128[THETA_MAX_RANK];
                fmpz_t hi_z, lo_z;
                fmpz_init(hi_z); fmpz_init(lo_z);

                #pragma omp for schedule(static)
                for (slong a = 0; a < n_cosets; a++) {
                    for (slong i = 0; i < s; i++)
                        va64[i] = (int64_t)fmpz_get_si(fmpz_mat_entry(nv->v0_0_doubled, a, i));
                    for (slong i = 0; i < s; i++) {
                        __int128 acc = 0;
                        const int64_t *Gi = G64 + i * s;
                        for (slong j = 0; j < s; j++)
                            acc += (__int128)Gi[j] * (__int128)va64[j];
                        ya128[i] = acc * 4; /* 4 * (G v_a)_i (avoid signed left-shift UB!) */
                    }

                    int has_a0 = 0;
                    __int128 best_a0 = 0;
                    for (slong r = 0; r < n_comp; r++) {
                        const int64_t *ur = U64 + r * s;
                        __int128 dot = 0;
                        int eq_neg = 1;
                        int eq_pos = 1;
                        for (slong i = 0; i < s; i++) {
                            if (va64[i] + ur[i] != 0) eq_neg = 0;
                            if (va64[i] != ur[i]) eq_pos = 0;
                            dot += ya128[i] * (__int128)ur[i];
                        }
                        if (!eq_neg) {
                            __int128 qv = qu4_128[r] + dot;
                            if (!has_a0 || qv < best_a0) {
                                best_a0 = qv;
                                has_a0 = 1;
                            }
                        }
                        if (is_pair[r] && !eq_pos) {
                            __int128 qv = qu4_128[r] - dot;
                            if (!has_a0 || qv < best_a0) {
                                best_a0 = qv;
                                has_a0 = 1;
                            }
                        }
                    }
                    has_a0_arr[a] = has_a0;
                    if (has_a0) {
                        int neg = (best_a0 < 0);
                        unsigned __int128 mag = neg ? (unsigned __int128)(-best_a0) : (unsigned __int128)best_a0;
                        uint64_t hi_u = (uint64_t)(mag >> 64);
                        uint64_t lo_u = (uint64_t)(mag & (~(uint64_t)0));
                        fmpz_set_ui(hi_z, hi_u);
                        fmpz_mul_2exp(hi_z, hi_z, 64);
                        fmpz_set_ui(lo_z, lo_u);
                        fmpz_add(best_a0_arr + a, hi_z, lo_z);
                        if (neg) fmpz_neg(best_a0_arr + a, best_a0_arr + a);
                    }
                }

                fmpz_clear(hi_z); fmpz_clear(lo_z);
            }
        }
        free(G64); free(U64); free(qu4_128); free(is_pair);
    }
    if (!i128_alloc_ok) {
        #pragma omp parallel if (!omp_in_parallel() && n_cosets >= 64)
        {
            fmpz *ya = _fmpz_vec_init(s);
            fmpz_t q_val, dot_z, best_a0_int, t_loc;
            fmpz_init(q_val); fmpz_init(dot_z); fmpz_init(best_a0_int); fmpz_init(t_loc);

            #pragma omp for schedule(static)
            for (slong a = 0; a < n_cosets; a++) {
                for (slong i = 0; i < s; i++) {
                    fmpz_zero(ya + i);
                    for (slong j = 0; j < s; j++) {
                        const fmpz *vj = fmpz_mat_entry(nv->v0_0_doubled, a, j);
                        if (!fmpz_is_zero(vj))
                            fmpz_addmul(ya + i, fmpz_mat_entry(G_int, i, j), vj);
                    }
                    fmpz_mul_2exp(ya + i, ya + i, 2);
                }

                int has_a0 = 0;
                for (slong r = 0; r < n_vr; r++) {
                    int is_antipodal = 1;
                    fmpz_zero(dot_z);
                    for (slong i = 0; i < s; i++) {
                        const fmpz *ui = fmpz_mat_entry(nv->vr, r, i);
                        fmpz_add(t_loc, fmpz_mat_entry(nv->v0_0_doubled, a, i), ui);
                        if (!fmpz_is_zero(t_loc)) is_antipodal = 0;
                        if (!fmpz_is_zero(ui))
                            fmpz_addmul(dot_z, ya + i, ui);
                    }
                    if (is_antipodal) continue;
                    fmpz_mul_2exp(q_val, qu_vec + r, 2);
                    fmpz_add(q_val, q_val, dot_z);
                    if (!has_a0 || fmpz_cmp(q_val, best_a0_int) < 0) {
                        fmpz_set(best_a0_int, q_val);
                        has_a0 = 1;
                    }
                }
                has_a0_arr[a] = has_a0;
                if (has_a0) fmpz_set(best_a0_arr + a, best_a0_int);
            }

            fmpz_clear(q_val); fmpz_clear(dot_z); fmpz_clear(best_a0_int); fmpz_clear(t_loc);
            _fmpz_vec_clear(ya, s);
        }
    }

    int has_g0 = 0;
    fmpz_t best_g0_int;
    fmpz_init(best_g0_int);
    for (slong a = 0; a < n_cosets; a++) {
        if (has_a0_arr[a]) {
            fmpq_set_fmpz_frac(nv->gap_0_per_coset + a, best_a0_arr + a, den4);
            if (!has_g0 || fmpz_cmp(best_a0_arr + a, best_g0_int) < 0) {
                fmpz_set(best_g0_int, best_a0_arr + a);
                has_g0 = 1;
            }
        } else {
            fmpq_zero(nv->gap_0_per_coset + a);
        }
    }
    if (has_g0)
        fmpq_set_fmpz_frac(nv->gap_0, best_g0_int, den4);
    else
        fmpq_zero(nv->gap_0);
    fmpz_clear(best_g0_int);
    _fmpz_vec_clear(best_a0_arr, n_cosets);
    free(has_a0_arr);

    if (t_k == NULL) {
        fmpq_set(nv->gap_z, nv->gap_0);
        for (slong a = 0; a < n_cosets; a++)
            fmpq_set(nv->gap_z_per_coset + a, nv->gap_0_per_coset + a);
    } else {
        /* Shifted gap scan using exact bilinear identity:
         *   (b_a + D_t*u_r)^T G (b_a + D_t*u_r) - b_a^T G b_a = D_t^2*(u_r^T G u_r) + 2*D_t*(G b_a)^T u_r */
        fmpz_t D_t, dz_den, D_t_sq, mult_z;
        fmpz_init(D_t); fmpz_init(dz_den); fmpz_init(D_t_sq); fmpz_init(mult_z);
        fmpz_set_si(D_t, 2);
        for (slong i = 0; i < s; i++)
            fmpz_lcm(D_t, D_t, fmpq_denref(t_k + i));

        fmpz *t_scaled = _fmpz_vec_init(s);
        fmpz *half_D = _fmpz_vec_init(1);
        fmpz_divexact_si(half_D, D_t, 2);
        for (slong i = 0; i < s; i++) {
            fmpz_divexact(mult_z, D_t, fmpq_denref(t_k + i));
            fmpz_mul(t_scaled + i, fmpq_numref(t_k + i), mult_z);
        }
        fmpz_mul(D_t_sq, D_t, D_t);
        fmpz_mul(dz_den, D_t_sq, den_lcm);

        fmpz *qu_dt2 = _fmpz_vec_init(n_vr);
        for (slong r = 0; r < n_vr; r++)
            fmpz_mul(qu_dt2 + r, qu_vec + r, D_t_sq);

        fmpz *best_az_arr = _fmpz_vec_init(n_cosets);
        int  *has_az_arr  = (int *)calloc((size_t)n_cosets, sizeof(int));
        if (!has_az_arr) {
            _fmpz_vec_clear(best_az_arr, n_cosets);
            _fmpz_vec_clear(qu_dt2, n_vr);
            _fmpz_vec_clear(t_scaled, s);
            _fmpz_vec_clear(half_D, 1);
            fmpz_clear(D_t); fmpz_clear(dz_den); fmpz_clear(D_t_sq); fmpz_clear(mult_z);
            _fmpz_vec_clear(qu_vec, n_vr);
            fmpz_mat_clear(G_int);
            fmpz_clear(den_lcm); fmpz_clear(den4); fmpz_clear(tmp_z);
            return -5;
        }

        #pragma omp parallel if (!omp_in_parallel() && n_cosets >= 64)
        {
            fmpz *ba = _fmpz_vec_init(s);
            fmpz *ya = _fmpz_vec_init(s);
            fmpz_t q_val, dot_z, best_az_int, two_Dt;
            fmpz_init(q_val); fmpz_init(dot_z); fmpz_init(best_az_int); fmpz_init(two_Dt);
            fmpz_mul_2exp(two_Dt, D_t, 1);

            #pragma omp for schedule(static)
            for (slong a = 0; a < n_cosets; a++) {
                for (slong i = 0; i < s; i++) {
                    fmpz_mul(ba + i, fmpz_mat_entry(nv->v0_z_doubled, a, i), half_D);
                    fmpz_sub(ba + i, ba + i, t_scaled + i);
                }
                for (slong i = 0; i < s; i++) {
                    fmpz_zero(ya + i);
                    for (slong j = 0; j < s; j++) {
                        if (!fmpz_is_zero(ba + j))
                            fmpz_addmul(ya + i, fmpz_mat_entry(G_int, i, j), ba + j);
                    }
                    fmpz_mul(ya + i, ya + i, two_Dt);
                }

                int has_az = 0;
                for (slong r = 0; r < n_vr; r++) {
                    fmpz_zero(dot_z);
                    for (slong i = 0; i < s; i++) {
                        const fmpz *ui = fmpz_mat_entry(nv->vr, r, i);
                        if (!fmpz_is_zero(ui))
                            fmpz_addmul(dot_z, ya + i, ui);
                    }
                    fmpz_add(q_val, qu_dt2 + r, dot_z);
                    if (!has_az || fmpz_cmp(q_val, best_az_int) < 0) {
                        fmpz_set(best_az_int, q_val);
                        has_az = 1;
                    }
                }
                has_az_arr[a] = has_az;
                if (has_az) fmpz_set(best_az_arr + a, best_az_int);
            }

            fmpz_clear(q_val); fmpz_clear(dot_z); fmpz_clear(best_az_int); fmpz_clear(two_Dt);
            _fmpz_vec_clear(ba, s); _fmpz_vec_clear(ya, s);
        }

        int has_gz = 0;
        fmpz_t best_gz_int;
        fmpz_init(best_gz_int);
        for (slong a = 0; a < n_cosets; a++) {
            if (has_az_arr[a]) {
                fmpq_set_fmpz_frac(nv->gap_z_per_coset + a, best_az_arr + a, dz_den);
                if (!has_gz || fmpz_cmp(best_az_arr + a, best_gz_int) < 0) {
                    fmpz_set(best_gz_int, best_az_arr + a);
                    has_gz = 1;
                }
            } else {
                fmpq_zero(nv->gap_z_per_coset + a);
            }
        }
        if (has_gz)
            fmpq_set_fmpz_frac(nv->gap_z, best_gz_int, dz_den);
        else
            fmpq_zero(nv->gap_z);

        fmpz_clear(best_gz_int);
        _fmpz_vec_clear(best_az_arr, n_cosets);
        free(has_az_arr);
        _fmpz_vec_clear(qu_dt2, n_vr);
        _fmpz_vec_clear(t_scaled, s);
        _fmpz_vec_clear(half_D, 1);
        fmpz_clear(D_t); fmpz_clear(dz_den); fmpz_clear(D_t_sq); fmpz_clear(mult_z);
    }

    _fmpz_vec_clear(qu_vec, n_vr);
    fmpz_mat_clear(G_int);
    fmpz_clear(den_lcm); fmpz_clear(den4); fmpz_clear(tmp_z);
    return 0;
}

/* ============================================================================
 * Algorithm A.1 / Theorem 4.2(2) Kannan Rank-(s+1) Zero-Slice Bijection Check
 * ============================================================================ */

int theta_verify_kannan_bijection(const fmpq_mat_t Y, const fmpq *t)
{
    if (t == NULL) return -1;
    const slong s = fmpq_mat_nrows(Y);
    if (s < 1 || s >= THETA_MAX_RANK || !certify_fmpq_mat_symm_spd(Y))
        return -1;
    for (slong i = 0; i < s; i++) {
        if (fmpz_sgn(fmpq_denref(t + i)) <= 0) return -1;
    }
    const slong n_cosets = WORD(1) << s;
    const slong n_kan = WORD(1) << (s + 1);

    /* Direct rank-s solution */
    theta_node_voronoi_t nv;
    theta_node_voronoi_init(&nv, s);
    if (theta_node_voronoi_compute(&nv, Y, t) != 0) {
        theta_node_voronoi_clear(&nv);
        return -1;
    }

    /* Compute integer M_K = ceil(sqrt(1/4 * tr(Y) + 1)) */
    fmpq_t tr_q, m2_bound_q, tmp_q;
    fmpq_init(tr_q); fmpq_init(m2_bound_q); fmpq_init(tmp_q);
    fmpq_zero(tr_q);
    for (slong i = 0; i < s; i++)
        fmpq_add(tr_q, tr_q, fmpq_mat_entry(Y, i, i));
    fmpq_div_2exp(m2_bound_q, tr_q, 2);
    fmpq_add_si(m2_bound_q, m2_bound_q, 1);

    fmpz_t m2_ceil, M_K, M_K_sq;
    fmpz_init(m2_ceil); fmpz_init(M_K); fmpz_init(M_K_sq);
    fmpz_cdiv_q(m2_ceil, fmpq_numref(m2_bound_q), fmpq_denref(m2_bound_q));
    fmpz_sqrt(M_K, m2_ceil);
    fmpz_mul(M_K_sq, M_K, M_K);
    if (fmpz_cmp(M_K_sq, m2_ceil) < 0) {
        fmpz_add_si(M_K, M_K, 1);
        fmpz_mul(M_K_sq, M_K, M_K);
    }

    /* Build exact rank-(s+1) Kannan Gram matrix G_tilde:
     *   [[Y, -2 Y t], [-2 t^T Y, 4 t^T Y t + M_K^2]] */
    fmpq_mat_t G_tilde;
    fmpq_mat_init(G_tilde, s + 1, s + 1);
    for (slong i = 0; i < s; i++) {
        for (slong j = 0; j < s; j++)
            fmpq_set(fmpq_mat_entry(G_tilde, i, j), fmpq_mat_entry(Y, i, j));
        fmpq_zero(fmpq_mat_entry(G_tilde, i, s));
        for (slong j = 0; j < s; j++) {
            fmpq_mul(tmp_q, fmpq_mat_entry(Y, i, j), t + j);
            fmpq_add(fmpq_mat_entry(G_tilde, i, s), fmpq_mat_entry(G_tilde, i, s), tmp_q);
        }
        fmpq_mul_2exp(fmpq_mat_entry(G_tilde, i, s), fmpq_mat_entry(G_tilde, i, s), 1);
        fmpq_neg(fmpq_mat_entry(G_tilde, i, s), fmpq_mat_entry(G_tilde, i, s));
        fmpq_set(fmpq_mat_entry(G_tilde, s, i), fmpq_mat_entry(G_tilde, i, s));
    }
    quad_form_fmpq_vec(tmp_q, Y, t, s, tr_q);
    fmpq_mul_2exp(tmp_q, tmp_q, 2);
    fmpq_add_fmpz(fmpq_mat_entry(G_tilde, s, s), tmp_q, M_K_sq);

    /* Solve exact VR(G_tilde) and coset minimizers */
    fmpz_mat_t vr_kan, v0_kan;
    fmpq *d0_kan = _fmpq_vec_init(n_kan);
    slong n_vr_kan = 0;
    fmpz_mat_init(vr_kan, 0, s + 1);
    fmpz_mat_init(v0_kan, n_kan, s + 1);

    int rc = solve_voronoi_and_mins_core(vr_kan, &n_vr_kan, v0_kan, d0_kan, NULL, NULL, G_tilde, NULL);
    int ok = (rc == 0);

    /* 1. Check VR(Y) == {v : (v, 0) in VR(G_tilde)} */
    if (ok) {
        slong m0_count = 0;
        fmpz *row_v = _fmpz_vec_init(s);
        for (slong i = 0; i < n_vr_kan; i++) {
            if (fmpz_is_zero(fmpz_mat_entry(vr_kan, i, s))) {
                m0_count++;
                for (slong j = 0; j < s; j++)
                    fmpz_set(row_v + j, fmpz_mat_entry(vr_kan, i, j));
                int found = 0;
                for (slong k = 0; k < nv.n_vr; k++) {
                    int eq = 1;
                    for (slong j = 0; j < s; j++) {
                        if (!fmpz_equal(row_v + j, fmpz_mat_entry(nv.vr, k, j))) {
                            eq = 0;
                            break;
                        }
                    }
                    if (eq) { found = 1; break; }
                }
                if (!found) ok = 0;
            }
        }
        if (m0_count != nv.n_vr) ok = 0;
        _fmpz_vec_clear(row_v, s);
    }

    /* 2. Check coset distances:
     *    even coset (a, 0): 4*d0_kan[a] == 4*d0[a]  (i.e. d0_kan[a] == d0[a])
     *    odd  coset (a, 1): 4*d0_kan[a | (1<<s)] == 4*dz[a] + M_K^2
     */
    if (ok) {
        fmpq_t lhs, rhs;
        fmpq_init(lhs); fmpq_init(rhs);
        for (slong a = 0; a < n_cosets; a++) {
            if (!fmpq_equal(d0_kan + a, nv.d0 + a)) {
                ok = 0;
                break;
            }
            fmpq_mul_2exp(lhs, d0_kan + (a | (WORD(1) << s)), 2);
            fmpq_mul_2exp(rhs, nv.dz + a, 2);
            fmpq_add_fmpz(rhs, rhs, M_K_sq);
            if (!fmpq_equal(lhs, rhs)) {
                ok = 0;
                break;
            }
        }
        fmpq_clear(lhs); fmpq_clear(rhs);
    }

    _fmpq_vec_clear(d0_kan, n_kan);
    fmpz_mat_clear(vr_kan);
    fmpz_mat_clear(v0_kan);
    fmpq_mat_clear(G_tilde);
    fmpq_clear(tr_q); fmpq_clear(m2_bound_q); fmpq_clear(tmp_q);
    fmpz_clear(m2_ceil); fmpz_clear(M_K); fmpz_clear(M_K_sq);
    theta_node_voronoi_clear(&nv);
    return ok ? 0 : -100;
}

static uint64_t hash_fmpz_row(const fmpz_mat_t M, slong row, slong s, int negate)
{
    uint64_t h = 14695981039346656037ULL;
    fmpz_t tmp;
    fmpz_init(tmp);
    for (slong i = 0; i < s; i++) {
        const fmpz *e = fmpz_mat_entry(M, row, i);
        if (negate) {
            fmpz_neg(tmp, e);
            e = tmp;
        }
        uint64_t v = (uint64_t)fmpz_get_ui(e);
        uint64_t sg = (uint64_t)(fmpz_sgn(e) + 2);
        uint64_t nb = (uint64_t)fmpz_bits(e);
        h ^= v + 0x9e3779b97f4a7c15ULL + (sg << 6) + (nb << 2);
        h *= 1099511628211ULL;
    }
    fmpz_clear(tmp);
    return h;
}

static int fmpz_rows_equal(const fmpz_mat_t A, slong ra, const fmpz_mat_t B, slong rb, slong s, int neg_b)
{
    if (!neg_b) {
        for (slong i = 0; i < s; i++) {
            if (!fmpz_equal(fmpz_mat_entry(A, ra, i), fmpz_mat_entry(B, rb, i)))
                return 0;
        }
        return 1;
    }
    fmpz_t sum;
    fmpz_init(sum);
    int eq = 1;
    for (slong i = 0; i < s; i++) {
        fmpz_add(sum, fmpz_mat_entry(A, ra, i), fmpz_mat_entry(B, rb, i));
        if (!fmpz_is_zero(sum)) { eq = 0; break; }
    }
    fmpz_clear(sum);
    return eq;
}

/* Independent exact Voronoi-cell minimality and gap certificate verification */
static int verify_node_voronoi_cert_impl(
    const theta_node_voronoi_t *nv,
    const fmpq_mat_t Y_k,
    const fmpq *t_k,
    int verify_vr_completeness)
{
    if (nv == NULL || nv->s < 1 || nv->s > THETA_MAX_RANK || !certify_fmpq_mat_symm_spd(Y_k))
        return -1;
    const slong s = nv->s;
    const slong n_cosets = nv->n_cosets;
    const int is_shifted = (t_k != NULL);

    if (n_cosets != (WORD(1) << s) || fmpq_mat_nrows(Y_k) != s || nv->n_vr < 2 * s)
        return -2;
    if (fmpz_mat_nrows(nv->vr) != nv->n_vr || fmpz_mat_ncols(nv->vr) != s ||
        fmpz_mat_nrows(nv->v0_0_doubled) != n_cosets || fmpz_mat_ncols(nv->v0_0_doubled) != s ||
        nv->d0 == NULL || nv->gap_0_per_coset == NULL)
        return -2;
    if (is_shifted) {
        if (fmpz_mat_nrows(nv->v0_z_doubled) != n_cosets || fmpz_mat_ncols(nv->v0_z_doubled) != s ||
            nv->dz == NULL || nv->gap_z_per_coset == NULL)
            return -2;
        for (slong i = 0; i < s; i++) {
            if (fmpz_sgn(fmpq_denref(t_k + i)) <= 0) return -2;
        }
    }

    /* Hash table over nv->vr for O(1) duplicate, central-symmetry, and VR completeness checks */
    size_t hcap = 16;
    while (hcap < (size_t)nv->n_vr * 4) hcap <<= 1;
    slong *htab = (slong *)malloc(hcap * sizeof(slong));
    if (!htab) return -5;
    for (size_t i = 0; i < hcap; i++) htab[i] = -1;

    fmpq *vr_norm = _fmpq_vec_init(nv->n_vr);
    fmpq *u_q = _fmpq_vec_init(s);
    fmpq *v_q = _fmpq_vec_init(s);
    fmpq *Yu  = _fmpq_vec_init(s);
    fmpq_t q_tmp, q_val, ip2, diff_q, min_gap_0, min_gap_z, dmax_0, dmax_z;
    fmpq_init(q_tmp); fmpq_init(q_val); fmpq_init(ip2); fmpq_init(diff_q);
    fmpq_init(min_gap_0); fmpq_init(min_gap_z);
    fmpq_init(dmax_0); fmpq_init(dmax_z);
    fmpq_zero(dmax_0); fmpq_zero(dmax_z);

    int ok = 1;

    /* 1. Precompute exact u^T Y_k u for all u in VR(Y_k); reject zero, all-even, or duplicate rows */
    for (slong r = 0; r < nv->n_vr && ok; r++) {
        int nonzero = 0;
        int odd_parity = 0;
        for (slong i = 0; i < s; i++) {
            const fmpz *ui = fmpz_mat_entry(nv->vr, r, i);
            if (!fmpz_is_zero(ui)) nonzero = 1;
            if (fmpz_is_odd(ui)) odd_parity = 1;
            fmpq_set_fmpz(u_q + i, ui);
        }
        if (!nonzero || !odd_parity) { ok = 0; break; }
        quad_form_fmpq_vec(vr_norm + r, Y_k, u_q, s, q_tmp);
        if (fmpq_sgn(vr_norm + r) <= 0) { ok = 0; break; }

        size_t slot = (size_t)(hash_fmpz_row(nv->vr, r, s, 0) & (hcap - 1));
        while (htab[slot] != -1) {
            if (fmpz_rows_equal(nv->vr, htab[slot], nv->vr, r, s, 0)) {
                ok = 0; /* Duplicate vector in VR */
                break;
            }
            slot = (slot + 1) & (hcap - 1);
        }
        if (ok) htab[slot] = r;
    }

    /* 1b. Verify central symmetry (-u in VR), exact integer HNF Z-spanning
     *     (rejects proper sublattices such as 3Z x Z), and optional independent
     *     MV13 VR(Y_k) completeness check (VR(Y_k) subseteq nv->vr). */
    for (slong r = 0; r < nv->n_vr && ok; r++) {
        size_t slot = (size_t)(hash_fmpz_row(nv->vr, r, s, 1) & (hcap - 1));
        int found_neg = 0;
        while (htab[slot] != -1) {
            if (fmpz_rows_equal(nv->vr, htab[slot], nv->vr, r, s, 1)) {
                found_neg = 1;
                break;
            }
            slot = (slot + 1) & (hcap - 1);
        }
        if (!found_neg) { ok = 0; break; }
    }
    if (ok) {
        fmpz_mat_t hnf;
        fmpz_mat_init(hnf, nv->n_vr, s);
        fmpz_mat_hnf(hnf, nv->vr);
        for (slong i = 0; i < s; i++) {
            if (!fmpz_is_one(fmpz_mat_entry(hnf, i, i))) {
                ok = 0;
                break;
            }
        }
        fmpz_mat_clear(hnf);
    }

    int vr_complete_err = 0;
    if (ok && verify_vr_completeness) {
        if (s > 8) {
            vr_complete_err = -4;
            ok = 0;
        } else {
            fmpz_mat_t vr_true, v0_true;
            fmpq *d0_true = _fmpq_vec_init(n_cosets);
            fmpz_mat_init(vr_true, 0, 0);
            fmpz_mat_init(v0_true, n_cosets, s);
            slong n_vr_true = 0;
            if (theta_mv13_solve_voronoi_and_mins(vr_true, &n_vr_true, v0_true, d0_true,
                                                  NULL, NULL, Y_k, NULL) != 0) {
                vr_complete_err = -4;
                ok = 0;
            } else {
                for (slong r = 0; r < n_vr_true && ok; r++) {
                    size_t slot = (size_t)(hash_fmpz_row(vr_true, r, s, 0) & (hcap - 1));
                    int found = 0;
                    while (htab[slot] != -1) {
                        if (fmpz_rows_equal(nv->vr, htab[slot], vr_true, r, s, 0)) {
                            found = 1;
                            break;
                        }
                        slot = (slot + 1) & (hcap - 1);
                    }
                    if (!found) ok = 0;
                }
            }
            fmpz_mat_clear(vr_true);
            fmpz_mat_clear(v0_true);
            _fmpq_vec_clear(d0_true, n_cosets);
        }
    }

    /* 2. Verify every coset minimizer's exact parity, quadratic value, Voronoi inequality, and VR gap */
    for (slong a = 0; a < n_cosets && ok; a++) {
        /* Unshifted v = v0_0_doubled[a] / 2 */
        for (slong i = 0; i < s; i++) {
            const fmpz *vi = fmpz_mat_entry(nv->v0_0_doubled, a, i);
            if ((fmpz_is_odd(vi) ? 1 : 0) != ((a >> i) & 1)) { ok = 0; break; }
            if (a == 0 && !fmpz_is_zero(vi)) { ok = 0; break; }
            fmpq_set_fmpz(v_q + i, vi);
            fmpq_div_2exp(v_q + i, v_q + i, 1);
        }
        if (!ok) break;
        quad_form_fmpq_vec(q_val, Y_k, v_q, s, q_tmp);
        if (!fmpq_equal(q_val, nv->d0 + a)) { ok = 0; break; }
        if (fmpq_cmp(q_val, dmax_0) > 0) fmpq_set(dmax_0, q_val);

        /* Compute Y_k * v_q */
        for (slong i = 0; i < s; i++) {
            fmpq_zero(Yu + i);
            for (slong j = 0; j < s; j++) {
                fmpq_mul(q_tmp, fmpq_mat_entry(Y_k, i, j), v_q + j);
                fmpq_add(Yu + i, Yu + i, q_tmp);
            }
        }

        int have_gap = 0;
        fmpq_t best_g;
        fmpq_init(best_g);
        for (slong r = 0; r < nv->n_vr && ok; r++) {
            /* Check if v + u == -v (exact antipodal twin for a != 0): v0_doubled + 2*u == -v0_doubled
             * i.e., v0_doubled + u == 0 */
            int is_antipodal = (a != 0) && fmpz_rows_equal(nv->v0_0_doubled, a, nv->vr, r, s, 1);
            /* excess(v + u) = u^T Y u + 2 v^T Y u */
            fmpq_zero(ip2);
            for (slong i = 0; i < s; i++) {
                fmpq_mul_fmpz(q_tmp, Yu + i, fmpz_mat_entry(nv->vr, r, i));
                fmpq_add(ip2, ip2, q_tmp);
            }
            fmpq_mul_2exp(ip2, ip2, 1);
            fmpq_add(diff_q, vr_norm + r, ip2);
            /* Voronoi minimality: excess >= 0 for ALL u in VR(Y_k) */
            if (fmpq_sgn(diff_q) < 0) { ok = 0; break; }
            if (!is_antipodal) {
                if (!have_gap || fmpq_cmp(diff_q, best_g) < 0) {
                    fmpq_set(best_g, diff_q);
                    have_gap = 1;
                }
            }
        }
        /* Voronoi completeness: if a != 0 has strict gap > 0 (unique shortest pair +-v),
         * then v0_0_doubled[a] MUST be present in VR(Y_k)! */
        if (ok && a != 0 && have_gap && fmpq_sgn(best_g) > 0) {
            size_t slot = (size_t)(hash_fmpz_row(nv->v0_0_doubled, a, s, 0) & (hcap - 1));
            int in_vr = 0;
            while (htab[slot] != -1) {
                if (fmpz_rows_equal(nv->vr, htab[slot], nv->v0_0_doubled, a, s, 0)) {
                    in_vr = 1;
                    break;
                }
                slot = (slot + 1) & (hcap - 1);
            }
            if (!in_vr) ok = 0;
        }
        if (ok && (!have_gap || !fmpq_equal(best_g, nv->gap_0_per_coset + a)))
            ok = 0;
        if (ok && (a == 0 || fmpq_cmp(best_g, min_gap_0) < 0))
            fmpq_set(min_gap_0, best_g);
        fmpq_clear(best_g);

        /* Shifted v = v0_z_doubled[a] / 2 - t_k */
        if (ok && is_shifted) {
            for (slong i = 0; i < s; i++) {
                const fmpz *vi = fmpz_mat_entry(nv->v0_z_doubled, a, i);
                if ((fmpz_is_odd(vi) ? 1 : 0) != ((a >> i) & 1)) { ok = 0; break; }
                fmpq_set_fmpz(v_q + i, vi);
                fmpq_div_2exp(v_q + i, v_q + i, 1);
                fmpq_sub(v_q + i, v_q + i, t_k + i);
            }
            if (!ok) break;
            quad_form_fmpq_vec(q_val, Y_k, v_q, s, q_tmp);
            if (!fmpq_equal(q_val, nv->dz + a)) { ok = 0; break; }
            if (fmpq_cmp(q_val, dmax_z) > 0) fmpq_set(dmax_z, q_val);

            for (slong i = 0; i < s; i++) {
                fmpq_zero(Yu + i);
                for (slong j = 0; j < s; j++) {
                    fmpq_mul(q_tmp, fmpq_mat_entry(Y_k, i, j), v_q + j);
                    fmpq_add(Yu + i, Yu + i, q_tmp);
                }
            }

            have_gap = 0;
            fmpq_init(best_g);
            for (slong r = 0; r < nv->n_vr && ok; r++) {
                fmpq_zero(ip2);
                for (slong i = 0; i < s; i++) {
                    fmpq_mul_fmpz(q_tmp, Yu + i, fmpz_mat_entry(nv->vr, r, i));
                    fmpq_add(ip2, ip2, q_tmp);
                }
                fmpq_mul_2exp(ip2, ip2, 1);
                fmpq_add(diff_q, vr_norm + r, ip2);
                if (fmpq_sgn(diff_q) < 0) { ok = 0; break; }
                if (!have_gap || fmpq_cmp(diff_q, best_g) < 0) {
                    fmpq_set(best_g, diff_q);
                    have_gap = 1;
                }
            }
            if (ok && (!have_gap || !fmpq_equal(best_g, nv->gap_z_per_coset + a)))
                ok = 0;
            if (ok && (a == 0 || fmpq_cmp(best_g, min_gap_z) < 0))
                fmpq_set(min_gap_z, best_g);
            fmpq_clear(best_g);
        }
    }

    if (ok) {
        if (!fmpq_equal(min_gap_0, nv->gap_0) || !fmpq_equal(dmax_0, nv->d_max_0))
            ok = 0;
        if (is_shifted) {
            if (!fmpq_equal(min_gap_z, nv->gap_z) || !fmpq_equal(dmax_z, nv->d_max_z))
                ok = 0;
        } else {
            if (!fmpq_equal(nv->gap_z, nv->gap_0) || !fmpq_equal(nv->d_max_z, nv->d_max_0))
                ok = 0;
        }
    }

    free(htab);
    fmpq_clear(q_tmp); fmpq_clear(q_val); fmpq_clear(ip2); fmpq_clear(diff_q);
    fmpq_clear(min_gap_0); fmpq_clear(min_gap_z);
    fmpq_clear(dmax_0); fmpq_clear(dmax_z);
    _fmpq_vec_clear(vr_norm, nv->n_vr);
    _fmpq_vec_clear(u_q, s);
    _fmpq_vec_clear(v_q, s);
    _fmpq_vec_clear(Yu, s);
    if (ok) return 0;
    return vr_complete_err ? vr_complete_err : -3;
}

int theta_verify_node_voronoi_cert(
    const theta_node_voronoi_t *nv,
    const fmpq_mat_t Y_k,
    const fmpq *t_k)
{
    return verify_node_voronoi_cert_impl(nv, Y_k, t_k, 1);
}

int theta_verify_node_voronoi_cert_given_vr(
    const theta_node_voronoi_t *nv,
    const fmpq_mat_t Y_k,
    const fmpq *t_k)
{
    return verify_node_voronoi_cert_impl(nv, Y_k, t_k, 0);
}
