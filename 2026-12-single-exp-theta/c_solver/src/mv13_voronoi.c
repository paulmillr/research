#include "theta_solver.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <flint/fmpq_mat.h>
#include <flint/fmpq_vec.h>
#include <flint/fmpz_lll.h>
#include <flint/fmpz_vec.h>

#ifdef _OPENMP
#include <omp.h>
#endif

/* ============================================================================
 * Exact Integer Gram-Matrix MV13 ComputeVoronoi & Voronoi-Cell CVPP Slicer
 * (Micciancio-Voulgaris 2013, SIAM J. Comput. — provable O(2^{2s}) Stage 0)
 * ============================================================================ */

/* Clear denominators of symmetric rational matrix Y -> (G_int, den_lcm) with Y = G_int / den_lcm */
static void mv13_mat_to_exact_int(fmpz_mat_t G_int, fmpz_t den_lcm, const fmpq_mat_t Y)
{
    const slong s = fmpq_mat_nrows(Y);
    fmpz_one(den_lcm);
    for (slong i = 0; i < s; i++)
        for (slong j = i; j < s; j++)
            fmpz_lcm(den_lcm, den_lcm, fmpq_denref(fmpq_mat_entry(Y, i, j)));

    fmpz_t mult;
    fmpz_init(mult);
    for (slong i = 0; i < s; i++) {
        for (slong j = i; j < s; j++) {
            const fmpq *e = fmpq_mat_entry(Y, i, j);
            fmpz_divexact(mult, den_lcm, fmpq_denref(e));
            fmpz_mul(fmpz_mat_entry(G_int, i, j), fmpq_numref(e), mult);
            if (j != i)
                fmpz_set(fmpz_mat_entry(G_int, j, i), fmpz_mat_entry(G_int, i, j));
        }
    }
    fmpz_clear(mult);
}

/* Exact Gram squared norm ||x||_G^2 = x^T G x */
static void mv13_norm_sq(fmpz_t out, const fmpz_mat_t G, const fmpz *x, slong k)
{
    fmpz_zero(out);
    fmpz_t t;
    fmpz_init(t);
    for (slong i = 0; i < k; i++) {
        if (fmpz_is_zero(x + i)) continue;
        fmpz_mul(t, x + i, x + i);
        fmpz_addmul(out, t, fmpz_mat_entry(G, i, i));
        for (slong j = i + 1; j < k; j++) {
            if (fmpz_is_zero(x + j)) continue;
            fmpz_mul(t, x + i, x + j);
            fmpz_mul_2exp(t, t, 1);
            fmpz_addmul(out, t, fmpz_mat_entry(G, i, j));
        }
    }
    fmpz_clear(t);
}

/* Voronoi vector table for a rank-k lattice with Gram matrix G_k:
 * Stores ONLY half-pairs (+v) since VR(L) is centrally symmetric (+v, -v).
 * For each i in 0..n_pairs-1:
 *   v[i * k .. (i+1)*k - 1]  : integer vector v in Z^k
 *   Gv[i * k .. (i+1)*k - 1] : exact product G_k * v
 *   norm2[i]                 : exact squared norm v^T G_k v > 0.
 */
typedef struct {
    slong k;
    slong n_pairs;
    slong cap;
    fmpz *v;
    fmpz *Gv;
    fmpz *norm2;
} mv13_vset_t;

static void mv13_vset_init(mv13_vset_t *vs, slong k, slong cap)
{
    if (cap < 4) cap = 4;
    vs->k = k;
    vs->n_pairs = 0;
    vs->cap = cap;
    vs->v = _fmpz_vec_init(cap * k);
    vs->Gv = _fmpz_vec_init(cap * k);
    vs->norm2 = _fmpz_vec_init(cap);
}

static void mv13_vset_clear(mv13_vset_t *vs)
{
    if (vs->v) _fmpz_vec_clear(vs->v, vs->cap * vs->k);
    if (vs->Gv) _fmpz_vec_clear(vs->Gv, vs->cap * vs->k);
    if (vs->norm2) _fmpz_vec_clear(vs->norm2, vs->cap);
    memset(vs, 0, sizeof(*vs));
}

/* Canonical sign: first nonzero entry > 0 (so +v and -v map to the same canonical representative) */
static void mv13_canonicalize(fmpz *v, slong k)
{
    for (slong i = 0; i < k; i++) {
        int sg = fmpz_sgn(v + i);
        if (sg > 0) return;
        if (sg < 0) {
            for (slong j = i; j < k; j++)
                fmpz_neg(v + j, v + j);
            return;
        }
    }
}

static void mv13_vset_add(mv13_vset_t *vs, const fmpz *vec, const fmpz_mat_t G)
{
    const slong k = vs->k;
    if (vs->n_pairs >= vs->cap) {
        slong new_cap = vs->cap * 2;
        fmpz *nv = _fmpz_vec_init(new_cap * k);
        fmpz *nGv = _fmpz_vec_init(new_cap * k);
        fmpz *nn2 = _fmpz_vec_init(new_cap);
        for (slong i = 0; i < vs->n_pairs * k; i++) {
            fmpz_set(nv + i, vs->v + i);
            fmpz_set(nGv + i, vs->Gv + i);
        }
        for (slong i = 0; i < vs->n_pairs; i++)
            fmpz_set(nn2 + i, vs->norm2 + i);
        _fmpz_vec_clear(vs->v, vs->cap * k);
        _fmpz_vec_clear(vs->Gv, vs->cap * k);
        _fmpz_vec_clear(vs->norm2, vs->cap);
        vs->v = nv;
        vs->Gv = nGv;
        vs->norm2 = nn2;
        vs->cap = new_cap;
    }

    slong idx = vs->n_pairs;
    fmpz *dst_v = vs->v + idx * k;
    fmpz *dst_Gv = vs->Gv + idx * k;
    for (slong i = 0; i < k; i++) fmpz_set(dst_v + i, vec + i);
    mv13_canonicalize(dst_v, k);

    /* Deduplicate (rare, guards safety) */
    for (slong p = 0; p < idx; p++) {
        if (_fmpz_vec_equal(vs->v + p * k, dst_v, k))
            return;
    }

    /* Precompute G * v and v^T G v */
    fmpz_zero(vs->norm2 + idx);
    for (slong i = 0; i < k; i++) {
        fmpz_zero(dst_Gv + i);
        for (slong j = 0; j < k; j++) {
            if (!fmpz_is_zero(dst_v + j))
                fmpz_addmul(dst_Gv + i, fmpz_mat_entry(G, i, j), dst_v + j);
        }
        fmpz_addmul(vs->norm2 + idx, dst_v + i, dst_Gv + i);
    }
    vs->n_pairs++;
}

/* ============================================================================
 * Exact Voronoi-Cell CVPP Slicer (MV13 Algorithm 1)
 *
 * Given rational target t = t_num / D_t (D_t >= 1) and exact VR set `vs` of Z^k
 * under Gram matrix G: finds x_out in Z^k and residual r_out = t_num - D_t * x_out
 * minimizing ||r_out||_G^2 (i.e., r_out in D_t * V(Z^k)).
 *
 * Also checks strict uniqueness (excluding optional `excl_v` with ||excl_v|| matching r_out):
 *   If `unique_out != NULL`, sets *unique_out = 1 iff 2 * |<r_out, v>_G| < D_t * ||v||_G^2
 *   for every v in vs (ignoring v == +-excl_v if excl_v != NULL).
 * ============================================================================ */

static void mv13_cvpp_exact(
    fmpz *x_out,          /* length k: closest integer vector in Z^k */
    fmpz *r_out,          /* length k: exact residual t_num - D_t * x_out */
    int *unique_out,      /* optional: 1 iff strictly unique (modulo excl_v) */
    const fmpz *t_num,    /* length k */
    const fmpz_t D_t,     /* exact positive denominator >= 1 */
    const mv13_vset_t *vs,
    int exclude_antipodal_self) /* if 1 and D_t == 2, ignore v == +-r_out (for c_k = 0 cosets) */
{
    const slong k = vs->k;
    const slong n_p = vs->n_pairs;

    /* Warm start at nearest integer x_i = round(t_num[i] / D_t) */
    fmpz_t half_D, num_sh;
    fmpz_init(half_D); fmpz_init(num_sh);
    fmpz_fdiv_q_2exp(half_D, D_t, 1);
    for (slong i = 0; i < k; i++) {
        fmpz_add(num_sh, t_num + i, half_D);
        fmpz_fdiv_q(x_out + i, num_sh, D_t);
        fmpz_set(r_out + i, t_num + i);
        fmpz_submul(r_out + i, D_t, x_out + i);
    }
    fmpz_clear(half_D); fmpz_clear(num_sh);

    fmpz_t dot, abs_dot, rhs, two_abs, best_num, best_den, lhs_cmp, rhs_cmp, k_step, two_den;
    fmpz_init(dot); fmpz_init(abs_dot); fmpz_init(rhs); fmpz_init(two_abs);
    fmpz_init(best_num); fmpz_init(best_den); fmpz_init(lhs_cmp); fmpz_init(rhs_cmp);
    fmpz_init(k_step); fmpz_init(two_den);

    /* Exact steepest-descent Voronoi slicing until 2*|<r, v>| <= D_t * ||v||^2 for all v in VR */
    for (;;) {
        slong best_idx = -1;
        int best_sgn = 1;
        fmpz_zero(best_num);
        fmpz_one(best_den);

        for (slong p = 0; p < n_p; p++) {
            /* dot = <r, v_p>_G = r^T (G v_p) in O(k) */
            const fmpz *Gvp = vs->Gv + p * k;
            fmpz_zero(dot);
            for (slong i = 0; i < k; i++) {
                if (!fmpz_is_zero(r_out + i))
                    fmpz_addmul(dot, r_out + i, Gvp + i);
            }
            int sg = fmpz_sgn(dot);
            if (sg == 0) continue;
            fmpz_abs(abs_dot, dot);
            fmpz_mul_2exp(two_abs, abs_dot, 1);
            fmpz_mul(rhs, D_t, vs->norm2 + p);

            if (fmpz_cmp(two_abs, rhs) > 0) {
                /* Violated Voronoi facet! Compare |<r, v>| / ||v||^2 > best_num / best_den */
                if (best_idx < 0) {
                    best_idx = p;
                    best_sgn = sg;
                    fmpz_set(best_num, abs_dot);
                    fmpz_set(best_den, vs->norm2 + p);
                } else {
                    fmpz_mul(lhs_cmp, abs_dot, best_den);
                    fmpz_mul(rhs_cmp, best_num, vs->norm2 + p);
                    if (fmpz_cmp(lhs_cmp, rhs_cmp) > 0) {
                        best_idx = p;
                        best_sgn = sg;
                        fmpz_set(best_num, abs_dot);
                        fmpz_set(best_den, vs->norm2 + p);
                    }
                }
            }
        }

        if (best_idx < 0)
            break; /* Certified inside closed Voronoi cell D_t * V(L)! */

        /* Exact norm-decreasing integer step:
         *   B = D_t * ||v||^2, A = |<r, v>| > B/2
         *   k_step = floor((2*A + B) / (2*B)) >= 1
         * Strictly decreases ||r||_G^2 by k_step * D_t * (2*A - k_step * B) > 0. */
        fmpz_mul(rhs, D_t, vs->norm2 + best_idx);      /* B */
        fmpz_mul_2exp(two_abs, best_num, 1);            /* 2*A */
        fmpz_add(lhs_cmp, two_abs, rhs);                /* 2*A + B */
        fmpz_mul_2exp(two_den, rhs, 1);                 /* 2*B */
        fmpz_fdiv_q(k_step, lhs_cmp, two_den);
        if (fmpz_sgn(k_step) <= 0) fmpz_one(k_step);
        if (best_sgn < 0) fmpz_neg(k_step, k_step);

        const fmpz *vp = vs->v + best_idx * k;
        fmpz_mul(lhs_cmp, k_step, D_t);
        for (slong i = 0; i < k; i++) {
            if (!fmpz_is_zero(vp + i)) {
                fmpz_addmul(x_out + i, k_step, vp + i);
                fmpz_submul(r_out + i, lhs_cmp, vp + i);
            }
        }
    }

    /* Optional exact Voronoi-relevance uniqueness check */
    if (unique_out != NULL) {
        int is_uniq = 1;
        fmpz *r_canon = NULL;
        if (exclude_antipodal_self) {
            r_canon = _fmpz_vec_init(k);
            for (slong i = 0; i < k; i++) fmpz_set(r_canon + i, r_out + i);
            mv13_canonicalize(r_canon, k);
        }

        for (slong p = 0; p < n_p; p++) {
            const fmpz *Gvp = vs->Gv + p * k;
            fmpz_zero(dot);
            for (slong i = 0; i < k; i++) {
                if (!fmpz_is_zero(r_out + i))
                    fmpz_addmul(dot, r_out + i, Gvp + i);
            }
            fmpz_abs(abs_dot, dot);
            fmpz_mul_2exp(two_abs, abs_dot, 1);
            fmpz_mul(rhs, D_t, vs->norm2 + p);
            if (fmpz_cmp(two_abs, rhs) == 0) {
                /* Facet tie! Only ignore if this is the antipodal self vector v == +-r_out */
                if (exclude_antipodal_self && _fmpz_vec_equal(vs->v + p * k, r_canon, k))
                    continue;
                is_uniq = 0;
                break;
            }
        }
        if (r_canon) _fmpz_vec_clear(r_canon, k);
        *unique_out = is_uniq;
    }

    fmpz_clear(dot); fmpz_clear(abs_dot); fmpz_clear(rhs); fmpz_clear(two_abs);
    fmpz_clear(best_num); fmpz_clear(best_den); fmpz_clear(lhs_cmp); fmpz_clear(rhs_cmp);
    fmpz_clear(k_step); fmpz_clear(two_den);
}

/* Compute exact Gram-Schmidt squared lengths ||b_i^*||^2 and projection coefficients
 * alpha_k = G_{k-1}^{-1} * g_k for each rank k = 2..s (exact fmpq_t, O(s^3)).
 * Returns 0 iff every pivot ||b_i^*||^2 > 0 (exact SPD certificate!), -1 otherwise. */
static int mv13_exact_gs_and_proj(
    fmpq *gs_norm2,       /* length s: exact ||b_i^*||^2 */
    fmpq_mat_t proj_mat,  /* s x s: row k (0..k-1) holds alpha_k = G_{k}^{-1} g_k */
    const fmpz_mat_t G,
    slong s)
{
    fmpq_mat_t mu;
    fmpq_mat_init(mu, s, s);
    fmpq_t dot, term;
    fmpq_init(dot); fmpq_init(term);

    int spd_ok = 1;
    /* Unnormalized Gram-Schmidt on Gram matrix G */
    for (slong i = 0; i < s; i++) {
        fmpq_set_fmpz(gs_norm2 + i, fmpz_mat_entry(G, i, i));
        for (slong j = 0; j < i; j++) {
            /* <b_i, b_j^*> = G_{i,j} - sum_{l<j} mu_{j,l} * <b_i, b_l^*> */
            fmpq_set_fmpz(dot, fmpz_mat_entry(G, i, j));
            for (slong l = 0; l < j; l++) {
                fmpq_mul(term, fmpq_mat_entry(mu, j, l), fmpq_mat_entry(mu, i, l));
                fmpq_mul(term, term, gs_norm2 + l);
                fmpq_sub(dot, dot, term);
            }
            fmpq_div(fmpq_mat_entry(mu, i, j), dot, gs_norm2 + j);
            fmpq_mul(term, fmpq_mat_entry(mu, i, j), dot);
            fmpq_sub(gs_norm2 + i, gs_norm2 + i, term);
        }
        if (fmpq_sgn(gs_norm2 + i) <= 0) {
            spd_ok = 0;
            break;
        }
        fmpq_one(fmpq_mat_entry(mu, i, i));
    }

    if (!spd_ok) {
        fmpq_clear(dot); fmpq_clear(term);
        fmpq_mat_clear(mu);
        return -1;
    }

    /* Extract exact projection alpha_k in R^k solving G_k * alpha_k = g_k:
     * Since b_k = b_k^* + sum_{j<k} mu_{k,j} b_j^* and b_j^* = b_j - sum_{l<j} mu_{j,l} b_l^*,
     * back-substituting mu_{k, 0..k-1} through unit-lower-triangular mu gives alpha_k in O(k^2)! */
    fmpq_mat_zero(proj_mat);
    for (slong k = 1; k < s; k++) {
        /* Start with c[j] = mu[k, j] in the b_j^* basis; convert to b_j basis top-down */
        for (slong j = 0; j < k; j++)
            fmpq_set(fmpq_mat_entry(proj_mat, k, j), fmpq_mat_entry(mu, k, j));
        for (slong j = k - 1; j >= 0; j--) {
            /* b_j^* = b_j - sum_{l < j} mu[j, l] b_l^* */
            for (slong l = 0; l < j; l++) {
                fmpq_mul(term, fmpq_mat_entry(proj_mat, k, j), fmpq_mat_entry(mu, j, l));
                fmpq_sub(fmpq_mat_entry(proj_mat, k, l), fmpq_mat_entry(proj_mat, k, l), term);
            }
        }
    }

    fmpq_clear(dot); fmpq_clear(term);
    fmpq_mat_clear(mu);
    return 0;
}

/* Build scaled rank-k Gram matrix G^{(q)} for basis (b_1, ..., b_{k-1}, 2^q b_k) */
static void mv13_build_scaled_gram(fmpz_mat_t Gq, const fmpz_mat_t G_red, slong k, slong q)
{
    for (slong i = 0; i < k; i++) {
        for (slong j = 0; j < k; j++) {
            slong sh = ((i == k - 1) ? q : 0) + ((j == k - 1) ? q : 0);
            fmpz_mul_2exp(fmpz_mat_entry(Gq, i, j), fmpz_mat_entry(G_red, i, j), sh);
        }
    }
}

/* ============================================================================
 * Core Rank-Inductive MV13 ComputeVoronoi on LLL-Reduced Integer Gram Matrix
 * ============================================================================ */

static int mv13_compute_voronoi_reduced(mv13_vset_t *V_out, const fmpz_mat_t G_red, slong s)
{
    fmpq *gs_norm2 = _fmpq_vec_init(s);
    fmpq_mat_t proj_mat;
    fmpq_mat_init(proj_mat, s, s);
    if (mv13_exact_gs_and_proj(gs_norm2, proj_mat, G_red, s) != 0) {
        fmpq_mat_clear(proj_mat);
        _fmpq_vec_clear(gs_norm2, s);
        return -1;
    }

    /* Base case k = 1: VR(Z) = {+-e_0} */
    mv13_vset_t V_cur;
    mv13_vset_init(&V_cur, 1, 2);
    {
        fmpz_mat_t G1;
        fmpz_mat_init(G1, 1, 1);
        fmpz_set(fmpz_mat_entry(G1, 0, 0), fmpz_mat_entry(G_red, 0, 0));
        fmpz_t e0;
        fmpz_init(e0);
        fmpz_one(e0);
        mv13_vset_add(&V_cur, e0, G1);
        fmpz_clear(e0);
        fmpz_mat_clear(G1);
    }

    /* Inductive lift k = 2 .. s */
    for (slong k = 2; k <= s; k++) {
        const slong km1 = k - 1;

        /* Choose smallest p >= 0 with 4^p * ||b_{k-1}^*||^2 > sum_{i < k-1} ||b_i^*||^2 */
        fmpq_t sum_prev, lhs_p;
        fmpq_init(sum_prev); fmpq_init(lhs_p);
        fmpq_zero(sum_prev);
        for (slong i = 0; i < km1; i++)
            fmpq_add(sum_prev, sum_prev, gs_norm2 + i);
        slong p_init = 0;
        fmpq_set(lhs_p, gs_norm2 + km1);
        while (fmpq_cmp(lhs_p, sum_prev) <= 0) {
            fmpq_mul_2exp(lhs_p, lhs_p, 2);
            p_init++;
        }
        fmpq_clear(sum_prev); fmpq_clear(lhs_p);

        /* Step A: Initialize exact V^{(p_init)} = VR(Lambda_{k-1} + 2^{p_init} Z b_k) */
        fmpz_mat_t Gq;
        fmpz_mat_init(Gq, k, k);
        mv13_build_scaled_gram(Gq, G_red, k, p_init);

        const slong n_half = WORD(1) << km1;
        mv13_vset_t V_q;
        mv13_vset_init(&V_q, k, V_cur.n_pairs + n_half + 4);

        /* Copy V_{k-1} into slice z_k = 0 */
        fmpz *pad_v = _fmpz_vec_init(k);
        for (slong idx = 0; idx < V_cur.n_pairs; idx++) {
            for (slong i = 0; i < km1; i++)
                fmpz_set(pad_v + i, V_cur.v + idx * km1 + i);
            fmpz_zero(pad_v + km1);
            mv13_vset_add(&V_q, pad_v, Gq);
        }
        _fmpz_vec_clear(pad_v, k);

        /* Clear common denominator D_a of 2^{p_init} * alpha_{k-1} so target
         * t = -(c' + 2^{p_init} alpha_{k-1}) / 2 has exact integer denominator D_t = 2 * D_a */
        fmpz_t D_a, D_t_init, mult;
        fmpz_init(D_a); fmpz_init(D_t_init); fmpz_init(mult);
        fmpz_one(D_a);
        for (slong i = 0; i < km1; i++)
            fmpz_lcm(D_a, D_a, fmpq_denref(fmpq_mat_entry(proj_mat, km1, i)));
        fmpz_mul_2exp(D_t_init, D_a, 1);

        fmpz *alpha_scaled = _fmpz_vec_init(km1);
        for (slong i = 0; i < km1; i++) {
            const fmpq *ai = fmpq_mat_entry(proj_mat, km1, i);
            fmpz_divexact(mult, D_a, fmpq_denref(ai));
            fmpz_mul(alpha_scaled + i, fmpq_numref(ai), mult);
            fmpz_mul_2exp(alpha_scaled + i, alpha_scaled + i, p_init);
        }

        /* Collect slice z_k = +1 Voronoi-relevant vectors via 2^{k-1} exact CVPP calls in V_{k-1} */
        fmpz *cand_vecs = _fmpz_vec_init(n_half * k);
        int  *cand_ok   = (int *)calloc((size_t)n_half, sizeof(int));
        if (!cand_ok) {
            _fmpz_vec_clear(cand_vecs, n_half * k);
            _fmpz_vec_clear(alpha_scaled, km1);
            fmpz_clear(D_a); fmpz_clear(D_t_init); fmpz_clear(mult);
            mv13_vset_clear(&V_q);
            mv13_vset_clear(&V_cur);
            fmpz_mat_clear(Gq);
            fmpq_mat_clear(proj_mat);
            _fmpq_vec_clear(gs_norm2, s);
            return -5;
        }

        #pragma omp parallel if (!omp_in_parallel() && n_half >= 256)
        {
            fmpz *t_num = _fmpz_vec_init(km1);
            fmpz *x_sol = _fmpz_vec_init(km1);
            fmpz *r_sol = _fmpz_vec_init(km1);

            #pragma omp for schedule(static)
            for (slong c = 0; c < n_half; c++) {
                for (slong i = 0; i < km1; i++) {
                    /* t_num = -(D_a * c_i + alpha_scaled[i]) */
                    fmpz_set(t_num + i, alpha_scaled + i);
                    if ((c >> i) & 1)
                        fmpz_add(t_num + i, t_num + i, D_a);
                    fmpz_neg(t_num + i, t_num + i);
                }
                int uniq = 0;
                mv13_cvpp_exact(x_sol, r_sol, &uniq, t_num, D_t_init, &V_cur, 0);
                if (uniq) {
                    /* Shortest vector in L^{(p_init)}-coords is (c' + 2 * x_sol, +1) */
                    fmpz *dst = cand_vecs + c * k;
                    for (slong i = 0; i < km1; i++) {
                        fmpz_mul_2exp(dst + i, x_sol + i, 1);
                        if ((c >> i) & 1)
                            fmpz_add_si(dst + i, dst + i, 1);
                    }
                    fmpz_one(dst + km1);
                    cand_ok[c] = 1;
                }
            }
            _fmpz_vec_clear(t_num, km1);
            _fmpz_vec_clear(x_sol, km1);
            _fmpz_vec_clear(r_sol, km1);
        }

        for (slong c = 0; c < n_half; c++) {
            if (cand_ok[c])
                mv13_vset_add(&V_q, cand_vecs + c * k, Gq);
        }
        free(cand_ok);
        _fmpz_vec_clear(cand_vecs, n_half * k);
        _fmpz_vec_clear(alpha_scaled, km1);
        fmpz_clear(D_a); fmpz_clear(D_t_init); fmpz_clear(mult);

        /* Done with V_{k-1} */
        mv13_vset_clear(&V_cur);

        /* Step B: Halve q = p_init down to 1: V^{(q)} -> V^{(q-1)} using
         *   2 L^{(q-1)} = 2 L^{(q)} U (2^q b_k + 2 L^{(q)})! */
        const slong n_full = WORD(1) << k;
        fmpz_t two_z, four_z;
        fmpz_init(two_z); fmpz_init(four_z);
        fmpz_set_si(two_z, 2);
        fmpz_set_si(four_z, 4);

        for (slong q = p_init; q >= 1; q--) {
            fmpz_mat_t G_prev;
            fmpz_mat_init(G_prev, k, k);
            mv13_build_scaled_gram(G_prev, G_red, k, q - 1);

            fmpz *new_vecs = _fmpz_vec_init(n_full * k);
            int  *new_ok   = (int *)calloc((size_t)n_full, sizeof(int));
            if (!new_ok) {
                _fmpz_vec_clear(new_vecs, n_full * k);
                fmpz_mat_clear(G_prev);
                fmpz_clear(two_z); fmpz_clear(four_z);
                mv13_vset_clear(&V_q);
                fmpz_mat_clear(Gq);
                fmpq_mat_clear(proj_mat);
                _fmpq_vec_clear(gs_norm2, s);
                return -5;
            }

            #pragma omp parallel if (!omp_in_parallel() && n_full >= 256)
            {
                fmpz *t1 = _fmpz_vec_init(k);
                fmpz *t2 = _fmpz_vec_init(k);
                fmpz *x1 = _fmpz_vec_init(k);
                fmpz *r1 = _fmpz_vec_init(k);
                fmpz *x2 = _fmpz_vec_init(k);
                fmpz *r2 = _fmpz_vec_init(k);
                fmpz_t n1, n2;
                fmpz_init(n1); fmpz_init(n2);

                #pragma omp for schedule(static)
                for (slong c = 1; c < n_full; c++) {
                    int ck = (int)((c >> km1) & 1);
                    if (ck == 1) {
                        /* Branch 2 == -(Branch 1): only 1 CVPP call at D_t = 4!
                         * t_1 = (c'/2, 1/4) => t_num = (2*c', 1), D_t = 4. */
                        for (slong i = 0; i < km1; i++)
                            fmpz_set_si(t1 + i, ((c >> i) & 1) ? 2 : 0);
                        fmpz_one(t1 + km1);

                        int uniq1 = 0;
                        mv13_cvpp_exact(x1, r1, &uniq1, t1, four_z, &V_q, 0);
                        if (uniq1) {
                            /* v in L^{(q-1)}-coords = (r1[0..k-2]/2, r1[k-1]) */
                            fmpz *dst = new_vecs + c * k;
                            for (slong i = 0; i < km1; i++)
                                fmpz_fdiv_q_2exp(dst + i, r1 + i, 1);
                            fmpz_set(dst + km1, r1 + km1);
                            new_ok[c] = 1;
                        }
                    } else {
                        /* c_k == 0: check Branch 1 (c'/2, 0) and Branch 2 (c'/2, -1/2) at D_t = 2 */
                        for (slong i = 0; i < km1; i++) {
                            slong bit = (c >> i) & 1;
                            fmpz_set_si(t1 + i, bit);
                            fmpz_set_si(t2 + i, bit);
                        }
                        fmpz_zero(t1 + km1);
                        fmpz_set_si(t2 + km1, -1);

                        int uniq1 = 0, uniq2 = 0;
                        mv13_cvpp_exact(x1, r1, &uniq1, t1, two_z, &V_q, 1);
                        mv13_cvpp_exact(x2, r2, &uniq2, t2, two_z, &V_q, 1);
                        mv13_norm_sq(n1, Gq, r1, k);
                        mv13_norm_sq(n2, Gq, r2, k);

                        int cmp = fmpz_cmp(n1, n2);
                        if (cmp < 0 && uniq1) {
                            fmpz *dst = new_vecs + c * k;
                            for (slong i = 0; i < km1; i++) fmpz_set(dst + i, r1 + i);
                            fmpz_mul_2exp(dst + km1, r1 + km1, 1);
                            new_ok[c] = 1;
                        } else if (cmp > 0 && uniq2) {
                            fmpz *dst = new_vecs + c * k;
                            for (slong i = 0; i < km1; i++) fmpz_set(dst + i, r2 + i);
                            fmpz_mul_2exp(dst + km1, r2 + km1, 1);
                            new_ok[c] = 1;
                        }
                    }
                }

                fmpz_clear(n1); fmpz_clear(n2);
                _fmpz_vec_clear(t1, k); _fmpz_vec_clear(t2, k);
                _fmpz_vec_clear(x1, k); _fmpz_vec_clear(r1, k);
                _fmpz_vec_clear(x2, k); _fmpz_vec_clear(r2, k);
            }

            mv13_vset_t V_prev;
            mv13_vset_init(&V_prev, k, n_full);
            for (slong c = 1; c < n_full; c++) {
                if (new_ok[c])
                    mv13_vset_add(&V_prev, new_vecs + c * k, G_prev);
            }
            free(new_ok);
            _fmpz_vec_clear(new_vecs, n_full * k);

            mv13_vset_clear(&V_q);
            V_q = V_prev;
            fmpz_mat_set(Gq, G_prev);
            fmpz_mat_clear(G_prev);
        }

        fmpz_clear(two_z); fmpz_clear(four_z);
        fmpz_mat_clear(Gq);
        V_cur = V_q;
    }

    *V_out = V_cur;
    fmpq_mat_clear(proj_mat);
    _fmpq_vec_clear(gs_norm2, s);
    return 0;
}

/* ============================================================================
 * Public MV13 Stage-0 Voronoi & Coset Minimizer Solver
 * ============================================================================ */

int theta_mv13_solve_voronoi_and_mins(
    fmpz_mat_t vr_out,          /* (2 * (2^s - 1)) x s */
    slong *n_vr_out,
    fmpz_mat_t v0_0_doubled,    /* 2^s x s */
    fmpq *d0_out,               /* length 2^s */
    fmpz_mat_t v0_z_doubled,    /* 2^s x s, or NULL */
    fmpq *dz_out,               /* length 2^s, or NULL */
    const fmpq_mat_t Y_k,
    const fmpq *t_k)
{
    if (n_vr_out == NULL || d0_out == NULL) return -1;
    const slong s = fmpq_mat_nrows(Y_k);
    if (s < 1 || s > THETA_MAX_RANK || fmpq_mat_ncols(Y_k) != s)
        return -1;
    /* Exact symmetry and canonical positive denominators check */
    for (slong i = 0; i < s; i++) {
        if (t_k != NULL && fmpz_sgn(fmpq_denref(t_k + i)) <= 0)
            return -1;
        if (fmpz_sgn(fmpq_denref(fmpq_mat_entry(Y_k, i, i))) <= 0 ||
            fmpq_sgn(fmpq_mat_entry(Y_k, i, i)) <= 0)
            return -1;
        for (slong j = i + 1; j < s; j++) {
            if (fmpz_sgn(fmpq_denref(fmpq_mat_entry(Y_k, i, j))) <= 0 ||
                fmpz_sgn(fmpq_denref(fmpq_mat_entry(Y_k, j, i))) <= 0 ||
                !fmpq_equal(fmpq_mat_entry(Y_k, i, j), fmpq_mat_entry(Y_k, j, i)))
                return -1;
        }
    }
    const slong n_cosets = WORD(1) << s;
    if (fmpz_mat_nrows(v0_0_doubled) != n_cosets || fmpz_mat_ncols(v0_0_doubled) != s)
        return -1;
    if (t_k != NULL && v0_z_doubled != NULL &&
        (fmpz_mat_nrows(v0_z_doubled) != n_cosets || fmpz_mat_ncols(v0_z_doubled) != s))
        return -1;

    /* 1. Clear denominators and verify exact SPD before running Gram LLL */
    fmpz_mat_t G_int, G_red, U_row, U, U_inv;
    fmpz_t den_lcm, den4;
    fmpz_mat_init(G_int, s, s);
    fmpz_mat_init(G_red, s, s);
    fmpz_mat_init(U_row, s, s);
    fmpz_mat_init(U, s, s);
    fmpz_mat_init(U_inv, s, s);
    fmpz_init(den_lcm);
    fmpz_init(den4);

    mv13_mat_to_exact_int(G_int, den_lcm, Y_k);
    /* Certify exact SPD via exact rational Gram-Schmidt pivots > 0 before fmpz_lll */
    {
        fmpq *gs_chk = _fmpq_vec_init(s);
        fmpq_mat_t proj_chk;
        fmpq_mat_init(proj_chk, s, s);
        int spd_rc = mv13_exact_gs_and_proj(gs_chk, proj_chk, G_int, s);
        fmpq_mat_clear(proj_chk);
        _fmpq_vec_clear(gs_chk, s);
        if (spd_rc != 0) {
            fmpz_mat_clear(G_int); fmpz_mat_clear(G_red);
            fmpz_mat_clear(U_row); fmpz_mat_clear(U); fmpz_mat_clear(U_inv);
            fmpz_clear(den_lcm); fmpz_clear(den4);
            return -1;
        }
    }
    fmpz_mul_2exp(den4, den_lcm, 2);

    fmpz_mat_set(G_red, G_int);
    fmpz_mat_one(U_row);
    fmpz_lll_t fl;
    fmpz_lll_context_init(fl, 0.99, 0.51, GRAM, EXACT);
    fmpz_lll(G_red, U_row, fl);
    fmpz_mat_transpose(U, U_row);

    /* Exact unimodular inverse U_inv = U^{-1} (det(U) = +-1) */
    fmpz_t det_u;
    fmpz_init(det_u);
    int inv_ok = fmpz_mat_inv(U_inv, det_u, U);
    if (!inv_ok || !(fmpz_is_one(det_u) || fmpz_equal_si(det_u, -1))) {
        fmpz_clear(det_u);
        fmpz_mat_clear(G_int); fmpz_mat_clear(G_red);
        fmpz_mat_clear(U_row); fmpz_mat_clear(U); fmpz_mat_clear(U_inv);
        fmpz_clear(den_lcm); fmpz_clear(den4);
        return -1;
    }
    if (fmpz_equal_si(det_u, -1))
        fmpz_mat_neg(U_inv, U_inv);
    fmpz_clear(det_u);

    /* 2. Run exact rank-inductive MV13 ComputeVoronoi on G_red */
    mv13_vset_t V_red;
    if (mv13_compute_voronoi_reduced(&V_red, G_red, s) != 0) {
        fmpz_mat_clear(G_int); fmpz_mat_clear(G_red);
        fmpz_mat_clear(U_row); fmpz_mat_clear(U); fmpz_mat_clear(U_inv);
        fmpz_clear(den_lcm); fmpz_clear(den4);
        return -2;
    }

    /* Map VR(G_red) back to original coordinates (+v and -v) via v_orig = U * v_red */
    slong n_vr = 2 * V_red.n_pairs;
    *n_vr_out = n_vr;
    fmpz_mat_clear(vr_out);
    fmpz_mat_init(vr_out, n_vr, s);
    for (slong p = 0; p < V_red.n_pairs; p++) {
        const fmpz *vp = V_red.v + p * s;
        for (slong i = 0; i < s; i++) {
            fmpz_zero(fmpz_mat_entry(vr_out, 2 * p, i));
            for (slong j = 0; j < s; j++) {
                if (!fmpz_is_zero(vp + j))
                    fmpz_addmul(fmpz_mat_entry(vr_out, 2 * p, i),
                                fmpz_mat_entry(U, i, j), vp + j);
            }
            fmpz_neg(fmpz_mat_entry(vr_out, 2 * p + 1, i),
                     fmpz_mat_entry(vr_out, 2 * p, i));
        }
    }

    /* 3. Compute all 2^s unshifted coset minimizers via exact CVPP in V_red */
    fmpz_t two_z;
    fmpz_init(two_z);
    fmpz_set_si(two_z, 2);

    /* Coset a = 0 has exact unique minimizer 0 */
    for (slong i = 0; i < s; i++)
        fmpz_zero(fmpz_mat_entry(v0_0_doubled, 0, i));
    fmpq_zero(d0_out + 0);

    #pragma omp parallel if (!omp_in_parallel() && n_cosets >= 256)
    {
        fmpz *t_red = _fmpz_vec_init(s);
        fmpz *x_sol = _fmpz_vec_init(s);
        fmpz *r_sol = _fmpz_vec_init(s);
        fmpz_t q_val;
        fmpz_init(q_val);

        #pragma omp for schedule(static)
        for (slong a = 1; a < n_cosets; a++) {
            /* t_red = U_inv * a (mod 2 is preserved by CVPP; exact integer target for D_t = 2) */
            for (slong i = 0; i < s; i++) {
                fmpz_zero(t_red + i);
                for (slong j = 0; j < s; j++) {
                    if ((a >> j) & 1)
                        fmpz_add(t_red + i, t_red + i, fmpz_mat_entry(U_inv, i, j));
                }
            }
            mv13_cvpp_exact(x_sol, r_sol, NULL, t_red, two_z, &V_red, 0);
            /* r_sol = U_inv * a - 2 * x_sol => 2*v_*(a;0) = U * r_sol */
            for (slong i = 0; i < s; i++) {
                fmpz_zero(fmpz_mat_entry(v0_0_doubled, a, i));
                for (slong j = 0; j < s; j++) {
                    if (!fmpz_is_zero(r_sol + j))
                        fmpz_addmul(fmpz_mat_entry(v0_0_doubled, a, i),
                                    fmpz_mat_entry(U, i, j), r_sol + j);
                }
            }
            mv13_norm_sq(q_val, G_red, r_sol, s);
            fmpq_set_fmpz_frac(d0_out + a, q_val, den4);
        }

        fmpz_clear(q_val);
        _fmpz_vec_clear(t_red, s);
        _fmpz_vec_clear(x_sol, s);
        _fmpz_vec_clear(r_sol, s);
    }
    fmpz_clear(two_z);

    /* 4. Optional shifted coset minimizers via exact CVPP in V_red */
    if (t_k != NULL && v0_z_doubled != NULL && dz_out != NULL) {
        /* Clear common denominator D_t of 2 * t_k (so D_t is even, half_D = D_t / 2) */
        fmpz_t D_t, half_D, dz_den, mult;
        fmpz_init(D_t); fmpz_init(half_D); fmpz_init(dz_den); fmpz_init(mult);
        fmpz_set_si(D_t, 2);
        for (slong i = 0; i < s; i++)
            fmpz_lcm(D_t, D_t, fmpq_denref(t_k + i));
        fmpz_divexact_si(half_D, D_t, 2);
        fmpz_mul(dz_den, D_t, D_t);
        fmpz_mul(dz_den, dz_den, den_lcm);

        /* t_red_num = D_t * (U_inv * t_k) in exact fmpz */
        fmpz *t_orig_scaled = _fmpz_vec_init(s);
        fmpz *t_red_scaled  = _fmpz_vec_init(s);
        for (slong i = 0; i < s; i++) {
            fmpz_divexact(mult, D_t, fmpq_denref(t_k + i));
            fmpz_mul(t_orig_scaled + i, fmpq_numref(t_k + i), mult);
        }
        for (slong i = 0; i < s; i++) {
            fmpz_zero(t_red_scaled + i);
            for (slong j = 0; j < s; j++) {
                if (!fmpz_is_zero(t_orig_scaled + j))
                    fmpz_addmul(t_red_scaled + i, fmpz_mat_entry(U_inv, i, j), t_orig_scaled + j);
            }
        }

        #pragma omp parallel if (!omp_in_parallel() && n_cosets >= 256)
        {
            fmpz *t_num = _fmpz_vec_init(s);
            fmpz *x_sol = _fmpz_vec_init(s);
            fmpz *r_sol = _fmpz_vec_init(s);
            fmpz_t q_val;
            fmpz_init(q_val);

            #pragma omp for schedule(static)
            for (slong a = 0; a < n_cosets; a++) {
                /* Want x in Z^s minimizing ||U*x + a/2 - t_k||_Y^2
                 * = ||x - U_inv*(t_k - a/2)||_{G_red}^2.
                 * Scaled by D_t: t_num = t_red_scaled - half_D * (U_inv * a). */
                for (slong i = 0; i < s; i++) {
                    fmpz_set(t_num + i, t_red_scaled + i);
                    for (slong j = 0; j < s; j++) {
                        if ((a >> j) & 1)
                            fmpz_submul(t_num + i, half_D, fmpz_mat_entry(U_inv, i, j));
                    }
                }
                mv13_cvpp_exact(x_sol, r_sol, NULL, t_num, D_t, &V_red, 0);
                /* 2*v_*(a; t_k) = a + 2 * U * x_sol */
                for (slong i = 0; i < s; i++) {
                    fmpz_zero(fmpz_mat_entry(v0_z_doubled, a, i));
                    for (slong j = 0; j < s; j++) {
                        if (!fmpz_is_zero(x_sol + j))
                            fmpz_addmul(fmpz_mat_entry(v0_z_doubled, a, i),
                                        fmpz_mat_entry(U, i, j), x_sol + j);
                    }
                    fmpz_mul_2exp(fmpz_mat_entry(v0_z_doubled, a, i),
                                  fmpz_mat_entry(v0_z_doubled, a, i), 1);
                    if ((a >> i) & 1)
                        fmpz_add_si(fmpz_mat_entry(v0_z_doubled, a, i),
                                    fmpz_mat_entry(v0_z_doubled, a, i), 1);
                }
                mv13_norm_sq(q_val, G_red, r_sol, s);
                fmpq_set_fmpz_frac(dz_out + a, q_val, dz_den);
            }

            fmpz_clear(q_val);
            _fmpz_vec_clear(t_num, s);
            _fmpz_vec_clear(x_sol, s);
            _fmpz_vec_clear(r_sol, s);
        }

        _fmpz_vec_clear(t_orig_scaled, s);
        _fmpz_vec_clear(t_red_scaled, s);
        fmpz_clear(D_t); fmpz_clear(half_D); fmpz_clear(dz_den); fmpz_clear(mult);
    }

    mv13_vset_clear(&V_red);
    fmpz_mat_clear(G_int); fmpz_mat_clear(G_red);
    fmpz_mat_clear(U_row); fmpz_mat_clear(U); fmpz_mat_clear(U_inv);
    fmpz_clear(den_lcm); fmpz_clear(den4);
    return 0;
}
