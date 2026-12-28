#define _POSIX_C_SOURCE 200809L
#include "theta_solver.h"
#include "stage1_fast_ball.h"
#include "stage1_parseval.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(__GLIBC__)
#include <malloc.h>
#endif
#include <flint/arf.h>
#include <flint/fmpq_vec.h>
#include <flint/fmpz_vec.h>
#include <flint/mag.h>

#ifdef _OPENMP
#include <omp.h>
#endif

/* Internal cached-exponential doubling & finalization helpers (doubling.c / stage2_interp.c) */
extern void theta_exp_stepper_init(
    fmpz *e_cur, arb_ptr m_cur, const fmpq *d,
    slong n_cosets, slong k_init, slong exp_prec, slong init_prec);
extern void theta_exp_stepper_step_down(
    fmpz *e_cur, arb_ptr m_cur, slong n_cosets, slong exp_prec);
extern int theta_doubling_step_scalar_cached_exp(
    acb_ptr G_out, acb_srcptr g0_in, acb_srcptr gz_in,
    const fmpq *d0, const fmpq *dz, const fmpq_t d_max,
    const fmpq_t gap, const fmpq *gap_per_coset,
    const fmpz *e0_lv, arb_srcptr m0_lv, const fmpz *ez_lv, arb_srcptr mz_lv,
    slong exp_prec, const acb_t tau_c_scalar,
    slong s, slong prec, slong L_bits, slong B_bits, int allow_fwht,
    theta_doubling_stats_t *stats);
extern int theta_stage2_finalize_output_cached(
    theta_output_t *out, acb_srcptr g_red_zprime,
    const theta_stage0_t *st, const theta_input_t *in, const arb_t cheb_err_ub,
    const fmpz *e_k0_cached, arb_srcptr m_k0_cached,
    slong P_hi, slong B_target);
extern int theta_all_chars_finalize_output(
    theta_all_output_t *out, acb_srcptr g_red_all,
    const theta_stage0_t *st, const arb_t cheb_err_ub,
    slong P_hi, slong B_target);

/* ============================================================================
 * Algorithm A.5 (Theorem 4.5): M = 1 Quasi-Linear-B Six-Point Auxiliary-Shift
 *
 * Evaluates all 2^s cosets (theta_tilde_a, g_a) across exact L-bit rational
 * (Omega, z) in F_s x (Q + i Q)^s with ZERO Omega-perturbation and ZERO
 * Chebyshev interpolation (M = 1), using a single W_unit-scaled complex shift
 * z_t = u_t + i w_t (w_t = L_W_hat^T a_w, ||a_w||_2 <= mu / (16 (s + 4))):
 *
 *   Stage 0: Exact rational LLL + quasi-periodicity + W_unit (Alg. A.1) and
 *            exact shifted Voronoi minimizers / VR-certified gaps on the four
 *            shifted points m in {1, 2, 4, 5} ({1, 2} when unshifted z = 0).
 *   Stage 1: Zero-error pure-Arb Single-Circle Streaming Discrete Poisson-Cauchy
 *            sign-locking at B-independent precision P_sign ONLY on the shifted
 *            points m in {1, 2, 4, 5}, recovering g_{a,j}(0; t) purely
 *            algebraically by division N_{a,j}(t) / g_{a,j}(2 z_t; t) — NEVER
 *            taking a square root at z = 0 (cleanly handling 2^s exact ties,
 *            Omega_m cascading zeros, and odd-characteristic zeros).
 *   Stage 2: Single M = 1 high-precision backward 6-point ladder initialized at
 *            levels J_hi + 1 and J_hi with top-down O(2^s B) arb_sqrt exponent-
 *            separated weights (zero exp() inside 2^{2s} loops) and certified
 *            outward-rounded Arb output balls < 2^{-B}.
 * ============================================================================ */

static double aux_now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static int aux_clamp_threads(slong work)
{
#ifdef _OPENMP
    int mt = omp_get_max_threads();
    if (work < 1) return 1;
    return (work < (slong)mt) ? (int)work : mt;
#else
    (void)work;
    return 1;
#endif
}

static slong aux_input_bit_length(const theta_input_t *in)
{
    slong mx = 1;
    for (slong i = 0; i < in->s; i++) {
        for (slong j = 0; j < in->s; j++) {
            slong bx = (slong)fmpz_bits(fmpq_numref(fmpq_mat_entry(in->X, i, j))) +
                       (slong)fmpz_bits(fmpq_denref(fmpq_mat_entry(in->X, i, j)));
            slong by = (slong)fmpz_bits(fmpq_numref(fmpq_mat_entry(in->Y, i, j))) +
                       (slong)fmpz_bits(fmpq_denref(fmpq_mat_entry(in->Y, i, j)));
            if (bx > mx) mx = bx;
            if (by > mx) mx = by;
        }
        if (in->has_shift) {
            slong bu = (slong)fmpz_bits(fmpq_numref(in->u + i)) +
                       (slong)fmpz_bits(fmpq_denref(in->u + i));
            slong bw = (slong)fmpz_bits(fmpq_numref(in->w + i)) +
                       (slong)fmpz_bits(fmpq_denref(in->w + i));
            if (bu > mx) mx = bu;
            if (bw > mx) mx = bw;
        }
    }
    return mx;
}

static double aux_fmpq_to_double_down(const fmpq_t q)
{
    arb_t a;
    arf_t lb;
    arb_init(a);
    arf_init(lb);
    arb_set_fmpq(a, q, 64);
    arb_get_lbound_arf(lb, a, 64);
    double v = arf_get_d(lb, ARF_RND_DOWN);
    arb_clear(a);
    arf_clear(lb);
    return v;
}

static void aux_set_dyadic_double(fmpq_t out, double x, slong bits)
{
    if (!isfinite(x) || bits < 0 || bits > 1024) {
        fmpq_zero(out);
        return;
    }
    arf_t a;
    fmpz_t num;
    arf_init(a);
    fmpz_init(num);
    arf_set_d(a, x);
    arf_mul_2exp_si(a, a, bits);
    arf_get_fmpz(num, a, ARF_RND_NEAR);
    fmpq_set_fmpz(out, num);
    fmpq_div_2exp(out, out, bits);
    fmpq_canonicalise(out);
    fmpz_clear(num);
    arf_clear(a);
}

static void aux_exact_quad_doubled(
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

static void aux_exact_linear_doubled(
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

/* Compute exp(i * pi * 2^j * phase_q) exactly by reducing 2^j * phase_q mod 2 first */
static void aux_eval_exp_i_pi_pow2(acb_t out, const fmpq_t phase_q, slong j, slong prec)
{
    fmpq_t scaled, half, rem;
    fmpz_t q2;
    fmpq_init(scaled); fmpq_init(half); fmpq_init(rem);
    fmpz_init(q2);

    if (j != 0) fmpq_mul_2exp(scaled, phase_q, j);
    else fmpq_set(scaled, phase_q);

    fmpq_div_2exp(half, scaled, 1);
    fmpz_fdiv_q(q2, fmpq_numref(half), fmpq_denref(half));
    fmpq_set_fmpz(rem, q2);
    fmpq_mul_2exp(rem, rem, 1);
    fmpq_sub(scaled, scaled, rem);

    arb_t ang, sv, cv;
    arb_init(ang); arb_init(sv); arb_init(cv);
    arb_set_fmpq(ang, scaled, prec);
    arb_sin_cos_pi(sv, cv, ang, prec);
    acb_set_arb_arb(out, cv, sv);

    arb_clear(ang); arb_clear(sv); arb_clear(cv);
    fmpq_clear(scaled); fmpq_clear(half); fmpq_clear(rem);
    fmpz_clear(q2);
}

/* Branch-cut-free complex square root locked to half-plane of `hint`.
 * If strict_inv4 == 1, certifies Re(w * conj(hint)) >= (3/4) * |w| * |hint|;
 * otherwise certifies strictly positive Re(w * conj(hint)) > 0. */
static int aux_sqrt_lock(acb_t w_out, const acb_t G, const acb_t hint, int strict_inv4, slong prec)
{
    if (!acb_is_finite(G) || !acb_is_finite(hint) ||
        acb_contains_zero(G) || acb_contains_zero(hint))
        return 0;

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

    const slong chk_prec = (prec < 128) ? prec : 128;
    arb_t dot, t1, t2;
    arb_init(dot); arb_init(t1); arb_init(t2);
    arb_mul(t1, acb_realref(w_out), acb_realref(hint), chk_prec);
    arb_mul(t2, acb_imagref(w_out), acb_imagref(hint), chk_prec);
    arb_add(dot, t1, t2, chk_prec);

    if (arb_is_negative(dot)) {
        acb_neg(w_out, w_out);
        arb_neg(dot, dot);
    }

    int ok = arb_is_positive(dot);
    if (ok && strict_inv4) {
        arb_t aw, ah, rhs;
        arb_init(aw); arb_init(ah); arb_init(rhs);
        acb_abs(aw, w_out, chk_prec);
        acb_abs(ah, hint, chk_prec);
        arb_mul(rhs, aw, ah, chk_prec);
        arb_mul_si(rhs, rhs, 3, chk_prec);
        arb_mul_2exp_si(rhs, rhs, -2); /* (3/4) * |w| * |hint| */
        ok = arb_ge(dot, rhs);
        arb_clear(aw); arb_clear(ah); arb_clear(rhs);
    }

    arb_clear(dot); arb_clear(t1); arb_clear(t2);
    return ok;
}

/* ============================================================================
 * Exponent-Separated Complex & Real 6-Point Addition Numerator + Division
 *
 * Evaluates for all a in 0..2^s - 1:
 *   g_tgt[a] = (1 / g_den[a]) * sum_{c} exp(-pi * tau_j * Gamma_{a,c}) * g_L[c] * g_R[a^c]
 * where Gamma_{a,c} = 2*d_L[c] + 2*d_R[a^c] - d_T[a] - d_D[a] >= 0.
 *
 * Notice:
 *   exp(-pi * tau_j * Gamma_{a,c})
 *     = [exp(-pi * (2*tau_j) * d_L[c]) * exp(-pi * (2*tau_j) * d_R[a^c])]
 *       / [exp(-pi * tau_j * d_T[a]) * exp(-pi * tau_j * d_D[a])]
 * ============================================================================ */

static void aux_factor_exp_complex(
    fmpz_t e_out,
    acb_t m_out,
    const acb_t tau_c,
    const fmpq_t d,
    const arb_t pi_val,
    const arb_t ln2_val,
    const arb_t pi_over_ln2,
    slong pre_prec,
    slong out_prec)
{
    if (fmpq_is_zero(d)) {
        fmpz_zero(e_out);
        acb_one(m_out);
        return;
    }

    arb_t d_arb, x_log2, r_re, e_ln2, exp_re, phase, sv, cv;
    arb_init(d_arb); arb_init(x_log2); arb_init(r_re); arb_init(e_ln2);
    arb_init(exp_re); arb_init(phase); arb_init(sv); arb_init(cv);

    arb_set_fmpq(d_arb, d, pre_prec);

    arb_mul(x_log2, acb_realref(tau_c), d_arb, pre_prec);
    arb_mul(x_log2, x_log2, pi_over_ln2, pre_prec);
    arb_neg(x_log2, x_log2);
    if (!arb_is_finite(x_log2)) {
        fmpz_zero(e_out);
        acb_indeterminate(m_out);
        arb_clear(d_arb); arb_clear(x_log2); arb_clear(r_re); arb_clear(e_ln2);
        arb_clear(exp_re); arb_clear(phase); arb_clear(sv); arb_clear(cv);
        return;
    }
    arf_get_fmpz(e_out, arb_midref(x_log2), ARF_RND_FLOOR);

    arb_mul(r_re, acb_realref(tau_c), d_arb, pre_prec);
    arb_mul(r_re, r_re, pi_val, pre_prec);
    arb_neg(r_re, r_re);
    arb_mul_fmpz(e_ln2, ln2_val, e_out, pre_prec);
    arb_sub(r_re, r_re, e_ln2, pre_prec);
    arb_exp(exp_re, r_re, pre_prec);

    if (arb_is_zero(acb_imagref(tau_c))) {
        acb_set_arb(m_out, exp_re);
    } else {
        arb_mul(phase, acb_imagref(tau_c), d_arb, pre_prec);
        arb_neg(phase, phase);
        arb_sin_cos_pi(sv, cv, phase, pre_prec);
        arb_mul(cv, cv, exp_re, pre_prec);
        arb_mul(sv, sv, exp_re, pre_prec);
        acb_set_arb_arb(m_out, cv, sv);
    }
    acb_set_round(m_out, m_out, out_prec);

    arb_clear(d_arb); arb_clear(x_log2); arb_clear(r_re); arb_clear(e_ln2);
    arb_clear(exp_re); arb_clear(phase); arb_clear(sv); arb_clear(cv);
}

/* ============================================================================
 * Certified Low-Scale FWHT & Sorted Suffix-Sum Tropical-Slack Helpers
 * ============================================================================ */

/* In-place exact-Arb Fast Walsh-Hadamard Transform of length n = 2^s: O(s * 2^s) adds/subs. */
static void aux_fwht_acb(acb_ptr v, slong s, slong prec)
{
    const slong n = WORD(1) << s;
    acb_t u, w;
    acb_init(u); acb_init(w);
    for (slong step = 1; step < n; step <<= 1) {
        slong jump = step << 1;
        for (slong i = 0; i < n; i += jump) {
            for (slong j = 0; j < step; j++) {
                acb_set(u, v + i + j);
                acb_set(w, v + i + j + step);
                acb_add(v + i + j, u, w, prec);
                acb_sub(v + i + j + step, u, w, prec);
            }
        }
    }
    acb_clear(u); acb_clear(w);
}

/* Reusable per-thread Stage-1 workspace (eliminates per-point/per-level heap churn). */
typedef struct {
    slong s;
    slong n_cosets;
    int n_act;
    int n_all_m;
    slong J_cap;
    fmpz *e_tab[6];
    acb_ptr m_tab[6];
    acb_ptr inv_tab[6];
    acb_ptr cur_m[4];
    acb_ptr nxt_m[4];
    acb_ptr g1_top_p1;
    acb_ptr cur_0;
    acb_ptr G_tmp;
    acb_ptr u0;
    acb_ptr um;
    acb_ptr fwht_a;
    acb_ptr fwht_b;
    mag_ptr mu0;
    mag_ptr mum;
    mag_ptr suf_mag;
    slong *ord;
    slong *eL_si;
    slong *eR_si;
    slong *eo_si;
    slong *eR_desc;
    s1_dball_ws_t dws;
    s1_aux_ws_t aws;
} aux_s1_ws_t;

static void aux_s1_ws_init(aux_s1_ws_t *ws, slong s, int n_act, int is_unshifted_z, slong J_cap)
{
    memset(ws, 0, sizeof(*ws));
    ws->s = s;
    ws->n_cosets = WORD(1) << s;
    ws->n_act = n_act;
    ws->n_all_m = is_unshifted_z ? 3 : 6;
    ws->J_cap = J_cap;
    for (int m = 0; m < ws->n_all_m; m++) {
        if (!is_unshifted_z && m == 3) continue;
        ws->e_tab[m]   = _fmpz_vec_init(J_cap * ws->n_cosets);
        ws->m_tab[m]   = _acb_vec_init(J_cap * ws->n_cosets);
        ws->inv_tab[m] = _acb_vec_init(J_cap * ws->n_cosets);
    }
    for (int k = 0; k < n_act; k++) {
        ws->cur_m[k] = _acb_vec_init(ws->n_cosets);
        ws->nxt_m[k] = _acb_vec_init(ws->n_cosets);
    }
    ws->g1_top_p1 = _acb_vec_init(ws->n_cosets);
    ws->cur_0     = _acb_vec_init(ws->n_cosets);
    ws->G_tmp     = _acb_vec_init(ws->n_cosets);
    ws->u0        = _acb_vec_init(ws->n_cosets);
    ws->um        = _acb_vec_init(ws->n_cosets);
    ws->fwht_a    = _acb_vec_init(ws->n_cosets);
    ws->fwht_b    = _acb_vec_init(ws->n_cosets);
    ws->mu0       = (mag_ptr)malloc((size_t)ws->n_cosets * sizeof(mag_struct));
    ws->mum       = (mag_ptr)malloc((size_t)ws->n_cosets * sizeof(mag_struct));
    ws->suf_mag   = (mag_ptr)malloc((size_t)(ws->n_cosets + 1) * sizeof(mag_struct));
    ws->ord       = (slong *)malloc((size_t)ws->n_cosets * sizeof(slong));
    ws->eL_si     = (slong *)malloc((size_t)ws->n_cosets * sizeof(slong));
    ws->eR_si     = (slong *)malloc((size_t)ws->n_cosets * sizeof(slong));
    ws->eo_si     = (slong *)malloc((size_t)ws->n_cosets * sizeof(slong));
    ws->eR_desc   = (slong *)malloc((size_t)ws->n_cosets * sizeof(slong));
    s1_dball_ws_init(&ws->dws, ws->n_cosets, 1);
    s1_aux_ws_init(&ws->aws, ws->n_cosets, J_cap, n_act, is_unshifted_z);
    for (slong c = 0; c < ws->n_cosets; c++) {
        mag_init(ws->mu0 + c);
        mag_init(ws->mum + c);
        mag_init(ws->suf_mag + c);
    }
    mag_init(ws->suf_mag + ws->n_cosets);
}

static void aux_s1_ws_clear(aux_s1_ws_t *ws)
{
    for (int m = 0; m < ws->n_all_m; m++) {
        if (ws->e_tab[m])   _fmpz_vec_clear(ws->e_tab[m], ws->J_cap * ws->n_cosets);
        if (ws->m_tab[m])   _acb_vec_clear(ws->m_tab[m], ws->J_cap * ws->n_cosets);
        if (ws->inv_tab[m]) _acb_vec_clear(ws->inv_tab[m], ws->J_cap * ws->n_cosets);
    }
    for (int k = 0; k < ws->n_act; k++) {
        _acb_vec_clear(ws->cur_m[k], ws->n_cosets);
        _acb_vec_clear(ws->nxt_m[k], ws->n_cosets);
    }
    _acb_vec_clear(ws->g1_top_p1, ws->n_cosets);
    _acb_vec_clear(ws->cur_0, ws->n_cosets);
    _acb_vec_clear(ws->G_tmp, ws->n_cosets);
    _acb_vec_clear(ws->u0, ws->n_cosets);
    _acb_vec_clear(ws->um, ws->n_cosets);
    _acb_vec_clear(ws->fwht_a, ws->n_cosets);
    _acb_vec_clear(ws->fwht_b, ws->n_cosets);
    for (slong c = 0; c < ws->n_cosets; c++) {
        mag_clear(ws->mu0 + c);
        mag_clear(ws->mum + c);
        mag_clear(ws->suf_mag + c);
    }
    mag_clear(ws->suf_mag + ws->n_cosets);
    free(ws->mu0); free(ws->mum); free(ws->suf_mag); free(ws->ord);
    free(ws->eL_si); free(ws->eR_si); free(ws->eo_si); free(ws->eR_desc);
    s1_dball_ws_clear(&ws->dws);
    s1_aux_ws_clear(&ws->aws);
    memset(ws, 0, sizeof(*ws));
}

/* Sort ord[0..n-1] in descending order of fmpz exponent array e[c] (all e[c] <= 0). */
static void aux_sort_desc_exp(slong *ord, const fmpz *e, slong n)
{
    for (slong i = 0; i < n; i++) ord[i] = i;
    /* Shell sort (fast, zero recursion/heap, O(n log n) for n <= 65536) */
    for (slong gap = n >> 1; gap > 0; gap >>= 1) {
        for (slong i = gap; i < n; i++) {
            slong tmp = ord[i];
            slong j = i;
            while (j >= gap && fmpz_cmp(e + ord[j - gap], e + tmp) < 0) {
                ord[j] = ord[j - gap];
                j -= gap;
            }
            ord[j] = tmp;
        }
    }
}

/* Exact check if FWHT is eligible & accuracy-safe for XOR-convolution:
 * Since inputs (g_L, g_R) carry `prec`-bit Arb balls, FWHT mixes a `2^{-prec}` error
 * across cosets, losing `max_neg + s` bits on the smallest coset. Therefore:
 *   - In Stage 1 (allow_loss > 0), require max_neg + s + 28 <= prec (leaves >= 28 certified bits).
 *   - In Stage 2 (allow_loss == 0), require max_neg == 0 (never erode Stage-2 B-bit guard;
 *     note Stage 2 doubling already uses doubling.c's padded FWHT). */
static slong aux_fwht_pick_prec(
    const fmpz *e_L, const fmpz *e_R, const fmpz *e_den,
    slong s, slong n_cosets, slong prec, int allow_loss)
{
    if (s < 5 || !allow_loss) return 0;
    slong max_neg = 0;
    for (slong c = 0; c < n_cosets; c++) {
        if (!fmpz_fits_si(e_den + c) || !fmpz_fits_si(e_L + c) || !fmpz_fits_si(e_R + c))
            return 0;
        slong ed = -fmpz_get_si(e_den + c);
        slong el = -fmpz_get_si(e_L + c);
        slong er = -fmpz_get_si(e_R + c);
        if (ed > max_neg) max_neg = ed;
        if (el > max_neg) max_neg = el;
        if (er > max_neg) max_neg = er;
    }
    if (max_neg + s + 32 > prec) return 0;
    slong P_fwht = prec + max_neg + s + 16;
    double pf = (double)P_fwht;
    double pj = (double)prec;
    if ((double)s * pf * log2(pf) < 0.45 * (double)n_cosets * pj * log2(pj))
        return P_fwht;
    return 0;
}

/* Real-scale cached-exp Stage-2 recovery of:
 *   g_tgt[a] = (1 / g_den[a]) * sum_c exp(-pi * 2^j * Gamma_{a,c}) * g_L[c] * g_R[a^c]
 * using pre-stepped (e_L, m_L), (e_R, m_R) at level j+1 and (e_T, m_T), (e_D, m_D) at level j.
 * Includes certified low-scale FWHT (s >= 5) and sorted suffix-sum tropical-slack sparse pruning! */
static int aux_addition_div_cached_real(
    acb_ptr g_tgt_out,
    acb_srcptr g_L,
    acb_srcptr g_R,
    acb_srcptr g_den,
    const fmpz *e_L, arb_srcptr m_L,
    const fmpz *e_R, arb_srcptr m_R,
    const fmpz *e_T, arb_srcptr m_T,
    const fmpz *e_D, arb_srcptr m_D,
    int symmetric_LR,
    slong s,
    slong prec,
    theta_doubling_stats_t *stats)
{
    const slong n_cosets = WORD(1) << s;
    for (slong a = 0; a < n_cosets; a++) {
        if (acb_contains_zero(g_den + a))
            return -2;
    }

    acb_ptr u_L = _acb_vec_init(n_cosets);
    acb_ptr u_R = symmetric_LR ? u_L : _acb_vec_init(n_cosets);
    mag_ptr mag_L = (mag_ptr)malloc((size_t)n_cosets * sizeof(mag_struct));
    mag_ptr mag_R = symmetric_LR ? mag_L : (mag_ptr)malloc((size_t)n_cosets * sizeof(mag_struct));
    if (!mag_L || (!symmetric_LR && !mag_R)) {
        free(mag_L);
        if (!symmetric_LR) free(mag_R);
        _acb_vec_clear(u_L, n_cosets);
        if (!symmetric_LR) _acb_vec_clear(u_R, n_cosets);
        return -1;
    }
    for (slong c = 0; c < n_cosets; c++) {
        mag_init(mag_L + c);
        if (!symmetric_LR) mag_init(mag_R + c);
    }
    fmpz *e_TD = _fmpz_vec_init(n_cosets);
    arb_ptr inv_mTD = _arb_vec_init(n_cosets);

    #pragma omp parallel for schedule(static) num_threads(aux_clamp_threads(n_cosets)) if (!omp_in_parallel() && (n_cosets >= 16 || prec >= 4096))
    for (slong c = 0; c < n_cosets; c++) {
        arb_t mc, mtd;
        arb_init(mc); arb_init(mtd);

        arb_set_round(mc, m_L + c, prec);
        acb_mul_arb(u_L + c, g_L + c, mc, prec);
        acb_get_mag(mag_L + c, u_L + c);

        if (!symmetric_LR) {
            arb_set_round(mc, m_R + c, prec);
            acb_mul_arb(u_R + c, g_R + c, mc, prec);
            acb_get_mag(mag_R + c, u_R + c);
        }

        fmpz_add(e_TD + c, e_T + c, e_D + c);
        arb_mul(mtd, m_T + c, m_D + c, prec);
        arb_inv(inv_mTD + c, mtd, prec);

        arb_clear(mc); arb_clear(mtd);
    }

    int div_ok = 1;

    /* Tier 2: Certified Low-Scale FWHT (Stage 2 keeps allow_loss=0 to protect B-bit guard) */
    slong P_fwht = aux_fwht_pick_prec(e_L, e_R, e_TD, s, n_cosets, prec, 0);
    if (P_fwht > 0) {
        acb_ptr A = _acb_vec_init(n_cosets);
        acb_ptr B = symmetric_LR ? A : _acb_vec_init(n_cosets);
        for (slong c = 0; c < n_cosets; c++) {
            acb_mul_arb(A + c, g_L + c, m_L + c, P_fwht);
            acb_mul_2exp_fmpz(A + c, A + c, e_L + c);
            if (!symmetric_LR) {
                acb_mul_arb(B + c, g_R + c, m_R + c, P_fwht);
                acb_mul_2exp_fmpz(B + c, B + c, e_R + c);
            }
        }
        aux_fwht_acb(A, s, P_fwht);
        if (!symmetric_LR) aux_fwht_acb(B, s, P_fwht);
        for (slong c = 0; c < n_cosets; c++) {
            if (symmetric_LR) acb_sqr(A + c, A + c, P_fwht);
            else acb_mul(A + c, A + c, B + c, P_fwht);
        }
        aux_fwht_acb(A, s, P_fwht);
        fmpz_t neg_e;
        fmpz_init(neg_e);
        for (slong a = 0; a < n_cosets; a++) {
            acb_mul_2exp_si(A + a, A + a, -s);
            fmpz_neg(neg_e, e_TD + a);
            acb_mul_2exp_fmpz(A + a, A + a, neg_e);
            acb_mul_arb(A + a, A + a, inv_mTD + a, prec);
            acb_div(g_tgt_out + a, A + a, g_den + a, prec);
            if (!acb_is_finite(g_tgt_out + a)) div_ok = 0;
        }
        fmpz_clear(neg_e);
        _acb_vec_clear(A, n_cosets);
        if (!symmetric_LR) _acb_vec_clear(B, n_cosets);
        if (stats != NULL) stats->fwht_calls++;
    } else {
        /* Tier 3: Sorted suffix-sum tropical-slack sparse XOR convolution */
        slong *ord = (slong *)malloc((size_t)n_cosets * sizeof(slong));
        mag_ptr suf_R = (mag_ptr)malloc((size_t)(n_cosets + 1) * sizeof(mag_struct));
        if (!ord || !suf_R) {
            free(ord); free(suf_R);
            for (slong c = 0; c < n_cosets; c++) {
                mag_clear(mag_L + c);
                if (!symmetric_LR) mag_clear(mag_R + c);
            }
            free(mag_L);
            if (!symmetric_LR) free(mag_R);
            _fmpz_vec_clear(e_TD, n_cosets);
            _arb_vec_clear(inv_mTD, n_cosets);
            _acb_vec_clear(u_L, n_cosets);
            if (!symmetric_LR) _acb_vec_clear(u_R, n_cosets);
            return -1;
        }
        for (slong p = 0; p <= n_cosets; p++) mag_init(suf_R + p);
        aux_sort_desc_exp(ord, e_R, n_cosets);

        mag_t max_magL, tmp_m;
        fmpz_t max_eL;
        mag_init(max_magL); mag_init(tmp_m);
        fmpz_init(max_eL);
        mag_zero(max_magL);
        fmpz_set(max_eL, e_L);
        for (slong c = 0; c < n_cosets; c++) {
            mag_max(max_magL, max_magL, mag_L + c);
            if (fmpz_cmp(e_L + c, max_eL) > 0) fmpz_set(max_eL, e_L + c);
        }

        mag_zero(suf_R + n_cosets);
        for (slong p = n_cosets - 1; p >= 0; p--) {
            slong c = ord[p];
            mag_set(tmp_m, mag_R + c);
            mag_mul_2exp_fmpz(tmp_m, tmp_m, e_R + c);
            mag_add(suf_R + p, suf_R + p + 1, tmp_m);
        }
        mag_clear(tmp_m);

        const slong skip_de = -(prec + 16);

        #pragma omp parallel for schedule(static) num_threads(aux_clamp_threads(n_cosets)) if (!omp_in_parallel() && (n_cosets >= 8 || prec >= 2048))
        for (slong a = 0; a < n_cosets; a++) {
            acb_t acc, prod;
            fmpz_t de, thresh, tail_sh;
            mag_t tail, p_mag;
            acb_init(acc); acb_init(prod);
            fmpz_init(de); fmpz_init(thresh); fmpz_init(tail_sh);
            mag_init(tail); mag_init(p_mag);

            acb_zero(acc);
            mag_zero(tail);
            /* e_L[c] <= max_eL => e_R[ca] < e_TD[a] - max_eL + skip_de => ALL q >= p have de < skip_de */
            fmpz_sub(thresh, e_TD + a, max_eL);
            fmpz_add_si(thresh, thresh, skip_de);
            fmpz_sub(tail_sh, max_eL, e_TD + a);

            for (slong p = 0; p < n_cosets; p++) {
                slong ca = ord[p];
                if (fmpz_cmp(e_R + ca, thresh) < 0) {
                    mag_mul(p_mag, max_magL, suf_R + p);
                    mag_mul_2exp_fmpz(p_mag, p_mag, tail_sh);
                    mag_add(tail, tail, p_mag);
                    break;
                }
                slong c = ca ^ a;
                fmpz_add(de, e_L + c, e_R + ca);
                fmpz_sub(de, de, e_TD + a);

                if (fmpz_cmp_si(de, skip_de) < 0) {
                    mag_mul(p_mag, mag_L + c, mag_R + ca);
                    mag_mul_2exp_fmpz(p_mag, p_mag, de);
                    mag_add(tail, tail, p_mag);
                    continue;
                }

                acb_mul(prod, u_L + c, u_R + ca, prec);
                acb_mul_2exp_fmpz(prod, prod, de);
                acb_add(acc, acc, prod, prec);
            }

            if (!mag_is_zero(tail))
                acb_add_error_mag(acc, tail);

            acb_mul_arb(acc, acc, inv_mTD + a, prec);
            acb_div(g_tgt_out + a, acc, g_den + a, prec);
            if (!acb_is_finite(g_tgt_out + a)) {
                #pragma omp atomic write
                div_ok = 0;
            }

            acb_clear(acc); acb_clear(prod);
            fmpz_clear(de); fmpz_clear(thresh); fmpz_clear(tail_sh);
            mag_clear(tail); mag_clear(p_mag);
        }

        fmpz_clear(max_eL);
        mag_clear(max_magL);
        for (slong p = 0; p <= n_cosets; p++) mag_clear(suf_R + p);
        free(suf_R);
        free(ord);
        if (stats != NULL) stats->ldexp_calls++;
    }

    for (slong c = 0; c < n_cosets; c++) {
        mag_clear(mag_L + c);
        if (!symmetric_LR) mag_clear(mag_R + c);
    }
    free(mag_L);
    if (!symmetric_LR) {
        free(mag_R);
        _acb_vec_clear(u_R, n_cosets);
    }
    _acb_vec_clear(u_L, n_cosets);
    _fmpz_vec_clear(e_TD, n_cosets);
    _arb_vec_clear(inv_mTD, n_cosets);

    return div_ok ? 0 : -3;
}

/* ============================================================================
 * Stage 1: Pure-Arb Single-Circle Streaming Discrete Poisson-Cauchy
 *          on the Shifted Auxiliary Points m in active_ms (ZERO sqrt at z = 0)
 * ============================================================================ */

typedef struct {
    slong s;
    slong n_cosets;
    int is_unshifted_z;
    int n_active;            /* 2 if unshifted ({1, 2}), 4 if shifted ({1, 2, 4, 5}) */
    int active_ms[4];        /* maps slot idx 0..n_active-1 -> m in {1, 2, 4, 5} */
    const fmpq *d_by_m[6];   /* exact d_a(Y_red; t_m) for m = 0..5 */
    const fmpq *gap_per_m[6];/* per-coset gap_z for active m */
    fmpq_t d_max_by_m[6];
    fmpq_t gap_by_m[6];
    fmpq_t delta_min;        /* min_{m in active_ms} gap_z(m) */
    fmpq_t lam1_sq;
    fmpq *qX_by_slot[4];     /* exact rational leading phase for each active slot */
    const fmpz_mat_struct *v0_den_doubled; /* optional: 2*v_*(a; t_den) for all-4^s j=0 leading terms */
    slong max_d_bits;
    slong L_bits;
    slong B_bits;
} aux_ctx_t;

static slong aux_max_fmpq_bits(const fmpq *vec, slong n)
{
    slong mx = 1;
    for (slong i = 0; i < n; i++) {
        if (!fmpq_is_zero(vec + i)) {
            slong b = (slong)fmpz_bits(fmpq_numref(vec + i)) -
                      (slong)fmpz_bits(fmpq_denref(vec + i)) + 2;
            if (b > mx) mx = b;
        }
    }
    return mx;
}

/* Normalize 2^e * m so |m| stays near [1/2, 2) without overflow/underflow. */
static void aux_normalize_acb_2exp(fmpz_t e, acb_t m)
{
    if (acb_is_zero(m)) return;
    mag_t mg;
    mag_init(mg);
    acb_get_mag(mg, m);
    if (!mag_is_special(mg)) {
        fmpz_t sh;
        fmpz_init(sh);
        fmpz_set(sh, MAG_EXPREF(mg));
        /* MAG_EXP is ceil(log2(|m|)); shift by (sh - 1) so |m| in [1/2, 2] */
        fmpz_sub_ui(sh, sh, 1);
        if (!fmpz_is_zero(sh) && fmpz_fits_si(sh)) {
            slong s_val = fmpz_get_si(sh);
            acb_mul_2exp_si(m, m, -s_val);
            fmpz_add_si(e, e, s_val);
        }
        fmpz_clear(sh);
    }
    mag_clear(mg);
}

/* Precomputed complex-scale exponential table for one circle point tau_w:
 *   e_tab[m][j * n_cosets + c], m_tab[m][j * n_cosets + c], inv_tab[m][j * n_cosets + c]
 *   representing exp(-pi * 2^j * tau_w * d_m[c]) = 2^{e} * m for j = 0..J_cap-1,
 *   built via ONE exp() at j = 0 and O(J_cap * 2^s) bottom-up acb_sqr() squarings! */
static void aux_build_complex_exp_table(
    fmpz **e_tab,
    acb_ptr *m_tab,
    acb_ptr *inv_tab,
    const aux_ctx_t *ctx,
    const acb_t tau_w,
    slong J_cap,
    slong prec)
{
    const slong n_cosets = ctx->n_cosets;
    const int n_all_m = ctx->is_unshifted_z ? 3 : 6;

    mag_t tm;
    mag_init(tm);
    acb_get_mag(tm, tau_w);
    double td = mag_get_d(tm);
    mag_clear(tm);
    slong tau_bits = (td > 1.0 && isfinite(td)) ? (slong)ceil(log2(td)) : 1;
    const slong pre_prec = prec + ctx->max_d_bits + tau_bits + J_cap + 40;
    const slong sq_prec = prec + J_cap + 16;

    arb_t pi_val, ln2_val, pi_over_ln2;
    arb_init(pi_val); arb_init(ln2_val); arb_init(pi_over_ln2);
    arb_const_pi(pi_val, pre_prec);
    arb_const_log2(ln2_val, pre_prec);
    arb_div(pi_over_ln2, pi_val, ln2_val, pre_prec);

    for (int m = 0; m < n_all_m; m++) {
        if (!ctx->is_unshifted_z && m == 3) continue; /* m = 3 not needed in Stage 1 */
        const fmpq *dm = ctx->d_by_m[m];
        for (slong c = 0; c < n_cosets; c++) {
            aux_factor_exp_complex(
                e_tab[m] + c, m_tab[m] + c, tau_w, dm + c,
                pi_val, ln2_val, pi_over_ln2, pre_prec, sq_prec);
            aux_normalize_acb_2exp(e_tab[m] + c, m_tab[m] + c);
            acb_inv(inv_tab[m] + c, m_tab[m] + c, prec);

            for (slong j = 1; j < J_cap; j++) {
                slong prev = (j - 1) * n_cosets + c;
                slong cur  = j * n_cosets + c;
                fmpz_mul_2exp(e_tab[m] + cur, e_tab[m] + prev, 1);
                acb_sqr(m_tab[m] + cur, m_tab[m] + prev, sq_prec);
                aux_normalize_acb_2exp(e_tab[m] + cur, m_tab[m] + cur);
                acb_inv(inv_tab[m] + cur, m_tab[m] + cur, prec);
            }
        }
    }

    arb_clear(pi_val); arb_clear(ln2_val); arb_clear(pi_over_ln2);
}

/* Fast 4-tier sub-2^{2s} table-backed complex doubling (using reusable workspace `ws`):
 *   Tier 1: Parallelogram-gap O(2^s) collapse when (pi/2)*Re(tau_lvl)*gap >= (prec+s+20)*ln(2)
 *   Tier 2: Certified low-scale FWHT O(s * 2^s) when s >= 5 and spread is moderate
 *   Tier 3: Sorted suffix-sum tropical-slack sparse XOR convolution */
static void aux_doubling_from_table(
    acb_ptr G_out,
    acb_srcptr g0,
    acb_srcptr gm,
    const fmpq_t gap_m,
    const acb_t tau_lvl,
    const fmpz *e0, acb_srcptr m0,
    const fmpz *em, acb_srcptr mm, acb_srcptr inv_mm,
    aux_s1_ws_t *ws,
    slong prec,
    theta_doubling_stats_t *stats)
{
    const slong s = ws->s;
    const slong n_cosets = ws->n_cosets;

    /* Tier 1: Exact O(2^s) parallelogram-gap collapse */
    if (gap_m != NULL &&
        theta_doubling_gap_collapse_batch(G_out, g0, gm, gap_m, tau_lvl, s, 1, prec, stats) == 0) {
        return;
    }

    /* Tier 2: Certified Low-Scale FWHT in O(s * 2^s) for s >= 5 (safe spread) */
    slong P_fwht = aux_fwht_pick_prec(em, e0, em, s, n_cosets, prec, 1);
    if (P_fwht > 0) {
        acb_ptr A = ws->fwht_a;
        acb_ptr B = ws->fwht_b;
        for (slong c = 0; c < n_cosets; c++) {
            acb_mul(A + c, mm + c, gm + c, P_fwht);
            acb_mul_2exp_fmpz(A + c, A + c, em + c);
            acb_mul(B + c, m0 + c, g0 + c, P_fwht);
            acb_mul_2exp_fmpz(B + c, B + c, e0 + c);
        }
        aux_fwht_acb(A, s, P_fwht);
        aux_fwht_acb(B, s, P_fwht);
        for (slong c = 0; c < n_cosets; c++)
            acb_mul(A + c, A + c, B + c, P_fwht);
        aux_fwht_acb(A, s, P_fwht);
        fmpz_t neg_e;
        fmpz_init(neg_e);
        for (slong a = 0; a < n_cosets; a++) {
            acb_mul_2exp_si(A + a, A + a, -s);
            fmpz_neg(neg_e, em + a);
            acb_mul_2exp_fmpz(A + a, A + a, neg_e);
            acb_mul(G_out + a, A + a, inv_mm + a, prec);
        }
        fmpz_clear(neg_e);
        if (stats != NULL) stats->fwht_calls++;
        return;
    }

    /* Tier 3: Sorted suffix-sum tropical-slack sparse XOR convolution */
    acb_ptr u0 = ws->u0;
    acb_ptr um = ws->um;
    mag_ptr mu0 = ws->mu0;
    mag_ptr mum = ws->mum;
    mag_ptr suf = ws->suf_mag;
    slong *ord = ws->ord;

    mag_t max_mum, tmp_m;
    fmpz_t max_em;
    mag_init(max_mum); mag_init(tmp_m);
    fmpz_init(max_em);
    mag_zero(max_mum);
    fmpz_set(max_em, em);
    for (slong c = 0; c < n_cosets; c++) {
        acb_mul(u0 + c, m0 + c, g0 + c, prec);
        acb_mul(um + c, mm + c, gm + c, prec);
        acb_get_mag(mu0 + c, u0 + c);
        acb_get_mag(mum + c, um + c);
        mag_max(max_mum, max_mum, mum + c);
        if (fmpz_cmp(em + c, max_em) > 0) fmpz_set(max_em, em + c);
    }

    aux_sort_desc_exp(ord, e0, n_cosets);

    /* Certified AVX-512 double-ball Stage-1 fast path for prec <= 64, s >= 3 */
    if (prec <= 64 && n_cosets >= 8) {
        int fits_si = 1;
        slong max_em_si = -1000000000L;
        for (slong c = 0; c < n_cosets; c++) {
            if (fmpz_bits(em + c) > 50 || fmpz_bits(e0 + c) > 50) { fits_si = 0; break; }
            slong emv = fmpz_get_si(em + c);
            slong e0v = fmpz_get_si(e0 + c);
            ws->eL_si[c] = emv;
            ws->eR_si[c] = e0v;
            if (emv > max_em_si) max_em_si = emv;
        }
        if (fits_si) {
            for (slong p = 0; p < n_cosets; p++)
                ws->eR_desc[p] = ws->eR_si[ord[p]];
            /* Try certified AVX-512 1-band FWHT first for s >= 5 */
            if (s >= 5 && s1_fast_fwht_doubling(G_out, u0, um, inv_mm, ws->eR_si, ws->eL_si, s, 20, prec, &ws->dws)) {
                fmpz_clear(max_em); mag_clear(max_mum); mag_clear(tmp_m);
                if (stats != NULL) stats->fwht_calls++;
                return;
            }
            if (s1_fast_xor_conv_general(
                    G_out, um, u0, inv_mm, ws->eL_si, ws->eR_si, ws->eL_si,
                    ord, ws->eR_desc, max_em_si, 0, -(prec + 16),
                    n_cosets, prec, &ws->dws, NULL)) {
                fmpz_clear(max_em); mag_clear(max_mum); mag_clear(tmp_m);
                if (stats != NULL) stats->ldexp_calls++;
                return;
            }
        }
    }

    mag_zero(suf + n_cosets);
    for (slong p = n_cosets - 1; p >= 0; p--) {
        slong k = ord[p];
        mag_set(tmp_m, mu0 + k);
        mag_mul_2exp_fmpz(tmp_m, tmp_m, e0 + k);
        mag_add(suf + p, suf + p + 1, tmp_m);
    }

    const slong skip_de = -(prec + 16);
    acb_t acc, prod;
    fmpz_t de, thresh, tail_sh;
    mag_t tail, pm;
    acb_init(acc); acb_init(prod);
    fmpz_init(de); fmpz_init(thresh); fmpz_init(tail_sh);
    mag_init(tail); mag_init(pm);

    for (slong a = 0; a < n_cosets; a++) {
        acb_zero(acc);
        mag_zero(tail);
        fmpz_sub(thresh, em + a, max_em);
        fmpz_add_si(thresh, thresh, skip_de);
        fmpz_sub(tail_sh, max_em, em + a);
        for (slong p = 0; p < n_cosets; p++) {
            slong ca = ord[p];
            if (fmpz_cmp(e0 + ca, thresh) < 0) {
                mag_mul(pm, max_mum, suf + p);
                mag_mul_2exp_fmpz(pm, pm, tail_sh);
                mag_add(tail, tail, pm);
                break;
            }
            slong c = ca ^ a;
            fmpz_add(de, em + c, e0 + ca);
            fmpz_sub(de, de, em + a);
            if (fmpz_cmp_si(de, skip_de) < 0) {
                mag_mul(pm, mum + c, mu0 + ca);
                mag_mul_2exp_fmpz(pm, pm, de);
                mag_add(tail, tail, pm);
                continue;
            }
            acb_mul(prod, um + c, u0 + ca, prec);
            acb_mul_2exp_fmpz(prod, prod, de);
            acb_add(acc, acc, prod, prec);
        }
        if (!mag_is_zero(tail))
            acb_add_error_mag(acc, tail);
        acb_mul(G_out + a, acc, inv_mm + a, prec);
    }

    acb_clear(acc); acb_clear(prod);
    fmpz_clear(de); fmpz_clear(thresh); fmpz_clear(tail_sh); fmpz_clear(max_em);
    mag_clear(tail); mag_clear(pm);
    mag_clear(max_mum); mag_clear(tmp_m);
    if (stats != NULL) stats->ldexp_calls++;
}

/* Fast sub-2^{2s} table-backed algebraic recovery of g_{a,j}(0; tau_w) = N_{a,j}^{(0)} / g_{a,j}(2 z_t) */
static int aux_recover_g0_from_table(
    acb_ptr g0_out,
    acb_srcptr g1_hi,
    acb_srcptr g2_cur,
    const fmpz *e1_hi, acb_srcptr m1_hi,
    const fmpz *e0_cur, acb_srcptr inv_m0_cur,
    const fmpz *e2_cur, acb_srcptr inv_m2_cur,
    aux_s1_ws_t *ws,
    slong prec,
    theta_doubling_stats_t *stats)
{
    const slong s = ws->s;
    const slong n_cosets = ws->n_cosets;
    for (slong a = 0; a < n_cosets; a++) {
        if (acb_contains_zero(g2_cur + a))
            return -2;
    }

    fmpz *e02_vec = _fmpz_vec_init(n_cosets);
    for (slong a = 0; a < n_cosets; a++)
        fmpz_add(e02_vec + a, e0_cur + a, e2_cur + a);

    int ok = 1;
    slong P_fwht = aux_fwht_pick_prec(e1_hi, e1_hi, e02_vec, s, n_cosets, prec, 1);
    if (P_fwht > 0) {
        acb_ptr A = ws->fwht_a;
        for (slong c = 0; c < n_cosets; c++) {
            acb_mul(A + c, m1_hi + c, g1_hi + c, P_fwht);
            acb_mul_2exp_fmpz(A + c, A + c, e1_hi + c);
        }
        aux_fwht_acb(A, s, P_fwht);
        for (slong c = 0; c < n_cosets; c++)
            acb_sqr(A + c, A + c, P_fwht);
        aux_fwht_acb(A, s, P_fwht);
        acb_t inv02;
        fmpz_t neg_e;
        acb_init(inv02); fmpz_init(neg_e);
        for (slong a = 0; a < n_cosets; a++) {
            acb_mul_2exp_si(A + a, A + a, -s);
            fmpz_neg(neg_e, e02_vec + a);
            acb_mul_2exp_fmpz(A + a, A + a, neg_e);
            acb_mul(inv02, inv_m0_cur + a, inv_m2_cur + a, prec);
            acb_mul(A + a, A + a, inv02, prec);
            acb_div(g0_out + a, A + a, g2_cur + a, prec);
            if (!acb_is_finite(g0_out + a)) ok = 0;
        }
        acb_clear(inv02); fmpz_clear(neg_e);
        _fmpz_vec_clear(e02_vec, n_cosets);
        if (stats != NULL) stats->fwht_calls++;
        return ok ? 0 : -3;
    }

    acb_ptr u1 = ws->u0;
    mag_ptr mu1 = ws->mu0;
    mag_ptr suf = ws->suf_mag;
    slong *ord = ws->ord;

    mag_t max_mu1, tmp_m;
    fmpz_t max_e1;
    mag_init(max_mu1); mag_init(tmp_m);
    fmpz_init(max_e1);
    mag_zero(max_mu1);
    fmpz_set(max_e1, e1_hi);
    for (slong c = 0; c < n_cosets; c++) {
        acb_mul(u1 + c, m1_hi + c, g1_hi + c, prec);
        acb_get_mag(mu1 + c, u1 + c);
        mag_max(max_mu1, max_mu1, mu1 + c);
        if (fmpz_cmp(e1_hi + c, max_e1) > 0) fmpz_set(max_e1, e1_hi + c);
    }

    aux_sort_desc_exp(ord, e1_hi, n_cosets);

    /* Certified AVX-512 double-ball Stage-1 g0-recovery fast path for prec <= 64, s >= 3 */
    if (prec <= 64 && n_cosets >= 8) {
        int fits_si = 1;
        slong max_e1_si = -1000000000L;
        for (slong c = 0; c < n_cosets; c++) {
            if (fmpz_bits(e1_hi + c) > 50 || fmpz_bits(e02_vec + c) > 50) { fits_si = 0; break; }
            slong e1v = fmpz_get_si(e1_hi + c);
            ws->eL_si[c] = e1v;
            ws->eo_si[c] = fmpz_get_si(e02_vec + c);
            if (e1v > max_e1_si) max_e1_si = e1v;
        }
        if (fits_si) {
            for (slong p = 0; p < n_cosets; p++)
                ws->eR_desc[p] = ws->eL_si[ord[p]];
            if (s1_fast_xor_conv_general(
                    ws->fwht_a, u1, u1, NULL, ws->eL_si, ws->eL_si, ws->eo_si,
                    ord, ws->eR_desc, max_e1_si, 1, -(prec + 16),
                    n_cosets, prec, &ws->dws, NULL)) {
                acb_t inv02;
                acb_init(inv02);
                for (slong a = 0; a < n_cosets; a++) {
                    acb_mul(inv02, inv_m0_cur + a, inv_m2_cur + a, prec);
                    acb_mul(ws->fwht_a + a, ws->fwht_a + a, inv02, prec);
                    acb_div(g0_out + a, ws->fwht_a + a, g2_cur + a, prec);
                    if (!acb_is_finite(g0_out + a)) ok = 0;
                }
                acb_clear(inv02);
                fmpz_clear(max_e1); mag_clear(max_mu1); mag_clear(tmp_m);
                _fmpz_vec_clear(e02_vec, n_cosets);
                if (stats != NULL) stats->ldexp_calls++;
                return ok ? 0 : -3;
            }
        }
    }

    mag_zero(suf + n_cosets);
    for (slong p = n_cosets - 1; p >= 0; p--) {
        slong c = ord[p];
        mag_set(tmp_m, mu1 + c);
        mag_mul_2exp_fmpz(tmp_m, tmp_m, e1_hi + c);
        mag_add(suf + p, suf + p + 1, tmp_m);
    }

    const slong skip_de = -(prec + 16);
    acb_t acc, prod, inv02;
    fmpz_t de, thresh, tail_sh;
    mag_t tail, pm;
    acb_init(acc); acb_init(prod); acb_init(inv02);
    fmpz_init(de); fmpz_init(thresh); fmpz_init(tail_sh);
    mag_init(tail); mag_init(pm);

    for (slong a = 0; a < n_cosets; a++) {
        acb_zero(acc);
        mag_zero(tail);
        fmpz_sub(thresh, e02_vec + a, max_e1);
        fmpz_add_si(thresh, thresh, skip_de);
        fmpz_sub(tail_sh, max_e1, e02_vec + a);
        for (slong p = 0; p < n_cosets; p++) {
            slong c = ord[p];
            if (fmpz_cmp(e1_hi + c, thresh) < 0) {
                mag_mul(pm, max_mu1, suf + p);
                mag_mul_2exp_fmpz(pm, pm, tail_sh);
                mag_add(tail, tail, pm);
                break;
            }
            slong ca = c ^ a;
            fmpz_add(de, e1_hi + c, e1_hi + ca);
            fmpz_sub(de, de, e02_vec + a);
            if (fmpz_cmp_si(de, skip_de) < 0) {
                mag_mul(pm, mu1 + c, mu1 + ca);
                mag_mul_2exp_fmpz(pm, pm, de);
                mag_add(tail, tail, pm);
                continue;
            }
            acb_mul(prod, u1 + c, u1 + ca, prec);
            acb_mul_2exp_fmpz(prod, prod, de);
            acb_add(acc, acc, prod, prec);
        }
        if (!mag_is_zero(tail))
            acb_add_error_mag(acc, tail);
        acb_mul(inv02, inv_m0_cur + a, inv_m2_cur + a, prec);
        acb_mul(acc, acc, inv02, prec);
        acb_div(g0_out + a, acc, g2_cur + a, prec);
        if (!acb_is_finite(g0_out + a)) ok = 0;
    }

    acb_clear(acc); acb_clear(prod); acb_clear(inv02);
    fmpz_clear(de); fmpz_clear(thresh); fmpz_clear(tail_sh); fmpz_clear(max_e1);
    mag_clear(tail); mag_clear(pm);
    mag_clear(max_mu1); mag_clear(tmp_m);
    _fmpz_vec_clear(e02_vec, n_cosets);
    if (stats != NULL) stats->ldexp_calls++;
    return ok ? 0 : -3;
}

/* Exact shifted leading terms at j = 0 for all 4^s characteristics (a, b) of the denominator slot:
 *   h_{a, b} = i^{(v0_den_doubled[a] . b) mod 4} * exp(i * pi * qX_den[a]). */
static void aux_eval_leading_all_den_j0(
    acb_ptr h_all,
    const fmpq *qX_den,
    const fmpz_mat_struct *v_doubled,
    slong s,
    slong prec)
{
    const slong n_cosets = WORD(1) << s;
    acb_t base;
    fmpz_t dot2;
    acb_init(base);
    fmpz_init(dot2);
    for (slong a = 0; a < n_cosets; a++) {
        aux_eval_exp_i_pi_pow2(base, qX_den + a, 0, prec);
        for (slong b = 0; b < n_cosets; b++) {
            fmpz_zero(dot2);
            for (slong i = 0; i < s; i++) {
                if ((b >> i) & 1L)
                    fmpz_add(dot2, dot2, fmpz_mat_entry(v_doubled, a, i));
            }
            ulong r4 = fmpz_fdiv_ui(dot2, 4);
            slong idx = a * n_cosets + b;
            acb_set(h_all + idx, base);
            if (r4 == 1) acb_mul_onei(h_all + idx, h_all + idx);
            else if (r4 == 2) acb_neg(h_all + idx, h_all + idx);
            else if (r4 == 3) { acb_mul_onei(h_all + idx, h_all + idx); acb_neg(h_all + idx, h_all + idx); }
        }
    }
    fmpz_clear(dot2);
    acb_clear(base);
}

/* Table-backed Level-0 FWHT all-4^s denominator square duplication (Stage 1 complex scale):
 *   G_all[a * 2^s + b] = (-1)^{a.b} * sum_c (-1)^{c.b} * 2^{em[a^c]+e0[c]-em[a]} * (mm[a^c]*gm[a^c])*(m0[c]*g0[c]) * inv_mm[a] */
static void aux_level0_fwht_den_from_table(
    acb_ptr G_all_out,
    acb_srcptr g0_j1,
    acb_srcptr gden_j1,
    const fmpz *e0, acb_srcptr m0,
    const fmpz *em, acb_srcptr mm, acb_srcptr inv_mm,
    aux_s1_ws_t *ws,
    slong prec)
{
    const slong s = ws->s;
    const slong n_cosets = ws->n_cosets;
    acb_ptr u0 = ws->u0;
    acb_ptr um = ws->um;
    mag_ptr mu0 = ws->mu0;
    mag_ptr mum = ws->mum;
    acb_ptr row = ws->fwht_a;

    for (slong c = 0; c < n_cosets; c++) {
        acb_mul(u0 + c, m0 + c, g0_j1 + c, prec);
        acb_mul(um + c, mm + c, gden_j1 + c, prec);
        acb_get_mag(mu0 + c, u0 + c);
        acb_get_mag(mum + c, um + c);
    }

    const slong skip_de = -(prec + 16);
    fmpz_t de;
    mag_t tail, pm;
    fmpz_init(de);
    mag_init(tail); mag_init(pm);

    for (slong a = 0; a < n_cosets; a++) {
        mag_zero(tail);
        for (slong c = 0; c < n_cosets; c++) {
            slong ac = a ^ c;
            fmpz_add(de, em + ac, e0 + c);
            fmpz_sub(de, de, em + a);
            if (fmpz_cmp_si(de, skip_de) < 0) {
                acb_zero(row + c);
                mag_mul(pm, mum + ac, mu0 + c);
                mag_mul_2exp_fmpz(pm, pm, de);
                mag_add(tail, tail, pm);
            } else {
                acb_mul(row + c, um + ac, u0 + c, prec);
                acb_mul_2exp_fmpz(row + c, row + c, de);
            }
        }
        aux_fwht_acb(row, s, prec);
        acb_ptr dst = G_all_out + a * n_cosets;
        for (slong b = 0; b < n_cosets; b++) {
            if (!mag_is_zero(tail))
                acb_add_error_mag(row + b, tail);
            acb_mul(dst + b, row + b, inv_mm + a, prec);
            if (__builtin_popcountll((unsigned long long)(a & b)) & 1)
                acb_neg(dst + b, dst + b);
        }
    }

    fmpz_clear(de);
    mag_clear(tail); mag_clear(pm);
}

/* Compute exact single-point top-down 6-point ladder at complex scale `tau_w` (Re(tau_w) > 0).
 * Uses reusable workspace `ws` (ZERO per-point heap allocations inside the circle loop!).
 * Optional `g_all_den_out` / `G_all_den_out` (length 4^s) compute all-4^s j=0 denominators. */
static int aux_eval_point_topdown_ex(
    acb_ptr *g_out,          /* array of n_active ptrs, each (J_save + 1) * n_cosets, or NULL */
    acb_ptr *G_out,          /* array of n_active ptrs, each (J_act_save + 1) * n_cosets, or NULL */
    acb_ptr g_all_den_out,   /* length 4^s at j=0, or NULL */
    acb_ptr G_all_den_out,   /* length 4^s at j=0, or NULL */
    const aux_ctx_t *ctx,
    const acb_t tau_w,
    acb_ptr const *lock_hints, /* array of n_active ptrs, each (J_lock_max + 1) * n_cosets, or NULL */
    acb_srcptr lock_all_den,   /* length 4^s at j=0, or NULL */
    slong J_lock_max,
    slong J_save,
    slong J_act_save,
    slong j_top,
    slong prec,
    aux_s1_ws_t *ws_ext,
    const s1_aux_ctx_t *actx,
    const double *const *lh_re,
    const double *const *lh_im,
    const double *const *lh_rad,
    const double *lh_all_re,
    const double *lh_all_im,
    const double *lh_all_rad,
    theta_doubling_stats_t *stats)
{
    const slong s = ctx->s;
    const slong n_cosets = ctx->n_cosets;
    const int n_act = ctx->n_active;
    const slong J_cap = j_top + 2;

    if (!acb_is_finite(tau_w) || !arb_is_positive(acb_realref(tau_w)))
        return -1;

    /* Fast path: full-point certified AVX-512 Euclidean double-ball pass (zero Arb inside!) */
    if (prec <= 64 && actx != NULL && actx->valid && ws_ext != NULL &&
        ws_ext->aws.J_cap >= J_cap && actx->J_cap >= J_cap &&
        (lock_hints == NULL || lh_re != NULL) &&
        (lock_all_den == NULL || lh_all_re != NULL)) {
        arb_t tp1, ttop;
        arf_t ub_a;
        arb_init(tp1); arb_init(ttop); arf_init(ub_a);
        theta_top_tail_bound_arb(tp1, s, j_top + 1, acb_realref(tau_w), ctx->delta_min, ctx->lam1_sq, 64);
        theta_top_tail_bound_arb(ttop, s, j_top, acb_realref(tau_w), ctx->delta_min, ctx->lam1_sq, 64);
        arb_get_ubound_arf(ub_a, tp1, 64);
        double tp1_ub = arf_get_d(ub_a, ARF_RND_UP);
        arb_get_ubound_arf(ub_a, ttop, 64);
        double ttop_ub = arf_get_d(ub_a, ARF_RND_UP);

        double *tsave_ub = NULL;
        int tsave_alloc_ok = 1;
        if (g_out != NULL && J_save > j_top) {
            tsave_ub = (double *)calloc((size_t)(J_save + 1), sizeof(double));
            if (!tsave_ub) {
                tsave_alloc_ok = 0;
            } else {
                for (slong j = j_top + 1; j <= J_save; j++) {
                    theta_top_tail_bound_arb(ttop, s, j, acb_realref(tau_w), ctx->delta_min, ctx->lam1_sq, 64);
                    arb_get_ubound_arf(ub_a, ttop, 64);
                    tsave_ub[j] = arf_get_d(ub_a, ARF_RND_UP);
                }
            }
        }
        arb_clear(tp1); arb_clear(ttop); arf_clear(ub_a);

        int fast_ok = tsave_alloc_ok ? s1_fast_aux_eval_point(
            g_out, G_out, g_all_den_out, G_all_den_out,
            NULL, NULL, 0, NULL, NULL, NULL, 1.0, 0.0,
            NULL, NULL, NULL, NULL, NULL, NULL,
            actx, tau_w, tp1_ub, ttop_ub, tsave_ub,
            (lock_hints != NULL) ? lh_re  : NULL,
            (lock_hints != NULL) ? lh_im  : NULL,
            (lock_hints != NULL) ? lh_rad : NULL,
            (lock_all_den != NULL) ? lh_all_re  : NULL,
            (lock_all_den != NULL) ? lh_all_im  : NULL,
            (lock_all_den != NULL) ? lh_all_rad : NULL,
            J_lock_max, J_save, J_act_save, j_top, prec, &ws_ext->aws, stats) : 0;
        free(tsave_ub);
        if (fast_ok) return 0;
    }

    aux_s1_ws_t ws_local;
    aux_s1_ws_t *ws = ws_ext;
    int own_ws = (ws == NULL || ws->J_cap < J_cap);
    if (own_ws) {
        aux_s1_ws_init(&ws_local, s, n_act, ctx->is_unshifted_z, J_cap);
        ws = &ws_local;
    }

    aux_build_complex_exp_table(ws->e_tab, ws->m_tab, ws->inv_tab, ctx, tau_w, J_cap, prec);

    acb_ptr cur_m[4], nxt_m[4];
    for (int k = 0; k < n_act; k++) {
        cur_m[k] = ws->cur_m[k];
        nxt_m[k] = ws->nxt_m[k];
    }
    acb_ptr g1_top_p1 = ws->g1_top_p1;
    acb_ptr cur_0 = ws->cur_0;
    acb_ptr G_tmp = ws->G_tmp;

    arb_t tail_p1, tail_top;
    arb_init(tail_p1); arb_init(tail_top);
    theta_top_tail_bound_arb(tail_p1, s, j_top + 1, acb_realref(tau_w), ctx->delta_min, ctx->lam1_sq, 96);
    theta_top_tail_bound_arb(tail_top, s, j_top, acb_realref(tau_w), ctx->delta_min, ctx->lam1_sq, 96);

    int ok = arb_is_finite(tail_p1) && arb_is_finite(tail_top);

    /* Initialize level j_top + 1 (m = 1, slot 0) and level j_top (all active slots) */
    if (ok) {
        for (slong a = 0; a < n_cosets; a++) {
            aux_eval_exp_i_pi_pow2(g1_top_p1 + a, ctx->qX_by_slot[0] + a, j_top + 1, prec);
            acb_add_error_arb(g1_top_p1 + a, tail_p1);
        }
        for (int k = 0; k < n_act; k++) {
            for (slong a = 0; a < n_cosets; a++) {
                aux_eval_exp_i_pi_pow2(cur_m[k] + a, ctx->qX_by_slot[k] + a, j_top, prec);
                acb_add_error_arb(cur_m[k] + a, tail_top);
            }
            if (g_out != NULL && j_top <= J_save)
                _acb_vec_set(g_out[k] + j_top * n_cosets, cur_m[k], n_cosets);
        }
        if (g_out != NULL) {
            for (slong j = j_top + 1; j <= J_save; j++) {
                arb_t tj;
                arb_init(tj);
                theta_top_tail_bound_arb(tj, s, j, acb_realref(tau_w), ctx->delta_min, ctx->lam1_sq, 96);
                for (int k = 0; k < n_act; k++) {
                    for (slong a = 0; a < n_cosets; a++) {
                        aux_eval_exp_i_pi_pow2(g_out[k] + j * n_cosets + a, ctx->qX_by_slot[k] + a, j, prec);
                        acb_add_error_arb(g_out[k] + j * n_cosets + a, tj);
                    }
                }
                arb_clear(tj);
            }
        }
    }

    /* Recover g_{., j_top}(0; tau_w) algebraically */
    if (ok) {
        if (aux_recover_g0_from_table(
                cur_0, g1_top_p1, cur_m[1],
                ws->e_tab[1] + (j_top + 1) * n_cosets, ws->m_tab[1] + (j_top + 1) * n_cosets,
                ws->e_tab[0] + j_top * n_cosets,       ws->inv_tab[0] + j_top * n_cosets,
                ws->e_tab[2] + j_top * n_cosets,       ws->inv_tab[2] + j_top * n_cosets,
                ws, prec, stats) != 0) {
            ok = 0;
        }
    }

    /* Backward pass j = j_top - 1 down to 0 */
    acb_t lead_hint, tau_lvl;
    acb_init(lead_hint);
    acb_init(tau_lvl);

    for (slong j = j_top - 1; j >= 0 && ok; j--) {
        slong off_hi = (j + 1) * n_cosets;
        slong off_lo = j * n_cosets;
        acb_mul_2exp_si(tau_lvl, tau_w, j + 1);

        for (int k = 0; k < n_act && ok; k++) {
            int m_id = ctx->active_ms[k];
            aux_doubling_from_table(
                G_tmp, cur_0, cur_m[k],
                ctx->gap_by_m[m_id], tau_lvl,
                ws->e_tab[0] + off_hi, ws->m_tab[0] + off_hi,
                ws->e_tab[m_id] + off_hi, ws->m_tab[m_id] + off_hi, ws->inv_tab[m_id] + off_hi,
                ws, prec, stats);

            if (G_out != NULL && j <= J_act_save)
                _acb_vec_set(G_out[k] + j * n_cosets, G_tmp, n_cosets);

            for (slong a = 0; a < n_cosets; a++) {
                acb_srcptr h_ptr;
                if (lock_hints != NULL && j <= J_lock_max) {
                    h_ptr = lock_hints[k] + j * n_cosets + a;
                } else {
                    aux_eval_exp_i_pi_pow2(lead_hint, ctx->qX_by_slot[k] + a, j, 64);
                    h_ptr = lead_hint;
                }
                if (!aux_sqrt_lock(nxt_m[k] + a, G_tmp + a, h_ptr, 0, prec)) {
                    ok = 0;
                    break;
                }
            }
            if (ok && g_out != NULL && j <= J_save)
                _acb_vec_set(g_out[k] + j * n_cosets, nxt_m[k], n_cosets);
        }

        if (ok && j == 0 && (g_all_den_out != NULL || G_all_den_out != NULL)) {
            const int slot_den = ctx->is_unshifted_z ? 1 : 3;
            const int m_den    = ctx->active_ms[slot_den];
            const slong n_all  = n_cosets * n_cosets;
            acb_ptr G_all_buf = (G_all_den_out != NULL) ? G_all_den_out : _acb_vec_init(n_all);

            aux_level0_fwht_den_from_table(
                G_all_buf, cur_0, cur_m[slot_den],
                ws->e_tab[0] + off_hi, ws->m_tab[0] + off_hi,
                ws->e_tab[m_den] + off_hi, ws->m_tab[m_den] + off_hi, ws->inv_tab[m_den] + off_hi,
                ws, prec);

            if (g_all_den_out != NULL) {
                acb_ptr lead_all = NULL;
                if (lock_all_den == NULL) {
                    lead_all = _acb_vec_init(n_all);
                    aux_eval_leading_all_den_j0(lead_all, ctx->qX_by_slot[slot_den], ctx->v0_den_doubled, s, 64);
                }
                acb_srcptr lh_all = (lock_all_den != NULL) ? lock_all_den : lead_all;
                for (slong idx = 0; idx < n_all; idx++) {
                    if (!aux_sqrt_lock(g_all_den_out + idx, G_all_buf + idx, lh_all + idx, 0, prec)) {
                        ok = 0;
                        break;
                    }
                }
                if (lead_all != NULL) _acb_vec_clear(lead_all, n_all);
            }
            if (G_all_den_out == NULL) _acb_vec_clear(G_all_buf, n_all);
        }

        if (ok && j > 0) {
            if (aux_recover_g0_from_table(
                    cur_0, cur_m[0], nxt_m[1],
                    ws->e_tab[1] + off_hi, ws->m_tab[1] + off_hi,
                    ws->e_tab[0] + off_lo, ws->inv_tab[0] + off_lo,
                    ws->e_tab[2] + off_lo, ws->inv_tab[2] + off_lo,
                    ws, prec, stats) != 0) {
                ok = 0;
            }
        }

        for (int k = 0; k < n_act; k++) {
            acb_ptr sw = cur_m[k];
            cur_m[k] = nxt_m[k];
            nxt_m[k] = sw;
        }
    }

    acb_clear(lead_hint);
    acb_clear(tau_lvl);
    arb_clear(tail_p1); arb_clear(tail_top);
    if (own_ws) aux_s1_ws_clear(&ws_local);

    return ok ? 0 : -1;
}

/* Compute aliasing upper bound T_alias(M_j, r, N) = M_j * (r^N/(1-r) + r^{N+1}/((1-r)(1-r^N))) */
static void aux_compute_alias_ub(
    arb_t out,
    const arb_t M_j,
    const arb_t r_ratio,
    slong N_pts,
    slong prec)
{
    arb_t rN, rNp1, one_m_r, one_m_rN, t1, t2;
    arb_init(rN); arb_init(rNp1);
    arb_init(one_m_r); arb_init(one_m_rN);
    arb_init(t1); arb_init(t2);

    arb_pow_ui(rN, r_ratio, (ulong)N_pts, prec);
    arb_mul(rNp1, rN, r_ratio, prec);
    arb_one(one_m_r);
    arb_sub(one_m_r, one_m_r, r_ratio, prec);
    arb_one(one_m_rN);
    arb_sub(one_m_rN, one_m_rN, rN, prec);

    if (!arb_is_positive(one_m_r) || !arb_is_positive(one_m_rN)) {
        arb_pos_inf(out);
    } else {
        arb_div(t1, rN, one_m_r, prec);
        arb_mul(t2, one_m_r, one_m_rN, prec);
        arb_div(t2, rNp1, t2, prec);
        arb_add(out, t1, t2, prec);
        arb_mul(out, out, M_j, prec);
    }

    arb_clear(rN); arb_clear(rNp1);
    arb_clear(one_m_r); arb_clear(one_m_rN);
    arb_clear(t1); arb_clear(t2);
}

static void aux_fmpq_from_arf_exact(fmpq_t out, const arf_t a)
{
    if (!arf_is_finite(a)) {
        fmpq_zero(out);
        return;
    }
    arf_get_fmpq(out, a);
}

static void aux_fmpq_from_double_exact(fmpq_t out, double v)
{
    if (!isfinite(v)) {
        fmpq_zero(out);
        return;
    }
    arf_t a;
    arf_init(a);
    arf_set_d(a, v);
    arf_get_fmpq(out, a);
    arf_clear(a);
}

static int aux_trace_append_step(
    theta_cert_s1_trace_t *tr,
    const fmpq_t tcur_re, const fmpq_t tcur_im,
    const fmpq_t tnxt_re, const fmpq_t tnxt_im,
    const fmpq_t rho_q,   const fmpq_t delta_q,
    slong N_use, slong j_top, slong J_act_top, double max_ratio)
{
    if (!tr) return 0;
    if (tr->n_steps >= tr->cap_steps) {
        if (tr->cap_steps > (WORD_MAX / 2)) return -1;
        slong ncap = (tr->cap_steps > 0) ? (tr->cap_steps * 2) : 32;
        theta_cert_step_t *nb = (theta_cert_step_t *)realloc(tr->steps, (size_t)ncap * sizeof(theta_cert_step_t));
        if (!nb) return -1;
        tr->steps = nb;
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
    fmpq_set(st->rho, rho_q);
    fmpq_set(st->delta, delta_q);
    st->N_use = N_use;
    st->j_top = j_top;
    st->J_act_top = J_act_top;
    st->max_ratio = max_ratio;
    return 0;
}

/* Stage-1 Single-Circle Streaming Discrete Poisson-Cauchy Zero-Error Sign-Locking
 * on the shifted auxiliary points m in active_ms, with optional all-4^s j=0 denominator
 * sign-locking (`hints_all_den_out`, length 4^s) for O~(4^s) --all-chars! */
static int aux_stage1_stream_pc_ex(
    acb_ptr *hints_out,      /* array of n_active ptrs, each (J_seed + 1) * n_cosets */
    acb_ptr hints_all_den_out, /* length 4^s at j=0, or NULL */
    const aux_ctx_t *ctx,
    slong J_seed,
    slong J_init,
    slong P_sign,
    theta_stage1_cert_t *cert_out,
    theta_cert_s1_trace_t *trace_out,
    theta_doubling_stats_t *stats)
{
    const slong s = ctx->s;
    const slong n_cosets = ctx->n_cosets;
    const slong n_all = n_cosets * n_cosets;
    const int n_act = ctx->n_active;
    const int do_all = (hints_all_den_out != NULL);
    const int slot_den = ctx->is_unshifted_z ? 1 : 3;
    const slong S_len = (J_seed + 1) * n_cosets;
    const slong c_prec = (P_sign >= 64) ? P_sign : 64;

    if (trace_out != NULL) {
        theta_cert_s1_trace_reset(trace_out);
        trace_out->J_seed = J_seed;
        trace_out->J_init = J_init;
        trace_out->P_pc   = c_prec;
        fmpq_one(trace_out->tau_start_re);
        fmpq_mul_2exp(trace_out->tau_start_re, trace_out->tau_start_re, J_seed);
        fmpq_zero(trace_out->tau_start_im);
        fmpq_one(trace_out->tau_end_re);
        fmpq_zero(trace_out->tau_end_im);
    }

    acb_ptr hints_cur[4], hints_nxt[4], G_cur[4], G_nxt[4];
    arb_ptr D_bar[4];
    for (int k = 0; k < n_act; k++) {
        hints_cur[k] = _acb_vec_init(S_len);
        hints_nxt[k] = _acb_vec_init(S_len);
        G_cur[k]     = _acb_vec_init(S_len);
        G_nxt[k]     = _acb_vec_init(S_len);
        D_bar[k]     = _arb_vec_init(S_len);
    }
    acb_ptr hall_cur = do_all ? _acb_vec_init(n_all) : NULL;
    acb_ptr hall_nxt = do_all ? _acb_vec_init(n_all) : NULL;
    acb_ptr Gall_cur = do_all ? _acb_vec_init(n_all) : NULL;
    acb_ptr Gall_nxt = do_all ? _acb_vec_init(n_all) : NULL;
    arb_ptr Dall_bar = do_all ? _arb_vec_init(n_all) : NULL;

    /* Reusable workspace for main-thread center/advance evaluations */
    const slong ws_J_cap = J_init + 8;
    aux_s1_ws_t ws_main;
    aux_s1_ws_init(&ws_main, s, n_act, ctx->is_unshifted_z, ws_J_cap);

    /* Precomputed read-only AVX-512 Euclidean double-ball metadata (when c_prec <= 64, s >= 3) */
    s1_aux_ctx_t actx;
    memset(&actx, 0, sizeof(actx));
    double *lh_re[4]  = {NULL, NULL, NULL, NULL};
    double *lh_im[4]  = {NULL, NULL, NULL, NULL};
    double *lh_rad[4] = {NULL, NULL, NULL, NULL};
    double *lh_all_re = NULL, *lh_all_im = NULL, *lh_all_rad = NULL;
    double *Gc_re[4]  = {NULL, NULL, NULL, NULL};
    double *Gc_im[4]  = {NULL, NULL, NULL, NULL};
    double *Gc_rad[4] = {NULL, NULL, NULL, NULL};
    double *Gallc_re = NULL, *Gallc_im = NULL, *Gallc_rad = NULL;
    int lh_valid = 0;

    if (c_prec <= 64 && s >= 3) {
        acb_ptr lead_slots[4] = {NULL, NULL, NULL, NULL};
        for (int k = 0; k < n_act; k++) {
            lead_slots[k] = _acb_vec_init(ws_J_cap * n_cosets);
            for (slong j = 0; j < ws_J_cap; j++) {
                for (slong a = 0; a < n_cosets; a++)
                    aux_eval_exp_i_pi_pow2(lead_slots[k] + j * n_cosets + a, ctx->qX_by_slot[k] + a, j, 96);
            }
        }
        acb_ptr lead_all_j0 = NULL;
        if (do_all) {
            lead_all_j0 = _acb_vec_init(n_all);
            aux_eval_leading_all_den_j0(lead_all_j0, ctx->qX_by_slot[slot_den], ctx->v0_den_doubled, s, 96);
        }
        acb_srcptr lead_c[4] = {lead_slots[0], lead_slots[1], lead_slots[2], lead_slots[3]};
        s1_aux_ctx_init(&actx, s, ws_J_cap, ctx->is_unshifted_z, n_act, ctx->active_ms,
                        ctx->d_by_m, ctx->gap_by_m, lead_c, lead_all_j0);
        for (int k = 0; k < n_act; k++) _acb_vec_clear(lead_slots[k], ws_J_cap * n_cosets);
        if (lead_all_j0) _acb_vec_clear(lead_all_j0, n_all);

        if (actx.valid) {
            int lh_alloc_ok = 1;
            for (int k = 0; k < n_act; k++) {
                lh_re[k]  = (double *)malloc((size_t)S_len * sizeof(double));
                lh_im[k]  = (double *)malloc((size_t)S_len * sizeof(double));
                lh_rad[k] = (double *)malloc((size_t)S_len * sizeof(double));
                Gc_re[k]  = (double *)malloc((size_t)S_len * sizeof(double));
                Gc_im[k]  = (double *)malloc((size_t)S_len * sizeof(double));
                Gc_rad[k] = (double *)malloc((size_t)S_len * sizeof(double));
                if (!lh_re[k] || !lh_im[k] || !lh_rad[k] || !Gc_re[k] || !Gc_im[k] || !Gc_rad[k])
                    lh_alloc_ok = 0;
            }
            if (do_all) {
                lh_all_re  = (double *)malloc((size_t)n_all * sizeof(double));
                lh_all_im  = (double *)malloc((size_t)n_all * sizeof(double));
                lh_all_rad = (double *)malloc((size_t)n_all * sizeof(double));
                Gallc_re   = (double *)malloc((size_t)n_all * sizeof(double));
                Gallc_im   = (double *)malloc((size_t)n_all * sizeof(double));
                Gallc_rad  = (double *)malloc((size_t)n_all * sizeof(double));
                if (!lh_all_re || !lh_all_im || !lh_all_rad || !Gallc_re || !Gallc_im || !Gallc_rad)
                    lh_alloc_ok = 0;
            }
            if (!lh_alloc_ok) {
                s1_aux_ctx_clear(&actx);
            }
        }
    }

    /* Persistent OpenMP per-thread workspace pool (avoids 200x per-circle malloc/free storms!) */
    int omp_pool_n = aux_clamp_threads(64);
    if (omp_pool_n < 1) omp_pool_n = 1;
    aux_s1_ws_t *omp_lws = (aux_s1_ws_t *)malloc((size_t)omp_pool_n * sizeof(aux_s1_ws_t));
    if (!omp_lws) {
        s1_aux_ctx_clear(&actx);
        for (int k = 0; k < n_act; k++) {
            free(lh_re[k]); free(lh_im[k]); free(lh_rad[k]);
            free(Gc_re[k]); free(Gc_im[k]); free(Gc_rad[k]);
        }
        free(lh_all_re); free(lh_all_im); free(lh_all_rad);
        free(Gallc_re);  free(Gallc_im);  free(Gallc_rad);
        aux_s1_ws_clear(&ws_main);
        if (do_all) {
            _acb_vec_clear(hall_cur, n_all); _acb_vec_clear(hall_nxt, n_all);
            _acb_vec_clear(Gall_cur, n_all); _acb_vec_clear(Gall_nxt, n_all);
            _arb_vec_clear(Dall_bar, n_all);
        }
        for (int k = 0; k < n_act; k++) {
            _acb_vec_clear(hints_cur[k], S_len); _acb_vec_clear(hints_nxt[k], S_len);
            _acb_vec_clear(G_cur[k], S_len);     _acb_vec_clear(G_nxt[k], S_len);
            _arb_vec_clear(D_bar[k], S_len);
        }
        return -1;
    }
    for (int t = 0; t < omp_pool_n; t++)
        aux_s1_ws_init(omp_lws + t, s, n_act, ctx->is_unshifted_z, ws_J_cap);

    /* Exact rational disk coordinates alongside Arb values */
    fmpq_t tcur_re_q, tcur_im_q, tgoal_re_q, tgoal_im_q, tnxt_re_q, tnxt_im_q;
    fmpq_t rho_q, delta_q, rho_max_q, q_d1, q_d2, q_r2;
    fmpq_init(tcur_re_q); fmpq_init(tcur_im_q);
    fmpq_init(tgoal_re_q); fmpq_init(tgoal_im_q);
    fmpq_init(tnxt_re_q); fmpq_init(tnxt_im_q);
    fmpq_init(rho_q); fmpq_init(delta_q); fmpq_init(rho_max_q);
    fmpq_init(q_d1); fmpq_init(q_d2); fmpq_init(q_r2);

    fmpq_one(tcur_re_q);
    fmpq_mul_2exp(tcur_re_q, tcur_re_q, J_seed);
    fmpq_zero(tcur_im_q);
    fmpq_one(tgoal_re_q);
    fmpq_zero(tgoal_im_q);

    /* Start at exact real t_cur = 2^{J_seed} (where even j = 0 has tail < 1/16) */
    acb_t t_cur, t_goal, t_nxt, diff_t, dir_t, w_q;
    acb_init(t_cur); acb_init(t_goal); acb_init(t_nxt);
    acb_init(diff_t); acb_init(dir_t); acb_init(w_q);

    arb_set_fmpq(acb_realref(t_cur), tcur_re_q, c_prec);
    arb_zero(acb_imagref(t_cur));
    acb_one(t_goal);

    /* Verify starting tail at j = 0, t_cur is < 1/16 in pure Arb */
    arb_t chk_tail, lim_16;
    arb_init(chk_tail); arb_init(lim_16);
    arb_set_si(lim_16, 1);
    arb_mul_2exp_si(lim_16, lim_16, -4); /* 1/16 */
    theta_top_tail_bound_arb(chk_tail, s, 0, acb_realref(t_cur), ctx->delta_min, ctx->lam1_sq, 128);
    int init_ok = arb_lt(chk_tail, lim_16);

    /* Find j_top at t_cur so tail < 2^{-(P_sign + 4)} */
    slong j_top_start = (J_init > J_seed) ? (J_init - J_seed) : 1;
    if (j_top_start < 1) j_top_start = 1;
    arb_t p_thresh;
    arb_init(p_thresh);
    arb_one(p_thresh);
    arb_mul_2exp_si(p_thresh, p_thresh, -(P_sign + 4));
    while (j_top_start < J_init + 4) {
        theta_top_tail_bound_arb(chk_tail, s, j_top_start, acb_realref(t_cur), ctx->delta_min, ctx->lam1_sq, 128);
        if (arb_lt(chk_tail, p_thresh)) break;
        j_top_start++;
    }

    if (init_ok) {
        if (aux_eval_point_topdown_ex(
                hints_cur, G_cur, hall_cur, Gall_cur, ctx, t_cur,
                NULL, NULL, -1, J_seed, J_seed, j_top_start, c_prec, &ws_main,
                &actx, NULL, NULL, NULL, NULL, NULL, NULL, stats) != 0) {
            init_ok = 0;
        }
    }

    if (!init_ok) {
        for (int t = 0; t < omp_pool_n; t++) aux_s1_ws_clear(omp_lws + t);
        free(omp_lws);
        s1_aux_ctx_clear(&actx);
        for (int k = 0; k < n_act; k++) {
            free(lh_re[k]); free(lh_im[k]); free(lh_rad[k]);
            free(Gc_re[k]); free(Gc_im[k]); free(Gc_rad[k]);
        }
        free(lh_all_re); free(lh_all_im); free(lh_all_rad);
        free(Gallc_re);  free(Gallc_im);  free(Gallc_rad);
        aux_s1_ws_clear(&ws_main);
        fmpq_clear(tcur_re_q); fmpq_clear(tcur_im_q);
        fmpq_clear(tgoal_re_q); fmpq_clear(tgoal_im_q);
        fmpq_clear(tnxt_re_q); fmpq_clear(tnxt_im_q);
        fmpq_clear(rho_q); fmpq_clear(delta_q); fmpq_clear(rho_max_q);
        fmpq_clear(q_d1); fmpq_clear(q_d2); fmpq_clear(q_r2);
        arb_clear(chk_tail); arb_clear(lim_16); arb_clear(p_thresh);
        acb_clear(t_cur); acb_clear(t_goal); acb_clear(t_nxt);
        acb_clear(diff_t); acb_clear(dir_t); acb_clear(w_q);
        if (do_all) {
            _acb_vec_clear(hall_cur, n_all); _acb_vec_clear(hall_nxt, n_all);
            _acb_vec_clear(Gall_cur, n_all); _acb_vec_clear(Gall_nxt, n_all);
            _arb_vec_clear(Dall_bar, n_all);
        }
        for (int k = 0; k < n_act; k++) {
            _acb_vec_clear(hints_cur[k], S_len);
            _acb_vec_clear(hints_nxt[k], S_len);
            _acb_vec_clear(G_cur[k], S_len);
            _acb_vec_clear(G_nxt[k], S_len);
            _arb_vec_clear(D_bar[k], S_len);
        }
        return -1;
    }

    /* Precompute per-coset constant-disk thresholds S_const[k][a] and outward double UBs */
    arb_ptr S_const[4];
    double *S_const_ub[4] = {NULL, NULL, NULL, NULL};
    for (int k = 0; k < n_act; k++) {
        S_const[k] = _arb_vec_init(n_cosets);
        S_const_ub[k] = (double *)malloc((size_t)n_cosets * sizeof(double));
        int m_id = ctx->active_ms[k];
        arf_t sc_ub;
        arf_init(sc_ub);
        for (slong a = 0; a < n_cosets; a++) {
            double ga = aux_fmpq_to_double_down(ctx->gap_per_m[m_id] + a);
            if (!(ga > 1e-12)) ga = aux_fmpq_to_double_down(ctx->delta_min);
            double s_est = fmax(1.0, 0.28 * (double)(s + 6) / ga);
            arb_t sa;
            arb_init(sa);
            arb_set_d(sa, s_est);
            int found = 0;
            for (int it = 0; it < 24; it++) {
                theta_top_tail_bound_arb(chk_tail, s, 0, sa, ctx->gap_per_m[m_id] + a, ctx->lam1_sq, 96);
                if (arb_lt(chk_tail, lim_16)) { found = 1; break; }
                arb_mul_2exp_si(sa, sa, 1);
            }
            if (!found) arb_pos_inf(sa);
            arb_set(S_const[k] + a, sa);
            if (S_const_ub[k]) {
                arb_get_ubound_arf(sc_ub, sa, 64);
                S_const_ub[k][a] = arf_get_d(sc_ub, ARF_RND_UP);
            }
            arb_clear(sa);
        }
        arf_clear(sc_ub);
    }

    /* Production Parseval L2 (alpha = 7/10 or k=1 Pythagorean alpha = 4/5) + X=0 sharp majorant.
     * When trace_out != NULL (--emit-cert), keep exact legacy L1 schema for verify_cert.py. */
    const int use_parseval = (trace_out == NULL);
    const int use_k1 = (use_parseval && c_prec <= 64 && actx.valid && !do_all);
    const slong inv_num = use_k1 ? 5 : (use_parseval ? 10 : 1);
    const slong inv_den = use_k1 ? 4 : (use_parseval ? 7 : 1);

    /* Precompute certified 12-point real-axis X=0, u=0 sharp majorant table (x_zero_majorant_triangle_bound) */
    static const double AUX_X0_GRID[12] = {
        0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 256.0, 4096.0
    };
    const int AUX_X0_NGRID = 12;
    const slong x0_J_len = J_seed + 1;
    double *aux_x0_M_tbl = NULL;
    int x0_valid = 0;
    int x0_g_min = AUX_X0_NGRID;
    if (use_parseval && c_prec <= 64 && actx.valid && ws_main.aws.valid) {
        aux_x0_M_tbl = (double *)malloc((size_t)(AUX_X0_NGRID * x0_J_len) * sizeof(double));
        double *x0_m_tmp = (double *)malloc((size_t)ws_J_cap * sizeof(double));
        if (aux_x0_M_tbl && x0_m_tmp) {
            fmpq_t dmin_loc, lam_loc;
            fmpq_init(dmin_loc); fmpq_init(lam_loc);
            fmpq_set(dmin_loc, ctx->delta_min);
            fmpq_set(lam_loc, ctx->lam1_sq);
            arb_t tg_a, t_lim_56, tb_a;
            arf_t ub_a;
            arb_init(tg_a); arb_init(t_lim_56); arb_init(tb_a); arf_init(ub_a);
            arb_one(t_lim_56);
            arb_mul_2exp_si(t_lim_56, t_lim_56, -56);

            for (int g = AUX_X0_NGRID - 1; g >= 0; g--) {
                double tg = AUX_X0_GRID[g];
                arb_set_d(tg_a, tg);
                slong jt = 1;
                while (jt < ws_J_cap - 1) {
                    theta_top_tail_bound_arb(tb_a, s, jt, tg_a, dmin_loc, lam_loc, 64);
                    if (arb_lt(tb_a, t_lim_56)) break;
                    jt++;
                }
                if (jt >= ws_J_cap - 1) break;
                theta_top_tail_bound_arb(tb_a, s, jt + 1, tg_a, dmin_loc, lam_loc, 64);
                arb_get_ubound_arf(ub_a, tb_a, 64);
                double tp1_ub = arf_get_d(ub_a, ARF_RND_UP);
                theta_top_tail_bound_arb(tb_a, s, jt, tg_a, dmin_loc, lam_loc, 64);
                arb_get_ubound_arf(ub_a, tb_a, 64);
                double ttop_ub = arf_get_d(ub_a, ARF_RND_UP);

                if (!s1_fast_aux_eval_x0_real_point(x0_m_tmp, tg, tp1_ub, ttop_ub, &actx, jt, &ws_main.aws))
                    break;

                double *dst = aux_x0_M_tbl + (slong)g * x0_J_len;
                int row_ok = 1;
                for (slong j = 0; j <= J_seed; j++) {
                    if (j < jt) {
                        dst[j] = x0_m_tmp[j];
                    } else {
                        theta_top_tail_bound_arb(tb_a, s, j, tg_a, dmin_loc, lam_loc, 64);
                        arb_get_ubound_arf(ub_a, tb_a, 64);
                        double tj_ub = arf_get_d(ub_a, ARF_RND_UP);
                        double mj = (1.0 + tj_ub) * (1.0 + tj_ub) * (1.0 + 1e-13);
                        if (!isfinite(mj)) { row_ok = 0; break; }
                        dst[j] = mj;
                    }
                }
                if (!row_ok) break;
                x0_valid = 1;
                x0_g_min = g;
            }
            arb_clear(tg_a); arb_clear(t_lim_56); arb_clear(tb_a); arf_clear(ub_a);
            fmpq_clear(dmin_loc); fmpq_clear(lam_loc);
        }
        free(x0_m_tmp);
    }

    /* Fast double buffers for certified pure-double Step 5 & k=1 mode extraction */
    double *G_abs_lb[4] = {NULL, NULL, NULL, NULL};
    double *D2_d[4]     = {NULL, NULL, NULL, NULL};
    double *F1_re[4]    = {NULL, NULL, NULL, NULL};
    double *F1_im[4]    = {NULL, NULL, NULL, NULL};
    double *F1_rad[4]   = {NULL, NULL, NULL, NULL};
    double *Gall_abs_lb = NULL;
    double *Dall_d      = NULL;
    int fast_step5_bufs_ok = 0;
    if (use_parseval && c_prec <= 64 && actx.valid) {
        int aok = 1;
        for (int k = 0; k < n_act; k++) {
            G_abs_lb[k] = (double *)malloc((size_t)S_len * sizeof(double));
            D2_d[k]     = (double *)malloc((size_t)S_len * sizeof(double));
            if (!G_abs_lb[k] || !D2_d[k]) aok = 0;
            if (use_k1) {
                F1_re[k]  = (double *)malloc((size_t)S_len * sizeof(double));
                F1_im[k]  = (double *)malloc((size_t)S_len * sizeof(double));
                F1_rad[k] = (double *)malloc((size_t)S_len * sizeof(double));
                if (!F1_re[k] || !F1_im[k] || !F1_rad[k]) aok = 0;
            }
        }
        if (do_all) {
            Gall_abs_lb = (double *)malloc((size_t)n_all * sizeof(double));
            Dall_d      = (double *)malloc((size_t)n_all * sizeof(double));
            if (!Gall_abs_lb || !Dall_d) aok = 0;
        }
        fast_step5_bufs_ok = aok;
    }

    int detour_phase = 0;
    int detour_sign = 1;
    double rho_hint_frac = use_k1 ? 0.44 : (use_parseval ? 0.34 : 0.15625);

    slong total_steps = 0;
    slong total_evals = 0;
    double max_cert_ratio = 0.0;
    int reached_one = 0;
    const slong max_steps = 2048;
    static const slong N_table_legacy[8] = {6, 8, 12, 16, 24, 32, 48, 64};
    static const slong N_table_parseval[11] = {3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64};
    static const double dfracs_p[5] = {0.62, 0.72, 0.80, 0.86, 0.91};

    arb_t dist_goal, re_cur, delta_a, rho_a, rsamp_a, rho_max_a, r_ratio, re_min_disk, re_min_samp, re_min_delta;
    arb_t M_j_arr_tmp, alias_ub, rhs_15_16, lhs_cert, g_abs, min_g_j, rat_a;
    arb_init(dist_goal); arb_init(re_cur); arb_init(delta_a);
    arb_init(rho_a); arb_init(rsamp_a); arb_init(rho_max_a); arb_init(r_ratio);
    arb_init(re_min_disk); arb_init(re_min_samp); arb_init(re_min_delta);
    arb_init(M_j_arr_tmp); arb_init(alias_ub); arb_init(rhs_15_16);
    arb_init(lhs_cert); arb_init(g_abs); arb_init(min_g_j); arb_init(rat_a);

    arb_ptr M_j_vec    = _arb_vec_init(J_seed + 1);
    arb_ptr M_cand_vec = _arb_vec_init(J_seed + 1);
    arb_ptr alias_vec  = _arb_vec_init(J_seed + 1);
    arb_ptr alias_cand = _arb_vec_init(J_seed + 1);
    double *alias_d_ub = (double *)malloc((size_t)(J_seed + 1) * sizeof(double));
    double *min_G_act  = (double *)malloc((size_t)(J_seed + 1) * sizeof(double));

    for (slong step = 0; step < max_steps; step++) {
        if (fmpq_equal(tcur_re_q, tgoal_re_q) && fmpq_equal(tcur_im_q, tgoal_im_q)) {
            if (detour_phase == 1 || detour_phase == 3) {
                detour_phase = 2;
                fmpq_one(tgoal_re_q);
                fmpq_zero(tgoal_im_q);
                acb_one(t_goal);
                continue;
            }
            reached_one = 1;
            break;
        }

        arb_set_fmpq(acb_realref(t_cur), tcur_re_q, c_prec);
        arb_set_fmpq(acb_imagref(t_cur), tcur_im_q, c_prec);
        arb_set_fmpq(acb_realref(t_goal), tgoal_re_q, c_prec);
        arb_set_fmpq(acb_imagref(t_goal), tgoal_im_q, c_prec);
        acb_sub(diff_t, t_goal, t_cur, c_prec);
        acb_abs(dist_goal, diff_t, 64);

        /* Exact dyadic rational outer disk delta_q and step cap rho_max_q */
        if (use_k1) {
            fmpq_mul_si(rho_max_q, tcur_re_q, 15);
            fmpq_div_2exp(rho_max_q, rho_max_q, 5); /* 15/32 = 0.46875 -> rho_samp_max = 75/128 */
            fmpq_mul_si(delta_q, tcur_re_q, 29);
            fmpq_div_2exp(delta_q, delta_q, 5);     /* default 29/32 = 0.90625 (adaptive below) */
        } else if (use_parseval) {
            fmpq_mul_si(rho_max_q, tcur_re_q, 3);
            fmpq_div_2exp(rho_max_q, rho_max_q, 3); /* 3/8 = 0.375 -> rho_samp_max = 15/28 */
            fmpq_mul_si(delta_q, tcur_re_q, 27);
            fmpq_div_2exp(delta_q, delta_q, 5);     /* default 27/32 = 0.84375 (adaptive below) */
        } else {
            fmpq_mul_si(delta_q, tcur_re_q, 3);
            fmpq_div_2exp(delta_q, delta_q, 2);     /* 3/4 */
            fmpq_mul_si(rho_max_q, tcur_re_q, 5);
            fmpq_div_2exp(rho_max_q, rho_max_q, 5); /* 5/32 */
        }

        arb_set_fmpq(re_cur, tcur_re_q, 128);
        arb_set_fmpq(delta_a, delta_q, 128);
        arb_set_fmpq(rho_max_a, rho_max_q, 128);
        arb_sub(re_min_delta, re_cur, delta_a, 128);
        arb_sub(re_min_disk, re_cur, rho_max_a, 128);
        arb_mul_si(rsamp_a, rho_max_a, inv_num, 128);
        arb_div_si(rsamp_a, rsamp_a, inv_den, 128);
        arb_sub(re_min_samp, re_cur, rsamp_a, 128);

        /* Levels above J_act_top use leading terms at the outer sample nodes. */
        slong J_act_top = J_seed;
        while (J_act_top > 0) {
            theta_top_tail_bound_arb(chk_tail, s, J_act_top, re_min_samp, ctx->delta_min, ctx->lam1_sq, 128);
            if (!arb_lt(chk_tail, lim_16)) break;
            J_act_top--;
        }
        int all_passive = 0;
        if (J_act_top == 0) {
            theta_top_tail_bound_arb(chk_tail, s, 0, re_min_disk, ctx->delta_min, ctx->lam1_sq, 128);
            if (arb_lt(chk_tail, lim_16)) all_passive = 1;
        }

        slong j_top = J_act_top + 1;
        while (j_top < ws_J_cap - 2) {
            theta_top_tail_bound_arb(chk_tail, s, j_top, re_min_samp, ctx->delta_min, ctx->lam1_sq, 128);
            if (arb_lt(chk_tail, p_thresh)) break;
            j_top++;
        }

        /* Constant-disk fast step (zero circle sampling; exact rational containment) */
        if (all_passive) {
            int hit_goal = arb_le(dist_goal, rho_max_a);
            if (hit_goal) {
                fmpq_set(tnxt_re_q, tgoal_re_q);
                fmpq_set(tnxt_im_q, tgoal_im_q);
                fmpq_set(rho_q, rho_max_q);
            } else {
                arb_t adv;
                arb_init(adv);
                arb_mul_si(adv, rho_max_a, 19, 64);
                arb_div_si(adv, adv, 20, 64);
                acb_div_arb(dir_t, diff_t, dist_goal, 64);
                acb_mul_arb(t_nxt, dir_t, adv, 64);
                acb_add(t_nxt, t_cur, t_nxt, 64);
                arb_clear(adv);
                aux_set_dyadic_double(tnxt_re_q, arf_get_d(arb_midref(acb_realref(t_nxt)), ARF_RND_NEAR), 24);
                aux_set_dyadic_double(tnxt_im_q, arf_get_d(arb_midref(acb_imagref(t_nxt)), ARF_RND_NEAR), 24);
                fmpq_set(rho_q, rho_max_q);
            }
            fmpq_sub(q_d1, tnxt_re_q, tcur_re_q);
            fmpq_sub(q_d2, tnxt_im_q, tcur_im_q);
            fmpq_mul(q_d1, q_d1, q_d1);
            fmpq_mul(q_d2, q_d2, q_d2);
            fmpq_add(q_d1, q_d1, q_d2);
            fmpq_mul(q_r2, rho_q, rho_q);
            if (fmpq_cmp(q_d1, q_r2) <= 0) {
                arb_set_fmpq(acb_realref(t_nxt), tnxt_re_q, c_prec);
                arb_set_fmpq(acb_imagref(t_nxt), tnxt_im_q, c_prec);
                if (aux_eval_point_topdown_ex(
                        hints_nxt, G_nxt, hall_nxt, Gall_nxt, ctx, t_nxt,
                        NULL, NULL, -1, J_seed, J_seed, j_top, c_prec, &ws_main,
                        &actx, NULL, NULL, NULL, NULL, NULL, NULL, stats) == 0 &&
                    aux_trace_append_step(trace_out, tcur_re_q, tcur_im_q, tnxt_re_q, tnxt_im_q,
                                          rho_q, delta_q, 0, j_top, 0, 0.0) == 0) {
                    fmpq_set(tcur_re_q, tnxt_re_q);
                    fmpq_set(tcur_im_q, tnxt_im_q);
                    acb_set(t_cur, t_nxt);
                    for (int k = 0; k < n_act; k++) {
                        acb_ptr sw = hints_cur[k]; hints_cur[k] = hints_nxt[k]; hints_nxt[k] = sw;
                        sw = G_cur[k]; G_cur[k] = G_nxt[k]; G_nxt[k] = sw;
                    }
                    if (do_all) {
                        acb_ptr sw = hall_cur; hall_cur = hall_nxt; hall_nxt = sw;
                        sw = Gall_cur; Gall_cur = Gall_nxt; Gall_nxt = sw;
                    }
                    total_steps++;
                    total_evals++;
                    continue;
                }
            }
        }

        /* Unpack current lock hints & center G_cur ONCE per step (reused across any shrink retries!) */
        lh_valid = 0;
        int Gc_valid = 0;
        if (actx.valid) {
            int uok = 1;
            const slong lock_len = (J_act_top + 1) * n_cosets;
            for (int k = 0; k < n_act && uok; k++)
                uok = s1_acb_vec_to_eballs(lh_re[k], lh_im[k], lh_rad[k], hints_cur[k], lock_len);
            if (uok && do_all)
                uok = s1_acb_vec_to_eballs(lh_all_re, lh_all_im, lh_all_rad, hall_cur, n_all);
            lh_valid = uok;

            int gok = uok;
            for (int k = 0; k < n_act && gok; k++)
                gok = s1_acb_vec_to_eballs(Gc_re[k], Gc_im[k], Gc_rad[k], G_cur[k], lock_len);
            if (gok && do_all)
                gok = s1_acb_vec_to_eballs(Gallc_re, Gallc_im, Gallc_rad, Gall_cur, n_all);
            Gc_valid = gok;

            if (Gc_valid && fast_step5_bufs_ok) {
                for (int k = 0; k < n_act; k++) {
                    for (slong idx = 0; idx < lock_len; idx++) {
                        double lb = hypot(Gc_re[k][idx], Gc_im[k][idx]) * (1.0 - 1e-14) - Gc_rad[k][idx];
                        G_abs_lb[k][idx] = (lb > 0.0 && isfinite(lb)) ? lb : 0.0;
                    }
                }
                if (do_all) {
                    for (slong idx = 0; idx < n_all; idx++) {
                        double lb = hypot(Gallc_re[idx], Gallc_im[idx]) * (1.0 - 1e-14) - Gallc_rad[idx];
                        Gall_abs_lb[idx] = (lb > 0.0 && isfinite(lb)) ? lb : 0.0;
                    }
                }
            }
        }
        const double *const *p_lhr = lh_valid ? (const double *const *)lh_re  : NULL;
        const double *const *p_lhi = lh_valid ? (const double *const *)lh_im  : NULL;
        const double *const *p_lhd = lh_valid ? (const double *const *)lh_rad : NULL;
        const double *const *p_gcr = Gc_valid ? (const double *const *)Gc_re  : NULL;
        const double *const *p_gci = Gc_valid ? (const double *const *)Gc_im  : NULL;
        const double *const *p_gcd = Gc_valid ? (const double *const *)Gc_rad : NULL;

        /* Legacy pure-Arb outer-disk majorants M_j when !use_parseval (cert trace mode) */
        if (!use_parseval) {
            arb_t lam_a, sc_j;
            arb_init(lam_a); arb_init(sc_j);
            arb_set_fmpq(lam_a, ctx->lam1_sq, 128);
            for (slong j = 0; j <= J_act_top; j++) {
                arb_mul(sc_j, re_min_delta, lam_a, 128);
                arb_mul_2exp_si(sc_j, sc_j, j);
                theta_shell_E_ub_arb(M_j_arr_tmp, s, sc_j, 128);
                arb_sqr(M_j_vec + j, M_j_arr_tmp, 128);
            }
            arb_clear(lam_a); arb_clear(sc_j);
        }

        double re_cur_d = arf_get_d(arb_midref(re_cur), ARF_RND_DOWN);
        double dist_d = arf_get_d(arb_midref(dist_goal), ARF_RND_UP);
        double rho_max_d = arf_get_d(arb_midref(rho_max_a), ARF_RND_DOWN);
        double rho_d;
        if (use_parseval) {
            double rho_hint = rho_hint_frac * re_cur_d;
            if (rho_hint > rho_max_d) rho_hint = rho_max_d;
            if (rho_hint < 1e-6 * rho_max_d) rho_hint = 0.25 * rho_max_d;
            if (dist_d <= rho_max_d && dist_d <= rho_hint * 1.15)
                rho_d = dist_d;
            else
                rho_d = (dist_d <= rho_hint) ? dist_d : rho_hint;
        } else {
            rho_d = (dist_d <= rho_max_d) ? dist_d : rho_max_d;
        }

        int step_ok = 0;
        const int max_shrinks = use_parseval ? 16 : 12;
        for (int shrink = 0; shrink < max_shrinks && !step_ok; shrink++) {
            int hit_goal = (dist_d <= rho_d * (1.0 + 1e-12) && shrink == 0 && dist_d <= rho_max_d);
            if (hit_goal) {
                arf_t ub_rho;
                arf_init(ub_rho);
                arb_get_ubound_arf(ub_rho, dist_goal, 32);
                aux_fmpq_from_arf_exact(rho_q, ub_rho);
                arf_clear(ub_rho);
                fmpq_sub(q_d1, tgoal_re_q, tcur_re_q);
                fmpq_sub(q_d2, tgoal_im_q, tcur_im_q);
                fmpq_mul(q_d1, q_d1, q_d1);
                fmpq_mul(q_d2, q_d2, q_d2);
                fmpq_add(q_d1, q_d1, q_d2);
                fmpq_mul(q_r2, rho_q, rho_q);
                if (fmpq_cmp(q_d1, q_r2) > 0) {
                    fmpq_mul_si(rho_q, rho_q, 1025);
                    fmpq_div_2exp(rho_q, rho_q, 10);
                }
                if (fmpq_cmp(rho_q, rho_max_q) > 0) {
                    hit_goal = 0;
                    aux_fmpq_from_double_exact(rho_q, rho_d * 0.99);
                }
            } else {
                aux_set_dyadic_double(rho_q, rho_d, 24);
                if (fmpq_sgn(rho_q) <= 0) aux_fmpq_from_double_exact(rho_q, rho_d);
            }
            if (fmpq_sgn(rho_q) <= 0) {
                rho_d *= 0.5;
                continue;
            }
            const slong wq_prec = (c_prec + ctx->max_d_bits + 48 > 128) ? (c_prec + ctx->max_d_bits + 48) : 128;
            arb_set_fmpq(rho_a, rho_q, wq_prec);
            arb_mul_si(rsamp_a, rho_a, inv_num, wq_prec);
            arb_div_si(rsamp_a, rsamp_a, inv_den, wq_prec);
            arb_sub(re_min_samp, re_cur, rsamp_a, 128);
            if (!arb_is_positive(re_min_samp)) {
                rho_d *= 0.5;
                continue;
            }

            /* The ceiling may be clipped by J_seed. Certify the first
             * skipped level on this trial's actual sampling disk. */
            theta_top_tail_bound_arb(chk_tail, s, J_act_top + 1, re_min_samp,
                                     ctx->delta_min, ctx->lam1_sq, 128);
            if (!arb_lt(chk_tail, lim_16)) {
                rho_d *= 0.5;
                continue;
            }

            /* Select smallest N_circ (and adaptive delta when use_parseval) killing aliasing */
            slong N_circ = 0;
            if (use_parseval) {
                /* Active-only minimum modulus min_G_act[j] so already-constant cosets don't inflate N_circ */
                arb_t re_disk_n;
                arb_init(re_disk_n);
                arb_sub(re_disk_n, re_cur, rsamp_a, 64);
                arf_t lb_a;
                arf_init(lb_a);
                arb_get_lbound_arf(lb_a, re_disk_n, 64);
                double re_disk_lb = arf_get_d(lb_a, ARF_RND_DOWN);
                int fast_sc = (Gc_valid && fast_step5_bufs_ok && re_disk_lb > 0.0 && isfinite(re_disk_lb) && J_act_top < 900);
                for (slong j = 0; j <= J_act_top; j++) {
                    double mg = 1e300;
                    if (fast_sc) {
                        double sc_d = ldexp(re_disk_lb, (int)j);
                        for (int k = 0; k < n_act; k++) {
                            const double *sc_ub = S_const_ub[k];
                            const double *glb = G_abs_lb[k] + j * n_cosets;
                            for (slong a = 0; a < n_cosets; a++) {
                                if (sc_ub && sc_d >= sc_ub[a]) continue;
                                if (glb[a] < mg) mg = glb[a];
                            }
                        }
                        if (do_all && j == 0) {
                            const double *sc_ub = S_const_ub[slot_den];
                            for (slong a = 0; a < n_cosets; a++) {
                                if (sc_ub && sc_d >= sc_ub[a]) continue;
                                const double *glb = Gall_abs_lb + a * n_cosets;
                                for (slong b = 0; b < n_cosets; b++)
                                    if (glb[b] < mg) mg = glb[b];
                            }
                        }
                    } else {
                        arb_t sc_j;
                        arb_init(sc_j);
                        arb_mul_2exp_si(sc_j, re_disk_n, j);
                        for (int k = 0; k < n_act; k++) {
                            for (slong a = 0; a < n_cosets; a++) {
                                if (arb_ge(sc_j, S_const[k] + a)) continue;
                                acb_abs(g_abs, G_cur[k] + j * n_cosets + a, 64);
                                arb_get_lbound_arf(lb_a, g_abs, 64);
                                double v = arf_get_d(lb_a, ARF_RND_DOWN);
                                if (v < mg) mg = v;
                            }
                        }
                        if (do_all && j == 0) {
                            for (slong a = 0; a < n_cosets; a++) {
                                if (arb_ge(sc_j, S_const[slot_den] + a)) continue;
                                for (slong b = 0; b < n_cosets; b++) {
                                    acb_abs(g_abs, Gall_cur + a * n_cosets + b, 64);
                                    arb_get_lbound_arf(lb_a, g_abs, 64);
                                    double v = arf_get_d(lb_a, ARF_RND_DOWN);
                                    if (v < mg) mg = v;
                                }
                            }
                        }
                        arb_clear(sc_j);
                    }
                    min_G_act[j] = mg;
                }
                arb_clear(re_disk_n);

                double rsamp_d = arf_get_d(arb_midref(rsamp_a), ARF_RND_UP);
                arb_t lam_a, sc_j, mra_cand, t_cap;
                arb_init(lam_a); arb_init(sc_j); arb_init(mra_cand); arb_init(t_cap);
                arb_set_fmpq(lam_a, ctx->lam1_sq, 96);

                double best_dc = 0.0;
                for (int di = 0; di < 5; di++) {
                    double dc = dfracs_p[di] * re_cur_d;
                    if (rsamp_d >= (use_k1 ? 0.85 : 0.76) * dc || re_cur_d - dc <= 0.06 * re_cur_d)
                        continue;
                    arb_set_d(delta_a, dc);
                    arb_sub(mra_cand, re_cur, delta_a, 96);
                    if (!arb_is_positive(mra_cand) || !arb_lt(rsamp_a, delta_a))
                        continue;

                    int x0_g = -1;
                    if (x0_valid && aux_x0_M_tbl != NULL) {
                        arb_get_lbound_arf(lb_a, mra_cand, 64);
                        double mra_lb = arf_get_d(lb_a, ARF_RND_DOWN);
                        if (isfinite(mra_lb) && mra_lb >= AUX_X0_GRID[x0_g_min]) {
                            for (int g = AUX_X0_NGRID - 1; g >= x0_g_min; g--) {
                                if (AUX_X0_GRID[g] <= mra_lb) { x0_g = g; break; }
                            }
                        }
                    }

                    for (slong j = 0; j <= J_act_top; j++) {
                        if (!(min_G_act[j] < 1e299)) {
                            arb_zero(M_cand_vec + j);
                            continue;
                        }
                        if (x0_g >= 0) {
                            arb_set_d(M_cand_vec + j, aux_x0_M_tbl[(slong)x0_g * x0_J_len + j]);
                        } else {
                            arb_mul(sc_j, mra_cand, lam_a, 96);
                            arb_mul_2exp_si(sc_j, sc_j, j);
                            theta_shell_E_ub_arb(M_j_arr_tmp, s, sc_j, 96);
                            arb_sqr(M_cand_vec + j, M_j_arr_tmp, 96);
                        }
                    }

                    slong N_cand = 0;
                    for (int ni = 0; ni < 11; ni++) {
                        slong Nc = N_table_parseval[ni];
                        if (N_circ > 0 && Nc >= N_circ) break;
                        int n_ok = 1;
                        for (slong j = 0; j <= J_act_top && n_ok; j++) {
                            if (!(min_G_act[j] < 1e299)) {
                                arb_zero(alias_cand + j);
                                continue;
                            }
                            s1_parseval_tail(alias_cand + j, M_cand_vec + j, j, rho_a, rsamp_a, delta_a, Nc, 64);
                            arb_set_d(t_cap, 0.22 * 0.9375 * min_G_act[j]);
                            if (!arb_lt(alias_cand + j, t_cap)) {
                                n_ok = 0;
                                break;
                            }
                        }
                        if (n_ok) {
                            N_cand = Nc;
                            break;
                        }
                    }
                    if (N_cand > 0 && (N_circ == 0 || N_cand < N_circ)) {
                        N_circ = N_cand;
                        best_dc = dc;
                        for (slong j = 0; j <= J_act_top; j++) arb_set(M_j_vec + j, M_cand_vec + j);
                        if (N_circ <= 4) break;
                    }
                }
                arb_clear(lam_a); arb_clear(sc_j); arb_clear(mra_cand); arb_clear(t_cap);

                if (N_circ > 0) {
                    arb_set_d(delta_a, best_dc);
                    for (slong j = 0; j <= J_act_top; j++) {
                        if (min_G_act[j] < 1e299) {
                            s1_parseval_tail(alias_vec + j, M_j_vec + j, j, rho_a, rsamp_a, delta_a, N_circ, 96);
                            if (alias_d_ub) {
                                arb_get_ubound_arf(lb_a, alias_vec + j, 64);
                                alias_d_ub[j] = arf_get_d(lb_a, ARF_RND_UP);
                            }
                        } else {
                            arb_zero(alias_vec + j);
                            if (alias_d_ub) alias_d_ub[j] = 0.0;
                        }
                    }
                }
                arf_clear(lb_a);
            } else {
                if (fmpq_cmp(rho_q, delta_q) >= 0) {
                    rho_d *= 0.5;
                    continue;
                }
                arb_div(r_ratio, rho_a, delta_a, 128);
                arb_t re_disk_n;
                arb_init(re_disk_n);
                for (int ni = 0; ni < 8; ni++) {
                    slong Nc = N_table_legacy[ni];
                    int n_ok = 1;
                    for (slong j = 0; j <= J_act_top && n_ok; j++) {
                        arb_sub(re_disk_n, re_cur, rsamp_a, 64);
                        arb_mul_2exp_si(re_disk_n, re_disk_n, j);
                        aux_compute_alias_ub(alias_vec + j, M_j_vec + j, r_ratio, Nc, 96);
                        for (int k = 0; k < n_act && n_ok; k++) {
                            for (slong a = 0; a < n_cosets; a++) {
                                if (arb_ge(re_disk_n, S_const[k] + a))
                                    continue;
                                acb_abs(g_abs, G_cur[k] + j * n_cosets + a, 64);
                                arb_mul_2exp_si(g_abs, g_abs, -4);
                                if (!arb_lt(alias_vec + j, g_abs)) {
                                    n_ok = 0;
                                    break;
                                }
                            }
                        }
                        if (n_ok && do_all && j == 0) {
                            for (slong a = 0; a < n_cosets && n_ok; a++) {
                                if (arb_ge(re_disk_n, S_const[slot_den] + a))
                                    continue;
                                for (slong b = 0; b < n_cosets; b++) {
                                    acb_abs(g_abs, Gall_cur + a * n_cosets + b, 64);
                                    arb_mul_2exp_si(g_abs, g_abs, -4);
                                    if (!arb_lt(alias_vec + 0, g_abs)) {
                                        n_ok = 0;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    if (n_ok) {
                        N_circ = Nc;
                        break;
                    }
                }
                arb_clear(re_disk_n);
            }

            if (N_circ == 0) {
                rho_d *= 0.5;
                continue;
            }

            const slong D_len = (J_act_top + 1) * n_cosets;
            const int use_fast_d2_acc = (use_parseval && Gc_valid && c_prec <= 64 && fast_step5_bufs_ok && alias_d_ub != NULL);
            const int do_k1_here = (use_k1 && use_fast_d2_acc);
            if (use_fast_d2_acc) {
                for (int k = 0; k < n_act; k++) {
                    memset(D2_d[k], 0, (size_t)D_len * sizeof(double));
                    if (do_k1_here) {
                        memset(F1_re[k],  0, (size_t)D_len * sizeof(double));
                        memset(F1_im[k],  0, (size_t)D_len * sizeof(double));
                        memset(F1_rad[k], 0, (size_t)D_len * sizeof(double));
                    }
                }
                if (do_all) memset(Dall_d, 0, (size_t)n_all * sizeof(double));
            } else {
                for (int k = 0; k < n_act; k++) {
                    for (slong idx = 0; idx < D_len; idx++) arb_zero(D_bar[k] + idx);
                }
                if (do_all) {
                    for (slong idx = 0; idx < n_all; idx++) arb_zero(Dall_bar + idx);
                }
            }

            /* Flat hybrid OpenMP circle evaluation:
             * - When n_cosets >= 256 (s >= 8) and N_circ < (omp_pool_n + 1) / 2 (e.g. N_circ = 3..5),
             *   run outer loop on 1 thread so s1_eb_aux_xor_conv utilizes all 12 cores intra-point!
             * - Otherwise fan out circle points flat across min(N_circ, omp_pool_n) cores! */
            int circ_ok = 1;
            int any_arb_D = 0;
            int n_par = aux_clamp_threads(N_circ);
            if (n_par > omp_pool_n) n_par = omp_pool_n;
            const arb_srcptr rad_samp_ptr = use_parseval ? rsamp_a : rho_a;

            #pragma omp parallel num_threads(n_par) if (!omp_in_parallel() && N_circ >= 2 && n_par > 1 && (!use_fast_d2_acc || n_cosets < 1024 || N_circ >= (omp_pool_n + 1) / 2))
            {
#ifdef _OPENMP
                const int tid = omp_get_thread_num();
#else
                const int tid = 0;
#endif
                aux_s1_ws_t *lws_p = omp_lws + tid;
                acb_ptr loc_G[4] = {NULL, NULL, NULL, NULL};
                arb_ptr loc_D[4] = {NULL, NULL, NULL, NULL};
                double *loc_Dd[4] = {NULL, NULL, NULL, NULL};
                double *loc_F1r[4] = {NULL, NULL, NULL, NULL};
                double *loc_F1i[4] = {NULL, NULL, NULL, NULL};
                double *loc_F1d[4] = {NULL, NULL, NULL, NULL};
                double *loc_Dalld = NULL;
                int used_arb_D = 0;
                int used_dbl_D = 0;
                int loc_alloc_ok = 1;
                for (int k = 0; k < n_act; k++) {
                    loc_Dd[k] = (double *)calloc((size_t)D_len, sizeof(double));
                    if (!loc_Dd[k]) loc_alloc_ok = 0;
                    if (do_k1_here) {
                        loc_F1r[k] = (double *)calloc((size_t)D_len, sizeof(double));
                        loc_F1i[k] = (double *)calloc((size_t)D_len, sizeof(double));
                        loc_F1d[k] = (double *)calloc((size_t)D_len, sizeof(double));
                        if (!loc_F1r[k] || !loc_F1i[k] || !loc_F1d[k]) loc_alloc_ok = 0;
                    }
                }
                if (do_all) {
                    loc_Dalld = (double *)calloc((size_t)n_all, sizeof(double));
                    if (!loc_Dalld) loc_alloc_ok = 0;
                }
                if (!loc_alloc_ok) {
                    #pragma omp atomic write
                    circ_ok = 0;
                }
                acb_ptr loc_Gall = NULL;
                arb_ptr loc_Dall = NULL;

                acb_t lw, ldiff;
                arb_t lang, lsv, lcv, lre, lim, labs_d, tp1, ttop;
                arf_t ub_a;
                acb_init(lw); acb_init(ldiff);
                arb_init(lang); arb_init(lsv); arb_init(lcv);
                arb_init(lre); arb_init(lim); arb_init(labs_d);
                arb_init(tp1); arb_init(ttop); arf_init(ub_a);
                theta_doubling_stats_t loc_st = {0, 0, 0};

                #pragma omp for schedule(dynamic)
                for (slong q = 0; q < N_circ; q++) {
                    int cok;
                    #pragma omp atomic read
                    cok = circ_ok;
                    if (!cok) continue;

                    arb_set_si(lang, 2 * q);
                    arb_div_si(lang, lang, N_circ, wq_prec);
                    arb_sin_cos_pi(lsv, lcv, lang, wq_prec);
                    double cm_q = do_k1_here ? arf_get_d(arb_midref(lcv), ARF_RND_NEAR) : 1.0;
                    double sm_q = do_k1_here ? arf_get_d(arb_midref(lsv), ARF_RND_NEAR) : 0.0;
                    arb_mul(lre, rad_samp_ptr, lcv, wq_prec);
                    arb_mul(lim, rad_samp_ptr, lsv, wq_prec);
                    acb_set_arb_arb(lw, lre, lim);
                    acb_add(lw, t_cur, lw, wq_prec);

                    /* Zero-Arb direct double-accumulator fast path for circle points! */
                    int fast_done = 0;
                    if (Gc_valid && c_prec <= 64 && lws_p->aws.J_cap >= j_top + 2 && actx.J_cap >= j_top + 2) {
                        theta_top_tail_bound_arb(tp1, s, j_top + 1, acb_realref(lw), ctx->delta_min, ctx->lam1_sq, 64);
                        theta_top_tail_bound_arb(ttop, s, j_top, acb_realref(lw), ctx->delta_min, ctx->lam1_sq, 64);
                        arb_get_ubound_arf(ub_a, tp1, 64);
                        double tp1_ub = arf_get_d(ub_a, ARF_RND_UP);
                        arb_get_ubound_arf(ub_a, ttop, 64);
                        double ttop_ub = arf_get_d(ub_a, ARF_RND_UP);
                        if (s1_fast_aux_eval_point(
                                NULL, NULL, NULL, NULL,
                                loc_Dd, do_all ? loc_Dalld : NULL,
                                use_parseval,
                                do_k1_here ? loc_F1r : NULL,
                                do_k1_here ? loc_F1i : NULL,
                                do_k1_here ? loc_F1d : NULL,
                                cm_q, sm_q,
                                p_gcr, p_gci, p_gcd,
                                do_all ? Gallc_re : NULL, do_all ? Gallc_im : NULL, do_all ? Gallc_rad : NULL,
                                &actx, lw, tp1_ub, ttop_ub, NULL,
                                p_lhr, p_lhi, p_lhd,
                                do_all ? lh_all_re : NULL, do_all ? lh_all_im : NULL, do_all ? lh_all_rad : NULL,
                                J_act_top, -1, J_act_top, j_top, c_prec, &lws_p->aws, &loc_st)) {
                            fast_done = 1;
                            used_dbl_D = 1;
                        }
                    }

                    if (!fast_done) {
                        if (!used_arb_D) {
                            for (int k = 0; k < n_act; k++) {
                                loc_G[k] = _acb_vec_init(D_len);
                                loc_D[k] = _arb_vec_init(D_len);
                                for (slong idx = 0; idx < D_len; idx++) arb_zero(loc_D[k] + idx);
                            }
                            if (do_all) {
                                loc_Gall = _acb_vec_init(n_all);
                                loc_Dall = _arb_vec_init(n_all);
                                for (slong idx = 0; idx < n_all; idx++) arb_zero(loc_Dall + idx);
                            }
                            used_arb_D = 1;
                        }
                        if (aux_eval_point_topdown_ex(
                                NULL, loc_G, NULL, loc_Gall, ctx, lw,
                                hints_cur, hall_cur, J_act_top, -1, J_act_top, j_top, c_prec, lws_p,
                                NULL, NULL, NULL, NULL, NULL, NULL, NULL, &loc_st) != 0) {
                            #pragma omp atomic write
                            circ_ok = 0;
                            continue;
                        }
                        for (int k = 0; k < n_act; k++) {
                            for (slong idx = 0; idx < D_len; idx++) {
                                acb_sub(ldiff, loc_G[k] + idx, G_cur[k] + idx, 96);
                                acb_abs(labs_d, ldiff, 96);
                                if (use_parseval) arb_sqr(labs_d, labs_d, 96);
                                arb_add(loc_D[k] + idx, loc_D[k] + idx, labs_d, 96);
                            }
                        }
                        if (do_all) {
                            for (slong idx = 0; idx < n_all; idx++) {
                                acb_sub(ldiff, loc_Gall + idx, Gall_cur + idx, 96);
                                acb_abs(labs_d, ldiff, 96);
                                if (use_parseval) arb_sqr(labs_d, labs_d, 96);
                                arb_add(loc_Dall + idx, loc_Dall + idx, labs_d, 96);
                            }
                        }
                    }
                }

                /* Single reduction of thread-local sums */
                const double sum_mult = 1.0 + (double)(N_circ + 4) * 2.3e-16;
                #pragma omp critical(aux_s1_reduce)
                {
                    if (used_arb_D) {
                        if (!any_arb_D && use_fast_d2_acc) {
                            /* Migrate any already-reduced D2_d into Arb D_bar */
                            for (int k = 0; k < n_act; k++) {
                                for (slong idx = 0; idx < D_len; idx++) {
                                    double v = D2_d[k][idx] * sum_mult + (double)(N_circ + 2) * 1e-300;
                                    if (!isfinite(v)) { circ_ok = 0; arb_zero(D_bar[k] + idx); }
                                    else arb_set_d(D_bar[k] + idx, v);
                                }
                            }
                            if (do_all) {
                                for (slong idx = 0; idx < n_all; idx++) {
                                    double v = Dall_d[idx] * sum_mult + (double)(N_circ + 2) * 1e-300;
                                    if (!isfinite(v)) { circ_ok = 0; arb_zero(Dall_bar + idx); }
                                    else arb_set_d(Dall_bar + idx, v);
                                }
                            }
                        }
                        any_arb_D = 1;
                    }

                    if (used_dbl_D) {
                        if (use_fast_d2_acc && !any_arb_D) {
                            for (int k = 0; k < n_act; k++) {
                                for (slong idx = 0; idx < D_len; idx++) {
                                    D2_d[k][idx] += loc_Dd[k][idx];
                                    if (do_k1_here) {
                                        F1_re[k][idx]  += loc_F1r[k][idx];
                                        F1_im[k][idx]  += loc_F1i[k][idx];
                                        F1_rad[k][idx] += loc_F1d[k][idx];
                                    }
                                }
                            }
                            if (do_all) {
                                for (slong idx = 0; idx < n_all; idx++) Dall_d[idx] += loc_Dalld[idx];
                            }
                        } else {
                            for (int k = 0; k < n_act; k++) {
                                for (slong idx = 0; idx < D_len; idx++) {
                                    double v = loc_Dd[k][idx] * sum_mult + (double)(N_circ + 2) * 1e-300;
                                    if (!isfinite(v)) { circ_ok = 0; break; }
                                    arb_set_d(labs_d, v);
                                    arb_add(D_bar[k] + idx, D_bar[k] + idx, labs_d, 96);
                                }
                            }
                            if (do_all && circ_ok) {
                                for (slong idx = 0; idx < n_all; idx++) {
                                    double v = loc_Dalld[idx] * sum_mult + (double)(N_circ + 2) * 1e-300;
                                    if (!isfinite(v)) { circ_ok = 0; break; }
                                    arb_set_d(labs_d, v);
                                    arb_add(Dall_bar + idx, Dall_bar + idx, labs_d, 96);
                                }
                            }
                        }
                    }
                    if (used_arb_D) {
                        for (int k = 0; k < n_act; k++) {
                            for (slong idx = 0; idx < D_len; idx++)
                                arb_add(D_bar[k] + idx, D_bar[k] + idx, loc_D[k] + idx, 96);
                        }
                        if (do_all) {
                            for (slong idx = 0; idx < n_all; idx++)
                                arb_add(Dall_bar + idx, Dall_bar + idx, loc_Dall + idx, 96);
                        }
                    }
                    if (stats != NULL) {
                        stats->ldexp_calls += loc_st.ldexp_calls;
                        stats->fwht_calls  += loc_st.fwht_calls;
                    }
                }

                acb_clear(lw); acb_clear(ldiff);
                arb_clear(lang); arb_clear(lsv); arb_clear(lcv);
                arb_clear(lre); arb_clear(lim); arb_clear(labs_d);
                arb_clear(tp1); arb_clear(ttop); arf_clear(ub_a);
                for (int k = 0; k < n_act; k++) {
                    free(loc_Dd[k]);
                    free(loc_F1r[k]); free(loc_F1i[k]); free(loc_F1d[k]);
                }
                free(loc_Dalld);
                if (used_arb_D) {
                    if (do_all) { _acb_vec_clear(loc_Gall, n_all); _arb_vec_clear(loc_Dall, n_all); }
                    for (int k = 0; k < n_act; k++) {
                        _acb_vec_clear(loc_G[k], D_len);
                        _arb_vec_clear(loc_D[k], D_len);
                    }
                }
            }
            total_evals += N_circ;

            /* Step 5: Verify Single-Circle Streaming-PC inequality across ALL non-constant active (k, j, a) and 4^s j=0 den */
            double step_max_rat = 0.0;
            if (circ_ok && use_fast_d2_acc && !any_arb_D) {
                /* Certified outward-rounded pure-double Step 5 (Parseval L2 or k=1 Pythagorean alpha = 4/5) */
                const double higham_mul = 1.0 + (double)(N_circ + 4) * 2.3e-16;
                const double higham_add = (double)N_circ * 1e-300;
                const double inv_N_ub   = (1.0 / (double)N_circ) * (1.0 + 1e-15);
                const double inv_N_lb   = (1.0 / (double)N_circ) * (1.0 - 1e-15);
                arb_t re_disk_j;
                arb_init(re_disk_j);
                arb_sub(re_disk_j, re_cur, rsamp_a, 64);
                arf_t lb_a;
                arf_init(lb_a);
                arb_get_lbound_arf(lb_a, re_disk_j, 64);
                double re_disk_lb = arf_get_d(lb_a, ARF_RND_DOWN);
                arf_clear(lb_a);
                arb_clear(re_disk_j);

                for (slong j = 0; j <= J_act_top && circ_ok; j++) {
                    double sc_d = (re_disk_lb > 0.0 && isfinite(re_disk_lb) && j < 900) ? ldexp(re_disk_lb, (int)j) : 0.0;
                    double t_ub = alias_d_ub[j];
                    for (int k = 0; k < n_act && circ_ok; k++) {
                        const double *sc_ub = S_const_ub[k];
                        for (slong a = 0; a < n_cosets; a++) {
                            if (sc_ub && sc_d > 0.0 && sc_d >= sc_ub[a]) continue;
                            slong idx = j * n_cosets + a;
                            double d2_ub = D2_d[k][idx] * higham_mul + higham_add;
                            double d_rms_sq_ub = d2_ub * inv_N_ub;
                            double var_ub;
                            if (do_k1_here) {
                                double f1m = hypot(F1_re[k][idx], F1_im[k][idx]);
                                double f1_err = F1_rad[k][idx] +
                                    (double)(N_circ + 4) * 2.3e-16 * (fabs(F1_re[k][idx]) + fabs(F1_im[k][idx]) + sqrt((double)N_circ * d2_ub)) +
                                    higham_add;
                                double f1_ub = (f1m * (1.0 + 1e-15) + f1_err) * inv_N_ub;
                                double f1_lb = (f1m * (1.0 - 1e-15) - f1_err) * inv_N_lb;
                                if (f1_lb < 0.0) f1_lb = 0.0;
                                var_ub = s1_parseval_variation(d_rms_sq_ub, j, N_circ, 1, f1_lb, f1_ub);
                            } else {
                                var_ub = s1_parseval_variation(d_rms_sq_ub, j, N_circ, 0, 0.0, 0.0);
                            }
                            double lhs_ub = (var_ub + t_ub) * (1.0 + 1e-15);
                            double rhs_lb = 0.9375 * G_abs_lb[k][idx] * (1.0 - 1e-15);
                            if (!isfinite(lhs_ub) || !isfinite(rhs_lb) || !(rhs_lb > 0.0) || !(lhs_ub < rhs_lb)) {
                                circ_ok = 0;
                                break;
                            }
                            double rv = (lhs_ub / rhs_lb) * (1.0 + 1e-14);
                            if (rv > step_max_rat) step_max_rat = rv;
                        }
                    }
                    if (circ_ok && do_all && j == 0) {
                        const double *sc_ub = S_const_ub[slot_den];
                        for (slong a = 0; a < n_cosets && circ_ok; a++) {
                            if (sc_ub && sc_d > 0.0 && sc_d >= sc_ub[a]) continue;
                            for (slong b = 0; b < n_cosets; b++) {
                                slong idx = a * n_cosets + b;
                                double d2_ub = Dall_d[idx] * higham_mul + higham_add;
                                double var_ub = sqrt(d2_ub * inv_N_ub) * (1.0 + 1e-15);
                                double lhs_ub = (var_ub + t_ub) * (1.0 + 1e-15);
                                double rhs_lb = 0.9375 * Gall_abs_lb[idx] * (1.0 - 1e-15);
                                if (!isfinite(lhs_ub) || !isfinite(rhs_lb) || !(rhs_lb > 0.0) || !(lhs_ub < rhs_lb)) {
                                    circ_ok = 0;
                                    break;
                                }
                                double rv = (lhs_ub / rhs_lb) * (1.0 + 1e-14);
                                if (rv > step_max_rat) step_max_rat = rv;
                            }
                        }
                    }
                }
            } else if (circ_ok) {
                /* Exact Arb Step 5 (used for --emit-cert L1, P_sign > 64, or any Arb fallback point) */
                arb_t re_disk_j;
                arb_init(re_disk_j);
                for (slong j = 0; j <= J_act_top && circ_ok; j++) {
                    arb_sub(re_disk_j, re_cur, rsamp_a, 64);
                    arb_mul_2exp_si(re_disk_j, re_disk_j, j);
                    for (int k = 0; k < n_act && circ_ok; k++) {
                        for (slong a = 0; a < n_cosets; a++) {
                            if (arb_ge(re_disk_j, S_const[k] + a))
                                continue;
                            slong idx = j * n_cosets + a;
                            if (use_parseval) {
                                arf_t d2_ub_a;
                                arf_init(d2_ub_a);
                                arb_div_si(lhs_cert, D_bar[k] + idx, N_circ, 96);
                                arb_get_ubound_arf(d2_ub_a, lhs_cert, 96);
                                if (arf_sgn(d2_ub_a) < 0) arf_zero(d2_ub_a);
                                arb_set_arf(lhs_cert, d2_ub_a);
                                arf_clear(d2_ub_a);
                                s1_parseval_variation_arb(lhs_cert, lhs_cert, j, N_circ, use_k1, 96);
                            } else {
                                arb_mul_si(lhs_cert, D_bar[k] + idx, N_circ - 1, 96);
                                arb_div_si(lhs_cert, lhs_cert, N_circ, 96);
                            }
                            arb_add(lhs_cert, lhs_cert, alias_vec + j, 96);

                            acb_abs(g_abs, G_cur[k] + idx, 96);
                            arb_mul_si(rhs_15_16, g_abs, 15, 96);
                            arb_mul_2exp_si(rhs_15_16, rhs_15_16, -4);

                            if (!arb_lt(lhs_cert, rhs_15_16)) {
                                circ_ok = 0;
                                break;
                            }
                            arb_div(rat_a, lhs_cert, rhs_15_16, 64);
                            double rv = arf_get_d(arb_midref(rat_a), ARF_RND_UP);
                            if (rv > step_max_rat) step_max_rat = rv;
                        }
                    }
                    if (circ_ok && do_all && j == 0) {
                        for (slong a = 0; a < n_cosets && circ_ok; a++) {
                            if (arb_ge(re_disk_j, S_const[slot_den] + a))
                                continue;
                            for (slong b = 0; b < n_cosets; b++) {
                                slong idx = a * n_cosets + b;
                                if (use_parseval) {
                                    arf_t d2_ub_a;
                                    arf_init(d2_ub_a);
                                    arb_div_si(lhs_cert, Dall_bar + idx, N_circ, 96);
                                    arb_get_ubound_arf(d2_ub_a, lhs_cert, 96);
                                    if (arf_sgn(d2_ub_a) < 0) arf_zero(d2_ub_a);
                                    arb_set_arf(lhs_cert, d2_ub_a);
                                    arf_clear(d2_ub_a);
                                    arb_sqrt(lhs_cert, lhs_cert, 96);
                                } else {
                                    arb_mul_si(lhs_cert, Dall_bar + idx, N_circ - 1, 96);
                                    arb_div_si(lhs_cert, lhs_cert, N_circ, 96);
                                }
                                arb_add(lhs_cert, lhs_cert, alias_vec + 0, 96);

                                acb_abs(g_abs, Gall_cur + idx, 96);
                                arb_mul_si(rhs_15_16, g_abs, 15, 96);
                                arb_mul_2exp_si(rhs_15_16, rhs_15_16, -4);

                                if (!arb_lt(lhs_cert, rhs_15_16)) {
                                    circ_ok = 0;
                                    break;
                                }
                                arb_div(rat_a, lhs_cert, rhs_15_16, 64);
                                double rv = arf_get_d(arb_midref(rat_a), ARF_RND_UP);
                                if (rv > step_max_rat) step_max_rat = rv;
                            }
                        }
                    }
                }
                arb_clear(re_disk_j);
            }

            if (circ_ok) {
                if (hit_goal) {
                    fmpq_set(tnxt_re_q, tgoal_re_q);
                    fmpq_set(tnxt_im_q, tgoal_im_q);
                } else {
                    arb_t adv;
                    arb_init(adv);
                    arb_mul_si(adv, rho_a, 19, 64);
                    arb_div_si(adv, adv, 20, 64);
                    acb_div_arb(dir_t, diff_t, dist_goal, 64);
                    acb_mul_arb(t_nxt, dir_t, adv, 64);
                    acb_add(t_nxt, t_cur, t_nxt, 64);
                    arb_clear(adv);
                    aux_set_dyadic_double(tnxt_re_q, arf_get_d(arb_midref(acb_realref(t_nxt)), ARF_RND_NEAR), 24);
                    aux_set_dyadic_double(tnxt_im_q, arf_get_d(arb_midref(acb_imagref(t_nxt)), ARF_RND_NEAR), 24);
                }

                fmpq_sub(q_d1, tnxt_re_q, tcur_re_q);
                fmpq_sub(q_d2, tnxt_im_q, tcur_im_q);
                int moved = !(fmpq_is_zero(q_d1) && fmpq_is_zero(q_d2));
                fmpq_mul(q_d1, q_d1, q_d1);
                fmpq_mul(q_d2, q_d2, q_d2);
                fmpq_add(q_d1, q_d1, q_d2);
                fmpq_mul(q_r2, rho_q, rho_q);
                int in_disk = moved && (fmpq_cmp(q_d1, q_r2) <= 0);

                if (in_disk) {
                    arb_set_fmpq(acb_realref(t_nxt), tnxt_re_q, c_prec);
                    arb_set_fmpq(acb_imagref(t_nxt), tnxt_im_q, c_prec);
                    if (aux_eval_point_topdown_ex(
                            hints_nxt, G_nxt, hall_nxt, Gall_nxt, ctx, t_nxt,
                            hints_cur, hall_cur, J_act_top, J_seed, J_seed, j_top, c_prec, &ws_main,
                            &actx, p_lhr, p_lhi, p_lhd,
                            lh_valid ? lh_all_re : NULL, lh_valid ? lh_all_im : NULL, lh_valid ? lh_all_rad : NULL,
                            stats) == 0 &&
                        aux_trace_append_step(trace_out, tcur_re_q, tcur_im_q, tnxt_re_q, tnxt_im_q,
                                              rho_q, delta_q, N_circ, j_top, J_act_top, step_max_rat) == 0) {
                        if (use_parseval && !hit_goal && re_cur_d > 0.0) {
                            double cur_frac = rho_d / re_cur_d;
                            double ctrl = (step_max_rat > 1e-6) ? (0.84 / step_max_rat) : 1.50;
                            if (ctrl < 0.72) ctrl = 0.72;
                            if (ctrl > 1.50) ctrl = 1.50;
                            double nxt_frac = cur_frac * ctrl;
                            double cap_frac = use_k1 ? 0.46875 : 0.375;
                            if (nxt_frac > cap_frac) nxt_frac = cap_frac;
                            if (nxt_frac < 1e-5) nxt_frac = 1e-5;
                            rho_hint_frac = nxt_frac;
                            /* Detour off the real axis only when genuinely stalled on a real-axis zero (< 0.05%) */
                            if (detour_phase == 0 && cur_frac < 5e-4 && re_cur_d > 1.005) {
                                double wp_re = 0.5 * (re_cur_d + 1.0);
                                double wp_im = (double)detour_sign * fmax(0.35, 0.35 * re_cur_d);
                                aux_set_dyadic_double(tgoal_re_q, wp_re, 12);
                                aux_set_dyadic_double(tgoal_im_q, wp_im, 12);
                                detour_phase = 1;
                                detour_sign = -detour_sign;
                                rho_hint_frac = fmin(0.05, 8.0 * cur_frac);
                            }
                        }
                        fmpq_set(tcur_re_q, tnxt_re_q);
                        fmpq_set(tcur_im_q, tnxt_im_q);
                        acb_set(t_cur, t_nxt);
                        for (int k = 0; k < n_act; k++) {
                            acb_ptr sw = hints_cur[k]; hints_cur[k] = hints_nxt[k]; hints_nxt[k] = sw;
                            sw = G_cur[k]; G_cur[k] = G_nxt[k]; G_nxt[k] = sw;
                        }
                        if (do_all) {
                            acb_ptr sw = hall_cur; hall_cur = hall_nxt; hall_nxt = sw;
                            sw = Gall_cur; Gall_cur = Gall_nxt; Gall_nxt = sw;
                        }
                        if (step_max_rat > max_cert_ratio) max_cert_ratio = step_max_rat;
                        total_steps++;
                        total_evals++;
                        step_ok = 1;
                        break;
                    }
                }
            }

            rho_d *= 0.5;
        }

        if (!step_ok) {
            if (detour_phase == 0) {
                double rc = arf_get_d(arb_midref(acb_realref(t_cur)), ARF_RND_NEAR);
                double wp_re = 0.5 * (rc + 1.0);
                double wp_im = (double)detour_sign * fmax(0.35, 0.35 * rc);
                aux_set_dyadic_double(tgoal_re_q, wp_re, 12);
                aux_set_dyadic_double(tgoal_im_q, wp_im, 12);
                detour_phase = 1;
                detour_sign = -detour_sign;
                rho_hint_frac = use_parseval ? 0.05 : 0.15625;
                continue;
            }
            if (use_parseval && detour_phase == 1) {
                /* Flip detour half-plane once if first detour direction was blocked by a nearby zero */
                fmpq_neg(tgoal_im_q, tgoal_im_q);
                detour_phase = 3;
                rho_hint_frac = 0.05;
                continue;
            }
            break;
        }
    }

    if (reached_one) {
        for (int k = 0; k < n_act; k++)
            _acb_vec_set(hints_out[k], hints_cur[k], S_len);
        if (do_all)
            _acb_vec_set(hints_all_den_out, hall_cur, n_all);
        if (cert_out != NULL) {
            cert_out->inv3_certified = 1;
            cert_out->K_steps = total_steps;
            cert_out->J_seed = J_seed;
            cert_out->J_init = J_init;
            cert_out->P_sign = c_prec;
            cert_out->d_ord = 1;
            cert_out->N_fft = 1;
            cert_out->arc_evals = total_evals;
            cert_out->stage1_buf_bytes = (size_t)(n_act * S_len + (do_all ? n_all : 0)) * (sizeof(acb_struct) + sizeof(arb_struct));
            cert_out->max_bh_ratio = max_cert_ratio;
            cert_out->max_step_ratio = max_cert_ratio;
        }
    }

    for (int t = 0; t < omp_pool_n; t++) aux_s1_ws_clear(omp_lws + t);
    free(omp_lws);
    s1_aux_ctx_clear(&actx);
    free(aux_x0_M_tbl);
    free(alias_d_ub);
    free(min_G_act);
    for (int k = 0; k < n_act; k++) {
        free(S_const_ub[k]);
        free(G_abs_lb[k]); free(D2_d[k]);
        free(F1_re[k]); free(F1_im[k]); free(F1_rad[k]);
        free(lh_re[k]); free(lh_im[k]); free(lh_rad[k]);
        free(Gc_re[k]); free(Gc_im[k]); free(Gc_rad[k]);
    }
    free(Gall_abs_lb); free(Dall_d);
    free(lh_all_re); free(lh_all_im); free(lh_all_rad);
    free(Gallc_re);  free(Gallc_im);  free(Gallc_rad);
    aux_s1_ws_clear(&ws_main);
    fmpq_clear(tcur_re_q); fmpq_clear(tcur_im_q);
    fmpq_clear(tgoal_re_q); fmpq_clear(tgoal_im_q);
    fmpq_clear(tnxt_re_q); fmpq_clear(tnxt_im_q);
    fmpq_clear(rho_q); fmpq_clear(delta_q); fmpq_clear(rho_max_q);
    fmpq_clear(q_d1); fmpq_clear(q_d2); fmpq_clear(q_r2);
    _arb_vec_clear(M_j_vec, J_seed + 1);
    _arb_vec_clear(M_cand_vec, J_seed + 1);
    _arb_vec_clear(alias_vec, J_seed + 1);
    _arb_vec_clear(alias_cand, J_seed + 1);
    arb_clear(dist_goal); arb_clear(re_cur); arb_clear(delta_a);
    arb_clear(rho_a); arb_clear(rsamp_a); arb_clear(rho_max_a); arb_clear(r_ratio);
    arb_clear(re_min_disk); arb_clear(re_min_samp); arb_clear(re_min_delta);
    arb_clear(M_j_arr_tmp); arb_clear(alias_ub); arb_clear(rhs_15_16);
    arb_clear(lhs_cert); arb_clear(g_abs); arb_clear(min_g_j); arb_clear(rat_a);
    arb_clear(chk_tail); arb_clear(lim_16); arb_clear(p_thresh);
    acb_clear(t_cur); acb_clear(t_goal); acb_clear(t_nxt);
    acb_clear(diff_t); acb_clear(dir_t); acb_clear(w_q);
    if (do_all) {
        _acb_vec_clear(hall_cur, n_all); _acb_vec_clear(hall_nxt, n_all);
        _acb_vec_clear(Gall_cur, n_all); _acb_vec_clear(Gall_nxt, n_all);
        _arb_vec_clear(Dall_bar, n_all);
    }
    for (int k = 0; k < n_act; k++) {
        _arb_vec_clear(S_const[k], n_cosets);
        _acb_vec_clear(hints_cur[k], S_len);
        _acb_vec_clear(hints_nxt[k], S_len);
        _acb_vec_clear(G_cur[k], S_len);
        _acb_vec_clear(G_nxt[k], S_len);
        _arb_vec_clear(D_bar[k], S_len);
    }

    return reached_one ? 0 : -2;
}

static int aux_stage1_stream_pc(
    acb_ptr *hints_out,
    const aux_ctx_t *ctx,
    slong J_seed,
    slong J_init,
    slong P_sign,
    theta_stage1_cert_t *cert_out,
    theta_cert_s1_trace_t *trace_out,
    theta_doubling_stats_t *stats)
{
    return aux_stage1_stream_pc_ex(hints_out, NULL, ctx, J_seed, J_init, P_sign, cert_out, trace_out, stats);
}

/* ============================================================================
 * Stage 2: Single M = 1 Exponent-Separated Six-Point Backward Ladder
 * ============================================================================ */

static int aux_stage2_m1_pass(
    acb_ptr g_red_out,
    fmpz *e_k0_out,          /* length 2^s: cached exp(-pi * d_base) exponent */
    arb_ptr m_k0_out,        /* length 2^s: cached exp(-pi * d_base) mantissa */
    const aux_ctx_t *ctx,
    acb_ptr const *hints_s1, /* array of n_active ptrs, each (J_seed + 1) * n_cosets */
    slong J_seed,
    slong J_hi,
    slong P_hi,
    theta_doubling_stats_t *stats)
{
    const slong s = ctx->s;
    const slong n_cosets = ctx->n_cosets;
    const int n_act = ctx->n_active;
    const int n_all_m = ctx->is_unshifted_z ? 3 : 6;
    const slong exp_prec = P_hi + J_hi + 64;
    const slong init_prec = exp_prec + ctx->max_d_bits + (J_hi + 1) + 48;

    /* Maintain top-down O(2^s * B) arb_sqrt exponent-separated tables for all m in all_ms:
     *   (e_hi[m], m_hi[m]) at level k = j + 1
     *   (e_lo[m], m_lo[m]) at level k = j */
    fmpz *e_hi[6] = {NULL};
    arb_ptr m_hi[6] = {NULL};
    fmpz *e_lo[6] = {NULL};
    arb_ptr m_lo[6] = {NULL};

    for (int m = 0; m < n_all_m; m++) {
        e_hi[m] = _fmpz_vec_init(n_cosets);
        m_hi[m] = _arb_vec_init(n_cosets);
        e_lo[m] = _fmpz_vec_init(n_cosets);
        m_lo[m] = _arb_vec_init(n_cosets);
        theta_exp_stepper_init(e_hi[m], m_hi[m], ctx->d_by_m[m], n_cosets, J_hi + 1, exp_prec, init_prec);
        for (slong c = 0; c < n_cosets; c++) {
            fmpz_set(e_lo[m] + c, e_hi[m] + c);
            arb_set(m_lo[m] + c, m_hi[m] + c);
        }
        theta_exp_stepper_step_down(e_lo[m], m_lo[m], n_cosets, exp_prec);
    }

    acb_ptr cur_m[4], nxt_m[4];
    for (int k = 0; k < n_act; k++) {
        cur_m[k] = _acb_vec_init(n_cosets);
        nxt_m[k] = _acb_vec_init(n_cosets);
    }
    acb_ptr g1_top_p1 = _acb_vec_init(n_cosets);
    acb_ptr cur_0     = _acb_vec_init(n_cosets);
    acb_ptr nxt_0     = _acb_vec_init(n_cosets);
    acb_ptr G_tmp     = _acb_vec_init(n_cosets);

    /* Initialize levels J_hi + 1 (m = 1) and J_hi (all active m) with certified Arb tail balls */
    arb_t tail_p1, tail_hi, one_a;
    arb_init(tail_p1); arb_init(tail_hi); arb_init(one_a);
    arb_one(one_a);
    theta_top_tail_bound_arb(tail_p1, s, J_hi + 1, one_a, ctx->delta_min, ctx->lam1_sq, 128);
    theta_top_tail_bound_arb(tail_hi, s, J_hi,     one_a, ctx->delta_min, ctx->lam1_sq, 128);
    arb_clear(one_a);

    int ok = arb_is_finite(tail_p1) && arb_is_finite(tail_hi);

    if (ok) {
        #pragma omp parallel for schedule(static) num_threads(aux_clamp_threads(n_cosets)) if (!omp_in_parallel() && P_hi >= 4096 && n_cosets >= 4)
        for (slong a = 0; a < n_cosets; a++) {
            aux_eval_exp_i_pi_pow2(g1_top_p1 + a, ctx->qX_by_slot[0] + a, J_hi + 1, P_hi);
            acb_add_error_arb(g1_top_p1 + a, tail_p1);
            for (int k = 0; k < n_act; k++) {
                aux_eval_exp_i_pi_pow2(cur_m[k] + a, ctx->qX_by_slot[k] + a, J_hi, P_hi);
                acb_add_error_arb(cur_m[k] + a, tail_hi);
            }
        }
    }
    arb_clear(tail_p1);
    arb_clear(tail_hi);

    /* Tie-free algebraic recovery of g_{., J_hi}(0) = N_{., J_hi}^{(0)} / g_{., J_hi}(2 z_t) */
    if (ok) {
        if (aux_addition_div_cached_real(
                cur_0, g1_top_p1, g1_top_p1, cur_m[1],
                e_hi[1], m_hi[1], e_hi[1], m_hi[1],
                e_lo[0], m_lo[0], e_lo[2], m_lo[2],
                1, s, P_hi, stats) != 0) {
            ok = 0;
        }
    }

    /* Step exponentials down so entering loop j = J_hi - 1:
     *   (e_hi, m_hi) is at level j + 1 = J_hi
     *   (e_lo, m_lo) is at level j     = J_hi - 1 */
    if (ok) {
        for (int m = 0; m < n_all_m; m++) {
            fmpz *sw_e = e_hi[m]; e_hi[m] = e_lo[m]; e_lo[m] = sw_e;
            arb_ptr sw_m = m_hi[m]; m_hi[m] = m_lo[m]; m_lo[m] = sw_m;
            for (slong c = 0; c < n_cosets; c++) {
                fmpz_set(e_lo[m] + c, e_hi[m] + c);
                arb_set(m_lo[m] + c, m_hi[m] + c);
            }
            theta_exp_stepper_step_down(e_lo[m], m_lo[m], n_cosets, exp_prec);
        }
    }

    acb_t tau_c;
    acb_init(tau_c);

    /* Backward 6-point ladder: j = J_hi - 1 down to 1 */
    for (slong j = J_hi - 1; j >= 1 && ok; j--) {
        acb_one(tau_c);
        acb_mul_2exp_si(tau_c, tau_c, j + 1);

        for (int k = 0; k < n_act && ok; k++) {
            int m_id = ctx->active_ms[k];
            int collapsed = (theta_doubling_gap_collapse_batch(
                                 G_tmp, cur_0, cur_m[k], ctx->gap_by_m[m_id],
                                 tau_c, s, 1, P_hi, stats) == 0);
            if (!collapsed) {
                if (theta_doubling_step_scalar_cached_exp(
                        G_tmp, cur_0, cur_m[k],
                        ctx->d_by_m[0], ctx->d_by_m[m_id],
                        ctx->d_max_by_m[m_id], NULL, ctx->gap_per_m[m_id],
                        e_hi[0], m_hi[0], e_hi[m_id], m_hi[m_id],
                        exp_prec, tau_c, s, P_hi, ctx->L_bits, ctx->B_bits, 1, stats) != 0) {
                    ok = 0;
                    break;
                }
            }

            #pragma omp parallel num_threads(aux_clamp_threads(n_cosets)) if (!omp_in_parallel() && P_hi >= 4096 && n_cosets >= 4)
            {
                acb_t lead_h;
                acb_init(lead_h);
                #pragma omp for schedule(static)
                for (slong a = 0; a < n_cosets; a++) {
                    int lok;
                    #pragma omp atomic read
                    lok = ok;
                    if (!lok) continue;

                    acb_srcptr h_ptr;
                    if (j <= J_seed) {
                        h_ptr = hints_s1[k] + j * n_cosets + a;
                    } else {
                        aux_eval_exp_i_pi_pow2(lead_h, ctx->qX_by_slot[k] + a, j, 64);
                        h_ptr = lead_h;
                    }
                    if (!aux_sqrt_lock(nxt_m[k] + a, G_tmp + a, h_ptr, 1, P_hi)) {
                        #pragma omp atomic write
                        ok = 0;
                    }
                }
                acb_clear(lead_h);
            }
        }

        /* Recover g_{., j}(0) algebraically from cur_m[0] (m=1 at j+1) and nxt_m[1] (m=2 at j) */
        if (ok) {
            if (aux_addition_div_cached_real(
                    nxt_0, cur_m[0], cur_m[0], nxt_m[1],
                    e_hi[1], m_hi[1], e_hi[1], m_hi[1],
                    e_lo[0], m_lo[0], e_lo[2], m_lo[2],
                    1, s, P_hi, stats) != 0) {
                ok = 0;
                break;
            }
        }

        /* Advance level pointers and step exponentials down by 1 */
        if (ok) {
            for (int k = 0; k < n_act; k++) {
                acb_ptr sw = cur_m[k]; cur_m[k] = nxt_m[k]; nxt_m[k] = sw;
            }
            acb_ptr sw0 = cur_0; cur_0 = nxt_0; nxt_0 = sw0;

            for (int m = 0; m < n_all_m; m++) {
                fmpz *sw_e = e_hi[m]; e_hi[m] = e_lo[m]; e_lo[m] = sw_e;
                arb_ptr sw_m = m_hi[m]; m_hi[m] = m_lo[m]; m_lo[m] = sw_m;
                for (slong c = 0; c < n_cosets; c++) {
                    fmpz_set(e_lo[m] + c, e_hi[m] + c);
                    arb_set(m_lo[m] + c, m_hi[m] + c);
                }
                theta_exp_stepper_step_down(e_lo[m], m_lo[m], n_cosets, exp_prec);
            }
#if defined(__GLIBC__)
            if (P_hi >= 1000000) malloc_trim(0);
#endif
        }
    }

    /* Step 5: Level-0 target recovery (only ONE sign-locked doubling at j = 0: m_den!)
     *   Unshifted: m_den = 2 (slot 1), m_left = 1 (slot 0), m_tgt = 0
     *   Shifted  : m_den = 5 (slot 3), m_left = 4 (slot 2), m_tgt = 3 */
    if (ok) {
        const int slot_den  = ctx->is_unshifted_z ? 1 : 3;
        const int slot_left = ctx->is_unshifted_z ? 0 : 2;
        const int m_den     = ctx->active_ms[slot_den];
        const int m_left    = ctx->active_ms[slot_left];
        const int m_tgt     = ctx->is_unshifted_z ? 0 : 3;

        /* At j = 0: e_hi is at level k = 1, e_lo is at level k = 0 */
        acb_one(tau_c);
        acb_mul_2exp_si(tau_c, tau_c, 1); /* 2^{0+1} = 2 */

        int collapsed = (theta_doubling_gap_collapse_batch(
                             G_tmp, cur_0, cur_m[slot_den], ctx->gap_by_m[m_den],
                             tau_c, s, 1, P_hi, stats) == 0);
        if (!collapsed) {
            if (theta_doubling_step_scalar_cached_exp(
                    G_tmp, cur_0, cur_m[slot_den],
                    ctx->d_by_m[0], ctx->d_by_m[m_den],
                    ctx->d_max_by_m[m_den], NULL, ctx->gap_per_m[m_den],
                    e_hi[0], m_hi[0], e_hi[m_den], m_hi[m_den],
                    exp_prec, tau_c, s, P_hi, ctx->L_bits, ctx->B_bits, 1, stats) != 0) {
                ok = 0;
            }
        }

        if (ok) {
            #pragma omp parallel for schedule(static) num_threads(aux_clamp_threads(n_cosets)) if (!omp_in_parallel() && P_hi >= 4096 && n_cosets >= 4)
            for (slong a = 0; a < n_cosets; a++) {
                int lok;
                #pragma omp atomic read
                lok = ok;
                if (!lok) continue;

                if (!aux_sqrt_lock(nxt_m[slot_den] + a, G_tmp + a, hints_s1[slot_den] + a, 1, P_hi)) {
                    #pragma omp atomic write
                    ok = 0;
                }
            }
        }

        if (ok) {
            if (aux_addition_div_cached_real(
                    g_red_out,
                    cur_m[slot_left], cur_m[0], nxt_m[slot_den],
                    e_hi[m_left], m_hi[m_left], e_hi[1], m_hi[1],
                    e_lo[m_tgt],  m_lo[m_tgt],  e_lo[m_den], m_lo[m_den],
                    ctx->is_unshifted_z ? 1 : 0, s, P_hi, stats) != 0) {
                ok = 0;
            }
        }

        /* Export cached k = 0 exponential for m_tgt to skip exp() in finalize! */
        if (ok && e_k0_out != NULL && m_k0_out != NULL) {
            for (slong c = 0; c < n_cosets; c++) {
                fmpz_set(e_k0_out + c, e_lo[m_tgt] + c);
                arb_set(m_k0_out + c, m_lo[m_tgt] + c);
            }
        }
    }

    acb_clear(tau_c);
    _acb_vec_clear(G_tmp, n_cosets);
    _acb_vec_clear(nxt_0, n_cosets);
    _acb_vec_clear(cur_0, n_cosets);
    _acb_vec_clear(g1_top_p1, n_cosets);
    for (int k = 0; k < n_act; k++) {
        _acb_vec_clear(cur_m[k], n_cosets);
        _acb_vec_clear(nxt_m[k], n_cosets);
    }
    for (int m = 0; m < n_all_m; m++) {
        _fmpz_vec_clear(e_hi[m], n_cosets);
        _arb_vec_clear(m_hi[m], n_cosets);
        _fmpz_vec_clear(e_lo[m], n_cosets);
        _arb_vec_clear(m_lo[m], n_cosets);
    }

    return ok ? 0 : -1;
}

/* ============================================================================
 * Public Entry Points: Algorithm A.5 (Theorem 4.5, M = 1) + Cert Capture
 * ============================================================================ */

void theta_aux_shift_cert_init(theta_aux_shift_cert_t *ac, slong s)
{
    if (!ac) return;
    memset(ac, 0, sizeof(*ac));
    if (s < 1 || s > THETA_MAX_RANK) return;
    ac->s = s;
    ac->n_cosets = WORD(1) << s;
    theta_stage0_init(&ac->st, s);
    theta_cert_s1_trace_init(&ac->trace);
}

void theta_aux_shift_cert_clear(theta_aux_shift_cert_t *ac)
{
    if (!ac) return;
    for (int k = 0; k < ac->n_active; k++) {
        if (ac->t_slot[k]) _fmpq_vec_clear(ac->t_slot[k], ac->s);
        if (ac->u_slot[k]) _fmpq_vec_clear(ac->u_slot[k], ac->s);
        theta_node_voronoi_clear(&ac->nv_slot[k]);
        if (ac->hints_s1[k]) _acb_vec_clear(ac->hints_s1[k], (ac->J_seed + 1) * ac->n_cosets);
    }
    theta_cert_s1_trace_clear(&ac->trace);
    theta_stage0_clear(&ac->st);
    memset(ac, 0, sizeof(*ac));
}

int theta_solve_aux_shift_capture(
    theta_output_t *out,
    theta_aux_shift_cert_t *cert_cap,
    const theta_input_t *in,
    const theta_opts_t *opts_in)
{
    if (!out || !in) return -1;
    if (in->s < 1 || in->s > THETA_MAX_RANK) return -1;
    if (in->B < 1 || in->B > THETA_MAX_PREC_BITS) return -1;
    if (out->s != in->s || out->n_cosets != (WORD(1) << in->s) ||
        !out->g || !out->theta_tilde) return -1;
    if (in->has_shift && (!in->u || !in->w)) return -1;

    double t_all_start = aux_now_ms();
    theta_opts_t opts;
    if (opts_in != NULL) opts = *opts_in;
    else theta_opts_default(&opts);

    if (opts.num_threads < 0 || opts.num_threads > THETA_MAX_THREADS)
        return -1;
    if (opts.num_threads > 0) {
#ifdef _OPENMP
        omp_set_num_threads(opts.num_threads);
#endif
    }

    const slong s = in->s;
    const slong n_cosets = WORD(1) << s;
    const slong B = in->B;
    const slong L_bits = aux_input_bit_length(in);

    /* Stage 0: Algorithm A.1 (exact rational LLL, quasi-periodicity, VR(Y_red), L_W_hat) */
    double t0_start = aux_now_ms();
    theta_stage0_t st;
    theta_stage0_init(&st, s);
    int rc0 = theta_stage0_prepare(&st, in, 0);
    double t0_ms = aux_now_ms() - t0_start;
    if (rc0 != 0) {
        theta_stage0_clear(&st);
        return -10 + rc0;
    }

    /* Check if reduced target shift (u', t') is identically zero (collapses 6 -> 3 points!) */
    int is_unshifted_z = !st.has_shift;
    if (!is_unshifted_z) {
        is_unshifted_z = 1;
        for (slong i = 0; i < s; i++) {
            if (!fmpq_is_zero(st.u_prime + i) || !fmpq_is_zero(st.t_prime + i)) {
                is_unshifted_z = 0;
                break;
            }
        }
    }

    const int n_act = is_unshifted_z ? 2 : 4;
    const int active_ms[4] = {1, 2, 4, 5};

    double mu_sq_d = arf_get_d(arb_midref(st.mu_sq), ARF_RND_DOWN);
    double mu_d = (mu_sq_d > 0.0) ? sqrt(mu_sq_d) : 0.9;
    double aw_cap_fast = 0.18 * mu_d;
    double aw_cap_cons = mu_d / (16.0 * (double)(s + 4));

    theta_rng_t rng;
    theta_rng_seed(&rng, opts.seed ^ 0xA5A5A5A5263ULL);

    const int max_trials = (opts.max_trials > 0) ? opts.max_trials : 16;
    const slong B_shift = (cert_cap != NULL) ? 16 : 32; /* Cleaner rationals for Lean Tier-3A certs */

    for (int trial = 1; trial <= max_trials; trial++) {
        double aw_cap = (trial <= 4) ? aw_cap_fast : aw_cap_cons;

        /* 1. Parallel Stage-0 best-of-N candidate screening to maximize delta_min (cuts J_seed & N_circ!) */
        const int n_cand = (s <= 10) ? 12 : ((s == 11) ? 4 : 2);
        fmpq **cand_aw = (fmpq **)calloc((size_t)n_cand, sizeof(fmpq *));
        fmpq **cand_ut = (fmpq **)calloc((size_t)n_cand, sizeof(fmpq *));
        /* Draw all candidates deterministically on main thread before parallel Voronoi screening */
        for (int cand = 0; cand < n_cand; cand++) {
            double *raw_aw = (double *)malloc((size_t)s * sizeof(double));
            double norm2 = 0.0;
            for (slong i = 0; i < s; i++) {
                raw_aw[i] = theta_rng_gauss(&rng);
                norm2 += raw_aw[i] * raw_aw[i];
            }
            if (!(norm2 > 1e-18)) {
                raw_aw[0] = 1.0;
                norm2 = 1.0;
            }
            double inv_norm = 1.0 / sqrt(norm2);
            double rad_aw = aw_cap * (0.35 + 0.55 * pow(theta_rng_uniform01(&rng), 1.0 / (double)s));

            cand_aw[cand] = _fmpq_vec_init(s);
            cand_ut[cand] = _fmpq_vec_init(s);
            for (slong i = 0; i < s; i++) {
                aux_set_dyadic_double(cand_aw[cand] + i, raw_aw[i] * inv_norm * rad_aw, B_shift);
                aux_set_dyadic_double(cand_ut[cand] + i, theta_rng_uniform01(&rng) - 0.5, B_shift);
            }
            free(raw_aw);
        }

        fmpq **cand_t = (fmpq **)calloc((size_t)(n_cand * 4), sizeof(fmpq *));
        fmpq **cand_u = (fmpq **)calloc((size_t)(n_cand * 4), sizeof(fmpq *));
        theta_node_voronoi_t *cand_nv = (theta_node_voronoi_t *)calloc((size_t)(n_cand * 4), sizeof(theta_node_voronoi_t));
        int *cand_ok = (int *)calloc((size_t)n_cand, sizeof(int));
        double *cand_delta = (double *)calloc((size_t)n_cand, sizeof(double));

        double t0_aux_start = aux_now_ms();
        #pragma omp parallel for schedule(dynamic) num_threads(aux_clamp_threads(n_cand)) if (!omp_in_parallel() && n_cand >= 2 && s >= 3)
        for (int cand = 0; cand < n_cand; cand++) {
            fmpq_mat_t rhs_m, sol_m;
            fmpq_mat_init(rhs_m, s, 1);
            fmpq_mat_init(sol_m, s, 1);
            fmpq_t prod_q;
            fmpq_init(prod_q);
            for (slong i = 0; i < s; i++) {
                fmpq_zero(fmpq_mat_entry(rhs_m, i, 0));
                for (slong k = 0; k < s; k++) {
                    fmpq_mul(prod_q, fmpq_mat_entry(st.L_W_hat, k, i), cand_aw[cand] + k);
                    fmpq_add(fmpq_mat_entry(rhs_m, i, 0), fmpq_mat_entry(rhs_m, i, 0), prod_q);
                }
                fmpq_neg(fmpq_mat_entry(rhs_m, i, 0), fmpq_mat_entry(rhs_m, i, 0));
            }
            fmpq_clear(prod_q);

            int solve_ok = fmpq_mat_solve(sol_m, st.Y_red, rhs_m);
            fmpq_mat_clear(rhs_m);
            if (!solve_ok) {
                fmpq_mat_clear(sol_m);
                continue;
            }

            int cv_ok = 1;
            double c_delta = 1e300;
            for (int k = 0; k < n_act; k++) {
                int idx = cand * 4 + k;
                cand_t[idx] = _fmpq_vec_init(s);
                cand_u[idx] = _fmpq_vec_init(s);
                theta_node_voronoi_init(&cand_nv[idx], s);
                int m_id = active_ms[k];
                int mult_t = (m_id == 2 || m_id == 5) ? 2 : 1;
                int add_z  = (m_id >= 4);
                for (slong i = 0; i < s; i++) {
                    fmpq_mul_si(cand_t[idx] + i, fmpq_mat_entry(sol_m, i, 0), mult_t);
                    fmpq_mul_si(cand_u[idx] + i, cand_ut[cand] + i, mult_t);
                    if (add_z) {
                        fmpq_add(cand_t[idx] + i, cand_t[idx] + i, st.t_prime + i);
                        fmpq_add(cand_u[idx] + i, cand_u[idx] + i, st.u_prime + i);
                    }
                }
                if (cv_ok) {
                    if (theta_node_voronoi_compute_ex(&cand_nv[idx], st.Y_red, cand_t[idx], opts.voronoi_backend) != 0) {
                        cv_ok = 0;
                    } else {
                        double gk = aux_fmpq_to_double_down(cand_nv[idx].gap_z);
                        if (gk < c_delta) c_delta = gk;
                    }
                }
            }
            fmpq_mat_clear(sol_m);
            cand_ok[cand] = cv_ok;
            cand_delta[cand] = c_delta;
        }
        double t0_aux_ms = aux_now_ms() - t0_aux_start;

        int best_cand = -1;
        double best_delta_d = -1.0;
        for (int cand = 0; cand < n_cand; cand++) {
            if (cand_ok[cand] && cand_delta[cand] > best_delta_d) {
                best_delta_d = cand_delta[cand];
                best_cand = cand;
            }
        }

        fmpq *t_slot[4] = {NULL}, *u_slot[4] = {NULL};
        theta_node_voronoi_t nv_slot[4];
        for (int cand = 0; cand < n_cand; cand++) {
            _fmpq_vec_clear(cand_aw[cand], s);
            _fmpq_vec_clear(cand_ut[cand], s);
            for (int k = 0; k < n_act; k++) {
                int idx = cand * 4 + k;
                if (cand == best_cand) {
                    t_slot[k] = cand_t[idx];
                    u_slot[k] = cand_u[idx];
                    nv_slot[k] = cand_nv[idx];
                } else {
                    if (cand_t[idx]) _fmpq_vec_clear(cand_t[idx], s);
                    if (cand_u[idx]) _fmpq_vec_clear(cand_u[idx], s);
                    if (cand_nv[idx].s > 0) theta_node_voronoi_clear(&cand_nv[idx]);
                }
            }
        }
        free(cand_aw); free(cand_ut);
        free(cand_t); free(cand_u); free(cand_nv);
        free(cand_ok); free(cand_delta);

        if (best_cand < 0)
            continue;
        int vor_ok = 1;
        if (cert_cap != NULL) {
            for (int k = 0; k < n_act; k++) {
                if (theta_verify_node_voronoi_cert(&nv_slot[k], st.Y_red, t_slot[k]) != 0)
                    vor_ok = 0;
            }
        }

        /* Assemble aux_ctx_t and certify strictly positive delta_min across all active_ms */
        aux_ctx_t ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.s = s;
        ctx.n_cosets = n_cosets;
        ctx.is_unshifted_z = is_unshifted_z;
        ctx.n_active = n_act;
        ctx.L_bits = L_bits;
        ctx.B_bits = B;
        fmpq_init(ctx.delta_min);
        fmpq_init(ctx.lam1_sq);
        fmpq_set(ctx.lam1_sq, st.lam1_sq);
        for (int m = 0; m < 6; m++) {
            fmpq_init(ctx.d_max_by_m[m]);
            fmpq_init(ctx.gap_by_m[m]);
        }

        ctx.d_by_m[0] = st.d0;
        ctx.d_by_m[3] = st.has_shift ? st.dz : st.d0;

        double delta_min_d = 1e300;
        if (vor_ok) {
            for (int k = 0; k < n_act; k++) {
                int m_id = active_ms[k];
                ctx.active_ms[k] = m_id;
                ctx.d_by_m[m_id] = nv_slot[k].dz;
                ctx.gap_per_m[m_id] = nv_slot[k].gap_z_per_coset;
                fmpq_set(ctx.d_max_by_m[m_id], nv_slot[k].d_max_z);
                fmpq_set(ctx.gap_by_m[m_id], nv_slot[k].gap_z);

                if (k == 0 || fmpq_cmp(nv_slot[k].gap_z, ctx.delta_min) < 0)
                    fmpq_set(ctx.delta_min, nv_slot[k].gap_z);

                double gk = aux_fmpq_to_double_down(nv_slot[k].gap_z);
                if (gk < delta_min_d) delta_min_d = gk;
            }
        }

        if (!vor_ok || fmpq_sgn(ctx.delta_min) <= 0 || !(delta_min_d > 1e-12)) {
            fmpq_clear(ctx.delta_min);
            fmpq_clear(ctx.lam1_sq);
            for (int m = 0; m < 6; m++) {
                fmpq_clear(ctx.d_max_by_m[m]);
                fmpq_clear(ctx.gap_by_m[m]);
            }
            for (int k = 0; k < n_act; k++) {
                _fmpq_vec_clear(t_slot[k], s);
                _fmpq_vec_clear(u_slot[k], s);
                theta_node_voronoi_clear(&nv_slot[k]);
            }
            continue;
        }

        /* Compute max_d_bits and exact rational leading phases qX_m[a] */
        slong max_db = aux_max_fmpq_bits(ctx.d_by_m[0], n_cosets);
        if (!is_unshifted_z) {
            slong b3 = aux_max_fmpq_bits(ctx.d_by_m[3], n_cosets);
            if (b3 > max_db) max_db = b3;
        }
        for (int k = 0; k < n_act; k++) {
            int m_id = active_ms[k];
            slong bm = aux_max_fmpq_bits(ctx.d_by_m[m_id], n_cosets);
            if (bm > max_db) max_db = bm;

            ctx.qX_by_slot[k] = _fmpq_vec_init(n_cosets);
            fmpq_t qx, lu;
            fmpq_init(qx); fmpq_init(lu);
            for (slong a = 0; a < n_cosets; a++) {
                aux_exact_quad_doubled(qx, st.X_red, nv_slot[k].v0_z_doubled, a, s);
                aux_exact_linear_doubled(lu, u_slot[k], nv_slot[k].v0_z_doubled, a, s);
                fmpq_add(ctx.qX_by_slot[k] + a, qx, lu);
            }
            fmpq_clear(qx); fmpq_clear(lu);
        }
        ctx.max_d_bits = max_db;

        /* Determine B-independent J_seed in pure Arb (smallest J >= 1 with tail < 1/16) */
        arb_t tail_chk, one_a, lim_16;
        arb_init(tail_chk); arb_init(one_a); arb_init(lim_16);
        arb_one(one_a);
        arb_set_si(lim_16, 1);
        arb_mul_2exp_si(lim_16, lim_16, -4);

        slong J_seed = (slong)ceil(log2(fmax(2.0, 0.26 * (double)(s + 6) / delta_min_d)));
        if (J_seed < 1) J_seed = 1;
        while (J_seed > 1) {
            theta_top_tail_bound_arb(tail_chk, s, J_seed - 1, one_a, ctx.delta_min, ctx.lam1_sq, 128);
            if (!arb_lt(tail_chk, lim_16)) break;
            J_seed--;
        }
        while (J_seed < 100) {
            theta_top_tail_bound_arb(tail_chk, s, J_seed, one_a, ctx.delta_min, ctx.lam1_sq, 128);
            if (arb_lt(tail_chk, lim_16)) break;
            J_seed++;
        }

        /* Stage 1: Zero-error Single-Circle Streaming-PC on active_ms
         * Try 64-bit AVX-512 double-ball first (when not emitting cert), escalating cleanly on failure! */
        double t1_start = aux_now_ms();
        slong P_sign_hi = max_db + 2 * J_seed + 64;
        if (P_sign_hi < 96) P_sign_hi = 96;
        slong P_sign = (cert_cap != NULL)
            ? ((max_db <= 8 && J_seed <= 16) ? 64 : P_sign_hi)
            : 64;
        if (P_sign < 64) P_sign = 64;

        acb_ptr hints_s1[4] = {NULL, NULL, NULL, NULL};
        theta_stage1_cert_t cert;
        memset(&cert, 0, sizeof(cert));
        theta_cert_s1_trace_t tr;
        theta_cert_s1_trace_init(&tr);
        theta_doubling_stats_t dbl_stats = {0, 0, 0};
        int s1_ok = 0;

        const int max_esc1 = (cert_cap != NULL)
            ? ((max_db > 8) ? 2 : 1)
            : ((trial <= 4 && max_db <= 96 && s >= 4) ? 1 : 3);
        for (int esc1 = 0; esc1 < max_esc1 && !s1_ok; esc1++) {
            arb_t p_lim;
            arb_init(p_lim);
            arb_one(p_lim);
            arb_mul_2exp_si(p_lim, p_lim, -(P_sign + 8));
            slong J_init = J_seed + 1;
            while (J_init < J_seed + 40) {
                theta_top_tail_bound_arb(tail_chk, s, J_init, one_a, ctx.delta_min, ctx.lam1_sq, 128);
                if (arb_lt(tail_chk, p_lim)) break;
                J_init++;
            }
            arb_clear(p_lim);

            for (int k = 0; k < n_act; k++)
                hints_s1[k] = _acb_vec_init((J_seed + 1) * n_cosets);

            if (aux_stage1_stream_pc(
                    hints_s1, &ctx, J_seed, J_init, P_sign, &cert,
                    cert_cap != NULL ? &tr : NULL, &dbl_stats) == 0) {
                s1_ok = 1;
                break;
            }

            for (int k = 0; k < n_act; k++) {
                _acb_vec_clear(hints_s1[k], (J_seed + 1) * n_cosets);
                hints_s1[k] = NULL;
            }
            if (P_sign < P_sign_hi) P_sign = P_sign_hi;
            else P_sign = (P_sign * 3) / 2 + 32;
        }
        double t1_ms = aux_now_ms() - t1_start;

        /* Stage 2: Single M = 1 exponent-separated pass at P_hi bits */
        double t2_start = aux_now_ms();
        int s2_ok = 0;
        slong J_hi = 0, P_hi = 0;

        if (s1_ok) {
            J_hi = (slong)ceil(log2(fmax(2.0, 0.25 * (double)(B + 2 * s + 64) / delta_min_d)));
            if (J_hi < J_seed + 1) J_hi = J_seed + 1;

            arb_t b_lim;
            arb_init(b_lim);
            arb_one(b_lim);
            arb_mul_2exp_si(b_lim, b_lim, -(B + 24));
            while (J_hi < J_seed + 60) {
                theta_top_tail_bound_arb(tail_chk, s, J_hi, one_a, ctx.delta_min, ctx.lam1_sq, 128);
                if (arb_lt(tail_chk, b_lim)) break;
                J_hi++;
            }
            arb_clear(b_lim);

            P_hi = B + 6 * J_hi + 4 * s + 96;
            acb_ptr g_red = _acb_vec_init(n_cosets);
            fmpz *e_k0 = _fmpz_vec_init(n_cosets);
            arb_ptr m_k0 = _arb_vec_init(n_cosets);

            for (int esc2 = 0; esc2 < 4 && !s2_ok; esc2++) {
                if (aux_stage2_m1_pass(
                        g_red, e_k0, m_k0, &ctx, hints_s1,
                        J_seed, J_hi, P_hi, &dbl_stats) == 0) {
                    if (theta_stage2_finalize_output_cached(
                            out, g_red, &st, in, NULL, e_k0, m_k0, P_hi, B) == 0) {
                        s2_ok = 1;
                        break;
                    }
                }
                J_hi += 1;
                P_hi += B / 2 + 128 + 6 * J_hi;
            }

            _fmpz_vec_clear(e_k0, n_cosets);
            _arb_vec_clear(m_k0, n_cosets);
            _acb_vec_clear(g_red, n_cosets);
        }
        double t2_ms = aux_now_ms() - t2_start;

        arb_clear(tail_chk);
        arb_clear(one_a);
        arb_clear(lim_16);

        if (s1_ok && s2_ok) {
            out->diag.mode_used = THETA_MODE_AUX_SHIFT;
            out->diag.trials = trial;
            out->diag.M_nodes = 1;
            out->diag.max_J_seed = J_seed;
            out->diag.max_J_hi = J_hi;
            out->diag.P_sign_used = cert.P_sign;
            out->diag.P_hi_used = P_hi;
            out->diag.stage1_arc_evals = cert.arc_evals;
            out->diag.stage1_buf_bytes = cert.stage1_buf_bytes;
            out->diag.min_gap_0 = delta_min_d;
            out->diag.min_gap_z = delta_min_d;
            out->diag.max_bh_ratio = cert.max_bh_ratio;
            out->diag.time_stage0_ms = t0_ms + t0_aux_ms;
            out->diag.time_stage1_ms = t1_ms;
            out->diag.time_stage2_ms = t2_ms;
            out->diag.time_total_ms = aux_now_ms() - t_all_start;
            out->diag.dbl_stats = dbl_stats;

            if (cert_cap != NULL) {
                /* Transfer ownership of Stage 0, shifted Voronoi cells, trace, and hints to cert_cap */
                theta_aux_shift_cert_clear(cert_cap);
                cert_cap->s = s;
                cert_cap->n_cosets = n_cosets;
                cert_cap->is_unshifted_z = is_unshifted_z;
                cert_cap->n_active = n_act;
                for (int k = 0; k < 4; k++) cert_cap->active_ms[k] = active_ms[k];
                cert_cap->st = st;
                cert_cap->trace = tr;
                cert_cap->J_seed = J_seed;
                cert_cap->J_hi = J_hi;
                cert_cap->P_hi = P_hi;
                for (int k = 0; k < n_act; k++) {
                    cert_cap->t_slot[k] = t_slot[k];
                    cert_cap->u_slot[k] = u_slot[k];
                    cert_cap->nv_slot[k] = nv_slot[k];
                    cert_cap->hints_s1[k] = hints_s1[k];
                    _fmpq_vec_clear(ctx.qX_by_slot[k], n_cosets);
                }
                fmpq_clear(ctx.delta_min);
                fmpq_clear(ctx.lam1_sq);
                for (int m = 0; m < 6; m++) {
                    fmpq_clear(ctx.d_max_by_m[m]);
                    fmpq_clear(ctx.gap_by_m[m]);
                }
                return 0;
            }
        }

        /* Clean up trial state */
        theta_cert_s1_trace_clear(&tr);
        for (int k = 0; k < n_act; k++) {
            if (hints_s1[k]) _acb_vec_clear(hints_s1[k], (J_seed + 1) * n_cosets);
            _fmpq_vec_clear(ctx.qX_by_slot[k], n_cosets);
            _fmpq_vec_clear(t_slot[k], s);
            _fmpq_vec_clear(u_slot[k], s);
            theta_node_voronoi_clear(&nv_slot[k]);
        }
        fmpq_clear(ctx.delta_min);
        fmpq_clear(ctx.lam1_sq);
        for (int m = 0; m < 6; m++) {
            fmpq_clear(ctx.d_max_by_m[m]);
            fmpq_clear(ctx.gap_by_m[m]);
        }

        if (s1_ok && s2_ok) {
            theta_stage0_clear(&st);
            return 0;
        }
    }

    theta_stage0_clear(&st);
    return -100;
}

int theta_solve_aux_shift(
    theta_output_t *out,
    const theta_input_t *in,
    const theta_opts_t *opts_in)
{
    return theta_solve_aux_shift_capture(out, NULL, in, opts_in);
}

/* ============================================================================
 * Algorithm A.5 (M = 1) + Level-0 FWHT All-4^s Characteristics Solver
 *
 * Levels j = J_hi..1 run strictly on 2^s cosets (standard Alg. A.5).
 * Level j = 0 fans out to ALL 4^s characteristics (a, b) via TWO O(s * 4^s)
 * FWHTs (shifted denominators g_{a,b}(z+2z_t) + addition numerators N_{a,b})
 * and one pointwise division — ZERO Chebyshev, ZERO square roots at z!
 * ============================================================================ */

static int aux_stage2_m1_all_pass(
    acb_ptr g_red_all_out,       /* length 4^s */
    const aux_ctx_t *ctx,
    acb_ptr const *hints_s1,     /* array of n_active ptrs, each (J_seed + 1) * 2^s */
    acb_srcptr hints_all_den,    /* length 4^s at j = 0 for m_den */
    slong J_seed,
    slong J_hi,
    slong P_hi,
    theta_doubling_stats_t *stats)
{
    const slong s = ctx->s;
    const slong n_cosets = ctx->n_cosets;
    const slong n_all = n_cosets * n_cosets;
    const int n_act = ctx->n_active;
    const int n_all_m = ctx->is_unshifted_z ? 3 : 6;
    const slong exp_prec = P_hi + J_hi + 64;
    const slong init_prec = exp_prec + ctx->max_d_bits + (J_hi + 1) + 48;

    fmpz *e_hi[6] = {NULL}, *e_lo[6] = {NULL};
    arb_ptr m_hi[6] = {NULL}, m_lo[6] = {NULL};
    for (int m = 0; m < n_all_m; m++) {
        e_hi[m] = _fmpz_vec_init(n_cosets);
        m_hi[m] = _arb_vec_init(n_cosets);
        e_lo[m] = _fmpz_vec_init(n_cosets);
        m_lo[m] = _arb_vec_init(n_cosets);
        theta_exp_stepper_init(e_hi[m], m_hi[m], ctx->d_by_m[m], n_cosets, J_hi + 1, exp_prec, init_prec);
        for (slong c = 0; c < n_cosets; c++) {
            fmpz_set(e_lo[m] + c, e_hi[m] + c);
            arb_set(m_lo[m] + c, m_hi[m] + c);
        }
        theta_exp_stepper_step_down(e_lo[m], m_lo[m], n_cosets, exp_prec);
    }

    acb_ptr cur_m[4], nxt_m[4];
    for (int k = 0; k < n_act; k++) {
        cur_m[k] = _acb_vec_init(n_cosets);
        nxt_m[k] = _acb_vec_init(n_cosets);
    }
    acb_ptr g1_top_p1 = _acb_vec_init(n_cosets);
    acb_ptr cur_0     = _acb_vec_init(n_cosets);
    acb_ptr nxt_0     = _acb_vec_init(n_cosets);
    acb_ptr G_tmp     = _acb_vec_init(n_cosets);

    arb_t tail_p1, tail_hi, one_a;
    arb_init(tail_p1); arb_init(tail_hi); arb_init(one_a);
    arb_one(one_a);
    theta_top_tail_bound_arb(tail_p1, s, J_hi + 1, one_a, ctx->delta_min, ctx->lam1_sq, 128);
    theta_top_tail_bound_arb(tail_hi, s, J_hi,     one_a, ctx->delta_min, ctx->lam1_sq, 128);
    arb_clear(one_a);

    int ok = arb_is_finite(tail_p1) && arb_is_finite(tail_hi);
    if (ok) {
        for (slong a = 0; a < n_cosets; a++) {
            aux_eval_exp_i_pi_pow2(g1_top_p1 + a, ctx->qX_by_slot[0] + a, J_hi + 1, P_hi);
            acb_add_error_arb(g1_top_p1 + a, tail_p1);
            for (int k = 0; k < n_act; k++) {
                aux_eval_exp_i_pi_pow2(cur_m[k] + a, ctx->qX_by_slot[k] + a, J_hi, P_hi);
                acb_add_error_arb(cur_m[k] + a, tail_hi);
            }
        }
    }
    arb_clear(tail_p1); arb_clear(tail_hi);

    if (ok) {
        if (aux_addition_div_cached_real(
                cur_0, g1_top_p1, g1_top_p1, cur_m[1],
                e_hi[1], m_hi[1], e_hi[1], m_hi[1],
                e_lo[0], m_lo[0], e_lo[2], m_lo[2],
                1, s, P_hi, stats) != 0) ok = 0;
    }

    if (ok) {
        for (int m = 0; m < n_all_m; m++) {
            fmpz *sw_e = e_hi[m]; e_hi[m] = e_lo[m]; e_lo[m] = sw_e;
            arb_ptr sw_m = m_hi[m]; m_hi[m] = m_lo[m]; m_lo[m] = sw_m;
            for (slong c = 0; c < n_cosets; c++) {
                fmpz_set(e_lo[m] + c, e_hi[m] + c);
                arb_set(m_lo[m] + c, m_hi[m] + c);
            }
            theta_exp_stepper_step_down(e_lo[m], m_lo[m], n_cosets, exp_prec);
        }
    }

    acb_t tau_c;
    acb_init(tau_c);

    /* Backward 2^s-coset ladder: j = J_hi - 1 down to 1 */
    for (slong j = J_hi - 1; j >= 1 && ok; j--) {
        acb_one(tau_c);
        acb_mul_2exp_si(tau_c, tau_c, j + 1);
        for (int k = 0; k < n_act && ok; k++) {
            int m_id = ctx->active_ms[k];
            int collapsed = (theta_doubling_gap_collapse_batch(
                                 G_tmp, cur_0, cur_m[k], ctx->gap_by_m[m_id],
                                 tau_c, s, 1, P_hi, stats) == 0);
            if (!collapsed) {
                if (theta_doubling_step_scalar_cached_exp(
                        G_tmp, cur_0, cur_m[k],
                        ctx->d_by_m[0], ctx->d_by_m[m_id],
                        ctx->d_max_by_m[m_id], NULL, ctx->gap_per_m[m_id],
                        e_hi[0], m_hi[0], e_hi[m_id], m_hi[m_id],
                        exp_prec, tau_c, s, P_hi, ctx->L_bits, ctx->B_bits, 1, stats) != 0) {
                    ok = 0; break;
                }
            }
            acb_t lead_h;
            acb_init(lead_h);
            for (slong a = 0; a < n_cosets; a++) {
                acb_srcptr h_ptr;
                if (j <= J_seed) h_ptr = hints_s1[k] + j * n_cosets + a;
                else { aux_eval_exp_i_pi_pow2(lead_h, ctx->qX_by_slot[k] + a, j, 64); h_ptr = lead_h; }
                if (!aux_sqrt_lock(nxt_m[k] + a, G_tmp + a, h_ptr, 1, P_hi)) { ok = 0; break; }
            }
            acb_clear(lead_h);
        }
        if (ok) {
            if (aux_addition_div_cached_real(
                    nxt_0, cur_m[0], cur_m[0], nxt_m[1],
                    e_hi[1], m_hi[1], e_hi[1], m_hi[1],
                    e_lo[0], m_lo[0], e_lo[2], m_lo[2],
                    1, s, P_hi, stats) != 0) { ok = 0; break; }
        }
        if (ok) {
            for (int k = 0; k < n_act; k++) { acb_ptr sw = cur_m[k]; cur_m[k] = nxt_m[k]; nxt_m[k] = sw; }
            acb_ptr sw0 = cur_0; cur_0 = nxt_0; nxt_0 = sw0;
            for (int m = 0; m < n_all_m; m++) {
                fmpz *sw_e = e_hi[m]; e_hi[m] = e_lo[m]; e_lo[m] = sw_e;
                arb_ptr sw_m = m_hi[m]; m_hi[m] = m_lo[m]; m_lo[m] = sw_m;
                for (slong c = 0; c < n_cosets; c++) {
                    fmpz_set(e_lo[m] + c, e_hi[m] + c);
                    arb_set(m_lo[m] + c, m_hi[m] + c);
                }
                theta_exp_stepper_step_down(e_lo[m], m_lo[m], n_cosets, exp_prec);
            }
        }
    }

    /* Level j = 0: ALL 4^s denominators via FWHT + sign-lock, then ALL 4^s numerators via FWHT + division! */
    if (ok) {
        const int slot_den  = ctx->is_unshifted_z ? 1 : 3;
        const int slot_left = ctx->is_unshifted_z ? 0 : 2;
        const int m_den     = ctx->active_ms[slot_den];
        const int m_left    = ctx->active_ms[slot_left];
        const int m_tgt     = ctx->is_unshifted_z ? 0 : 3;
        const slong skip_de = -(P_hi + 16);

        acb_ptr g_den_all = _acb_vec_init(n_all);

        /* (a) All 4^s denominators g_{a,b}(z + 2z_t, Omega) via O(s * 4^s) FWHT + Invariant (iv) */
        acb_ptr u0 = _acb_vec_init(n_cosets);
        acb_ptr ud = _acb_vec_init(n_cosets);
        arb_ptr inv_md = _arb_vec_init(n_cosets);
        mag_ptr mu0 = (mag_ptr)malloc((size_t)n_cosets * sizeof(mag_struct));
        mag_ptr mud = (mag_ptr)malloc((size_t)n_cosets * sizeof(mag_struct));
        int mag_den_ok = (mu0 != NULL && mud != NULL);
        if (!mag_den_ok) ok = 0;
        for (slong c = 0; mag_den_ok && c < n_cosets; c++) {
            mag_init(mu0 + c); mag_init(mud + c);
            arb_t mc; arb_init(mc);
            arb_set_round(mc, m_hi[0] + c, P_hi);
            acb_mul_arb(u0 + c, cur_0 + c, mc, P_hi);
            acb_get_mag(mu0 + c, u0 + c);
            arb_set_round(mc, m_hi[m_den] + c, P_hi);
            acb_mul_arb(ud + c, cur_m[slot_den] + c, mc, P_hi);
            acb_get_mag(mud + c, ud + c);
            arb_inv(inv_md + c, mc, P_hi);
            arb_clear(mc);
        }

        #pragma omp parallel for schedule(static) num_threads(aux_clamp_threads(n_cosets)) if (!omp_in_parallel() && (n_cosets >= 8 || P_hi >= 2048))
        for (slong a = 0; a < n_cosets; a++) {
            int lok;
            #pragma omp atomic read
            lok = ok;
            if (!lok) continue;

            acb_ptr row = _acb_vec_init(n_cosets);
            fmpz_t de; fmpz_init(de);
            mag_t tail, pm; mag_init(tail); mag_init(pm);
            mag_zero(tail);

            for (slong c = 0; c < n_cosets; c++) {
                slong ac = a ^ c;
                fmpz_add(de, e_hi[m_den] + ac, e_hi[0] + c);
                fmpz_sub(de, de, e_hi[m_den] + a);
                if (fmpz_cmp_si(de, skip_de) < 0) {
                    acb_zero(row + c);
                    mag_mul(pm, mud + ac, mu0 + c);
                    mag_mul_2exp_fmpz(pm, pm, de);
                    mag_add(tail, tail, pm);
                } else {
                    acb_mul(row + c, ud + ac, u0 + c, P_hi);
                    acb_mul_2exp_fmpz(row + c, row + c, de);
                }
            }
            aux_fwht_acb(row, s, P_hi);
            for (slong b = 0; b < n_cosets; b++) {
                if (!mag_is_zero(tail)) acb_add_error_mag(row + b, tail);
                acb_mul_arb(row + b, row + b, inv_md + a, P_hi);
                if (__builtin_popcountll((unsigned long long)(a & b)) & 1)
                    acb_neg(row + b, row + b);
                slong idx = a * n_cosets + b;
                if (!aux_sqrt_lock(g_den_all + idx, row + b, hints_all_den + idx, 1, P_hi)) {
                    #pragma omp atomic write
                    ok = 0;
                    break;
                }
            }
            _acb_vec_clear(row, n_cosets);
            fmpz_clear(de);
            mag_clear(tail); mag_clear(pm);
        }

        if (mag_den_ok) {
            for (slong c = 0; c < n_cosets; c++) { mag_clear(mu0 + c); mag_clear(mud + c); }
        }
        free(mu0); free(mud);
        _acb_vec_clear(u0, n_cosets); _acb_vec_clear(ud, n_cosets); _arb_vec_clear(inv_md, n_cosets);

        /* (b) All 4^s numerators N_{a,b} via O(s * 4^s) FWHT + division g_{a,b} = N_{a,b} / g_den_{a,b} */
        if (ok) {
            acb_ptr uL = _acb_vec_init(n_cosets);
            acb_ptr uR = _acb_vec_init(n_cosets);
            fmpz *e_TD = _fmpz_vec_init(n_cosets);
            arb_ptr inv_mTD = _arb_vec_init(n_cosets);
            mag_ptr muL = (mag_ptr)malloc((size_t)n_cosets * sizeof(mag_struct));
            mag_ptr muR = (mag_ptr)malloc((size_t)n_cosets * sizeof(mag_struct));
            int mag_num_ok = (muL != NULL && muR != NULL);
            if (!mag_num_ok) ok = 0;
            for (slong c = 0; mag_num_ok && c < n_cosets; c++) {
                mag_init(muL + c); mag_init(muR + c);
                arb_t mc, mtd; arb_init(mc); arb_init(mtd);
                arb_set_round(mc, m_hi[m_left] + c, P_hi);
                acb_mul_arb(uL + c, cur_m[slot_left] + c, mc, P_hi);
                acb_get_mag(muL + c, uL + c);
                arb_set_round(mc, m_hi[1] + c, P_hi);
                acb_mul_arb(uR + c, cur_m[0] + c, mc, P_hi);
                acb_get_mag(muR + c, uR + c);
                fmpz_add(e_TD + c, e_lo[m_tgt] + c, e_lo[m_den] + c);
                arb_mul(mtd, m_lo[m_tgt] + c, m_lo[m_den] + c, P_hi);
                arb_inv(inv_mTD + c, mtd, P_hi);
                arb_clear(mc); arb_clear(mtd);
            }

            #pragma omp parallel for schedule(static) num_threads(aux_clamp_threads(n_cosets)) if (!omp_in_parallel() && (n_cosets >= 8 || P_hi >= 2048))
            for (slong a = 0; a < n_cosets; a++) {
                int lok;
                #pragma omp atomic read
                lok = ok;
                if (!lok) continue;

                acb_ptr row = _acb_vec_init(n_cosets);
                fmpz_t de; fmpz_init(de);
                mag_t tail, pm; mag_init(tail); mag_init(pm);
                mag_zero(tail);

                for (slong c = 0; c < n_cosets; c++) {
                    slong ac = a ^ c;
                    fmpz_add(de, e_hi[m_left] + ac, e_hi[1] + c);
                    fmpz_sub(de, de, e_TD + a);
                    if (fmpz_cmp_si(de, skip_de) < 0) {
                        acb_zero(row + c);
                        mag_mul(pm, muL + ac, muR + c);
                        mag_mul_2exp_fmpz(pm, pm, de);
                        mag_add(tail, tail, pm);
                    } else {
                        acb_mul(row + c, uL + ac, uR + c, P_hi);
                        acb_mul_2exp_fmpz(row + c, row + c, de);
                    }
                }
                aux_fwht_acb(row, s, P_hi);
                for (slong b = 0; b < n_cosets; b++) {
                    slong idx = a * n_cosets + b;
                    if (!mag_is_zero(tail)) acb_add_error_mag(row + b, tail);
                    acb_mul_arb(row + b, row + b, inv_mTD + a, P_hi);
                    if (__builtin_popcountll((unsigned long long)(a & b)) & 1)
                        acb_neg(row + b, row + b);
                    if (acb_contains_zero(g_den_all + idx)) {
                        #pragma omp atomic write
                        ok = 0;
                        break;
                    }
                    acb_div(g_red_all_out + idx, row + b, g_den_all + idx, P_hi);
                    if (!acb_is_finite(g_red_all_out + idx)) {
                        #pragma omp atomic write
                        ok = 0;
                        break;
                    }
                }
                _acb_vec_clear(row, n_cosets);
                fmpz_clear(de);
                mag_clear(tail); mag_clear(pm);
            }

            if (mag_num_ok) {
                for (slong c = 0; c < n_cosets; c++) { mag_clear(muL + c); mag_clear(muR + c); }
            }
            free(muL); free(muR);
            _acb_vec_clear(uL, n_cosets); _acb_vec_clear(uR, n_cosets);
            _fmpz_vec_clear(e_TD, n_cosets); _arb_vec_clear(inv_mTD, n_cosets);
        }
        _acb_vec_clear(g_den_all, n_all);
    }

    acb_clear(tau_c);
    _acb_vec_clear(G_tmp, n_cosets);
    _acb_vec_clear(nxt_0, n_cosets);
    _acb_vec_clear(cur_0, n_cosets);
    _acb_vec_clear(g1_top_p1, n_cosets);
    for (int k = 0; k < n_act; k++) {
        _acb_vec_clear(cur_m[k], n_cosets);
        _acb_vec_clear(nxt_m[k], n_cosets);
    }
    for (int m = 0; m < n_all_m; m++) {
        _fmpz_vec_clear(e_hi[m], n_cosets); _arb_vec_clear(m_hi[m], n_cosets);
        _fmpz_vec_clear(e_lo[m], n_cosets); _arb_vec_clear(m_lo[m], n_cosets);
    }

    return ok ? 0 : -1;
}

int theta_solve_aux_shift_all_chars(
    theta_all_output_t *out,
    const theta_input_t *in,
    const theta_opts_t *opts_in)
{
    if (!out || !in) return -1;
    if (in->s < 1 || in->s > THETA_MAX_ALL_CHARS_RANK) return -1;
    if (in->B < 1 || in->B > THETA_MAX_PREC_BITS) return -1;
    const slong expected_n_all = WORD(1) << (2 * in->s);
    if (out->s != in->s || out->n_all != expected_n_all ||
        !out->g_all || !out->theta_tilde_all) return -1;
    if (in->has_shift && (!in->u || !in->w)) return -1;

    double t_all_start = aux_now_ms();
    theta_opts_t opts;
    if (opts_in != NULL) opts = *opts_in;
    else theta_opts_default(&opts);

    if (opts.num_threads < 0 || opts.num_threads > THETA_MAX_THREADS)
        return -1;
    if (opts.num_threads > 0) {
#ifdef _OPENMP
        omp_set_num_threads(opts.num_threads);
#endif
    }

    const slong s = in->s;
    const slong n_cosets = WORD(1) << s;
    const slong n_all = n_cosets * n_cosets;
    const slong B = in->B;
    const slong L_bits = aux_input_bit_length(in);

    double t0_start = aux_now_ms();
    theta_stage0_t st;
    theta_stage0_init(&st, s);
    int rc0 = theta_stage0_prepare(&st, in, 0);
    double t0_ms = aux_now_ms() - t0_start;
    if (rc0 != 0) {
        theta_stage0_clear(&st);
        return -10 + rc0;
    }

    int is_unshifted_z = !st.has_shift;
    if (!is_unshifted_z) {
        is_unshifted_z = 1;
        for (slong i = 0; i < s; i++) {
            if (!fmpq_is_zero(st.u_prime + i) || !fmpq_is_zero(st.t_prime + i)) {
                is_unshifted_z = 0;
                break;
            }
        }
    }

    const int n_act = is_unshifted_z ? 2 : 4;
    const int active_ms[4] = {1, 2, 4, 5};
    const int slot_den = is_unshifted_z ? 1 : 3;

    double mu_sq_d = arf_get_d(arb_midref(st.mu_sq), ARF_RND_DOWN);
    double mu_d = (mu_sq_d > 0.0) ? sqrt(mu_sq_d) : 0.9;
    double aw_cap_fast = 0.18 * mu_d;
    double aw_cap_cons = mu_d / (16.0 * (double)(s + 4));

    theta_rng_t rng;
    theta_rng_seed(&rng, opts.seed ^ 0xA5A5A5A5444ULL);

    const int max_trials = (opts.max_trials > 0) ? opts.max_trials : 16;
    const slong B_shift = 32;

    for (int trial = 1; trial <= max_trials; trial++) {
        double aw_cap = (trial <= 4) ? aw_cap_fast : aw_cap_cons;
        const int n_cand = (s <= 8) ? 12 : ((s == 9) ? 8 : ((s == 10) ? 4 : 2));
        fmpq **cand_aw = (fmpq **)calloc((size_t)n_cand, sizeof(fmpq *));
        fmpq **cand_ut = (fmpq **)calloc((size_t)n_cand, sizeof(fmpq *));
        for (int cand = 0; cand < n_cand; cand++) {
            double *raw_aw = (double *)malloc((size_t)s * sizeof(double));
            double norm2 = 0.0;
            for (slong i = 0; i < s; i++) { raw_aw[i] = theta_rng_gauss(&rng); norm2 += raw_aw[i] * raw_aw[i]; }
            if (!(norm2 > 1e-18)) { raw_aw[0] = 1.0; norm2 = 1.0; }
            double inv_norm = 1.0 / sqrt(norm2);
            double rad_aw = aw_cap * (0.35 + 0.55 * pow(theta_rng_uniform01(&rng), 1.0 / (double)s));
            cand_aw[cand] = _fmpq_vec_init(s);
            cand_ut[cand] = _fmpq_vec_init(s);
            for (slong i = 0; i < s; i++) {
                aux_set_dyadic_double(cand_aw[cand] + i, raw_aw[i] * inv_norm * rad_aw, B_shift);
                aux_set_dyadic_double(cand_ut[cand] + i, theta_rng_uniform01(&rng) - 0.5, B_shift);
            }
            free(raw_aw);
        }

        fmpq **cand_t = (fmpq **)calloc((size_t)(n_cand * 4), sizeof(fmpq *));
        fmpq **cand_u = (fmpq **)calloc((size_t)(n_cand * 4), sizeof(fmpq *));
        theta_node_voronoi_t *cand_nv = (theta_node_voronoi_t *)calloc((size_t)(n_cand * 4), sizeof(theta_node_voronoi_t));
        int *cand_ok = (int *)calloc((size_t)n_cand, sizeof(int));
        double *cand_delta = (double *)calloc((size_t)n_cand, sizeof(double));

        double t0_aux_start = aux_now_ms();
        #pragma omp parallel for schedule(dynamic) num_threads(aux_clamp_threads(n_cand)) if (!omp_in_parallel() && n_cand >= 2 && s >= 3)
        for (int cand = 0; cand < n_cand; cand++) {
            fmpq_mat_t rhs_m, sol_m;
            fmpq_mat_init(rhs_m, s, 1); fmpq_mat_init(sol_m, s, 1);
            fmpq_t prod_q; fmpq_init(prod_q);
            for (slong i = 0; i < s; i++) {
                fmpq_zero(fmpq_mat_entry(rhs_m, i, 0));
                for (slong k = 0; k < s; k++) {
                    fmpq_mul(prod_q, fmpq_mat_entry(st.L_W_hat, k, i), cand_aw[cand] + k);
                    fmpq_add(fmpq_mat_entry(rhs_m, i, 0), fmpq_mat_entry(rhs_m, i, 0), prod_q);
                }
                fmpq_neg(fmpq_mat_entry(rhs_m, i, 0), fmpq_mat_entry(rhs_m, i, 0));
            }
            fmpq_clear(prod_q);
            int solve_ok = fmpq_mat_solve(sol_m, st.Y_red, rhs_m);
            fmpq_mat_clear(rhs_m);
            if (!solve_ok) { fmpq_mat_clear(sol_m); continue; }

            int cv_ok = 1;
            double c_delta = 1e300;
            for (int k = 0; k < n_act; k++) {
                int idx = cand * 4 + k;
                cand_t[idx] = _fmpq_vec_init(s);
                cand_u[idx] = _fmpq_vec_init(s);
                theta_node_voronoi_init(&cand_nv[idx], s);
                int m_id = active_ms[k];
                int mult_t = (m_id == 2 || m_id == 5) ? 2 : 1;
                int add_z  = (m_id >= 4);
                for (slong i = 0; i < s; i++) {
                    fmpq_mul_si(cand_t[idx] + i, fmpq_mat_entry(sol_m, i, 0), mult_t);
                    fmpq_mul_si(cand_u[idx] + i, cand_ut[cand] + i, mult_t);
                    if (add_z) {
                        fmpq_add(cand_t[idx] + i, cand_t[idx] + i, st.t_prime + i);
                        fmpq_add(cand_u[idx] + i, cand_u[idx] + i, st.u_prime + i);
                    }
                }
                if (cv_ok) {
                    if (theta_node_voronoi_compute_ex(&cand_nv[idx], st.Y_red, cand_t[idx], opts.voronoi_backend) != 0)
                        cv_ok = 0;
                    else {
                        double gk = aux_fmpq_to_double_down(cand_nv[idx].gap_z);
                        if (gk < c_delta) c_delta = gk;
                    }
                }
            }
            fmpq_mat_clear(sol_m);
            cand_ok[cand] = cv_ok;
            cand_delta[cand] = c_delta;
        }
        double t0_aux_ms = aux_now_ms() - t0_aux_start;

        int best_cand = -1;
        double best_delta_d = -1.0;
        for (int cand = 0; cand < n_cand; cand++) {
            if (cand_ok[cand] && cand_delta[cand] > best_delta_d) {
                best_delta_d = cand_delta[cand];
                best_cand = cand;
            }
        }

        fmpq *t_slot[4] = {NULL}, *u_slot[4] = {NULL};
        theta_node_voronoi_t nv_slot[4];
        for (int cand = 0; cand < n_cand; cand++) {
            _fmpq_vec_clear(cand_aw[cand], s);
            _fmpq_vec_clear(cand_ut[cand], s);
            for (int k = 0; k < n_act; k++) {
                int idx = cand * 4 + k;
                if (cand == best_cand) {
                    t_slot[k] = cand_t[idx]; u_slot[k] = cand_u[idx]; nv_slot[k] = cand_nv[idx];
                } else {
                    if (cand_t[idx]) _fmpq_vec_clear(cand_t[idx], s);
                    if (cand_u[idx]) _fmpq_vec_clear(cand_u[idx], s);
                    if (cand_nv[idx].s > 0) theta_node_voronoi_clear(&cand_nv[idx]);
                }
            }
        }
        free(cand_aw); free(cand_ut); free(cand_t); free(cand_u);
        free(cand_nv); free(cand_ok); free(cand_delta);
        if (best_cand < 0) continue;

        aux_ctx_t ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.s = s; ctx.n_cosets = n_cosets;
        ctx.is_unshifted_z = is_unshifted_z;
        ctx.n_active = n_act;
        ctx.L_bits = L_bits; ctx.B_bits = B;
        fmpq_init(ctx.delta_min); fmpq_init(ctx.lam1_sq);
        fmpq_set(ctx.lam1_sq, st.lam1_sq);
        for (int m = 0; m < 6; m++) { fmpq_init(ctx.d_max_by_m[m]); fmpq_init(ctx.gap_by_m[m]); }
        ctx.d_by_m[0] = st.d0;
        ctx.d_by_m[3] = st.has_shift ? st.dz : st.d0;
        ctx.v0_den_doubled = nv_slot[slot_den].v0_z_doubled;

        double delta_min_d = 1e300;
        for (int k = 0; k < n_act; k++) {
            int m_id = active_ms[k];
            ctx.active_ms[k] = m_id;
            ctx.d_by_m[m_id] = nv_slot[k].dz;
            ctx.gap_per_m[m_id] = nv_slot[k].gap_z_per_coset;
            fmpq_set(ctx.d_max_by_m[m_id], nv_slot[k].d_max_z);
            fmpq_set(ctx.gap_by_m[m_id], nv_slot[k].gap_z);
            if (k == 0 || fmpq_cmp(nv_slot[k].gap_z, ctx.delta_min) < 0)
                fmpq_set(ctx.delta_min, nv_slot[k].gap_z);
            double gk = aux_fmpq_to_double_down(nv_slot[k].gap_z);
            if (gk < delta_min_d) delta_min_d = gk;
        }

        if (fmpq_sgn(ctx.delta_min) <= 0 || !(delta_min_d > 1e-12)) {
            fmpq_clear(ctx.delta_min); fmpq_clear(ctx.lam1_sq);
            for (int m = 0; m < 6; m++) { fmpq_clear(ctx.d_max_by_m[m]); fmpq_clear(ctx.gap_by_m[m]); }
            for (int k = 0; k < n_act; k++) {
                _fmpq_vec_clear(t_slot[k], s); _fmpq_vec_clear(u_slot[k], s);
                theta_node_voronoi_clear(&nv_slot[k]);
            }
            continue;
        }

        slong max_db = aux_max_fmpq_bits(ctx.d_by_m[0], n_cosets);
        if (!is_unshifted_z) {
            slong b3 = aux_max_fmpq_bits(ctx.d_by_m[3], n_cosets);
            if (b3 > max_db) max_db = b3;
        }
        for (int k = 0; k < n_act; k++) {
            int m_id = active_ms[k];
            slong bm = aux_max_fmpq_bits(ctx.d_by_m[m_id], n_cosets);
            if (bm > max_db) max_db = bm;
            ctx.qX_by_slot[k] = _fmpq_vec_init(n_cosets);
            fmpq_t qx, lu; fmpq_init(qx); fmpq_init(lu);
            for (slong a = 0; a < n_cosets; a++) {
                aux_exact_quad_doubled(qx, st.X_red, nv_slot[k].v0_z_doubled, a, s);
                aux_exact_linear_doubled(lu, u_slot[k], nv_slot[k].v0_z_doubled, a, s);
                fmpq_add(ctx.qX_by_slot[k] + a, qx, lu);
            }
            fmpq_clear(qx); fmpq_clear(lu);
        }
        ctx.max_d_bits = max_db;

        arb_t tail_chk, one_a, lim_16;
        arb_init(tail_chk); arb_init(one_a); arb_init(lim_16);
        arb_one(one_a); arb_set_si(lim_16, 1); arb_mul_2exp_si(lim_16, lim_16, -4);
        slong J_seed = (slong)ceil(log2(fmax(2.0, 0.26 * (double)(s + 6) / delta_min_d)));
        if (J_seed < 1) J_seed = 1;
        while (J_seed > 1) {
            theta_top_tail_bound_arb(tail_chk, s, J_seed - 1, one_a, ctx.delta_min, ctx.lam1_sq, 128);
            if (!arb_lt(tail_chk, lim_16)) break;
            J_seed--;
        }
        while (J_seed < 100) {
            theta_top_tail_bound_arb(tail_chk, s, J_seed, one_a, ctx.delta_min, ctx.lam1_sq, 128);
            if (arb_lt(tail_chk, lim_16)) break;
            J_seed++;
        }

        double t1_start = aux_now_ms();
        slong P_sign_hi = max_db + 2 * J_seed + 64;
        if (P_sign_hi < 96) P_sign_hi = 96;
        slong P_sign = 64;

        acb_ptr hints_s1[4] = {NULL, NULL, NULL, NULL};
        acb_ptr hints_all_den = NULL;
        theta_stage1_cert_t cert;
        memset(&cert, 0, sizeof(cert));
        theta_doubling_stats_t dbl_stats = {0, 0, 0};
        int s1_ok = 0;

        const int max_esc1 = (trial <= 4 && max_db <= 96 && s >= 4) ? 1 : 3;
        for (int esc1 = 0; esc1 < max_esc1 && !s1_ok; esc1++) {
            arb_t p_lim; arb_init(p_lim); arb_one(p_lim); arb_mul_2exp_si(p_lim, p_lim, -(P_sign + 8));
            slong J_init = J_seed + 1;
            while (J_init < J_seed + 40) {
                theta_top_tail_bound_arb(tail_chk, s, J_init, one_a, ctx.delta_min, ctx.lam1_sq, 128);
                if (arb_lt(tail_chk, p_lim)) break;
                J_init++;
            }
            arb_clear(p_lim);

            for (int k = 0; k < n_act; k++) hints_s1[k] = _acb_vec_init((J_seed + 1) * n_cosets);
            hints_all_den = _acb_vec_init(n_all);

            if (aux_stage1_stream_pc_ex(hints_s1, hints_all_den, &ctx, J_seed, J_init, P_sign, &cert, NULL, &dbl_stats) == 0) {
                s1_ok = 1;
                break;
            }
            for (int k = 0; k < n_act; k++) { _acb_vec_clear(hints_s1[k], (J_seed + 1) * n_cosets); hints_s1[k] = NULL; }
            _acb_vec_clear(hints_all_den, n_all); hints_all_den = NULL;
            if (P_sign < P_sign_hi) P_sign = P_sign_hi;
            else P_sign = (P_sign * 3) / 2 + 32;
        }
        double t1_ms = aux_now_ms() - t1_start;

        double t2_start = aux_now_ms();
        int s2_ok = 0;
        slong J_hi = 0, P_hi = 0;
        if (s1_ok) {
            J_hi = (slong)ceil(log2(fmax(2.0, 0.25 * (double)(B + 2 * s + 64) / delta_min_d)));
            if (J_hi < J_seed + 1) J_hi = J_seed + 1;
            arb_t b_lim; arb_init(b_lim); arb_one(b_lim); arb_mul_2exp_si(b_lim, b_lim, -(B + 24));
            while (J_hi < J_seed + 60) {
                theta_top_tail_bound_arb(tail_chk, s, J_hi, one_a, ctx.delta_min, ctx.lam1_sq, 128);
                if (arb_lt(tail_chk, b_lim)) break;
                J_hi++;
            }
            arb_clear(b_lim);

            P_hi = B + 6 * J_hi + 4 * s + 96;
            acb_ptr g_red_all = _acb_vec_init(n_all);
            for (int esc2 = 0; esc2 < 4 && !s2_ok; esc2++) {
                if (aux_stage2_m1_all_pass(g_red_all, &ctx, hints_s1, hints_all_den, J_seed, J_hi, P_hi, &dbl_stats) == 0) {
                    if (theta_all_chars_finalize_output(out, g_red_all, &st, NULL, P_hi, B) == 0) {
                        s2_ok = 1;
                        break;
                    }
                }
                J_hi += 1;
                P_hi += B / 2 + 128 + 6 * J_hi;
            }
            _acb_vec_clear(g_red_all, n_all);
        }
        double t2_ms = aux_now_ms() - t2_start;

        arb_clear(tail_chk); arb_clear(one_a); arb_clear(lim_16);

        if (s1_ok && s2_ok) {
            out->diag.mode_used = THETA_MODE_AUX_SHIFT;
            out->diag.trials = trial;
            out->diag.M_nodes = 1;
            out->diag.max_J_seed = J_seed;
            out->diag.max_J_hi = J_hi;
            out->diag.P_sign_used = cert.P_sign;
            out->diag.P_hi_used = P_hi;
            out->diag.stage1_arc_evals = cert.arc_evals;
            out->diag.stage1_buf_bytes = cert.stage1_buf_bytes;
            out->diag.min_gap_0 = delta_min_d;
            out->diag.min_gap_z = delta_min_d;
            out->diag.max_bh_ratio = cert.max_bh_ratio;
            out->diag.time_stage0_ms = t0_ms + t0_aux_ms;
            out->diag.time_stage1_ms = t1_ms;
            out->diag.time_stage2_ms = t2_ms;
            out->diag.time_total_ms = aux_now_ms() - t_all_start;
            out->diag.dbl_stats = dbl_stats;
        }

        if (hints_all_den) _acb_vec_clear(hints_all_den, n_all);
        for (int k = 0; k < n_act; k++) {
            if (hints_s1[k]) _acb_vec_clear(hints_s1[k], (J_seed + 1) * n_cosets);
            _fmpq_vec_clear(ctx.qX_by_slot[k], n_cosets);
            _fmpq_vec_clear(t_slot[k], s);
            _fmpq_vec_clear(u_slot[k], s);
            theta_node_voronoi_clear(&nv_slot[k]);
        }
        fmpq_clear(ctx.delta_min); fmpq_clear(ctx.lam1_sq);
        for (int m = 0; m < 6; m++) { fmpq_clear(ctx.d_max_by_m[m]); fmpq_clear(ctx.gap_by_m[m]); }

        if (s1_ok && s2_ok) {
            theta_stage0_clear(&st);
            return 0;
        }
    }

    theta_stage0_clear(&st);
    return -100;
}
