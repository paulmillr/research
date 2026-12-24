#define _POSIX_C_SOURCE 200809L
#include "theta_solver.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <flint/arf.h>
#include <flint/fmpq_vec.h>
#include <flint/fmpz_vec.h>
#include <flint/mag.h>

#ifdef _OPENMP
#include <omp.h>
#endif

/* ============================================================================
 * Certified O~(4^s) All-4^s Characteristics Solver
 *
 * Uses the exact Level-0 FWHT Duplication Identity:
 *   G_{a,b}(z, tau*Omega) = (-1)^{a^T b} * sum_c (-1)^{c^T b}
 *       * exp(-2*pi*tau*(d^{(z)}_{a^c} + d^{(0)}_c - d^{(z)}_a))
 *       * g^{(z)}_{a^c, 1}(tau) * g^{(0)}_{c, 1}(tau)
 * so levels j >= 1 require ONLY 2^s cosets (identical to b = 0), and level j = 0
 * computes ALL 4^s squares simultaneously in O(s * 4^s) via one 2^s-point FWHT
 * per coset a, zero-error sign-locked via the Lean-verified Single-Circle
 * Finite-DFT Streaming Certificate!
 * ============================================================================ */

static double ac_now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static int ac_parity_and(slong a, slong b)
{
    return __builtin_popcountll((unsigned long long)(a & b)) & 1;
}

void theta_all_output_init(theta_all_output_t *out, slong s)
{
    memset(out, 0, sizeof(*out));
    out->s = s;
    out->n_cosets = WORD(1) << s;
    out->n_all = WORD(1) << (2 * s);
    out->g_all = _acb_vec_init(out->n_all);
    out->theta_tilde_all = _acb_vec_init(out->n_all);
}

void theta_all_output_clear(theta_all_output_t *out)
{
    if (out->g_all) _acb_vec_clear(out->g_all, out->n_all);
    if (out->theta_tilde_all) _acb_vec_clear(out->theta_tilde_all, out->n_all);
    memset(out, 0, sizeof(*out));
}

static void ac_fwht_inplace(acb_ptr v, slong n, slong prec)
{
    acb_t u, w;
    acb_init(u); acb_init(w);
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
    acb_clear(u); acb_clear(w);
}

static void ac_exact_quad_doubled(fmpq_t out, const fmpq_mat_t M, const fmpz_mat_t vd, slong row, slong s)
{
    fmpq_zero(out);
    fmpq_t term; fmpz_t prod;
    fmpq_init(term); fmpz_init(prod);
    for (slong i = 0; i < s; i++) {
        const fmpz *vi = fmpz_mat_entry(vd, row, i);
        if (fmpz_is_zero(vi)) continue;
        fmpz_mul(prod, vi, vi);
        fmpq_mul_fmpz(term, fmpq_mat_entry(M, i, i), prod);
        fmpq_add(out, out, term);
        for (slong j = i + 1; j < s; j++) {
            const fmpz *vj = fmpz_mat_entry(vd, row, j);
            if (fmpz_is_zero(vj)) continue;
            fmpz_mul(prod, vi, vj);
            fmpz_mul_2exp(prod, prod, 1);
            fmpq_mul_fmpz(term, fmpq_mat_entry(M, i, j), prod);
            fmpq_add(out, out, term);
        }
    }
    fmpq_div_2exp(out, out, 2);
    fmpq_clear(term); fmpz_clear(prod);
}

static void ac_exact_lin_doubled(fmpq_t out, const fmpq *u, const fmpz_mat_t vd, slong row, slong s)
{
    fmpq_zero(out);
    fmpq_t term;
    fmpq_init(term);
    for (slong i = 0; i < s; i++) {
        const fmpz *vi = fmpz_mat_entry(vd, row, i);
        if (fmpz_is_zero(vi) || fmpq_is_zero(u + i)) continue;
        fmpq_mul_fmpz(term, u + i, vi);
        fmpq_add(out, out, term);
    }
    fmpq_clear(term);
}

static void ac_eval_exp_i_pi_pow2(acb_t out, const fmpq_t phase_q, slong j, slong prec)
{
    fmpq_t scaled, half, rem; fmpz_t q2;
    fmpq_init(scaled); fmpq_init(half); fmpq_init(rem); fmpz_init(q2);
    fmpq_mul_2exp(scaled, phase_q, j);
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
    fmpq_clear(scaled); fmpq_clear(half); fmpq_clear(rem); fmpz_clear(q2);
}

static void ac_eval_leading_vec(acb_ptr out, const fmpq *q_phase, slong n_cosets, slong j, int is_shifted, slong prec)
{
    for (slong a = 0; a < n_cosets; a++) {
        if (!is_shifted && a == 0) {
            acb_one(out + 0);
        } else {
            ac_eval_exp_i_pi_pow2(out + a, q_phase + a, j, prec);
            if (!is_shifted) acb_mul_2exp_si(out + a, out + a, 1);
        }
    }
}

/* Exact leading term at j = 0 for all 4^s characteristics (a, b):
 *   Unshifted (z = 0): a=0 -> 1; a!=0 & odd(a.b) -> 0; a!=0 & even(a.b) -> 2*(-1)^{(v0_doubled[a].b)/2}*e^{i*pi*qX0[a]}
 *   Shifted   (z != 0): i^{(v0_z_doubled[a].b) mod 4} * e^{i*pi*qXz[a]} */
static void ac_eval_leading_all_j0(
    acb_ptr h_all,
    const fmpq *q_phase,
    const fmpz_mat_t v_doubled,
    slong s,
    int is_shifted,
    slong prec)
{
    const slong n_cosets = WORD(1) << s;
    acb_t base;
    acb_init(base);
    fmpz_t dot2;
    fmpz_init(dot2);

    for (slong a = 0; a < n_cosets; a++) {
        if (!is_shifted && a == 0) {
            for (slong b = 0; b < n_cosets; b++)
                acb_one(h_all + b);
            continue;
        }
        ac_eval_exp_i_pi_pow2(base, q_phase + a, 0, prec);
        if (!is_shifted) acb_mul_2exp_si(base, base, 1);

        for (slong b = 0; b < n_cosets; b++) {
            slong idx = a * n_cosets + b;
            if (!is_shifted && ac_parity_and(a, b)) {
                acb_zero(h_all + idx);
                continue;
            }
            fmpz_zero(dot2);
            for (slong i = 0; i < s; i++) {
                if ((b >> i) & 1L)
                    fmpz_add(dot2, dot2, fmpz_mat_entry(v_doubled, a, i));
            }
            if (!is_shifted) {
                /* dot2 is guaranteed even when a.b is even; divide by 2 and take parity */
                fmpz_fdiv_q_2exp(dot2, dot2, 1);
                acb_set(h_all + idx, base);
                if (fmpz_is_odd(dot2)) acb_neg(h_all + idx, h_all + idx);
            } else {
                ulong r4 = fmpz_fdiv_ui(dot2, 4);
                acb_set(h_all + idx, base);
                if (r4 == 1) acb_mul_onei(h_all + idx, h_all + idx);
                else if (r4 == 2) acb_neg(h_all + idx, h_all + idx);
                else if (r4 == 3) { acb_mul_onei(h_all + idx, h_all + idx); acb_neg(h_all + idx, h_all + idx); }
            }
        }
    }

    fmpz_clear(dot2);
    acb_clear(base);
}

static void ac_sqrt_branch_safe(acb_t w_out, const acb_t G, slong prec)
{
    if (arf_sgn(arb_midref(acb_realref(G))) < 0) {
        acb_t neg_G; acb_init(neg_G);
        acb_neg(neg_G, G);
        acb_sqrt(w_out, neg_G, prec);
        acb_mul_onei(w_out, w_out);
        acb_clear(neg_G);
    } else {
        acb_sqrt(w_out, G, prec);
    }
}

static int ac_sqrt_lock(acb_t w_out, const acb_t G, const acb_t hint, int require_inv4, slong prec)
{
    if (acb_contains_zero(G)) return 0;
    ac_sqrt_branch_safe(w_out, G, prec);

    const slong chk_prec = (prec < 128) ? prec : 128;
    arb_t dot, t1, t2;
    arb_init(dot); arb_init(t1); arb_init(t2);
    arb_mul(t1, acb_realref(w_out), acb_realref(hint), chk_prec);
    arb_mul(t2, acb_imagref(w_out), acb_imagref(hint), chk_prec);
    arb_add(dot, t1, t2, chk_prec);

    int ok = 1;
    if (arb_is_negative(dot)) {
        acb_neg(w_out, w_out);
        arb_neg(dot, dot);
    } else if (!arb_is_positive(dot)) {
        ok = 0;
    }

    if (ok && require_inv4) {
        arb_t aw, ah, rhs;
        arb_init(aw); arb_init(ah); arb_init(rhs);
        acb_abs(aw, w_out, chk_prec);
        acb_abs(ah, hint, chk_prec);
        arb_mul(rhs, aw, ah, chk_prec);
        arb_mul_si(rhs, rhs, 3, chk_prec);
        arb_mul_2exp_si(rhs, rhs, -2);
        if (!arb_ge(dot, rhs)) ok = 0;
        arb_clear(aw); arb_clear(ah); arb_clear(rhs);
    }

    arb_clear(dot); arb_clear(t1); arb_clear(t2);
    return ok;
}

static void ac_factor_exp(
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
    arb_t d_a, xl, rr, ph, er, cv, sv, el;
    arb_init(d_a); arb_init(xl); arb_init(rr); arb_init(ph);
    arb_init(er); arb_init(cv); arb_init(sv); arb_init(el);

    arb_set_fmpq(d_a, d, pre_prec);
    arb_mul(xl, acb_realref(tau_c), d_a, pre_prec);
    arb_mul(xl, xl, pi_over_ln2, pre_prec);
    arb_neg(xl, xl);
    arf_get_fmpz(e_out, arb_midref(xl), ARF_RND_FLOOR);

    arb_mul(rr, acb_realref(tau_c), d_a, pre_prec);
    arb_mul(rr, rr, pi_val, pre_prec);
    arb_neg(rr, rr);
    arb_mul_fmpz(el, ln2_val, e_out, pre_prec);
    arb_sub(rr, rr, el, pre_prec);
    arb_exp(er, rr, pre_prec);

    if (arb_is_zero(acb_imagref(tau_c))) {
        acb_set_arb(m_out, er);
    } else {
        arb_mul(ph, acb_imagref(tau_c), d_a, pre_prec);
        arb_neg(ph, ph);
        arb_sin_cos_pi(sv, cv, ph, pre_prec);
        arb_mul(cv, cv, er, pre_prec);
        arb_mul(sv, sv, er, pre_prec);
        acb_set_arb_arb(m_out, cv, sv);
    }
    acb_set_round(m_out, m_out, out_prec);

    arb_clear(d_a); arb_clear(xl); arb_clear(rr); arb_clear(ph);
    arb_clear(er); arb_clear(cv); arb_clear(sv); arb_clear(el);
}

/* Exact O(s * 4^s) Level-0 FWHT Duplication:
 * Given level-1 locked tables g0_j1 (and gz_j1 if shifted) at scale tau_0 = 2 * tau,
 * computes ALL 4^s squares G_all[a * 2^s + b] with certified zero-exp ldexp scaling. */
static int ac_level0_fwht_all(
    acb_ptr G_all_out,       /* length 4^s */
    acb_srcptr g0_j1,        /* length 2^s */
    acb_srcptr gz_j1,        /* length 2^s, or NULL if unshifted */
    const fmpq *d0,
    const fmpq *dz,
    const fmpq_t gap,
    const fmpq *gap_per_coset,
    const acb_t tau_0,       /* = 2 * tau */
    slong s,
    slong prec)
{
    const slong n_cosets = WORD(1) << s;
    const int is_shifted = (gz_j1 != NULL);
    if (!arb_is_positive(acb_realref(tau_0))) return -2;

    /* Tier 0: Certified Parallelogram-Gap O(2^s) Collapse for Level-0 All-4^s! */
    if (gap != NULL && fmpq_sgn(gap) > 0) {
        const slong shift_bits = prec + s + 20;
        arb_t lhs, rhs, tmp;
        arb_init(lhs); arb_init(rhs); arb_init(tmp);
        arb_const_pi(lhs, 96);
        arb_mul_2exp_si(lhs, lhs, -1);
        arb_set_fmpq(tmp, gap, 96);
        arb_mul(lhs, lhs, tmp, 96);
        arb_mul(lhs, lhs, acb_realref(tau_0), 96);
        arb_const_log2(rhs, 96);
        arb_mul_si(rhs, rhs, shift_bits, 96);
        int collapsed = arb_ge(lhs, rhs);
        arb_clear(lhs); arb_clear(rhs); arb_clear(tmp);

        if (collapsed) {
            mag_t m_c, m_sq, m_sum, m_maxz, tail_err;
            mag_init(m_c); mag_init(m_sq); mag_init(m_sum); mag_init(m_maxz); mag_init(tail_err);
            mag_zero(m_sum);
            if (!is_shifted) {
                for (slong c = 1; c < n_cosets; c++) {
                    acb_get_mag(m_c, g0_j1 + c);
                    mag_mul(m_sq, m_c, m_c);
                    mag_add(m_sum, m_sum, m_sq);
                }
                mag_mul_2exp_si(tail_err, m_sum, -shift_bits);
            } else {
                mag_zero(m_maxz);
                for (slong c = 0; c < n_cosets; c++) {
                    acb_get_mag(m_c, gz_j1 + c);
                    mag_max(m_maxz, m_maxz, m_c);
                    if (c >= 1) {
                        acb_get_mag(m_c, g0_j1 + c);
                        mag_add(m_sum, m_sum, m_c);
                    }
                }
                mag_mul(tail_err, m_maxz, m_sum);
                mag_mul_2exp_si(tail_err, tail_err, -shift_bits);
            }

            acb_t g_a, neg_ga;
            acb_init(g_a); acb_init(neg_ga);
            for (slong a = 0; a < n_cosets; a++) {
                if (!is_shifted) {
                    if (a == 0) acb_sqr(g_a, g0_j1 + 0, prec);
                    else { acb_mul(g_a, g0_j1 + 0, g0_j1 + a, prec); acb_mul_2exp_si(g_a, g_a, 1); }
                } else {
                    acb_mul(g_a, gz_j1 + a, g0_j1 + 0, prec);
                }
                mag_add(arb_radref(acb_realref(g_a)), arb_radref(acb_realref(g_a)), tail_err);
                mag_add(arb_radref(acb_imagref(g_a)), arb_radref(acb_imagref(g_a)), tail_err);
                if (is_shifted) acb_neg(neg_ga, g_a);

                acb_ptr dst = G_all_out + a * n_cosets;
                for (slong b = 0; b < n_cosets; b++) {
                    int odd = ac_parity_and(a, b);
                    if (!is_shifted) {
                        if (odd) acb_zero(dst + b);
                        else acb_set(dst + b, g_a);
                    } else {
                        acb_set(dst + b, odd ? neg_ga : g_a);
                    }
                }
            }
            acb_clear(g_a); acb_clear(neg_ga);
            mag_clear(m_c); mag_clear(m_sq); mag_clear(m_sum); mag_clear(m_maxz); mag_clear(tail_err);
            return 0;
        }
    }

    slong max_d_bits = 1;
    for (slong c = 0; c < n_cosets; c++) {
        if (!fmpq_is_zero(d0 + c)) {
            slong b = (slong)fmpz_bits(fmpq_numref(d0 + c)) - (slong)fmpz_bits(fmpq_denref(d0 + c)) + 2;
            if (b > max_d_bits) max_d_bits = b;
        }
        if (is_shifted && !fmpq_is_zero(dz + c)) {
            slong b = (slong)fmpz_bits(fmpq_numref(dz + c)) - (slong)fmpz_bits(fmpq_denref(dz + c)) + 2;
            if (b > max_d_bits) max_d_bits = b;
        }
    }
    mag_t tm; mag_init(tm); acb_get_mag(tm, tau_0);
    double td = mag_get_d(tm);
    mag_clear(tm);
    slong tau_bits = (td > 1.0 && isfinite(td)) ? (slong)ceil(log2(td)) : 1;
    slong pre_prec = prec + max_d_bits + tau_bits + 32;

    arb_t pi_val, ln2_val, pi_over_ln2;
    arb_init(pi_val); arb_init(ln2_val); arb_init(pi_over_ln2);
    arb_const_pi(pi_val, pre_prec);
    arb_const_log2(ln2_val, pre_prec);
    arb_div(pi_over_ln2, pi_val, ln2_val, pre_prec);

    fmpz *e0 = _fmpz_vec_init(n_cosets);
    acb_ptr u0 = _acb_vec_init(n_cosets);
    acb_ptr inv_m0 = _acb_vec_init(n_cosets);
    mag_ptr mag_u0 = (mag_ptr)malloc((size_t)n_cosets * sizeof(mag_struct));
    for (slong c = 0; c < n_cosets; c++) mag_init(mag_u0 + c);

    fmpz *ez = is_shifted ? _fmpz_vec_init(n_cosets) : NULL;
    acb_ptr uz = is_shifted ? _acb_vec_init(n_cosets) : NULL;
    acb_ptr inv_mz = is_shifted ? _acb_vec_init(n_cosets) : NULL;
    mag_ptr mag_uz = is_shifted ? (mag_ptr)malloc((size_t)n_cosets * sizeof(mag_struct)) : NULL;
    if (mag_uz) for (slong c = 0; c < n_cosets; c++) mag_init(mag_uz + c);

    acb_t m_tmp; acb_init(m_tmp);
    for (slong c = 0; c < n_cosets; c++) {
        ac_factor_exp(e0 + c, m_tmp, tau_0, d0 + c, pi_val, ln2_val, pi_over_ln2, pre_prec, prec);
        acb_mul(u0 + c, m_tmp, g0_j1 + c, prec);
        acb_get_mag(mag_u0 + c, u0 + c);
        if (!is_shifted) acb_inv(inv_m0 + c, m_tmp, prec);
        if (is_shifted) {
            ac_factor_exp(ez + c, m_tmp, tau_0, dz + c, pi_val, ln2_val, pi_over_ln2, pre_prec, prec);
            acb_mul(uz + c, m_tmp, gz_j1 + c, prec);
            acb_get_mag(mag_uz + c, uz + c);
            acb_inv(inv_mz + c, m_tmp, prec);
        }
    }
    acb_clear(m_tmp);
    arb_clear(pi_val); arb_clear(ln2_val); arb_clear(pi_over_ln2);

    const slong skip_de_thresh = -(prec + s + 20);
    const slong shift_bits = prec + s + 20;

    /* Per-coset Parallelogram-Gap O(1) collapse data for rows whose gap(a)/2 > eps_0! */
    double *gap_lb = NULL;
    double eps_0 = 1e300;
    mag_t cs_tail;
    mag_init(cs_tail);
    mag_zero(cs_tail);
    if (gap_per_coset != NULL) {
        arf_t lb_t; arf_init(lb_t);
        arb_get_lbound_arf(lb_t, acb_realref(tau_0), 64);
        double tau0_re_lb = arf_get_d(lb_t, ARF_RND_DOWN);
        if (tau0_re_lb > 0.0 && isfinite(tau0_re_lb)) {
            eps_0 = 1.004 * ((double)(shift_bits + 2) * 0.6931471805599453) / (3.141592653589793 * tau0_re_lb);
            gap_lb = (double *)malloc((size_t)n_cosets * sizeof(double));
            arb_t ga_t; arb_init(ga_t);
            for (slong a = 0; a < n_cosets; a++) {
                arb_set_fmpq(ga_t, gap_per_coset + a, 64);
                arb_get_lbound_arf(lb_t, ga_t, 64);
                gap_lb[a] = arf_get_d(lb_t, ARF_RND_DOWN);
            }
            arb_clear(ga_t);
            mag_t mc, msq, msum, mmaxz;
            mag_init(mc); mag_init(msq); mag_init(msum); mag_init(mmaxz);
            mag_zero(msum);
            if (!is_shifted) {
                for (slong c = 1; c < n_cosets; c++) {
                    acb_get_mag(mc, g0_j1 + c);
                    mag_mul(msq, mc, mc);
                    mag_add(msum, msum, msq);
                }
                mag_mul_2exp_si(cs_tail, msum, -shift_bits);
            } else {
                mag_zero(mmaxz);
                for (slong c = 0; c < n_cosets; c++) {
                    acb_get_mag(mc, gz_j1 + c);
                    mag_max(mmaxz, mmaxz, mc);
                    if (c >= 1) { acb_get_mag(mc, g0_j1 + c); mag_add(msum, msum, mc); }
                }
                mag_mul(cs_tail, mmaxz, msum);
                mag_mul_2exp_si(cs_tail, cs_tail, -shift_bits);
            }
            mag_clear(mc); mag_clear(msq); mag_clear(msum); mag_clear(mmaxz);
        }
        arf_clear(lb_t);
    }

    #pragma omp parallel if (!omp_in_parallel() && (n_cosets >= 512 || (prec >= 4096 && n_cosets >= 32)))
    {
        acb_ptr row = _acb_vec_init(n_cosets);
        acb_t g_col, neg_gcol;
        acb_init(g_col); acb_init(neg_gcol);
        fmpz_t de; fmpz_init(de);
        mag_t neg_err, tmag, inv_mag;
        mag_init(neg_err); mag_init(tmag); mag_init(inv_mag);

        #pragma omp for schedule(static)
        for (slong a = 0; a < n_cosets; a++) {
            /* Per-coset Parallelogram-Gap collapse skips BOTH the c-loop AND the FWHT for row a! */
            if (gap_lb != NULL && 0.5 * gap_lb[a] > eps_0) {
                if (!is_shifted) {
                    if (a == 0) acb_sqr(g_col, g0_j1 + 0, prec);
                    else { acb_mul(g_col, g0_j1 + 0, g0_j1 + a, prec); acb_mul_2exp_si(g_col, g_col, 1); }
                } else {
                    acb_mul(g_col, gz_j1 + a, g0_j1 + 0, prec);
                }
                mag_add(arb_radref(acb_realref(g_col)), arb_radref(acb_realref(g_col)), cs_tail);
                mag_add(arb_radref(acb_imagref(g_col)), arb_radref(acb_imagref(g_col)), cs_tail);
                if (is_shifted) acb_neg(neg_gcol, g_col);
                acb_ptr dst = G_all_out + a * n_cosets;
                for (slong b = 0; b < n_cosets; b++) {
                    int odd = ac_parity_and(a, b);
                    if (!is_shifted) {
                        if (odd) acb_zero(dst + b);
                        else acb_set(dst + b, g_col);
                    } else {
                        acb_set(dst + b, odd ? neg_gcol : g_col);
                    }
                }
                continue;
            }

            const fmpz *ea = (is_shifted ? ez : e0) + a;
            mag_zero(neg_err);

            for (slong c = 0; c < n_cosets; c++) {
                slong ca = c ^ a;
                fmpz_add(de, (is_shifted ? ez : e0) + ca, e0 + c);
                fmpz_sub(de, de, ea);

                if (fmpz_cmp_si(de, skip_de_thresh) < 0) {
                    mag_mul(tmag, (is_shifted ? mag_uz : mag_u0) + ca, mag_u0 + c);
                    mag_mul_2exp_fmpz(tmag, tmag, de);
                    mag_add(neg_err, neg_err, tmag);
                    acb_zero(row + c);
                    continue;
                }

                if (!is_shifted && c == ca)
                    acb_sqr(row + c, u0 + c, prec);
                else
                    acb_mul(row + c, (is_shifted ? uz : u0) + ca, u0 + c, prec);
                acb_mul_2exp_fmpz(row + c, row + c, de);
            }

            /* One 2^s-point FWHT computes sum_c (-1)^{c^T b} T_a[c] for ALL b simultaneously! */
            ac_fwht_inplace(row, n_cosets, prec);

            acb_srcptr inv_ma = (is_shifted ? inv_mz : inv_m0) + a;
            if (!mag_is_zero(neg_err)) {
                acb_get_mag(inv_mag, inv_ma);
                mag_mul(neg_err, neg_err, inv_mag);
            }

            acb_ptr dst = G_all_out + a * n_cosets;
            for (slong b = 0; b < n_cosets; b++) {
                if (!is_shifted && ac_parity_and(a, b)) {
                    acb_zero(dst + b);
                    continue;
                }
                acb_mul(dst + b, row + b, inv_ma, prec);
                if (ac_parity_and(a, b))
                    acb_neg(dst + b, dst + b);
                if (!mag_is_zero(neg_err)) {
                    mag_add(arb_radref(acb_realref(dst + b)), arb_radref(acb_realref(dst + b)), neg_err);
                    mag_add(arb_radref(acb_imagref(dst + b)), arb_radref(acb_imagref(dst + b)), neg_err);
                }
            }
        }

        mag_clear(neg_err); mag_clear(tmag); mag_clear(inv_mag);
        fmpz_clear(de);
        acb_clear(g_col); acb_clear(neg_gcol);
        _acb_vec_clear(row, n_cosets);
    }

    mag_clear(cs_tail);
    if (gap_lb) free(gap_lb);

    for (slong c = 0; c < n_cosets; c++) mag_clear(mag_u0 + c);
    free(mag_u0);
    _fmpz_vec_clear(e0, n_cosets);
    _acb_vec_clear(u0, n_cosets);
    _acb_vec_clear(inv_m0, n_cosets);
    if (is_shifted) {
        for (slong c = 0; c < n_cosets; c++) mag_clear(mag_uz + c);
        free(mag_uz);
        _fmpz_vec_clear(ez, n_cosets);
        _acb_vec_clear(uz, n_cosets);
        _acb_vec_clear(inv_mz, n_cosets);
    }
    return 0;
}

/* Single top-down scalar pass at tau_pt evaluating:
 * - Upper levels l = J_act_top .. 1 (2^s cosets): G0_up/Gz_up and/or locked hints save_h0/save_hz
 * - Level 0 (all 4^s characteristics via O(s*4^s) FWHT): G_all_out and/or locked save_hall! */
static int ac_eval_point_all(
    acb_ptr G0_up,             /* length (J_seed + 1) * n_cosets (uses l = 1..J_act_top), or NULL */
    acb_ptr Gz_up,             /* or NULL */
    acb_ptr G_all_out,         /* length 4^s, or NULL */
    double *min_G_out,         /* length J_seed + 1 (index 0 = min over all non-odd (a,b)!), or NULL */
    acb_ptr save_h0,           /* length (J_seed + 1) * n_cosets (levels 1..J_seed), or NULL */
    acb_ptr save_hz,           /* or NULL */
    acb_ptr save_hall,         /* length 4^s (level 0 locked g_{a,b}), or NULL */
    acb_ptr cur_0,
    acb_ptr cur_z,
    acb_ptr tmp_G0,
    acb_ptr tmp_Gz,
    acb_srcptr lock_h0,
    acb_srcptr lock_hz,
    acb_srcptr lock_hall,
    const acb_t tau_pt,
    double tau_re_lb,
    const fmpq *qX0,
    const fmpq *qXz,
    const fmpq_t lam1_sq,
    const theta_node_voronoi_t *nv,
    slong j_top,
    slong J_act_top,
    slong J_seed,
    slong P_pc,
    slong L_bits,
    slong B_bits,
    theta_doubling_stats_t *stats)
{
    const slong s = nv->s;
    const slong n_cosets = nv->n_cosets;
    const slong n_all = n_cosets * n_cosets;
    const int is_shifted = (lock_hz != NULL && cur_z != NULL);

    ac_eval_leading_vec(cur_0, qX0, n_cosets, j_top, 0, P_pc);
    arb_t tail_top; arb_init(tail_top);
    theta_top_tail_bound_arb(tail_top, s, j_top, acb_realref(tau_pt), nv->gap_0, lam1_sq, P_pc);
    for (slong a = 0; a < n_cosets; a++) acb_add_error_arb(cur_0 + a, tail_top);
    if (is_shifted) {
        ac_eval_leading_vec(cur_z, qXz, n_cosets, j_top, 1, P_pc);
        theta_top_tail_bound_arb(tail_top, s, j_top, acb_realref(tau_pt), nv->gap_z, lam1_sq, P_pc);
        for (slong a = 0; a < n_cosets; a++) acb_add_error_arb(cur_z + a, tail_top);
    }
    arb_clear(tail_top);

    if (save_h0 != NULL) {
        for (slong l = j_top; l <= J_seed; l++) {
            ac_eval_leading_vec(save_h0 + l * n_cosets, qX0, n_cosets, l, 0, P_pc);
            if (is_shifted && save_hz)
                ac_eval_leading_vec(save_hz + l * n_cosets, qXz, n_cosets, l, 1, P_pc);
        }
    }

    acb_t tau_lvl, s_lead;
    acb_init(tau_lvl); acb_init(s_lead);
    arb_t abs_c; arb_init(abs_c);
    arf_t lb; arf_init(lb);
    int ok = 1;

    /* Upper levels: l = j_top - 1 down to 1 (strictly 2^s cosets!) */
    for (slong l = j_top - 1; l >= 1 && ok; l--) {
        acb_mul_2exp_si(tau_lvl, tau_pt, l + 1);
        if (theta_doubling_step_scalar_gap(
                tmp_G0, cur_0, NULL, nv->d0, NULL, nv->d_max_0, nv->gap_0, nv->gap_0_per_coset,
                tau_lvl, s, P_pc, L_bits, B_bits, 1, stats) != 0) { ok = 0; break; }
        if (is_shifted) {
            if (theta_doubling_step_scalar_gap(
                    tmp_Gz, cur_0, cur_z, nv->d0, nv->dz, nv->d_max_z, nv->gap_z, nv->gap_z_per_coset,
                    tau_lvl, s, P_pc, L_bits, B_bits, 1, stats) != 0) { ok = 0; break; }
        }

        if (l <= J_act_top) {
            if (G0_up) _acb_vec_set(G0_up + l * n_cosets, tmp_G0, n_cosets);
            if (is_shifted && Gz_up) _acb_vec_set(Gz_up + l * n_cosets, tmp_Gz, n_cosets);
            if (min_G_out) {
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

        for (slong a = 0; a < n_cosets; a++) {
            if (l <= J_seed) {
                if (!ac_sqrt_lock(cur_0 + a, tmp_G0 + a, lock_h0 + l * n_cosets + a, 0, P_pc)) { ok = 0; break; }
                if (save_h0) acb_set(save_h0 + l * n_cosets + a, cur_0 + a);
                if (is_shifted) {
                    if (!ac_sqrt_lock(cur_z + a, tmp_Gz + a, lock_hz + l * n_cosets + a, 0, P_pc)) { ok = 0; break; }
                    if (save_hz) acb_set(save_hz + l * n_cosets + a, cur_z + a);
                }
            } else {
                if (a == 0) acb_one(s_lead);
                else { ac_eval_exp_i_pi_pow2(s_lead, qX0 + a, l, P_pc); acb_mul_2exp_si(s_lead, s_lead, 1); }
                if (!ac_sqrt_lock(cur_0 + a, tmp_G0 + a, s_lead, 0, P_pc)) { ok = 0; break; }
                if (is_shifted) {
                    ac_eval_exp_i_pi_pow2(s_lead, qXz + a, l, P_pc);
                    if (!ac_sqrt_lock(cur_z + a, tmp_Gz + a, s_lead, 0, P_pc)) { ok = 0; break; }
                }
            }
        }
    }

    /* Level 0: ONE O(s * 4^s) FWHT produces ALL 4^s characteristics simultaneously! */
    if (ok && (G_all_out != NULL || save_hall != NULL || min_G_out != NULL)) {
        acb_ptr G_tmp_all = (G_all_out != NULL) ? G_all_out : _acb_vec_init(n_all);
        acb_mul_2exp_si(tau_lvl, tau_pt, 1); /* 2 * tau_pt */
        if (ac_level0_fwht_all(G_tmp_all, cur_0, is_shifted ? cur_z : NULL,
                               nv->d0, is_shifted ? nv->dz : NULL,
                               is_shifted ? nv->gap_z : nv->gap_0,
                               is_shifted ? nv->gap_z_per_coset : nv->gap_0_per_coset,
                               tau_lvl, s, P_pc) != 0) {
            ok = 0;
        }
        if (ok && min_G_out != NULL) {
            double mg0 = 1e300;
            for (slong a = 0; a < n_cosets && ok; a++) {
                for (slong b = 0; b < n_cosets; b++) {
                    if (!is_shifted && ac_parity_and(a, b)) continue;
                    slong idx = a * n_cosets + b;
                    if (acb_contains_zero(G_tmp_all + idx)) { ok = 0; break; }
                    acb_abs(abs_c, G_tmp_all + idx, 64);
                    arb_get_lbound_arf(lb, abs_c, 64);
                    double v = arf_get_d(lb, ARF_RND_DOWN);
                    if (v < mg0) mg0 = v;
                }
            }
            if (!ok || !(mg0 > 0.0)) ok = 0;
            else min_G_out[0] = mg0;
        }
        if (ok && save_hall != NULL) {
            for (slong a = 0; a < n_cosets && ok; a++) {
                for (slong b = 0; b < n_cosets; b++) {
                    slong idx = a * n_cosets + b;
                    if (!is_shifted && ac_parity_and(a, b)) {
                        acb_zero(save_hall + idx);
                        continue;
                    }
                    if (!ac_sqrt_lock(save_hall + idx, G_tmp_all + idx, lock_hall + idx, 0, P_pc)) {
                        ok = 0; break;
                    }
                }
            }
        }
        if (G_all_out == NULL) _acb_vec_clear(G_tmp_all, n_all);
    }

    arf_clear(lb); arb_clear(abs_c);
    acb_clear(tau_lvl); acb_clear(s_lead);
    return ok ? 0 : -1;
}

static void ac_aliasing_tail_arb(arb_t tail_out, const arb_t M_j, double rho, double delta, slong N, slong prec)
{
    arb_t ra, dl, q, qN, omq, omqN, t1, t2;
    arb_init(ra); arb_init(dl); arb_init(q); arb_init(qN);
    arb_init(omq); arb_init(omqN); arb_init(t1); arb_init(t2);
    arb_set_d(ra, rho); arb_set_d(dl, delta);
    arb_div(q, ra, dl, prec);
    arb_pow_ui(qN, q, (ulong)N, prec);
    arb_sub_si(omq, q, 1, prec); arb_neg(omq, omq);
    arb_sub_si(omqN, qN, 1, prec); arb_neg(omqN, omqN);
    arb_div(t1, qN, omq, prec);
    arb_mul(t2, qN, q, prec);
    arb_mul(omqN, omqN, omq, prec);
    arb_div(t2, t2, omqN, prec);
    arb_add(tail_out, t1, t2, prec);
    arb_mul(tail_out, tail_out, M_j, prec);
    arb_clear(ra); arb_clear(dl); arb_clear(q); arb_clear(qN);
    arb_clear(omq); arb_clear(omqN); arb_clear(t1); arb_clear(t2);
}

/* Single-Circle Finite-DFT Zero-Error Streaming Certification for ALL 4^s Characteristics! */
static int ac_certify_single_circle(
    double *step_ratio_out,
    double *suggest_scale_out,
    const acb_t t_0,
    double t0_re,
    double rho,
    acb_srcptr lock_h0,
    acb_srcptr lock_hz,
    acb_srcptr lock_hall,
    acb_ptr G0_up_c,
    acb_ptr Gz_up_c,
    acb_ptr G_all_c,
    int *center_valid_io,
    slong *center_J_act_io,
    double *min_G_cache,
    acb_ptr cur_0,
    acb_ptr cur_z,
    acb_ptr tmp_G0,
    acb_ptr tmp_Gz,
    acb_ptr G0_up_s,
    acb_ptr Gz_up_s,
    acb_ptr G_all_s,
    arb_ptr D_up_0,
    arb_ptr D_up_z,
    arb_ptr D_lvl0_all,
    const fmpq *qX0,
    const fmpq *qXz,
    const fmpq_t lam1_sq,
    double lam1_sq_d,
    const theta_node_voronoi_t *nv,
    slong j_top,
    slong J_seed,
    slong P_pc,
    slong L_bits,
    slong B_bits,
    slong *evals_io,
    double *max_ratio_io,
    theta_doubling_stats_t *stats)
{
    const slong s = nv->s;
    const slong n_cosets = nv->n_cosets;
    const slong n_all = n_cosets * n_cosets;
    const int is_shifted = (lock_hz != NULL && cur_z != NULL);

    double delta = fmin(0.68 * t0_re, fmax(2.60 * rho, 0.45 * t0_re));
    if (rho >= 0.45 * delta || t0_re - delta <= 0.12 * t0_re) return -1;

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

    slong J_act_top = -1;
    arb_t tail_chk, lim_const;
    arb_init(tail_chk); arb_init(lim_const);
    arb_set_si(lim_const, 1); arb_mul_2exp_si(lim_const, lim_const, -3);
    for (slong j = J_seed; j >= 0; j--) {
        theta_top_tail_bound_arb(tail_chk, s, j, min_re_disk_a, nv->gap_0, lam1_sq, P_pc);
        int act = !arb_lt(tail_chk, lim_const);
        if (!act && is_shifted) {
            theta_top_tail_bound_arb(tail_chk, s, j, min_re_disk_a, nv->gap_z, lam1_sq, P_pc);
            act = !arb_lt(tail_chk, lim_const);
        }
        if (act) { J_act_top = j; break; }
    }
    arb_clear(tail_chk); arb_clear(lim_const);

    if (J_act_top < 0) {
        arb_clear(rho_a); arb_clear(delta_a); arb_clear(min_re_disk_a); arb_clear(min_re_an_a);
        if (step_ratio_out) *step_ratio_out = 0.05;
        return 0;
    }

    const slong L_act = J_act_top + 1;

    if (!(*center_valid_io) || *center_J_act_io < J_act_top) {
        if (ac_eval_point_all(
                G0_up_c, is_shifted ? Gz_up_c : NULL, G_all_c, min_G_cache,
                NULL, NULL, NULL, cur_0, cur_z, tmp_G0, tmp_Gz,
                lock_h0, lock_hz, lock_hall, t_0, t0_re,
                qX0, qXz, lam1_sq, nv, j_top, J_act_top, J_seed, P_pc, L_bits, B_bits, stats) != 0) {
            arb_clear(rho_a); arb_clear(delta_a); arb_clear(min_re_disk_a); arb_clear(min_re_an_a);
            return -1;
        }
        if (evals_io) (*evals_io)++;
        *center_valid_io = 1;
        *center_J_act_io = J_act_top;
    }

    static const slong N_sched[9] = {4, 6, 8, 12, 16, 24, 32, 48, 64};
    arb_ptr M_arr = _arb_vec_init(L_act);
    arb_ptr tail_arr = _arb_vec_init(L_act);
    arb_t t_cap, l1_arb, scale_an_a, E_an_a;
    arb_init(t_cap); arb_init(l1_arb); arb_init(scale_an_a); arb_init(E_an_a);
    arb_set_fmpq(l1_arb, lam1_sq, 128);

    for (slong j = 0; j < L_act; j++) {
        arb_mul(scale_an_a, min_re_an_a, l1_arb, 128);
        arb_mul_2exp_si(scale_an_a, scale_an_a, j);
        theta_shell_E_ub_arb(E_an_a, s, scale_an_a, 128);
        arb_sqr(M_arr + j, E_an_a, 128);
        arf_t ub_m; arf_init(ub_m);
        arb_get_ubound_arf(ub_m, M_arr + j, 128);
        arb_set_arf(M_arr + j, ub_m);
        arf_clear(ub_m);
    }
    arb_clear(l1_arb); arb_clear(scale_an_a); arb_clear(E_an_a);
    arb_clear(rho_a); arb_clear(delta_a); arb_clear(min_re_disk_a); arb_clear(min_re_an_a);

    slong N_use = -1;
    for (int ni = 0; ni < 9; ni++) {
        slong Nc = N_sched[ni];
        int tail_ok = 1;
        for (slong j = 0; j < L_act; j++) {
            ac_aliasing_tail_arb(tail_arr + j, M_arr + j, rho, delta, Nc, 96);
            arb_set_d(t_cap, 0.12 * 0.9375 * min_G_cache[j]);
            if (!arb_lt(tail_arr + j, t_cap)) { tail_ok = 0; break; }
        }
        if (tail_ok) { N_use = Nc; break; }
    }
    arb_clear(t_cap);
    if (N_use < 0) {
        _arb_vec_clear(M_arr, L_act); _arb_vec_clear(tail_arr, L_act);
        if (suggest_scale_out) *suggest_scale_out = 0.55;
        return -2;
    }

    for (slong j = 0; j < L_act; j++)
        ac_aliasing_tail_arb(tail_arr + j, M_arr + j, rho, delta, N_use, P_pc);
    _arb_vec_clear(M_arr, L_act);

    for (slong i = 0; i < L_act * n_cosets; i++) {
        arb_zero(D_up_0 + i);
        if (is_shifted) arb_zero(D_up_z + i);
    }
    for (slong i = 0; i < n_all; i++) arb_zero(D_lvl0_all + i);

    const slong m_first = N_use / 2;
    acb_t w_m, dc; acb_init(w_m); acb_init(dc);
    arb_t r_arb, ang, sv, cv, da, ga;
    arb_init(r_arb); arb_init(ang); arb_init(sv); arb_init(cv); arb_init(da); arb_init(ga);
    arb_set_d(r_arb, rho);
    arf_t lb_re; arf_init(lb_re);

    /* First point m_first = N_use / 2 (exact t_0 - rho) for zero-waste pre-screen */
    acb_sub_arb(w_m, t_0, r_arb, P_pc);
    arb_get_lbound_arf(lb_re, acb_realref(w_m), 64);
    double w_re_lb = arf_get_d(lb_re, ARF_RND_DOWN);

    int ok = (ac_eval_point_all(
        G0_up_s, is_shifted ? Gz_up_s : NULL, G_all_s, NULL,
        NULL, NULL, NULL, cur_0, cur_z, tmp_G0, tmp_Gz,
        lock_h0, lock_hz, lock_hall, w_m, w_re_lb,
        qX0, qXz, lam1_sq, nv, j_top, J_act_top, J_seed, P_pc, L_bits, B_bits, stats) == 0);
    if (evals_io) (*evals_io)++;

    if (!ok) {
        arf_clear(lb_re); arb_clear(r_arb); arb_clear(ang); arb_clear(sv); arb_clear(cv);
        arb_clear(da); arb_clear(ga); acb_clear(w_m); acb_clear(dc);
        _arb_vec_clear(tail_arr, L_act);
        if (suggest_scale_out) *suggest_scale_out = 0.50;
        return -2;
    }

    double first_max_rel = 0.0;
    for (slong l = 1; l <= J_act_top; l++) {
        slong off = l * n_cosets;
        for (slong a = 0; a < n_cosets; a++) {
            acb_sub(dc, G0_up_s + off + a, G0_up_c + off + a, P_pc);
            acb_abs(da, dc, P_pc);
            arb_add(D_up_0 + off + a, D_up_0 + off + a, da, P_pc);
            acb_abs(ga, G0_up_c + off + a, 64);
            double dd = arf_get_d(arb_midref(da), ARF_RND_UP);
            double gg = arf_get_d(arb_midref(ga), ARF_RND_DOWN);
            if (gg > 0.0 && dd / gg > first_max_rel) first_max_rel = dd / gg;
            if (is_shifted) {
                acb_sub(dc, Gz_up_s + off + a, Gz_up_c + off + a, P_pc);
                acb_abs(da, dc, P_pc);
                arb_add(D_up_z + off + a, D_up_z + off + a, da, P_pc);
                acb_abs(ga, Gz_up_c + off + a, 64);
                dd = arf_get_d(arb_midref(da), ARF_RND_UP);
                gg = arf_get_d(arb_midref(ga), ARF_RND_DOWN);
                if (gg > 0.0 && dd / gg > first_max_rel) first_max_rel = dd / gg;
            }
        }
    }
    for (slong a = 0; a < n_cosets; a++) {
        for (slong b = 0; b < n_cosets; b++) {
            if (!is_shifted && ac_parity_and(a, b)) continue;
            slong idx = a * n_cosets + b;
            acb_sub(dc, G_all_s + idx, G_all_c + idx, P_pc);
            acb_abs(da, dc, P_pc);
            arb_add(D_lvl0_all + idx, D_lvl0_all + idx, da, P_pc);
            acb_abs(ga, G_all_c + idx, 64);
            double dd = arf_get_d(arb_midref(da), ARF_RND_UP);
            double gg = arf_get_d(arb_midref(ga), ARF_RND_DOWN);
            if (gg > 0.0 && dd / gg > first_max_rel) first_max_rel = dd / gg;
        }
    }

    double pred_r = ((double)(N_use - 1) * first_max_rel) / 0.9375;
    if (pred_r > 1.25) {
        double sc = 0.80 / pred_r;
        if (sc > 0.72) sc = 0.72;
        if (sc < 0.25) sc = 0.25;
        if (suggest_scale_out) *suggest_scale_out = sc;
        arf_clear(lb_re); arb_clear(r_arb); arb_clear(ang); arb_clear(sv); arb_clear(cv);
        arb_clear(da); arb_clear(ga); acb_clear(w_m); acb_clear(dc);
        _arb_vec_clear(tail_arr, L_act);
        return -2;
    }

    /* Stream remaining N_use - 1 circle points (OpenMP-parallel when outer loop is sequential & s >= 4) */
    int use_omp = 0;
#ifdef _OPENMP
    if (!omp_in_parallel() && N_use >= 4 && s >= 4) use_omp = 1;
#endif

    if (use_omp) {
        int par_ok = 1;
        slong par_evals = 0;
        #pragma omp parallel
        {
            acb_ptr l_cur_0 = _acb_vec_init(n_cosets);
            acb_ptr l_cur_z = is_shifted ? _acb_vec_init(n_cosets) : NULL;
            acb_ptr l_tmp_G0 = _acb_vec_init(n_cosets);
            acb_ptr l_tmp_Gz = is_shifted ? _acb_vec_init(n_cosets) : NULL;
            acb_ptr l_G0_up = _acb_vec_init(L_act * n_cosets);
            acb_ptr l_Gz_up = is_shifted ? _acb_vec_init(L_act * n_cosets) : NULL;
            acb_ptr l_G_all = _acb_vec_init(n_all);
            arb_ptr l_D0 = _arb_vec_init(L_act * n_cosets);
            arb_ptr l_Dz = is_shifted ? _arb_vec_init(L_act * n_cosets) : NULL;
            arb_ptr l_Dall = _arb_vec_init(n_all);
            for (slong i = 0; i < L_act * n_cosets; i++) {
                arb_zero(l_D0 + i);
                if (is_shifted) arb_zero(l_Dz + i);
            }
            for (slong i = 0; i < n_all; i++) arb_zero(l_Dall + i);

            acb_t l_w, l_dc; acb_init(l_w); acb_init(l_dc);
            arb_t l_ang, l_sv, l_cv, l_da;
            arb_init(l_ang); arb_init(l_sv); arb_init(l_cv); arb_init(l_da);
            arf_t l_lb; arf_init(l_lb);
            theta_doubling_stats_t l_stats = {0, 0, 0};
            slong l_evals = 0;

            #pragma omp for schedule(dynamic, 1)
            for (slong m = 0; m < N_use; m++) {
                if (m == m_first) continue;
                int cur_ok;
                #pragma omp atomic read
                cur_ok = par_ok;
                if (!cur_ok) continue;

                arb_set_si(l_ang, 2 * m);
                arb_div_si(l_ang, l_ang, N_use, P_pc);
                arb_sin_cos_pi(l_sv, l_cv, l_ang, P_pc);
                arb_mul(l_cv, l_cv, r_arb, P_pc);
                arb_mul(l_sv, l_sv, r_arb, P_pc);
                acb_set_arb_arb(l_w, l_cv, l_sv);
                acb_add(l_w, l_w, t_0, P_pc);
                arb_get_lbound_arf(l_lb, acb_realref(l_w), 64);
                double l_re_lb = arf_get_d(l_lb, ARF_RND_DOWN);

                int rc_pt = ac_eval_point_all(
                    l_G0_up, is_shifted ? l_Gz_up : NULL, l_G_all, NULL,
                    NULL, NULL, NULL, l_cur_0, l_cur_z, l_tmp_G0, l_tmp_Gz,
                    lock_h0, lock_hz, lock_hall, l_w, l_re_lb,
                    qX0, qXz, lam1_sq, nv, j_top, J_act_top, J_seed, P_pc, L_bits, B_bits, &l_stats);
                l_evals++;
                if (rc_pt != 0) {
                    #pragma omp atomic write
                    par_ok = 0;
                    continue;
                }

                for (slong l = 1; l <= J_act_top; l++) {
                    slong off = l * n_cosets;
                    for (slong a = 0; a < n_cosets; a++) {
                        acb_sub(l_dc, l_G0_up + off + a, G0_up_c + off + a, P_pc);
                        acb_abs(l_da, l_dc, P_pc);
                        arb_add(l_D0 + off + a, l_D0 + off + a, l_da, P_pc);
                        if (is_shifted) {
                            acb_sub(l_dc, l_Gz_up + off + a, Gz_up_c + off + a, P_pc);
                            acb_abs(l_da, l_dc, P_pc);
                            arb_add(l_Dz + off + a, l_Dz + off + a, l_da, P_pc);
                        }
                    }
                }
                for (slong a = 0; a < n_cosets; a++) {
                    for (slong b = 0; b < n_cosets; b++) {
                        if (!is_shifted && ac_parity_and(a, b)) continue;
                        slong idx = a * n_cosets + b;
                        acb_sub(l_dc, l_G_all + idx, G_all_c + idx, P_pc);
                        acb_abs(l_da, l_dc, P_pc);
                        arb_add(l_Dall + idx, l_Dall + idx, l_da, P_pc);
                    }
                }
            }

            #pragma omp critical(ac_circle_merge)
            {
                for (slong i = 0; i < L_act * n_cosets; i++) {
                    arb_add(D_up_0 + i, D_up_0 + i, l_D0 + i, P_pc);
                    if (is_shifted) arb_add(D_up_z + i, D_up_z + i, l_Dz + i, P_pc);
                }
                for (slong i = 0; i < n_all; i++)
                    arb_add(D_lvl0_all + i, D_lvl0_all + i, l_Dall + i, P_pc);
                par_evals += l_evals;
                if (stats) {
                    stats->ldexp_calls += l_stats.ldexp_calls;
                    stats->fwht_calls += l_stats.fwht_calls;
                }
            }

            arf_clear(l_lb);
            arb_clear(l_ang); arb_clear(l_sv); arb_clear(l_cv); arb_clear(l_da);
            acb_clear(l_w); acb_clear(l_dc);
            _arb_vec_clear(l_D0, L_act * n_cosets);
            _arb_vec_clear(l_Dall, n_all);
            _acb_vec_clear(l_cur_0, n_cosets);
            _acb_vec_clear(l_tmp_G0, n_cosets);
            _acb_vec_clear(l_G0_up, L_act * n_cosets);
            _acb_vec_clear(l_G_all, n_all);
            if (is_shifted) {
                _arb_vec_clear(l_Dz, L_act * n_cosets);
                _acb_vec_clear(l_cur_z, n_cosets);
                _acb_vec_clear(l_tmp_Gz, n_cosets);
                _acb_vec_clear(l_Gz_up, L_act * n_cosets);
            }
        }
        if (evals_io) (*evals_io) += par_evals;
        if (!par_ok) ok = 0;
    } else {
        for (slong m = 0; m < N_use && ok; m++) {
            if (m == m_first) continue;
            arb_set_si(ang, 2 * m);
            arb_div_si(ang, ang, N_use, P_pc);
            arb_sin_cos_pi(sv, cv, ang, P_pc);
            arb_mul(cv, cv, r_arb, P_pc);
            arb_mul(sv, sv, r_arb, P_pc);
            acb_set_arb_arb(w_m, cv, sv);
            acb_add(w_m, w_m, t_0, P_pc);
            arb_get_lbound_arf(lb_re, acb_realref(w_m), 64);
            w_re_lb = arf_get_d(lb_re, ARF_RND_DOWN);

            if (ac_eval_point_all(
                    G0_up_s, is_shifted ? Gz_up_s : NULL, G_all_s, NULL,
                    NULL, NULL, NULL, cur_0, cur_z, tmp_G0, tmp_Gz,
                    lock_h0, lock_hz, lock_hall, w_m, w_re_lb,
                    qX0, qXz, lam1_sq, nv, j_top, J_act_top, J_seed, P_pc, L_bits, B_bits, stats) != 0) {
                ok = 0; break;
            }
            if (evals_io) (*evals_io)++;

            for (slong l = 1; l <= J_act_top; l++) {
                slong off = l * n_cosets;
                for (slong a = 0; a < n_cosets; a++) {
                    acb_sub(dc, G0_up_s + off + a, G0_up_c + off + a, P_pc);
                    acb_abs(da, dc, P_pc);
                    arb_add(D_up_0 + off + a, D_up_0 + off + a, da, P_pc);
                    if (is_shifted) {
                        acb_sub(dc, Gz_up_s + off + a, Gz_up_c + off + a, P_pc);
                        acb_abs(da, dc, P_pc);
                        arb_add(D_up_z + off + a, D_up_z + off + a, da, P_pc);
                    }
                }
            }
            for (slong a = 0; a < n_cosets; a++) {
                for (slong b = 0; b < n_cosets; b++) {
                    if (!is_shifted && ac_parity_and(a, b)) continue;
                    slong idx = a * n_cosets + b;
                    acb_sub(dc, G_all_s + idx, G_all_c + idx, P_pc);
                    acb_abs(da, dc, P_pc);
                    arb_add(D_lvl0_all + idx, D_lvl0_all + idx, da, P_pc);
                }
            }
        }
    }

    arf_clear(lb_re); arb_clear(r_arb); arb_clear(ang); arb_clear(sv); arb_clear(cv);
    arb_clear(da); arb_clear(ga); acb_clear(w_m); acb_clear(dc);
    if (!ok) { _arb_vec_clear(tail_arr, L_act); return -1; }

    /* Strict full-P_pc outward-rounded verification across ALL levels l = J_act_top..1 and ALL 4^s at l = 0! */
    arb_t coeff, omg, lhs_b, rhs_b, abs_c, rat_b;
    arb_init(coeff); arb_init(omg); arb_init(lhs_b); arb_init(rhs_b); arb_init(abs_c); arb_init(rat_b);
    arb_set_si(coeff, N_use - 1); arb_div_si(coeff, coeff, N_use, P_pc);
    arb_set_si(omg, 15); arb_mul_2exp_si(omg, omg, -4);

    double step_max_r = 0.0;
    arf_t ub; arf_init(ub);

    for (slong l = J_act_top; l >= 1 && ok; l--) {
        slong off = l * n_cosets;
        for (slong a = 0; a < n_cosets; a++) {
            arb_mul(lhs_b, D_up_0 + off + a, coeff, P_pc);
            arb_add(lhs_b, lhs_b, tail_arr + l, P_pc);
            acb_abs(abs_c, G0_up_c + off + a, P_pc);
            arb_mul(rhs_b, abs_c, omg, P_pc);
            if (!arb_lt(lhs_b, rhs_b)) { ok = 0; break; }
            arb_div(rat_b, lhs_b, rhs_b, 64);
            arb_get_ubound_arf(ub, rat_b, 64);
            double rd = arf_get_d(ub, ARF_RND_UP);
            if (rd > step_max_r) step_max_r = rd;
            if (max_ratio_io && rd > *max_ratio_io) *max_ratio_io = rd;

            if (is_shifted) {
                arb_mul(lhs_b, D_up_z + off + a, coeff, P_pc);
                arb_add(lhs_b, lhs_b, tail_arr + l, P_pc);
                acb_abs(abs_c, Gz_up_c + off + a, P_pc);
                arb_mul(rhs_b, abs_c, omg, P_pc);
                if (!arb_lt(lhs_b, rhs_b)) { ok = 0; break; }
                arb_div(rat_b, lhs_b, rhs_b, 64);
                arb_get_ubound_arf(ub, rat_b, 64);
                rd = arf_get_d(ub, ARF_RND_UP);
                if (rd > step_max_r) step_max_r = rd;
                if (max_ratio_io && rd > *max_ratio_io) *max_ratio_io = rd;
            }
        }
    }

    for (slong a = 0; a < n_cosets && ok; a++) {
        for (slong b = 0; b < n_cosets; b++) {
            if (!is_shifted && ac_parity_and(a, b)) continue;
            slong idx = a * n_cosets + b;
            arb_mul(lhs_b, D_lvl0_all + idx, coeff, P_pc);
            arb_add(lhs_b, lhs_b, tail_arr + 0, P_pc);
            acb_abs(abs_c, G_all_c + idx, P_pc);
            arb_mul(rhs_b, abs_c, omg, P_pc);
            if (!arb_lt(lhs_b, rhs_b)) { ok = 0; break; }
            arb_div(rat_b, lhs_b, rhs_b, 64);
            arb_get_ubound_arf(ub, rat_b, 64);
            double rd = arf_get_d(ub, ARF_RND_UP);
            if (rd > step_max_r) step_max_r = rd;
            if (max_ratio_io && rd > *max_ratio_io) *max_ratio_io = rd;
        }
    }

    arf_clear(ub);
    arb_clear(coeff); arb_clear(omg); arb_clear(lhs_b); arb_clear(rhs_b); arb_clear(abs_c); arb_clear(rat_b);
    _arb_vec_clear(tail_arr, L_act);

    if (ok) {
        if (step_ratio_out) *step_ratio_out = step_max_r;
        return 0;
    }
    return -1;
}

static int ac_walk_segment(
    acb_ptr hints_0, acb_ptr hints_z, acb_ptr hints_all,
    acb_ptr next_h0, acb_ptr next_hz, acb_ptr next_hall,
    acb_ptr G0_up_c, acb_ptr Gz_up_c, acb_ptr G_all_c,
    acb_ptr G0_up_s, acb_ptr Gz_up_s, acb_ptr G_all_s,
    acb_ptr cur_0, acb_ptr cur_z, acb_ptr tmp_G0, acb_ptr tmp_Gz,
    arb_ptr D_up_0, arb_ptr D_up_z, arb_ptr D_lvl0_all,
    const acb_t tau_start, const acb_t tau_end,
    const fmpq *qX0, const fmpq *qXz, const fmpq_t lam1_sq, double lam1_sq_d,
    const theta_node_voronoi_t *nv, slong J_seed, slong J_init, slong P_pc,
    slong L_bits, slong B_bits, slong *K_io, slong *evals_io, double *max_ratio_io,
    theta_doubling_stats_t *stats)
{
    const slong n_cosets = nv->n_cosets;
    const slong n_all = n_cosets * n_cosets;
    const slong h_len = (J_seed + 1) * n_cosets;
    const int is_shifted = (hints_z != NULL);

    acb_t t_cur, t_nxt, dir_seg, step_vec;
    acb_init(t_cur); acb_init(t_nxt); acb_init(dir_seg); acb_init(step_vec);
    acb_set(t_cur, tau_start);
    acb_sub(dir_seg, tau_end, tau_start, P_pc);

    arb_t len_a, frac_a; arb_init(len_a); arb_init(frac_a);
    acb_abs(len_a, dir_seg, 64);
    double total_len = arf_get_d(arb_midref(len_a), ARF_RND_NEAR);
    if (total_len < 1e-14) {
        acb_clear(t_cur); acb_clear(t_nxt); acb_clear(dir_seg); acb_clear(step_vec);
        arb_clear(len_a); arb_clear(frac_a);
        return 0;
    }

    double *min_G_cache = (double *)malloc((size_t)(J_seed + 1) * sizeof(double));
    double s_pos = 0.0, rho_hint_frac = 0.25;
    slong seg_steps = 0;
    int seg_ok = 1;

    while (s_pos < total_len - 1e-13 * (1.0 + total_len) && seg_ok) {
        if (seg_steps >= 512) { seg_ok = 0; break; }
        double rem_len = total_len - s_pos;

        arf_t lb_re; arf_init(lb_re);
        arb_get_lbound_arf(lb_re, acb_realref(t_cur), 64);
        double t0_re = arf_get_d(lb_re, ARF_RND_DOWN);
        arf_clear(lb_re);
        if (t0_re <= 0.05) { seg_ok = 0; break; }

        double rho_max = 0.28 * t0_re;
        double rho = fmin(rho_max, rho_hint_frac * t0_re);
        if (rho > 1.05 * rem_len) rho = fmin(rho_max, 1.05 * rem_len);
        if (rho < 1e-9 * t0_re) { seg_ok = 0; break; }

        double min_re = t0_re - rho;
        slong j_top = J_init - (slong)floor(log2(min_re > 1.0 ? min_re : 1.0)) + 1;
        if (j_top > J_init) j_top = J_init;
        if (j_top < 0) j_top = 0;

        int certified = 0, center_valid = 0;
        slong center_J_act = -1;
        double step_ratio = 0.80;

        for (int b_try = 0; b_try < 28 && !certified; b_try++) {
            if (rho < 1e-8 * t0_re) break;
            double suggest_sc = 0.55;
            int rc = ac_certify_single_circle(
                &step_ratio, &suggest_sc, t_cur, t0_re, rho,
                hints_0, hints_z, hints_all,
                G0_up_c, Gz_up_c, G_all_c, &center_valid, &center_J_act, min_G_cache,
                cur_0, cur_z, tmp_G0, tmp_Gz, G0_up_s, Gz_up_s, G_all_s,
                D_up_0, D_up_z, D_lvl0_all, qX0, qXz, lam1_sq, lam1_sq_d, nv,
                j_top, J_seed, P_pc, L_bits, B_bits, evals_io, max_ratio_io, stats);
            if (rc == 0) { certified = 1; break; }
            rho *= (rc == -2) ? suggest_sc : 0.60;
            min_re = t0_re - rho;
            j_top = J_init - (slong)floor(log2(min_re > 1.0 ? min_re : 1.0)) + 1;
            if (j_top > J_init) j_top = J_init;
            if (j_top < 0) j_top = 0;
        }

        if (!certified) { seg_ok = 0; break; }

        double advance = (rem_len <= rho * (1.0 - 1e-9)) ? rem_len : (0.98 * rho);
        double s_nxt = s_pos + advance;
        if (s_nxt >= total_len - 1e-13 * (1.0 + total_len)) {
            s_nxt = total_len;
            acb_set(t_nxt, tau_end);
        } else {
            arb_set_d(frac_a, s_nxt / total_len);
            acb_mul_arb(step_vec, dir_seg, frac_a, P_pc);
            acb_add(t_nxt, tau_start, step_vec, P_pc);
        }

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
                    arb_set_d(frac_a, s_nxt / total_len);
                    acb_mul_arb(step_vec, dir_seg, frac_a, P_pc);
                    acb_add(t_nxt, tau_start, step_vec, P_pc);
                    acb_sub(diff_step, t_nxt, t_cur, P_pc);
                    acb_abs(dist_step, diff_step, P_pc);
                }
                if (!arb_le(dist_step, rho_chk)) {
                    acb_clear(diff_step); arb_clear(dist_step); arb_clear(rho_chk);
                    seg_ok = 0; break;
                }
            }
            acb_clear(diff_step); arb_clear(dist_step); arb_clear(rho_chk);
        }

        arf_init(lb_re);
        arb_get_lbound_arf(lb_re, acb_realref(t_nxt), 64);
        double tnxt_re = arf_get_d(lb_re, ARF_RND_DOWN);
        arf_clear(lb_re);

        if (ac_eval_point_all(
                NULL, NULL, NULL, NULL,
                next_h0, is_shifted ? next_hz : NULL, next_hall,
                cur_0, cur_z, tmp_G0, tmp_Gz,
                hints_0, hints_z, hints_all, t_nxt, tnxt_re,
                qX0, qXz, lam1_sq, nv, j_top, 0, J_seed, P_pc, L_bits, B_bits, stats) != 0) {
            seg_ok = 0; break;
        }
        if (evals_io) (*evals_io)++;

        _acb_vec_set(hints_0, next_h0, h_len);
        if (is_shifted) _acb_vec_set(hints_z, next_hz, h_len);
        _acb_vec_set(hints_all, next_hall, n_all);
        acb_set(t_cur, t_nxt);
        s_pos = s_nxt;
        seg_steps++;
        if (K_io) (*K_io)++;

        double ctrl = (step_ratio > 0.08) ? (0.80 / step_ratio) : 1.45;
        if (ctrl > 1.35) ctrl = 1.35;
        if (ctrl < 0.72) ctrl = 0.72;
        rho_hint_frac = fmin(0.28, (rho / t0_re) * ctrl);
    }

    free(min_G_cache);
    acb_clear(t_cur); acb_clear(t_nxt); acb_clear(dir_seg); acb_clear(step_vec);
    arb_clear(len_a); arb_clear(frac_a);
    return seg_ok ? 0 : -1;
}

static int ac_stage1_sign_lock_all(
    acb_ptr hints_0_out,
    acb_ptr hints_z_out,
    acb_ptr hints_all_out,
    const fmpq_mat_t X_k,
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
    const slong s = nv->s;
    const slong n_cosets = nv->n_cosets;
    const slong n_all = n_cosets * n_cosets;
    const int is_shifted = (hints_z_out != NULL && u_k != NULL);
    if (J_init < J_seed) J_init = J_seed;
    const slong h_len = (J_seed + 1) * n_cosets;

    fmpq *qX0 = _fmpq_vec_init(n_cosets);
    fmpq *qXz = is_shifted ? _fmpq_vec_init(n_cosets) : NULL;
    fmpq_t lin_t; fmpq_init(lin_t);
    for (slong a = 0; a < n_cosets; a++) {
        ac_exact_quad_doubled(qX0 + a, X_k, nv->v0_0_doubled, a, s);
        if (is_shifted) {
            ac_exact_quad_doubled(qXz + a, X_k, nv->v0_z_doubled, a, s);
            ac_exact_lin_doubled(lin_t, u_k, nv->v0_z_doubled, a, s);
            fmpq_add(qXz + a, qXz + a, lin_t);
        }
    }
    fmpq_clear(lin_t);

    fmpq_t lam1_sq; fmpq_init(lam1_sq);
    fmpq_mul_2exp(lam1_sq, nv->d0 + 1, 2);
    for (slong a = 2; a < n_cosets; a++) {
        fmpq_t c; fmpq_init(c); fmpq_mul_2exp(c, nv->d0 + a, 2);
        if (fmpq_cmp(c, lam1_sq) < 0) fmpq_set(lam1_sq, c);
        fmpq_clear(c);
    }
    arb_t l1_a; arb_init(l1_a); arb_set_fmpq(l1_a, lam1_sq, 64);
    double lam1_sq_d = arf_get_d(arb_midref(l1_a), ARF_RND_DOWN);
    arb_clear(l1_a);

    acb_ptr hints_0   = _acb_vec_init(h_len);
    acb_ptr hints_z   = is_shifted ? _acb_vec_init(h_len) : NULL;
    acb_ptr hints_all = _acb_vec_init(n_all);
    acb_ptr next_h0   = _acb_vec_init(h_len);
    acb_ptr next_hz   = is_shifted ? _acb_vec_init(h_len) : NULL;
    acb_ptr next_hall = _acb_vec_init(n_all);
    acb_ptr bak_h0    = _acb_vec_init(h_len);
    acb_ptr bak_hz    = is_shifted ? _acb_vec_init(h_len) : NULL;
    acb_ptr bak_hall  = _acb_vec_init(n_all);

    acb_ptr G0_up_c = _acb_vec_init(h_len);
    acb_ptr Gz_up_c = is_shifted ? _acb_vec_init(h_len) : NULL;
    acb_ptr G_all_c = _acb_vec_init(n_all);
    acb_ptr G0_up_s = _acb_vec_init(h_len);
    acb_ptr Gz_up_s = is_shifted ? _acb_vec_init(h_len) : NULL;
    acb_ptr G_all_s = _acb_vec_init(n_all);
    acb_ptr cur_0   = _acb_vec_init(n_cosets);
    acb_ptr cur_z   = is_shifted ? _acb_vec_init(n_cosets) : NULL;
    acb_ptr tmp_G0  = _acb_vec_init(n_cosets);
    acb_ptr tmp_Gz  = is_shifted ? _acb_vec_init(n_cosets) : NULL;
    arb_ptr D_up_0  = _arb_vec_init(h_len);
    arb_ptr D_up_z  = is_shifted ? _arb_vec_init(h_len) : NULL;
    arb_ptr D_lvl0  = _arb_vec_init(n_all);

    for (slong j = 0; j <= J_seed; j++) {
        ac_eval_leading_vec(hints_0 + j * n_cosets, qX0, n_cosets, j, 0, P_pc);
        if (is_shifted) ac_eval_leading_vec(hints_z + j * n_cosets, qXz, n_cosets, j, 1, P_pc);
    }
    ac_eval_leading_all_j0(hints_all, is_shifted ? qXz : qX0,
                           is_shifted ? nv->v0_z_doubled : nv->v0_0_doubled, s, is_shifted, P_pc);

    _acb_vec_set(bak_h0, hints_0, h_len);
    if (is_shifted) _acb_vec_set(bak_hz, hints_z, h_len);
    _acb_vec_set(bak_hall, hints_all, n_all);

    acb_t t_start, t_end, t_mid;
    acb_init(t_start); acb_init(t_end); acb_init(t_mid);
    acb_one(t_start);
    acb_mul_2exp_si(t_start, t_start, J_seed);
    acb_one(t_end);

    /* Certify initial seed tail < 1/8 at t_start strictly in pure Arb */
    {
        arb_t tail_seed, lim_seed;
        arb_init(tail_seed); arb_init(lim_seed);
        arb_set_si(lim_seed, 1); arb_mul_2exp_si(lim_seed, lim_seed, -3);
        for (int s_bump = 0; s_bump < 16; s_bump++) {
            theta_top_tail_bound_arb(tail_seed, s, 0, acb_realref(t_start), nv->gap_0, lam1_sq, 96);
            int seed_ok = arb_lt(tail_seed, lim_seed);
            if (seed_ok && is_shifted) {
                theta_top_tail_bound_arb(tail_seed, s, 0, acb_realref(t_start), nv->gap_z, lam1_sq, 96);
                seed_ok = arb_lt(tail_seed, lim_seed);
            }
            if (seed_ok) break;
            acb_mul_2exp_si(t_start, t_start, 1);
        }
        arb_clear(tail_seed); arb_clear(lim_seed);
    }

    double tau_0_d = arf_get_d(arb_midref(acb_realref(t_start)), ARF_RND_NEAR);
    if (tau_0_d < 1.0) tau_0_d = 1.0;

    slong K_steps = 0, evals = 0;
    double max_ratio = 0.0;

    int ok = (ac_walk_segment(
        hints_0, hints_z, hints_all, next_h0, next_hz, next_hall,
        G0_up_c, Gz_up_c, G_all_c, G0_up_s, Gz_up_s, G_all_s,
        cur_0, cur_z, tmp_G0, tmp_Gz, D_up_0, D_up_z, D_lvl0,
        t_start, t_end, qX0, qXz, lam1_sq, lam1_sq_d, nv,
        J_seed, J_init, P_pc, L_bits, B_bits, &K_steps, &evals, &max_ratio, stats) == 0);

    if (!ok) {
        theta_rng_t rng;
        theta_rng_seed(&rng, detour_seed ^ 0xA11C4A4512345678ULL);
        for (int dtry = 0; dtry < 3 && !ok; dtry++) {
            _acb_vec_set(hints_0, bak_h0, h_len);
            if (is_shifted) _acb_vec_set(hints_z, bak_hz, h_len);
            _acb_vec_set(hints_all, bak_hall, n_all);

            double mid_re = 0.5 * (tau_0_d + 1.0);
            if (mid_re > 4.0) mid_re = 2.0 + 2.0 * theta_rng_uniform01(&rng);
            double sgn = (dtry & 1) ? -1.0 : 1.0;
            double mid_im = sgn * (0.4 + 0.5 * theta_rng_uniform01(&rng)) * mid_re;
            acb_set_d_d(t_mid, mid_re, mid_im);

            if (ac_walk_segment(
                    hints_0, hints_z, hints_all, next_h0, next_hz, next_hall,
                    G0_up_c, Gz_up_c, G_all_c, G0_up_s, Gz_up_s, G_all_s,
                    cur_0, cur_z, tmp_G0, tmp_Gz, D_up_0, D_up_z, D_lvl0,
                    t_start, t_mid, qX0, qXz, lam1_sq, lam1_sq_d, nv,
                    J_seed, J_init, P_pc, L_bits, B_bits, &K_steps, &evals, &max_ratio, stats) == 0) {
                if (ac_walk_segment(
                        hints_0, hints_z, hints_all, next_h0, next_hz, next_hall,
                        G0_up_c, Gz_up_c, G_all_c, G0_up_s, Gz_up_s, G_all_s,
                        cur_0, cur_z, tmp_G0, tmp_Gz, D_up_0, D_up_z, D_lvl0,
                        t_mid, t_end, qX0, qXz, lam1_sq, lam1_sq_d, nv,
                        J_seed, J_init, P_pc, L_bits, B_bits, &K_steps, &evals, &max_ratio, stats) == 0) {
                    ok = 1;
                }
            }
        }
    }

    acb_clear(t_start); acb_clear(t_end); acb_clear(t_mid);

    if (ok) {
        _acb_vec_set(hints_0_out, hints_0, h_len);
        if (is_shifted) _acb_vec_set(hints_z_out, hints_z, h_len);
        _acb_vec_set(hints_all_out, hints_all, n_all);
    }

    if (cert != NULL) {
        size_t limbs = (size_t)((P_pc + 63) / 64);
        size_t acb_bytes = sizeof(acb_struct) + 2 * limbs * sizeof(mp_limb_t);
        size_t arb_bytes = sizeof(arb_struct) + limbs * sizeof(mp_limb_t);
        cert->inv3_certified = ok;
        cert->K_steps = K_steps;
        cert->J_seed = J_seed;
        cert->J_init = J_init;
        cert->P_sign = P_pc;
        cert->d_ord = 1;
        cert->N_fft = 1;
        cert->arc_evals = evals;
        cert->stage1_buf_bytes = (size_t)n_all * (2 * acb_bytes + arb_bytes)
                               + (size_t)h_len * arb_bytes;
        cert->max_bh_ratio = max_ratio;
        cert->max_step_ratio = max_ratio;
    }

    _acb_vec_clear(hints_0, h_len); _acb_vec_clear(next_h0, h_len); _acb_vec_clear(bak_h0, h_len);
    _acb_vec_clear(hints_all, n_all); _acb_vec_clear(next_hall, n_all); _acb_vec_clear(bak_hall, n_all);
    _acb_vec_clear(G0_up_c, h_len); _acb_vec_clear(G0_up_s, h_len);
    _acb_vec_clear(G_all_c, n_all); _acb_vec_clear(G_all_s, n_all);
    _acb_vec_clear(cur_0, n_cosets); _acb_vec_clear(tmp_G0, n_cosets);
    _arb_vec_clear(D_up_0, h_len); _arb_vec_clear(D_lvl0, n_all);
    if (is_shifted) {
        _acb_vec_clear(hints_z, h_len); _acb_vec_clear(next_hz, h_len); _acb_vec_clear(bak_hz, h_len);
        _acb_vec_clear(Gz_up_c, h_len); _acb_vec_clear(Gz_up_s, h_len);
        _acb_vec_clear(cur_z, n_cosets); _acb_vec_clear(tmp_Gz, n_cosets);
        _arb_vec_clear(D_up_z, h_len);
        _fmpq_vec_clear(qXz, n_cosets);
    }
    fmpq_clear(lam1_sq); _fmpq_vec_clear(qX0, n_cosets);
    return ok ? 0 : -1;
}

/* Stage 2 scalar pass for ALL 4^s characteristics:
 * Runs 2^s-coset backward doubling from J_hi down to j = 1, then ONE O(s * 4^s) level-0 FWHT
 * at P_hi bits with certified Invariant (iv) half-plane sign locking! */
static int ac_stage2_all_pass(
    acb_ptr g_all_out,       /* length 4^s */
    const fmpq_mat_t X_k,
    const fmpq *u_k,
    const theta_node_voronoi_t *nv,
    acb_srcptr hints_0,
    acb_srcptr hints_z,
    acb_srcptr hints_all,
    slong J_seed,
    slong J_hi,
    slong P_hi,
    slong L_bits,
    slong B_bits,
    theta_doubling_stats_t *stats)
{
    const slong s = nv->s;
    const slong n_cosets = nv->n_cosets;
    const slong n_all = n_cosets * n_cosets;
    const int is_shifted = (hints_z != NULL && u_k != NULL);
    if (J_hi < J_seed) J_hi = J_seed;

    fmpq *qX0 = _fmpq_vec_init(n_cosets);
    fmpq *qXz = is_shifted ? _fmpq_vec_init(n_cosets) : NULL;
    fmpq_t lin_t; fmpq_init(lin_t);
    for (slong a = 0; a < n_cosets; a++) {
        ac_exact_quad_doubled(qX0 + a, X_k, nv->v0_0_doubled, a, s);
        if (is_shifted) {
            ac_exact_quad_doubled(qXz + a, X_k, nv->v0_z_doubled, a, s);
            ac_exact_lin_doubled(lin_t, u_k, nv->v0_z_doubled, a, s);
            fmpq_add(qXz + a, qXz + a, lin_t);
        }
    }
    fmpq_clear(lin_t);

    fmpq_t lam1_sq; fmpq_init(lam1_sq);
    fmpq_mul_2exp(lam1_sq, nv->d0 + 1, 2);
    for (slong a = 2; a < n_cosets; a++) {
        fmpq_t c; fmpq_init(c); fmpq_mul_2exp(c, nv->d0 + a, 2);
        if (fmpq_cmp(c, lam1_sq) < 0) fmpq_set(lam1_sq, c);
        fmpq_clear(c);
    }

    acb_ptr cur_0 = _acb_vec_init(n_cosets);
    acb_ptr cur_z = is_shifted ? _acb_vec_init(n_cosets) : NULL;
    acb_ptr G0 = _acb_vec_init(n_cosets);
    acb_ptr Gz = is_shifted ? _acb_vec_init(n_cosets) : NULL;

    ac_eval_leading_vec(cur_0, qX0, n_cosets, J_hi, 0, P_hi);
    arb_t tail_top; arb_init(tail_top);
    theta_top_tail_bound(tail_top, s, J_hi, 1.0, nv->gap_0, lam1_sq, 128);
    for (slong a = 0; a < n_cosets; a++) acb_add_error_arb(cur_0 + a, tail_top);
    if (is_shifted) {
        ac_eval_leading_vec(cur_z, qXz, n_cosets, J_hi, 1, P_hi);
        theta_top_tail_bound(tail_top, s, J_hi, 1.0, nv->gap_z, lam1_sq, 128);
        for (slong a = 0; a < n_cosets; a++) acb_add_error_arb(cur_z + a, tail_top);
    }
    arb_clear(tail_top);

    acb_t tau_lvl, s_lead;
    acb_init(tau_lvl); acb_init(s_lead);
    int ok = 1;

    /* Backward scalar doubling from J_hi - 1 down to j = 1 (strictly 2^s cosets!) */
    for (slong j = J_hi - 1; j >= 1 && ok; j--) {
        acb_one(tau_lvl);
        acb_mul_2exp_si(tau_lvl, tau_lvl, j + 1);
        if (theta_doubling_step_scalar_gap(
                G0, cur_0, NULL, nv->d0, NULL, nv->d_max_0, nv->gap_0, nv->gap_0_per_coset,
                tau_lvl, s, P_hi, L_bits, B_bits, 1, stats) != 0) { ok = 0; break; }
        if (is_shifted) {
            if (theta_doubling_step_scalar_gap(
                    Gz, cur_0, cur_z, nv->d0, nv->dz, nv->d_max_z, nv->gap_z, nv->gap_z_per_coset,
                    tau_lvl, s, P_hi, L_bits, B_bits, 1, stats) != 0) { ok = 0; break; }
        }
        for (slong a = 0; a < n_cosets; a++) {
            if (j <= J_seed) {
                if (!ac_sqrt_lock(cur_0 + a, G0 + a, hints_0 + j * n_cosets + a, 1, P_hi)) { ok = 0; break; }
                if (is_shifted) {
                    if (!ac_sqrt_lock(cur_z + a, Gz + a, hints_z + j * n_cosets + a, 1, P_hi)) { ok = 0; break; }
                }
            } else {
                if (a == 0) acb_one(s_lead);
                else { ac_eval_exp_i_pi_pow2(s_lead, qX0 + a, j, 64); acb_mul_2exp_si(s_lead, s_lead, 1); }
                if (!ac_sqrt_lock(cur_0 + a, G0 + a, s_lead, 1, P_hi)) { ok = 0; break; }
                if (is_shifted) {
                    ac_eval_exp_i_pi_pow2(s_lead, qXz + a, j, 64);
                    if (!ac_sqrt_lock(cur_z + a, Gz + a, s_lead, 1, P_hi)) { ok = 0; break; }
                }
            }
        }
    }

    /* Final level j = 0: ONE O(s * 4^s) FWHT at P_hi bits + Invariant (iv) sign lock! */
    if (ok) {
        acb_ptr G_all = _acb_vec_init(n_all);
        acb_set_si(tau_lvl, 2);
        if (ac_level0_fwht_all(G_all, cur_0, is_shifted ? cur_z : NULL,
                               nv->d0, is_shifted ? nv->dz : NULL,
                               is_shifted ? nv->gap_z : nv->gap_0,
                               is_shifted ? nv->gap_z_per_coset : nv->gap_0_per_coset,
                               tau_lvl, s, P_hi) != 0) {
            ok = 0;
        }
        for (slong a = 0; a < n_cosets && ok; a++) {
            for (slong b = 0; b < n_cosets; b++) {
                slong idx = a * n_cosets + b;
                if (!is_shifted && ac_parity_and(a, b)) {
                    acb_zero(g_all_out + idx);
                    continue;
                }
                if (!ac_sqrt_lock(g_all_out + idx, G_all + idx, hints_all + idx, 1, P_hi)) {
                    ok = 0; break;
                }
            }
        }
        _acb_vec_clear(G_all, n_all);
    }

    acb_clear(tau_lvl); acb_clear(s_lead);
    _acb_vec_clear(cur_0, n_cosets); _acb_vec_clear(G0, n_cosets);
    if (is_shifted) { _acb_vec_clear(cur_z, n_cosets); _acb_vec_clear(Gz, n_cosets); _fmpq_vec_clear(qXz, n_cosets); }
    fmpq_clear(lam1_sq); _fmpq_vec_clear(qX0, n_cosets);
    return ok ? 0 : -1;
}

/* Finalize reduced-coordinate g_red_all[a_red * 2^s + b_red] -> original (a_orig, b_orig)
 * with exact LLL sign (-1)^{a_red^T r_b}, quasi-periodicity phase phi_qp * (-1)^{a_red^T k + m^T b_red},
 * damping exp(-pi * d_a), and strict certified Euclidean ball radius < 2^{-B} check! */
static int ac_finalize_all_output(
    theta_all_output_t *out,
    acb_srcptr g_red_all,
    const theta_stage0_t *st,
    const arb_t cheb_err_ub,
    slong P_hi,
    slong B_target)
{
    const slong s = st->s;
    const slong n_cosets = st->n_cosets;
    const slong out_prec = B_target + 32;
    const fmpq *d_base = st->has_shift ? st->dz : st->d0;

    acb_t phi_qp; acb_init(phi_qp);
    if (st->has_shift) ac_eval_exp_i_pi_pow2(phi_qp, st->phi_qp_exp, 0, P_hi);
    else acb_one(phi_qp);

    arb_t pi_val, d_arb, damp;
    arb_init(pi_val); arb_init(d_arb); arb_init(damp);
    arb_const_pi(pi_val, P_hi);

    /* Precompute damping exp(-pi * d_base[a_red]) once per a_red (shared across all 2^s b!) */
    arb_ptr damp_vec = _arb_vec_init(n_cosets);
    for (slong a_red = 0; a_red < n_cosets; a_red++) {
        arb_set_fmpq(d_arb, d_base + a_red, P_hi);
        arb_mul(damp, d_arb, pi_val, P_hi);
        arb_neg(damp, damp);
        arb_exp(damp_vec + a_red, damp, P_hi);
    }

    /* Precompute U^T b_orig = b_red + 2 * r_b for every b_orig in {0..2^s-1} */
    slong *b_orig_to_red = (slong *)malloc((size_t)n_cosets * sizeof(slong));
    uint64_t *rb_parity_mask = (uint64_t *)calloc((size_t)n_cosets, sizeof(uint64_t));
    fmpz_t v_i; fmpz_init(v_i);
    for (slong b_orig = 0; b_orig < n_cosets; b_orig++) {
        slong b_red = 0;
        uint64_t rb_mask = 0;
        for (slong i = 0; i < s; i++) {
            /* (U^T b_orig)_i = sum_j U_{j, i} * (b_orig)_j */
            fmpz_zero(v_i);
            for (slong j = 0; j < s; j++) {
                if ((b_orig >> j) & 1L)
                    fmpz_add(v_i, v_i, fmpz_mat_entry(st->U, j, i));
            }
            int bit0 = fmpz_tstbit(v_i, 0);
            if (bit0) b_red |= (WORD(1) << i);
            /* r_{b,i} = (v_i - bit0) / 2; its parity is bit 1 of (v_i - bit0) */
            if (bit0) fmpz_sub_ui(v_i, v_i, 1);
            fmpz_fdiv_q_2exp(v_i, v_i, 1);
            if (fmpz_is_odd(v_i)) rb_mask |= (1ULL << i);
        }
        b_orig_to_red[b_orig] = b_red;
        rb_parity_mask[b_orig] = rb_mask;
    }
    fmpz_clear(v_i);

    uint64_t k_qp_mask = 0, m_qp_mask = 0;
    if (st->has_shift) {
        for (slong i = 0; i < s; i++) {
            if (fmpz_is_odd(st->k_qp + i)) k_qp_mask |= (1ULL << i);
            if (fmpz_is_odd(st->m_qp + i)) m_qp_mask |= (1ULL << i);
        }
    }

    mag_t rad_re, rad_im, rad_tot, target_mag;
    mag_init(rad_re); mag_init(rad_im); mag_init(rad_tot); mag_init(target_mag);
    mag_set_ui_2exp_si(target_mag, 1, -B_target);

    double max_rad_g = 0.0, max_rad_tilde = 0.0;
    double max_log2_g = -1e300, max_log2_tilde = -1e300;
    int prec_ok = 1;
    acb_t g_val, t_val; acb_init(g_val); acb_init(t_val);

    for (slong a_orig = 0; a_orig < n_cosets; a_orig++) {
        slong a_red = (slong)st->orig_to_red[a_orig];
        int a_k_par = __builtin_popcountll((uint64_t)a_red & k_qp_mask) & 1;

        for (slong b_orig = 0; b_orig < n_cosets; b_orig++) {
            slong b_red = b_orig_to_red[b_orig];
            slong dst = a_orig * n_cosets + b_orig;
            slong src = a_red * n_cosets + b_red;

            if (!st->has_shift && ac_parity_and(a_orig, b_orig)) {
                acb_zero(out->g_all + dst);
                acb_zero(out->theta_tilde_all + dst);
                continue;
            }

            acb_set(g_val, g_red_all + src);
            if (cheb_err_ub != NULL && !arb_is_zero(cheb_err_ub))
                acb_add_error_arb(g_val, cheb_err_ub);

            acb_mul(g_val, g_val, phi_qp, P_hi);
            int rb_par = __builtin_popcountll((uint64_t)a_red & rb_parity_mask[b_orig]) & 1;
            int mb_par = __builtin_popcountll((uint64_t)b_red & m_qp_mask) & 1;
            if ((rb_par ^ a_k_par ^ mb_par) & 1)
                acb_neg(g_val, g_val);

            acb_mul_arb(t_val, g_val, damp_vec + a_red, P_hi);
            acb_set_round(out->g_all + dst, g_val, out_prec);
            acb_set_round(out->theta_tilde_all + dst, t_val, out_prec);

            mag_set(rad_re, arb_radref(acb_realref(out->g_all + dst)));
            mag_set(rad_im, arb_radref(acb_imagref(out->g_all + dst)));
            mag_hypot(rad_tot, rad_re, rad_im);
            double rg = mag_get_d(rad_tot);
            double l2g = mag_is_zero(rad_tot) ? -1e300 : mag_get_d_log2_approx(rad_tot);
            if (rg > max_rad_g) max_rad_g = rg;
            if (l2g > max_log2_g) max_log2_g = l2g;
            if (mag_cmp(rad_tot, target_mag) >= 0) prec_ok = 0;

            mag_set(rad_re, arb_radref(acb_realref(out->theta_tilde_all + dst)));
            mag_set(rad_im, arb_radref(acb_imagref(out->theta_tilde_all + dst)));
            mag_hypot(rad_tot, rad_re, rad_im);
            double rt = mag_get_d(rad_tot);
            double l2t = mag_is_zero(rad_tot) ? -1e300 : mag_get_d_log2_approx(rad_tot);
            if (rt > max_rad_tilde) max_rad_tilde = rt;
            if (l2t > max_log2_tilde) max_log2_tilde = l2t;
            if (mag_cmp(rad_tot, target_mag) >= 0) prec_ok = 0;
        }
    }

    out->diag.max_out_rad_g = max_rad_g;
    out->diag.max_out_rad_tilde = max_rad_tilde;
    out->diag.max_out_log2_rad_g = max_log2_g;
    out->diag.max_out_log2_rad_tilde = max_log2_tilde;

    acb_clear(g_val); acb_clear(t_val);
    mag_clear(rad_re); mag_clear(rad_im); mag_clear(rad_tot); mag_clear(target_mag);
    free(b_orig_to_red); free(rb_parity_mask);
    _arb_vec_clear(damp_vec, n_cosets);
    arb_clear(pi_val); arb_clear(d_arb); arb_clear(damp);
    acb_clear(phi_qp);
    return prec_ok ? 0 : -1;
}

static double ac_fmpq_to_double_down(const fmpq_t q)
{
    arb_t a; arf_t lb;
    arb_init(a); arf_init(lb);
    arb_set_fmpq(a, q, 64);
    arb_get_lbound_arf(lb, a, 64);
    double v = arf_get_d(lb, ARF_RND_DOWN);
    arb_clear(a); arf_clear(lb);
    return v;
}

static slong ac_input_bits(const theta_input_t *in)
{
    slong mx = 1;
    for (slong i = 0; i < in->s; i++) {
        for (slong j = 0; j < in->s; j++) {
            slong bx = fmpz_bits(fmpq_numref(fmpq_mat_entry(in->X, i, j))) + fmpz_bits(fmpq_denref(fmpq_mat_entry(in->X, i, j)));
            slong by = fmpz_bits(fmpq_numref(fmpq_mat_entry(in->Y, i, j))) + fmpz_bits(fmpq_denref(fmpq_mat_entry(in->Y, i, j)));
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

/* ============================================================================
 * Public Certified O~(4^s) All-Characteristics Solver
 * ============================================================================ */

int theta_solve_all_chars(
    theta_all_output_t *out,
    const theta_input_t *in,
    const theta_opts_t *opts_in)
{
    double t_all_start = ac_now_ms();
    theta_opts_t opts;
    if (opts_in != NULL) opts = *opts_in;
    else theta_opts_default(&opts);

#ifdef _OPENMP
    if (opts.num_threads > 0) omp_set_num_threads(opts.num_threads);
#endif

    const slong s = in->s;
    const slong n_cosets = WORD(1) << s;
    const slong n_all = n_cosets * n_cosets;
    const slong B = in->B;
    const int is_shifted = in->has_shift;
    const slong L_bits = ac_input_bits(in);

    memset(&out->diag, 0, sizeof(out->diag));

    /* Stage 0: LLL + quasi-periodicity + MV13 + W_unit (computed ONCE for all 4^s chars!) */
    double t0_start = ac_now_ms();
    theta_stage0_t st;
    theta_stage0_init(&st, s);
    if (theta_stage0_prepare(&st, in, 0) != 0) {
        theta_stage0_clear(&st);
        return -1;
    }
    double t0_ms = ac_now_ms() - t0_start;
    out->diag.time_stage0_ms = t0_ms;

    /* 1. Try Direct Tie-Free O~(4^s) Fast Path (M = 1) first! */
    {
        theta_node_voronoi_t nv;
        theta_node_voronoi_init(&nv, s);
        if (theta_node_voronoi_compute_ex(&nv, st.Y_red, is_shifted ? st.t_prime : NULL, opts.voronoi_backend) == 0) {
            double g0 = ac_fmpq_to_double_down(nv.gap_0);
            double gz = ac_fmpq_to_double_down(nv.gap_z);
            double gap_d = is_shifted ? fmin(g0, gz) : g0;

            if (gap_d > 1e-12) {
                double t1_start = ac_now_ms();
                slong J_seed = (slong)ceil(log2(fmax(2.0, 0.26 * (double)(s + 6) / gap_d)));
                if (J_seed < 1) J_seed = 1;
                slong P_sign = 72 + 4 * J_seed + 2 * s;
                if (P_sign < 104) P_sign = 104;

                theta_stage1_cert_t cert;
                memset(&cert, 0, sizeof(cert));
                theta_doubling_stats_t dbl_stats = {0, 0, 0};
                int s1_ok = 0;

                acb_ptr h0 = _acb_vec_init((J_seed + 1) * n_cosets);
                acb_ptr hz = is_shifted ? _acb_vec_init((J_seed + 1) * n_cosets) : NULL;
                acb_ptr hall = _acb_vec_init(n_all);

                for (int esc = 0; esc < 3; esc++) {
                    slong J_init = (slong)ceil(log2(fmax(2.0, 0.26 * (double)(P_sign + s + 24) / gap_d)));
                    if (J_init < J_seed) J_init = J_seed;
                    if (ac_stage1_sign_lock_all(
                            h0, hz, hall, st.X_red, is_shifted ? st.u_prime : NULL, &nv,
                            J_seed, J_init, P_sign, L_bits, B,
                            opts.seed + (uint64_t)esc * 0x9E3779B9ULL, &cert, &dbl_stats) == 0 &&
                        cert.inv3_certified) {
                        s1_ok = 1;
                        break;
                    }
                    P_sign = (P_sign * 3) / 2 + 16;
                }
                double t1_ms = ac_now_ms() - t1_start;

                if (s1_ok) {
                    double t2_start = ac_now_ms();
                    slong J_hi = (slong)ceil(log2(fmax(2.0, 0.23 * (double)(B + s + 32) / gap_d)));
                    if (J_hi < J_seed) J_hi = J_seed;
                    slong P_hi = B + 4 * J_hi + 2 * s + 64;
                    acb_ptr g_red_all = _acb_vec_init(n_all);
                    int s2_ok = 0;

                    for (int esc = 0; esc < 4; esc++) {
                        if (ac_stage2_all_pass(
                                g_red_all, st.X_red, is_shifted ? st.u_prime : NULL, &nv,
                                h0, hz, hall, J_seed, J_hi, P_hi, L_bits, B, &dbl_stats) == 0) {
                            if (ac_finalize_all_output(out, g_red_all, &st, NULL, P_hi, B) == 0) {
                                s2_ok = 1;
                                break;
                            }
                        }
                        P_hi += B / 2 + 128 + 4 * J_hi;
                    }
                    double t2_ms = ac_now_ms() - t2_start;
                    _acb_vec_clear(g_red_all, n_all);

                    if (s2_ok) {
                        out->diag.mode_used = THETA_MODE_STREAM_PC;
                        out->diag.trials = 1;
                        out->diag.M_nodes = 1;
                        out->diag.max_J_seed = J_seed;
                        out->diag.max_J_hi = J_hi;
                        out->diag.P_sign_used = P_sign;
                        out->diag.P_hi_used = P_hi;
                        out->diag.stage1_arc_evals = cert.arc_evals;
                        out->diag.stage1_buf_bytes = cert.stage1_buf_bytes;
                        out->diag.min_gap_0 = g0;
                        out->diag.min_gap_z = gz;
                        out->diag.max_bh_ratio = cert.max_bh_ratio;
                        out->diag.time_stage1_ms = t1_ms;
                        out->diag.time_stage2_ms = t2_ms;
                        out->diag.time_total_ms = ac_now_ms() - t_all_start;
                        out->diag.dbl_stats = dbl_stats;

                        _acb_vec_clear(h0, (J_seed + 1) * n_cosets);
                        if (hz) _acb_vec_clear(hz, (J_seed + 1) * n_cosets);
                        _acb_vec_clear(hall, n_all);
                        theta_node_voronoi_clear(&nv);
                        theta_stage0_clear(&st);
                        return 0;
                    }
                }

                _acb_vec_clear(h0, (J_seed + 1) * n_cosets);
                if (hz) _acb_vec_clear(hz, (J_seed + 1) * n_cosets);
                _acb_vec_clear(hall, n_all);
            }
        }
        theta_node_voronoi_clear(&nv);
    }

    /* 2. Full Perturbed Chebyshev All-4^s Las Vegas Loop (handles ties & odd-char killers!) */
    slong B_draw = 64 + 4 * s + (slong)ceil(log2((double)(B + 16)));
    slong P_hi = B + 12 * s + 192;

    theta_params_t pm;
    theta_params_init(&pm);
    theta_params_build(&pm, s, B, st.mu_sq, B_draw, P_hi);
    const slong M = pm.M;

    theta_rng_t rng;
    theta_rng_seed(&rng, opts.seed ^ 0xA11C000012345678ULL);

    int solved = 0;
    for (int trial = 1; trial <= opts.max_trials && !solved; trial++) {
        theta_perturb_t pt;
        theta_perturb_init(&pt, s, is_shifted);
        if (theta_perturb_draw_and_certify(&pt, &st, &rng, B_draw) != 0) {
            theta_perturb_clear(&pt);
            continue;
        }

        acb_ptr H_nodes = _acb_vec_init(M * n_all);
        int trial_ok = 1;
        slong max_J_seed = 0, max_J_hi = 0, max_P_sign = 0, tot_evals = 0;
        size_t max_s1_buf = 0;
        double min_gap_0 = 1e300, min_gap_z = 1e300, max_bh = 0.0;
        double t1_ms = 0.0, t2_ms = 0.0;
        theta_doubling_stats_t dbl_tot = {0, 0, 0};

        #pragma omp parallel for schedule(dynamic, 1)
        for (slong k = 0; k < M; k++) {
            int cur_ok;
            #pragma omp atomic read
            cur_ok = trial_ok;
            if (!cur_ok) continue;

            fmpq_mat_t X_k, Y_k;
            fmpq_mat_init(X_k, s, s); fmpq_mat_init(Y_k, s, s);
            fmpq *u_k = is_shifted ? _fmpq_vec_init(s) : NULL;
            fmpq *w_k = is_shifted ? _fmpq_vec_init(s) : NULL;
            fmpq *t_k = is_shifted ? _fmpq_vec_init(s) : NULL;

            if (theta_perturb_build_node(X_k, Y_k, u_k, w_k, t_k, &st, &pt, pm.zeta_nodes + k) != 0) {
                #pragma omp atomic write
                trial_ok = 0;
                goto node_done;
            }

            theta_node_voronoi_t nv;
            theta_node_voronoi_init(&nv, s);
            if (theta_node_voronoi_compute_ex(&nv, Y_k, t_k, opts.voronoi_backend) != 0) {
                #pragma omp atomic write
                trial_ok = 0;
                theta_node_voronoi_clear(&nv);
                goto node_done;
            }

            double g0 = ac_fmpq_to_double_down(nv.gap_0);
            double gz = ac_fmpq_to_double_down(nv.gap_z);
            double gap_d = is_shifted ? fmin(g0, gz) : g0;
            if (!(gap_d > 1e-18)) {
                #pragma omp atomic write
                trial_ok = 0;
                theta_node_voronoi_clear(&nv);
                goto node_done;
            }

            slong J_seed = (slong)ceil(log2(fmax(2.0, 0.26 * (double)(s + 6) / gap_d)));
            if (J_seed < 1) J_seed = 1;
            slong P_sign = 72 + 4 * J_seed + 2 * s;
            if (P_sign < 104) P_sign = 104;

            acb_ptr h0 = _acb_vec_init((J_seed + 1) * n_cosets);
            acb_ptr hz = is_shifted ? _acb_vec_init((J_seed + 1) * n_cosets) : NULL;
            acb_ptr hall = _acb_vec_init(n_all);
            theta_stage1_cert_t cert;
            memset(&cert, 0, sizeof(cert));
            theta_doubling_stats_t loc_stats = {0, 0, 0};

            double loc_t1_s = ac_now_ms();
            int s1_ok = 0;
            for (int esc = 0; esc < 3; esc++) {
                slong J_init = (slong)ceil(log2(fmax(2.0, 0.26 * (double)(P_sign + s + 24) / gap_d)));
                if (J_init < J_seed) J_init = J_seed;
                if (ac_stage1_sign_lock_all(
                        h0, hz, hall, X_k, u_k, &nv, J_seed, J_init, P_sign, L_bits, B,
                        opts.seed + (uint64_t)k * 0x9E3779B9ULL + (uint64_t)esc * 17ULL,
                        &cert, &loc_stats) == 0 && cert.inv3_certified) {
                    s1_ok = 1;
                    break;
                }
                P_sign = (P_sign * 3) / 2 + 16;
            }
            double loc_t1 = ac_now_ms() - loc_t1_s;

            if (!s1_ok) {
                #pragma omp atomic write
                trial_ok = 0;
                _acb_vec_clear(h0, (J_seed + 1) * n_cosets);
                if (hz) _acb_vec_clear(hz, (J_seed + 1) * n_cosets);
                _acb_vec_clear(hall, n_all);
                theta_node_voronoi_clear(&nv);
                goto node_done;
            }

            double loc_t2_s = ac_now_ms();
            slong J_hi = (slong)ceil(log2(fmax(2.0, 0.23 * (double)(B + pm.g_lam + s + 32) / gap_d)));
            if (J_hi < J_seed) J_hi = J_seed;
            slong loc_P_hi = P_hi + 4 * J_hi + pm.g_lam;

            acb_ptr g_node_all = _acb_vec_init(n_all);
            int rc2 = ac_stage2_all_pass(
                g_node_all, X_k, u_k, &nv, h0, hz, hall, J_seed, J_hi, loc_P_hi, L_bits, B, &loc_stats);

            if (rc2 == 0) {
                acb_ptr c_cent = _acb_vec_init(n_cosets);
                theta_stage2_centered_factor(c_cent, &st, &pt, pm.zeta_nodes + k, Y_k, t_k, &nv, loc_P_hi);
                for (slong a = 0; a < n_cosets; a++) {
                    for (slong b = 0; b < n_cosets; b++) {
                        slong idx = a * n_cosets + b;
                        acb_mul(H_nodes + k * n_all + idx, c_cent + a, g_node_all + idx, P_hi + pm.g_lam + 32);
                    }
                }
                _acb_vec_clear(c_cent, n_cosets);
            } else {
                #pragma omp atomic write
                trial_ok = 0;
            }
            double loc_t2 = ac_now_ms() - loc_t2_s;

            #pragma omp critical(ac_node_stats)
            {
                if (J_seed > max_J_seed) max_J_seed = J_seed;
                if (J_hi > max_J_hi) max_J_hi = J_hi;
                if (P_sign > max_P_sign) max_P_sign = P_sign;
                if (cert.stage1_buf_bytes > max_s1_buf) max_s1_buf = cert.stage1_buf_bytes;
                if (g0 < min_gap_0) min_gap_0 = g0;
                if (gz < min_gap_z) min_gap_z = gz;
                if (cert.max_bh_ratio > max_bh) max_bh = cert.max_bh_ratio;
                tot_evals += cert.arc_evals;
                t1_ms += loc_t1;
                t2_ms += loc_t2;
                dbl_tot.ldexp_calls += loc_stats.ldexp_calls;
                dbl_tot.fwht_calls += loc_stats.fwht_calls;
            }

            _acb_vec_clear(g_node_all, n_all);
            _acb_vec_clear(h0, (J_seed + 1) * n_cosets);
            if (hz) _acb_vec_clear(hz, (J_seed + 1) * n_cosets);
            _acb_vec_clear(hall, n_all);
            theta_node_voronoi_clear(&nv);

        node_done:
            fmpq_mat_clear(X_k); fmpq_mat_clear(Y_k);
            if (u_k) _fmpq_vec_clear(u_k, s);
            if (w_k) _fmpq_vec_clear(w_k, s);
            if (t_k) _fmpq_vec_clear(t_k, s);
        }

        if (trial_ok) {
            /* Exact-node barycentric interpolation at zeta = 0 for ALL 4^s characteristics */
            slong P_interp = P_hi + pm.g_lam + 64;
            if (pm.P_hi < P_interp)
                theta_params_build(&pm, s, B, st.mu_sq, B_draw, P_interp);

            acb_ptr g_interp_all = _acb_vec_init(n_all);
            acb_t tmp_c; acb_init(tmp_c);
            for (slong idx = 0; idx < n_all; idx++) {
                acb_zero(g_interp_all + idx);
                for (slong k = 0; k < M; k++) {
                    acb_mul_arb(tmp_c, H_nodes + k * n_all + idx, pm.bary_w0 + k, P_interp);
                    acb_add(g_interp_all + idx, g_interp_all + idx, tmp_c, P_interp);
                }
            }
            acb_clear(tmp_c);

            if (ac_finalize_all_output(out, g_interp_all, &st, pm.cheb_err_ub, P_interp, B) == 0) {
                solved = 1;
                out->diag.mode_used = THETA_MODE_STREAM_PC;
                out->diag.trials = trial;
                out->diag.M_nodes = M;
                out->diag.max_J_seed = max_J_seed;
                out->diag.max_J_hi = max_J_hi;
                out->diag.P_sign_used = max_P_sign;
                out->diag.P_hi_used = P_interp;
                out->diag.stage1_arc_evals = tot_evals;
                out->diag.stage1_buf_bytes = max_s1_buf;
                out->diag.min_gap_0 = min_gap_0;
                out->diag.min_gap_z = min_gap_z;
                out->diag.max_bh_ratio = max_bh;
                out->diag.time_stage1_ms = t1_ms;
                out->diag.time_stage2_ms = t2_ms;
                out->diag.time_total_ms = ac_now_ms() - t_all_start;
                out->diag.dbl_stats = dbl_tot;
            }
            _acb_vec_clear(g_interp_all, n_all);
        }

        _acb_vec_clear(H_nodes, M * n_all);
        theta_perturb_clear(&pt);
    }

    theta_params_clear(&pm);
    theta_stage0_clear(&st);
    return solved ? 0 : -1;
}
