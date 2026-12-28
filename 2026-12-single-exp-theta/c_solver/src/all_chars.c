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
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (s < 1 || s > THETA_MAX_ALL_CHARS_RANK) return;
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
                int z0 = acb_is_zero(v + j);
                int z1 = acb_is_zero(v + j + h);
                if (z0 && z1) continue;
                if (z1) {
                    acb_set(v + j + h, v + j);
                    continue;
                }
                if (z0) {
                    acb_set(v + j, v + j + h);
                    acb_neg(v + j + h, v + j + h);
                    continue;
                }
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
    if (!acb_is_finite(G) || !acb_is_finite(hint) ||
        acb_contains_zero(G) || acb_contains_zero(hint))
        return 0;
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
    fmpz *ez = is_shifted ? _fmpz_vec_init(n_cosets) : NULL;
    acb_ptr uz = is_shifted ? _acb_vec_init(n_cosets) : NULL;
    acb_ptr inv_mz = is_shifted ? _acb_vec_init(n_cosets) : NULL;
    mag_ptr mag_uz = is_shifted ? (mag_ptr)malloc((size_t)n_cosets * sizeof(mag_struct)) : NULL;
    if (!mag_u0 || (is_shifted && !mag_uz)) {
        free(mag_u0); free(mag_uz);
        _fmpz_vec_clear(e0, n_cosets); _acb_vec_clear(u0, n_cosets); _acb_vec_clear(inv_m0, n_cosets);
        if (ez) _fmpz_vec_clear(ez, n_cosets);
        if (uz) _acb_vec_clear(uz, n_cosets);
        if (inv_mz) _acb_vec_clear(inv_mz, n_cosets);
        arb_clear(pi_val); arb_clear(ln2_val); arb_clear(pi_over_ln2);
        return -1;
    }
    for (slong c = 0; c < n_cosets; c++) mag_init(mag_u0 + c);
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
    if (gap_per_coset != NULL && arb_is_positive(acb_realref(tau_0))) {
        arb_t pi_e, ln2_e, eps_a;
        arf_t lb_t, ub_e;
        arb_init(pi_e); arb_init(ln2_e); arb_init(eps_a);
        arf_init(lb_t); arf_init(ub_e);
        arb_const_pi(pi_e, 64);
        arb_const_log2(ln2_e, 64);
        arb_mul_si(eps_a, ln2_e, shift_bits + 2, 64);
        arb_div(eps_a, eps_a, pi_e, 64);
        arb_div(eps_a, eps_a, acb_realref(tau_0), 64);
        arb_get_ubound_arf(ub_e, eps_a, 64);
        double eps_cand = arf_get_d(ub_e, ARF_RND_UP) * 1.004;
        arb_clear(pi_e); arb_clear(ln2_e); arb_clear(eps_a);
        arf_clear(ub_e);
        if (isfinite(eps_cand) && eps_cand > 0.0) {
            gap_lb = (double *)malloc((size_t)n_cosets * sizeof(double));
        }
        if (gap_lb != NULL) {
            eps_0 = eps_cand;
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

/* ============================================================================
 * Precomputed Stage-1 Context, Bottom-Up acb_sqr Workspace & Persistent Pool
 *
 * Brings all_chars Stage 1 to full parity with stage1_stream_pc.c:
 *  - Precomputes pi, ln2, d_a, leading vectors, pure-Arb per-coset constant-disk
 *    thresholds S_thresh_0/z[a], and sorted d_a / gap_lb metadata ONCE per node.
 *  - Builds ONE bottom-up acb_sqr exponential table per circle point (level 0 =
 *    2 * tau_pt reused directly in Level-0 FWHT; levels 1..j_top-1 via acb_sqr
 *    + 2^k renorm with 1-cycle slong exponent shadow).
 *  - 4-tier sub-2^{2s} doubling for upper levels l = j_top-1..1 (1-band FWHT,
 *    Parallelogram-Gap O(2^s) collapse, sorted-d_a tropical-slack sparse, and
 *    symmetric-folded 1-cycle slong ldexp).
 *  - Table-backed, active-row-masked, fused-streaming Level-0 FWHT with per-coset
 *    Parallelogram-Gap O(1) collapse and nnz <= 2 zero-FWHT fast paths!
 * ============================================================================ */

typedef struct {
    double d_approx;
    slong idx;
} ac_d_sort_key_t;

static int ac_cmp_d_sort_key(const void *a, const void *b)
{
    const ac_d_sort_key_t *ka = (const ac_d_sort_key_t *)a;
    const ac_d_sort_key_t *kb = (const ac_d_sort_key_t *)b;
    if (ka->d_approx < kb->d_approx) return -1;
    if (ka->d_approx > kb->d_approx) return 1;
    return (ka->idx < kb->idx) ? -1 : ((ka->idx > kb->idx) ? 1 : 0);
}

static slong ac_lower_bound_d0(const double *d0_lb, const slong *ord0, slong n, double thresh)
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
    acb_ptr lead_0;      /* J_cap * n_cosets */
    acb_ptr lead_z;      /* J_cap * n_cosets, or NULL */
    arb_ptr S_thresh_0;  /* pure-Arb certified: tail(s, 0, S, gap_0[a], lam1_sq) < 1/8 */
    arb_ptr S_thresh_z;  /* pure-Arb certified: tail(s, 0, S, gap_z[a], lam1_sq) < 1/8 */
    arb_t S_thresh_max;
    arb_t S_top_thresh;  /* pure-Arb certified: tail(s, 0, S, gap, lam1_sq) < 2^{-top_bits} */

    int sparse_bounds_ok;
    slong stage1_eff_bits;
    double d_max_ub;
    double min_gap0_lb;
    double max_gap0_lb;
    double min_gapz_lb;
    double max_gapz_lb;
    double *gap0_lb;     /* length n_cosets (always populated for Level-0 collapse) */
    double *gapz_lb;     /* length n_cosets, or NULL */
    double *d0_lb;       /* populated iff n_cosets >= 64 */
    double *d0_lb_ord;
    double *d0_ub;
    double *dz_lb;
    double *dz_ub;
    slong *ord0;
    slong *rank0;
} ac_fast_ctx_t;

typedef struct {
    slong n_cosets;
    slong J_cap;
    int is_shifted;
    arb_t tau0_re;       /* Re(2 * tau_pt) */
    fmpz *e0_lvl;        /* J_cap * n_cosets */
    fmpz *ez_lvl;        /* J_cap * n_cosets, or NULL */
    slong *e0_si_lvl;    /* J_cap * n_cosets */
    slong *ez_si_lvl;    /* J_cap * n_cosets, or NULL */
    uint8_t *e0_is_si;   /* J_cap */
    uint8_t *ez_is_si;   /* J_cap, or NULL */
    acb_ptr m0_lvl;      /* J_cap * n_cosets */
    acb_ptr inv_m0_lvl;  /* J_cap * n_cosets */
    acb_ptr mz_lvl;      /* J_cap * n_cosets, or NULL */
    acb_ptr inv_mz_lvl;  /* J_cap * n_cosets, or NULL */
    acb_ptr u0;          /* n_cosets */
    acb_ptr uz;          /* n_cosets, or NULL */
    mag_ptr mag_u0;      /* n_cosets */
    mag_ptr mag_uz;      /* n_cosets, or NULL */
    acb_ptr row;         /* n_cosets: reusable Level-0 FWHT row scratch */
    slong *nz_idx;       /* n_cosets: surviving c indices in Level-0 row */

    /* Sub-2^{2s} scratch for upper levels (populated iff n_cosets >= 64) */
    acb_ptr fwht_f0;
    acb_ptr fwht_fz;
    mag_ptr mag_g0;
    mag_ptr mag_gz;
    mag_ptr suf_mag_g0;
} ac_point_ws_t;

typedef struct {
    slong max_thr;
    slong n_cosets;
    slong n_all;
    slong h_len;
    int is_shifted;
    ac_point_ws_t *ws;
    acb_ptr *cur0;
    acb_ptr *curz;
    acb_ptr *tmp0;
    acb_ptr *tmpz;
    mag_ptr *D_up_0;
    mag_ptr *D_up_z;
    mag_ptr *D_lvl0;
} ac_omp_pool_t;

static void ac_arb_set_mag(arb_t out, const mag_t m)
{
    arf_set_mag(arb_midref(out), m);
    mag_zero(arb_radref(out));
}

static double ac_mag_to_d_down(const mag_t m)
{
    if (mag_is_zero(m)) return 0.0;
    if (mag_is_inf(m)) return 1e300;
    arf_t a; arf_init(a);
    arf_set_mag(a, m);
    double v = arf_get_d(a, ARF_RND_DOWN);
    arf_clear(a);
    return v;
}

static mag_ptr ac_mag_vec_init(slong n)
{
    mag_ptr v = (mag_ptr)flint_malloc((size_t)n * sizeof(mag_struct));
    for (slong i = 0; i < n; i++) mag_init(v + i);
    return v;
}

static void ac_mag_vec_clear(mag_ptr v, slong n)
{
    if (!v) return;
    for (slong i = 0; i < n; i++) mag_clear(v + i);
    flint_free(v);
}

static void ac_compute_tail_thresh_arb(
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
    int certified = 0;
    for (int k = 0; k < 64; k++) {
        theta_top_tail_bound_arb(tc, s, 0, hi, gap_a, lam1_sq, 64);
        if (arb_lt(tc, lim)) { certified = 1; break; }
        arb_set(lo, hi);
        arb_mul_2exp_si(hi, hi, 1);
    }
    if (!certified) {
        arb_pos_inf(S_out);
        arb_clear(lo); arb_clear(hi); arb_clear(mid); arb_clear(tc); arb_clear(lim);
        return;
    }
    for (int b = 0; b < 10; b++) {
        arb_add(mid, lo, hi, 64);
        arb_mul_2exp_si(mid, mid, -1);
        arf_t ub_m; arf_init(ub_m);
        arb_get_ubound_arf(ub_m, mid, 64);
        arb_set_arf(mid, ub_m);
        arf_clear(ub_m);
        if (!arb_is_positive(mid)) break;
        theta_top_tail_bound_arb(tc, s, 0, mid, gap_a, lam1_sq, 64);
        if (arb_lt(tc, lim)) arb_set(hi, mid);
        else arb_set(lo, mid);
    }
    arb_set(S_out, hi);
    arb_clear(lo); arb_clear(hi); arb_clear(mid); arb_clear(tc); arb_clear(lim);
}

static void ac_fast_ctx_init(
    ac_fast_ctx_t *ctx,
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
    slong max_tau_bits = (tau_max_d > 1.0 && isfinite(tau_max_d))
                         ? ((slong)ceil(log2(2.0 * tau_max_d + 4.0)) + 2) : 4;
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
        ac_eval_leading_vec(ctx->lead_0 + j * n_cosets, qX0, n_cosets, j, 0, P_pc);
        if (is_shifted)
            ac_eval_leading_vec(ctx->lead_z + j * n_cosets, qXz, n_cosets, j, 1, P_pc);
    }

    ctx->gap0_lb = (double *)malloc((size_t)n_cosets * sizeof(double));
    ctx->gapz_lb = is_shifted ? (double *)malloc((size_t)n_cosets * sizeof(double)) : NULL;
    double min_g0 = 1e300, max_g0 = 0.0, min_gz = 1e300, max_gz = 0.0;
    arb_t g_tmp; arf_t lb_a, ub_a;
    arb_init(g_tmp); arf_init(lb_a); arf_init(ub_a);

    for (slong a = 0; a < n_cosets; a++) {
        arb_set_fmpq(ctx->d0_arb + a, nv->d0 + a, ctx->pre_prec);
        ac_compute_tail_thresh_arb(ctx->S_thresh_0 + a, nv->s, nv->gap_0_per_coset + a, lam1_sq, 3);
        arb_max(ctx->S_thresh_max, ctx->S_thresh_max, ctx->S_thresh_0 + a, 64);

        arb_set_fmpq(g_tmp, nv->gap_0_per_coset + a, 64);
        arb_get_lbound_arf(lb_a, g_tmp, 64);
        ctx->gap0_lb[a] = arf_get_d(lb_a, ARF_RND_DOWN);
        if (ctx->gap0_lb[a] < min_g0) min_g0 = ctx->gap0_lb[a];
        if (ctx->gap0_lb[a] > max_g0) max_g0 = ctx->gap0_lb[a];

        if (is_shifted) {
            arb_set_fmpq(ctx->dz_arb + a, nv->dz + a, ctx->pre_prec);
            ac_compute_tail_thresh_arb(ctx->S_thresh_z + a, nv->s, nv->gap_z_per_coset + a, lam1_sq, 3);
            arb_max(ctx->S_thresh_max, ctx->S_thresh_max, ctx->S_thresh_z + a, 64);

            arb_set_fmpq(g_tmp, nv->gap_z_per_coset + a, 64);
            arb_get_lbound_arf(lb_a, g_tmp, 64);
            ctx->gapz_lb[a] = arf_get_d(lb_a, ARF_RND_DOWN);
            if (ctx->gapz_lb[a] < min_gz) min_gz = ctx->gapz_lb[a];
            if (ctx->gapz_lb[a] > max_gz) max_gz = ctx->gapz_lb[a];
        }
    }

    ctx->min_gap0_lb = min_g0;
    ctx->max_gap0_lb = max_g0;
    ctx->min_gapz_lb = is_shifted ? min_gz : 0.0;
    ctx->max_gapz_lb = is_shifted ? max_gz : 0.0;
    ctx->sparse_bounds_ok = 0;
    ctx->stage1_eff_bits = (P_pc <= 64) ? 28 : P_pc;
    ctx->d_max_ub = 0.0;
    ctx->d0_lb = NULL; ctx->d0_lb_ord = NULL; ctx->d0_ub = NULL;
    ctx->dz_lb = NULL; ctx->dz_ub = NULL;
    ctx->ord0 = NULL;  ctx->rank0 = NULL;

    if (n_cosets >= 64) {
        ctx->d0_lb     = (double *)malloc((size_t)n_cosets * sizeof(double));
        ctx->d0_lb_ord = (double *)malloc((size_t)n_cosets * sizeof(double));
        ctx->d0_ub     = (double *)malloc((size_t)n_cosets * sizeof(double));
        ctx->ord0      = (slong *)malloc((size_t)n_cosets * sizeof(slong));
        ctx->rank0     = (slong *)malloc((size_t)n_cosets * sizeof(slong));
        if (is_shifted) {
            ctx->dz_lb = (double *)malloc((size_t)n_cosets * sizeof(double));
            ctx->dz_ub = (double *)malloc((size_t)n_cosets * sizeof(double));
        }
        ac_d_sort_key_t *keys = (ac_d_sort_key_t *)malloc((size_t)n_cosets * sizeof(ac_d_sort_key_t));
        double d_max_ub = 0.0;
        for (slong c = 0; c < n_cosets; c++) {
            arb_set_fmpq(g_tmp, nv->d0 + c, 64);
            arb_get_lbound_arf(lb_a, g_tmp, 64);
            arb_get_ubound_arf(ub_a, g_tmp, 64);
            ctx->d0_lb[c] = arf_get_d(lb_a, ARF_RND_DOWN);
            ctx->d0_ub[c] = arf_get_d(ub_a, ARF_RND_UP);
            if (ctx->d0_ub[c] > d_max_ub) d_max_ub = ctx->d0_ub[c];
            keys[c].d_approx = ctx->d0_lb[c];
            keys[c].idx = c;
            if (is_shifted) {
                arb_set_fmpq(g_tmp, nv->dz + c, 64);
                arb_get_lbound_arf(lb_a, g_tmp, 64);
                arb_get_ubound_arf(ub_a, g_tmp, 64);
                ctx->dz_lb[c] = arf_get_d(lb_a, ARF_RND_DOWN);
                ctx->dz_ub[c] = arf_get_d(ub_a, ARF_RND_UP);
                if (ctx->dz_ub[c] > d_max_ub) d_max_ub = ctx->dz_ub[c];
            }
        }
        ctx->d_max_ub = d_max_ub;
        ctx->sparse_bounds_ok = (d_max_ub > 0.0 && d_max_ub < 1e12 && isfinite(d_max_ub));
        if (P_pc <= 64 && ctx->sparse_bounds_ok && d_max_ub <= 2.5)
            ctx->stage1_eff_bits = 52;
        qsort(keys, (size_t)n_cosets, sizeof(ac_d_sort_key_t), ac_cmp_d_sort_key);
        for (slong i = 0; i < n_cosets; i++) {
            ctx->ord0[i] = keys[i].idx;
            ctx->rank0[keys[i].idx] = i;
            ctx->d0_lb_ord[i] = ctx->d0_lb[keys[i].idx];
        }
        free(keys);
    }
    arb_clear(g_tmp); arf_clear(lb_a); arf_clear(ub_a);

    slong top_bits = (P_pc <= 64) ? (ctx->stage1_eff_bits + 8) : (P_pc - 16);
    if (top_bits < 32) top_bits = 32;
    if (top_bits > 80) top_bits = 80;
    ac_compute_tail_thresh_arb(ctx->S_top_thresh, nv->s, nv->gap_0, lam1_sq, top_bits);
    if (is_shifted) {
        arb_t stz; arb_init(stz);
        ac_compute_tail_thresh_arb(stz, nv->s, nv->gap_z, lam1_sq, top_bits);
        arb_max(ctx->S_top_thresh, ctx->S_top_thresh, stz, 64);
        arb_clear(stz);
    }
}

static void ac_fast_ctx_clear(ac_fast_ctx_t *ctx)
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
    if (ctx->gap0_lb)   free(ctx->gap0_lb);
    if (ctx->gapz_lb)   free(ctx->gapz_lb);
    if (ctx->d0_lb)     free(ctx->d0_lb);
    if (ctx->d0_lb_ord) free(ctx->d0_lb_ord);
    if (ctx->d0_ub)     free(ctx->d0_ub);
    if (ctx->dz_lb)     free(ctx->dz_lb);
    if (ctx->dz_ub)     free(ctx->dz_ub);
    if (ctx->ord0)      free(ctx->ord0);
    if (ctx->rank0)     free(ctx->rank0);
}

static void ac_point_ws_init(ac_point_ws_t *ws, slong n_cosets, slong J_cap, int is_shifted)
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
    ws->row = _acb_vec_init(n_cosets);
    ws->nz_idx = (slong *)malloc((size_t)n_cosets * sizeof(slong));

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
        ws->ez_lvl = NULL; ws->ez_si_lvl = NULL; ws->ez_is_si = NULL;
        ws->mz_lvl = NULL; ws->inv_mz_lvl = NULL; ws->uz = NULL; ws->mag_uz = NULL;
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
        ws->fwht_f0 = NULL; ws->fwht_fz = NULL;
        ws->mag_g0 = NULL; ws->mag_gz = NULL; ws->suf_mag_g0 = NULL;
    }
}

static void ac_point_ws_clear(ac_point_ws_t *ws)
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
    _acb_vec_clear(ws->row, ws->n_cosets);
    free(ws->nz_idx);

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

static void ac_omp_pool_init(ac_omp_pool_t *pool, slong max_thr, slong n_cosets, slong J_cap, slong h_len, int is_shifted)
{
    pool->max_thr = max_thr;
    pool->n_cosets = n_cosets;
    pool->n_all = n_cosets * n_cosets;
    pool->h_len = h_len;
    pool->is_shifted = is_shifted;
    if (max_thr <= 0) {
        pool->ws = NULL; pool->cur0 = pool->curz = pool->tmp0 = pool->tmpz = NULL;
        pool->D_up_0 = pool->D_up_z = pool->D_lvl0 = NULL;
        return;
    }
    pool->ws     = (ac_point_ws_t *)malloc((size_t)max_thr * sizeof(ac_point_ws_t));
    pool->cur0   = (acb_ptr *)malloc((size_t)max_thr * sizeof(acb_ptr));
    pool->curz   = is_shifted ? (acb_ptr *)malloc((size_t)max_thr * sizeof(acb_ptr)) : NULL;
    pool->tmp0   = (acb_ptr *)malloc((size_t)max_thr * sizeof(acb_ptr));
    pool->tmpz   = is_shifted ? (acb_ptr *)malloc((size_t)max_thr * sizeof(acb_ptr)) : NULL;
    pool->D_up_0 = (mag_ptr *)malloc((size_t)max_thr * sizeof(mag_ptr));
    pool->D_up_z = is_shifted ? (mag_ptr *)malloc((size_t)max_thr * sizeof(mag_ptr)) : NULL;
    pool->D_lvl0 = (mag_ptr *)malloc((size_t)max_thr * sizeof(mag_ptr));
    for (slong t = 0; t < max_thr; t++) {
        ac_point_ws_init(pool->ws + t, n_cosets, J_cap, is_shifted);
        pool->cur0[t]   = _acb_vec_init(n_cosets);
        pool->tmp0[t]   = _acb_vec_init(n_cosets);
        pool->D_up_0[t] = ac_mag_vec_init(h_len);
        pool->D_lvl0[t] = ac_mag_vec_init(pool->n_all);
        if (is_shifted) {
            pool->curz[t]   = _acb_vec_init(n_cosets);
            pool->tmpz[t]   = _acb_vec_init(n_cosets);
            pool->D_up_z[t] = ac_mag_vec_init(h_len);
        }
    }
}

static void ac_omp_pool_clear(ac_omp_pool_t *pool)
{
    if (pool->max_thr <= 0 || !pool->ws) return;
    for (slong t = 0; t < pool->max_thr; t++) {
        ac_point_ws_clear(pool->ws + t);
        _acb_vec_clear(pool->cur0[t], pool->n_cosets);
        _acb_vec_clear(pool->tmp0[t], pool->n_cosets);
        ac_mag_vec_clear(pool->D_up_0[t], pool->h_len);
        ac_mag_vec_clear(pool->D_lvl0[t], pool->n_all);
        if (pool->is_shifted) {
            _acb_vec_clear(pool->curz[t], pool->n_cosets);
            _acb_vec_clear(pool->tmpz[t], pool->n_cosets);
            ac_mag_vec_clear(pool->D_up_z[t], pool->h_len);
        }
    }
    free(pool->ws);
    free(pool->cur0); free(pool->tmp0); free(pool->D_up_0); free(pool->D_lvl0);
    if (pool->is_shifted) {
        free(pool->curz); free(pool->tmpz); free(pool->D_up_z);
    }
}

static void ac_factor_and_square_vec(
    fmpz *e_lvl,
    slong *e_si_lvl,
    uint8_t *e_is_si,
    acb_ptr m_lvl,
    acb_ptr inv_m_lvl,
    const fmpq *d_q,
    arb_srcptr d_arb,
    const acb_t tau_0,
    const ac_fast_ctx_t *ctx,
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
    mag_t mg; mag_init(mg);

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

static void ac_ws_prepare_point(
    ac_point_ws_t *ws,
    const ac_fast_ctx_t *ctx,
    const theta_node_voronoi_t *nv,
    const acb_t tau_pt,
    slong j_top)
{
    if (j_top <= 0) return;
    acb_t tau_0; acb_init(tau_0);
    acb_mul_2exp_si(tau_0, tau_pt, 1); /* level l=0 uses 2 * tau_pt */
    arb_set(ws->tau0_re, acb_realref(tau_0));
    ac_factor_and_square_vec(ws->e0_lvl, ws->e0_si_lvl, ws->e0_is_si,
                             ws->m0_lvl, ws->inv_m0_lvl, nv->d0, ctx->d0_arb, tau_0, ctx, j_top);
    if (ctx->is_shifted)
        ac_factor_and_square_vec(ws->ez_lvl, ws->ez_si_lvl, ws->ez_is_si,
                                 ws->mz_lvl, ws->inv_mz_lvl, nv->dz, ctx->dz_arb, tau_0, ctx, j_top);
    acb_clear(tau_0);
}

/* Zero-allocation certified upper-level doubling step at level l >= 1 using pre-squared ws. */
static int ac_doubling_step_from_ws(
    acb_ptr G_out,
    acb_srcptr g0_in,
    acb_srcptr gz_in,
    const ac_fast_ctx_t *ctx,
    ac_point_ws_t *ws,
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

    if (n_cosets >= 64) {
        /* Tier 1: Certified 1-Band Exact FWHT in O(s * 2^s) */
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

            if (P_fwht <= 2 * P_pc + 64) {
                double p_rat = (double)P_fwht / (double)P_pc;
                double fwht_cost = (is_shifted ? 3.0 : 2.0) * (double)ctx->s * (double)n_cosets * p_rat * sqrt(p_rat);
                double dense_cost = (is_shifted ? 1.0 : 0.5) * (double)n_cosets * (double)n_cosets;
                if (fwht_cost < 0.75 * dense_cost) {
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
                    slong target_bits = (P_pc <= 64) ? 36 : (P_pc - 24);
                    mag_set_ui_2exp_si(lim_rad, 1, -target_bits);

                    int ball_sharp = (mag_cmp(test_rad, lim_rad) <= 0);
                    mag_clear(mx_rad_f0); mag_clear(mx_rad_fz);
                    mag_clear(l1_f0); mag_clear(l1_fz);
                    mag_clear(r_re); mag_clear(r_im); mag_clear(mag_f);
                    mag_clear(test_rad); mag_clear(lim_rad);

                    if (ball_sharp) {
                        ac_fwht_inplace(f0, n_cosets, P_fwht);
                        acb_ptr conv;
                        if (is_shifted) {
                            ac_fwht_inplace(fz, n_cosets, P_fwht);
                            for (slong i = 0; i < n_cosets; i++) acb_mul(fz + i, fz + i, f0 + i, P_fwht);
                            ac_fwht_inplace(fz, n_cosets, P_fwht);
                            conv = fz;
                        } else {
                            for (slong i = 0; i < n_cosets; i++) acb_sqr(f0 + i, f0 + i, P_fwht);
                            ac_fwht_inplace(f0, n_cosets, P_fwht);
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

        /* Tier 0 + Tier 2: Parallelogram-Gap O(1) Collapse + Sorted-d_a Tropical-Slack Sparse */
        if (ctx->sparse_bounds_ok && arb_is_positive(ws->tau0_re)) {
            const slong shift_bits = (P_pc <= 64) ? (eff_bits + ctx->s + 6) : (P_pc + ctx->s + 20);
            double eps_q = 0.0;
            int eps_cert_ok = 1;
            {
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

            if (eps_cert_ok && 0.5 * min_gap_lb > eps_q) {
                mag_t cs_gap_tail, m_sq, m_cs_sum, mg_c, max_mgz;
                mag_init(cs_gap_tail); mag_init(m_sq); mag_init(m_cs_sum);
                mag_init(mg_c); mag_init(max_mgz);
                mag_zero(m_cs_sum); mag_zero(max_mgz);
                if (is_shifted) {
                    for (slong c = 0; c < n_cosets; c++) {
                        acb_get_mag(mg_c, gz_in + c);
                        mag_max(max_mgz, max_mgz, mg_c);
                        if (c >= 1) { acb_get_mag(mg_c, g0_in + c); mag_add(m_cs_sum, m_cs_sum, mg_c); }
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
                        else { acb_mul(G_out + a, g0_in + 0, g0_in + a, P_pc); acb_mul_2exp_si(G_out + a, G_out + a, 1); }
                    } else {
                        acb_mul(G_out + a, gz_in + a, g0_in + 0, P_pc);
                    }
                    mag_add(arb_radref(acb_realref(G_out + a)), arb_radref(acb_realref(G_out + a)), cs_gap_tail);
                    mag_add(arb_radref(acb_imagref(G_out + a)), arb_radref(acb_imagref(G_out + a)), cs_gap_tail);
                }
                mag_clear(cs_gap_tail); mag_clear(m_sq); mag_clear(m_cs_sum);
                mag_clear(mg_c); mag_clear(max_mgz);
                if (stats) stats->ldexp_calls++;
                return 0;
            }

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

                fmpq_t gap_chk; fmpz_t de; acb_t prod, acc_q; mag_t neg_err, tmag;
                fmpq_init(gap_chk); fmpz_init(de); acb_init(prod); acb_init(acc_q);
                mag_init(neg_err); mag_init(tmag);
                const int use_si = ws->e0_is_si[l] && (!is_shifted || ws->ez_is_si[l]);
                int gap_err = 0;

                for (slong a = 0; a < n_cosets; a++) {
                    if (0.5 * gap_lb[a] > eps_q) {
                        if (!is_shifted) {
                            if (a == 0) acb_sqr(G_out + 0, g0_in + 0, P_pc);
                            else { acb_mul(G_out + a, g0_in + 0, g0_in + a, P_pc); acb_mul_2exp_si(G_out + a, G_out + a, 1); }
                        } else {
                            acb_mul(G_out + a, gz_in + a, g0_in + 0, P_pc);
                        }
                        mag_add(arb_radref(acb_realref(G_out + a)), arb_radref(acb_realref(G_out + a)), cs_gap_tail);
                        mag_add(arb_radref(acb_imagref(G_out + a)), arb_radref(acb_imagref(G_out + a)), cs_gap_tail);
                        continue;
                    }

                    acb_zero(acc_q);
                    mag_zero(neg_err);
                    ulong skipped_cnt = 0;

                    if (!is_shifted) {
                        double half_thresh = 0.5 * (d0_ub[a] + eps_q) * (1.0 + 1e-11);
                        slong k_half = ac_lower_bound_d0(d0_lb, ord0, n_cosets, half_thresh);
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
                                if (fmpz_cmp_si(de, skip_de_thresh) < 0) {
                                    mag_mul(tmag, mag_u0 + ca, mag_u0 + c);
                                    if (c != ca) mag_mul_2exp_si(tmag, tmag, 1);
                                    mag_mul_2exp_fmpz(tmag, tmag, de);
                                    mag_add(arb_radref(acb_realref(acc_q)), arb_radref(acb_realref(acc_q)), tmag);
                                    mag_add(arb_radref(acb_imagref(acc_q)), arb_radref(acb_imagref(acc_q)), tmag);
                                    continue;
                                }
                                if (c == ca) acb_sqr(prod, u0 + c, P_pc);
                                else { acb_mul(prod, u0 + ca, u0 + c, P_pc); acb_mul_2exp_si(prod, prod, 1); }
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
                        slong k_full = ac_lower_bound_d0(d0_lb, ord0, n_cosets, full_thresh);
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
                                if (dz_lb[ca] + d0_lb_ord[i] > cut_za) { skipped_cnt++; continue; }
                                slong de_si = ez_si[ca] + e0_si[c] - ea;
                                if (de_si > 0) {
                                    fmpq_add(gap_chk, nv->dz + ca, nv->d0 + c);
                                    fmpq_sub(gap_chk, gap_chk, nv->dz + a);
                                    if (fmpq_sgn(gap_chk) < 0) gap_err = 1;
                                }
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
                                if (dz_lb[ca] + d0_lb_ord[i] > cut_za) { skipped_cnt++; continue; }
                                fmpz_add(de, ez + ca, e0 + c);
                                fmpz_sub(de, de, ea);
                                if (fmpz_sgn(de) > 0) {
                                    fmpq_add(gap_chk, nv->dz + ca, nv->d0 + c);
                                    fmpq_sub(gap_chk, gap_chk, nv->dz + a);
                                    if (fmpq_sgn(gap_chk) < 0) gap_err = 1;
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
                if (stats) stats->ldexp_calls++;
                return gap_err ? -1 : 0;
            }
        }
    }

    /* Dense symmetric-folded 1-cycle slong / fmpz fallback */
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

    fmpq_t gap_chk; acb_t prod; mag_t tmag;
    fmpq_init(gap_chk); acb_init(prod); mag_init(tmag);
    int gap_err = 0;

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
        fmpz_t de; fmpz_init(de);
        for (slong a = 0; a < n_cosets; a++) {
            acb_zero(G_out + a);
            const fmpz *ea = (is_shifted ? ez : e0) + a;
            for (slong c = 0; c < n_cosets; c++) {
                slong ca = c ^ a;
                if (!is_shifted && c > ca) continue;
                fmpz_add(de, (is_shifted ? ez : e0) + ca, e0 + c);
                fmpz_sub(de, de, ea);
                if (fmpz_sgn(de) > 0) {
                    fmpq_add(gap_chk, (is_shifted ? nv->dz : nv->d0) + ca, nv->d0 + c);
                    fmpq_sub(gap_chk, gap_chk, (is_shifted ? nv->dz : nv->d0) + a);
                    if (fmpq_sgn(gap_chk) < 0) gap_err = 1;
                }
                if (fmpz_cmp_si(de, skip_de_thresh) < 0) {
                    mag_mul(tmag, (is_shifted ? mag_uz : mag_u0) + ca, mag_u0 + c);
                    if (!is_shifted && c < ca) mag_mul_2exp_si(tmag, tmag, 1);
                    mag_mul_2exp_fmpz(tmag, tmag, de);
                    mag_add(arb_radref(acb_realref(G_out + a)), arb_radref(acb_realref(G_out + a)), tmag);
                    mag_add(arb_radref(acb_imagref(G_out + a)), arb_radref(acb_imagref(G_out + a)), tmag);
                    continue;
                }
                if (!is_shifted && c == ca) acb_sqr(prod, u0 + c, P_pc);
                else {
                    acb_mul(prod, (is_shifted ? uz : u0) + ca, u0 + c, P_pc);
                    if (!is_shifted) acb_mul_2exp_si(prod, prod, 1);
                }
                acb_mul_2exp_fmpz(prod, prod, de);
                acb_add(G_out + a, G_out + a, prod, P_pc);
            }
            acb_mul(G_out + a, G_out + a, (is_shifted ? inv_mz : inv_m0) + a, P_pc);
        }
        fmpz_clear(de);
    }

    mag_clear(tmag); acb_clear(prod); fmpq_clear(gap_chk);
    if (stats) stats->ldexp_calls++;
    return gap_err ? -1 : 0;
}

/* Zero-allocation table-backed Level-0 FWHT (all 4^s chars) reusing ws level 0 (2 * tau_pt):
 * - Supports optional active_row_mask (skips constant-disk-certified rows a completely!).
 * - Supports BOTH direct output into G_all_out AND fused mag_t streaming into D_lvl0_all
 *   (zero arb_sqrt / acb_abs calls in the streaming hot loop!).
 * - Exploits per-coset Parallelogram-Gap O(1) collapse, HALF-SIZE 2^{s-1} FWHT for unshifted
 *   a != 0 (exact c <-> c^a symmetry), sparse zero-skipping FWHT, and nnz <= 2 zero-FWHT paths! */
static int ac_level0_from_ws(
    acb_ptr G_all_out,              /* length 4^s, or NULL when streaming */
    mag_ptr D_lvl0_all,             /* length 4^s (accumulated +=), or NULL */
    acb_srcptr G_all_c,             /* length 4^s (center values when D_lvl0_all != NULL) */
    const double *G_all_c_lb,       /* length 4^s (center lower bounds when max_rel_io != NULL) */
    double *max_rel_io,             /* optional running max relative variation */
    const uint8_t *active_row_mask, /* length n_cosets, or NULL = all rows */
    acb_srcptr g0_j1,
    acb_srcptr gz_j1,
    const ac_fast_ctx_t *ctx,
    ac_point_ws_t *ws,
    slong P_pc)
{
    const slong n_cosets = ws->n_cosets;
    const slong half_n = n_cosets >> 1;
    const int is_shifted = (gz_j1 != NULL);
    if (!arb_is_positive(ws->tau0_re)) return -2;

    const slong eff_bits = ctx->stage1_eff_bits;
    const slong shift_bits = (P_pc <= 64) ? (eff_bits + ctx->s + 6) : (P_pc + ctx->s + 20);
    const slong skip_de_thresh = (P_pc <= 64) ? -(eff_bits + ctx->s + 6) : -(P_pc + ctx->s + 20);

    const double *gap_lb = is_shifted ? ctx->gapz_lb : ctx->gap0_lb;
    const double max_gap_lb = is_shifted ? ctx->max_gapz_lb : ctx->max_gap0_lb;

    /* Certify pure-Arb Parallelogram-Gap collapse threshold eps_0:
     *   pi * Re(tau_0) * eps_0 > shift_bits * ln(2). */
    double eps_0 = 1e300;
    int eps_cert_ok = 0;
    {
        arb_t pi_c, ln2_c, denom_c, req_c, rhs_c, eps_a, lhs_c;
        arf_t ub_e;
        arb_init(pi_c); arb_init(ln2_c); arb_init(denom_c);
        arb_init(req_c); arb_init(rhs_c); arb_init(eps_a); arb_init(lhs_c);
        arf_init(ub_e);

        arb_const_pi(pi_c, 96);
        arb_const_log2(ln2_c, 96);
        arb_mul(denom_c, pi_c, ws->tau0_re, 96);
        arb_mul_si(rhs_c, ln2_c, shift_bits, 96);
        arb_mul_si(req_c, ln2_c, shift_bits + 2, 96);
        arb_div(eps_a, req_c, denom_c, 96);
        arb_get_ubound_arf(ub_e, eps_a, 96);
        double e_cand = arf_get_d(ub_e, ARF_RND_UP);
        if (isfinite(e_cand) && e_cand > 0.0) {
            arb_set_d(eps_a, e_cand);
            arb_mul(lhs_c, denom_c, eps_a, 96);
            if (arb_gt(lhs_c, rhs_c)) {
                eps_0 = e_cand;
                eps_cert_ok = 1;
            }
        }
        arf_clear(ub_e);
        arb_clear(pi_c); arb_clear(ln2_c); arb_clear(denom_c);
        arb_clear(req_c); arb_clear(rhs_c); arb_clear(eps_a); arb_clear(lhs_c);
    }

    mag_t cs_tail;
    mag_init(cs_tail);
    mag_zero(cs_tail);
    int any_collapse = (eps_cert_ok && 0.5 * max_gap_lb >= eps_0);
    if (any_collapse) {
        mag_t mc, msq, msum, mmaxz;
        mag_init(mc); mag_init(msq); mag_init(msum); mag_init(mmaxz);
        mag_zero(msum); mag_zero(mmaxz);
        if (!is_shifted) {
            for (slong c = 1; c < n_cosets; c++) {
                acb_get_mag(mc, g0_j1 + c);
                mag_mul(msq, mc, mc);
                mag_add(msum, msum, msq);
            }
            mag_mul_2exp_si(cs_tail, msum, -shift_bits);
        } else {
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

    const fmpz *e0 = ws->e0_lvl;
    const slong *e0_si = ws->e0_si_lvl;
    acb_srcptr m0 = ws->m0_lvl;
    acb_srcptr inv_m0 = ws->inv_m0_lvl;
    acb_ptr u0 = ws->u0;
    mag_ptr mag_u0 = ws->mag_u0;

    const fmpz *ez = is_shifted ? ws->ez_lvl : NULL;
    const slong *ez_si = is_shifted ? ws->ez_si_lvl : NULL;
    acb_srcptr mz = is_shifted ? ws->mz_lvl : NULL;
    acb_srcptr inv_mz = is_shifted ? ws->inv_mz_lvl : NULL;
    acb_ptr uz = is_shifted ? ws->uz : NULL;
    mag_ptr mag_uz = is_shifted ? ws->mag_uz : NULL;

    const int use_si = ws->e0_is_si[0] && (!is_shifted || ws->ez_is_si[0]);
    int u_ready = 0;

    acb_ptr row = ws->row;
    slong *nz_idx = ws->nz_idx;

    acb_t g_col, neg_gcol, v0, v1, vp, vm, neg_vp, neg_vm, dc, val_tmp;
    acb_init(g_col); acb_init(neg_gcol);
    acb_init(v0); acb_init(v1); acb_init(vp); acb_init(vm);
    acb_init(neg_vp); acb_init(neg_vm); acb_init(dc); acb_init(val_tmp);
    fmpz_t de; fmpz_init(de);
    mag_t neg_err, tmag, inv_mag;
    mag_init(neg_err); mag_init(tmag); mag_init(inv_mag);

    double max_rel = (max_rel_io != NULL) ? *max_rel_io : 0.0;

    #define AC_EMIT_LVL0(IDX, VSRC) do { \
        if (G_all_out) acb_set(G_all_out + (IDX), (VSRC)); \
        if (D_lvl0_all) { \
            acb_sub(dc, (VSRC), G_all_c + (IDX), P_pc); \
            acb_get_mag(tmag, dc); \
            mag_add(D_lvl0_all + (IDX), D_lvl0_all + (IDX), tmag); \
            if (max_rel_io) { \
                double dd_ = mag_get_d(tmag); \
                double gg_ = G_all_c_lb[(IDX)]; \
                if (gg_ > 0.0 && dd_ / gg_ > max_rel) max_rel = dd_ / gg_; \
            } \
        } \
    } while (0)

    for (slong a = 0; a < n_cosets; a++) {
        if (active_row_mask != NULL && !active_row_mask[a])
            continue;

        const slong row_base = a * n_cosets;

        /* Fast Case A: Per-coset Parallelogram-Gap O(1) Collapse */
        if (any_collapse && 0.5 * gap_lb[a] >= eps_0) {
            if (!is_shifted) {
                if (a == 0) acb_sqr(g_col, g0_j1 + 0, P_pc);
                else { acb_mul(g_col, g0_j1 + 0, g0_j1 + a, P_pc); acb_mul_2exp_si(g_col, g_col, 1); }
            } else {
                acb_mul(g_col, gz_j1 + a, g0_j1 + 0, P_pc);
            }
            mag_add(arb_radref(acb_realref(g_col)), arb_radref(acb_realref(g_col)), cs_tail);
            mag_add(arb_radref(acb_imagref(g_col)), arb_radref(acb_imagref(g_col)), cs_tail);
            if (is_shifted) acb_neg(neg_gcol, g_col);

            for (slong b = 0; b < n_cosets; b++) {
                int odd = ac_parity_and(a, b);
                slong idx = row_base + b;
                if (!is_shifted && odd) {
                    if (G_all_out) acb_zero(G_all_out + idx);
                    continue;
                }
                acb_srcptr vsrc = (is_shifted && odd) ? neg_gcol : g_col;
                AC_EMIT_LVL0(idx, vsrc);
            }
            continue;
        }

        if (!u_ready) {
            for (slong c = 0; c < n_cosets; c++) {
                acb_mul(u0 + c, g0_j1 + c, m0 + c, P_pc);
                acb_get_mag(mag_u0 + c, u0 + c);
            }
            if (is_shifted) {
                for (slong c = 0; c < n_cosets; c++) {
                    acb_mul(uz + c, gz_j1 + c, mz + c, P_pc);
                    acb_get_mag(mag_uz + c, uz + c);
                }
            }
            u_ready = 1;
        }

        acb_srcptr inv_ma = (is_shifted ? inv_mz : inv_m0) + a;
        mag_zero(neg_err);
        slong nnz = 0;

        /* ====================================================================
         * Unshifted a != 0: Exact Half-Size 2^{s-1} Symmetric Reduction!
         * Exploits row[c] == row[c^a] and a.b == 0 (mod 2) to halve c-loop AND
         * shrink the FWHT from 2^s to 2^{s-1} with zero odd-b work!
         * ==================================================================== */
        if (!is_shifted && a != 0) {
            const int k_bit = __builtin_ctzl((unsigned long)a);
            const slong low_mask = (WORD(1) << k_bit) - 1;
            const slong k_mask = WORD(1) << k_bit;

            if (use_si) {
                const slong ea = e0_si[a];
                for (slong i = 0; i < half_n; i++) {
                    slong c = ((i & ~low_mask) << 1) | (i & low_mask);
                    slong ca = c ^ a;
                    slong de_si = e0_si[ca] + e0_si[c] - ea;
                    if (de_si < skip_de_thresh) {
                        mag_mul(tmag, mag_u0 + ca, mag_u0 + c);
                        mag_mul_2exp_si(tmag, tmag, de_si + 1);
                        mag_add(neg_err, neg_err, tmag);
                        acb_zero(row + i);
                        continue;
                    }
                    acb_mul(row + i, u0 + ca, u0 + c, P_pc);
                    acb_mul_2exp_si(row + i, row + i, de_si + 1);
                    nz_idx[nnz++] = i;
                }
            } else {
                const fmpz *ea = e0 + a;
                for (slong i = 0; i < half_n; i++) {
                    slong c = ((i & ~low_mask) << 1) | (i & low_mask);
                    slong ca = c ^ a;
                    fmpz_add(de, e0 + ca, e0 + c);
                    fmpz_sub(de, de, ea);
                    if (fmpz_cmp_si(de, skip_de_thresh) < 0) {
                        mag_mul(tmag, mag_u0 + ca, mag_u0 + c);
                        mag_mul_2exp_si(tmag, tmag, 1);
                        mag_mul_2exp_fmpz(tmag, tmag, de);
                        mag_add(neg_err, neg_err, tmag);
                        acb_zero(row + i);
                        continue;
                    }
                    acb_mul(row + i, u0 + ca, u0 + c, P_pc);
                    acb_mul_2exp_si(row + i, row + i, 1);
                    acb_mul_2exp_fmpz(row + i, row + i, de);
                    nz_idx[nnz++] = i;
                }
            }

            if (!mag_is_zero(neg_err)) {
                acb_get_mag(inv_mag, inv_ma);
                mag_mul(neg_err, neg_err, inv_mag);
            }

            if (nnz == 0) {
                acb_zero(v0);
                if (!mag_is_zero(neg_err)) {
                    mag_add(arb_radref(acb_realref(v0)), arb_radref(acb_realref(v0)), neg_err);
                    mag_add(arb_radref(acb_imagref(v0)), arb_radref(acb_imagref(v0)), neg_err);
                }
                for (slong br = 0; br < half_n; br++) {
                    slong b0 = ((br & ~low_mask) << 1) | (br & low_mask);
                    slong b = b0 | ((slong)ac_parity_and(a, b0) << k_bit);
                    if (G_all_out) acb_zero(G_all_out + row_base + (b ^ k_mask));
                    AC_EMIT_LVL0(row_base + b, v0);
                }
            } else if (nnz == 1) {
                slong i0 = nz_idx[0];
                acb_mul(v0, row + i0, inv_ma, P_pc);
                if (!mag_is_zero(neg_err)) {
                    mag_add(arb_radref(acb_realref(v0)), arb_radref(acb_realref(v0)), neg_err);
                    mag_add(arb_radref(acb_imagref(v0)), arb_radref(acb_imagref(v0)), neg_err);
                }
                acb_neg(v1, v0);
                for (slong br = 0; br < half_n; br++) {
                    slong b0 = ((br & ~low_mask) << 1) | (br & low_mask);
                    slong b = b0 | ((slong)ac_parity_and(a, b0) << k_bit);
                    if (G_all_out) acb_zero(G_all_out + row_base + (b ^ k_mask));
                    acb_srcptr vsrc = ac_parity_and(i0, br) ? v1 : v0;
                    AC_EMIT_LVL0(row_base + b, vsrc);
                }
            } else if (nnz == 2) {
                slong i0 = nz_idx[0], i1 = nz_idx[1];
                slong m1 = i0 ^ i1;
                acb_mul(v0, row + i0, inv_ma, P_pc);
                acb_mul(v1, row + i1, inv_ma, P_pc);
                acb_add(vp, v0, v1, P_pc);
                acb_sub(vm, v0, v1, P_pc);
                if (!mag_is_zero(neg_err)) {
                    mag_add(arb_radref(acb_realref(vp)), arb_radref(acb_realref(vp)), neg_err);
                    mag_add(arb_radref(acb_imagref(vp)), arb_radref(acb_imagref(vp)), neg_err);
                    mag_add(arb_radref(acb_realref(vm)), arb_radref(acb_realref(vm)), neg_err);
                    mag_add(arb_radref(acb_imagref(vm)), arb_radref(acb_imagref(vm)), neg_err);
                }
                acb_neg(neg_vp, vp);
                acb_neg(neg_vm, vm);
                for (slong br = 0; br < half_n; br++) {
                    slong b0 = ((br & ~low_mask) << 1) | (br & low_mask);
                    slong b = b0 | ((slong)ac_parity_and(a, b0) << k_bit);
                    if (G_all_out) acb_zero(G_all_out + row_base + (b ^ k_mask));
                    int s0 = ac_parity_and(i0, br);
                    int s1 = ac_parity_and(m1, br);
                    acb_srcptr vsrc = s1 ? (s0 ? neg_vm : vm) : (s0 ? neg_vp : vp);
                    AC_EMIT_LVL0(row_base + b, vsrc);
                }
            } else {
                int pre_mul = (nnz < half_n);
                if (pre_mul) {
                    for (slong j = 0; j < nnz; j++)
                        acb_mul(row + nz_idx[j], row + nz_idx[j], inv_ma, P_pc);
                }
                ac_fwht_inplace(row, half_n, P_pc);
                for (slong br = 0; br < half_n; br++) {
                    slong b0 = ((br & ~low_mask) << 1) | (br & low_mask);
                    slong b = b0 | ((slong)ac_parity_and(a, b0) << k_bit);
                    if (G_all_out) acb_zero(G_all_out + row_base + (b ^ k_mask));
                    if (pre_mul) acb_set(val_tmp, row + br);
                    else acb_mul(val_tmp, row + br, inv_ma, P_pc);
                    if (!mag_is_zero(neg_err)) {
                        mag_add(arb_radref(acb_realref(val_tmp)), arb_radref(acb_realref(val_tmp)), neg_err);
                        mag_add(arb_radref(acb_imagref(val_tmp)), arb_radref(acb_imagref(val_tmp)), neg_err);
                    }
                    AC_EMIT_LVL0(row_base + b, val_tmp);
                }
            }
            continue;
        }

        /* ====================================================================
         * General Full-Size Row (a == 0 unshifted, OR shifted)
         * ==================================================================== */
        if (use_si) {
            const slong ea = is_shifted ? ez_si[a] : e0_si[a];
            for (slong c = 0; c < n_cosets; c++) {
                slong ca = c ^ a;
                slong de_si = (is_shifted ? ez_si[ca] : e0_si[ca]) + e0_si[c] - ea;
                if (de_si < skip_de_thresh) {
                    mag_mul(tmag, (is_shifted ? mag_uz : mag_u0) + ca, mag_u0 + c);
                    mag_mul_2exp_si(tmag, tmag, de_si);
                    mag_add(neg_err, neg_err, tmag);
                    acb_zero(row + c);
                    continue;
                }
                if (!is_shifted && c == ca) acb_sqr(row + c, u0 + c, P_pc);
                else acb_mul(row + c, (is_shifted ? uz : u0) + ca, u0 + c, P_pc);
                if (de_si != 0) acb_mul_2exp_si(row + c, row + c, de_si);
                nz_idx[nnz++] = c;
            }
        } else {
            const fmpz *ea = (is_shifted ? ez : e0) + a;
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
                if (!is_shifted && c == ca) acb_sqr(row + c, u0 + c, P_pc);
                else acb_mul(row + c, (is_shifted ? uz : u0) + ca, u0 + c, P_pc);
                acb_mul_2exp_fmpz(row + c, row + c, de);
                nz_idx[nnz++] = c;
            }
        }

        if (!mag_is_zero(neg_err)) {
            acb_get_mag(inv_mag, inv_ma);
            mag_mul(neg_err, neg_err, inv_mag);
        }

        if (nnz == 0) {
            acb_zero(v0);
            if (!mag_is_zero(neg_err)) {
                mag_add(arb_radref(acb_realref(v0)), arb_radref(acb_realref(v0)), neg_err);
                mag_add(arb_radref(acb_imagref(v0)), arb_radref(acb_imagref(v0)), neg_err);
            }
            for (slong b = 0; b < n_cosets; b++)
                AC_EMIT_LVL0(row_base + b, v0);
        } else if (nnz == 1) {
            slong c0 = nz_idx[0];
            slong mask0 = a ^ c0;
            acb_mul(v0, row + c0, inv_ma, P_pc);
            if (!mag_is_zero(neg_err)) {
                mag_add(arb_radref(acb_realref(v0)), arb_radref(acb_realref(v0)), neg_err);
                mag_add(arb_radref(acb_imagref(v0)), arb_radref(acb_imagref(v0)), neg_err);
            }
            acb_neg(v1, v0);
            for (slong b = 0; b < n_cosets; b++) {
                acb_srcptr vsrc = ac_parity_and(mask0, b) ? v1 : v0;
                AC_EMIT_LVL0(row_base + b, vsrc);
            }
        } else if (nnz == 2) {
            slong c0 = nz_idx[0], c1 = nz_idx[1];
            slong mask0 = a ^ c0, mask1 = c0 ^ c1;
            acb_mul(v0, row + c0, inv_ma, P_pc);
            acb_mul(v1, row + c1, inv_ma, P_pc);
            acb_add(vp, v0, v1, P_pc);
            acb_sub(vm, v0, v1, P_pc);
            if (!mag_is_zero(neg_err)) {
                mag_add(arb_radref(acb_realref(vp)), arb_radref(acb_realref(vp)), neg_err);
                mag_add(arb_radref(acb_imagref(vp)), arb_radref(acb_imagref(vp)), neg_err);
                mag_add(arb_radref(acb_realref(vm)), arb_radref(acb_realref(vm)), neg_err);
                mag_add(arb_radref(acb_imagref(vm)), arb_radref(acb_imagref(vm)), neg_err);
            }
            acb_neg(neg_vp, vp);
            acb_neg(neg_vm, vm);
            for (slong b = 0; b < n_cosets; b++) {
                int s0 = ac_parity_and(mask0, b);
                int s1 = ac_parity_and(mask1, b);
                acb_srcptr vsrc = s1 ? (s0 ? neg_vm : vm) : (s0 ? neg_vp : vp);
                AC_EMIT_LVL0(row_base + b, vsrc);
            }
        } else {
            int pre_mul = (nnz < n_cosets);
            if (pre_mul) {
                for (slong j = 0; j < nnz; j++)
                    acb_mul(row + nz_idx[j], row + nz_idx[j], inv_ma, P_pc);
            }
            ac_fwht_inplace(row, n_cosets, P_pc);
            for (slong b = 0; b < n_cosets; b++) {
                if (pre_mul) acb_set(val_tmp, row + b);
                else acb_mul(val_tmp, row + b, inv_ma, P_pc);
                if (ac_parity_and(a, b)) acb_neg(val_tmp, val_tmp);
                if (!mag_is_zero(neg_err)) {
                    mag_add(arb_radref(acb_realref(val_tmp)), arb_radref(acb_realref(val_tmp)), neg_err);
                    mag_add(arb_radref(acb_imagref(val_tmp)), arb_radref(acb_imagref(val_tmp)), neg_err);
                }
                AC_EMIT_LVL0(row_base + b, val_tmp);
            }
        }
    }

    #undef AC_EMIT_LVL0

    if (max_rel_io) *max_rel_io = max_rel;
    mag_clear(cs_tail);
    mag_clear(neg_err); mag_clear(tmag); mag_clear(inv_mag);
    fmpz_clear(de);
    acb_clear(g_col); acb_clear(neg_gcol);
    acb_clear(v0); acb_clear(v1); acb_clear(vp); acb_clear(vm);
    acb_clear(neg_vp); acb_clear(neg_vm); acb_clear(dc); acb_clear(val_tmp);
    return 0;
}

/* Single top-down scalar pass at tau_pt evaluating center G and/or locking next hints.
 * Supports optional active_row_mask at Level 0 (skipping constant-disk-certified rows a!). */
static int ac_eval_point_all(
    acb_ptr G0_up,                  /* length (J_seed + 1) * n_cosets (uses l = 1..J_act_top), or NULL */
    acb_ptr Gz_up,                  /* or NULL */
    acb_ptr G_all_out,              /* length 4^s, or NULL */
    acb_ptr save_h0,                /* length (J_seed + 1) * n_cosets (levels 1..J_seed), or NULL */
    acb_ptr save_hz,                /* or NULL */
    acb_ptr save_hall,              /* length 4^s (level 0 locked g_{a,b} on active rows), or NULL */
    const uint8_t *active_row_mask, /* length n_cosets, or NULL = all rows */
    acb_ptr cur_0,
    acb_ptr cur_z,
    acb_ptr tmp_G0,
    acb_ptr tmp_Gz,
    acb_srcptr lock_h0,
    acb_srcptr lock_hz,
    acb_srcptr lock_hall,
    const acb_t tau_pt,
    const fmpq_t lam1_sq,
    const theta_node_voronoi_t *nv,
    const ac_fast_ctx_t *ctx,
    ac_point_ws_t *ws,
    slong j_top,
    slong J_act_top,
    slong J_seed,
    slong P_pc,
    int need_level0,
    theta_doubling_stats_t *stats)
{
    const slong s = nv->s;
    const slong n_cosets = nv->n_cosets;
    const slong n_all = n_cosets * n_cosets;
    const int is_shifted = (lock_hz != NULL && cur_z != NULL);
    if (j_top < 1) j_top = 1;

    _acb_vec_set(cur_0, ctx->lead_0 + j_top * n_cosets, n_cosets);
    arb_t tail_top; arb_init(tail_top);
    theta_top_tail_bound_arb(tail_top, s, j_top, acb_realref(tau_pt), nv->gap_0, lam1_sq, 64);
    for (slong a = 0; a < n_cosets; a++) acb_add_error_arb(cur_0 + a, tail_top);
    if (is_shifted) {
        _acb_vec_set(cur_z, ctx->lead_z + j_top * n_cosets, n_cosets);
        theta_top_tail_bound_arb(tail_top, s, j_top, acb_realref(tau_pt), nv->gap_z, lam1_sq, 64);
        for (slong a = 0; a < n_cosets; a++) acb_add_error_arb(cur_z + a, tail_top);
    }
    arb_clear(tail_top);

    if (save_h0 != NULL) {
        for (slong l = j_top; l <= J_seed; l++) {
            _acb_vec_set(save_h0 + l * n_cosets, ctx->lead_0 + l * n_cosets, n_cosets);
            if (is_shifted && save_hz)
                _acb_vec_set(save_hz + l * n_cosets, ctx->lead_z + l * n_cosets, n_cosets);
        }
    }

    ac_ws_prepare_point(ws, ctx, nv, tau_pt, j_top);

    int ok = 1;

    /* Upper levels: l = j_top - 1 down to 1 (strictly 2^s cosets!) */
    for (slong l = j_top - 1; l >= 1 && ok; l--) {
        if (ac_doubling_step_from_ws(tmp_G0, cur_0, NULL, ctx, ws, nv, l, P_pc, stats) != 0) { ok = 0; break; }
        if (is_shifted) {
            if (ac_doubling_step_from_ws(tmp_Gz, cur_0, cur_z, ctx, ws, nv, l, P_pc, stats) != 0) { ok = 0; break; }
        }

        if (l <= J_act_top) {
            if (G0_up) _acb_vec_set(G0_up + l * n_cosets, tmp_G0, n_cosets);
            if (is_shifted && Gz_up) _acb_vec_set(Gz_up + l * n_cosets, tmp_Gz, n_cosets);
        }

        if (l == 1 && !need_level0 && save_h0 == NULL)
            break;

        for (slong a = 0; a < n_cosets; a++) {
            if (l <= J_seed) {
                if (!ac_sqrt_lock(cur_0 + a, tmp_G0 + a, lock_h0 + l * n_cosets + a, 0, P_pc)) { ok = 0; break; }
                if (save_h0) acb_set(save_h0 + l * n_cosets + a, cur_0 + a);
                if (is_shifted) {
                    if (!ac_sqrt_lock(cur_z + a, tmp_Gz + a, lock_hz + l * n_cosets + a, 0, P_pc)) { ok = 0; break; }
                    if (save_hz) acb_set(save_hz + l * n_cosets + a, cur_z + a);
                }
            } else {
                if (!ac_sqrt_lock(cur_0 + a, tmp_G0 + a, ctx->lead_0 + l * n_cosets + a, 0, P_pc)) { ok = 0; break; }
                if (is_shifted) {
                    if (!ac_sqrt_lock(cur_z + a, tmp_Gz + a, ctx->lead_z + l * n_cosets + a, 0, P_pc)) { ok = 0; break; }
                }
            }
        }
    }

    /* Level 0: ONE table-backed O(s * 4^s) FWHT on active rows only! */
    if (ok && (need_level0 || G_all_out != NULL || save_hall != NULL)) {
        acb_ptr G_tmp_all = (G_all_out != NULL) ? G_all_out : _acb_vec_init(n_all);
        if (ac_level0_from_ws(G_tmp_all, NULL, NULL, NULL, NULL, active_row_mask,
                              cur_0, is_shifted ? cur_z : NULL, ctx, ws, P_pc) != 0) {
            ok = 0;
        }
        if (ok && save_hall != NULL) {
            for (slong a = 0; a < n_cosets && ok; a++) {
                if (active_row_mask != NULL && !active_row_mask[a]) continue;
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

    return ok ? 0 : -1;
}

/* Fused zero-buffer streaming pass at circle point w_m:
 * Accumulates upper-level and Level-0 differences directly into mag_t accumulators
 * (100% outward-rounded upper bounds, zero arb_sqrt/acb_abs in the hot loop!). */
static int ac_stream_circle_point_all(
    mag_ptr D_up_0,
    mag_ptr D_up_z,
    mag_ptr D_lvl0,
    double *max_rel_out,
    const uint8_t *act0,
    const uint8_t *actz,
    const uint8_t *act_lvl0,
    int do_level0,
    acb_srcptr G0_up_c,
    acb_srcptr Gz_up_c,
    acb_srcptr G_all_c,
    const double *G0_up_lb,
    const double *Gz_up_lb,
    const double *G_all_lb,
    acb_ptr cur_0,
    acb_ptr cur_z,
    acb_ptr tmp_G0,
    acb_ptr tmp_Gz,
    acb_srcptr lock_h0,
    acb_srcptr lock_hz,
    const acb_t w_m,
    const theta_node_voronoi_t *nv,
    const ac_fast_ctx_t *ctx,
    ac_point_ws_t *ws,
    const arb_t pre_tail0,
    const arb_t pre_tailz,
    slong j_top,
    slong J_act_top,
    slong J_seed,
    slong P_pc,
    theta_doubling_stats_t *stats)
{
    const slong n_cosets = nv->n_cosets;
    const int is_shifted = (lock_hz != NULL && cur_z != NULL && D_up_z != NULL);
    if (j_top < 1) j_top = 1;

    _acb_vec_set(cur_0, ctx->lead_0 + j_top * n_cosets, n_cosets);
    for (slong a = 0; a < n_cosets; a++) acb_add_error_arb(cur_0 + a, pre_tail0);
    if (is_shifted) {
        _acb_vec_set(cur_z, ctx->lead_z + j_top * n_cosets, n_cosets);
        for (slong a = 0; a < n_cosets; a++) acb_add_error_arb(cur_z + a, pre_tailz);
    }

    ac_ws_prepare_point(ws, ctx, nv, w_m, j_top);

    acb_t dc; acb_init(dc);
    mag_t dm; mag_init(dm);
    double max_rel = 0.0;
    int ok = 1;

    for (slong l = j_top - 1; l >= 1 && ok; l--) {
        if (ac_doubling_step_from_ws(tmp_G0, cur_0, NULL, ctx, ws, nv, l, P_pc, stats) != 0) { ok = 0; break; }
        if (is_shifted) {
            if (ac_doubling_step_from_ws(tmp_Gz, cur_0, cur_z, ctx, ws, nv, l, P_pc, stats) != 0) { ok = 0; break; }
        }

        if (l <= J_act_top) {
            const slong off = l * n_cosets;
            for (slong a = 0; a < n_cosets; a++) {
                if (act0 == NULL || act0[off + a]) {
                    acb_sub(dc, tmp_G0 + a, G0_up_c + off + a, P_pc);
                    acb_get_mag(dm, dc);
                    mag_add(D_up_0 + off + a, D_up_0 + off + a, dm);
                    if (max_rel_out) {
                        double dd = mag_get_d(dm);
                        double gg = G0_up_lb[off + a];
                        if (gg > 0.0 && dd / gg > max_rel) max_rel = dd / gg;
                    }
                }
                if (is_shifted && (actz == NULL || actz[off + a])) {
                    acb_sub(dc, tmp_Gz + a, Gz_up_c + off + a, P_pc);
                    acb_get_mag(dm, dc);
                    mag_add(D_up_z + off + a, D_up_z + off + a, dm);
                    if (max_rel_out) {
                        double dd = mag_get_d(dm);
                        double gg = Gz_up_lb[off + a];
                        if (gg > 0.0 && dd / gg > max_rel) max_rel = dd / gg;
                    }
                }
            }
        }

        if (l == 1 && !do_level0) break;

        for (slong a = 0; a < n_cosets; a++) {
            if (l <= J_seed) {
                if (!ac_sqrt_lock(cur_0 + a, tmp_G0 + a, lock_h0 + l * n_cosets + a, 0, P_pc)) { ok = 0; break; }
                if (is_shifted) {
                    if (!ac_sqrt_lock(cur_z + a, tmp_Gz + a, lock_hz + l * n_cosets + a, 0, P_pc)) { ok = 0; break; }
                }
            } else {
                if (!ac_sqrt_lock(cur_0 + a, tmp_G0 + a, ctx->lead_0 + l * n_cosets + a, 0, P_pc)) { ok = 0; break; }
                if (is_shifted) {
                    if (!ac_sqrt_lock(cur_z + a, tmp_Gz + a, ctx->lead_z + l * n_cosets + a, 0, P_pc)) { ok = 0; break; }
                }
            }
        }
    }

    if (ok && do_level0) {
        if (ac_level0_from_ws(NULL, D_lvl0, G_all_c, G_all_lb, max_rel_out ? &max_rel : NULL,
                              act_lvl0, cur_0, is_shifted ? cur_z : NULL, ctx, ws, P_pc) != 0) {
            ok = 0;
        }
    }

    if (max_rel_out) *max_rel_out = max_rel;
    mag_clear(dm); acb_clear(dc);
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
    double *G0_up_lb,
    double *Gz_up_lb,
    double *G_all_lb,
    int *center_valid_io,
    uint8_t *center_row_valid_io, /* length n_cosets */
    slong *center_J_act_io,
    acb_ptr cur_0,
    acb_ptr cur_z,
    acb_ptr tmp_G0,
    acb_ptr tmp_Gz,
    mag_ptr D_up_0,
    mag_ptr D_up_z,
    mag_ptr D_lvl0_all,
    const fmpq_t lam1_sq,
    const theta_node_voronoi_t *nv,
    const ac_fast_ctx_t *ctx,
    ac_point_ws_t *ws,
    ac_omp_pool_t *omp_pool,
    slong j_top,
    slong J_seed,
    slong P_pc,
    slong *evals_io,
    double *max_ratio_io,
    theta_doubling_stats_t *stats)
{
    const slong s = nv->s;
    const slong n_cosets = nv->n_cosets;
    const slong n_all = n_cosets * n_cosets;
    const int is_shifted = (lock_hz != NULL && cur_z != NULL);

    double delta = fmin(0.76 * t0_re, fmax(2.40 * rho, 0.50 * t0_re));
    if (rho >= 0.48 * delta || t0_re - delta <= 0.10 * t0_re) return -1;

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

    /* O(1) pure-Arb scan for highest active level via precomputed S_thresh_max.
     * Soundness check (F1): level J_seed + 1 MUST be certified constant-disk on the whole disk! */
    slong J_act_top = -1;
    arb_t sc_j; arb_init(sc_j);
    arb_mul_2exp_si(sc_j, min_re_disk_a, J_seed + 1);
    if (!arb_ge(sc_j, ctx->S_thresh_max)) {
        arb_clear(sc_j);
        arb_clear(rho_a); arb_clear(delta_a); arb_clear(min_re_disk_a); arb_clear(min_re_an_a);
        return -1;
    }
    for (slong j = J_seed; j >= 0; j--) {
        arb_mul_2exp_si(sc_j, min_re_disk_a, j);
        if (!arb_ge(sc_j, ctx->S_thresh_max)) { J_act_top = j; break; }
    }

    if (J_act_top < 0) {
        arb_clear(sc_j);
        arb_clear(rho_a); arb_clear(delta_a); arb_clear(min_re_disk_a); arb_clear(min_re_an_a);
        if (step_ratio_out) *step_ratio_out = 0.05;
        return 0;
    }
    if (j_top <= J_act_top) {
        arb_clear(sc_j);
        arb_clear(rho_a); arb_clear(delta_a); arb_clear(min_re_disk_a); arb_clear(min_re_an_a);
        return -1;
    }

    const slong L_act = J_act_top + 1;
    const slong tot_up = L_act * n_cosets;

    uint8_t *act0 = (uint8_t *)calloc((size_t)tot_up, sizeof(uint8_t));
    uint8_t *actz = is_shifted ? (uint8_t *)calloc((size_t)tot_up, sizeof(uint8_t)) : NULL;
    uint8_t *lvl_act = (uint8_t *)calloc((size_t)L_act, sizeof(uint8_t));
    if (!act0 || (is_shifted && !actz) || !lvl_act) {
        free(act0); free(actz); free(lvl_act);
        arb_clear(sc_j);
        arb_clear(rho_a); arb_clear(delta_a); arb_clear(min_re_disk_a); arb_clear(min_re_an_a);
        return -1;
    }
    for (slong j = 1; j < L_act; j++) {
        arb_mul_2exp_si(sc_j, min_re_disk_a, j);
        const slong off = j * n_cosets;
        for (slong a = 0; a < n_cosets; a++) {
            if (!arb_ge(sc_j, ctx->S_thresh_0 + a)) { act0[off + a] = 1; lvl_act[j] = 1; }
            if (is_shifted && !arb_ge(sc_j, ctx->S_thresh_z + a)) { actz[off + a] = 1; lvl_act[j] = 1; }
        }
    }
    {
        arb_srcptr st0 = is_shifted ? ctx->S_thresh_z : ctx->S_thresh_0;
        uint8_t *dst_m0 = is_shifted ? actz : act0;
        for (slong a = 0; a < n_cosets; a++) {
            if (!arb_ge(min_re_disk_a, st0 + a)) { dst_m0[a] = 1; lvl_act[0] = 1; }
        }
    }
    arb_clear(sc_j);

    const uint8_t *act_lvl0 = is_shifted ? actz : act0;
    const int do_level0 = lvl_act[0];

    int any_active = 0;
    for (slong j = 0; j < L_act; j++) if (lvl_act[j]) any_active = 1;
    if (!any_active) {
        free(act0); if (actz) free(actz); free(lvl_act);
        arb_clear(rho_a); arb_clear(delta_a); arb_clear(min_re_disk_a); arb_clear(min_re_an_a);
        if (step_ratio_out) *step_ratio_out = 0.05;
        return 0;
    }

    /* 1. Reuse carried-over center G at t_0 when every active level & row is already cached!
     *    Otherwise evaluate ONLY active rows at t_0 (zero work on constant-disk rows!). */
    int need_center = !(*center_valid_io) || (*center_J_act_io < J_act_top);
    if (!need_center && do_level0) {
        for (slong a = 0; a < n_cosets; a++) {
            if (act_lvl0[a] && !center_row_valid_io[a]) { need_center = 1; break; }
        }
    }
    if (need_center) {
        if (ac_eval_point_all(
                G0_up_c, is_shifted ? Gz_up_c : NULL, do_level0 ? G_all_c : NULL,
                NULL, NULL, NULL, do_level0 ? act_lvl0 : NULL,
                cur_0, cur_z, tmp_G0, tmp_Gz,
                lock_h0, lock_hz, lock_hall, t_0, lam1_sq, nv, ctx, ws,
                j_top, J_act_top, J_seed, P_pc, do_level0, stats) != 0) {
            free(act0); if (actz) free(actz); free(lvl_act);
            arb_clear(rho_a); arb_clear(delta_a); arb_clear(min_re_disk_a); arb_clear(min_re_an_a);
            return -1;
        }
        if (evals_io) (*evals_io)++;
        mag_t ml; mag_init(ml);
        for (slong j = 1; j <= J_act_top; j++) {
            slong off = j * n_cosets;
            for (slong a = 0; a < n_cosets; a++) {
                acb_get_mag_lower(ml, G0_up_c + off + a);
                G0_up_lb[off + a] = ac_mag_to_d_down(ml);
                if (is_shifted) {
                    acb_get_mag_lower(ml, Gz_up_c + off + a);
                    Gz_up_lb[off + a] = ac_mag_to_d_down(ml);
                }
            }
        }
        if (do_level0) {
            for (slong a = 0; a < n_cosets; a++) {
                if (!act_lvl0[a]) continue;
                slong base = a * n_cosets;
                for (slong b = 0; b < n_cosets; b++) {
                    if (!is_shifted && ac_parity_and(a, b)) { G_all_lb[base + b] = 0.0; continue; }
                    acb_get_mag_lower(ml, G_all_c + base + b);
                    G_all_lb[base + b] = ac_mag_to_d_down(ml);
                }
                center_row_valid_io[a] = 1;
            }
        }
        mag_clear(ml);
        *center_valid_io = 1;
        if (J_act_top > *center_J_act_io) *center_J_act_io = J_act_top;
    }

    /* Active-only minimum center modulus min_G_act[j] (O(1) read from cached G_*_lb!) */
    double *min_G_act = (double *)malloc((size_t)L_act * sizeof(double));
    if (!min_G_act) {
        free(act0); if (actz) free(actz); free(lvl_act);
        arb_clear(rho_a); arb_clear(delta_a); arb_clear(min_re_disk_a); arb_clear(min_re_an_a);
        return -1;
    }
    int center_nz_ok = 1;
    for (slong j = 1; j < L_act && center_nz_ok; j++) {
        double mg = 1e300;
        const slong off = j * n_cosets;
        for (slong a = 0; a < n_cosets; a++) {
            if (act0[off + a]) {
                double v = G0_up_lb[off + a];
                if (!(v > 0.0)) { center_nz_ok = 0; break; }
                if (v < mg) mg = v;
            }
            if (is_shifted && actz[off + a]) {
                double v = Gz_up_lb[off + a];
                if (!(v > 0.0)) { center_nz_ok = 0; break; }
                if (v < mg) mg = v;
            }
        }
        if (lvl_act[j] && !(mg > 0.0)) center_nz_ok = 0;
        min_G_act[j] = mg;
    }
    if (center_nz_ok && do_level0) {
        double mg0 = 1e300;
        for (slong a = 0; a < n_cosets && center_nz_ok; a++) {
            if (!act_lvl0[a]) continue;
            slong base = a * n_cosets;
            for (slong b = 0; b < n_cosets; b++) {
                if (!is_shifted && ac_parity_and(a, b)) continue;
                double v = G_all_lb[base + b];
                if (!(v > 0.0)) { center_nz_ok = 0; break; }
                if (v < mg0) mg0 = v;
            }
        }
        if (!(mg0 > 0.0)) center_nz_ok = 0;
        min_G_act[0] = mg0;
    } else {
        min_G_act[0] = 1e300;
    }

    if (!center_nz_ok) {
        free(min_G_act); free(act0); if (actz) free(actz); free(lvl_act);
        arb_clear(rho_a); arb_clear(delta_a); arb_clear(min_re_disk_a); arb_clear(min_re_an_a);
        return -1;
    }

    static const slong N_sched[11] = {3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64};
    arb_ptr M_arr = _arb_vec_init(L_act);
    arb_ptr tail_arr = _arb_vec_init(L_act);
    arb_t t_cap, l1_arb, scale_an_a, E_an_a;
    arb_init(t_cap); arb_init(l1_arb); arb_init(scale_an_a); arb_init(E_an_a);
    arb_set_fmpq(l1_arb, lam1_sq, 64);

    for (slong j = 0; j < L_act; j++) {
        if (!lvl_act[j]) { arb_zero(M_arr + j); continue; }
        arb_mul(scale_an_a, min_re_an_a, l1_arb, 64);
        arb_mul_2exp_si(scale_an_a, scale_an_a, j);
        theta_shell_E_ub_arb(E_an_a, s, scale_an_a, 64);
        arb_sqr(M_arr + j, E_an_a, 64);
        arf_t ub_m; arf_init(ub_m);
        arb_get_ubound_arf(ub_m, M_arr + j, 64);
        arb_set_arf(M_arr + j, ub_m);
        arf_clear(ub_m);
    }

    arb_t pre_tail0, pre_tailz;
    arb_init(pre_tail0); arb_init(pre_tailz);
    slong jt_eff = (j_top < 1) ? 1 : j_top;
    theta_top_tail_bound_arb(pre_tail0, s, jt_eff, min_re_disk_a, nv->gap_0, lam1_sq, 64);
    if (is_shifted)
        theta_top_tail_bound_arb(pre_tailz, s, jt_eff, min_re_disk_a, nv->gap_z, lam1_sq, 64);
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
            ac_aliasing_tail_arb(tail_arr + j, M_arr + j, rho, delta, Nc, 64);
            arb_set_d(t_cap, 0.22 * 0.9375 * min_G_act[j]);
            if (!arb_lt(tail_arr + j, t_cap)) { tail_ok = 0; break; }
        }
        if (tail_ok) { N_use = Nc; break; }
    }
    arb_clear(t_cap);
    free(min_G_act);
    if (N_use < 0) {
        arb_clear(pre_tail0); arb_clear(pre_tailz);
        free(act0); if (actz) free(actz); free(lvl_act);
        _arb_vec_clear(M_arr, L_act); _arb_vec_clear(tail_arr, L_act);
        if (suggest_scale_out) *suggest_scale_out = 0.55;
        return -2;
    }

    for (slong j = 0; j < L_act; j++)
        if (lvl_act[j]) ac_aliasing_tail_arb(tail_arr + j, M_arr + j, rho, delta, N_use, P_pc);
    _arb_vec_clear(M_arr, L_act);

    for (slong i = n_cosets; i < tot_up; i++) {
        mag_zero(D_up_0 + i);
        if (is_shifted) mag_zero(D_up_z + i);
    }
    if (do_level0) {
        for (slong a = 0; a < n_cosets; a++) {
            if (!act_lvl0[a]) continue;
            mag_ptr dst_d = D_lvl0_all + a * n_cosets;
            for (slong b = 0; b < n_cosets; b++) mag_zero(dst_d + b);
        }
    }

    int use_omp = 0;
#ifdef _OPENMP
    if (omp_pool && omp_pool->max_thr > 1 && !omp_in_parallel() && n_cosets >= 8 && N_use >= 3)
        use_omp = 1;
#endif

    /* Single-wave parallel path: when ALL N_use circle points fit in ONE parallel wave
     * (N_use <= max_thr), skip the serial m_first pre-screen so accepted steps take 1 wave
     * instead of 2 waves (2x wall-time speedup!) with zero penalty on rejected steps! */
    int one_wave_omp = (use_omp && N_use <= omp_pool->max_thr);
    const slong m_first = N_use / 2;
    int ok = 1;

    if (one_wave_omp) {
#ifdef _OPENMP
        int par_ok = 1;
        slong par_evals = 0;
        #pragma omp parallel num_threads(N_use)
        {
            const int tid = omp_get_thread_num();
            ac_point_ws_t *l_ws = omp_pool->ws + tid;
            acb_ptr l_cur0 = omp_pool->cur0[tid];
            acb_ptr l_curz = is_shifted ? omp_pool->curz[tid] : NULL;
            acb_ptr l_tmp0 = omp_pool->tmp0[tid];
            acb_ptr l_tmpz = is_shifted ? omp_pool->tmpz[tid] : NULL;
            mag_ptr l_D0   = omp_pool->D_up_0[tid];
            mag_ptr l_Dz   = is_shifted ? omp_pool->D_up_z[tid] : NULL;
            mag_ptr l_Dall = omp_pool->D_lvl0[tid];

            for (slong i = n_cosets; i < tot_up; i++) {
                mag_zero(l_D0 + i);
                if (is_shifted) mag_zero(l_Dz + i);
            }
            if (do_level0) {
                for (slong a = 0; a < n_cosets; a++) {
                    if (!act_lvl0[a]) continue;
                    mag_ptr dst_d = l_Dall + a * n_cosets;
                    for (slong b = 0; b < n_cosets; b++) mag_zero(dst_d + b);
                }
            }

            acb_t l_w; acb_init(l_w);
            arb_t l_ang, l_sv, l_cv, l_r;
            arb_init(l_ang); arb_init(l_sv); arb_init(l_cv); arb_init(l_r);
            arb_set_d(l_r, rho);
            theta_doubling_stats_t l_stats = {0, 0, 0};
            slong l_evals = 0;
            int t_ok = 1;

            #pragma omp for schedule(static)
            for (slong m = 0; m < N_use; m++) {
                int cur_ok;
                #pragma omp atomic read
                cur_ok = par_ok;
                if (!cur_ok || !t_ok) continue;

                if (m == m_first && (N_use & 1) == 0) {
                    acb_sub_arb(l_w, t_0, l_r, P_pc);
                } else {
                    arb_set_si(l_ang, 2 * m);
                    arb_div_si(l_ang, l_ang, N_use, P_pc);
                    arb_sin_cos_pi(l_sv, l_cv, l_ang, P_pc);
                    arb_mul(l_cv, l_cv, l_r, P_pc);
                    arb_mul(l_sv, l_sv, l_r, P_pc);
                    acb_set_arb_arb(l_w, l_cv, l_sv);
                    acb_add(l_w, l_w, t_0, P_pc);
                }

                if (ac_stream_circle_point_all(
                        l_D0, l_Dz, l_Dall, NULL,
                        act0, actz, act_lvl0, do_level0,
                        G0_up_c, is_shifted ? Gz_up_c : NULL, G_all_c,
                        G0_up_lb, Gz_up_lb, G_all_lb,
                        l_cur0, l_curz, l_tmp0, l_tmpz,
                        lock_h0, lock_hz, l_w, nv, ctx, l_ws, pre_tail0, pre_tailz,
                        j_top, J_act_top, J_seed, P_pc, &l_stats) != 0) {
                    t_ok = 0;
                    #pragma omp atomic write
                    par_ok = 0;
                }
                l_evals++;
            }

            #pragma omp critical(ac_circle_merge)
            {
                if (t_ok && par_ok) {
                    for (slong i = n_cosets; i < tot_up; i++) {
                        mag_add(D_up_0 + i, D_up_0 + i, l_D0 + i);
                        if (is_shifted) mag_add(D_up_z + i, D_up_z + i, l_Dz + i);
                    }
                    if (do_level0) {
                        for (slong a = 0; a < n_cosets; a++) {
                            if (!act_lvl0[a]) continue;
                            slong base = a * n_cosets;
                            for (slong b = 0; b < n_cosets; b++) {
                                if (!is_shifted && ac_parity_and(a, b)) continue;
                                mag_add(D_lvl0_all + base + b, D_lvl0_all + base + b, l_Dall + base + b);
                            }
                        }
                    }
                }
                par_evals += l_evals;
                if (stats) {
                    stats->ldexp_calls += l_stats.ldexp_calls;
                    stats->fwht_calls += l_stats.fwht_calls;
                }
            }

            arb_clear(l_ang); arb_clear(l_sv); arb_clear(l_cv); arb_clear(l_r);
            acb_clear(l_w);
        }
        if (evals_io) (*evals_io) += par_evals;
        ok = par_ok;
#endif
    } else {
        /* 2. Zero-waste first point at m_first = N_use / 2 for multi-wave / sequential cases */
        acb_t w_first; arb_t r_arb;
        acb_init(w_first); arb_init(r_arb);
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

        double first_max_rel = 0.0;
        ok = (ac_stream_circle_point_all(
            D_up_0, is_shifted ? D_up_z : NULL, D_lvl0_all, &first_max_rel,
            act0, actz, act_lvl0, do_level0,
            G0_up_c, is_shifted ? Gz_up_c : NULL, G_all_c,
            G0_up_lb, Gz_up_lb, G_all_lb,
            cur_0, cur_z, tmp_G0, tmp_Gz,
            lock_h0, lock_hz, w_first, nv, ctx, ws, pre_tail0, pre_tailz,
            j_top, J_act_top, J_seed, P_pc, stats) == 0);
        if (evals_io) (*evals_io)++;
        acb_clear(w_first);

        if (!ok) {
            arb_clear(pre_tail0); arb_clear(pre_tailz); arb_clear(r_arb);
            free(act0); if (actz) free(actz); free(lvl_act);
            _arb_vec_clear(tail_arr, L_act);
            if (suggest_scale_out) *suggest_scale_out = 0.50;
            return -2;
        }

        double pred_r = ((double)(N_use - 1) * first_max_rel) / 0.9375;
        if (pred_r > 1.55) {
            double sc = 0.85 / pred_r;
            if (sc > 0.72) sc = 0.72;
            if (sc < 0.25) sc = 0.25;
            if (suggest_scale_out) *suggest_scale_out = sc;
            arb_clear(pre_tail0); arb_clear(pre_tailz); arb_clear(r_arb);
            free(act0); if (actz) free(actz); free(lvl_act);
            _arb_vec_clear(tail_arr, L_act);
            return -2;
        }

        if (use_omp) {
#ifdef _OPENMP
            int par_ok = 1;
            slong par_evals = 0;
            slong n_thr = N_use - 1;
            if (n_thr > omp_pool->max_thr) n_thr = omp_pool->max_thr;
            #pragma omp parallel num_threads(n_thr)
            {
                const int tid = omp_get_thread_num();
                ac_point_ws_t *l_ws = omp_pool->ws + tid;
                acb_ptr l_cur0 = omp_pool->cur0[tid];
                acb_ptr l_curz = is_shifted ? omp_pool->curz[tid] : NULL;
                acb_ptr l_tmp0 = omp_pool->tmp0[tid];
                acb_ptr l_tmpz = is_shifted ? omp_pool->tmpz[tid] : NULL;
                mag_ptr l_D0   = omp_pool->D_up_0[tid];
                mag_ptr l_Dz   = is_shifted ? omp_pool->D_up_z[tid] : NULL;
                mag_ptr l_Dall = omp_pool->D_lvl0[tid];

                for (slong i = n_cosets; i < tot_up; i++) {
                    mag_zero(l_D0 + i);
                    if (is_shifted) mag_zero(l_Dz + i);
                }
                if (do_level0) {
                    for (slong a = 0; a < n_cosets; a++) {
                        if (!act_lvl0[a]) continue;
                        mag_ptr dst_d = l_Dall + a * n_cosets;
                        for (slong b = 0; b < n_cosets; b++) mag_zero(dst_d + b);
                    }
                }

                acb_t l_w; acb_init(l_w);
                arb_t l_ang, l_sv, l_cv, l_r;
                arb_init(l_ang); arb_init(l_sv); arb_init(l_cv); arb_init(l_r);
                arb_set_d(l_r, rho);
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

                    arb_set_si(l_ang, 2 * m);
                    arb_div_si(l_ang, l_ang, N_use, P_pc);
                    arb_sin_cos_pi(l_sv, l_cv, l_ang, P_pc);
                    arb_mul(l_cv, l_cv, l_r, P_pc);
                    arb_mul(l_sv, l_sv, l_r, P_pc);
                    acb_set_arb_arb(l_w, l_cv, l_sv);
                    acb_add(l_w, l_w, t_0, P_pc);

                    if (ac_stream_circle_point_all(
                            l_D0, l_Dz, l_Dall, NULL,
                            act0, actz, act_lvl0, do_level0,
                            G0_up_c, is_shifted ? Gz_up_c : NULL, G_all_c,
                            G0_up_lb, Gz_up_lb, G_all_lb,
                            l_cur0, l_curz, l_tmp0, l_tmpz,
                            lock_h0, lock_hz, l_w, nv, ctx, l_ws, pre_tail0, pre_tailz,
                            j_top, J_act_top, J_seed, P_pc, &l_stats) != 0) {
                        t_ok = 0;
                        #pragma omp atomic write
                        par_ok = 0;
                    }
                    l_evals++;
                }

                #pragma omp critical(ac_circle_merge)
                {
                    if (t_ok && par_ok) {
                        for (slong i = n_cosets; i < tot_up; i++) {
                            mag_add(D_up_0 + i, D_up_0 + i, l_D0 + i);
                            if (is_shifted) mag_add(D_up_z + i, D_up_z + i, l_Dz + i);
                        }
                        if (do_level0) {
                            for (slong a = 0; a < n_cosets; a++) {
                                if (!act_lvl0[a]) continue;
                                slong base = a * n_cosets;
                                for (slong b = 0; b < n_cosets; b++) {
                                    if (!is_shifted && ac_parity_and(a, b)) continue;
                                    mag_add(D_lvl0_all + base + b, D_lvl0_all + base + b, l_Dall + base + b);
                                }
                            }
                        }
                    }
                    par_evals += l_evals;
                    if (stats) {
                        stats->ldexp_calls += l_stats.ldexp_calls;
                        stats->fwht_calls += l_stats.fwht_calls;
                    }
                }

                arb_clear(l_ang); arb_clear(l_sv); arb_clear(l_cv); arb_clear(l_r);
                acb_clear(l_w);
            }
            if (evals_io) (*evals_io) += par_evals;
            ok = par_ok;
#endif
        } else {
            acb_t w_m; acb_init(w_m);
            arb_t ang, sv, cv;
            arb_init(ang); arb_init(sv); arb_init(cv);

            for (slong m = 0; m < N_use && ok; m++) {
                if (m == m_first) continue;
                arb_set_si(ang, 2 * m);
                arb_div_si(ang, ang, N_use, P_pc);
                arb_sin_cos_pi(sv, cv, ang, P_pc);
                arb_mul(cv, cv, r_arb, P_pc);
                arb_mul(sv, sv, r_arb, P_pc);
                acb_set_arb_arb(w_m, cv, sv);
                acb_add(w_m, w_m, t_0, P_pc);

                if (ac_stream_circle_point_all(
                        D_up_0, is_shifted ? D_up_z : NULL, D_lvl0_all, NULL,
                        act0, actz, act_lvl0, do_level0,
                        G0_up_c, is_shifted ? Gz_up_c : NULL, G_all_c,
                        G0_up_lb, Gz_up_lb, G_all_lb,
                        cur_0, cur_z, tmp_G0, tmp_Gz,
                        lock_h0, lock_hz, w_m, nv, ctx, ws, pre_tail0, pre_tailz,
                        j_top, J_act_top, J_seed, P_pc, stats) != 0) {
                    ok = 0; break;
                }
                if (evals_io) (*evals_io)++;
            }

            arb_clear(ang); arb_clear(sv); arb_clear(cv);
            acb_clear(w_m);
        }
        arb_clear(r_arb);
    }

    arb_clear(pre_tail0); arb_clear(pre_tailz);
    if (!ok) {
        free(act0); if (actz) free(actz); free(lvl_act);
        _arb_vec_clear(tail_arr, L_act);
        return -1;
    }

    /* 4. Strict full-P_pc outward-rounded verification across ALL active levels and active rows! */
    arb_t coeff, omg, d_tmp, lhs_b, rhs_b, abs_c, rat_b;
    arb_init(coeff); arb_init(omg); arb_init(d_tmp);
    arb_init(lhs_b); arb_init(rhs_b); arb_init(abs_c); arb_init(rat_b);
    arb_set_si(coeff, N_use - 1); arb_div_si(coeff, coeff, N_use, P_pc);
    arb_set_si(omg, 15); arb_mul_2exp_si(omg, omg, -4);

    double step_max_r = 0.0;
    double fail_max_r = 0.0;
    arf_t ub; arf_init(ub);

    for (slong l = J_act_top; l >= 1 && ok; l--) {
        if (!lvl_act[l]) continue;
        slong off = l * n_cosets;
        for (slong a = 0; a < n_cosets; a++) {
            if (act0[off + a]) {
                ac_arb_set_mag(d_tmp, D_up_0 + off + a);
                arb_mul(lhs_b, d_tmp, coeff, P_pc);
                arb_add(lhs_b, lhs_b, tail_arr + l, P_pc);
                acb_abs(abs_c, G0_up_c + off + a, P_pc);
                arb_mul(rhs_b, abs_c, omg, P_pc);
                arb_div(rat_b, lhs_b, rhs_b, 64);
                arb_get_ubound_arf(ub, rat_b, 64);
                double rd = arf_get_d(ub, ARF_RND_UP);
                if (!arb_lt(lhs_b, rhs_b)) { ok = 0; fail_max_r = rd; break; }
                if (rd > step_max_r) step_max_r = rd;
                if (max_ratio_io && rd > *max_ratio_io) *max_ratio_io = rd;
            }
            if (is_shifted && actz[off + a]) {
                ac_arb_set_mag(d_tmp, D_up_z + off + a);
                arb_mul(lhs_b, d_tmp, coeff, P_pc);
                arb_add(lhs_b, lhs_b, tail_arr + l, P_pc);
                acb_abs(abs_c, Gz_up_c + off + a, P_pc);
                arb_mul(rhs_b, abs_c, omg, P_pc);
                arb_div(rat_b, lhs_b, rhs_b, 64);
                arb_get_ubound_arf(ub, rat_b, 64);
                double rd = arf_get_d(ub, ARF_RND_UP);
                if (!arb_lt(lhs_b, rhs_b)) { ok = 0; fail_max_r = rd; break; }
                if (rd > step_max_r) step_max_r = rd;
                if (max_ratio_io && rd > *max_ratio_io) *max_ratio_io = rd;
            }
        }
    }

    if (ok && do_level0) {
        mag_t coeff_m, omg_m, tail0_m, lhs_m, rhs_m, abs_ml;
        mag_init(coeff_m); mag_init(omg_m); mag_init(tail0_m);
        mag_init(lhs_m); mag_init(rhs_m); mag_init(abs_ml);
        arb_get_mag(coeff_m, coeff);
        mag_set_ui_2exp_si(omg_m, 15, -4);
        arb_get_mag(tail0_m, tail_arr + 0);

        for (slong a = 0; a < n_cosets && ok; a++) {
            if (!act_lvl0[a]) continue;
            slong base = a * n_cosets;
            for (slong b = 0; b < n_cosets; b++) {
                if (!is_shifted && ac_parity_and(a, b)) continue;
                slong idx = base + b;
                if (!acb_is_finite(G_all_c + idx)) { ok = 0; break; }
                mag_mul(lhs_m, D_lvl0_all + idx, coeff_m);
                mag_add(lhs_m, lhs_m, tail0_m);
                acb_get_mag_lower(abs_ml, G_all_c + idx);
                mag_mul_lower(rhs_m, abs_ml, omg_m);
                if (mag_is_finite(lhs_m) && mag_cmp(lhs_m, rhs_m) < 0) {
                    double rhs_d = ac_mag_to_d_down(rhs_m);
                    double rd = (rhs_d > 0.0) ? (mag_get_d(lhs_m) / rhs_d) : 1.0;
                    if (rd > step_max_r) step_max_r = rd;
                    if (max_ratio_io && rd > *max_ratio_io) *max_ratio_io = rd;
                    continue;
                }
                ac_arb_set_mag(d_tmp, D_lvl0_all + idx);
                arb_mul(lhs_b, d_tmp, coeff, P_pc);
                arb_add(lhs_b, lhs_b, tail_arr + 0, P_pc);
                acb_abs(abs_c, G_all_c + idx, P_pc);
                arb_mul(rhs_b, abs_c, omg, P_pc);
                arb_div(rat_b, lhs_b, rhs_b, 64);
                arb_get_ubound_arf(ub, rat_b, 64);
                double rd = arf_get_d(ub, ARF_RND_UP);
                if (!arb_lt(lhs_b, rhs_b)) { ok = 0; fail_max_r = rd; break; }
                if (rd > step_max_r) step_max_r = rd;
                if (max_ratio_io && rd > *max_ratio_io) *max_ratio_io = rd;
            }
        }
        mag_clear(coeff_m); mag_clear(omg_m); mag_clear(tail0_m);
        mag_clear(lhs_m); mag_clear(rhs_m); mag_clear(abs_ml);
    }

    free(act0); if (actz) free(actz); free(lvl_act);
    arf_clear(ub);
    arb_clear(coeff); arb_clear(omg); arb_clear(d_tmp);
    arb_clear(lhs_b); arb_clear(rhs_b); arb_clear(abs_c); arb_clear(rat_b);
    _arb_vec_clear(tail_arr, L_act);
    (void)n_all;

    if (ok) {
        if (step_ratio_out) *step_ratio_out = step_max_r;
        return 0;
    }
    if (one_wave_omp && fail_max_r > 1.0 && isfinite(fail_max_r)) {
        double sc = 0.85 / fail_max_r;
        if (sc > 0.72) sc = 0.72;
        if (sc < 0.25) sc = 0.25;
        if (suggest_scale_out) *suggest_scale_out = sc;
        return -2;
    }
    return -1;
}

static int ac_walk_segment(
    acb_ptr hints_0, acb_ptr hints_z, acb_ptr hints_all,
    acb_ptr next_h0, acb_ptr next_hz, acb_ptr next_hall,
    acb_ptr G0_up_c, acb_ptr Gz_up_c, acb_ptr G_all_c,
    double *G0_up_lb, double *Gz_up_lb, double *G_all_lb,
    acb_ptr cur_0, acb_ptr cur_z, acb_ptr tmp_G0, acb_ptr tmp_Gz,
    mag_ptr D_up_0, mag_ptr D_up_z, mag_ptr D_lvl0_all,
    const acb_t tau_start, const acb_t tau_end,
    const fmpq_t lam1_sq,
    const theta_node_voronoi_t *nv,
    const ac_fast_ctx_t *ctx,
    ac_point_ws_t *ws,
    ac_omp_pool_t *omp_pool,
    slong J_seed, slong J_init, slong P_pc,
    slong *K_io, slong *evals_io, double *max_ratio_io,
    theta_doubling_stats_t *stats)
{
    const slong n_cosets = nv->n_cosets;
    const slong n_all = n_cosets * n_cosets;
    const slong h_len = (J_seed + 1) * n_cosets;
    const int is_shifted = (hints_z != NULL);

    const slong prec_geom = (P_pc > 128) ? P_pc : 128;

    /* Only skip the walk when start and end are identical. */
    if (acb_equal(tau_start, tau_end))
        return 0;

    acb_t t_cur, t_nxt, rem_vec, step_vec;
    acb_init(t_cur); acb_init(t_nxt); acb_init(rem_vec); acb_init(step_vec);
    acb_set(t_cur, tau_start);

    arb_t rem_a, frac_a; arb_init(rem_a); arb_init(frac_a);

    uint8_t *center_row_valid = (uint8_t *)calloc((size_t)n_cosets, sizeof(uint8_t));
    uint8_t *nxt_row_mask     = (uint8_t *)calloc((size_t)n_cosets, sizeof(uint8_t));
    if (!center_row_valid || !nxt_row_mask) {
        free(center_row_valid); free(nxt_row_mask);
        acb_clear(t_cur); acb_clear(t_nxt); acb_clear(rem_vec); acb_clear(step_vec);
        arb_clear(rem_a); arb_clear(frac_a);
        return -1;
    }
    int carry_valid = 0;
    slong carry_J_act = -1;

    double rho_hint_frac = 0.32;
    slong seg_steps = 0;
    int seg_ok = 1;
    int reached_end = 0;

    while (!reached_end && seg_ok) {
        if (acb_equal(t_cur, tau_end)) { reached_end = 1; break; }
        if (seg_steps >= 2048) { seg_ok = 0; break; }

        /* Compute exact remaining vector and outward upper bound on |tau_end - t_cur|
         * directly in high-precision Arb (no total_len cancellation). */
        acb_sub(rem_vec, tau_end, t_cur, prec_geom);
        acb_abs(rem_a, rem_vec, prec_geom);
        arf_t ub_rem; arf_init(ub_rem);
        arb_get_ubound_arf(ub_rem, rem_a, 64);
        double rem_len = arf_get_d(ub_rem, ARF_RND_UP);
        arf_clear(ub_rem);
        if (!isfinite(rem_len) || !(rem_len > 0.0)) { seg_ok = 0; break; }

        arf_t lb_re; arf_init(lb_re);
        arb_get_lbound_arf(lb_re, acb_realref(t_cur), 64);
        double t0_re = arf_get_d(lb_re, ARF_RND_DOWN);
        arf_clear(lb_re);
        if (t0_re <= 0.05) { seg_ok = 0; break; }

        double rho_max = 0.35 * t0_re;
        double rho = fmin(rho_max, rho_hint_frac * t0_re);
        if (rho > 1.05 * rem_len) rho = fmin(rho_max, 1.05 * rem_len);
        if (rho < 1e-9 * t0_re) { seg_ok = 0; break; }

        double min_re = t0_re - rho;
        arb_t mrd_a, sc_top; arb_init(mrd_a); arb_init(sc_top);
        arb_set_d(mrd_a, min_re > 1e-12 ? min_re : 1e-12);
        slong j_top = J_init;
        for (slong jt = 1; jt <= J_init; jt++) {
            arb_mul_2exp_si(sc_top, mrd_a, jt);
            if (arb_ge(sc_top, ctx->S_top_thresh)) { j_top = jt; break; }
        }
        if (j_top < 1) j_top = 1;

        int certified = 0;
        double step_ratio = 0.80;

        for (int b_try = 0; b_try < 28 && !certified; b_try++) {
            if (rho < 1e-8 * t0_re) break;
            double suggest_sc = 0.55;
            int rc = ac_certify_single_circle(
                &step_ratio, &suggest_sc, t_cur, t0_re, rho,
                hints_0, hints_z, hints_all,
                G0_up_c, Gz_up_c, G_all_c, G0_up_lb, Gz_up_lb, G_all_lb,
                &carry_valid, center_row_valid, &carry_J_act,
                cur_0, cur_z, tmp_G0, tmp_Gz,
                D_up_0, D_up_z, D_lvl0_all, lam1_sq, nv, ctx, ws, omp_pool,
                j_top, J_seed, P_pc, evals_io, max_ratio_io, stats);
            if (rc == 0) { certified = 1; break; }
            rho *= (rc == -2) ? suggest_sc : 0.60;
            min_re = t0_re - rho;
            arb_set_d(mrd_a, min_re > 1e-12 ? min_re : 1e-12);
            j_top = J_init;
            for (slong jt = 1; jt <= J_init; jt++) {
                arb_mul_2exp_si(sc_top, mrd_a, jt);
                if (arb_ge(sc_top, ctx->S_top_thresh)) { j_top = jt; break; }
            }
            if (j_top < 1) j_top = 1;
        }
        arb_clear(mrd_a); arb_clear(sc_top);

        if (!certified) { seg_ok = 0; break; }

        /* Explicit Arb disk containment check: |t_nxt - t_cur| <= rho.
         * Step directly from t_cur toward tau_end; only set is_final_step when
         * the exact endpoint tau_end is certified inside the closed disk. */
        int is_final_step = 0;
        {
            acb_t diff_step;
            arb_t dist_step, rho_chk;
            acb_init(diff_step); arb_init(dist_step); arb_init(rho_chk);
            arb_set_d(rho_chk, rho);

            int placed = 0;
            if (arb_le(rem_a, rho_chk)) {
                acb_set(t_nxt, tau_end);
                acb_sub(diff_step, t_nxt, t_cur, prec_geom);
                acb_abs(dist_step, diff_step, prec_geom);
                if (arb_le(dist_step, rho_chk)) {
                    is_final_step = 1;
                    placed = 1;
                }
            }
            if (!placed) {
                double frac_scale = 0.98;
                for (int ftry = 0; ftry < 8 && !placed; ftry++) {
                    double frac_d = (frac_scale * rho) / rem_len;
                    if (!(frac_d > 0.0) || !isfinite(frac_d)) break;
                    if (frac_d >= 1.0) frac_d = 0.95;
                    arb_set_d(frac_a, frac_d);
                    acb_mul_arb(step_vec, rem_vec, frac_a, prec_geom);
                    acb_add(t_nxt, t_cur, step_vec, prec_geom);
                    /* Keep t_nxt exact midpoint ball so repeated steps do not inflate radius */
                    mag_zero(arb_radref(acb_realref(t_nxt)));
                    mag_zero(arb_radref(acb_imagref(t_nxt)));
                    if (acb_equal(t_nxt, t_cur)) {
                        frac_scale *= 0.5;
                        continue;
                    }
                    acb_sub(diff_step, t_nxt, t_cur, prec_geom);
                    acb_abs(dist_step, diff_step, prec_geom);
                    if (arb_le(dist_step, rho_chk)) {
                        placed = 1;
                    } else {
                        frac_scale *= 0.5;
                    }
                }
            }
            acb_clear(diff_step); arb_clear(dist_step); arb_clear(rho_chk);
            if (!placed) { seg_ok = 0; break; }
        }

        /* Compute conservative next-step active mask at 0.64 * Re(t_nxt):
         * - Skips constant-disk rows on intermediate step advances (95% less serial Level-0 work!)
         * - Simultaneously caches G0_up_c / Gz_up_c / G_all_c directly for next step's center
         *   (eliminates 100% of duplicate center evaluations across steps!).
         * - On the final step (certified arrival at tau_end), evaluates ALL rows for exact endpoint hints. */
        slong nxt_J_act = -1;
        int nxt_need_lvl0 = is_final_step;
        if (!is_final_step) {
            arb_t nxt_min_re, sc_n;
            arb_init(nxt_min_re); arb_init(sc_n);
            arb_set_d(sc_n, 0.64);
            arb_mul(nxt_min_re, acb_realref(t_nxt), sc_n, 64);
            for (slong j = J_seed; j >= 0; j--) {
                arb_mul_2exp_si(sc_n, nxt_min_re, j);
                if (!arb_ge(sc_n, ctx->S_thresh_max)) { nxt_J_act = j; break; }
            }
            arb_srcptr st0 = is_shifted ? ctx->S_thresh_z : ctx->S_thresh_0;
            for (slong a = 0; a < n_cosets; a++) {
                if (!arb_ge(nxt_min_re, st0 + a)) {
                    nxt_row_mask[a] = 1;
                    nxt_need_lvl0 = 1;
                } else {
                    nxt_row_mask[a] = 0;
                }
            }
            arb_clear(nxt_min_re); arb_clear(sc_n);
        } else {
            for (slong a = 0; a < n_cosets; a++) nxt_row_mask[a] = 1;
        }
        slong save_J_act = (nxt_J_act < j_top) ? nxt_J_act : (j_top - 1);

        if (ac_eval_point_all(
                (!is_final_step && save_J_act >= 1) ? G0_up_c : NULL,
                (!is_final_step && save_J_act >= 1 && is_shifted) ? Gz_up_c : NULL,
                (!is_final_step && nxt_need_lvl0) ? G_all_c : NULL,
                next_h0, is_shifted ? next_hz : NULL, next_hall,
                is_final_step ? NULL : nxt_row_mask,
                cur_0, cur_z, tmp_G0, tmp_Gz,
                hints_0, hints_z, hints_all, t_nxt, lam1_sq, nv, ctx, ws,
                j_top, (save_J_act >= 1) ? save_J_act : 0, J_seed, P_pc, nxt_need_lvl0, stats) != 0) {
            seg_ok = 0; break;
        }
        if (evals_io) (*evals_io)++;

        _acb_vec_set(hints_0, next_h0, h_len);
        if (is_shifted) _acb_vec_set(hints_z, next_hz, h_len);
        if (is_final_step) {
            _acb_vec_set(hints_all, next_hall, n_all);
            carry_valid = 0;
            carry_J_act = -1;
            memset(center_row_valid, 0, (size_t)n_cosets);
        } else {
            mag_t ml; mag_init(ml);
            if (save_J_act >= 1) {
                for (slong j = 1; j <= save_J_act; j++) {
                    slong off = j * n_cosets;
                    for (slong a = 0; a < n_cosets; a++) {
                        acb_get_mag_lower(ml, G0_up_c + off + a);
                        G0_up_lb[off + a] = ac_mag_to_d_down(ml);
                        if (is_shifted) {
                            acb_get_mag_lower(ml, Gz_up_c + off + a);
                            Gz_up_lb[off + a] = ac_mag_to_d_down(ml);
                        }
                    }
                }
            }
            for (slong a = 0; a < n_cosets; a++) {
                if (nxt_row_mask[a]) {
                    slong base = a * n_cosets;
                    _acb_vec_set(hints_all + base, next_hall + base, n_cosets);
                    for (slong b = 0; b < n_cosets; b++) {
                        if (!is_shifted && ac_parity_and(a, b)) { G_all_lb[base + b] = 0.0; continue; }
                        acb_get_mag_lower(ml, G_all_c + base + b);
                        G_all_lb[base + b] = ac_mag_to_d_down(ml);
                    }
                    center_row_valid[a] = 1;
                } else {
                    center_row_valid[a] = 0;
                }
            }
            mag_clear(ml);
            carry_valid = (save_J_act >= 0 || nxt_need_lvl0);
            carry_J_act = (save_J_act >= 0) ? save_J_act : 0;
        }

        acb_set(t_cur, t_nxt);
        seg_steps++;
        if (K_io) (*K_io)++;
        if (is_final_step && acb_equal(t_cur, tau_end))
            reached_end = 1;

        double ctrl = (step_ratio > 0.08) ? (0.82 / step_ratio) : 1.50;
        if (ctrl > 1.45) ctrl = 1.45;
        if (ctrl < 0.72) ctrl = 0.72;
        rho_hint_frac = fmin(0.35, (rho / t0_re) * ctrl);
    }

    if (!reached_end || !acb_equal(t_cur, tau_end))
        seg_ok = 0;

    free(center_row_valid);
    free(nxt_row_mask);
    acb_clear(t_cur); acb_clear(t_nxt); acb_clear(rem_vec); acb_clear(step_vec);
    arb_clear(rem_a); arb_clear(frac_a);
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
    (void)L_bits; (void)B_bits;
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
    double *G0_up_lb = (double *)calloc((size_t)h_len, sizeof(double));
    double *Gz_up_lb = is_shifted ? (double *)calloc((size_t)h_len, sizeof(double)) : NULL;
    double *G_all_lb = (double *)calloc((size_t)n_all, sizeof(double));
    if (!G0_up_lb || (is_shifted && !Gz_up_lb) || !G_all_lb) {
        free(G0_up_lb); free(Gz_up_lb); free(G_all_lb);
        _acb_vec_clear(hints_0, h_len); if (hints_z) _acb_vec_clear(hints_z, h_len); _acb_vec_clear(hints_all, n_all);
        _acb_vec_clear(next_h0, h_len); if (next_hz) _acb_vec_clear(next_hz, h_len); _acb_vec_clear(next_hall, n_all);
        _acb_vec_clear(bak_h0, h_len);  if (bak_hz)  _acb_vec_clear(bak_hz, h_len);  _acb_vec_clear(bak_hall, n_all);
        _acb_vec_clear(G0_up_c, h_len); if (Gz_up_c) _acb_vec_clear(Gz_up_c, h_len); _acb_vec_clear(G_all_c, n_all);
        return -1;
    }
    acb_ptr cur_0   = _acb_vec_init(n_cosets);
    acb_ptr cur_z   = is_shifted ? _acb_vec_init(n_cosets) : NULL;
    acb_ptr tmp_G0  = _acb_vec_init(n_cosets);
    acb_ptr tmp_Gz  = is_shifted ? _acb_vec_init(n_cosets) : NULL;
    mag_ptr D_up_0  = ac_mag_vec_init(h_len);
    mag_ptr D_up_z  = is_shifted ? ac_mag_vec_init(h_len) : NULL;
    mag_ptr D_lvl0  = ac_mag_vec_init(n_all);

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

    /* Certify initial seed tail < 1/8 at t_start in pure Arb, then tighten by halving */
    int seed_certified = 0;
    {
        arb_t tail_seed, lim_seed, half_ts, one_a;
        arb_init(tail_seed); arb_init(lim_seed); arb_init(half_ts); arb_init(one_a);
        arb_set_si(lim_seed, 1); arb_mul_2exp_si(lim_seed, lim_seed, -3);
        arb_one(one_a);
        for (int s_bump = 0; s_bump < 64; s_bump++) {
            theta_top_tail_bound_arb(tail_seed, s, 0, acb_realref(t_start), nv->gap_0, lam1_sq, 96);
            int seed_ok = arb_lt(tail_seed, lim_seed);
            if (seed_ok && is_shifted) {
                theta_top_tail_bound_arb(tail_seed, s, 0, acb_realref(t_start), nv->gap_z, lam1_sq, 96);
                seed_ok = arb_lt(tail_seed, lim_seed);
            }
            if (seed_ok) { seed_certified = 1; break; }
            acb_mul_2exp_si(t_start, t_start, 1);
        }
        for (int s_sh = 0; seed_certified && s_sh < 16; s_sh++) {
            arb_mul_2exp_si(half_ts, acb_realref(t_start), -1);
            if (!arb_ge(half_ts, one_a)) break;
            theta_top_tail_bound_arb(tail_seed, s, 0, half_ts, nv->gap_0, lam1_sq, 96);
            int seed_ok = arb_lt(tail_seed, lim_seed);
            if (seed_ok && is_shifted) {
                theta_top_tail_bound_arb(tail_seed, s, 0, half_ts, nv->gap_z, lam1_sq, 96);
                seed_ok = arb_lt(tail_seed, lim_seed);
            }
            if (!seed_ok) break;
            acb_mul_2exp_si(t_start, t_start, -1);
        }
        arb_clear(tail_seed); arb_clear(lim_seed); arb_clear(half_ts); arb_clear(one_a);
    }

    double tau_0_d = arf_get_d(arb_midref(acb_realref(t_start)), ARF_RND_NEAR);
    if (tau_0_d < 1.0) tau_0_d = 1.0;

    ac_fast_ctx_t ctx;
    ac_point_ws_t ws;
    ac_omp_pool_t omp_pool;
    ac_fast_ctx_init(&ctx, nv, qX0, qXz, lam1_sq, is_shifted, J_init, P_pc, tau_0_d);
    ac_point_ws_init(&ws, n_cosets, ctx.J_cap, is_shifted);
    slong pool_thr = 0;
#ifdef _OPENMP
    if (!omp_in_parallel() && n_cosets >= 8 && omp_get_max_threads() > 1) {
        pool_thr = omp_get_max_threads();
        if (pool_thr > 16) pool_thr = 16;
    }
#endif
    ac_omp_pool_init(&omp_pool, pool_thr, n_cosets, ctx.J_cap, h_len, is_shifted);

    slong K_steps = 0, evals = 0;
    double max_ratio = 0.0;

    int ok = seed_certified && (ac_walk_segment(
        hints_0, hints_z, hints_all, next_h0, next_hz, next_hall,
        G0_up_c, Gz_up_c, G_all_c, G0_up_lb, Gz_up_lb, G_all_lb,
        cur_0, cur_z, tmp_G0, tmp_Gz, D_up_0, D_up_z, D_lvl0,
        t_start, t_end, lam1_sq, nv, &ctx, &ws, &omp_pool,
        J_seed, J_init, P_pc, &K_steps, &evals, &max_ratio, stats) == 0);

    if (seed_certified && !ok) {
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
                    G0_up_c, Gz_up_c, G_all_c, G0_up_lb, Gz_up_lb, G_all_lb,
                    cur_0, cur_z, tmp_G0, tmp_Gz, D_up_0, D_up_z, D_lvl0,
                    t_start, t_mid, lam1_sq, nv, &ctx, &ws, &omp_pool,
                    J_seed, J_init, P_pc, &K_steps, &evals, &max_ratio, stats) == 0) {
                if (ac_walk_segment(
                        hints_0, hints_z, hints_all, next_h0, next_hz, next_hall,
                        G0_up_c, Gz_up_c, G_all_c, G0_up_lb, Gz_up_lb, G_all_lb,
                        cur_0, cur_z, tmp_G0, tmp_Gz, D_up_0, D_up_z, D_lvl0,
                        t_mid, t_end, lam1_sq, nv, &ctx, &ws, &omp_pool,
                        J_seed, J_init, P_pc, &K_steps, &evals, &max_ratio, stats) == 0) {
                    ok = 1;
                }
            }
        }
    }

    if (getenv("THETA_DEBUG")) {
        fprintf(stderr, "[DBG ac_s1] s=%ld sh=%d P=%ld J_seed=%ld J_init=%ld tau0=%.1f K=%ld evals=%ld ok=%d max_r=%.3f\n",
                s, is_shifted, P_pc, J_seed, J_init, tau_0_d, K_steps, evals, ok, max_ratio);
        fflush(stderr);
    }

    ac_omp_pool_clear(&omp_pool);
    ac_point_ws_clear(&ws);
    ac_fast_ctx_clear(&ctx);
    acb_clear(t_start); acb_clear(t_end); acb_clear(t_mid);

    if (ok) {
        _acb_vec_set(hints_0_out, hints_0, h_len);
        if (is_shifted) _acb_vec_set(hints_z_out, hints_z, h_len);
        _acb_vec_set(hints_all_out, hints_all, n_all);
    }

    if (cert != NULL) {
        size_t limbs = (size_t)((P_pc + 63) / 64);
        size_t acb_bytes = sizeof(acb_struct) + 2 * limbs * sizeof(mp_limb_t);
        cert->inv3_certified = ok;
        cert->K_steps = K_steps;
        cert->J_seed = J_seed;
        cert->J_init = J_init;
        cert->P_sign = P_pc;
        cert->d_ord = 1;
        cert->N_fft = 1;
        cert->arc_evals = evals;
        cert->stage1_buf_bytes = (size_t)n_all * (acb_bytes + sizeof(mag_struct))
                               + (size_t)h_len * sizeof(mag_struct);
        cert->max_bh_ratio = max_ratio;
        cert->max_step_ratio = max_ratio;
    }

    _acb_vec_clear(hints_0, h_len); _acb_vec_clear(next_h0, h_len); _acb_vec_clear(bak_h0, h_len);
    _acb_vec_clear(hints_all, n_all); _acb_vec_clear(next_hall, n_all); _acb_vec_clear(bak_hall, n_all);
    _acb_vec_clear(G0_up_c, h_len);
    _acb_vec_clear(G_all_c, n_all);
    free(G0_up_lb); free(G_all_lb);
    _acb_vec_clear(cur_0, n_cosets); _acb_vec_clear(tmp_G0, n_cosets);
    ac_mag_vec_clear(D_up_0, h_len); ac_mag_vec_clear(D_lvl0, n_all);
    if (is_shifted) {
        _acb_vec_clear(hints_z, h_len); _acb_vec_clear(next_hz, h_len); _acb_vec_clear(bak_hz, h_len);
        _acb_vec_clear(Gz_up_c, h_len);
        free(Gz_up_lb);
        _acb_vec_clear(cur_z, n_cosets); _acb_vec_clear(tmp_Gz, n_cosets);
        ac_mag_vec_clear(D_up_z, h_len);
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
int theta_all_chars_finalize_output(
    theta_all_output_t *out,
    acb_srcptr g_red_all,
    const theta_stage0_t *st,
    const arb_t cheb_err_ub,
    slong P_hi,
    slong B_target)
{
    const slong s = st->s;
    const slong n_cosets = st->n_cosets;
    if (n_cosets <= 0) return -1;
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
    if (!b_orig_to_red || !rb_parity_mask) {
        free(b_orig_to_red); free(rb_parity_mask);
        _arb_vec_clear(damp_vec, n_cosets);
        arb_clear(pi_val); arb_clear(d_arb); arb_clear(damp);
        acb_clear(phi_qp);
        return -1;
    }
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

            if (!acb_is_finite(out->g_all + dst) || !acb_is_finite(out->theta_tilde_all + dst)) {
                prec_ok = 0;
                continue;
            }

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

static int ac_certify_J_seed_arb(
    slong *J_seed_io,
    slong s,
    const fmpq_t gap_0,
    const fmpq_t gap_z,
    const fmpq_t lam1_sq,
    int is_shifted)
{
    arb_t tau_lb, tc, lim;
    arb_init(tau_lb); arb_init(tc); arb_init(lim);
    arb_set_si(tau_lb, 1); arb_mul_2exp_si(tau_lb, tau_lb, -1); /* tau = 0.5 */
    arb_set_si(lim, 1);    arb_mul_2exp_si(lim, lim, -3);       /* 1/8 */
    slong J = *J_seed_io;
    if (J < 1) J = 1;
    int ok = 0;
    for (int it = 0; it < 64 && J <= 512; it++) {
        theta_top_tail_bound_arb(tc, s, J + 1, tau_lb, gap_0, lam1_sq, 96);
        int g_ok = arb_lt(tc, lim);
        if (g_ok && is_shifted) {
            theta_top_tail_bound_arb(tc, s, J + 1, tau_lb, gap_z, lam1_sq, 96);
            g_ok = arb_lt(tc, lim);
        }
        if (g_ok) { ok = 1; break; }
        J++;
    }
    arb_clear(tau_lb); arb_clear(tc); arb_clear(lim);
    if (!ok) return -1;
    *J_seed_io = J;
    return 0;
}

/* ============================================================================
 * Public Certified O~(4^s) All-Characteristics Solver
 * ============================================================================ */

int theta_solve_all_chars(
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

    double t_all_start = ac_now_ms();
    theta_opts_t opts;
    if (opts_in != NULL) opts = *opts_in;
    else theta_opts_default(&opts);

    if (opts.num_threads < 0 || opts.num_threads > THETA_MAX_THREADS) return -1;
    if (opts.voronoi_backend < VORONOI_AUTO || opts.voronoi_backend > VORONOI_MV13) return -1;
    switch (opts.mode) {
    case THETA_MODE_ADAPTIVE_CERT:
    case THETA_MODE_STRICT_DAG:
    case THETA_MODE_DIRECT_TIEFREE:
    case THETA_MODE_KRONECKER_DET:
    case THETA_MODE_STREAM_PC:
    case THETA_MODE_CIRCLE_FFT:
    case THETA_MODE_CIRCLE_FFT_DIRECT:
    case THETA_MODE_AUX_SHIFT:
        break;
    default:
        return -1;
    }

#ifdef _OPENMP
    if (opts.num_threads > 0) omp_set_num_threads(opts.num_threads);
#endif

    if (opts.mode == THETA_MODE_AUX_SHIFT) {
        return theta_solve_aux_shift_all_chars(out, in, &opts);
    }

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
                if (ac_certify_J_seed_arb(&J_seed, s, nv.gap_0, nv.gap_z, st.lam1_sq, is_shifted) != 0)
                    J_seed = -1;
            if (J_seed >= 1) {
                slong dmax_bits = 0;
                if (!fmpq_is_zero(nv.d_max_0)) {
                    slong b = (slong)fmpz_bits(fmpq_numref(nv.d_max_0)) - (slong)fmpz_bits(fmpq_denref(nv.d_max_0)) + 2;
                    if (b > dmax_bits) dmax_bits = b;
                }
                if (is_shifted && !fmpq_is_zero(nv.d_max_z)) {
                    slong b = (slong)fmpz_bits(fmpq_numref(nv.d_max_z)) - (slong)fmpz_bits(fmpq_denref(nv.d_max_z)) + 2;
                    if (b > dmax_bits) dmax_bits = b;
                }
                slong P_sign = (dmax_bits <= 8 && J_seed <= 16) ? 64 : (dmax_bits + 2 * J_seed + 64);
                if (P_sign < 64) P_sign = 64;

                theta_stage1_cert_t cert;
                memset(&cert, 0, sizeof(cert));
                theta_doubling_stats_t dbl_stats = {0, 0, 0};
                int s1_ok = 0;

                acb_ptr h0 = _acb_vec_init((J_seed + 1) * n_cosets);
                acb_ptr hz = is_shifted ? _acb_vec_init((J_seed + 1) * n_cosets) : NULL;
                acb_ptr hall = _acb_vec_init(n_all);

                for (int esc = 0; esc < 3; esc++) {
                    slong J_init = (slong)ceil(log2(fmax(2.0, 0.26 * (double)(P_sign + s + 24) / gap_d)));
                    if (J_init <= J_seed) J_init = J_seed + 1;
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
                            if (theta_all_chars_finalize_output(out, g_red_all, &st, NULL, P_hi, B) == 0) {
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
        }
        theta_node_voronoi_clear(&nv);

        /* 1b. Hybrid canonical M = 1 fallback: Alg. A.5 + Level-0 FWHT in O~(4^s poly(L) M(B) log B)
         *     for tied, vanishing, and odd-characteristic inputs (zero Chebyshev!). */
        if (opts.mode != THETA_MODE_ADAPTIVE_CERT &&
            opts.mode != THETA_MODE_STRICT_DAG &&
            opts.mode != THETA_MODE_CIRCLE_FFT) {
            theta_stage0_clear(&st);
            if (theta_solve_aux_shift_all_chars(out, in, &opts) == 0) {
                return 0;
            }
            theta_stage0_init(&st, s);
            if (theta_stage0_prepare(&st, in, 0) != 0) {
                theta_stage0_clear(&st);
                return -1;
            }
        }
    }

    /* 2. Full Perturbed Chebyshev All-4^s Las Vegas Loop (handles ties & odd-char killers!) */
    slong B_draw = 64 + 4 * s + (slong)ceil(log2((double)(B + 16)));
    slong P_hi = B + 12 * s + 192;

    theta_params_t pm;
    theta_params_init(&pm);
    if (theta_params_build(&pm, s, B, st.mu_sq, B_draw, P_hi) != 0) {
        theta_params_clear(&pm);
        theta_stage0_clear(&st);
        return -1;
    }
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
            if (ac_certify_J_seed_arb(&J_seed, s, nv.gap_0, nv.gap_z, st.lam1_sq, is_shifted) != 0) {
                #pragma omp atomic write
                trial_ok = 0;
                theta_node_voronoi_clear(&nv);
                goto node_done;
            }
            slong dmax_bits = 0;
            if (!fmpq_is_zero(nv.d_max_0)) {
                slong b = (slong)fmpz_bits(fmpq_numref(nv.d_max_0)) - (slong)fmpz_bits(fmpq_denref(nv.d_max_0)) + 2;
                if (b > dmax_bits) dmax_bits = b;
            }
            if (is_shifted && !fmpq_is_zero(nv.d_max_z)) {
                slong b = (slong)fmpz_bits(fmpq_numref(nv.d_max_z)) - (slong)fmpz_bits(fmpq_denref(nv.d_max_z)) + 2;
                if (b > dmax_bits) dmax_bits = b;
            }
            slong P_sign = (dmax_bits <= 8 && J_seed <= 16) ? 64 : (dmax_bits + 2 * J_seed + 64);
            if (P_sign < 64) P_sign = 64;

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
                if (J_init <= J_seed) J_init = J_seed + 1;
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
            if (pm.P_hi < P_interp) {
                if (theta_params_build(&pm, s, B, st.mu_sq, B_draw, P_interp) != 0) {
                    trial_ok = 0;
                }
            }
            if (trial_ok) {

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

            if (theta_all_chars_finalize_output(out, g_interp_all, &st, pm.cheb_err_ub, P_interp, B) == 0) {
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
        }

        _acb_vec_clear(H_nodes, M * n_all);
        theta_perturb_clear(&pt);
    }

    theta_params_clear(&pm);
    theta_stage0_clear(&st);
    return solved ? 0 : -1;
}
