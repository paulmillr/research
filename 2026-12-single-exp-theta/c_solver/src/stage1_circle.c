#include "theta_solver.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <flint/acb_dft.h>
#include <flint/acb_poly.h>
#include <flint/arf.h>
#include <flint/fmpq_vec.h>
#include <flint/mag.h>

#ifdef _OPENMP
#include <omp.h>
#endif

/* ============================================================================
 * Internal Exact Phase Helpers for Top-Level Unique-Minimizer Leading Terms
 * ============================================================================ */

static void exact_quad_doubled_fmpq(
    fmpq_t out,
    const fmpq_mat_t M,
    const fmpz_mat_t v_doubled,
    slong row,
    slong s)
{
    /* Computes (1/4) * v_doubled[row]^T * M * v_doubled[row] */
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
    /* Computes 2 * (v_doubled[row]/2)^T * u = v_doubled[row]^T * u */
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
    fmpq_sub(scaled, scaled, rem); /* scaled in [0, 2) */

    arb_t ang, s_v, c_v;
    arb_init(ang); arb_init(s_v); arb_init(c_v);
    arb_set_fmpq(ang, scaled, prec);
    arb_sin_cos_pi(s_v, c_v, ang, prec);
    acb_set_arb_arb(out, c_v, s_v);

    arb_clear(ang); arb_clear(s_v); arb_clear(c_v);
    fmpq_clear(scaled); fmpq_clear(half); fmpq_clear(rem);
    fmpz_clear(q2);
}

/* Evaluate leading-term vector s_{j,a} for all a in 0..2^s-1:
 *   unshifted: s_{j,0} = 1, s_{j,a} = 2 * exp(i*pi*2^j*qX0[a]) for a != 0
 *   shifted  : s_{j,a} = exp(i*pi*2^j*qXz[a]) for all a. */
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

/* Branch-cut-free complex square root:
 * If Re(G) < 0, computes i * sqrt(-G) so acb_sqrt is ALWAYS evaluated in the right half-plane
 * (180 degrees away from the negative real branch cut!), eliminating ball-radius blowup on
 * pure-imaginary theta values such as exp(i*pi/2) = i where G = -4. */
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

/* Lock acb_sqrt(G) to half-plane Re(w * conj(hint)) >= 0.
 * Returns 1 if sign-alignment is certified positive (or non-negative), 0 if G contains 0. */
static int acb_sqrt_locked_step(
    acb_t w_out,
    const acb_t G,
    const acb_t hint,
    arb_t step_ratio_out,
    slong prec)
{
    if (acb_contains_zero(G))
        return 0;

    acb_sqrt_branch_safe(w_out, G, prec);

    /* dot = Re(w) * Re(hint) + Im(w) * Im(hint) */
    arb_t dot, t1, t2;
    arb_init(dot); arb_init(t1); arb_init(t2);
    arb_mul(t1, acb_realref(w_out), acb_realref(hint), prec);
    arb_mul(t2, acb_imagref(w_out), acb_imagref(hint), prec);
    arb_add(dot, t1, t2, prec);

    if (arb_is_negative(dot)) {
        acb_neg(w_out, w_out);
    } else if (!arb_is_positive(dot)) {
        /* Ambiguous sign across 90 deg boundary */
        arb_clear(dot); arb_clear(t1); arb_clear(t2);
        return 0;
    }

    /* Check step ratio |w - hint| / max(|w|, |hint|) */
    if (step_ratio_out != NULL) {
        acb_t diff;
        arb_t ad, aw, ah, mx;
        acb_init(diff); arb_init(ad); arb_init(aw); arb_init(ah); arb_init(mx);
        acb_sub(diff, w_out, hint, prec);
        acb_abs(ad, diff, prec);
        acb_abs(aw, w_out, prec);
        acb_abs(ah, hint, prec);
        arb_max(mx, aw, ah, prec);
        arb_div(step_ratio_out, ad, mx, prec);
        acb_clear(diff); arb_clear(ad); arb_clear(aw); arb_clear(ah); arb_clear(mx);
    }

    arb_clear(dot); arb_clear(t1); arb_clear(t2);
    return 1;
}

/* ============================================================================
 * Certified Circle-Cauchy-FFT Square-Root Extraction & Blaschke-Harnack Check
 * ============================================================================ */

static int extract_circle_sqrt_certified(
    acb_ptr out_circ_lo,          /* length N_fft: f on |h| = r_lo */
    acb_t hint_at_1_out,          /* locked f(1) */
    acb_srcptr G_circ_hi,         /* length N_fft: G on |h| = r_hi */
    const acb_t sign0,            /* locked hint at h = 0 */
    double r_hi,
    double r_lo,
    double R_an,
    const arb_t M_G_an_arb,       /* Pure-Arb certified upper bound on |G| on |h| <= R_an */
    int is_passive,
    slong d_ord,
    slong d_G,
    slong N_fft,
    const acb_dft_pre_t dft_plan,
    slong prec,
    double *max_bh_ratio_io,
    double *max_step_ratio_io)
{
    acb_ptr G_fft  = _acb_vec_init(N_fft);
    acb_ptr G_poly = _acb_vec_init(d_G);
    acb_ptr modes  = _acb_vec_init(N_fft);
    acb_ptr G_star = _acb_vec_init(N_fft);
    acb_ptr vals   = _acb_vec_init(N_fft);
    acb_ptr f_fft  = _acb_vec_init(N_fft);
    acb_ptr p_poly = _acb_vec_init(d_ord);
    acb_ptr p2_poly = _acb_vec_init(2 * d_ord);

    /* Step 1: Separate exact midpoints of G_circ_hi from uniform sup-norm error eta_G = max_q rad(G_circ_hi[q]).
     * By Cauchy's formula on |h| = r_hi, each Fourier coefficient error from eta_G is <= eta_G / r_hi^k,
     * contributing at most eta_G / (1 - r_star / r_hi) to sup_{|h| <= r_star} |G - P_{G_mid}| (App. D.1(2)),
     * eliminating O(N_fft * d_G) interval-wrapping blowup across levels! */
    acb_ptr G_mid_hi = _acb_vec_init(N_fft);
    mag_t eta_G_mag, r_re_m, r_im_m, r_tot_m;
    mag_init(eta_G_mag); mag_init(r_re_m); mag_init(r_im_m); mag_init(r_tot_m);
    mag_zero(eta_G_mag);
    for (slong q = 0; q < N_fft; q++) {
        mag_set(r_re_m, arb_radref(acb_realref(G_circ_hi + q)));
        mag_set(r_im_m, arb_radref(acb_imagref(G_circ_hi + q)));
        mag_hypot(r_tot_m, r_re_m, r_im_m);
        mag_max(eta_G_mag, eta_G_mag, r_tot_m);
        acb_set(G_mid_hi + q, G_circ_hi + q);
        mag_zero(arb_radref(acb_realref(G_mid_hi + q)));
        mag_zero(arb_radref(acb_imagref(G_mid_hi + q)));
    }
    arb_t eta_G_arb;
    arb_init(eta_G_arb);
    arf_set_mag(arb_midref(eta_G_arb), eta_G_mag);
    mag_zero(arb_radref(eta_G_arb));
    mag_clear(eta_G_mag); mag_clear(r_re_m); mag_clear(r_im_m); mag_clear(r_tot_m);

    /* Forward DFT of exact-midpoint G_mid_hi -> polynomial P_G(h) of degree < d_G */
    acb_dft_precomp(G_fft, G_mid_hi, dft_plan, prec);

    arb_t r_hi_a, inv_r_hi, inv_N, pow_r;
    arb_init(r_hi_a); arb_init(inv_r_hi); arb_init(inv_N); arb_init(pow_r);
    arb_set_d(r_hi_a, r_hi);
    arb_inv(inv_r_hi, r_hi_a, prec);
    arb_set_si(inv_N, N_fft);
    arb_inv(inv_N, inv_N, prec);
    arb_set(pow_r, inv_N);
    for (slong k = 0; k < d_G; k++) {
        acb_mul_arb(G_poly + k, G_fft + k, pow_r, prec);
        arb_mul(pow_r, pow_r, inv_r_hi, prec);
    }

    /* Candidate radii in middle third I_j^{mid} = [r_lo + L/3, r_hi - L/3] (midpoint first!) */
    double L_j = r_hi - r_lo;
    double r_cands[6];
    slong n_rcands = 0;
    if (is_passive || L_j < 1e-12) {
        r_cands[n_rcands++] = r_lo;
    } else {
        double r_mid_lo = r_lo + L_j / 3.0;
        double r_mid_hi = r_hi - L_j / 3.0;
        r_cands[n_rcands++] = 0.5 * (r_mid_lo + r_mid_hi);
        const slong grid_n = 4;
        for (slong i = 0; i <= grid_n && n_rcands < 6; i++) {
            double r_c = r_mid_lo + (r_mid_hi - r_mid_lo) * ((double)i / (double)grid_n);
            if (fabs(r_c - r_cands[0]) > 1e-12)
                r_cands[n_rcands++] = r_c;
        }
    }

    /* Candidate ray angles aligned with DFT grid points q_start */
    slong q_cands[8];
    slong n_qcands = 0;
    q_cands[n_qcands++] = 0;
    if (N_fft >= 2) q_cands[n_qcands++] = N_fft / 2;
    if (N_fft >= 4) { q_cands[n_qcands++] = N_fft / 4; q_cands[n_qcands++] = 3 * (N_fft / 4); }
    if (N_fft >= 8) {
        q_cands[n_qcands++] = N_fft / 8;
        q_cands[n_qcands++] = 3 * (N_fft / 8);
        q_cands[n_qcands++] = 5 * (N_fft / 8);
        q_cands[n_qcands++] = 7 * (N_fft / 8);
    }

    arb_t step_rat, lim_45;
    arb_init(step_rat);
    arb_init(lim_45);
    arb_set_si(lim_45, 45);
    arb_div_si(lim_45, lim_45, 100, prec);

    int certified = 0;
    int saw_loop_ok = 0;

    for (slong ri = 0; ri < n_rcands && !certified; ri++) {
        double r_star = r_cands[ri];
        arb_t r_star_a, ratio_in, pr;
        arb_init(r_star_a); arb_init(ratio_in); arb_init(pr);
        arb_set_d(r_star_a, r_star);
        arb_div(ratio_in, r_star_a, r_hi_a, prec);

        /* Evaluate G_star on |h| = r_star via inward radial scaling + inverse DFT */
        if (fabs(r_star - r_hi) < 1e-15) {
            _acb_vec_set(G_star, G_mid_hi, N_fft);
        } else {
            arb_one(pr);
            for (slong k = 0; k < d_G; k++) {
                acb_mul_arb(modes + k, G_fft + k, pr, prec);
                arb_mul(pr, pr, ratio_in, prec);
            }
            for (slong k = d_G; k < N_fft; k++)
                acb_zero(modes + k);
            acb_dft_inverse_precomp(G_star, modes, dft_plan, prec);
        }

        /* Quick zero check on |h| = r_star */
        int circ_ok = 1;
        for (slong q = 0; q < N_fft; q++) {
            if (acb_contains_zero(G_star + q)) {
                circ_ok = 0;
                break;
            }
        }
        if (!circ_ok) {
            arb_clear(r_star_a); arb_clear(ratio_in); arb_clear(pr);
            continue;
        }

        /* Scan anchor rays */
        for (slong qi = 0; qi < n_qcands && !certified; qi++) {
            slong q_start = q_cands[qi];
            arb_t ang_q, s_q, c_q;
            arb_init(ang_q); arb_init(s_q); arb_init(c_q);
            arb_set_si(ang_q, 2 * q_start);
            arb_div_si(ang_q, ang_q, N_fft, prec);
            arb_sin_cos_pi(s_q, c_q, ang_q, prec);

            acb_t dir_ray, h_pt, gv, cur_w, nxt_w;
            acb_init(dir_ray); acb_init(h_pt); acb_init(gv);
            acb_init(cur_w); acb_init(nxt_w);
            acb_set_arb_arb(dir_ray, c_q, s_q);
            acb_mul_arb(dir_ray, dir_ray, r_star_a, prec);

            /* Walk ray 0 -> r_star * e^{i theta_start}: try direct 1-step chord first
             * (0 Horner evals — certifies via exact disk BH/Rouche check below!), then 4, 12, 32 steps. */
            double local_max_step = 0.0;
            int ray_ok = 0;
            static const slong ray_step_sched[4] = {0, 4, 12, 32};
            for (slong n_ray_try = 0; n_ray_try < 4 && !ray_ok; n_ray_try++) {
                slong n_steps = ray_step_sched[n_ray_try];
                acb_set(cur_w, sign0);
                if (n_steps == 0) {
                    if (acb_sqrt_locked_step(nxt_w, G_star + q_start, cur_w, step_rat, prec) &&
                        arb_lt(step_rat, lim_45)) {
                        local_max_step = arf_get_d(arb_midref(step_rat), ARF_RND_UP);
                        acb_set(cur_w, nxt_w);
                        ray_ok = 1;
                    }
                    continue;
                }
                ray_ok = 1;
                local_max_step = 0.0;
                for (slong st_i = 1; st_i <= n_steps; st_i++) {
                    arb_t frac;
                    arb_init(frac);
                    arb_set_si(frac, st_i);
                    arb_div_si(frac, frac, n_steps, prec);
                    acb_mul_arb(h_pt, dir_ray, frac, prec);
                    arb_clear(frac);

                    _acb_poly_evaluate(gv, G_poly, d_G, h_pt, prec);
                    if (!acb_sqrt_locked_step(nxt_w, gv, cur_w, step_rat, prec) ||
                        !arb_lt(step_rat, lim_45)) {
                        ray_ok = 0;
                        break;
                    }
                    double sr = arf_get_d(arb_midref(step_rat), ARF_RND_UP);
                    if (sr > local_max_step) local_max_step = sr;
                    acb_set(cur_w, nxt_w);
                }
            }

            if (ray_ok) {
                /* Lock starting circle point G_star[q_start] onto ray endpoint cur_w */
                int loop_ok = acb_sqrt_locked_step(vals + q_start, G_star + q_start, cur_w, step_rat, prec)
                              && arb_lt(step_rat, lim_45);
                if (loop_ok) {
                    saw_loop_ok = 1;
                    acb_set(cur_w, vals + q_start);
                    for (slong step = 1; step < N_fft; step++) {
                        slong q = (q_start + step) % N_fft;
                        if (!acb_sqrt_locked_step(vals + q, G_star + q, cur_w, step_rat, prec) ||
                            !arb_lt(step_rat, lim_45)) {
                            loop_ok = 0;
                            break;
                        }
                        double sr = arf_get_d(arb_midref(step_rat), ARF_RND_UP);
                        if (sr > local_max_step) local_max_step = sr;
                        acb_set(cur_w, vals + q);
                    }
                    /* Verify branch closure when wrapping back to q_start */
                    if (loop_ok) {
                    saw_loop_ok = 1;
                        acb_t diff_cl;
                        arb_t ad, aw, ah, mx;
                        acb_init(diff_cl); arb_init(ad); arb_init(aw); arb_init(ah); arb_init(mx);
                        acb_sub(diff_cl, vals + q_start, cur_w, prec);
                        acb_abs(ad, diff_cl, prec);
                        acb_abs(aw, vals + q_start, prec);
                        acb_abs(ah, cur_w, prec);
                        arb_max(mx, aw, ah, prec);
                        arb_div(step_rat, ad, mx, prec);
                        if (!arb_lt(step_rat, lim_45)) {
                            loop_ok = 0;
                        } else {
                            double sr = arf_get_d(arb_midref(step_rat), ARF_RND_UP);
                            if (sr > local_max_step) local_max_step = sr;
                        }
                        acb_clear(diff_cl); arb_clear(ad); arb_clear(aw); arb_clear(ah); arb_clear(mx);
                    }
                }

                if (loop_ok) {
                    saw_loop_ok = 1;
                    /* Extract exact midpoint candidate polynomial p(h) of degree < d_ord via DFT:
                     * Taking the exact midpoint p_k (mag_zero on rad) eliminates 4x-DFT wrapping
                     * radius blowup across levels; the Blaschke-Harnack bound eta_j = bh_lhs then
                     * rigorously certifies sup_{|h| <= r_lo} |p(h) - g(h)| <= eta_j (App. D.1(2))! */
                    acb_dft_precomp(f_fft, vals, dft_plan, prec);
                    arb_t inv_r_star, p_pow;
                    arb_init(inv_r_star); arb_init(p_pow);
                    arb_inv(inv_r_star, r_star_a, prec);
                    arb_set(p_pow, inv_N);
                    acb_t val_at_1;
                    acb_init(val_at_1);
                    acb_zero(val_at_1);
                    for (slong k = 0; k < d_ord; k++) {
                        acb_mul_arb(p_poly + k, f_fft + k, p_pow, prec);
                        mag_zero(arb_radref(acb_realref(p_poly + k)));
                        mag_zero(arb_radref(acb_imagref(p_poly + k)));
                        acb_add(val_at_1, val_at_1, p_poly + k, prec);
                        arb_mul(p_pow, p_pow, inv_r_star, prec);
                    }
                    arb_clear(inv_r_star); arb_clear(p_pow);

                    /* Certified Blaschke-Harnack Invariant (iii) check in arb_t */
                    slong p2_len = 2 * d_ord - 1;
                    _acb_poly_mullow(p2_poly, p_poly, d_ord, p_poly, d_ord, p2_len, prec);

                    arb_t res_sup, p_l1, g_l1, pr_k, abs_t;
                    arb_init(res_sup); arb_init(p_l1); arb_init(g_l1);
                    arb_init(pr_k); arb_init(abs_t);
                    arb_zero(res_sup); arb_zero(p_l1); arb_zero(g_l1);
                    arb_one(pr_k);

                    slong max_len = (p2_len > d_G) ? p2_len : d_G;
                    acb_t e_k;
                    acb_init(e_k);
                    for (slong k = 0; k < max_len; k++) {
                        if (k < p2_len && k < d_G)
                            acb_sub(e_k, p2_poly + k, G_poly + k, prec);
                        else if (k < p2_len)
                            acb_set(e_k, p2_poly + k);
                        else
                            acb_neg(e_k, G_poly + k);
                        acb_abs(abs_t, e_k, prec);
                        arb_mul(abs_t, abs_t, pr_k, prec);
                        arb_add(res_sup, res_sup, abs_t, prec);

                        if (k < d_ord) {
                            acb_abs(abs_t, p_poly + k, prec);
                            arb_mul(abs_t, abs_t, pr_k, prec);
                            arb_add(p_l1, p_l1, abs_t, prec);
                        }
                        if (k < d_G) {
                            acb_abs(abs_t, G_poly + k, prec);
                            arb_mul(abs_t, abs_t, pr_k, prec);
                            arb_add(g_l1, g_l1, abs_t, prec);
                        }
                        arb_mul(pr_k, pr_k, r_star_a, prec);
                    }
                    acb_clear(e_k);

                    /* Analytic outer-circle Cauchy tail eps_tail on |h| <= r_star (pure Arb):
                     *   M_G_outer = max(M_G_an_arb, max_q |G_circ_hi[q]|)
                     *   eps_tail = M_G_outer * ((r_star/R_an)^d_G / (1 - r_star/R_an)
                     *                         + (r_hi/R_an)^N_fft / (1 - r_hi/R_an)) */
                    arb_t M_G_out, R_an_a, q_an, q_hi, one_m_q, eps_tr, eps_al, eps_tail, eps_tot, M_tot;
                    arb_init(M_G_out); arb_init(R_an_a); arb_init(q_an); arb_init(q_hi);
                    arb_init(one_m_q); arb_init(eps_tr); arb_init(eps_al); arb_init(eps_tail);
                    arb_init(eps_tot); arb_init(M_tot);

                    arb_set(M_G_out, M_G_an_arb);
                    for (slong q = 0; q < N_fft; q++) {
                        acb_abs(abs_t, G_circ_hi + q, prec);
                        arb_max(M_G_out, M_G_out, abs_t, prec);
                    }

                    arb_set_d(R_an_a, R_an);
                    arb_div(q_an, r_star_a, R_an_a, prec);
                    arb_pow_ui(eps_tr, q_an, (ulong)d_G, prec);
                    arb_one(one_m_q);
                    arb_sub(one_m_q, one_m_q, q_an, prec);
                    arb_div(eps_tr, eps_tr, one_m_q, prec);

                    arb_div(q_hi, r_hi_a, R_an_a, prec);
                    arb_pow_ui(eps_al, q_hi, (ulong)N_fft, prec);
                    arb_one(one_m_q);
                    arb_sub(one_m_q, one_m_q, q_hi, prec);
                    arb_div(eps_al, eps_al, one_m_q, prec);

                    arb_add(eps_tail, eps_tr, eps_al, prec);
                    arb_mul(eps_tail, eps_tail, M_G_out, prec);
                    arb_clear(R_an_a); arb_clear(one_m_q);

                    /* Add exact Parseval + Cauchy-Schwarz sample-noise propagation from incoming eta_G (pure Arb):
                     * For e_q = G_mid_hi[q] - G(r_hi * omega^q) with |e_q| <= eta_G and d_G <= N_fft,
                     * Parseval on the N_fft-th roots of unity gives for ALL |h| <= r_star <= r_hi:
                     *   |P_{G_mid}(h) - P_{G_exact}(h)| <= eta_G * sqrt(min(d_G, 1 / (1 - (r_star/r_hi)^2))). */
                    arb_t eta_G_prop;
                    arb_init(eta_G_prop);
                    {
                        arb_t rho_a, rho_sq, denom_g, geom_sq, fac_sq;
                        arb_init(rho_a); arb_init(rho_sq); arb_init(denom_g);
                        arb_init(geom_sq); arb_init(fac_sq);
                        arb_set_si(fac_sq, d_G);
                        arb_div(rho_a, r_star_a, r_hi_a, prec);
                        arb_sqr(rho_sq, rho_a, prec);
                        arb_one(denom_g);
                        arb_sub(denom_g, denom_g, rho_sq, prec);
                        if (arb_is_positive(denom_g)) {
                            arb_inv(geom_sq, denom_g, prec);
                            arb_min(fac_sq, fac_sq, geom_sq, prec);
                        }
                        arb_sqrt(abs_t, fac_sq, prec);
                        arb_mul(eta_G_prop, eta_G_arb, abs_t, prec);
                        arb_clear(rho_a); arb_clear(rho_sq); arb_clear(denom_g);
                        arb_clear(geom_sq); arb_clear(fac_sq);
                    }

                    arb_add(eps_tot, res_sup, eps_tail, prec);
                    arb_add(eps_tot, eps_tot, eta_G_prop, prec);
                    arb_add(M_tot, g_l1, eps_tail, prec);
                    arb_add(M_tot, M_tot, eta_G_prop, prec);
                    arb_sqrt(M_tot, M_tot, prec);
                    arb_add(M_tot, M_tot, p_l1, prec);
                    arb_clear(eta_G_prop);

                    /* Certified lower bounds m_0 <= |p(0) + g(0)| and m_1 <= |g(1)| */
                    acb_t g0_r, g1_r, g1_val, one_c, sum_0;
                    acb_init(g0_r); acb_init(g1_r); acb_init(g1_val);
                    acb_init(one_c); acb_init(sum_0);
                    acb_one(one_c);
                    _acb_poly_evaluate(g1_val, G_poly, d_G, one_c, prec);

                    int roots_ok = acb_sqrt_locked_step(g0_r, G_poly + 0, sign0, NULL, prec) &&
                                   acb_sqrt_locked_step(g1_r, g1_val, val_at_1, NULL, prec);

                    arb_t m0, m1, bh_lhs, bh_rhs, bh_ratio;
                    arb_init(m0); arb_init(m1); arb_init(bh_lhs); arb_init(bh_rhs); arb_init(bh_ratio);

                    int bh_ok = 0;
                    double bh_rat_d = 1e300;
                    if (roots_ok) {
                        acb_add(sum_0, p_poly + 0, g0_r, prec);
                        acb_abs(m0, sum_0, prec);
                        acb_abs(m1, g1_r, prec);

                        if (arb_is_positive(m0) && arb_is_positive(m1) && arb_is_positive(M_tot)) {
                            arb_mul_2exp_si(bh_rhs, m1, -3); /* m1 / 8 */

                            /* Rigorous Rouche zero-free disk check on |h| <= r_star:
                             * Let m_p = |p(0)| - sum_{k>=1} |p_k| r_*^k = 2|p(0)| - p_l1.
                             * If m_p > 0, Re(p(0) conj(g(0))) > 0, and 2*eps_tot < m_p^2, then
                             * |G(h) - p(h)^2| < (1/2)|p(h)|^2 everywhere on |h| <= r_star, so by
                             * Rouche's theorem G is zero-free on |h| <= r_star, Re(g/p) > 1/sqrt(2),
                             * |p(h) + g(h)| >= (1 + 1/sqrt(2)) m_p > m_p, and therefore
                             * sup_{|h| <= r_lo} |p(h) - g(h)| <= eps_tot / m_p (E_j = 1)! */
                            int rouche_disk_ok = 0;
                            arb_t m_p;
                            arb_init(m_p);
                            {
                                arb_t p0_abs, mp_sq, two_eps, dot0, t1, t2;
                                arb_init(p0_abs); arb_init(mp_sq); arb_init(two_eps);
                                arb_init(dot0); arb_init(t1); arb_init(t2);
                                acb_abs(p0_abs, p_poly + 0, prec);
                                arb_mul_2exp_si(m_p, p0_abs, 1);
                                arb_sub(m_p, m_p, p_l1, prec);
                                arb_mul(t1, acb_realref(p_poly + 0), acb_realref(g0_r), prec);
                                arb_mul(t2, acb_imagref(p_poly + 0), acb_imagref(g0_r), prec);
                                arb_add(dot0, t1, t2, prec);
                                if (arb_is_positive(m_p) && arb_is_positive(dot0)) {
                                    arb_sqr(mp_sq, m_p, prec);
                                    arb_mul_2exp_si(two_eps, eps_tot, 1);
                                    if (arb_lt(two_eps, mp_sq))
                                        rouche_disk_ok = 1;
                                }
                                arb_clear(p0_abs); arb_clear(mp_sq); arb_clear(two_eps);
                                arb_clear(dot0); arb_clear(t1); arb_clear(t2);
                            }

                            if (rouche_disk_ok) {
                                arb_div(bh_lhs, eps_tot, m_p, prec);
                                arb_div(bh_ratio, bh_lhs, bh_rhs, prec);
                                bh_ok = arb_lt(bh_lhs, bh_rhs);
                            } else if (is_passive || L_j < 1e-12) {
                                /* Passive level: |p + g| >= (1/2) m0 everywhere on |h| <= r_* */
                                arb_mul_2exp_si(bh_lhs, eps_tot, 1);
                                arb_div(bh_lhs, bh_lhs, m0, prec);
                                arb_div(bh_ratio, bh_lhs, bh_rhs, prec);
                                bh_ok = arb_lt(bh_lhs, bh_rhs);
                            } else {
                                /* General active level Blaschke-Harnack (pure Arb exponent):
                                 * sup_{|h|<=r_lo} |p - g| <= (eps_tot / M_tot) * (M_tot / m0)^{E_j} */
                                arb_t rat_m, exp_e, pow_m, one_a, r_lo_e, num_e, den_e;
                                arb_init(rat_m); arb_init(exp_e); arb_init(pow_m); arb_init(one_a);
                                arb_init(r_lo_e); arb_init(num_e); arb_init(den_e);
                                arb_one(one_a);
                                arb_div(rat_m, M_tot, m0, prec);
                                arb_max(rat_m, rat_m, one_a, prec);

                                arb_set_d(r_lo_e, r_lo);
                                arb_add(num_e, r_star_a, r_lo_e, prec);
                                arb_sub(den_e, r_star_a, r_lo_e, prec);
                                if (arb_is_positive(den_e)) {
                                    arb_div(exp_e, num_e, den_e, prec);
                                    arb_pow(pow_m, rat_m, exp_e, prec);
                                    arb_div(bh_lhs, eps_tot, M_tot, prec);
                                    arb_mul(bh_lhs, bh_lhs, pow_m, prec);
                                    arb_div(bh_ratio, bh_lhs, bh_rhs, prec);
                                    bh_ok = arb_lt(bh_lhs, bh_rhs);
                                }
                                arb_clear(rat_m); arb_clear(exp_e); arb_clear(pow_m); arb_clear(one_a);
                                arb_clear(r_lo_e); arb_clear(num_e); arb_clear(den_e);
                            }
                            arb_clear(m_p);

                            /* Also verify half-plane alignment at h = 1: Re(p(1) conj(g1)) >= 3/4 |p(1)||g1| */
                            if (bh_ok) {
                                arb_t dot1, p1_abs, lhs_cos, rhs_cos, t1, t2;
                                arb_init(dot1); arb_init(p1_abs); arb_init(lhs_cos);
                                arb_init(rhs_cos); arb_init(t1); arb_init(t2);
                                arb_mul(t1, acb_realref(val_at_1), acb_realref(g1_r), prec);
                                arb_mul(t2, acb_imagref(val_at_1), acb_imagref(g1_r), prec);
                                arb_add(dot1, t1, t2, prec);
                                acb_abs(p1_abs, val_at_1, prec);
                                arb_mul(rhs_cos, p1_abs, m1, prec);
                                arb_mul_si(rhs_cos, rhs_cos, 3, prec);
                                arb_mul_2exp_si(rhs_cos, rhs_cos, -2);
                                bh_ok = arb_ge(dot1, rhs_cos);
                                arb_clear(dot1); arb_clear(p1_abs); arb_clear(lhs_cos);
                                arb_clear(rhs_cos); arb_clear(t1); arb_clear(t2);
                            }

                            if (bh_ok) {
                                arf_t bh_ub;
                                arf_init(bh_ub);
                                arb_get_ubound_arf(bh_ub, bh_ratio, 64);
                                bh_rat_d = arf_get_d(bh_ub, ARF_RND_UP);
                                arf_clear(bh_ub);
                            } else if (getenv("THETA_DEBUG") && ri == 0 && qi == 0) {
                                fprintf(stderr, "  [BH_FAIL] res="); arb_fprintn(stderr, res_sup, 4, 0);
                                fprintf(stderr, " tail="); arb_fprintn(stderr, eps_tail, 4, 0);
                                fprintf(stderr, " etaG="); arb_fprintn(stderr, eta_G_arb, 4, 0);
                                fprintf(stderr, " m0="); arb_fprintn(stderr, m0, 4, 0);
                                fprintf(stderr, " lhs="); arb_fprintn(stderr, bh_lhs, 4, 0);
                                fprintf(stderr, " rhs="); arb_fprintn(stderr, bh_rhs, 4, 0);
                                fprintf(stderr, " rch=%d\n", rouche_disk_ok);
                                fflush(stderr);
                            }
                        }
                    } else if (getenv("THETA_DEBUG") && ri == 0 && qi == 0) {
                        fprintf(stderr, "  [ROOTS_FAIL] g0/g1 lock failed\n");
                        fflush(stderr);
                    }

                    if (bh_ok) {
                        /* Certified! Evaluate exact midpoint polynomial p(h) on |h| = r_lo via
                         * inverse DFT (modes[k] = N_fft * p_poly[k] * r_lo^k) and attach the
                         * rigorous Blaschke-Harnack sup-norm error eta_j = ub(bh_lhs) to every
                         * point on |h| = r_lo (App. D.1(2))! */
                        arb_t r_lo_a, pr_lo, eta_j_ub;
                        arf_t bh_lhs_ub;
                        arb_init(r_lo_a); arb_init(pr_lo); arb_init(eta_j_ub);
                        arf_init(bh_lhs_ub);
                        arb_get_ubound_arf(bh_lhs_ub, bh_lhs, prec);
                        arb_set_arf(eta_j_ub, bh_lhs_ub);

                        arb_set_d(r_lo_a, r_lo);
                        arb_set_si(pr_lo, N_fft);
                        for (slong k = 0; k < d_ord; k++) {
                            acb_mul_arb(modes + k, p_poly + k, pr_lo, prec);
                            arb_mul(pr_lo, pr_lo, r_lo_a, prec);
                        }
                        for (slong k = d_ord; k < N_fft; k++)
                            acb_zero(modes + k);
                        acb_dft_inverse_precomp(out_circ_lo, modes, dft_plan, prec);
                        for (slong q = 0; q < N_fft; q++)
                            acb_add_error_arb(out_circ_lo + q, eta_j_ub);

                        /* Set locked hint at h = 1 (exact midpoint; Invariant (iii) certifies
                         * |p(1) - g(1)| <= m1/8) */
                        acb_set(hint_at_1_out, val_at_1);
                        mag_zero(arb_radref(acb_realref(hint_at_1_out)));
                        mag_zero(arb_radref(acb_imagref(hint_at_1_out)));

                        if (max_bh_ratio_io && bh_rat_d > *max_bh_ratio_io)
                            *max_bh_ratio_io = bh_rat_d;
                        if (max_step_ratio_io && local_max_step > *max_step_ratio_io)
                            *max_step_ratio_io = local_max_step;
                        certified = 1;

                        arf_clear(bh_lhs_ub);
                        arb_clear(r_lo_a); arb_clear(pr_lo); arb_clear(eta_j_ub);
                    }

                    arb_clear(m0); arb_clear(m1); arb_clear(bh_lhs); arb_clear(bh_rhs); arb_clear(bh_ratio);
                    acb_clear(g0_r); acb_clear(g1_r); acb_clear(g1_val); acb_clear(one_c); acb_clear(sum_0);
                    arb_clear(M_G_out); arb_clear(q_an); arb_clear(q_hi);
                    arb_clear(eps_tr); arb_clear(eps_al); arb_clear(eps_tail);
                    arb_clear(eps_tot); arb_clear(M_tot);
                    arb_clear(res_sup); arb_clear(p_l1); arb_clear(g_l1);
                    arb_clear(pr_k); arb_clear(abs_t);
                    acb_clear(val_at_1);

                    /* If circle closed cleanly (loop_ok == 1) yet Blaschke-Harnack failed,
                     * another ray on the same radius produces the exact same (up to +-1) p(h),
                     * so break immediately to test a different radius or smaller eta! */
                    if (!certified) {
                        arb_clear(ang_q); arb_clear(s_q); arb_clear(c_q);
                        acb_clear(dir_ray); acb_clear(h_pt); acb_clear(gv);
                        acb_clear(cur_w); acb_clear(nxt_w);
                        break;
                    }
                }
            }

            arb_clear(ang_q); arb_clear(s_q); arb_clear(c_q);
            acb_clear(dir_ray); acb_clear(h_pt); acb_clear(gv);
            acb_clear(cur_w); acb_clear(nxt_w);
        }

        arb_clear(r_star_a); arb_clear(ratio_in); arb_clear(pr);
    }

    arb_clear(eta_G_arb);
    _acb_vec_clear(G_mid_hi, N_fft);
    arb_clear(step_rat); arb_clear(lim_45);
    arb_clear(r_hi_a); arb_clear(inv_r_hi); arb_clear(inv_N); arb_clear(pow_r);
    _acb_vec_clear(G_fft, N_fft);
    _acb_vec_clear(G_poly, d_G);
    _acb_vec_clear(modes, N_fft);
    _acb_vec_clear(G_star, N_fft);
    _acb_vec_clear(vals, N_fft);
    _acb_vec_clear(f_fft, N_fft);
    _acb_vec_clear(p_poly, d_ord);
    _acb_vec_clear(p2_poly, 2 * d_ord);

    return certified ? 0 : (saw_loop_ok ? -1 : -2);
}

/* ============================================================================
 * Public Algorithm A.2: Stage 1 W=16 Gibbs Inward Circle-Cauchy-FFT
 * ============================================================================ */

int theta_stage1_circle_sign_lock(
    acb_ptr hints_0_out,
    acb_ptr hints_z_out,
    const fmpq_mat_t X_k,
    const fmpq_mat_t Y_k,
    const fmpq *u_k,
    const theta_node_voronoi_t *nv,
    slong J_seed,
    slong J_init,
    slong P_sign,
    slong d_ord,
    slong N_fft,
    slong L_bits,
    slong B_bits,
    theta_stage1_cert_t *cert,
    theta_doubling_stats_t *stats)
{
    const slong s = nv->s;
    const slong n_cosets = nv->n_cosets;
    const int is_shifted = (hints_z_out != NULL && u_k != NULL);

    if (J_init < J_seed) J_init = J_seed;
    slong log2_N = 0;
    while ((WORD(1) << log2_N) < N_fft) log2_N++;
    N_fft = WORD(1) << log2_N;
    /* Use full half-spectrum for p(h) (2*d_ord <= N_fft) and full non-aliased spectrum for P_G(h):
     * maximizes polynomial truncation accuracy at the exact same FFT size N_fft! */
    if (d_ord < N_fft / 2 - 2) d_ord = N_fft / 2 - 2;
    if (d_ord < 4) d_ord = 4;
    slong d_G = N_fft - 4;
    if (d_G < 2 * d_ord) d_G = (2 * d_ord < N_fft) ? (2 * d_ord) : (N_fft - 1);

    /* Precompute exact rational leading phases qX0[a] and qXz[a] */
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

    /* Exact lam1_sq(Y_k) for shell majorant */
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
    /* Adaptive per-step homotopy from tau_0 = 2^{J_seed} down to 1.0:
     * Try eta in {1/4, 1/8, 1/16} (and 1/2 when tau_cur >= 4.0); accept a step iff EVERY
     * level and coset passes the exact Arb Blaschke-Harnack certificate on |h| <= R_an = 0.90/eta.
     * On failure, shrink eta -> eta/2 from the same tau_cur without losing certified hints. */
    double *r_out = (double *)malloc((size_t)(J_init + 2) * sizeof(double));
    slong n_act = (J_seed > 0) ? (J_seed + 1) : 1;

    /* Precompute DFT plan and unit circle e^{2*pi*i*q/N_fft} */
    acb_dft_pre_t dft_plan;
    acb_dft_precomp_init(dft_plan, N_fft, P_sign);
    acb_ptr unit_circ = _acb_vec_init(N_fft);
    for (slong q = 0; q < N_fft; q++) {
        arb_t ang, sv, cv;
        arb_init(ang); arb_init(sv); arb_init(cv);
        arb_set_si(ang, 2 * q);
        arb_div_si(ang, ang, N_fft, P_sign);
        arb_sin_cos_pi(sv, cv, ang, P_sign);
        acb_set_arb_arb(unit_circ + q, cv, sv);
        arb_clear(ang); arb_clear(sv); arb_clear(cv);
    }

    /* Hints tables (J_init + 1) * n_cosets: initialized at tau_0 from leading terms */
    acb_ptr hints_0 = _acb_vec_init((J_init + 1) * n_cosets);
    acb_ptr hints_z = is_shifted ? _acb_vec_init((J_init + 1) * n_cosets) : NULL;
    acb_ptr trial_hints_0 = _acb_vec_init((J_init + 1) * n_cosets);
    acb_ptr trial_hints_z = is_shifted ? _acb_vec_init((J_init + 1) * n_cosets) : NULL;
    for (slong j = 0; j <= J_init; j++) {
        eval_leading_vec(hints_0 + j * n_cosets, qX0, n_cosets, j, 0, P_sign);
        if (is_shifted)
            eval_leading_vec(hints_z + j * n_cosets, qXz, n_cosets, j, 1, P_sign);
    }

    acb_ptr cur_circ_0 = _acb_vec_init(n_cosets * N_fft);
    acb_ptr nxt_circ_0 = _acb_vec_init(n_cosets * N_fft);
    acb_ptr G_circ_0   = _acb_vec_init(n_cosets * N_fft);
    acb_ptr cur_circ_z = is_shifted ? _acb_vec_init(n_cosets * N_fft) : NULL;
    acb_ptr nxt_circ_z = is_shifted ? _acb_vec_init(n_cosets * N_fft) : NULL;
    acb_ptr G_circ_z   = is_shifted ? _acb_vec_init(n_cosets * N_fft) : NULL;
    acb_ptr tau_c_vec  = _acb_vec_init(N_fft);

    double max_bh_ratio = 0.0;
    double max_step_ratio = 0.0;
    int all_ok = 1;
    slong K = 0;

    double tau_cur = ldexp(1.0, (int)J_seed);
    if (tau_cur < 1.0) tau_cur = 1.0;

    static const double eta_sched[7] = {
        0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125, 0.00390625
    };
    const int n_eta = 7;
    /* Pick fastest eta whose Cauchy tail rate d_G * log2(R_an / r_max_hi) covers P_sign */
    int ei_min = 0;
    while (ei_min < n_eta - 1) {
        double eta_t = eta_sched[ei_min];
        double R_t = 0.90 / eta_t;
        double r_t = 1.56;
        if ((double)d_G * log2(R_t / r_t) >= 0.68 * (double)P_sign)
            break;
        ei_min++;
    }
    int ei_cur = ei_min;
    int consec_ok = 0;
    int fail_code = -1;

    while (tau_cur > 1.0 + 1e-12 && all_ok) {
        int step_accepted = 0;
        int last_step_rc = -1;

        for (int ei = ei_cur; ei < n_eta && !step_accepted; ei++) {
            double eta = eta_sched[ei];
            double R_an = 0.90 / eta;
            /* Gentle bottom-heavy Gibbs annulus weights (Alg A.2 Step 1):
             * Keeps physical disk radius shrinking cleanly by 2x each time eta halves. */
            double r_max_hi = 1.56;
            double r_min_lo = 1.08;
            double delta_r = r_max_hi - r_min_lo;
            double w_tot = 0.0;
            for (slong j = 0; j < n_act; j++)
                w_tot += 1.0 + 2.0 * pow(0.6, (double)(j < 30 ? j : 30));
            r_out[0] = r_min_lo;
            double cum_w = 0.0;
            for (slong j = 0; j < n_act; j++) {
                cum_w += 1.0 + 2.0 * pow(0.6, (double)(j < 30 ? j : 30));
                r_out[j + 1] = r_min_lo + delta_r * (cum_w / w_tot);
            }
            for (slong j = n_act + 1; j <= J_init + 1; j++)
                r_out[j] = r_max_hi;

            double tau_nxt = tau_cur * (1.0 - eta);
            if (tau_nxt < 1.0) tau_nxt = 1.0;
            double dt = tau_nxt - tau_cur;

            slong j_top = J_init - (slong)floor(log2(tau_nxt > 1.0 ? tau_nxt : 1.0)) + 1;
            if (j_top > J_init) j_top = J_init;
            if (j_top < 0) j_top = 0;

            /* Copy current certified hints into trial buffer */
            _acb_vec_set(trial_hints_0, hints_0, (J_init + 1) * n_cosets);
            if (is_shifted)
                _acb_vec_set(trial_hints_z, hints_z, (J_init + 1) * n_cosets);

            /* Initialize top circle at j = j_top from unique-minimizer leading terms + certified tail */
            acb_ptr lead_0 = _acb_vec_init(n_cosets);
            eval_leading_vec(lead_0, qX0, n_cosets, j_top, 0, P_sign);
            arb_t tail_top, tau_min_a, r_a, dt_a;
            arb_init(tail_top); arb_init(tau_min_a); arb_init(r_a); arb_init(dt_a);
            arb_set_d(tau_min_a, tau_cur);
            arb_set_d(dt_a, fabs(dt));
            arb_set_d(r_a, r_out[j_top]);
            arb_mul(r_a, dt_a, r_a, 96);
            arb_sub(tau_min_a, tau_min_a, r_a, 96);
            theta_top_tail_bound_arb(tail_top, s, j_top, tau_min_a, nv->gap_0, lam1_sq, P_sign);
            for (slong a = 0; a < n_cosets; a++) {
                acb_add_error_arb(lead_0 + a, tail_top);
                for (slong q = 0; q < N_fft; q++)
                    acb_set(cur_circ_0 + a * N_fft + q, lead_0 + a);
            }
            _acb_vec_clear(lead_0, n_cosets);

            if (is_shifted) {
                acb_ptr lead_z = _acb_vec_init(n_cosets);
                eval_leading_vec(lead_z, qXz, n_cosets, j_top, 1, P_sign);
                theta_top_tail_bound_arb(tail_top, s, j_top, tau_min_a, nv->gap_z, lam1_sq, P_sign);
                for (slong a = 0; a < n_cosets; a++) {
                    acb_add_error_arb(lead_z + a, tail_top);
                    for (slong q = 0; q < N_fft; q++)
                        acb_set(cur_circ_z + a * N_fft + q, lead_z + a);
                }
                _acb_vec_clear(lead_z, n_cosets);
            }
            arb_clear(tail_top); arb_clear(tau_min_a); arb_clear(r_a); arb_clear(dt_a);

            for (slong j = j_top; j <= J_init; j++) {
                eval_leading_vec(trial_hints_0 + j * n_cosets, qX0, n_cosets, j, 0, P_sign);
                if (is_shifted)
                    eval_leading_vec(trial_hints_z + j * n_cosets, qXz, n_cosets, j, 1, P_sign);
            }

            int step_ok = 1;
            int step_rc = 0;
            double step_bh = 0.0, step_st = 0.0;

            for (slong j = j_top - 1; j >= 0 && step_ok; j--) {
                double r_hi = r_out[j + 1];
                double r_lo = r_out[j];
                int is_passive = (j > J_seed);

                arb_t tcur_a, dt_a, rhi_a, dt_rhi;
                arb_init(tcur_a); arb_init(dt_a); arb_init(rhi_a); arb_init(dt_rhi);
                arb_set_d(tcur_a, tau_cur);
                arb_set_d(dt_a, dt);
                arb_set_d(rhi_a, r_hi);
                arb_mul(dt_rhi, dt_a, rhi_a, P_sign);
                for (slong q = 0; q < N_fft; q++) {
                    acb_mul_arb(tau_c_vec + q, unit_circ + q, dt_rhi, P_sign);
                    acb_add_arb(tau_c_vec + q, tau_c_vec + q, tcur_a, P_sign);
                    acb_mul_2exp_si(tau_c_vec + q, tau_c_vec + q, j + 1);
                }
                arb_clear(tcur_a); arb_clear(dt_a); arb_clear(rhi_a); arb_clear(dt_rhi);

                arb_t M_G_an_arb;
                arb_init(M_G_an_arb);
                {
                    /* Pure-Arb certified outer-disk majorant on |h| <= R_an:
                     * Re(tau(h)) >= tau_cur - |dt| * R_an = tau_cur * (1 - R_an / W) = 0.10 * tau_cur */
                    arb_t scale_an_a, l1_a, E_an_a, tcur_m, dt_m, ran_m;
                    arb_init(scale_an_a); arb_init(l1_a); arb_init(E_an_a);
                    arb_init(tcur_m); arb_init(dt_m); arb_init(ran_m);
                    arb_set_d(tcur_m, tau_cur);
                    arb_set_d(dt_m, fabs(dt));
                    arb_set_d(ran_m, R_an);
                    arb_mul(ran_m, dt_m, ran_m, 128);
                    arb_sub(scale_an_a, tcur_m, ran_m, 128);
                    arb_set_fmpq(l1_a, lam1_sq, 128);
                    arb_mul(scale_an_a, scale_an_a, l1_a, 128);
                    arb_mul_2exp_si(scale_an_a, scale_an_a, j);
                    theta_shell_E_ub_arb(E_an_a, s, scale_an_a, 128);
                    arb_sqr(M_G_an_arb, E_an_a, 128);
                    arf_t ub_m; arf_init(ub_m);
                    arb_get_ubound_arf(ub_m, M_G_an_arb, 128);
                    arb_set_arf(M_G_an_arb, ub_m);
                    arf_clear(ub_m);
                    arb_clear(scale_an_a); arb_clear(l1_a); arb_clear(E_an_a);
                    arb_clear(tcur_m); arb_clear(dt_m); arb_clear(ran_m);
                }

                if (theta_doubling_step_batch(
                        G_circ_0, cur_circ_0, NULL, nv->d0, NULL, nv->d_max_0,
                        tau_c_vec, s, N_fft, P_sign, L_bits, B_bits, 1, stats) != 0) {
                    arb_clear(M_G_an_arb);
                    step_ok = 0;
                    break;
                }
                if (is_shifted) {
                    if (theta_doubling_step_batch(
                            G_circ_z, cur_circ_0, cur_circ_z, nv->d0, nv->dz, nv->d_max_z,
                            tau_c_vec, s, N_fft, P_sign, L_bits, B_bits, 1, stats) != 0) {
                        arb_clear(M_G_an_arb);
                        step_ok = 0;
                        break;
                    }
                }

                #pragma omp parallel for schedule(static) if (!omp_in_parallel() && n_cosets >= 16)
                for (slong a = 0; a < n_cosets; a++) {
                    int cur_ok;
                    #pragma omp atomic read
                    cur_ok = step_ok;
                    if (!cur_ok) continue;

                    double loc_bh = 0.0, loc_st = 0.0;
                    acb_t new_hint;
                    acb_init(new_hint);

                    int fast_done_0 = 0;
                    /* 100%-certified per-coset constant-disk short-circuit:
                     * If this coset's exact VR gap Delta_a(Y_k) already puts its Theorem 2.2
                     * tail below 2^{-P_sign} on the entire disk |h| <= r_lo, then g_{j,a}(h)
                     * = s_{j,a} +/- tail_a everywhere on |h| <= r_lo with ZERO DFTs/sqrts! */
                    {
                        arb_t tlo_a, d_a, r_a, tail_a, lim_p;
                        arb_init(tlo_a); arb_init(d_a); arb_init(r_a);
                        arb_init(tail_a); arb_init(lim_p);
                        arb_set_d(tlo_a, tau_cur);
                        arb_set_d(d_a, fabs(dt));
                        arb_set_d(r_a, r_lo);
                        arb_mul(r_a, d_a, r_a, 96);
                        arb_sub(tlo_a, tlo_a, r_a, 96);
                        if (arb_is_positive(tlo_a)) {
                            theta_top_tail_bound_arb(tail_a, s, j, tlo_a, nv->gap_0_per_coset + a, lam1_sq, P_sign);
                            arb_one(lim_p);
                            arb_mul_2exp_si(lim_p, lim_p, -P_sign);
                            if (arb_lt(tail_a, lim_p)) {
                                acb_t s_lead;
                                acb_init(s_lead);
                                if (a == 0) acb_one(s_lead);
                                else {
                                    eval_exp_i_pi_pow2_fmpq(s_lead, qX0 + a, j, P_sign);
                                    acb_mul_2exp_si(s_lead, s_lead, 1);
                                }
                                acb_set(trial_hints_0 + j * n_cosets + a, s_lead);
                                mag_zero(arb_radref(acb_realref(trial_hints_0 + j * n_cosets + a)));
                                mag_zero(arb_radref(acb_imagref(trial_hints_0 + j * n_cosets + a)));
                                acb_add_error_arb(s_lead, tail_a);
                                for (slong q = 0; q < N_fft; q++)
                                    acb_set(nxt_circ_0 + a * N_fft + q, s_lead);
                                acb_clear(s_lead);
                                fast_done_0 = 1;
                            }
                        }
                        arb_clear(tlo_a); arb_clear(d_a); arb_clear(r_a);
                        arb_clear(tail_a); arb_clear(lim_p);
                    }
                    if (!fast_done_0 && is_passive) {
                        acb_t s_lead, s_sq, diff_g;
                        arb_t ad, as2, lim_q;
                        acb_init(s_lead); acb_init(s_sq); acb_init(diff_g);
                        arb_init(ad); arb_init(as2); arb_init(lim_q);
                        if (a == 0) acb_one(s_lead);
                        else {
                            eval_exp_i_pi_pow2_fmpq(s_lead, qX0 + a, j, P_sign);
                            acb_mul_2exp_si(s_lead, s_lead, 1);
                        }
                        acb_sqr(s_sq, s_lead, P_sign);
                        acb_abs(as2, s_sq, P_sign);
                        arb_mul_2exp_si(lim_q, as2, -2);
                        int r_ok = 1;
                        for (slong q = 0; q < N_fft; q++) {
                            acb_sub(diff_g, G_circ_0 + a * N_fft + q, s_sq, P_sign);
                            acb_abs(ad, diff_g, P_sign);
                            if (!arb_lt(ad, lim_q)) { r_ok = 0; break; }
                        }
                        if (r_ok) {
                            for (slong q = 0; q < N_fft; q++) {
                                if (!acb_sqrt_locked_step(nxt_circ_0 + a * N_fft + q,
                                                          G_circ_0 + a * N_fft + q,
                                                          s_lead, NULL, P_sign)) {
                                    r_ok = 0; break;
                                }
                            }
                        }
                        if (r_ok) {
                            acb_set(trial_hints_0 + j * n_cosets + a, s_lead);
                            mag_zero(arb_radref(acb_realref(trial_hints_0 + j * n_cosets + a)));
                            mag_zero(arb_radref(acb_imagref(trial_hints_0 + j * n_cosets + a)));
                            fast_done_0 = 1;
                        }
                        acb_clear(s_lead); acb_clear(s_sq); acb_clear(diff_g);
                        arb_clear(ad); arb_clear(as2); arb_clear(lim_q);
                    }

                    if (!fast_done_0) {
                        int rc_ex = extract_circle_sqrt_certified(
                                nxt_circ_0 + a * N_fft, new_hint,
                                G_circ_0 + a * N_fft, trial_hints_0 + j * n_cosets + a,
                                r_hi, r_lo, R_an, M_G_an_arb, is_passive,
                                d_ord, d_G, N_fft, dft_plan, P_sign,
                                &loc_bh, &loc_st);
                        if (rc_ex != 0) {
                            acb_clear(new_hint);
                            #pragma omp atomic write
                            step_rc = rc_ex;
                            #pragma omp atomic write
                            step_ok = 0;
                            continue;
                        }
                        acb_set(trial_hints_0 + j * n_cosets + a, new_hint);
                    }

                    if (is_shifted) {
                        int fast_done_z = 0;
                        {
                            arb_t tlo_a, d_a, r_a, tail_a, lim_p;
                            arb_init(tlo_a); arb_init(d_a); arb_init(r_a);
                            arb_init(tail_a); arb_init(lim_p);
                            arb_set_d(tlo_a, tau_cur);
                            arb_set_d(d_a, fabs(dt));
                            arb_set_d(r_a, r_lo);
                            arb_mul(r_a, d_a, r_a, 96);
                            arb_sub(tlo_a, tlo_a, r_a, 96);
                            if (arb_is_positive(tlo_a)) {
                                theta_top_tail_bound_arb(tail_a, s, j, tlo_a, nv->gap_z_per_coset + a, lam1_sq, P_sign);
                                arb_one(lim_p);
                                arb_mul_2exp_si(lim_p, lim_p, -P_sign);
                                if (arb_lt(tail_a, lim_p)) {
                                    acb_t s_lead;
                                    acb_init(s_lead);
                                    eval_exp_i_pi_pow2_fmpq(s_lead, qXz + a, j, P_sign);
                                    acb_set(trial_hints_z + j * n_cosets + a, s_lead);
                                    mag_zero(arb_radref(acb_realref(trial_hints_z + j * n_cosets + a)));
                                    mag_zero(arb_radref(acb_imagref(trial_hints_z + j * n_cosets + a)));
                                    acb_add_error_arb(s_lead, tail_a);
                                    for (slong q = 0; q < N_fft; q++)
                                        acb_set(nxt_circ_z + a * N_fft + q, s_lead);
                                    acb_clear(s_lead);
                                    fast_done_z = 1;
                                }
                            }
                            arb_clear(tlo_a); arb_clear(d_a); arb_clear(r_a);
                            arb_clear(tail_a); arb_clear(lim_p);
                        }
                        if (!fast_done_z && is_passive) {
                            acb_t s_lead, s_sq, diff_g;
                            arb_t ad, as2, lim_q;
                            acb_init(s_lead); acb_init(s_sq); acb_init(diff_g);
                            arb_init(ad); arb_init(as2); arb_init(lim_q);
                            eval_exp_i_pi_pow2_fmpq(s_lead, qXz + a, j, P_sign);
                            acb_sqr(s_sq, s_lead, P_sign);
                            acb_abs(as2, s_sq, P_sign);
                            arb_mul_2exp_si(lim_q, as2, -2);
                            int r_ok = 1;
                            for (slong q = 0; q < N_fft; q++) {
                                acb_sub(diff_g, G_circ_z + a * N_fft + q, s_sq, P_sign);
                                acb_abs(ad, diff_g, P_sign);
                                if (!arb_lt(ad, lim_q)) { r_ok = 0; break; }
                            }
                            if (r_ok) {
                                for (slong q = 0; q < N_fft; q++) {
                                    if (!acb_sqrt_locked_step(nxt_circ_z + a * N_fft + q,
                                                              G_circ_z + a * N_fft + q,
                                                              s_lead, NULL, P_sign)) {
                                        r_ok = 0; break;
                                    }
                                }
                            }
                            if (r_ok) {
                                acb_set(trial_hints_z + j * n_cosets + a, s_lead);
                                mag_zero(arb_radref(acb_realref(trial_hints_z + j * n_cosets + a)));
                                mag_zero(arb_radref(acb_imagref(trial_hints_z + j * n_cosets + a)));
                                fast_done_z = 1;
                            }
                            acb_clear(s_lead); acb_clear(s_sq); acb_clear(diff_g);
                            arb_clear(ad); arb_clear(as2); arb_clear(lim_q);
                        }
                        if (!fast_done_z) {
                            int rc_ex = extract_circle_sqrt_certified(
                                    nxt_circ_z + a * N_fft, new_hint,
                                    G_circ_z + a * N_fft, trial_hints_z + j * n_cosets + a,
                                    r_hi, r_lo, R_an, M_G_an_arb, is_passive,
                                    d_ord, d_G, N_fft, dft_plan, P_sign,
                                    &loc_bh, &loc_st);
                            if (rc_ex != 0) {
                                acb_clear(new_hint);
                                #pragma omp atomic write
                                step_rc = rc_ex;
                                #pragma omp atomic write
                                step_ok = 0;
                                continue;
                            }
                            acb_set(trial_hints_z + j * n_cosets + a, new_hint);
                        }
                    }
                    acb_clear(new_hint);

                    #pragma omp critical
                    {
                        if (loc_bh > step_bh) step_bh = loc_bh;
                        if (loc_st > step_st) step_st = loc_st;
                    }
                }

                acb_ptr tmp_p = cur_circ_0; cur_circ_0 = nxt_circ_0; nxt_circ_0 = tmp_p;
                if (is_shifted) {
                    tmp_p = cur_circ_z; cur_circ_z = nxt_circ_z; nxt_circ_z = tmp_p;
                }
                arb_clear(M_G_an_arb);
            }

            if (step_ok) {
                _acb_vec_set(hints_0, trial_hints_0, (J_init + 1) * n_cosets);
                if (is_shifted)
                    _acb_vec_set(hints_z, trial_hints_z, (J_init + 1) * n_cosets);
                if (step_bh > max_bh_ratio) max_bh_ratio = step_bh;
                if (step_st > max_step_ratio) max_step_ratio = step_st;
                tau_cur = tau_nxt;
                if (ei > ei_cur) {
                    ei_cur = ei;
                    consec_ok = 0;
                } else {
                    consec_ok++;
                    if (consec_ok >= 2 && ei_cur > ei_min) {
                        ei_cur--;
                        consec_ok = 0;
                    }
                }
                K++;
                step_accepted = 1;
            } else {
                last_step_rc = (step_rc != 0) ? step_rc : -1;
            }
        }

        if (!step_accepted) {
            if (getenv("THETA_DEBUG")) {
                fprintf(stderr, "[DBG step_fail] tau_cur=%.4f J_seed=%ld P_sign=%ld rc=%d\n",
                        tau_cur, J_seed, P_sign, last_step_rc);
                fflush(stderr);
            }
            fail_code = last_step_rc;
            all_ok = 0;
        }
    }

    _acb_vec_clear(trial_hints_0, (J_init + 1) * n_cosets);
    if (is_shifted) _acb_vec_clear(trial_hints_z, (J_init + 1) * n_cosets);

    if (all_ok) {
        _acb_vec_set(hints_0_out, hints_0, (J_seed + 1) * n_cosets);
        if (is_shifted)
            _acb_vec_set(hints_z_out, hints_z, (J_seed + 1) * n_cosets);
    }

    if (cert != NULL) {
        size_t limbs = (size_t)((P_sign + 63) / 64);
        size_t acb_bytes = sizeof(acb_struct) + 2 * limbs * sizeof(mp_limb_t);
        size_t n_tables = is_shifted ? 2 : 1;
        cert->inv3_certified = all_ok;
        cert->K_steps = K;
        cert->J_seed = J_seed;
        cert->J_init = J_init;
        cert->P_sign = P_sign;
        cert->d_ord = d_ord;
        cert->N_fft = N_fft;
        cert->arc_evals = 0;
        cert->stage1_buf_bytes = n_tables * 3 * (size_t)n_cosets * (size_t)N_fft * acb_bytes
                                 + 8 * (size_t)N_fft * acb_bytes;
        cert->max_bh_ratio = max_bh_ratio;
        cert->max_step_ratio = max_step_ratio;
    }

    _acb_vec_clear(tau_c_vec, N_fft);
    _acb_vec_clear(cur_circ_0, n_cosets * N_fft);
    _acb_vec_clear(nxt_circ_0, n_cosets * N_fft);
    _acb_vec_clear(G_circ_0, n_cosets * N_fft);
    if (is_shifted) {
        _acb_vec_clear(cur_circ_z, n_cosets * N_fft);
        _acb_vec_clear(nxt_circ_z, n_cosets * N_fft);
        _acb_vec_clear(G_circ_z, n_cosets * N_fft);
        _acb_vec_clear(hints_z, (J_init + 1) * n_cosets);
        _fmpq_vec_clear(qXz, n_cosets);
    }
    _acb_vec_clear(hints_0, (J_init + 1) * n_cosets);
    _acb_vec_clear(unit_circ, N_fft);
    acb_dft_precomp_clear(dft_plan);
    free(r_out);
    fmpq_clear(lam1_sq);
    _fmpq_vec_clear(qX0, n_cosets);

    return all_ok ? 0 : fail_code;
}
