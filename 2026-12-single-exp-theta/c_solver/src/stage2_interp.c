#include "theta_solver.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <flint/arf.h>
#include <flint/fmpq_vec.h>
#include <flint/mag.h>

#ifdef _OPENMP
#include <omp.h>
#endif

/* ============================================================================
 * Internal Exact Phase Helpers (shared logic with Stage 1)
 * ============================================================================ */

static void s2_exact_quad_doubled(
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

static void s2_exact_linear_doubled(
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

static void s2_quad_fmpq_vec(fmpq_t out, const fmpq_mat_t M, const fmpq *v, slong s)
{
    fmpq_zero(out);
    fmpq_t term;
    fmpq_init(term);
    for (slong i = 0; i < s; i++) {
        if (fmpq_is_zero(v + i)) continue;
        for (slong j = 0; j < s; j++) {
            if (fmpq_is_zero(v + j)) continue;
            fmpq_mul(term, v + i, v + j);
            fmpq_mul(term, term, fmpq_mat_entry(M, i, j));
            fmpq_add(out, out, term);
        }
    }
    fmpq_clear(term);
}

static void s2_eval_exp_i_pi_fmpq(acb_t out, const fmpq_t phase_q, slong shift_pow2, slong prec)
{
    fmpq_t scaled, half, rem;
    fmpz_t q2;
    fmpq_init(scaled); fmpq_init(half); fmpq_init(rem);
    fmpz_init(q2);

    if (shift_pow2 != 0)
        fmpq_mul_2exp(scaled, phase_q, shift_pow2);
    else
        fmpq_set(scaled, phase_q);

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

/* Certified Invariant (iv) half-plane square-root lock:
 *   w = sqrt(G) with Re(w * conj(hint)) >= (3/4) * |w| * |hint| (certified via arb_ge!).
 * Evaluates sqrt(-G) * i when Re(G) < 0 to stay 180 deg away from the negative-real branch cut. */
static int s2_sqrt_lock_inv4(acb_t w_out, const acb_t G, const acb_t hint, slong prec)
{
    if (acb_contains_zero(G))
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

    arb_t dot, t1, t2, aw, ah, rhs;
    arb_init(dot); arb_init(t1); arb_init(t2);
    arb_init(aw); arb_init(ah); arb_init(rhs);

    arb_mul(t1, acb_realref(w_out), acb_realref(hint), prec);
    arb_mul(t2, acb_imagref(w_out), acb_imagref(hint), prec);
    arb_add(dot, t1, t2, prec);

    if (arb_is_negative(dot)) {
        acb_neg(w_out, w_out);
        arb_neg(dot, dot);
    }

    acb_abs(aw, w_out, prec);
    acb_abs(ah, hint, prec);
    arb_mul(rhs, aw, ah, prec);
    arb_mul_si(rhs, rhs, 3, prec);
    arb_mul_2exp_si(rhs, rhs, -2); /* (3/4) * |w| * |hint| */

    int ok = arb_ge(dot, rhs);

    arb_clear(dot); arb_clear(t1); arb_clear(t2);
    arb_clear(aw); arb_clear(ah); arb_clear(rhs);
    return ok;
}

/* ============================================================================
 * Algorithm A.4 Step 4(d): Stage 2 Single Scalar Pass (K=1, d=1, P_hi bits)
 * ============================================================================ */

int theta_stage2_scalar_pass(
    acb_ptr g0_out,
    acb_ptr gz_out,
    const fmpq_mat_t X_k,
    const fmpq_mat_t Y_k,
    const fmpq *u_k,
    const theta_node_voronoi_t *nv,
    acb_srcptr hints_0,
    acb_srcptr hints_z,
    slong J_seed,
    slong J_hi,
    slong P_hi,
    slong L_bits,
    slong B_bits,
    theta_doubling_stats_t *stats)
{
    const slong s = nv->s;
    const slong n_cosets = nv->n_cosets;
    const int is_shifted = (gz_out != NULL && hints_z != NULL && u_k != NULL);

    if (J_hi < J_seed) J_hi = J_seed;

    /* Precompute exact leading phases */
    fmpq *qX0 = _fmpq_vec_init(n_cosets);
    fmpq *qXz = is_shifted ? _fmpq_vec_init(n_cosets) : NULL;
    fmpq_t lin_t;
    fmpq_init(lin_t);
    for (slong a = 0; a < n_cosets; a++) {
        s2_exact_quad_doubled(qX0 + a, X_k, nv->v0_0_doubled, a, s);
        if (is_shifted) {
            s2_exact_quad_doubled(qXz + a, X_k, nv->v0_z_doubled, a, s);
            s2_exact_linear_doubled(lin_t, u_k, nv->v0_z_doubled, a, s);
            fmpq_add(qXz + a, qXz + a, lin_t);
        }
    }
    fmpq_clear(lin_t);

    /* Exact lam_1^2(Y_k) */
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

    acb_ptr cur_0 = _acb_vec_init(n_cosets);
    acb_ptr G_0   = _acb_vec_init(n_cosets);
    acb_ptr cur_z = is_shifted ? _acb_vec_init(n_cosets) : NULL;
    acb_ptr G_z   = is_shifted ? _acb_vec_init(n_cosets) : NULL;

    /* Initialize at top level J_hi from unique shortest vectors + certified tail ball error */
    arb_t tail_err;
    arb_init(tail_err);
    theta_top_tail_bound(tail_err, s, J_hi, 1.0, nv->gap_0, lam1_sq, P_hi);
    #pragma omp parallel for schedule(static) if (!omp_in_parallel() && P_hi >= 4096 && n_cosets >= 8)
    for (slong a = 0; a < n_cosets; a++) {
        if (a == 0) {
            acb_one(cur_0 + 0);
        } else {
            s2_eval_exp_i_pi_fmpq(cur_0 + a, qX0 + a, J_hi, P_hi);
            acb_mul_2exp_si(cur_0 + a, cur_0 + a, 1);
        }
        acb_add_error_arb(cur_0 + a, tail_err);
    }
    if (is_shifted) {
        theta_top_tail_bound(tail_err, s, J_hi, 1.0, nv->gap_z, lam1_sq, P_hi);
        #pragma omp parallel for schedule(static) if (!omp_in_parallel() && P_hi >= 4096 && n_cosets >= 8)
        for (slong a = 0; a < n_cosets; a++) {
            s2_eval_exp_i_pi_fmpq(cur_z + a, qXz + a, J_hi, P_hi);
            acb_add_error_arb(cur_z + a, tail_err);
        }
    }
    arb_clear(tail_err);

    /* Backward scalar pass j = J_hi - 1 down to 0 */
    int ok = 1;
    acb_t tau_c;
    acb_init(tau_c);

    for (slong j = J_hi - 1; j >= 0 && ok; j--) {
        acb_one(tau_c);
        acb_mul_2exp_si(tau_c, tau_c, j + 1);

        if (theta_doubling_step_scalar_gap(
                G_0, cur_0, NULL, nv->d0, NULL, nv->d_max_0, nv->gap_0, nv->gap_0_per_coset,
                tau_c, s, P_hi, L_bits, B_bits, 1, stats) != 0) {
            ok = 0;
            break;
        }
        if (is_shifted) {
            if (theta_doubling_step_scalar_gap(
                    G_z, cur_0, cur_z, nv->d0, nv->dz, nv->d_max_z, nv->gap_z, nv->gap_z_per_coset,
                    tau_c, s, P_hi, L_bits, B_bits, 1, stats) != 0) {
                ok = 0;
                break;
            }
        }

        #pragma omp parallel if (!omp_in_parallel() && P_hi >= 4096 && n_cosets >= 8)
        {
            acb_t lead_hint;
            acb_init(lead_hint);
            #pragma omp for schedule(static)
            for (slong a = 0; a < n_cosets; a++) {
                int cur_ok;
                #pragma omp atomic read
                cur_ok = ok;
                if (!cur_ok) continue;

                acb_srcptr h0_ptr;
                if (j <= J_seed) {
                    h0_ptr = hints_0 + j * n_cosets + a;
                } else {
                    if (a == 0) acb_one(lead_hint);
                    else {
                        s2_eval_exp_i_pi_fmpq(lead_hint, qX0 + a, j, 64);
                        acb_mul_2exp_si(lead_hint, lead_hint, 1);
                    }
                    h0_ptr = lead_hint;
                }
                if (!s2_sqrt_lock_inv4(cur_0 + a, G_0 + a, h0_ptr, P_hi)) {
                    #pragma omp atomic write
                    ok = 0;
                    continue;
                }

                if (is_shifted) {
                    acb_srcptr hz_ptr;
                    if (j <= J_seed) {
                        hz_ptr = hints_z + j * n_cosets + a;
                    } else {
                        s2_eval_exp_i_pi_fmpq(lead_hint, qXz + a, j, 64);
                        hz_ptr = lead_hint;
                    }
                    if (!s2_sqrt_lock_inv4(cur_z + a, G_z + a, hz_ptr, P_hi)) {
                        #pragma omp atomic write
                        ok = 0;
                    }
                }
            }
            acb_clear(lead_hint);
        }
    }

    if (ok) {
        if (g0_out != NULL) _acb_vec_set(g0_out, cur_0, n_cosets);
        if (is_shifted) _acb_vec_set(gz_out, cur_z, n_cosets);
    }

    acb_clear(tau_c);
    _acb_vec_clear(cur_0, n_cosets);
    _acb_vec_clear(G_0, n_cosets);
    if (is_shifted) {
        _acb_vec_clear(cur_z, n_cosets);
        _acb_vec_clear(G_z, n_cosets);
        _fmpq_vec_clear(qXz, n_cosets);
    }
    _fmpq_vec_clear(qX0, n_cosets);
    fmpq_clear(lam1_sq);

    return ok ? 0 : -1;
}

/* ============================================================================
 * Algorithm A.4 Step 5: Centered Prefactor c_{k,a}^{cent} & Output Finalization
 * ============================================================================ */

void theta_stage2_centered_factor(
    acb_ptr c_cent_out,
    const theta_stage0_t *st,
    const theta_perturb_t *pt,
    const fmpq_t zeta_k,
    const fmpq_mat_t Y_k,
    const fmpq *t_k,
    const theta_node_voronoi_t *nv,
    slong P_hi)
{
    const slong s = st->s;
    const slong n_cosets = st->n_cosets;

    arb_t pi_val, re_exp, sc_re;
    arb_init(pi_val); arb_init(re_exp); arb_init(sc_re);
    arb_const_pi(pi_val, P_hi);

    fmpq_t base_shift, node_shift, cent_re_c, cent_im_c, term, diff_q, im_phase;
    fmpq_init(base_shift); fmpq_init(node_shift);
    fmpq_init(cent_re_c); fmpq_init(cent_im_c);
    fmpq_init(term); fmpq_init(diff_q); fmpq_init(im_phase);

    fmpq_zero(base_shift);
    fmpq_zero(node_shift);
    fmpq_zero(cent_re_c);
    fmpq_zero(cent_im_c);
    fmpq_zero(im_phase);

    if (st->has_shift && t_k != NULL) {
        /* base_shift = t'^T Y_red t', node_shift = t_k^T Y_k t_k */
        s2_quad_fmpq_vec(base_shift, st->Y_red, st->t_prime, s);
        s2_quad_fmpq_vec(node_shift, Y_k, t_k, s);

        /* Lw_aw = L_W_hat^T * a_w, Lw_au = L_W_hat^T * a_u */
        fmpq_t t_dy_t, t_dx_t, t_lw_aw, t_lw_au;
        fmpq_init(t_dy_t); fmpq_init(t_dx_t);
        fmpq_init(t_lw_aw); fmpq_init(t_lw_au);

        s2_quad_fmpq_vec(t_dy_t, pt->Delta_Y, st->t_prime, s);
        s2_quad_fmpq_vec(t_dx_t, pt->Delta_X, st->t_prime, s);

        fmpq_zero(t_lw_aw);
        fmpq_zero(t_lw_au);
        for (slong i = 0; i < s; i++) {
            for (slong j = 0; j < s; j++) {
                /* (L_W_hat^T)_{i,j} = L_W_hat[j,i] */
                fmpq_mul(term, st->t_prime + i, fmpq_mat_entry(st->L_W_hat, j, i));
                fmpq_mul(diff_q, term, pt->a_w + j);
                fmpq_add(t_lw_aw, t_lw_aw, diff_q);
                fmpq_mul(diff_q, term, pt->a_u + j);
                fmpq_add(t_lw_au, t_lw_au, diff_q);
            }
        }
        /* cent_re_c = t'^T DY t' - 2 t'^T L_W_hat^T a_w
         * cent_im_c = t'^T DX t' - 2 t'^T L_W_hat^T a_u */
        fmpq_mul_2exp(t_lw_aw, t_lw_aw, 1);
        fmpq_sub(cent_re_c, t_dy_t, t_lw_aw);
        fmpq_mul_2exp(t_lw_au, t_lw_au, 1);
        fmpq_sub(cent_im_c, t_dx_t, t_lw_au);

        fmpq_mul(im_phase, zeta_k, cent_im_c);

        fmpq_clear(t_dy_t); fmpq_clear(t_dx_t);
        fmpq_clear(t_lw_aw); fmpq_clear(t_lw_au);
    }

    acb_t imag_rot;
    acb_init(imag_rot);
    if (fmpq_is_zero(im_phase))
        acb_one(imag_rot);
    else
        s2_eval_exp_i_pi_fmpq(imag_rot, im_phase, 0, P_hi);

    /* For each coset a:
     *   exp_arg = (d_base[a] - base_shift) - zeta_k * cent_re_c - (d_node[a] - node_shift)
     *   c_cent[a] = exp(pi * exp_arg) * exp(i * pi * zeta_k * cent_im_c) */
    const fmpq *d_base = st->has_shift ? st->dz : st->d0;
    const fmpq *d_node = st->has_shift ? nv->dz : nv->d0;

    fmpq_t zk_re;
    fmpq_init(zk_re);
    fmpq_mul(zk_re, zeta_k, cent_re_c);

    for (slong a = 0; a < n_cosets; a++) {
        fmpq_sub(diff_q, d_base + a, base_shift);
        fmpq_sub(diff_q, diff_q, zk_re);
        fmpq_sub(term, d_node + a, node_shift);
        fmpq_sub(diff_q, diff_q, term);

        arb_set_fmpq(re_exp, diff_q, P_hi);
        arb_mul(re_exp, re_exp, pi_val, P_hi);
        arb_exp(sc_re, re_exp, P_hi);
        acb_mul_arb(c_cent_out + a, imag_rot, sc_re, P_hi);
    }

    fmpq_clear(zk_re);
    acb_clear(imag_rot);
    fmpq_clear(base_shift); fmpq_clear(node_shift);
    fmpq_clear(cent_re_c); fmpq_clear(cent_im_c);
    fmpq_clear(term); fmpq_clear(diff_q); fmpq_clear(im_phase);
    arb_clear(pi_val); arb_clear(re_exp); arb_clear(sc_re);
}

int theta_stage2_finalize_output(
    theta_output_t *out,
    acb_srcptr g_red_zprime,
    const theta_stage0_t *st,
    const theta_input_t *in,
    const arb_t cheb_err_ub,
    slong P_hi,
    slong B_target)
{
    const slong s = st->s;
    const slong n_cosets = st->n_cosets;
    const slong out_prec = B_target + 32;

    /* Exact w^T Y^{-1} w for raw_log_scale = pi * (w^T Y^{-1} w - d_a) */
    fmpq_t wyinvw;
    fmpq_init(wyinvw);
    fmpq_zero(wyinvw);
    if (in->has_shift) {
        fmpq_mat_t rhs, sol;
        fmpq_mat_init(rhs, s, 1);
        fmpq_mat_init(sol, s, 1);
        for (slong i = 0; i < s; i++)
            fmpq_set(fmpq_mat_entry(rhs, i, 0), in->w + i);
        if (fmpq_mat_solve(sol, in->Y, rhs)) {
            fmpq_t term;
            fmpq_init(term);
            for (slong i = 0; i < s; i++) {
                fmpq_mul(term, in->w + i, fmpq_mat_entry(sol, i, 0));
                fmpq_add(wyinvw, wyinvw, term);
            }
            fmpq_clear(term);
        }
        fmpq_mat_clear(rhs);
        fmpq_mat_clear(sol);
    }

    acb_t phi_qp;
    acb_init(phi_qp);
    if (st->has_shift && !fmpq_is_zero(st->phi_qp_exp))
        s2_eval_exp_i_pi_fmpq(phi_qp, st->phi_qp_exp, 0, P_hi);
    else
        acb_one(phi_qp);

    arb_t pi_val, d_arb, damp, scale_q;
    arb_init(pi_val); arb_init(d_arb); arb_init(damp); arb_init(scale_q);
    arb_const_pi(pi_val, P_hi);

    const fmpq *d_base = st->has_shift ? st->dz : st->d0;
    double max_rad_g = 0.0;
    double max_rad_tilde = 0.0;
    double max_log2_g = -1e300;
    double max_log2_tilde = -1e300;
    int prec_ok = 1;

    mag_t target_mag;
    mag_init(target_mag);
    mag_set_ui_2exp_si(target_mag, 1, -B_target);

    #pragma omp parallel if (!omp_in_parallel() && P_hi >= 4096 && n_cosets >= 8)
    {
        acb_t g_val, t_val;
        arb_t l_darb, l_damp, l_scq;
        fmpq_t diff_sc;
        mag_t rad_re, rad_im, rad_tot;
        acb_init(g_val); acb_init(t_val);
        arb_init(l_darb); arb_init(l_damp); arb_init(l_scq);
        fmpq_init(diff_sc);
        mag_init(rad_re); mag_init(rad_im); mag_init(rad_tot);

        double loc_rad_g = 0.0, loc_rad_t = 0.0;
        double loc_l2_g = -1e300, loc_l2_t = -1e300;
        int loc_ok = 1;

        #pragma omp for schedule(static)
        for (slong a_red = 0; a_red < n_cosets; a_red++) {
            slong a_orig = (slong)st->red_to_orig[a_red];

            acb_set(g_val, g_red_zprime + a_red);
            if (cheb_err_ub != NULL && !arb_is_zero(cheb_err_ub))
                acb_add_error_arb(g_val, cheb_err_ub);

            /* Multiply by phi_qp * (-1)^{a_red^T k_qp} */
            acb_mul(g_val, g_val, phi_qp, P_hi);
            if (st->has_shift) {
                int parity = 0;
                for (slong i = 0; i < s; i++) {
                    if (((a_red >> i) & 1) && fmpz_is_odd(st->k_qp + i))
                        parity ^= 1;
                }
                if (parity) acb_neg(g_val, g_val);
            }

            /* theta_tilde[a_orig] = exp(-pi * d_a) * g_val */
            arb_set_fmpq(l_darb, d_base + a_red, P_hi);
            arb_mul(l_damp, l_darb, pi_val, P_hi);
            arb_neg(l_damp, l_damp);
            arb_exp(l_damp, l_damp, P_hi);
            acb_mul_arb(t_val, g_val, l_damp, P_hi);

            /* raw_log_scale = pi * (w^T Y^{-1} w - d_a) */
            fmpq_sub(diff_sc, wyinvw, d_base + a_red);
            arb_set_fmpq(l_scq, diff_sc, out_prec);
            arb_mul(out->raw_log_scale + a_orig, l_scq, pi_val, out_prec);

            acb_set_round(out->g + a_orig, g_val, out_prec);
            acb_set_round(out->theta_tilde + a_orig, t_val, out_prec);

            /* Check certified Euclidean error radius <= sqrt(rad_re^2 + rad_im^2) < 2^{-B} */
            mag_set(rad_re, arb_radref(acb_realref(out->g + a_orig)));
            mag_set(rad_im, arb_radref(acb_imagref(out->g + a_orig)));
            mag_hypot(rad_tot, rad_re, rad_im);
            double rg = mag_get_d(rad_tot);
            double l2g = mag_is_zero(rad_tot) ? -1e300 : mag_get_d_log2_approx(rad_tot);
            if (rg > loc_rad_g) loc_rad_g = rg;
            if (l2g > loc_l2_g) loc_l2_g = l2g;
            if (mag_cmp(rad_tot, target_mag) >= 0) loc_ok = 0;

            mag_set(rad_re, arb_radref(acb_realref(out->theta_tilde + a_orig)));
            mag_set(rad_im, arb_radref(acb_imagref(out->theta_tilde + a_orig)));
            mag_hypot(rad_tot, rad_re, rad_im);
            double rt = mag_get_d(rad_tot);
            double l2t = mag_is_zero(rad_tot) ? -1e300 : mag_get_d_log2_approx(rad_tot);
            if (rt > loc_rad_t) loc_rad_t = rt;
            if (l2t > loc_l2_t) loc_l2_t = l2t;
            if (mag_cmp(rad_tot, target_mag) >= 0) loc_ok = 0;
        }

        #pragma omp critical(s2_fin_reduce)
        {
            if (loc_rad_g > max_rad_g) max_rad_g = loc_rad_g;
            if (loc_rad_t > max_rad_tilde) max_rad_tilde = loc_rad_t;
            if (loc_l2_g > max_log2_g) max_log2_g = loc_l2_g;
            if (loc_l2_t > max_log2_tilde) max_log2_tilde = loc_l2_t;
            if (!loc_ok) prec_ok = 0;
        }

        acb_clear(g_val); acb_clear(t_val);
        arb_clear(l_darb); arb_clear(l_damp); arb_clear(l_scq);
        fmpq_clear(diff_sc);
        mag_clear(rad_re); mag_clear(rad_im); mag_clear(rad_tot);
    }

    out->diag.max_out_rad_g = max_rad_g;
    out->diag.max_out_rad_tilde = max_rad_tilde;
    out->diag.max_out_log2_rad_g = max_log2_g;
    out->diag.max_out_log2_rad_tilde = max_log2_tilde;

    mag_clear(target_mag);
    arb_clear(pi_val); arb_clear(d_arb); arb_clear(damp); arb_clear(scale_q);
    acb_clear(phi_qp);
    fmpq_clear(wyinvw);

    return prec_ok ? 0 : -1;
}
