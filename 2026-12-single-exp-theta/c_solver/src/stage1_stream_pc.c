#include "theta_solver.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <flint/arf.h>
#include <flint/fmpq_vec.h>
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
    const int is_shifted = (lock_hz != NULL && cur_z != NULL);

    eval_leading_vec(cur_0, qX0, n_cosets, j_top, 0, P_pc);
    arb_t tail_top;
    arb_init(tail_top);
    theta_top_tail_bound(tail_top, s, j_top, tau_re_lb, nv->gap_0, lam1_sq, P_pc);
    for (slong a = 0; a < n_cosets; a++)
        acb_add_error_arb(cur_0 + a, tail_top);

    if (is_shifted) {
        eval_leading_vec(cur_z, qXz, n_cosets, j_top, 1, P_pc);
        theta_top_tail_bound(tail_top, s, j_top, tau_re_lb, nv->gap_z, lam1_sq, P_pc);
        for (slong a = 0; a < n_cosets; a++)
            acb_add_error_arb(cur_z + a, tail_top);
    }
    arb_clear(tail_top);

    if (save_h0 != NULL) {
        for (slong l = j_top; l <= J_seed; l++) {
            eval_leading_vec(save_h0 + l * n_cosets, qX0, n_cosets, l, 0, P_pc);
            if (is_shifted && save_hz)
                eval_leading_vec(save_hz + l * n_cosets, qXz, n_cosets, l, 1, P_pc);
        }
    }

    acb_t tau_lvl, s_lead;
    acb_init(tau_lvl); acb_init(s_lead);
    arb_t abs_c;
    arb_init(abs_c);
    arf_t lb;
    arf_init(lb);
    int ok = 1;

    for (slong l = j_top - 1; l >= 0 && ok; l--) {
        acb_mul_2exp_si(tau_lvl, tau_pt, l + 1);
        if (theta_doubling_step_scalar_gap(
                tmp_G0, cur_0, NULL, nv->d0, NULL, nv->d_max_0, nv->gap_0, nv->gap_0_per_coset,
                tau_lvl, s, P_pc, L_bits, B_bits, 1, stats) != 0) {
            ok = 0; break;
        }
        if (is_shifted) {
            if (theta_doubling_step_scalar_gap(
                    tmp_Gz, cur_0, cur_z, nv->d0, nv->dz, nv->d_max_z, nv->gap_z, nv->gap_z_per_coset,
                    tau_lvl, s, P_pc, L_bits, B_bits, 1, stats) != 0) {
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
                if (a == 0) acb_one(s_lead);
                else {
                    eval_exp_i_pi_pow2_fmpq(s_lead, qX0 + a, l, P_pc);
                    acb_mul_2exp_si(s_lead, s_lead, 1);
                }
                if (!pc_sqrt_lock(cur_0 + a, tmp_G0 + a, s_lead, P_pc)) {
                    ok = 0; break;
                }
                if (is_shifted) {
                    eval_exp_i_pi_pow2_fmpq(s_lead, qXz + a, l, P_pc);
                    if (!pc_sqrt_lock(cur_z + a, tmp_Gz + a, s_lead, P_pc)) {
                        ok = 0; break;
                    }
                }
            }
        }
    }

    arf_clear(lb);
    arb_clear(abs_c);
    acb_clear(tau_lvl);
    acb_clear(s_lead);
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
    const int is_shifted = (lock_hz != NULL && cur_z != NULL && D_sum_z != NULL);

    eval_leading_vec(cur_0, qX0, n_cosets, j_top, 0, P_pc);
    arb_t tail_top;
    arb_init(tail_top);
    theta_top_tail_bound(tail_top, s, j_top, w_re_lb, nv->gap_0, lam1_sq, P_pc);
    for (slong a = 0; a < n_cosets; a++)
        acb_add_error_arb(cur_0 + a, tail_top);

    if (is_shifted) {
        eval_leading_vec(cur_z, qXz, n_cosets, j_top, 1, P_pc);
        theta_top_tail_bound(tail_top, s, j_top, w_re_lb, nv->gap_z, lam1_sq, P_pc);
        for (slong a = 0; a < n_cosets; a++)
            acb_add_error_arb(cur_z + a, tail_top);
    }
    arb_clear(tail_top);

    acb_t tau_lvl, s_lead, diff_c;
    acb_init(tau_lvl); acb_init(s_lead); acb_init(diff_c);
    arb_t diff_abs, g_abs;
    arb_init(diff_abs); arb_init(g_abs);
    double max_rel = 0.0;
    int ok = 1;

    for (slong l = j_top - 1; l >= 0 && ok; l--) {
        acb_mul_2exp_si(tau_lvl, w_m, l + 1);
        if (theta_doubling_step_scalar_gap(
                tmp_G0, cur_0, NULL, nv->d0, NULL, nv->d_max_0, nv->gap_0, nv->gap_0_per_coset,
                tau_lvl, s, P_pc, L_bits, B_bits, 1, stats) != 0) {
            ok = 0; break;
        }
        if (is_shifted) {
            if (theta_doubling_step_scalar_gap(
                    tmp_Gz, cur_0, cur_z, nv->d0, nv->dz, nv->d_max_z, nv->gap_z, nv->gap_z_per_coset,
                    tau_lvl, s, P_pc, L_bits, B_bits, 1, stats) != 0) {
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
                if (a == 0) acb_one(s_lead);
                else {
                    eval_exp_i_pi_pow2_fmpq(s_lead, qX0 + a, l, P_pc);
                    acb_mul_2exp_si(s_lead, s_lead, 1);
                }
                if (!pc_sqrt_lock(cur_0 + a, tmp_G0 + a, s_lead, P_pc)) {
                    ok = 0; break;
                }
                if (is_shifted) {
                    eval_exp_i_pi_pow2_fmpq(s_lead, qXz + a, l, P_pc);
                    if (!pc_sqrt_lock(cur_z + a, tmp_Gz + a, s_lead, P_pc)) {
                        ok = 0; break;
                    }
                }
            }
        }
    }

    if (max_rel_out) *max_rel_out = max_rel;
    arb_clear(diff_abs); arb_clear(g_abs);
    acb_clear(tau_lvl); acb_clear(s_lead); acb_clear(diff_c);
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
    slong j_top,
    slong J_seed,
    slong P_pc,
    slong L_bits,
    slong B_bits,
    slong *stream_evals_io,
    double *max_ratio_io,
    theta_doubling_stats_t *stats)
{
    const slong s = nv->s;
    const slong n_cosets = nv->n_cosets;
    const int is_shifted = (lock_hz != NULL && cur_z != NULL);

    /* Choose analyticity radius delta < t0_re balancing rho/delta vs majorant M_j */
    double delta = fmin(0.68 * t0_re, fmax(2.60 * rho, 0.45 * t0_re));
    if (rho >= 0.45 * delta || t0_re - delta <= 0.12 * t0_re)
        return -1;

    double min_re_disk = t0_re - rho;
    if (min_re_disk <= 0.12 * t0_re)
        return -1;

    /* Find highest level J_act_top <= J_seed not already constant-disk certified (< 1/8 tail) */
    slong J_act_top = -1;
    arb_t tail_chk, lim_const;
    arb_init(tail_chk); arb_init(lim_const);
    arb_set_si(lim_const, 1);
    arb_mul_2exp_si(lim_const, lim_const, -3); /* 1/8 */

    for (slong j = J_seed; j >= 0; j--) {
        theta_top_tail_bound(tail_chk, s, j, min_re_disk, nv->gap_0, lam1_sq, P_pc);
        int active_here = !arb_lt(tail_chk, lim_const);
        if (!active_here && is_shifted) {
            theta_top_tail_bound(tail_chk, s, j, min_re_disk, nv->gap_z, lam1_sq, P_pc);
            active_here = !arb_lt(tail_chk, lim_const);
        }
        if (active_here) {
            J_act_top = j;
            break;
        }
    }
    arb_clear(tail_chk); arb_clear(lim_const);

    /* If ALL levels 0..J_seed are constant-disk certified, zero samples needed! */
    if (J_act_top < 0) {
        if (step_ratio_out) *step_ratio_out = 0.05;
        return 0;
    }

    const slong L_act = J_act_top + 1;
    const slong tot_entries = L_act * n_cosets;

    /* Per-Coset Adaptive Constant-Disk Masking:
     * Certify via Theorem 2.2 which individual (a, j) pairs ALREADY satisfy tail < 1/8
     * across |t - t_0| <= rho (needing zero DFT sampling or modulus checks!). */
    uint8_t *act0 = (uint8_t *)calloc((size_t)tot_entries, sizeof(uint8_t));
    uint8_t *actz = is_shifted ? (uint8_t *)calloc((size_t)tot_entries, sizeof(uint8_t)) : NULL;
    uint8_t *lvl_act = (uint8_t *)calloc((size_t)L_act, sizeof(uint8_t));
    {
        arb_t tc, lc;
        arb_init(tc); arb_init(lc);
        arb_set_si(lc, 1);
        arb_mul_2exp_si(lc, lc, -3); /* 1/8 */
        for (slong j = 0; j < L_act; j++) {
            const slong off = j * n_cosets;
            for (slong a = 0; a < n_cosets; a++) {
                theta_top_tail_bound(tc, s, j, min_re_disk, nv->gap_0_per_coset + a, lam1_sq, P_pc);
                if (!arb_lt(tc, lc)) {
                    act0[off + a] = 1;
                    lvl_act[j] = 1;
                }
                if (is_shifted) {
                    theta_top_tail_bound(tc, s, j, min_re_disk, nv->gap_z_per_coset + a, lam1_sq, P_pc);
                    if (!arb_lt(tc, lc)) {
                        actz[off + a] = 1;
                        lvl_act[j] = 1;
                    }
                }
            }
        }
        arb_clear(tc); arb_clear(lc);
    }

    int any_active = 0;
    for (slong j = 0; j < L_act; j++) if (lvl_act[j]) any_active = 1;
    if (!any_active) {
        free(act0); if (actz) free(actz); free(lvl_act);
        if (step_ratio_out) *step_ratio_out = 0.05;
        return 0;
    }

    /* 1. Compute exact G_{a, l}(t_0) for ALL l = 0..J_act_top ONCE per t_0 */
    if (!(*center_valid_io) || *center_J_act_io < J_act_top) {
        if (pc_eval_point_all_levels(
                G0_all, is_shifted ? Gz_all : NULL, min_G_cache,
                NULL, NULL, cur_0, cur_z, tmp_G0, tmp_Gz,
                lock_h0, lock_hz, t_0, t0_re, qX0, qXz, lam1_sq, nv,
                j_top, J_act_top, J_seed, P_pc, L_bits, B_bits, stats) != 0) {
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

    /* 2. Choose minimal even N_use in {4, 6, 8, 12, 16, 24, 32, 48, 64} so aliasing tail
     *    T_alias(rho, delta, N_use, M_j) <= 0.12 * (15/16) * min_G_act[j] for ALL active j! */
    static const slong N_sched[9] = {4, 6, 8, 12, 16, 24, 32, 48, 64};
    arb_ptr M_arr = _arb_vec_init(L_act);
    arb_ptr tail_arr = _arb_vec_init(L_act);
    arb_t t_cap;
    arb_init(t_cap);

    for (slong j = 0; j < L_act; j++) {
        double scale_an = ldexp(t0_re - delta, (int)j) * lam1_sq_d;
        double log2_M_j = 2.0 * theta_shell_log2_E(s, scale_an);
        arb_one(M_arr + j);
        arb_mul_2exp_si(M_arr + j, M_arr + j, (slong)ceil(log2_M_j) + 1);
    }

    slong N_use = -1;
    for (int ni = 0; ni < 9; ni++) {
        slong Nc = N_sched[ni];
        int tail_ok = 1;
        for (slong j = 0; j < L_act; j++) {
            if (!lvl_act[j]) continue;
            pc_aliasing_tail_arb(tail_arr + j, M_arr + j, rho, delta, Nc, 96);
            arb_set_d(t_cap, 0.12 * 0.9375 * min_G_act[j]);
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

    /* 3. Zero-waste first-point evaluation at m_first = N_use / 2 (exact w = t_0 - rho):
     *    Accumulates straight into D_sum AND predicts if rho is oversized before evaluating N_use - 1 points! */
    const slong m_first = N_use / 2;
    acb_t w_first;
    arb_t r_arb;
    acb_init(w_first);
    arb_init(r_arb);
    arb_set_d(r_arb, rho);
    acb_sub_arb(w_first, t_0, r_arb, P_pc);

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
        qX0, qXz, lam1_sq, nv, j_top, J_act_top, J_seed, P_pc, L_bits, B_bits, stats) == 0);
    if (stream_evals_io) (*stream_evals_io)++;
    acb_clear(w_first);

    if (!ok) {
        free(act0); if (actz) free(actz); free(lvl_act);
        arb_clear(r_arb);
        _arb_vec_clear(tail_arr, L_act);
        if (suggest_scale_out) *suggest_scale_out = 0.50;
        return -2;
    }

    /* Fast pre-screen: if (N_use - 1) * first_max_rel > 1.25 * 0.9375, shrink immediately! */
    double pred_r = ((double)(N_use - 1) * first_max_rel) / 0.9375;
    if (pred_r > 1.25) {
        double sc = 0.80 / pred_r;
        if (sc > 0.72) sc = 0.72;
        if (sc < 0.25) sc = 0.25;
        if (suggest_scale_out) *suggest_scale_out = sc;
        free(act0); if (actz) free(actz); free(lvl_act);
        arb_clear(r_arb);
        _arb_vec_clear(tail_arr, L_act);
        return -2;
    }

    /* 4. Stream remaining N_use - 1 circle points (parallelized across cores when M = 1 and s >= 4!) */
    int use_omp = 0;
#ifdef _OPENMP
    if (!omp_in_parallel() && n_cosets >= 16 && N_use >= 4 && omp_get_max_threads() > 1)
        use_omp = 1;
#endif

    if (use_omp) {
#ifdef _OPENMP
        int par_ok = 1;
        slong par_evals = 0;
        slong n_thr = N_use - 1;
        if (n_thr > omp_get_max_threads()) n_thr = omp_get_max_threads();
        #pragma omp parallel num_threads(n_thr)
        {
            acb_ptr l_cur0 = _acb_vec_init(n_cosets);
            acb_ptr l_curz = is_shifted ? _acb_vec_init(n_cosets) : NULL;
            acb_ptr l_tmp0 = _acb_vec_init(n_cosets);
            acb_ptr l_tmpz = is_shifted ? _acb_vec_init(n_cosets) : NULL;
            arb_ptr l_D0   = _arb_vec_init(tot_entries);
            arb_ptr l_Dz   = is_shifted ? _arb_vec_init(tot_entries) : NULL;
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
                        qX0, qXz, lam1_sq, nv, j_top, J_act_top, J_seed, P_pc, L_bits, B_bits, &l_stats) != 0) {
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
            _arb_vec_clear(l_D0, tot_entries);
            _acb_vec_clear(l_cur0, n_cosets);
            _acb_vec_clear(l_tmp0, n_cosets);
            if (is_shifted) {
                _arb_vec_clear(l_Dz, tot_entries);
                _acb_vec_clear(l_curz, n_cosets);
                _acb_vec_clear(l_tmpz, n_cosets);
            }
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
                    qX0, qXz, lam1_sq, nv, j_top, J_act_top, J_seed, P_pc, L_bits, B_bits, stats) != 0) {
                ok = 0;
                break;
            }
            if (stream_evals_io) (*stream_evals_io)++;
        }

        arf_clear(lb_loc);
        arb_clear(ang); arb_clear(sv); arb_clear(cv);
        acb_clear(w_m);
    }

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
        return 0;
    }
    return -1;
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
    const acb_t tau_start,
    const acb_t tau_end,
    const fmpq *qX0,
    const fmpq *qXz,
    const fmpq_t lam1_sq,
    double lam1_sq_d,
    const theta_node_voronoi_t *nv,
    slong J_seed,
    slong J_init,
    slong P_pc,
    slong L_bits,
    slong B_bits,
    slong *K_steps_io,
    slong *stream_evals_io,
    double *max_ratio_io,
    theta_doubling_stats_t *stats)
{
    const slong n_cosets = nv->n_cosets;
    const slong h_len = (J_seed + 1) * n_cosets;
    const int is_shifted = (hints_z != NULL);

    acb_t t_cur, t_nxt, dir_seg, step_vec;
    acb_init(t_cur); acb_init(t_nxt); acb_init(dir_seg); acb_init(step_vec);
    acb_set(t_cur, tau_start);
    acb_sub(dir_seg, tau_end, tau_start, P_pc);

    arb_t len_a, frac_a;
    arb_init(len_a); arb_init(frac_a);
    acb_abs(len_a, dir_seg, 64);
    double total_len = arf_get_d(arb_midref(len_a), ARF_RND_NEAR);
    if (total_len < 1e-14) {
        acb_clear(t_cur); acb_clear(t_nxt); acb_clear(dir_seg); acb_clear(step_vec);
        arb_clear(len_a); arb_clear(frac_a);
        return 0;
    }

    double *min_G_cache = (double *)malloc((size_t)(J_seed + 1) * sizeof(double));
    if (!min_G_cache) {
        acb_clear(t_cur); acb_clear(t_nxt); acb_clear(dir_seg); acb_clear(step_vec);
        arb_clear(len_a); arb_clear(frac_a);
        return -1;
    }

    double s_pos = 0.0;
    double rho_hint_frac = 0.25; /* fraction of t0_re (max 0.28 * t0_re) */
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

        double rho_max = 0.28 * t0_re;
        double rho = fmin(rho_max, rho_hint_frac * t0_re);
        if (rho > 1.05 * rem_len)
            rho = fmin(rho_max, 1.05 * rem_len);
        if (rho < 1e-9 * t0_re) {
            seg_ok = 0;
            break;
        }

        double min_re_disk = t0_re - rho;
        slong j_top = J_init - (slong)floor(log2(min_re_disk > 1.0 ? min_re_disk : 1.0)) + 1;
        if (j_top > J_init) j_top = J_init;
        if (j_top < 0) j_top = 0;

        int certified = 0;
        int center_valid = 0;
        slong center_J_act = -1;
        double step_ratio = 0.80;

        for (int b_try = 0; b_try < 28 && !certified; b_try++) {
            if (rho < 1e-8 * t0_re)
                break;

            double suggest_sc = 0.55;
            int rc_c = pc_certify_single_circle(
                &step_ratio, &suggest_sc,
                t_cur, t0_re, rho,
                hints_0, hints_z,
                next_h0, is_shifted ? next_hz : NULL,
                &center_valid, &center_J_act, min_G_cache,
                cur_0, cur_z, tmp_G0, tmp_Gz,
                D_sum_0, D_sum_z, qX0, qXz, lam1_sq, lam1_sq_d, nv,
                j_top, J_seed, P_pc, L_bits, B_bits,
                stream_evals_io, max_ratio_io, stats);
            if (rc_c == 0) {
                certified = 1;
                break;
            }
            rho *= (rc_c == -2) ? suggest_sc : 0.60;
            min_re_disk = t0_re - rho;
            j_top = J_init - (slong)floor(log2(min_re_disk > 1.0 ? min_re_disk : 1.0)) + 1;
            if (j_top > J_init) j_top = J_init;
            if (j_top < 0) j_top = 0;
        }

        if (!certified) {
            seg_ok = 0;
            break;
        }

        /* Advance directly inside the certified closed disk |t_nxt - t_cur| <= rho (NO concentric loss!) */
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

        arf_init(lb_re);
        arb_get_lbound_arf(lb_re, acb_realref(t_nxt), 64);
        double tnxt_re = arf_get_d(lb_re, ARF_RND_DOWN);
        arf_clear(lb_re);

        /* Lock exact certified hints at t_nxt (guaranteed 0%-error analytic branch!) */
        if (pc_eval_point_all_levels(
                NULL, NULL, NULL,
                next_h0, is_shifted ? next_hz : NULL,
                cur_0, cur_z, tmp_G0, tmp_Gz,
                hints_0, hints_z, t_nxt, tnxt_re, qX0, qXz, lam1_sq, nv,
                j_top, 0, J_seed, P_pc, L_bits, B_bits, stats) != 0) {
            seg_ok = 0;
            break;
        }
        if (stream_evals_io) (*stream_evals_io)++;

        _acb_vec_set(hints_0, next_h0, h_len);
        if (is_shifted) _acb_vec_set(hints_z, next_hz, h_len);
        acb_set(t_cur, t_nxt);
        s_pos = s_nxt;
        seg_steps++;
        if (K_steps_io) (*K_steps_io)++;

        /* Smooth proportional step-size controller targeting step_ratio ~ 0.80 */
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

/* ============================================================================
 * Public Streaming Discrete Poisson-Cauchy Zero-Error Las Vegas API
 * ============================================================================ */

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

    double tau_0_d = ldexp(1.0, (int)J_seed);
    if (tau_0_d < 1.0) tau_0_d = 1.0;

    acb_t t_start, t_end, t_mid;
    acb_init(t_start); acb_init(t_end); acb_init(t_mid);
    acb_set_d(t_start, tau_0_d);
    acb_one(t_end);

    slong K_steps = 0;
    slong stream_evals = 0;
    double max_ratio = 0.0;

    _acb_vec_set(bak_h0, hints_0, h_len);
    if (is_shifted) _acb_vec_set(bak_hz, hints_z, h_len);

    int ok = (pc_walk_certified_segment(
        hints_0, hints_z, next_h0, next_hz,
        cur_0, cur_z, tmp_G0, tmp_Gz,
        D_sum_0, D_sum_z, t_start, t_end,
        qX0, qXz, lam1_sq, lam1_sq_d, nv,
        J_seed, J_init, P_pc, L_bits, B_bits,
        &K_steps, &stream_evals, &max_ratio, stats) == 0);

    if (!ok) {
        theta_rng_t rng;
        theta_rng_seed(&rng, detour_seed ^ 0x5151CACC12345678ULL);
        for (int dtry = 0; dtry < 3 && !ok; dtry++) {
            _acb_vec_set(hints_0, bak_h0, h_len);
            if (is_shifted) _acb_vec_set(hints_z, bak_hz, h_len);

            double mid_re = 0.5 * (tau_0_d + 1.0);
            if (mid_re > 4.0) mid_re = 2.0 + 2.0 * theta_rng_uniform01(&rng);
            double sgn = (dtry & 1) ? -1.0 : 1.0;
            double mid_im = sgn * (0.4 + 0.5 * theta_rng_uniform01(&rng)) * mid_re;
            acb_set_d_d(t_mid, mid_re, mid_im);

            if (pc_walk_certified_segment(
                    hints_0, hints_z, next_h0, next_hz,
                    cur_0, cur_z, tmp_G0, tmp_Gz,
                    D_sum_0, D_sum_z, t_start, t_mid,
                    qX0, qXz, lam1_sq, lam1_sq_d, nv,
                    J_seed, J_init, P_pc, L_bits, B_bits,
                    &K_steps, &stream_evals, &max_ratio, stats) == 0) {
                if (pc_walk_certified_segment(
                        hints_0, hints_z, next_h0, next_hz,
                        cur_0, cur_z, tmp_G0, tmp_Gz,
                        D_sum_0, D_sum_z, t_mid, t_end,
                        qX0, qXz, lam1_sq, lam1_sq_d, nv,
                        J_seed, J_init, P_pc, L_bits, B_bits,
                        &K_steps, &stream_evals, &max_ratio, stats) == 0) {
                    ok = 1;
                }
            }
        }
    }

    acb_clear(t_start); acb_clear(t_end); acb_clear(t_mid);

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
