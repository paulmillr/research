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
 * Internal Exact Phase & Branch-Safe Square-Root Helpers (d = 1 Scalar Mode)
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

/* Algorithm A.3 Step 3 scalar half-plane guard:
 * Locks w = sqrt(G) to hint and certifies in Arb ball arithmetic:
 *   (1) !acb_contains_zero(G)
 *   (2) Re(w * conj(hint)) >= (3/4) * |w| * |hint|
 *   (3) |w - hint| / max(|w|, |hint|) < max_step_rat (e.g. 0.35).
 * Returns 1 iff certified, 0 otherwise. */
static int arc_sqrt_guard_step(
    acb_t w_out,
    const acb_t G,
    const acb_t hint,
    const arb_t lim_step,
    double *step_rat_d_out,
    slong prec)
{
    if (acb_contains_zero(G))
        return 0;

    acb_sqrt_branch_safe(w_out, G, prec);

    arb_t dot, t1, t2, aw, ah, rhs_cos;
    arb_init(dot); arb_init(t1); arb_init(t2);
    arb_init(aw); arb_init(ah); arb_init(rhs_cos);

    arb_mul(t1, acb_realref(w_out), acb_realref(hint), prec);
    arb_mul(t2, acb_imagref(w_out), acb_imagref(hint), prec);
    arb_add(dot, t1, t2, prec);

    if (arb_is_negative(dot)) {
        acb_neg(w_out, w_out);
        arb_neg(dot, dot);
    } else if (!arb_is_positive(dot)) {
        arb_clear(dot); arb_clear(t1); arb_clear(t2);
        arb_clear(aw); arb_clear(ah); arb_clear(rhs_cos);
        return 0;
    }

    acb_abs(aw, w_out, prec);
    acb_abs(ah, hint, prec);
    arb_mul(rhs_cos, aw, ah, prec);
    arb_mul_si(rhs_cos, rhs_cos, 3, prec);
    arb_mul_2exp_si(rhs_cos, rhs_cos, -2); /* 3/4 |w| |hint| */

    int ok = arb_ge(dot, rhs_cos);
    if (ok) {
        acb_t diff;
        arb_t ad, mx, srat;
        acb_init(diff); arb_init(ad); arb_init(mx); arb_init(srat);
        acb_sub(diff, w_out, hint, prec);
        acb_abs(ad, diff, prec);
        arb_max(mx, aw, ah, prec);
        arb_div(srat, ad, mx, prec);
        ok = arb_lt(srat, lim_step);
        if (ok && step_rat_d_out) {
            arf_t ub;
            arf_init(ub);
            arb_get_ubound_arf(ub, srat, 64);
            double v = arf_get_d(ub, ARF_RND_UP);
            if (v > *step_rat_d_out) *step_rat_d_out = v;
            arf_clear(ub);
        }
        acb_clear(diff); arb_clear(ad); arb_clear(mx); arb_clear(srat);
    }

    arb_clear(dot); arb_clear(t1); arb_clear(t2);
    arb_clear(aw); arb_clear(ah); arb_clear(rhs_cos);
    return ok;
}

/* ============================================================================
 * Evaluate One Scalar Arc Point h_pt (d = 1, N_pts = 1, O(2^s * P_arc) RAM)
 * ============================================================================ */

static int eval_scalar_arc_point(
    acb_ptr cand_h0,           /* length (J_seed + 1) * n_cosets */
    acb_ptr cand_hz,           /* length (J_seed + 1) * n_cosets, or NULL */
    acb_srcptr prev_h0,        /* length (J_seed + 1) * n_cosets */
    acb_srcptr prev_hz,        /* length (J_seed + 1) * n_cosets, or NULL */
    acb_ptr cur_0,             /* length n_cosets scratch */
    acb_ptr G_0,               /* length n_cosets scratch */
    acb_ptr cur_z,             /* length n_cosets scratch, or NULL */
    acb_ptr G_z,               /* length n_cosets scratch, or NULL */
    const acb_t tau_h,         /* complex tau_cur + dt * h_pt */
    double tau_re_lb,
    const fmpq *qX0,
    const fmpq *qXz,
    const fmpq_t lam1_sq,
    const theta_node_voronoi_t *nv,
    slong j_top,
    slong J_seed,
    slong P_arc,
    slong L_bits,
    slong B_bits,
    const arb_t lim_step,
    double *max_step_io,
    theta_doubling_stats_t *stats)
{
    const slong s = nv->s;
    const slong n_cosets = nv->n_cosets;
    const int is_shifted = (cand_hz != NULL && cur_z != NULL);

    /* Seed top level j_top from unique-minimizer leading terms + certified tail */
    eval_leading_vec(cur_0, qX0, n_cosets, j_top, 0, P_arc);
    arb_t tail_top;
    arb_init(tail_top);
    theta_top_tail_bound(tail_top, s, j_top, tau_re_lb, nv->gap_0, lam1_sq, P_arc);
    for (slong a = 0; a < n_cosets; a++)
        acb_add_error_arb(cur_0 + a, tail_top);

    if (is_shifted) {
        eval_leading_vec(cur_z, qXz, n_cosets, j_top, 1, P_arc);
        theta_top_tail_bound(tail_top, s, j_top, tau_re_lb, nv->gap_z, lam1_sq, P_arc);
        for (slong a = 0; a < n_cosets; a++)
            acb_add_error_arb(cur_z + a, tail_top);
    }
    arb_clear(tail_top);

    /* If j_top <= J_seed, copy leading terms into cand_h[j_top..J_seed] */
    for (slong j = j_top; j <= J_seed; j++) {
        eval_leading_vec(cand_h0 + j * n_cosets, qX0, n_cosets, j, 0, P_arc);
        if (is_shifted)
            eval_leading_vec(cand_hz + j * n_cosets, qXz, n_cosets, j, 1, P_arc);
    }

    acb_t tau_level;
    acb_init(tau_level);
    int pt_ok = 1;
    double loc_max_step = 0.0;

    for (slong j = j_top - 1; j >= 0 && pt_ok; j--) {
        acb_mul_2exp_si(tau_level, tau_h, j + 1);

        if (theta_doubling_step_scalar_gap(
                G_0, cur_0, NULL, nv->d0, NULL, nv->d_max_0, nv->gap_0, nv->gap_0_per_coset,
                tau_level, s, P_arc, L_bits, B_bits, 1, stats) != 0) {
            pt_ok = 0;
            break;
        }
        if (is_shifted) {
            if (theta_doubling_step_scalar_gap(
                    G_z, cur_0, cur_z, nv->d0, nv->dz, nv->d_max_z, nv->gap_z, nv->gap_z_per_coset,
                    tau_level, s, P_arc, L_bits, B_bits, 1, stats) != 0) {
                pt_ok = 0;
                break;
            }
        }

        const int is_active = (j <= J_seed);

        #pragma omp parallel for schedule(static) if (!omp_in_parallel() && n_cosets >= 512)
        for (slong a = 0; a < n_cosets; a++) {
            int ok_flag;
            #pragma omp atomic read
            ok_flag = pt_ok;
            if (!ok_flag) continue;

            double my_step = 0.0;
            acb_t s_lead, w_val;
            acb_init(s_lead);
            acb_init(w_val);

            /* Unshifted coset a */
            int done_0 = 0;
            {
                arb_t tail_a, lim_p;
                arb_init(tail_a); arb_init(lim_p);
                theta_top_tail_bound(tail_a, s, j, tau_re_lb, nv->gap_0_per_coset + a, lam1_sq, P_arc);
                arb_one(lim_p);
                arb_mul_2exp_si(lim_p, lim_p, -P_arc);
                if (arb_lt(tail_a, lim_p)) {
                    if (a == 0) acb_one(s_lead);
                    else {
                        eval_exp_i_pi_pow2_fmpq(s_lead, qX0 + a, j, P_arc);
                        acb_mul_2exp_si(s_lead, s_lead, 1);
                    }
                    acb_set(cur_0 + a, s_lead);
                    acb_add_error_arb(cur_0 + a, tail_a);
                    if (is_active) {
                        acb_set(cand_h0 + j * n_cosets + a, s_lead);
                        mag_zero(arb_radref(acb_realref(cand_h0 + j * n_cosets + a)));
                        mag_zero(arb_radref(acb_imagref(cand_h0 + j * n_cosets + a)));
                    }
                    done_0 = 1;
                }
                arb_clear(tail_a); arb_clear(lim_p);
            }

            if (!done_0) {
                if (is_active) {
                    if (!arc_sqrt_guard_step(w_val, G_0 + a, prev_h0 + j * n_cosets + a,
                                             lim_step, &my_step, P_arc)) {
                        #pragma omp atomic write
                        pt_ok = 0;
                        acb_clear(s_lead); acb_clear(w_val);
                        continue;
                    }
                    acb_set(cur_0 + a, w_val);
                    acb_set(cand_h0 + j * n_cosets + a, w_val);
                    mag_zero(arb_radref(acb_realref(cand_h0 + j * n_cosets + a)));
                    mag_zero(arb_radref(acb_imagref(cand_h0 + j * n_cosets + a)));
                } else {
                    if (a == 0) acb_one(s_lead);
                    else {
                        eval_exp_i_pi_pow2_fmpq(s_lead, qX0 + a, j, P_arc);
                        acb_mul_2exp_si(s_lead, s_lead, 1);
                    }
                    if (!arc_sqrt_guard_step(w_val, G_0 + a, s_lead, lim_step, NULL, P_arc)) {
                        #pragma omp atomic write
                        pt_ok = 0;
                        acb_clear(s_lead); acb_clear(w_val);
                        continue;
                    }
                    acb_set(cur_0 + a, w_val);
                }
            }

            /* Shifted coset a */
            if (is_shifted) {
                int done_z = 0;
                {
                    arb_t tail_a, lim_p;
                    arb_init(tail_a); arb_init(lim_p);
                    theta_top_tail_bound(tail_a, s, j, tau_re_lb, nv->gap_z_per_coset + a, lam1_sq, P_arc);
                    arb_one(lim_p);
                    arb_mul_2exp_si(lim_p, lim_p, -P_arc);
                    if (arb_lt(tail_a, lim_p)) {
                        eval_exp_i_pi_pow2_fmpq(s_lead, qXz + a, j, P_arc);
                        acb_set(cur_z + a, s_lead);
                        acb_add_error_arb(cur_z + a, tail_a);
                        if (is_active) {
                            acb_set(cand_hz + j * n_cosets + a, s_lead);
                            mag_zero(arb_radref(acb_realref(cand_hz + j * n_cosets + a)));
                            mag_zero(arb_radref(acb_imagref(cand_hz + j * n_cosets + a)));
                        }
                        done_z = 1;
                    }
                    arb_clear(tail_a); arb_clear(lim_p);
                }

                if (!done_z) {
                    if (is_active) {
                        if (!arc_sqrt_guard_step(w_val, G_z + a, prev_hz + j * n_cosets + a,
                                                 lim_step, &my_step, P_arc)) {
                            #pragma omp atomic write
                            pt_ok = 0;
                            acb_clear(s_lead); acb_clear(w_val);
                            continue;
                        }
                        acb_set(cur_z + a, w_val);
                        acb_set(cand_hz + j * n_cosets + a, w_val);
                        mag_zero(arb_radref(acb_realref(cand_hz + j * n_cosets + a)));
                        mag_zero(arb_radref(acb_imagref(cand_hz + j * n_cosets + a)));
                    } else {
                        eval_exp_i_pi_pow2_fmpq(s_lead, qXz + a, j, P_arc);
                        if (!arc_sqrt_guard_step(w_val, G_z + a, s_lead, lim_step, NULL, P_arc)) {
                            #pragma omp atomic write
                            pt_ok = 0;
                            acb_clear(s_lead); acb_clear(w_val);
                            continue;
                        }
                        acb_set(cur_z + a, w_val);
                    }
                }
            }

            acb_clear(s_lead);
            acb_clear(w_val);

            if (my_step > 0.0) {
                #pragma omp critical
                {
                    if (my_step > loc_max_step) loc_max_step = my_step;
                }
            }
        }
    }

    acb_clear(tau_level);
    if (pt_ok && max_step_io && loc_max_step > *max_step_io)
        *max_step_io = loc_max_step;
    return pt_ok ? 0 : -1;
}

/* Walk a linear complex ray segment h_start -> h_end using adaptive step bisection.
 * Updates arc_h0 / arc_hz in place on success; returns 0 on success, -1 on failure. */
static int walk_shared_arc_segment(
    acb_ptr arc_h0,
    acb_ptr arc_hz,
    acb_ptr cand_h0,
    acb_ptr cand_hz,
    acb_ptr cur_0,
    acb_ptr G_0,
    acb_ptr cur_z,
    acb_ptr G_z,
    const acb_t h_start,
    const acb_t h_end,
    double tau_cur,
    double dt,
    const fmpq *qX0,
    const fmpq *qXz,
    const fmpq_t lam1_sq,
    const theta_node_voronoi_t *nv,
    slong j_top,
    slong J_seed,
    slong P_arc,
    slong L_bits,
    slong B_bits,
    const arb_t lim_step,
    slong *arc_evals_io,
    double *max_step_io,
    theta_doubling_stats_t *stats)
{
    const slong n_cosets = nv->n_cosets;
    const slong h_len = (J_seed + 1) * n_cosets;
    const int is_shifted = (arc_hz != NULL);

    acb_t dh, h_pt, tau_h;
    arb_t u_arb, tcur_a, dt_a;
    acb_init(dh); acb_init(h_pt); acb_init(tau_h);
    arb_init(u_arb); arb_init(tcur_a); arb_init(dt_a);

    acb_sub(dh, h_end, h_start, P_arc);
    arb_set_d(tcur_a, tau_cur);
    arb_set_d(dt_a, dt);

    double u = 0.0;
    double du = 0.25;
    slong steps_used = 0;
    const slong max_seg_steps = 256;
    int seg_ok = 1;

    while (u < 1.0 - 1e-14 && seg_ok) {
        if (steps_used >= max_seg_steps) {
            seg_ok = 0;
            break;
        }
        double u_nxt = u + du;
        if (u_nxt > 1.0 - 1e-12) u_nxt = 1.0;

        arb_set_d(u_arb, u_nxt);
        acb_mul_arb(h_pt, dh, u_arb, P_arc);
        acb_add(h_pt, h_pt, h_start, P_arc);

        acb_mul_arb(tau_h, h_pt, dt_a, P_arc);
        acb_add_arb(tau_h, tau_h, tcur_a, P_arc);

        arf_t lb_re;
        arf_init(lb_re);
        arb_get_lbound_arf(lb_re, acb_realref(tau_h), 64);
        double tau_re_lb = arf_get_d(lb_re, ARF_RND_DOWN);
        arf_clear(lb_re);

        int pt_rc = -1;
        if (tau_re_lb > 0.05 * tau_cur) {
            pt_rc = eval_scalar_arc_point(
                cand_h0, cand_hz, arc_h0, arc_hz,
                cur_0, G_0, cur_z, G_z,
                tau_h, tau_re_lb, qX0, qXz, lam1_sq, nv,
                j_top, J_seed, P_arc, L_bits, B_bits,
                lim_step, max_step_io, stats);
            steps_used++;
            if (arc_evals_io) (*arc_evals_io)++;
        }

        if (pt_rc == 0) {
            _acb_vec_set(arc_h0, cand_h0, h_len);
            if (is_shifted) _acb_vec_set(arc_hz, cand_hz, h_len);
            u = u_nxt;
            if (du < 0.25) du *= 2.0;
            if (du > 0.25) du = 0.25;
        } else {
            du *= 0.5;
            if (du < 1e-7) {
                seg_ok = 0;
                break;
            }
        }
    }

    acb_clear(dh); acb_clear(h_pt); acb_clear(tau_h);
    arb_clear(u_arb); arb_clear(tcur_a); arb_clear(dt_a);
    return seg_ok ? 0 : -1;
}

/* ============================================================================
 * Public Algorithm A.3: Shared-Arc d = 1 Monte Carlo RAM-Compression Stage 1
 * ============================================================================ */

int theta_stage1_shared_arc_sign_lock(
    acb_ptr hints_0_out,
    acb_ptr hints_z_out,
    const fmpq_mat_t X_k,
    const fmpq_mat_t Y_k,
    const fmpq *u_k,
    const theta_node_voronoi_t *nv,
    slong J_seed,
    slong J_init,
    slong P_arc,
    slong L_bits,
    slong B_bits,
    uint64_t arc_seed,
    theta_stage1_cert_t *cert,
    theta_doubling_stats_t *stats)
{
    const slong s = nv->s;
    const slong n_cosets = nv->n_cosets;
    const int is_shifted = (hints_z_out != NULL && u_k != NULL);

    if (J_init < J_seed) J_init = J_seed;
    const slong h_len = (J_seed + 1) * n_cosets;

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

    /* Exact lam1_sq(Y_k) */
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

    /* Strictly O(2^s * P_arc) scalar working buffers (d = 1, N_fft = 1) */
    acb_ptr hints_0 = _acb_vec_init(h_len);
    acb_ptr hints_z = is_shifted ? _acb_vec_init(h_len) : NULL;
    acb_ptr arc_h0  = _acb_vec_init(h_len);
    acb_ptr arc_hz  = is_shifted ? _acb_vec_init(h_len) : NULL;
    acb_ptr cand_h0 = _acb_vec_init(h_len);
    acb_ptr cand_hz = is_shifted ? _acb_vec_init(h_len) : NULL;

    acb_ptr cur_0 = _acb_vec_init(n_cosets);
    acb_ptr G_0   = _acb_vec_init(n_cosets);
    acb_ptr cur_z = is_shifted ? _acb_vec_init(n_cosets) : NULL;
    acb_ptr G_z   = is_shifted ? _acb_vec_init(n_cosets) : NULL;

    for (slong j = 0; j <= J_seed; j++) {
        eval_leading_vec(hints_0 + j * n_cosets, qX0, n_cosets, j, 0, P_arc);
        if (is_shifted)
            eval_leading_vec(hints_z + j * n_cosets, qXz, n_cosets, j, 1, P_arc);
    }

    arb_t lim_step;
    arb_init(lim_step);
    arb_set_si(lim_step, 35);
    arb_div_si(lim_step, lim_step, 100, P_arc); /* 0.35 relative step guard */

    theta_rng_t arc_rng;
    theta_rng_seed(&arc_rng, arc_seed ^ 0xA3A3A3A355AA33CCULL);

    double tau_cur = ldexp(1.0, (int)J_seed);
    if (tau_cur < 1.0) tau_cur = 1.0;

    static const double eta_sched[5] = {0.25, 0.125, 0.0625, 0.03125, 0.015625};
    const double pi_d = 3.14159265358979323846;

    int all_ok = 1;
    slong K = 0;
    slong arc_evals = 0;
    double max_step_ratio = 0.0;

    acb_t h0_pt, h1_pt, z_mid;
    acb_init(h0_pt); acb_init(h1_pt); acb_init(z_mid);
    acb_zero(h0_pt);
    acb_one(h1_pt);

    while (tau_cur > 1.0 + 1e-12 && all_ok) {
        int step_accepted = 0;

        for (int ei = 0; ei < 5 && !step_accepted; ei++) {
            double eta = eta_sched[ei];
            double tau_nxt = tau_cur * (1.0 - eta);
            if (tau_nxt < 1.0) tau_nxt = 1.0;
            double dt = tau_nxt - tau_cur;

            slong j_top = J_init - (slong)floor(log2(tau_nxt > 1.0 ? tau_nxt : 1.0)) + 1;
            if (j_top > J_init) j_top = J_init;
            if (j_top < 0) j_top = 0;

            /* Try up to 4 independent Shared-Arc angle pairs (th1, th2) per (m, eta):
             * th1 in [pi/6, pi/3], th2 in [2*pi/3, 5*pi/6] (Alg. A.3 Step 1). */
            for (int rtry = 0; rtry < 4 && !step_accepted; rtry++) {
                double th1 = (rtry == 0) ? 0.75 : (pi_d / 6.0 + (pi_d / 6.0) * theta_rng_uniform01(&arc_rng));
                double th2 = (rtry == 0) ? 2.35 : (2.0 * pi_d / 3.0 + (pi_d / 6.0) * theta_rng_uniform01(&arc_rng));
                double r_mid = sin(th2) / sin(th2 - th1);
                acb_set_d_d(z_mid, r_mid * cos(th1), r_mid * sin(th1));

                _acb_vec_set(arc_h0, hints_0, h_len);
                if (is_shifted) _acb_vec_set(arc_hz, hints_z, h_len);

                int rc1 = walk_shared_arc_segment(
                    arc_h0, arc_hz, cand_h0, cand_hz,
                    cur_0, G_0, cur_z, G_z,
                    h0_pt, z_mid, tau_cur, dt,
                    qX0, qXz, lam1_sq, nv, j_top, J_seed, P_arc, L_bits, B_bits,
                    lim_step, &arc_evals, &max_step_ratio, stats);

                if (rc1 == 0) {
                    int rc2 = walk_shared_arc_segment(
                        arc_h0, arc_hz, cand_h0, cand_hz,
                        cur_0, G_0, cur_z, G_z,
                        z_mid, h1_pt, tau_cur, dt,
                        qX0, qXz, lam1_sq, nv, j_top, J_seed, P_arc, L_bits, B_bits,
                        lim_step, &arc_evals, &max_step_ratio, stats);
                    if (rc2 == 0) {
                        _acb_vec_set(hints_0, arc_h0, h_len);
                        if (is_shifted) _acb_vec_set(hints_z, arc_hz, h_len);
                        tau_cur = tau_nxt;
                        K++;
                        step_accepted = 1;
                    }
                }
            }
        }

        if (!step_accepted)
            all_ok = 0;
    }

    acb_clear(h0_pt); acb_clear(h1_pt); acb_clear(z_mid);

    if (all_ok) {
        _acb_vec_set(hints_0_out, hints_0, h_len);
        if (is_shifted)
            _acb_vec_set(hints_z_out, hints_z, h_len);
    }

    if (cert != NULL) {
        size_t limbs = (size_t)((P_arc + 63) / 64);
        size_t acb_bytes = sizeof(acb_struct) + 2 * limbs * sizeof(mp_limb_t);
        size_t n_tables = is_shifted ? 2 : 1;
        cert->inv3_certified = all_ok;
        cert->K_steps = K;
        cert->J_seed = J_seed;
        cert->J_init = J_init;
        cert->P_sign = P_arc;
        cert->d_ord = 1;
        cert->N_fft = 1;
        cert->arc_evals = arc_evals;
        /* Strictly d = 1 scalar working buffer: 2 vectors (cur, G) of length 2^s per table */
        cert->stage1_buf_bytes = n_tables * 2 * (size_t)n_cosets * acb_bytes;
        cert->max_bh_ratio = 0.0;
        cert->max_step_ratio = max_step_ratio;
    }

    arb_clear(lim_step);
    _acb_vec_clear(cur_0, n_cosets);
    _acb_vec_clear(G_0, n_cosets);
    _acb_vec_clear(hints_0, h_len);
    _acb_vec_clear(arc_h0, h_len);
    _acb_vec_clear(cand_h0, h_len);
    if (is_shifted) {
        _acb_vec_clear(cur_z, n_cosets);
        _acb_vec_clear(G_z, n_cosets);
        _acb_vec_clear(hints_z, h_len);
        _acb_vec_clear(arc_hz, h_len);
        _acb_vec_clear(cand_hz, h_len);
        _fmpq_vec_clear(qXz, n_cosets);
    }
    fmpq_clear(lam1_sq);
    _fmpq_vec_clear(qX0, n_cosets);

    return all_ok ? 0 : -1;
}
