#include "theta_solver.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <flint/arb_poly.h>
#include <flint/arf.h>
#include <flint/fmpq_vec.h>

/* ============================================================================
 * Pure-Arb Universal Mod-2r Shell Packing Envelope (Theorem 2.2 / Appendix B.4)
 *
 * Computes a rigorous outward-rounded Arb upper bound on
 *   E(s, c) = sum_{r >= 1} (2*r)^s * exp(-pi * c * (r - 1)^2)
 * using an Arb-certified monotone geometric tail bound (zero IEEE-754 double
 * or libm trust, arbitrary exponent range via Arb/fmpz).
 * ============================================================================ */

void theta_shell_E_ub_arb(
    arb_t E_ub_out,
    slong s,
    const arb_t scale_lam1_sq,
    slong prec)
{
    if (s < 1 || !arb_is_finite(scale_lam1_sq) || !arb_is_positive(scale_lam1_sq)) {
        arb_pos_inf(E_ub_out);
        return;
    }

    const slong wp = (prec >= 96) ? prec : 96;
    arb_t pi_val, c_lb, c_pi, sum, term, pow_r, arg, ratio, frac_r, half_a, tiny;
    arf_t lb_c, ub_res;
    arb_init(pi_val); arb_init(c_lb); arb_init(c_pi);
    arb_init(sum); arb_init(term); arb_init(pow_r);
    arb_init(arg); arb_init(ratio); arb_init(frac_r);
    arb_init(half_a); arb_init(tiny);
    arf_init(lb_c); arf_init(ub_res);

    /* Extract strict positive lower bound on scale_lam1_sq so exp(-pi*c_lb*(r-1)^2)
     * is a strict upper bound for every point in scale_lam1_sq. */
    arb_get_lbound_arf(lb_c, scale_lam1_sq, wp);
    arb_set_arf(c_lb, lb_c);
    if (!arb_is_positive(c_lb)) {
        arb_pos_inf(E_ub_out);
        goto cleanup;
    }

    arb_const_pi(pi_val, wp);
    arb_mul(c_pi, pi_val, c_lb, wp);
    arb_set_si(half_a, 1);
    arb_mul_2exp_si(half_a, half_a, -1); /* 1/2 */

    /* r = 1 term: 2^s */
    arb_one(sum);
    arb_mul_2exp_si(sum, sum, s);

    /* Sum shells r = 2, 3, ... until monotone ratio
     *   q_r = ((r+1)/r)^s * exp(-c_pi * (2*r - 1)) < 1/2
     * is strictly certified in Arb. Since ((r+1)/r)^s decreases and (2r-1) increases
     * with r >= 1, q_k < 1/2 for all k >= r, hence sum_{k > r} T_k < T_r. */
    const slong r_cap = 1000000;
    slong r_half = -1;
    int converged = 0;

    for (slong r = 2; r <= r_cap; r++) {
        /* T_r = (2*r)^s * exp(-c_pi * (r - 1)^2) */
        fmpz_t rm1_sq;
        fmpz_init(rm1_sq);
        fmpz_set_si(rm1_sq, r - 1);
        fmpz_mul(rm1_sq, rm1_sq, rm1_sq);
        arb_mul_fmpz(arg, c_pi, rm1_sq, wp);
        fmpz_clear(rm1_sq);
        arb_neg(arg, arg);
        arb_exp(term, arg, wp);

        arb_set_si(pow_r, 2 * r);
        arb_pow_ui(pow_r, pow_r, (ulong)s, wp);
        arb_mul(term, term, pow_r, wp);
        arb_add(sum, sum, term, wp);

        /* Monotone ratio q_r = ((r+1)/r)^s * exp(-c_pi * (2*r - 1)) */
        arb_set_si(frac_r, r + 1);
        arb_div_si(frac_r, frac_r, r, wp);
        arb_pow_ui(frac_r, frac_r, (ulong)s, wp);

        arb_mul_si(arg, c_pi, -(2 * r - 1), wp);
        arb_exp(ratio, arg, wp);
        arb_mul(ratio, ratio, frac_r, wp);

        if (arb_lt(ratio, half_a)) {
            if (r_half < 0) r_half = r;
            /* Continue slightly past r_half for tight tail unless T_r <= 2^{-24} * sum */
            arb_mul_2exp_si(tiny, sum, -24);
            if (arb_le(term, tiny) || (r - r_half) >= 16) {
                /* Exact proved remainder: sum_{k >= r+1} T_k < T_r */
                arb_add(sum, sum, term, wp);
                converged = 1;
                break;
            }
        }
    }

    if (!converged) {
        arb_pos_inf(E_ub_out);
    } else {
        arb_get_ubound_arf(ub_res, sum, wp);
        arb_set_arf(E_ub_out, ub_res);
    }

cleanup:
    arf_clear(lb_c); arf_clear(ub_res);
    arb_clear(pi_val); arb_clear(c_lb); arb_clear(c_pi);
    arb_clear(sum); arb_clear(term); arb_clear(pow_r);
    arb_clear(arg); arb_clear(ratio); arb_clear(frac_r);
    arb_clear(half_a); arb_clear(tiny);
}

double theta_shell_log2_E(slong s, double scale_lam1_sq)
{
    if (s < 1 || !(scale_lam1_sq > 0.0) || !isfinite(scale_lam1_sq))
        return 1e9;
    arb_t c_a, E_a, l_a, ln2_a;
    arf_t ub;
    arb_init(c_a); arb_init(E_a); arb_init(l_a); arb_init(ln2_a);
    arf_init(ub);

    arb_set_d(c_a, scale_lam1_sq);
    theta_shell_E_ub_arb(E_a, s, c_a, 96);
    double res = 1e9;
    if (arb_is_finite(E_a) && arb_is_positive(E_a)) {
        arb_log(l_a, E_a, 96);
        arb_const_log2(ln2_a, 96);
        arb_div(l_a, l_a, ln2_a, 96);
        arb_get_ubound_arf(ub, l_a, 96);
        res = arf_get_d(ub, ARF_RND_UP);
    }

    arf_clear(ub);
    arb_clear(c_a); arb_clear(E_a); arb_clear(l_a); arb_clear(ln2_a);
    return res;
}

/* ============================================================================
 * Pure-Arb Certified Top-Scale Tail Error Bound (Theorem 2.2)
 * ============================================================================ */

void theta_top_tail_bound_arb(
    arb_t err_out,
    slong s,
    slong J,
    const arb_t tau_scale_lb,
    const fmpq_t delta_min,
    const fmpq_t lam1_sq,
    slong prec)
{
    /* Outside the unique minimizer(s):
     *   - Shell r=1 (Delta_min <= excess < lam_1^2):
     *       <= 2^s * exp(-pi * 2^J * tau_lb * Delta_min)
     *   - Outer shells r >= 2 (excess >= (r-1)^2 * lam_1^2):
     *       <= sum_{r>=2} (2r)^s * exp(-pi * 2^J * tau_lb * lam_1^2 * (r-1)^2)
     * Sums outer shells until the strictly decreasing shell ratio q_r < 1/2 is
     * certified in Arb, then adds exact geometric tail T_r (zero hardcoded cutoff).
     */
    if (s < 1 || !arb_is_finite(tau_scale_lb) || !arb_is_positive(tau_scale_lb) ||
        fmpq_sgn(lam1_sq) <= 0 || fmpq_sgn(delta_min) < 0) {
        arb_pos_inf(err_out);
        return;
    }

    const slong wp = (prec >= 96) ? prec : 96;
    arb_t pi_val, scale_a, dm_a, l1_a, arg1, t1, t2;
    arb_t c_lam, term, pow_r, ratio, frac_r, half_a, tiny;
    arf_t lb_tau, ub;
    arb_init(pi_val); arb_init(scale_a); arb_init(dm_a); arb_init(l1_a);
    arb_init(arg1); arb_init(t1); arb_init(t2);
    arb_init(c_lam); arb_init(term); arb_init(pow_r);
    arb_init(ratio); arb_init(frac_r); arb_init(half_a); arb_init(tiny);
    arf_init(lb_tau); arf_init(ub);

    arb_get_lbound_arf(lb_tau, tau_scale_lb, wp);
    arb_set_arf(scale_a, lb_tau);
    if (!arb_is_positive(scale_a)) {
        arb_pos_inf(err_out);
        goto cleanup;
    }

    arb_const_pi(pi_val, wp);
    arb_mul_2exp_si(scale_a, scale_a, J);
    arb_set_fmpq(dm_a, delta_min, wp);
    arb_set_fmpq(l1_a, lam1_sq, wp);

    /* t1 = 2^s * exp(-pi * 2^J * tau_lb * delta_min) */
    arb_mul(arg1, scale_a, dm_a, wp);
    arb_mul(arg1, arg1, pi_val, wp);
    arb_neg(arg1, arg1);
    arb_exp(t1, arg1, wp);
    arb_mul_2exp_si(t1, t1, s);

    /* c_lam = pi * 2^J * tau_lb * lam_1^2 */
    arb_mul(c_lam, scale_a, l1_a, wp);
    arb_mul(c_lam, c_lam, pi_val, wp);
    arb_set_si(half_a, 1);
    arb_mul_2exp_si(half_a, half_a, -1); /* 1/2 */

    arb_zero(t2);
    const slong r_cap = 1000000;
    slong r_half = -1;
    int converged = 0;

    for (slong r = 2; r <= r_cap; r++) {
        fmpz_t rm1_sq;
        fmpz_init(rm1_sq);
        fmpz_set_si(rm1_sq, r - 1);
        fmpz_mul(rm1_sq, rm1_sq, rm1_sq);
        arb_mul_fmpz(arg1, c_lam, rm1_sq, wp);
        fmpz_clear(rm1_sq);
        arb_neg(arg1, arg1);
        arb_exp(term, arg1, wp);

        arb_set_si(pow_r, 2 * r);
        arb_pow_ui(pow_r, pow_r, (ulong)s, wp);
        arb_mul(term, term, pow_r, wp);
        arb_add(t2, t2, term, wp);

        /* Monotone shell ratio q_r = ((r+1)/r)^s * exp(-c_lam * (2*r - 1)) */
        arb_set_si(frac_r, r + 1);
        arb_div_si(frac_r, frac_r, r, wp);
        arb_pow_ui(frac_r, frac_r, (ulong)s, wp);

        arb_mul_si(arg1, c_lam, -(2 * r - 1), wp);
        arb_exp(ratio, arg1, wp);
        arb_mul(ratio, ratio, frac_r, wp);

        if (arb_lt(ratio, half_a)) {
            if (r_half < 0) r_half = r;
            arb_add(tiny, t1, t2, wp);
            arb_mul_2exp_si(tiny, tiny, -24);
            if (arb_le(term, tiny) || (r - r_half) >= 8) {
                /* Exact geometric remainder: sum_{k >= r+1} T_k < T_r */
                arb_add(t2, t2, term, wp);
                converged = 1;
                break;
            }
        }
    }

    if (!converged) {
        arb_pos_inf(err_out);
    } else {
        arb_add(err_out, t1, t2, wp);
        arb_get_ubound_arf(ub, err_out, wp);
        arb_set_arf(err_out, ub);
    }

cleanup:
    arf_clear(lb_tau); arf_clear(ub);
    arb_clear(c_lam); arb_clear(term); arb_clear(pow_r);
    arb_clear(ratio); arb_clear(frac_r); arb_clear(half_a); arb_clear(tiny);
    arb_clear(pi_val); arb_clear(scale_a); arb_clear(dm_a); arb_clear(l1_a);
    arb_clear(arg1); arb_clear(t1); arb_clear(t2);
}

void theta_top_tail_bound(
    arb_t err_out,
    slong s,
    slong J,
    double tau_scale,
    const fmpq_t delta_min,
    const fmpq_t lam1_sq,
    slong prec)
{
    if (!(tau_scale > 0.0) || !isfinite(tau_scale)) {
        arb_pos_inf(err_out);
        return;
    }
    arb_t tau_a;
    arb_init(tau_a);
    arb_set_d(tau_a, tau_scale);
    theta_top_tail_bound_arb(err_out, s, J, tau_a, delta_min, lam1_sq, prec);
    arb_clear(tau_a);
}

/* ============================================================================
 * Step-0 Parameter Schedule & Fast Product-Tree Barycentric Weights
 * ============================================================================ */

void theta_params_init(theta_params_t *pm)
{
    memset(pm, 0, sizeof(*pm));
    arb_init(pm->cheb_err_ub);
    arb_init(pm->delta_floor);
}

void theta_params_clear(theta_params_t *pm)
{
    arb_clear(pm->cheb_err_ub);
    arb_clear(pm->delta_floor);
    if (pm->zeta_nodes != NULL) _fmpq_vec_clear(pm->zeta_nodes, pm->M);
    if (pm->bary_w0 != NULL) _arb_vec_clear(pm->bary_w0, pm->M);
    memset(pm, 0, sizeof(*pm));
}

int theta_params_build(
    theta_params_t *pm,
    slong s,
    slong B,
    const arb_t mu_sq,
    slong B_draw,
    slong P_hi)
{
    theta_params_clear(pm);
    theta_params_init(pm);

    pm->s = s;
    pm->B = B;
    pm->B_draw = B_draw;
    pm->P_hi = P_hi;

    /* Bernstein ellipse parameter: r_0 = 1/4, analyticity strip |Im(zeta)| < 1/2
     * on [-r_0, r_0] => scaled semi-axis sum rho_E = 2 + sqrt(3) ~ 3.73205.
     * Compute E_bern_max = E(0.5 * (1 - 1/(16(s+2))) * mu^2) strictly in pure Arb! */
    const slong eb_prec = 128;
    arb_t c_bern_a, E_bern_a, log_E_a, ln2_a;
    arb_init(c_bern_a); arb_init(E_bern_a); arb_init(log_E_a); arb_init(ln2_a);

    arb_set_si(c_bern_a, 16 * (s + 2) - 1);
    arb_div_si(c_bern_a, c_bern_a, 32 * (s + 2), eb_prec);
    arb_mul(c_bern_a, c_bern_a, mu_sq, eb_prec);
    theta_shell_E_ub_arb(E_bern_a, s, c_bern_a, eb_prec);

    arb_log(log_E_a, E_bern_a, eb_prec);
    arb_const_log2(ln2_a, eb_prec);
    arb_div(log_E_a, log_E_a, ln2_a, eb_prec);
    {
        arf_t ub_le;
        arf_init(ub_le);
        arb_get_ubound_arf(ub_le, log_E_a, eb_prec);
        pm->log2_E_bern = arf_get_d(ub_le, ARF_RND_UP);
        arf_clear(ub_le);
    }

    const double rho_E = 2.0 + sqrt(3.0);
    const double log2_rho = log2(rho_E);

    /* Even M >= 2 so 4 * E_bern_max / (rho_E^M * (rho_E - 1)) <= 2^{-(B + 3)} */
    double need_M = (double)(B + 6) + pm->log2_E_bern;
    slong half_M = (slong)ceil(need_M / (2.0 * log2_rho));
    if (half_M < 2) half_M = 2;
    pm->M = 2 * half_M;

    /* Lebesgue guard g_lam = ceil(log2((2/pi) ln M + 2)) */
    double lam_M = (2.0 / 3.14159265358979323846) * log((double)pm->M) + 2.0;
    pm->g_lam = (slong)ceil(log2(lam_M));
    if (pm->g_lam < 2) pm->g_lam = 2;

    /* Pure-Arb certified upper bound on Chebyshev truncation error:
     *   eps_cheb <= 4 * E_bern_a / (rho_E^M * (rho_E - 1))
     * Zero IEEE-754 double intermediate; if M is tight, increment M by 2 until
     * cheb_err_ub <= 2^{-(B+2)} is strictly certified in Arb. */
    slong wp = P_hi + 64;
    arb_t rho_a, rho_pow, num_a, den_a, target_cheb;
    arb_init(rho_a); arb_init(rho_pow); arb_init(num_a); arb_init(den_a); arb_init(target_cheb);
    arb_sqrt_ui(rho_a, 3, eb_prec);
    arb_add_si(rho_a, rho_a, 2, eb_prec);
    arb_mul_2exp_si(num_a, E_bern_a, 2); /* 4 * E_bern_max */
    arb_one(target_cheb);
    arb_mul_2exp_si(target_cheb, target_cheb, -(B + 2));

    while (1) {
        arb_pow_ui(rho_pow, rho_a, (ulong)pm->M, eb_prec);
        arb_sub_si(den_a, rho_a, 1, eb_prec);
        arb_mul(den_a, den_a, rho_pow, eb_prec);
        arb_div(pm->cheb_err_ub, num_a, den_a, eb_prec);
        arf_t ub_c;
        arf_init(ub_c);
        arb_get_ubound_arf(ub_c, pm->cheb_err_ub, eb_prec);
        arb_set_arf(pm->cheb_err_ub, ub_c);
        arf_clear(ub_c);
        if (arb_le(pm->cheb_err_ub, target_cheb))
            break;
        pm->M += 2;
    }

    arb_clear(c_bern_a); arb_clear(E_bern_a); arb_clear(log_E_a); arb_clear(ln2_a);
    arb_clear(rho_a); arb_clear(rho_pow); arb_clear(num_a); arb_clear(den_a); arb_clear(target_cheb);

    /* Delta_floor = mu^2 / (1500 * (s+2) * (2*sqrt(2s) + 6) * M^2 * 2^{3s}) */
    arb_t denom_df, sq2s;
    arb_init(denom_df); arb_init(sq2s);
    arb_sqrt_ui(sq2s, (ulong)(2 * s), 128);
    arb_mul_2exp_si(sq2s, sq2s, 1);
    arb_add_si(sq2s, sq2s, 6, 128);
    arb_mul_si(denom_df, sq2s, 1500 * (s + 2), 128);
    arb_mul_si(denom_df, denom_df, pm->M, 128);
    arb_mul_si(denom_df, denom_df, pm->M, 128);
    arb_mul_2exp_si(denom_df, denom_df, 3 * s);
    arb_div(pm->delta_floor, mu_sq, denom_df, 128);
    arb_clear(denom_df); arb_clear(sq2s);

    /* Exact B_draw-bit dyadic Chebyshev nodes zeta_k = round_dyadic(1/4 * cos((2k+1)*pi/(2M))) */
    pm->zeta_nodes = _fmpq_vec_init(pm->M);
    pm->bary_w0 = _arb_vec_init(pm->M);

    fmpz_t pow2_Bd, q_int;
    fmpz_init(pow2_Bd); fmpz_init(q_int);
    fmpz_one(pow2_Bd);
    fmpz_mul_2exp(pow2_Bd, pow2_Bd, B_draw);

    slong node_prec = B_draw + 64;
    arb_ptr xs = _arb_vec_init(pm->M);
    arb_t ang, cv;
    arb_init(ang); arb_init(cv);
    for (slong k = 0; k < pm->M; k++) {
        /* cos((2k+1)/(2M) * pi) via arb_cos_pi */
        arb_set_si(ang, 2 * k + 1);
        arb_div_si(ang, ang, 2 * pm->M, node_prec);
        arb_cos_pi(cv, ang, node_prec);
        arb_mul_2exp_si(cv, cv, -2); /* r_0 = 1/4 */
        arb_mul_2exp_si(cv, cv, B_draw);
        arf_get_fmpz(q_int, arb_midref(cv), ARF_RND_NEAR);
        /* Ensure nonzero node (M is even, so cos != 0) */
        if (fmpz_is_zero(q_int)) fmpz_one(q_int);
        fmpq_set_fmpz_frac(pm->zeta_nodes + k, q_int, pow2_Bd);
        arb_set_fmpq(xs + k, pm->zeta_nodes + k, wp);
    }
    arb_clear(ang); arb_clear(cv);
    fmpz_clear(pow2_Bd); fmpz_clear(q_int);

    /* Exact-node P_hi-bit barycentric weights at zeta = 0 via subproduct tree +
     * fast multipoint evaluation of P'(zeta_k):
     *   w_k = 1 / P'(zeta_k),   bary_w0[k] = (w_k / (-zeta_k)) / sum_j (w_j / (-zeta_j)).
     * Complexity: O~(M * M(P_hi)) time, O~(M * P_hi) space! */
    arb_poly_t P_poly, dP_poly;
    arb_poly_init(P_poly);
    arb_poly_init(dP_poly);
    arb_poly_product_roots(P_poly, xs, pm->M, wp);
    arb_poly_derivative(dP_poly, P_poly, wp);

    arb_ptr dP_vals = _arb_vec_init(pm->M);
    arb_poly_evaluate_vec_fast(dP_vals, dP_poly, xs, pm->M, wp);

    arb_t sum_w, neg_z, denom_k;
    arb_init(sum_w); arb_init(neg_z); arb_init(denom_k);
    arb_zero(sum_w);
    for (slong k = 0; k < pm->M; k++) {
        arb_neg(neg_z, xs + k);
        arb_mul(denom_k, dP_vals + k, neg_z, wp);
        arb_inv(pm->bary_w0 + k, denom_k, wp);
        arb_add(sum_w, sum_w, pm->bary_w0 + k, wp);
    }
    for (slong k = 0; k < pm->M; k++) {
        arb_div(pm->bary_w0 + k, pm->bary_w0 + k, sum_w, wp);
        arb_set_round(pm->bary_w0 + k, pm->bary_w0 + k, P_hi);
    }

    arb_clear(sum_w); arb_clear(neg_z); arb_clear(denom_k);
    _arb_vec_clear(dP_vals, pm->M);
    arb_poly_clear(P_poly);
    arb_poly_clear(dP_poly);
    _arb_vec_clear(xs, pm->M);
    return 0;
}
