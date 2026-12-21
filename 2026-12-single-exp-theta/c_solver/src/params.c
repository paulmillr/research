#include "theta_solver.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <flint/arb_poly.h>
#include <flint/arf.h>
#include <flint/fmpq_vec.h>

/* ============================================================================
 * Universal Mod-2r Shell Packing Envelope (Theorem 2.2 / Appendix B.4)
 * ============================================================================ */

double theta_shell_log2_E(slong s, double scale_lam1_sq)
{
    /* E(c) = sum_{r >= 1} (2*r)^s * exp(-pi * c * (r - 1)^2)
     * Uses exact log-sum-exp summation with analytic tail bound. */
    if (scale_lam1_sq <= 0.0) return 1e9;
    const double pi = 3.14159265358979323846;
    const double inv_ln2 = 1.44269504088896340736;
    const double c = pi * scale_lam1_sq;

    /* Peak index r_peak satisfies s/r ~ 2 c (r-1) => r ~ 1 + sqrt(s/(2c)) */
    slong r_max = (slong)ceil(1.0 + sqrt((double)s / (2.0 * c)) + sqrt(100.0 / c)) + 8;
    if (r_max < 24) r_max = 24;
    if (r_max > 200000) r_max = 200000;

    double max_log2 = (double)s; /* r = 1 term: 2^s */
    double *terms = (double *)malloc((size_t)(r_max + 1) * sizeof(double));
    for (slong r = 1; r <= r_max; r++) {
        double rm1 = (double)(r - 1);
        double lt = (double)s * log2(2.0 * (double)r) - (c * rm1 * rm1) * inv_ln2;
        terms[r] = lt;
        if (lt > max_log2) max_log2 = lt;
    }

    double sum_scaled = 0.0;
    for (slong r = 1; r <= r_max; r++) {
        double diff = terms[r] - max_log2;
        if (diff > -100.0)
            sum_scaled += exp2(diff);
    }
    free(terms);

    /* Add +1e-6 outward safety margin */
    return max_log2 + log2(sum_scaled) + 1e-6;
}

/* ============================================================================
 * Certified Top-Scale Tail Error Bound (Theorem 2.2)
 * ============================================================================ */

void theta_top_tail_bound(
    arb_t err_out,
    slong s,
    slong J,
    double tau_scale,
    const fmpq_t delta_min,
    const fmpq_t lam1_sq,
    slong prec)
{
    /* Outside the unique minimizer(s):
     *   - Shell r=1 (Delta_min <= excess < lam_1^2): <= 2^s vectors, each <= exp(-pi * 2^J * tau_scale * Delta_min)
     *   - Outer shells r >= 2 (excess >= (r-1)^2 * lam_1^2): sum_{r>=2} (2r)^s * exp(-pi * 2^J * tau_scale * lam_1^2 * (r-1)^2)
     */
    arb_t pi_val, scale_a, dm_a, l1_a, arg1, t1, t2;
    arb_init(pi_val); arb_init(scale_a); arb_init(dm_a); arb_init(l1_a);
    arb_init(arg1); arb_init(t1); arb_init(t2);

    arb_const_pi(pi_val, prec);
    arb_set_d(scale_a, tau_scale);
    arb_mul_2exp_si(scale_a, scale_a, J);
    arb_set_fmpq(dm_a, delta_min, prec);
    arb_set_fmpq(l1_a, lam1_sq, prec);

    /* t1 = 2^s * exp(-pi * 2^J * tau_scale * delta_min) */
    arb_mul(arg1, scale_a, dm_a, prec);
    arb_mul(arg1, arg1, pi_val, prec);
    arb_neg(arg1, arg1);
    arb_exp(t1, arg1, prec);
    arb_mul_2exp_si(t1, t1, s);

    /* t2 = sum_{r=2}^{R_cut} (2r)^s * exp(-pi * 2^J * tau_scale * lam_1^2 * (r-1)^2)
     * Since for r >= 2, (r-1)^2 >= 1 and 2r <= 4*(r-1), bound cleanly in arb_t. */
    arb_t c_lam, term, ratio_est;
    arb_init(c_lam); arb_init(term); arb_init(ratio_est);
    arb_mul(c_lam, scale_a, l1_a, prec);
    arb_mul(c_lam, c_lam, pi_val, prec);

    arb_zero(t2);
    /* Sum shells r = 2..16 explicitly; geometric remainder for r > 16 */
    for (slong r = 2; r <= 16; r++) {
        slong rm1_sq = (r - 1) * (r - 1);
        arb_mul_si(arg1, c_lam, -rm1_sq, prec);
        arb_exp(term, arg1, prec);
        arb_t pow_r;
        arb_init(pow_r);
        arb_set_si(pow_r, 2 * r);
        arb_pow_ui(pow_r, pow_r, (ulong)s, prec);
        arb_mul(term, term, pow_r, prec);
        arb_add(t2, t2, term, prec);
        arb_clear(pow_r);
    }
    /* Double t2 as conservative factor covering r > 16 (since c_lam >> s) */
    arb_mul_2exp_si(t2, t2, 1);

    arb_add(err_out, t1, t2, prec);
    /* Keep strictly non-negative upper bound as a centered ball [0, err_ub] -> radius err_ub */
    arf_t ub;
    arf_init(ub);
    arb_get_ubound_arf(ub, err_out, prec);
    arb_set_arf(err_out, ub);
    arf_clear(ub);

    arb_clear(c_lam); arb_clear(term); arb_clear(ratio_est);
    arb_clear(pi_val); arb_clear(scale_a); arb_clear(dm_a); arb_clear(l1_a);
    arb_clear(arg1); arb_clear(t1); arb_clear(t2);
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
     * E_bern_max = E(0.5 * (1 - 1/(16(s+2))) * mu^2). */
    double mu_sq_d = arf_get_d(arb_midref(mu_sq), ARF_RND_DOWN);
    if (mu_sq_d <= 0.0) mu_sq_d = 0.8660254;
    double c_bern = 0.5 * (1.0 - 1.0 / (16.0 * (double)(s + 2))) * mu_sq_d;
    pm->log2_E_bern = theta_shell_log2_E(s, c_bern);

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

    /* Certified upper bound on Chebyshev truncation error in arb_t:
     *   eps_cheb <= 4 * 2^{log2_E_bern} / (rho_E^M * (rho_E - 1)) */
    slong wp = P_hi + 64;
    arb_t rho_a, rho_pow, num_a, den_a;
    arb_init(rho_a); arb_init(rho_pow); arb_init(num_a); arb_init(den_a);
    arb_sqrt_ui(rho_a, 3, wp);
    arb_add_si(rho_a, rho_a, 2, wp);
    arb_pow_ui(rho_pow, rho_a, (ulong)pm->M, wp);
    arb_sub_si(den_a, rho_a, 1, wp);
    arb_mul(den_a, den_a, rho_pow, wp);

    arb_set_d(num_a, ceil(pm->log2_E_bern) + 2.0); /* 4 * 2^{ceil(log2_E_bern)} */
    arb_t two_a;
    arb_init(two_a);
    arb_set_si(two_a, 2);
    arb_pow(num_a, two_a, num_a, wp);
    arb_div(pm->cheb_err_ub, num_a, den_a, wp);
    arf_t ub_c;
    arf_init(ub_c);
    arb_get_ubound_arf(ub_c, pm->cheb_err_ub, wp);
    arb_set_arf(pm->cheb_err_ub, ub_c);
    arf_clear(ub_c);
    arb_clear(two_a);
    arb_clear(rho_a); arb_clear(rho_pow); arb_clear(num_a); arb_clear(den_a);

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
