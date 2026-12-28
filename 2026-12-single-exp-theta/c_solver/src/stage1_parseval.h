#ifndef THETA_STAGE1_PARSEVAL_H
#define THETA_STAGE1_PARSEVAL_H

#include "theta_solver.h"
#include <math.h>

/* The roots at j > 0 feed the next duplication at the sample nodes. Their
 * certificate must cover the entire sampling disk. Only j = 0 may shrink.
 * Use p = target radius / delta and q = sampling radius / delta in BOTH
 * parts of the Cauchy remainder, including during selection of N. */
static inline void s1_parseval_tail(
    arb_t out, const arb_t M, slong j, const arb_t rho, const arb_t sample,
    const arb_t delta, slong N, slong prec)
{
    arb_t p, q, pN, qN, one_m_p, one_m_qN, t;
    arb_init(p); arb_init(q); arb_init(pN); arb_init(qN);
    arb_init(one_m_p); arb_init(one_m_qN); arb_init(t);
    arb_div(q, sample, delta, prec);
    if (j > 0) arb_set(p, q);
    else arb_div(p, rho, delta, prec);
    arb_pow_ui(pN, p, (ulong)N, prec);
    arb_pow_ui(qN, q, (ulong)N, prec);
    arb_one(one_m_p);
    arb_sub(one_m_p, one_m_p, p, prec);
    arb_one(one_m_qN);
    arb_sub(one_m_qN, one_m_qN, qN, prec);
    if (!arb_is_positive(one_m_p) || !arb_is_positive(one_m_qN)) {
        arb_pos_inf(out);
    } else {
        arb_mul(t, p, qN, prec);
        arb_div(t, t, one_m_qN, prec);
        arb_add(t, t, pN, prec);
        arb_div(t, t, one_m_p, prec);
        arb_mul(out, M, t, prec);
    }
    arb_clear(p); arb_clear(q); arb_clear(pN); arb_clear(qN);
    arb_clear(one_m_p); arb_clear(one_m_qN); arb_clear(t);
}

/* Cauchy-Schwarz over N-1 nonconstant modes at full radius. At j = 0
 * the geometric factor is <= 1 (alpha=7/10) or 4/3 (alpha=4/5). */
static inline void s1_parseval_variation_arb(
    arb_t out, const arb_t rms_sq, slong j, slong N, int alpha_four_fifths, slong prec)
{
    arb_mul_si(out, rms_sq, j > 0 ? N - 1 : 1, prec);
    arb_sqrt(out, out, prec);
    if (j == 0 && alpha_four_fifths) {
        arb_mul_si(out, out, 4, prec);
        arb_div_si(out, out, 3, prec);
    }
}

/* The double path at alpha=4/5 extracts mode 1. Its residual thus has
 * N-2 terms at full radius, or geometric factor 16/15 at the inner radius.
 * Arguments are outward bounds on D_rms^2 and |c_1|. */
static inline double s1_parseval_variation(
    double rms_sq_ub, slong j, slong N, int extract_first, double f1_lb, double f1_ub)
{
    if (!extract_first)
        return sqrt(rms_sq_ub * (j > 0 ? (double)(N - 1) : 1.0)) * (1.0 + 2e-15);
    if (!isfinite(f1_lb) || !isfinite(f1_ub) || !isfinite(rms_sq_ub))
        return INFINITY;
    double residual = fma(-f1_lb, f1_lb, rms_sq_ub);
    if (residual < 0.0) residual = 0.0;
    double first = j > 0 ? f1_ub : 0.8 * f1_ub;
    double weight = j > 0 ? sqrt((double)(N - 2)) : 16.0 / 15.0;
    return (first + weight * sqrt(residual + 1e-300)) * (1.0 + 4e-15);
}

#endif
