#include "theta_solver.h"
#include "stage1_fast_ball.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <flint/acb_dft.h>
#include <flint/arf.h>
#include <flint/fmpz_vec.h>
#include <flint/mag.h>

#ifdef _OPENMP
#include <omp.h>
#endif

static int dbl_clamp_threads(slong work)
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

/* ============================================================================
 * Theorem 4.1(4) Certified Low-Scale FWHT Eligibility Selector
 * ============================================================================ */

static double mul_cost_bits(double P)
{
    if (P < 4.0) P = 4.0;
    return P * log2(P);
}

int theta_doubling_should_use_fwht(
    slong *P_fwht_out,
    slong s,
    slong P_j,
    const arb_t tau_re,
    const fmpq_t d_max,
    slong L_bits,
    slong B_bits,
    int enforce_space_cap)
{
    if (s <= 1) return 0;

    /* Compute Delta = ceil((pi / ln 2) * tau_re * d_max) + s + 16 */
    arb_t pi_val, ln2_val, dm_arb, prod;
    arf_t ub;
    arb_init(pi_val); arb_init(ln2_val); arb_init(dm_arb); arb_init(prod);
    arf_init(ub);

    arb_const_pi(pi_val, 64);
    arb_const_log2(ln2_val, 64);
    arb_div(pi_val, pi_val, ln2_val, 64);
    arb_set_fmpq(dm_arb, d_max, 64);
    arb_mul(prod, tau_re, dm_arb, 64);
    arb_mul(prod, prod, pi_val, 64);
    arb_get_ubound_arf(ub, prod, 64);
    double delta_d = arf_get_d(ub, ARF_RND_UP);

    arb_clear(pi_val); arb_clear(ln2_val); arb_clear(dm_arb); arb_clear(prod);
    arf_clear(ub);

    if (!isfinite(delta_d) || delta_d < 0.0 || delta_d > 1e7)
        return 0;

    slong Delta = (slong)ceil(delta_d) + s + 16;
    slong P_fwht = P_j + Delta;

    if (enforce_space_cap) {
        slong cap = 2 * (P_j + s * s + L_bits + B_bits);
        if (P_fwht > cap) return 0;
    }

    /* Speed condition: s * M(P_fwht) < 2^s * M(P_j) */
    double lhs = (double)s * mul_cost_bits((double)P_fwht);
    double rhs = ldexp(mul_cost_bits((double)P_j), (int)s);
    if (lhs < rhs) {
        if (P_fwht_out != NULL) *P_fwht_out = P_fwht;
        return 1;
    }
    return 0;
}

/* ============================================================================
 * Factored Zero-exp ldexp Doubling (Theorem 4.1(3))
 * ============================================================================ */

/* Factor exp(-pi * tau_c * d) = 2^{e_out} * m_out with |m_out| in [1, 2),
 * using elevated exponent precision pre_prec so arbitrarily large d (e.g. 1e40)
 * never suffers cancellation or underflow. */
static void factor_exp_neg_pi_tau_d(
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

    arb_t d_arb, x_log2, r_re, phase_mod2, exp_re, cos_v, sin_v;
    arb_init(d_arb); arb_init(x_log2); arb_init(r_re);
    arb_init(phase_mod2); arb_init(exp_re); arb_init(cos_v); arb_init(sin_v);

    arb_set_fmpq(d_arb, d, pre_prec);

    /* Real exponent: -pi * Re(tau_c) * d = (e_out + f) * ln(2), f in [0, 1) */
    arb_mul(x_log2, acb_realref(tau_c), d_arb, pre_prec);
    arb_mul(x_log2, x_log2, pi_over_ln2, pre_prec);
    arb_neg(x_log2, x_log2);
    arf_get_fmpz(e_out, arb_midref(x_log2), ARF_RND_FLOOR);

    /* r_re = -pi * Re(tau_c) * d - e_out * ln(2) */
    arb_mul(r_re, acb_realref(tau_c), d_arb, pre_prec);
    arb_mul(r_re, r_re, pi_val, pre_prec);
    arb_neg(r_re, r_re);
    arb_t e_ln2;
    arb_init(e_ln2);
    arb_mul_fmpz(e_ln2, ln2_val, e_out, pre_prec);
    arb_sub(r_re, r_re, e_ln2, pre_prec);
    arb_clear(e_ln2);

    arb_exp(exp_re, r_re, pre_prec);

    /* Imaginary phase: exp(-i * pi * Im(tau_c) * d) via sin_cos_pi */
    if (arb_is_zero(acb_imagref(tau_c))) {
        acb_set_arb(m_out, exp_re);
    } else {
        arb_mul(phase_mod2, acb_imagref(tau_c), d_arb, pre_prec);
        arb_neg(phase_mod2, phase_mod2);
        arb_sin_cos_pi(sin_v, cos_v, phase_mod2, pre_prec);
        arb_mul(cos_v, cos_v, exp_re, pre_prec);
        arb_mul(sin_v, sin_v, exp_re, pre_prec);
        acb_set_arb_arb(m_out, cos_v, sin_v);
    }
    acb_set_round(m_out, m_out, out_prec);

    arb_clear(d_arb); arb_clear(x_log2); arb_clear(r_re);
    arb_clear(phase_mod2); arb_clear(exp_re); arb_clear(cos_v); arb_clear(sin_v);
}

static slong estimate_exp_prec_pad(const fmpq *d0, const fmpq *dz, slong n_cosets, acb_srcptr tau_c, slong N_pts)
{
    slong max_d_bits = 1;
    for (slong a = 0; a < n_cosets; a++) {
        if (!fmpq_is_zero(d0 + a)) {
            slong b = (slong)fmpz_bits(fmpq_numref(d0 + a)) - (slong)fmpz_bits(fmpq_denref(d0 + a)) + 2;
            if (b > max_d_bits) max_d_bits = b;
        }
        if (dz != NULL && !fmpq_is_zero(dz + a)) {
            slong bz = (slong)fmpz_bits(fmpq_numref(dz + a)) - (slong)fmpz_bits(fmpq_denref(dz + a)) + 2;
            if (bz > max_d_bits) max_d_bits = bz;
        }
    }
    slong max_tau_bits = 1;
    for (slong q = 0; q < N_pts; q++) {
        mag_t m;
        mag_init(m);
        acb_get_mag(m, tau_c + q);
        double md = mag_get_d(m);
        mag_clear(m);
        if (md > 1.0 && isfinite(md)) {
            slong tb = (slong)ceil(log2(md));
            if (tb > max_tau_bits) max_tau_bits = tb;
        }
    }
    return max_d_bits + max_tau_bits + 32;
}

int theta_doubling_ldexp_batch(
    acb_ptr G_out,
    acb_srcptr g0_in,
    acb_srcptr gz_in,
    const fmpq *d0,
    const fmpq *dz,
    acb_srcptr tau_c,
    slong s,
    slong N_pts,
    slong prec,
    theta_doubling_stats_t *stats)
{
    if (s < 1 || s > THETA_MAX_RANK || N_pts < 1 || prec < 1 || prec > THETA_MAX_PREC_BITS ||
        !G_out || !g0_in || !d0 || !tau_c)
        return -1;
    const slong n_cosets = WORD(1) << s;
    const int is_shifted = (gz_in != NULL);
    if (is_shifted && dz == NULL) return -1;
    if (N_pts > WORD_MAX / n_cosets) return -1;

    /* Verify Re(tau_c[q]) > 0 and finite on all sample points */
    for (slong q = 0; q < N_pts; q++) {
        if (!acb_is_finite(tau_c + q) || !arb_is_positive(acb_realref(tau_c + q)))
            return -2;
    }

    const slong pre_prec = prec + estimate_exp_prec_pad(d0, is_shifted ? dz : NULL, n_cosets, tau_c, N_pts);
    arb_t pi_val, ln2_val, pi_over_ln2;
    arb_init(pi_val); arb_init(ln2_val); arb_init(pi_over_ln2);
    arb_const_pi(pi_val, pre_prec);
    arb_const_log2(ln2_val, pre_prec);
    arb_div(pi_over_ln2, pi_val, ln2_val, pre_prec);

    /* O(2^s * N_pts) factored tables:
     *   e0[c * N_pts + q], u0[c * N_pts + q] = m0[c, q] * g0[c, q], inv_m0[c, q] = 1 / m0[c, q]
     *   (and ez, uz, inv_mz when shifted). */
    const slong total = n_cosets * N_pts;
    fmpz *e0 = _fmpz_vec_init(total);
    acb_ptr u0 = _acb_vec_init(total);
    acb_ptr inv_m0 = _acb_vec_init(total);
    mag_ptr mag_u0 = _mag_vec_init(total);

    fmpz *ez = is_shifted ? _fmpz_vec_init(total) : NULL;
    acb_ptr uz = is_shifted ? _acb_vec_init(total) : NULL;
    acb_ptr inv_mz = is_shifted ? _acb_vec_init(total) : NULL;
    mag_ptr mag_uz = is_shifted ? _mag_vec_init(total) : NULL;

    /* Detect conjugate symmetry tau_c[N_pts - q] == conj(tau_c[q]) (true for all Circle-FFT batches!) */
    int conj_sym = (N_pts >= 4 && (N_pts & 1) == 0);
    if (conj_sym) {
        acb_t cj;
        acb_init(cj);
        for (slong q = 1; q < N_pts / 2; q++) {
            acb_conj(cj, tau_c + q);
            if (!acb_equal(cj, tau_c + (N_pts - q))) {
                conj_sym = 0;
                break;
            }
        }
        acb_clear(cj);
    }

    /* Precompute O(2^s * N_pts) factored exponentials (halved via conjugate symmetry when applicable) */
    #pragma omp parallel for schedule(static) if (!omp_in_parallel() && (total >= 1024 || (prec >= 4096 && n_cosets >= 8)))
    for (slong c = 0; c < n_cosets; c++) {
        acb_t m_tmp, m_cj;
        acb_init(m_tmp);
        acb_init(m_cj);
        slong q_lim = conj_sym ? (N_pts / 2 + 1) : N_pts;
        for (slong q = 0; q < q_lim; q++) {
            slong idx = c * N_pts + q;
            factor_exp_neg_pi_tau_d(e0 + idx, m_tmp, tau_c + q, d0 + c,
                                    pi_val, ln2_val, pi_over_ln2, pre_prec, prec);
            acb_mul(u0 + idx, m_tmp, g0_in + idx, prec);
            acb_get_mag(mag_u0 + idx, u0 + idx);
            if (!is_shifted)
                acb_inv(inv_m0 + idx, m_tmp, prec);

            if (conj_sym && q > 0 && q < N_pts / 2) {
                slong idx2 = c * N_pts + (N_pts - q);
                fmpz_set(e0 + idx2, e0 + idx);
                acb_conj(m_cj, m_tmp);
                acb_mul(u0 + idx2, m_cj, g0_in + idx2, prec);
                acb_get_mag(mag_u0 + idx2, u0 + idx2);
                if (!is_shifted)
                    acb_conj(inv_m0 + idx2, inv_m0 + idx);
            }

            if (is_shifted) {
                factor_exp_neg_pi_tau_d(ez + idx, m_tmp, tau_c + q, dz + c,
                                        pi_val, ln2_val, pi_over_ln2, pre_prec, prec);
                acb_mul(uz + idx, m_tmp, gz_in + idx, prec);
                acb_get_mag(mag_uz + idx, uz + idx);
                acb_inv(inv_mz + idx, m_tmp, prec);
                if (conj_sym && q > 0 && q < N_pts / 2) {
                    slong idx2 = c * N_pts + (N_pts - q);
                    fmpz_set(ez + idx2, ez + idx);
                    acb_conj(m_cj, m_tmp);
                    acb_mul(uz + idx2, m_cj, gz_in + idx2, prec);
                    acb_get_mag(mag_uz + idx2, uz + idx2);
                    acb_conj(inv_mz + idx2, inv_mz + idx);
                }
            }
        }
        acb_clear(m_tmp);
        acb_clear(m_cj);
    }

    arb_clear(pi_val);
    arb_clear(ln2_val);
    arb_clear(pi_over_ln2);

    /* Main O(2^{2s} * N_pts) zero-exp ldexp accumulation loop with rigorous mag tail-skip.
     * When N_pts == 1, prec >= 4096, and n_cosets < 2 * max_threads, parallelize across
     * unique symmetric (a, c, c^a) pairs (or all (a, c) pairs when shifted) using per-coset
     * locks and ZERO intermediate prods[] buffer to saturate all cores at low RAM. */
    int gap_err = 0;
    slong global_max_de = -1000000000L;
    const slong skip_de_thresh = -(prec + 16);

    int use_pair_par = 0;
#ifdef _OPENMP
    if (N_pts == 1 && !omp_in_parallel() && prec >= 4096) {
        int max_t = omp_get_max_threads();
        if (max_t > 1 && n_cosets < 2 * max_t)
            use_pair_par = 1;
    }
#endif

    if (use_pair_par) {
        typedef struct {
            slong a;
            slong c;
            slong ca;
            int active;
            int is_diag;
        } ldexp_pair_t;

        const slong max_pairs = is_shifted ? (n_cosets * n_cosets) : (n_cosets * (n_cosets + 1) / 2);
        ldexp_pair_t *pairs = (ldexp_pair_t *)malloc((size_t)max_pairs * sizeof(ldexp_pair_t));
        fmpz *pair_de = _fmpz_vec_init(max_pairs);
        fmpq_t gap_chk;
        fmpq_init(gap_chk);
        slong n_pairs = 0;

        slong n_active = 0;
        for (slong a = 0; a < n_cosets; a++) {
            acb_zero(G_out + a);
            const fmpz *ea = (is_shifted ? ez : e0) + a;
            for (slong c = 0; c < n_cosets; c++) {
                slong ca = c ^ a;
                if (!is_shifted && c > ca) continue;
                fmpz_add(pair_de + n_pairs, (is_shifted ? ez : e0) + ca, e0 + c);
                fmpz_sub(pair_de + n_pairs, pair_de + n_pairs, ea);
                if (fmpz_sgn(pair_de + n_pairs) > 0) {
                    fmpq_add(gap_chk, (is_shifted ? dz : d0) + ca, d0 + c);
                    fmpq_sub(gap_chk, gap_chk, (is_shifted ? dz : d0) + a);
                    if (fmpq_sgn(gap_chk) < 0) gap_err = 1;
                }
                if (fmpz_fits_si(pair_de + n_pairs)) {
                    slong de_si = fmpz_get_si(pair_de + n_pairs);
                    if (de_si > global_max_de) global_max_de = de_si;
                }
                pairs[n_pairs].a = a;
                pairs[n_pairs].c = c;
                pairs[n_pairs].ca = ca;
                pairs[n_pairs].is_diag = (!is_shifted && c == ca);
                pairs[n_pairs].active = (fmpz_cmp_si(pair_de + n_pairs, skip_de_thresh) >= 0);
                if (pairs[n_pairs].active) n_active++;
                n_pairs++;
            }
        }
        fmpq_clear(gap_chk);

#ifdef _OPENMP
        omp_lock_t *locks = (omp_lock_t *)malloc((size_t)n_cosets * sizeof(omp_lock_t));
        for (slong a = 0; a < n_cosets; a++) omp_init_lock(&locks[a]);
#endif

        slong pair_work = (prec < 262144 && n_active > n_cosets) ? n_cosets : n_active;
        #pragma omp parallel num_threads(dbl_clamp_threads(pair_work))
        {
            acb_t prod; acb_init(prod);
            mag_t tmag; mag_init(tmag);

            #pragma omp for schedule(dynamic, 1)
            for (slong p = 0; p < n_pairs; p++) {
                slong a = pairs[p].a;
                slong c = pairs[p].c;
                slong ca = pairs[p].ca;
                if (!pairs[p].active) {
                    mag_mul(tmag, (is_shifted ? mag_uz : mag_u0) + ca, mag_u0 + c);
                    if (!is_shifted && !pairs[p].is_diag) mag_mul_2exp_si(tmag, tmag, 1);
                    mag_mul_2exp_fmpz(tmag, tmag, pair_de + p);
#ifdef _OPENMP
                    omp_set_lock(&locks[a]);
#endif
                    mag_add(arb_radref(acb_realref(G_out + a)), arb_radref(acb_realref(G_out + a)), tmag);
                    mag_add(arb_radref(acb_imagref(G_out + a)), arb_radref(acb_imagref(G_out + a)), tmag);
#ifdef _OPENMP
                    omp_unset_lock(&locks[a]);
#endif
                    continue;
                }
                if (pairs[p].is_diag) {
                    acb_sqr(prod, u0 + c, prec);
                } else {
                    acb_mul(prod, (is_shifted ? uz : u0) + ca, u0 + c, prec);
                    if (!is_shifted) acb_mul_2exp_si(prod, prod, 1);
                }
                acb_mul_2exp_fmpz(prod, prod, pair_de + p);
#ifdef _OPENMP
                omp_set_lock(&locks[a]);
#endif
                acb_add(G_out + a, G_out + a, prod, prec);
#ifdef _OPENMP
                omp_unset_lock(&locks[a]);
#endif
            }

            mag_clear(tmag);
            acb_clear(prod);
        }

#ifdef _OPENMP
        for (slong a = 0; a < n_cosets; a++) omp_destroy_lock(&locks[a]);
        free(locks);
#endif

        acb_srcptr inv_out = is_shifted ? inv_mz : inv_m0;
        #pragma omp parallel for schedule(static) num_threads(dbl_clamp_threads(n_cosets))
        for (slong a = 0; a < n_cosets; a++) {
            acb_mul(G_out + a, G_out + a, inv_out + a, prec);
        }

        _fmpz_vec_clear(pair_de, max_pairs);
        free(pairs);
    } else
    #pragma omp parallel if (!omp_in_parallel() && (n_cosets >= 1024 || (prec >= 4096 && n_cosets >= 8) || (total >= 1024 && N_pts > 1 && n_cosets >= 16)))
    {
        fmpz_t de;
        fmpz_init(de);
        acb_t prod, acc_q;
        acb_init(prod);
        acb_init(acc_q);
        fmpq_t gap_chk;
        fmpq_init(gap_chk);
        mag_t neg_err, tmag;
        mag_init(neg_err);
        mag_init(tmag);
        slong loc_max_de = -1000000000L;

        #pragma omp for schedule(static)
        for (slong a = 0; a < n_cosets; a++) {
            for (slong q = 0; q < N_pts; q++) {
                acb_zero(acc_q);
                mag_zero(neg_err);
                const slong aq = a * N_pts + q;
                const fmpz *ea = (is_shifted ? ez : e0) + aq;

                if (!is_shifted) {
                    /* Symmetric c <-> a^c half-loop: 2x fewer complex multiplies! */
                    for (slong c = 0; c < n_cosets; c++) {
                        slong ca = c ^ a;
                        if (c > ca) continue;

                        slong cq = c * N_pts + q;
                        slong caq = ca * N_pts + q;
                        fmpz_add(de, e0 + cq, e0 + caq);
                        fmpz_sub(de, de, ea);
                        if (fmpz_sgn(de) > 0) {
                            /* Only run exact fmpq subadditivity check if exponent ever > 0 */
                            fmpq_add(gap_chk, d0 + c, d0 + ca);
                            fmpq_sub(gap_chk, gap_chk, d0 + a);
                            if (fmpq_sgn(gap_chk) < 0) {
                                #pragma omp atomic write
                                gap_err = 1;
                            }
                        }
                        if (fmpz_fits_si(de)) {
                            slong de_si = fmpz_get_si(de);
                            if (de_si > loc_max_de) loc_max_de = de_si;
                        }

                        if (fmpz_cmp_si(de, skip_de_thresh) < 0) {
                            /* Rigorous Arb ball enclosure for negligible 2^{de} terms without acb_mul */
                            mag_mul(tmag, mag_u0 + cq, mag_u0 + caq);
                            if (c != ca) mag_mul_2exp_si(tmag, tmag, 1);
                            mag_mul_2exp_fmpz(tmag, tmag, de);
                            mag_add(neg_err, neg_err, tmag);
                            continue;
                        }

                        if (c == ca) {
                            acb_sqr(prod, u0 + cq, prec);
                        } else {
                            acb_mul(prod, u0 + cq, u0 + caq, prec);
                            acb_mul_2exp_si(prod, prod, 1);
                        }
                        acb_mul_2exp_fmpz(prod, prod, de);
                        acb_add(acc_q, acc_q, prod, prec);
                    }
                    if (!mag_is_zero(neg_err)) {
                        mag_add(arb_radref(acb_realref(acc_q)), arb_radref(acb_realref(acc_q)), neg_err);
                        mag_add(arb_radref(acb_imagref(acc_q)), arb_radref(acb_imagref(acc_q)), neg_err);
                    }
                    acb_mul(G_out + aq, acc_q, inv_m0 + aq, prec);
                } else {
                    /* Shifted loop: G_z[a] = sum_c w_{a^c, c} * g_z[a^c] * g_0[c] */
                    for (slong c = 0; c < n_cosets; c++) {
                        slong ca = c ^ a;
                        slong cq = c * N_pts + q;
                        slong caq = ca * N_pts + q;
                        fmpz_add(de, ez + caq, e0 + cq);
                        fmpz_sub(de, de, ea);
                        if (fmpz_sgn(de) > 0) {
                            fmpq_add(gap_chk, dz + ca, d0 + c);
                            fmpq_sub(gap_chk, gap_chk, dz + a);
                            if (fmpq_sgn(gap_chk) < 0) {
                                #pragma omp atomic write
                                gap_err = 1;
                            }
                        }
                        if (fmpz_fits_si(de)) {
                            slong de_si = fmpz_get_si(de);
                            if (de_si > loc_max_de) loc_max_de = de_si;
                        }

                        if (fmpz_cmp_si(de, skip_de_thresh) < 0) {
                            mag_mul(tmag, mag_uz + caq, mag_u0 + cq);
                            mag_mul_2exp_fmpz(tmag, tmag, de);
                            mag_add(neg_err, neg_err, tmag);
                            continue;
                        }

                        acb_mul(prod, uz + caq, u0 + cq, prec);
                        acb_mul_2exp_fmpz(prod, prod, de);
                        acb_add(acc_q, acc_q, prod, prec);
                    }
                    if (!mag_is_zero(neg_err)) {
                        mag_add(arb_radref(acb_realref(acc_q)), arb_radref(acb_realref(acc_q)), neg_err);
                        mag_add(arb_radref(acb_imagref(acc_q)), arb_radref(acb_imagref(acc_q)), neg_err);
                    }
                    acb_mul(G_out + aq, acc_q, inv_mz + aq, prec);
                }
            }
        }

        #pragma omp critical
        {
            if (loc_max_de > global_max_de) global_max_de = loc_max_de;
        }

        mag_clear(neg_err);
        mag_clear(tmag);
        fmpz_clear(de);
        acb_clear(prod);
        acb_clear(acc_q);
        fmpq_clear(gap_chk);
    }

    _mag_vec_clear(mag_u0, total);
    _fmpz_vec_clear(e0, total);
    _acb_vec_clear(u0, total);
    _acb_vec_clear(inv_m0, total);
    if (is_shifted) {
        _mag_vec_clear(mag_uz, total);
        _fmpz_vec_clear(ez, total);
        _acb_vec_clear(uz, total);
        _acb_vec_clear(inv_mz, total);
    }

    if (stats != NULL) {
        stats->ldexp_calls++;
        if (stats->ldexp_calls == 1 || global_max_de > stats->max_delta_exp)
            stats->max_delta_exp = global_max_de;
    }

    return gap_err ? -3 : 0;
}

/* ============================================================================
 * Certified Low-Scale Exact FWHT Doubling (Theorem 4.1(4))
 * ============================================================================ */

static void fwht_inplace_acb(acb_ptr v, slong n, slong prec)
{
    const int use_omp = (!omp_in_parallel() && n >= 256 && prec >= 512);
    if (!use_omp) {
        acb_t u, w;
        acb_init(u);
        acb_init(w);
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
        acb_clear(u);
        acb_clear(w);
        return;
    }

    #pragma omp parallel num_threads(dbl_clamp_threads(n / 2))
    {
        acb_t u, w;
        acb_init(u);
        acb_init(w);
        const slong half_n = n >> 1;
        for (slong h = 1; h < n; h <<= 1) {
            const slong mask = h - 1;
            #pragma omp for schedule(static)
            for (slong p = 0; p < half_n; p++) {
                slong j = ((p & ~mask) << 1) | (p & mask);
                acb_add(u, v + j, v + j + h, prec);
                acb_sub(w, v + j, v + j + h, prec);
                acb_set(v + j, u);
                acb_set(v + j + h, w);
            }
        }
        acb_clear(u);
        acb_clear(w);
    }
}

int theta_doubling_fwht_batch(
    acb_ptr G_out,
    acb_srcptr g0_in,
    acb_srcptr gz_in,
    const fmpq *d0,
    const fmpq *dz,
    acb_srcptr tau_c,
    slong s,
    slong N_pts,
    slong P_fwht,
    slong prec_out,
    theta_doubling_stats_t *stats)
{
    if (s < 1 || s > THETA_MAX_RANK || N_pts < 1 || P_fwht < 1 || prec_out < 1 ||
        !G_out || !g0_in || !d0 || !tau_c)
        return -1;
    const slong n_cosets = WORD(1) << s;
    const int is_shifted = (gz_in != NULL);
    if (is_shifted && dz == NULL) return -1;
    for (slong q = 0; q < N_pts; q++) {
        if (!acb_is_finite(tau_c + q) || !arb_is_positive(acb_realref(tau_c + q)))
            return -2;
    }

    arb_t pi_val;
    arb_init(pi_val);
    arb_const_pi(pi_val, P_fwht);
    int finite_ok = 1;

    /* Process each sample point q independently (OpenMP across q only when large) */
    #pragma omp parallel for schedule(static) if (!omp_in_parallel() && N_pts >= 32 && n_cosets >= 32)
    for (slong q = 0; q < N_pts; q++) {
        acb_ptr f0 = _acb_vec_init(n_cosets);
        acb_ptr fz = is_shifted ? _acb_vec_init(n_cosets) : NULL;
        acb_t arg, w_exp;
        arb_t d_arb;
        acb_init(arg);
        acb_init(w_exp);
        arb_init(d_arb);

        /* Scale f0[c] = exp(-pi * tau_c[q] * d0[c]) * g0[c, q] (and fz if shifted),
         * saving w_out[c] = exp(-pi * tau_c[q] * d_out[c]) so rescaling uses fast acb_inv instead of a 2nd acb_exp! */
        acb_ptr w_out = _acb_vec_init(n_cosets);
        #pragma omp parallel if (!omp_in_parallel() && P_fwht >= 4096 && n_cosets >= 8)
        {
            acb_t l_arg, l_wexp;
            arb_t l_darb;
            acb_init(l_arg); acb_init(l_wexp); arb_init(l_darb);
            #pragma omp for schedule(static)
            for (slong c = 0; c < n_cosets; c++) {
                arb_set_fmpq(l_darb, d0 + c, P_fwht);
                acb_mul_arb(l_arg, tau_c + q, l_darb, P_fwht);
                acb_mul_arb(l_arg, l_arg, pi_val, P_fwht);
                acb_neg(l_arg, l_arg);
                acb_exp(l_wexp, l_arg, P_fwht);
                acb_mul(f0 + c, l_wexp, g0_in + c * N_pts + q, P_fwht);
                if (!is_shifted) acb_set(w_out + c, l_wexp);

                if (is_shifted) {
                    arb_set_fmpq(l_darb, dz + c, P_fwht);
                    acb_mul_arb(l_arg, tau_c + q, l_darb, P_fwht);
                    acb_mul_arb(l_arg, l_arg, pi_val, P_fwht);
                    acb_neg(l_arg, l_arg);
                    acb_exp(l_wexp, l_arg, P_fwht);
                    acb_mul(fz + c, l_wexp, gz_in + c * N_pts + q, P_fwht);
                    acb_set(w_out + c, l_wexp);
                }
            }
            acb_clear(l_arg); acb_clear(l_wexp); arb_clear(l_darb);
        }

        /* Forward FWHT in O(s * 2^s) */
        fwht_inplace_acb(f0, n_cosets, P_fwht);
        if (is_shifted) {
            fwht_inplace_acb(fz, n_cosets, P_fwht);
            #pragma omp parallel for schedule(static) if (!omp_in_parallel() && P_fwht >= 4096 && n_cosets >= 8)
            for (slong i = 0; i < n_cosets; i++)
                acb_mul(fz + i, fz + i, f0 + i, P_fwht);
            fwht_inplace_acb(fz, n_cosets, P_fwht);
        } else {
            #pragma omp parallel for schedule(static) if (!omp_in_parallel() && P_fwht >= 4096 && n_cosets >= 8)
            for (slong i = 0; i < n_cosets; i++)
                acb_sqr(f0 + i, f0 + i, P_fwht);
            fwht_inplace_acb(f0, n_cosets, P_fwht);
        }

        /* Inverse normalization (2^{-s}) and rescale by 1 / w_out[a] = exp(+pi * tau_c[q] * d_out[a]) */
        acb_ptr conv = is_shifted ? fz : f0;
        #pragma omp parallel if (!omp_in_parallel() && P_fwht >= 4096 && n_cosets >= 8)
        {
            acb_t l_inv;
            acb_init(l_inv);
            #pragma omp for schedule(static)
            for (slong a = 0; a < n_cosets; a++) {
                acb_mul_2exp_si(conv + a, conv + a, -s);
                acb_div(l_inv, conv + a, w_out + a, P_fwht);
                acb_set_round(G_out + a * N_pts + q, l_inv, prec_out);
                if (!acb_is_finite(G_out + a * N_pts + q)) {
                    #pragma omp atomic write
                    finite_ok = 0;
                }
            }
            acb_clear(l_inv);
        }

        _acb_vec_clear(w_out, n_cosets);

        acb_clear(arg);
        acb_clear(w_exp);
        arb_clear(d_arb);
        _acb_vec_clear(f0, n_cosets);
        if (is_shifted) _acb_vec_clear(fz, n_cosets);
    }

    arb_clear(pi_val);
    if (!finite_ok) return -3;
    if (stats != NULL)
        stats->fwht_calls++;
    return 0;
}

/* ============================================================================
 * Certified 3-Band 2D-Bucketed Exact FWHT Doubling (O~(L * s * 2^s))
 *
 * Quantizes exact coset distances d_c into width-W buckets where
 *   W >= (P_pad * ln 2) / (pi * Re(tau_c)),  P_pad = prec + s + 24,
 * runs XOR-FWHT per populated bucket (and 1D-FFT along the bucket axis when
 * L_pop > 24), combines ONLY the exact 3 diagonal bands K in {k_a-1, k_a, k_a+1},
 * and encloses every omitted K >= k_a + 2 pair in a rigorous Arb mag_t tail ball.
 * ============================================================================ */

static slong next_pow2_bkt(slong n)
{
    slong p = 2;
    while (p < n) p <<= 1;
    return p;
}

int theta_doubling_bucket_fwht_batch(
    acb_ptr G_out,
    acb_srcptr g0_in,
    acb_srcptr gz_in,
    const fmpq *d0,
    const fmpq *dz,
    acb_srcptr tau_c,
    slong s,
    slong N_pts,
    slong prec,
    theta_doubling_stats_t *stats,
    theta_sub2s_metrics_t *metrics)
{
    if (s < 1 || s > THETA_MAX_RANK || N_pts < 1 || prec < 1 ||
        !G_out || !g0_in || !d0 || !tau_c)
        return -1;
    const slong n_cosets = WORD(1) << s;
    const int is_shifted = (gz_in != NULL);
    if (is_shifted && dz == NULL) return -1;
    if (s <= 1) return -4;

    for (slong q = 0; q < N_pts; q++) {
        if (!acb_is_finite(tau_c + q) || !arb_is_positive(acb_realref(tau_c + q)))
            return -2;
    }

    const slong P_pad = prec + s + 24;
    const slong P_work = prec + 2 * P_pad + s + 32; /* 3*prec + 3*s + 80 */

    /* Extract max d0/dz upper bound and min Re(tau_c) lower bound */
    double d_max_d = 0.0;
    arb_t da_tmp;
    arf_t ub_a, lb_a;
    arb_init(da_tmp); arf_init(ub_a); arf_init(lb_a);
    for (slong c = 0; c < n_cosets; c++) {
        arb_set_fmpq(da_tmp, d0 + c, 64);
        arb_get_ubound_arf(ub_a, da_tmp, 64);
        double v = arf_get_d(ub_a, ARF_RND_UP);
        if (v > d_max_d) d_max_d = v;
        if (is_shifted) {
            arb_set_fmpq(da_tmp, dz + c, 64);
            arb_get_ubound_arf(ub_a, da_tmp, 64);
            v = arf_get_d(ub_a, ARF_RND_UP);
            if (v > d_max_d) d_max_d = v;
        }
    }

    double tau_re_min = 1e300;
    for (slong q = 0; q < N_pts; q++) {
        arb_get_lbound_arf(lb_a, acb_realref(tau_c + q), 64);
        double tr = arf_get_d(lb_a, ARF_RND_DOWN);
        if (tr < tau_re_min) tau_re_min = tr;
    }
    arb_clear(da_tmp); arf_clear(ub_a); arf_clear(lb_a);

    if (!(tau_re_min > 0.0) || !isfinite(d_max_d) || d_max_d > 1e15)
        return -4;

    /* Bucket width W_d >= 1.004 * (P_pad * ln 2) / (pi * tau_re_min) */
    double W_d = 1.004 * ((double)P_pad * 0.6931471805599453) / (3.141592653589793 * tau_re_min);
    if (!(W_d > 0.0) || !isfinite(W_d))
        return -4;

    double L_est = floor(d_max_d / W_d) + 2.0;
    if (!isfinite(L_est) || L_est > 2048.0)
        return -4;

    /* Convert W_d to an exact rational W_q so bucket division k = floor(d / W_q)
     * yields exact remainders r_q = d - k * W_q strictly in [0, W_q).
     * Because 0 <= r_q < W_q strictly:
     *   - r1 + r2 - ra < 2*W_q  ==>  K = k1 + k2 >= ka - 1 ALWAYS (K <= ka - 2 impossible!)
     *   - r1 + r2 - ra > -W_q   ==>  K >= ka + 2 implies d1 + d2 - da > (K - ka - 1)*W_q! */
    fmpq_t W_q, q_div, r_q, kW_q;
    fmpz_t k_z;
    arf_t w_arf;
    fmpq_init(W_q); fmpq_init(q_div); fmpq_init(r_q); fmpq_init(kW_q);
    fmpz_init(k_z);
    arf_init(w_arf);
    arf_set_d(w_arf, W_d);
    arf_get_fmpq(W_q, w_arf);
    arf_clear(w_arf);

    arb_t W_arb, pi_val, ln2_val, chk_lhs, chk_rhs;
    arb_init(W_arb); arb_init(pi_val); arb_init(ln2_val);
    arb_init(chk_lhs); arb_init(chk_rhs);
    arb_set_fmpq(W_arb, W_q, P_work);
    arb_const_pi(pi_val, P_work);
    arb_const_log2(ln2_val, P_work);

    /* Certify strictly in Arb that pi * Re(tau_c[q]) * W_q > P_pad * ln(2) for every q. */
    arb_mul_si(chk_rhs, ln2_val, P_pad, 96);
    for (slong q = 0; q < N_pts; q++) {
        arb_mul(chk_lhs, acb_realref(tau_c + q), W_arb, 96);
        arb_mul(chk_lhs, chk_lhs, pi_val, 96);
        if (!arb_gt(chk_lhs, chk_rhs)) {
            fmpq_clear(W_q); fmpq_clear(q_div); fmpq_clear(r_q); fmpq_clear(kW_q);
            fmpz_clear(k_z);
            arb_clear(W_arb); arb_clear(pi_val); arb_clear(ln2_val);
            arb_clear(chk_lhs); arb_clear(chk_rhs);
            return -4;
        }
    }
    arb_clear(ln2_val); arb_clear(chk_lhs); arb_clear(chk_rhs);

    /* Exact rational bucket assignment k0[c] = floor(d0[c]/W_q), r0[c] = d0[c] - k0[c]*W_q in [0, W_q) */
    slong *k0 = (slong *)malloc((size_t)n_cosets * sizeof(slong));
    arb_ptr r0 = _arb_vec_init(n_cosets);
    slong *kz = is_shifted ? (slong *)malloc((size_t)n_cosets * sizeof(slong)) : NULL;
    arb_ptr rz = is_shifted ? _arb_vec_init(n_cosets) : NULL;
    slong L0 = 1, Lz = 1;
    int r_cert_ok = (k0 != NULL && (!is_shifted || kz != NULL));

    for (slong c = 0; r_cert_ok && c < n_cosets; c++) {
        fmpq_div(q_div, d0 + c, W_q);
        fmpz_fdiv_q(k_z, fmpq_numref(q_div), fmpq_denref(q_div));
        if (fmpz_sgn(k_z) < 0 || !fmpz_fits_si(k_z)) { r_cert_ok = 0; break; }
        slong kc = fmpz_get_si(k_z);
        if (kc > 2048) { r_cert_ok = 0; break; }
        fmpq_mul_fmpz(kW_q, W_q, k_z);
        fmpq_sub(r_q, d0 + c, kW_q);
        if (fmpq_sgn(r_q) < 0 || fmpq_cmp(r_q, W_q) >= 0) { r_cert_ok = 0; break; }
        arb_set_fmpq(r0 + c, r_q, P_work);
        k0[c] = kc;
        if (kc + 1 > L0) L0 = kc + 1;

        if (is_shifted) {
            fmpq_div(q_div, dz + c, W_q);
            fmpz_fdiv_q(k_z, fmpq_numref(q_div), fmpq_denref(q_div));
            if (fmpz_sgn(k_z) < 0 || !fmpz_fits_si(k_z)) { r_cert_ok = 0; break; }
            slong kcz = fmpz_get_si(k_z);
            if (kcz > 2048) { r_cert_ok = 0; break; }
            fmpq_mul_fmpz(kW_q, W_q, k_z);
            fmpq_sub(r_q, dz + c, kW_q);
            if (fmpq_sgn(r_q) < 0 || fmpq_cmp(r_q, W_q) >= 0) { r_cert_ok = 0; break; }
            arb_set_fmpq(rz + c, r_q, P_work);
            kz[c] = kcz;
            if (kcz + 1 > Lz) Lz = kcz + 1;
        }
    }
    fmpq_clear(W_q); fmpq_clear(q_div); fmpq_clear(r_q); fmpq_clear(kW_q);
    fmpz_clear(k_z);
    if (!r_cert_ok) {
        free(k0); _arb_vec_clear(r0, n_cosets);
        if (kz) free(kz);
        if (rz) _arb_vec_clear(rz, n_cosets);
        arb_clear(W_arb); arb_clear(pi_val);
        return -4;
    }

    const slong L_out = is_shifted ? Lz : L0;
    const slong L_sum = is_shifted ? (L0 + Lz - 1) : (2 * L0 - 1);

    /* Identify populated input buckets & needed output diagonal bands K in {ka-1, ka, ka+1} */
    int *has0 = (int *)calloc((size_t)L0, sizeof(int));
    int *hasz = is_shifted ? (int *)calloc((size_t)Lz, sizeof(int)) : NULL;
    int *needK = (int *)calloc((size_t)(L_sum + 2), sizeof(int));
    if (!has0 || (is_shifted && !hasz) || !needK) {
        free(has0); free(hasz); free(needK);
        free(k0); _arb_vec_clear(r0, n_cosets);
        if (kz) free(kz);
        if (rz) _arb_vec_clear(rz, n_cosets);
        arb_clear(W_arb); arb_clear(pi_val);
        return -5;
    }
    for (slong c = 0; c < n_cosets; c++) {
        has0[k0[c]] = 1;
        if (is_shifted) hasz[kz[c]] = 1;
        slong ka = is_shifted ? kz[c] : k0[c];
        if (ka >= 1 && ka - 1 < L_sum) needK[ka - 1] = 1;
        if (ka < L_sum) needK[ka] = 1;
        if (ka + 1 < L_sum) needK[ka + 1] = 1;
    }

    slong *pop0 = (slong *)malloc((size_t)L0 * sizeof(slong));
    slong L0_pop = 0;
    for (slong b = 0; b < L0; b++) if (has0[b]) pop0[L0_pop++] = b;

    slong *popz = is_shifted ? (slong *)malloc((size_t)Lz * sizeof(slong)) : NULL;
    slong Lz_pop = 0;
    if (is_shifted) {
        for (slong b = 0; b < Lz; b++) if (hasz[b]) popz[Lz_pop++] = b;
    }

    slong *b0_to_p = (slong *)malloc((size_t)L0 * sizeof(slong));
    for (slong b = 0; b < L0; b++) b0_to_p[b] = -1;
    for (slong p = 0; p < L0_pop; p++) b0_to_p[pop0[p]] = p;

    slong *bz_to_p = is_shifted ? (slong *)malloc((size_t)Lz * sizeof(slong)) : NULL;
    if (is_shifted) {
        for (slong b = 0; b < Lz; b++) bz_to_p[b] = -1;
        for (slong p = 0; p < Lz_pop; p++) bz_to_p[popz[p]] = p;
    }

    slong *K_list = (slong *)malloc((size_t)(L_sum + 2) * sizeof(slong));
    slong *K_to_idx = (slong *)malloc((size_t)(L_sum + 2) * sizeof(slong));
    slong n_needK = 0;
    for (slong K = 0; K < L_sum; K++) {
        if (needK[K]) {
            K_to_idx[K] = n_needK;
            K_list[n_needK++] = K;
        } else {
            K_to_idx[K] = -1;
        }
    }

    const int use_1d_fft = ((is_shifted ? (L0_pop * Lz_pop > 576) : (L0_pop > 24)) && L_sum >= 32);
    const slong N_b_fft = use_1d_fft ? next_pow2_bkt(L_sum) : 0;
    acb_dft_pre_t bkt_plan;
    if (use_1d_fft)
        acb_dft_precomp_init(bkt_plan, N_b_fft, P_work);

    /* Process each sample point q */
    for (slong q = 0; q < N_pts; q++) {
        acb_ptr F0 = _acb_vec_init(L0_pop * n_cosets);
        acb_ptr Fz = is_shifted ? _acb_vec_init(Lz_pop * n_cosets) : NULL;
        acb_ptr H  = _acb_vec_init(n_needK * n_cosets);

        mag_ptr M0 = (mag_ptr)malloc((size_t)L0 * sizeof(mag_struct));
        for (slong b = 0; b < L0; b++) { mag_init(M0 + b); mag_zero(M0 + b); }
        mag_ptr Mz = is_shifted ? (mag_ptr)malloc((size_t)Lz * sizeof(mag_struct)) : NULL;
        if (Mz) for (slong b = 0; b < Lz; b++) { mag_init(Mz + b); mag_zero(Mz + b); }

        acb_t arg, w_exp, prod, acc;
        acb_init(arg); acb_init(w_exp); acb_init(prod); acb_init(acc);
        mag_t mg;
        mag_init(mg);

        /* Step 1: Populate damped remainder slices F0[p][c] = exp(-pi*tau_c*r0[c]) * g0[c,q] */
        #pragma omp parallel if (!omp_in_parallel() && n_cosets >= 1024)
        {
            acb_t l_arg, l_wexp;
            acb_init(l_arg); acb_init(l_wexp);
            mag_t l_mg;
            mag_init(l_mg);
            mag_ptr l_M0 = (mag_ptr)malloc((size_t)L0 * sizeof(mag_struct));
            for (slong b = 0; b < L0; b++) { mag_init(l_M0 + b); mag_zero(l_M0 + b); }
            mag_ptr l_Mz = is_shifted ? (mag_ptr)malloc((size_t)Lz * sizeof(mag_struct)) : NULL;
            if (l_Mz) for (slong b = 0; b < Lz; b++) { mag_init(l_Mz + b); mag_zero(l_Mz + b); }

            #pragma omp for schedule(static)
            for (slong c = 0; c < n_cosets; c++) {
                slong b0 = k0[c];
                slong p0 = b0_to_p[b0];
                acb_mul_arb(l_arg, tau_c + q, r0 + c, P_work);
                acb_mul_arb(l_arg, l_arg, pi_val, P_work);
                acb_neg(l_arg, l_arg);
                acb_exp(l_wexp, l_arg, P_work);
                acb_mul(F0 + p0 * n_cosets + c, l_wexp, g0_in + c * N_pts + q, P_work);
                acb_get_mag(l_mg, g0_in + c * N_pts + q);
                mag_add(l_M0 + b0, l_M0 + b0, l_mg);

                if (is_shifted) {
                    slong bz = kz[c];
                    slong pz = bz_to_p[bz];
                    acb_mul_arb(l_arg, tau_c + q, rz + c, P_work);
                    acb_mul_arb(l_arg, l_arg, pi_val, P_work);
                    acb_neg(l_arg, l_arg);
                    acb_exp(l_wexp, l_arg, P_work);
                    acb_mul(Fz + pz * n_cosets + c, l_wexp, gz_in + c * N_pts + q, P_work);
                    acb_get_mag(l_mg, gz_in + c * N_pts + q);
                    mag_add(l_Mz + bz, l_Mz + bz, l_mg);
                }
            }

            #pragma omp critical(bkt_step1_m)
            {
                for (slong b = 0; b < L0; b++) mag_add(M0 + b, M0 + b, l_M0 + b);
                if (is_shifted) for (slong b = 0; b < Lz; b++) mag_add(Mz + b, Mz + b, l_Mz + b);
            }

            for (slong b = 0; b < L0; b++) mag_clear(l_M0 + b);
            free(l_M0);
            if (l_Mz) { for (slong b = 0; b < Lz; b++) mag_clear(l_Mz + b); free(l_Mz); }
            mag_clear(l_mg);
            acb_clear(l_arg); acb_clear(l_wexp);
        }

        /* Step 2: Forward XOR-FWHT per populated bucket */
        #pragma omp parallel for schedule(static) if (!omp_in_parallel() && L0_pop >= 4 && n_cosets >= 64)
        for (slong p = 0; p < L0_pop; p++)
            fwht_inplace_acb(F0 + p * n_cosets, n_cosets, P_work);
        if (is_shifted) {
            #pragma omp parallel for schedule(static) if (!omp_in_parallel() && Lz_pop >= 4 && n_cosets >= 64)
            for (slong p = 0; p < Lz_pop; p++)
                fwht_inplace_acb(Fz + p * n_cosets, n_cosets, P_work);
        }

        /* Step 3: Bucket-axis polynomial convolution -> H[K_idx][xi] */
        if (use_1d_fft) {
            /* True 2D-FFT: 1D-FFT along bucket axis for each XOR frequency xi */
            #pragma omp parallel if (!omp_in_parallel() && n_cosets >= 64)
            {
                acb_ptr buf0 = _acb_vec_init(N_b_fft);
                acb_ptr bufz = is_shifted ? _acb_vec_init(N_b_fft) : NULL;
                acb_ptr dft0 = _acb_vec_init(N_b_fft);
                acb_ptr dftz = is_shifted ? _acb_vec_init(N_b_fft) : NULL;
                acb_ptr conv = _acb_vec_init(N_b_fft);

                #pragma omp for schedule(static)
                for (slong xi = 0; xi < n_cosets; xi++) {
                    _acb_vec_zero(buf0, N_b_fft);
                    for (slong p = 0; p < L0_pop; p++)
                        acb_set(buf0 + pop0[p], F0 + p * n_cosets + xi);
                    acb_dft_precomp(dft0, buf0, bkt_plan, P_work);

                    if (is_shifted) {
                        _acb_vec_zero(bufz, N_b_fft);
                        for (slong p = 0; p < Lz_pop; p++)
                            acb_set(bufz + popz[p], Fz + p * n_cosets + xi);
                        acb_dft_precomp(dftz, bufz, bkt_plan, P_work);
                        for (slong u = 0; u < N_b_fft; u++)
                            acb_mul(dft0 + u, dft0 + u, dftz + u, P_work);
                    } else {
                        for (slong u = 0; u < N_b_fft; u++)
                            acb_sqr(dft0 + u, dft0 + u, P_work);
                    }

                    acb_dft_inverse_precomp(conv, dft0, bkt_plan, P_work);
                    for (slong ki = 0; ki < n_needK; ki++)
                        acb_set(H + ki * n_cosets + xi, conv + K_list[ki]);
                }

                _acb_vec_clear(buf0, N_b_fft);
                _acb_vec_clear(dft0, N_b_fft);
                _acb_vec_clear(conv, N_b_fft);
                if (is_shifted) {
                    _acb_vec_clear(bufz, N_b_fft);
                    _acb_vec_clear(dftz, N_b_fft);
                }
            }
        } else {
            /* Sparse populated-bucket pair accumulation */
            if (!is_shifted) {
                for (slong p1 = 0; p1 < L0_pop; p1++) {
                    for (slong p2 = p1; p2 < L0_pop; p2++) {
                        slong K = pop0[p1] + pop0[p2];
                        slong ki = (K < L_sum) ? K_to_idx[K] : -1;
                        if (ki < 0) continue;
                        acb_srcptr v1 = F0 + p1 * n_cosets;
                        acb_srcptr v2 = F0 + p2 * n_cosets;
                        acb_ptr dst = H + ki * n_cosets;
                        if (p1 == p2) {
                            for (slong xi = 0; xi < n_cosets; xi++) {
                                acb_sqr(prod, v1 + xi, P_work);
                                acb_add(dst + xi, dst + xi, prod, P_work);
                            }
                        } else {
                            for (slong xi = 0; xi < n_cosets; xi++) {
                                acb_mul(prod, v1 + xi, v2 + xi, P_work);
                                acb_mul_2exp_si(prod, prod, 1);
                                acb_add(dst + xi, dst + xi, prod, P_work);
                            }
                        }
                    }
                }
            } else {
                for (slong pz = 0; pz < Lz_pop; pz++) {
                    for (slong p0 = 0; p0 < L0_pop; p0++) {
                        slong K = popz[pz] + pop0[p0];
                        slong ki = (K < L_sum) ? K_to_idx[K] : -1;
                        if (ki < 0) continue;
                        acb_srcptr vz = Fz + pz * n_cosets;
                        acb_srcptr v0 = F0 + p0 * n_cosets;
                        acb_ptr dst = H + ki * n_cosets;
                        for (slong xi = 0; xi < n_cosets; xi++) {
                            acb_mul(prod, vz + xi, v0 + xi, P_work);
                            acb_add(dst + xi, dst + xi, prod, P_work);
                        }
                    }
                }
            }
        }

        /* Step 4: Inverse XOR-FWHT per needed diagonal band K */
        #pragma omp parallel for schedule(static) if (!omp_in_parallel() && n_needK >= 4 && n_cosets >= 64)
        for (slong ki = 0; ki < n_needK; ki++) {
            acb_ptr band = H + ki * n_cosets;
            fwht_inplace_acb(band, n_cosets, P_work);
            for (slong a = 0; a < n_cosets; a++)
                acb_mul_2exp_si(band + a, band + a, -s);
        }

        /* Step 5: Exact certified tail ball for all omitted bands K >= ka + 2:
         *   tail_mag[ka] = sum_{b1 + b2 >= ka + 2} 2^{-(b1 + b2 - ka - 1) * P_pad} * Mz[b1] * M0[b2] */
        mag_ptr tail_mag = (mag_ptr)malloc((size_t)L_out * sizeof(mag_struct));
        mag_t tmul;
        mag_init(tmul);
        for (slong ka = 0; ka < L_out; ka++) {
            mag_init(tail_mag + ka);
            mag_zero(tail_mag + ka);
        }
        for (slong p1 = 0; p1 < (is_shifted ? Lz_pop : L0_pop); p1++) {
            slong b1 = is_shifted ? popz[p1] : pop0[p1];
            const mag_struct *m1 = is_shifted ? (Mz + b1) : (M0 + b1);
            for (slong p2 = 0; p2 < L0_pop; p2++) {
                slong b2 = pop0[p2];
                slong K = b1 + b2;
                if (K < 2) continue;
                slong max_ka = (K - 2 < L_out - 1) ? (K - 2) : (L_out - 1);
                mag_mul(mg, m1, M0 + b2);
                for (slong ka = 0; ka <= max_ka; ka++) {
                    slong exp_shift = (K - ka - 1) * P_pad;
                    if (exp_shift > 1000000L) exp_shift = 1000000L;
                    mag_mul_2exp_si(tmul, mg, -exp_shift);
                    mag_add(tail_mag + ka, tail_mag + ka, tmul);
                }
            }
        }
        mag_clear(tmul);

        /* Step 6: 3-band recombination K in {ka - 1, ka, ka + 1} + certified Arb tail ball */
        #pragma omp parallel if (!omp_in_parallel() && n_cosets >= 1024)
        {
            arb_t exp_d;
            acb_t l_arg, l_wexp, l_prod, l_acc;
            arb_init(exp_d);
            acb_init(l_arg); acb_init(l_wexp); acb_init(l_prod); acb_init(l_acc);

            #pragma omp for schedule(static)
            for (slong a = 0; a < n_cosets; a++) {
                slong ka = is_shifted ? kz[a] : k0[a];
                const arb_struct *ra = is_shifted ? (rz + a) : (r0 + a);
                acb_zero(l_acc);

                /* Band K = ka - 1: exp(+pi * tau_c * (W + ra)) * H[ka - 1][a] */
                if (ka >= 1 && ka - 1 < L_sum && K_to_idx[ka - 1] >= 0) {
                    arb_add(exp_d, W_arb, ra, P_work);
                    acb_mul_arb(l_arg, tau_c + q, exp_d, P_work);
                    acb_mul_arb(l_arg, l_arg, pi_val, P_work);
                    acb_exp(l_wexp, l_arg, P_work);
                    acb_mul(l_prod, H + K_to_idx[ka - 1] * n_cosets + a, l_wexp, P_work);
                    acb_add(l_acc, l_acc, l_prod, P_work);
                }
                /* Band K = ka: exp(+pi * tau_c * ra) * H[ka][a] */
                if (ka < L_sum && K_to_idx[ka] >= 0) {
                    acb_mul_arb(l_arg, tau_c + q, ra, P_work);
                    acb_mul_arb(l_arg, l_arg, pi_val, P_work);
                    acb_exp(l_wexp, l_arg, P_work);
                    acb_mul(l_prod, H + K_to_idx[ka] * n_cosets + a, l_wexp, P_work);
                    acb_add(l_acc, l_acc, l_prod, P_work);
                }
                /* Band K = ka + 1: exp(-pi * tau_c * (W - ra)) * H[ka + 1][a] */
                if (ka + 1 < L_sum && K_to_idx[ka + 1] >= 0) {
                    arb_sub(exp_d, W_arb, ra, P_work);
                    acb_mul_arb(l_arg, tau_c + q, exp_d, P_work);
                    acb_mul_arb(l_arg, l_arg, pi_val, P_work);
                    acb_neg(l_arg, l_arg);
                    acb_exp(l_wexp, l_arg, P_work);
                    acb_mul(l_prod, H + K_to_idx[ka + 1] * n_cosets + a, l_wexp, P_work);
                    acb_add(l_acc, l_acc, l_prod, P_work);
                }

                /* Add certified omitted-band tail ball */
                if (!mag_is_zero(tail_mag + ka)) {
                    mag_add(arb_radref(acb_realref(l_acc)), arb_radref(acb_realref(l_acc)), tail_mag + ka);
                    mag_add(arb_radref(acb_imagref(l_acc)), arb_radref(acb_imagref(l_acc)), tail_mag + ka);
                }
                acb_set_round(G_out + a * N_pts + q, l_acc, prec);
            }

            arb_clear(exp_d);
            acb_clear(l_arg); acb_clear(l_wexp); acb_clear(l_prod); acb_clear(l_acc);
        }

        for (slong ka = 0; ka < L_out; ka++) mag_clear(tail_mag + ka);
        free(tail_mag);
        for (slong b = 0; b < L0; b++) mag_clear(M0 + b);
        free(M0);
        if (Mz) { for (slong b = 0; b < Lz; b++) mag_clear(Mz + b); free(Mz); }
        mag_clear(mg);
        acb_clear(arg); acb_clear(w_exp); acb_clear(prod); acb_clear(acc);
        _acb_vec_clear(F0, L0_pop * n_cosets);
        if (Fz) _acb_vec_clear(Fz, Lz_pop * n_cosets);
        _acb_vec_clear(H, n_needK * n_cosets);
    }

    if (use_1d_fft)
        acb_dft_precomp_clear(bkt_plan);

    if (metrics != NULL) {
        metrics->L_buckets = L_out;
        metrics->L_pop = is_shifted ? (L0_pop > Lz_pop ? L0_pop : Lz_pop) : L0_pop;
        metrics->P_work = P_work;
        metrics->total_pairs = (int64_t)n_cosets * (int64_t)n_cosets * (int64_t)N_pts;
        metrics->visited_pairs = (int64_t)n_needK * (int64_t)s * (int64_t)n_cosets * (int64_t)N_pts;
        metrics->surviving_pairs = metrics->visited_pairs;
    }
    if (stats != NULL)
        stats->fwht_calls++;

    free(has0); free(pop0); free(b0_to_p);
    if (hasz) free(hasz);
    if (popz) free(popz);
    if (bz_to_p) free(bz_to_p);
    free(needK); free(K_list); free(K_to_idx);
    free(k0); _arb_vec_clear(r0, n_cosets);
    if (kz) free(kz);
    if (rz) _arb_vec_clear(rz, n_cosets);
    arb_clear(W_arb); arb_clear(pi_val);
    return 0;
}

/* ============================================================================
 * Certified Sorted-d_a Tropical-Slack Sparse Doubling (O(2^s) RAM)
 *
 * Sorts cosets by exact d0[c] (ascending) and binary-searches k_half(a) where
 *   d0_lb[ord0[k_half]] > 0.5 * (d0_ub[a] + eps_cut_ub)  (unshifted)
 *   d0_lb[ord0[k_full]] >        dz_ub[a] + eps_cut_ub   (shifted)
 * skipping all (2^s - k_half)^2 dead pairs in O(1) via precomputed suffix mag_t
 * bounds and filtering dead pairs in 2 ns via outward-rounded double slack check.
 * ============================================================================ */

typedef struct {
    double d_approx;
    slong idx;
} d_sort_key_t;

static int cmp_d_sort_key(const void *pa, const void *pb)
{
    const d_sort_key_t *a = (const d_sort_key_t *)pa;
    const d_sort_key_t *b = (const d_sort_key_t *)pb;
    if (a->d_approx < b->d_approx) return -1;
    if (a->d_approx > b->d_approx) return 1;
    return (a->idx < b->idx) ? -1 : (a->idx > b->idx);
}

static slong lower_bound_d0(const double *d0_lb, const slong *ord0, slong n, double thresh)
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

int theta_doubling_tropical_sparse_batch_gap(
    acb_ptr G_out,
    acb_srcptr g0_in,
    acb_srcptr gz_in,
    const fmpq *d0,
    const fmpq *dz,
    const fmpq *gap_per_coset,
    acb_srcptr tau_c,
    slong s,
    slong N_pts,
    slong prec,
    theta_doubling_stats_t *stats,
    theta_sub2s_metrics_t *metrics)
{
    if (s < 1 || s > THETA_MAX_RANK || N_pts < 1 || prec < 1 ||
        !G_out || !g0_in || !d0 || !tau_c)
        return -1;
    const slong n_cosets = WORD(1) << s;
    const int is_shifted = (gz_in != NULL);
    if (is_shifted && dz == NULL) return -1;
    if (N_pts > WORD_MAX / n_cosets) return -1;

    for (slong q = 0; q < N_pts; q++) {
        if (!acb_is_finite(tau_c + q) || !arb_is_positive(acb_realref(tau_c + q)))
            return -2;
    }

    /* Extract strict outward-rounded double bounds on d0[c] (and dz[c], gap_per_coset[c]) */
    double *d0_lb = (double *)malloc((size_t)n_cosets * sizeof(double));
    double *d0_ub = (double *)malloc((size_t)n_cosets * sizeof(double));
    double *dz_lb = is_shifted ? (double *)malloc((size_t)n_cosets * sizeof(double)) : NULL;
    double *dz_ub = is_shifted ? (double *)malloc((size_t)n_cosets * sizeof(double)) : NULL;
    double *gap_lb = (gap_per_coset != NULL) ? (double *)malloc((size_t)n_cosets * sizeof(double)) : NULL;
    d_sort_key_t *keys = (d_sort_key_t *)malloc((size_t)n_cosets * sizeof(d_sort_key_t));

    arb_t da_tmp;
    arf_t lb_a, ub_a;
    arb_init(da_tmp); arf_init(lb_a); arf_init(ub_a);
    double d_max_ub = 0.0;
    for (slong c = 0; c < n_cosets; c++) {
        arb_set_fmpq(da_tmp, d0 + c, 64);
        arb_get_lbound_arf(lb_a, da_tmp, 64);
        arb_get_ubound_arf(ub_a, da_tmp, 64);
        d0_lb[c] = arf_get_d(lb_a, ARF_RND_DOWN);
        d0_ub[c] = arf_get_d(ub_a, ARF_RND_UP);
        if (d0_ub[c] > d_max_ub) d_max_ub = d0_ub[c];
        keys[c].d_approx = d0_lb[c];
        keys[c].idx = c;
        if (is_shifted) {
            arb_set_fmpq(da_tmp, dz + c, 64);
            arb_get_lbound_arf(lb_a, da_tmp, 64);
            arb_get_ubound_arf(ub_a, da_tmp, 64);
            dz_lb[c] = arf_get_d(lb_a, ARF_RND_DOWN);
            dz_ub[c] = arf_get_d(ub_a, ARF_RND_UP);
            if (dz_ub[c] > d_max_ub) d_max_ub = dz_ub[c];
        }
        if (gap_lb != NULL) {
            arb_set_fmpq(da_tmp, gap_per_coset + c, 64);
            arb_get_lbound_arf(lb_a, da_tmp, 64);
            gap_lb[c] = arf_get_d(lb_a, ARF_RND_DOWN);
        }
    }

    double *tau_re_lb = (double *)malloc((size_t)N_pts * sizeof(double));
    int ok_double = (d_max_ub > 0.0 && d_max_ub < 1e12 && isfinite(d_max_ub));
    for (slong q = 0; q < N_pts; q++) {
        arb_get_lbound_arf(lb_a, acb_realref(tau_c + q), 64);
        tau_re_lb[q] = arf_get_d(lb_a, ARF_RND_DOWN);
        if (!(tau_re_lb[q] > 0.0) || !isfinite(tau_re_lb[q])) ok_double = 0;
    }
    arb_clear(da_tmp); arf_clear(lb_a); arf_clear(ub_a);

    if (!ok_double) {
        free(d0_lb); free(d0_ub); free(keys); free(tau_re_lb);
        if (dz_lb) free(dz_lb);
        if (dz_ub) free(dz_ub);
        if (gap_lb) free(gap_lb);
        return theta_doubling_ldexp_batch(G_out, g0_in, gz_in, d0, dz, tau_c, s, N_pts, prec, stats);
    }

    /* Sort cosets ascending by d0_lb (guaranteeing d0_lb[ord0[i]] is monotonically non-decreasing!) */
    qsort(keys, (size_t)n_cosets, sizeof(d_sort_key_t), cmp_d_sort_key);
    slong *ord0 = (slong *)malloc((size_t)n_cosets * sizeof(slong));
    slong *rank0 = (slong *)malloc((size_t)n_cosets * sizeof(slong));
    for (slong i = 0; i < n_cosets; i++) {
        ord0[i] = keys[i].idx;
        rank0[keys[i].idx] = i;
    }
    free(keys);

    const slong pre_prec = prec + estimate_exp_prec_pad(d0, is_shifted ? dz : NULL, n_cosets, tau_c, N_pts);
    arb_t pi_val, ln2_val, pi_over_ln2;
    arb_init(pi_val); arb_init(ln2_val); arb_init(pi_over_ln2);
    arb_const_pi(pi_val, pre_prec);
    arb_const_log2(ln2_val, pre_prec);
    arb_div(pi_over_ln2, pi_val, ln2_val, pre_prec);

    const slong total = n_cosets * N_pts;
    fmpz *e0 = _fmpz_vec_init(total);
    acb_ptr u0 = _acb_vec_init(total);
    acb_ptr inv_m0 = _acb_vec_init(total);
    mag_ptr mag_g0 = _mag_vec_init(total);

    fmpz *ez = is_shifted ? _fmpz_vec_init(total) : NULL;
    acb_ptr uz = is_shifted ? _acb_vec_init(total) : NULL;
    acb_ptr inv_mz = is_shifted ? _acb_vec_init(total) : NULL;
    mag_ptr mag_gz = is_shifted ? _mag_vec_init(total) : NULL;

    int conj_sym = (N_pts >= 4 && (N_pts & 1) == 0);
    if (conj_sym) {
        acb_t cj; acb_init(cj);
        for (slong q = 1; q < N_pts / 2; q++) {
            acb_conj(cj, tau_c + q);
            if (!acb_equal(cj, tau_c + (N_pts - q))) { conj_sym = 0; break; }
        }
        acb_clear(cj);
    }

    #pragma omp parallel for schedule(static) if (!omp_in_parallel() && (total >= 1024 || (prec >= 4096 && n_cosets >= 8)))
    for (slong c = 0; c < n_cosets; c++) {
        acb_t m_tmp, m_cj;
        acb_init(m_tmp); acb_init(m_cj);
        slong q_lim = conj_sym ? (N_pts / 2 + 1) : N_pts;
        for (slong q = 0; q < q_lim; q++) {
            slong idx = c * N_pts + q;
            factor_exp_neg_pi_tau_d(e0 + idx, m_tmp, tau_c + q, d0 + c,
                                    pi_val, ln2_val, pi_over_ln2, pre_prec, prec);
            acb_mul(u0 + idx, m_tmp, g0_in + idx, prec);
            acb_get_mag(mag_g0 + idx, g0_in + idx);
            if (!is_shifted) acb_inv(inv_m0 + idx, m_tmp, prec);

            if (conj_sym && q > 0 && q < N_pts / 2) {
                slong idx2 = c * N_pts + (N_pts - q);
                fmpz_set(e0 + idx2, e0 + idx);
                acb_conj(m_cj, m_tmp);
                acb_mul(u0 + idx2, m_cj, g0_in + idx2, prec);
                acb_get_mag(mag_g0 + idx2, g0_in + idx2);
                if (!is_shifted) acb_conj(inv_m0 + idx2, inv_m0 + idx);
            }

            if (is_shifted) {
                factor_exp_neg_pi_tau_d(ez + idx, m_tmp, tau_c + q, dz + c,
                                        pi_val, ln2_val, pi_over_ln2, pre_prec, prec);
                acb_mul(uz + idx, m_tmp, gz_in + idx, prec);
                acb_get_mag(mag_gz + idx, gz_in + idx);
                acb_inv(inv_mz + idx, m_tmp, prec);
                if (conj_sym && q > 0 && q < N_pts / 2) {
                    slong idx2 = c * N_pts + (N_pts - q);
                    fmpz_set(ez + idx2, ez + idx);
                    acb_conj(m_cj, m_tmp);
                    acb_mul(uz + idx2, m_cj, gz_in + idx2, prec);
                    acb_get_mag(mag_gz + idx2, gz_in + idx2);
                    acb_conj(inv_mz + idx2, inv_mz + idx);
                }
            }
        }
        acb_clear(m_tmp); acb_clear(m_cj);
    }
    arb_clear(pi_val); arb_clear(ln2_val); arb_clear(pi_over_ln2);

    /* Precompute suffix sum suf_mag_g0[q * n_cosets + i] = sum_{j >= i} |g0[ord0[j], q]|,
     * max_mag_g0[q], max_mag_gz[q], and per-skipped-pair O(1) tail unit max_pair_tail[q]. */
    const slong shift_bits = prec + s + 20;
    mag_ptr suf_mag_g0 = _mag_vec_init(total);
    mag_ptr max_mag_gz = is_shifted ? _mag_vec_init(N_pts) : NULL;
    mag_ptr max_pair_tail = _mag_vec_init(N_pts);
    mag_ptr cs_gap_tail   = _mag_vec_init(N_pts);

    for (slong q = 0; q < N_pts; q++) {
        mag_t mg0_max, m_sq, m_cs_sum;
        mag_init(mg0_max); mag_init(m_sq); mag_init(m_cs_sum);
        mag_zero(mg0_max); mag_zero(m_cs_sum);
        mag_set(suf_mag_g0 + q * n_cosets + (n_cosets - 1), mag_g0 + ord0[n_cosets - 1] * N_pts + q);
        mag_max(mg0_max, mg0_max, mag_g0 + ord0[n_cosets - 1] * N_pts + q);
        for (slong i = n_cosets - 2; i >= 0; i--) {
            const mag_struct *cur_m = mag_g0 + ord0[i] * N_pts + q;
            mag_add(suf_mag_g0 + q * n_cosets + i,
                    suf_mag_g0 + q * n_cosets + (i + 1), cur_m);
            mag_max(mg0_max, mg0_max, cur_m);
        }
        if (is_shifted) {
            for (slong c = 0; c < n_cosets; c++) {
                mag_max(max_mag_gz + q, max_mag_gz + q, mag_gz + c * N_pts + q);
                if (c >= 1) mag_add(m_cs_sum, m_cs_sum, mag_g0 + c * N_pts + q);
            }
            mag_mul(max_pair_tail + q, mg0_max, max_mag_gz + q);
            mag_mul(cs_gap_tail + q, max_mag_gz + q, m_cs_sum);
        } else {
            for (slong c = 1; c < n_cosets; c++) {
                mag_mul(m_sq, mag_g0 + c * N_pts + q, mag_g0 + c * N_pts + q);
                mag_add(m_cs_sum, m_cs_sum, m_sq);
            }
            mag_mul(max_pair_tail + q, mg0_max, mg0_max);
            mag_set(cs_gap_tail + q, m_cs_sum);
        }
        mag_mul_2exp_si(max_pair_tail + q, max_pair_tail + q, -shift_bits);
        mag_mul_2exp_si(cs_gap_tail + q, cs_gap_tail + q, -shift_bits);
        mag_clear(mg0_max); mag_clear(m_sq); mag_clear(m_cs_sum);
    }

    double *eps_cut_arr = (double *)malloc((size_t)N_pts * sizeof(double));
    int eps_cert_ok = 1;
    {
        /* Pure-Arb certified sparse cutoff eps_cut_arr[q]:
         * Certifies strictly in Arb that even after worst-case IEEE-754 double rounding
         * error (<= 32 * 2^{-52} * (3 * d_max_ub + eps_q)) on (d0_lb[c] + d0_lb[ca]) - da_ub,
         * every skipped pair obeys pi * Re(tau_c[q]) * delta_exact > shift_bits * ln(2). */
        arb_t pi_c, ln2_c, req_c, denom_c, eps_a, cush_a, eff_a, lhs_c, rhs_c;
        arf_t ub_e;
        arb_init(pi_c); arb_init(ln2_c); arb_init(req_c); arb_init(denom_c);
        arb_init(eps_a); arb_init(cush_a); arb_init(eff_a); arb_init(lhs_c); arb_init(rhs_c);
        arf_init(ub_e);
        arb_const_pi(pi_c, 96);
        arb_const_log2(ln2_c, 96);
        arb_mul_si(rhs_c, ln2_c, shift_bits, 96);
        arb_mul_si(req_c, ln2_c, shift_bits + 2, 96);
        for (slong q = 0; q < N_pts; q++) {
            arb_mul(denom_c, pi_c, acb_realref(tau_c + q), 96);
            arb_div(eps_a, req_c, denom_c, 96);
            arb_set_d(cush_a, 3.0 * d_max_ub);
            arb_add(cush_a, cush_a, eps_a, 96);
            arb_mul_2exp_si(cush_a, cush_a, -44); /* 256 * 2^{-52} worst-case rounding cushion */
            arb_add(eps_a, eps_a, cush_a, 96);
            arb_get_ubound_arf(ub_e, eps_a, 96);
            double eq_d = arf_get_d(ub_e, ARF_RND_UP);
            if (!isfinite(eq_d) || eq_d <= 0.0) { eps_cert_ok = 0; break; }
            eps_cut_arr[q] = eq_d;
            /* Strict Arb post-check on exact double value eq_d minus worst-case rounding cushion */
            arb_set_d(eps_a, eq_d);
            arb_set_d(cush_a, 3.0 * d_max_ub + eq_d);
            arb_mul_2exp_si(cush_a, cush_a, -45); /* 128 * 2^{-52} */
            arb_sub(eff_a, eps_a, cush_a, 96);
            arb_mul(lhs_c, denom_c, eff_a, 96);
            if (!arb_gt(lhs_c, rhs_c)) { eps_cert_ok = 0; break; }
        }
        arf_clear(ub_e);
        arb_clear(pi_c); arb_clear(ln2_c); arb_clear(req_c); arb_clear(denom_c);
        arb_clear(eps_a); arb_clear(cush_a); arb_clear(eff_a); arb_clear(lhs_c); arb_clear(rhs_c);
    }
    if (!eps_cert_ok) {
        free(eps_cut_arr);
        free(d0_lb); free(d0_ub);
        if (dz_lb) free(dz_lb);
        if (dz_ub) free(dz_ub);
        if (gap_lb) free(gap_lb);
        free(tau_re_lb); free(ord0); free(rank0);
        _mag_vec_clear(mag_g0, total); if (mag_gz) _mag_vec_clear(mag_gz, total);
        _mag_vec_clear(suf_mag_g0, total); if (max_mag_gz) _mag_vec_clear(max_mag_gz, N_pts);
        _mag_vec_clear(max_pair_tail, N_pts); _mag_vec_clear(cs_gap_tail, N_pts);
        _acb_vec_clear(u0, total); _fmpz_vec_clear(e0, total); _acb_vec_clear(inv_m0, total);
        if (is_shifted) {
            _acb_vec_clear(uz, total); _fmpz_vec_clear(ez, total); _acb_vec_clear(inv_mz, total);
        }
        return -4;
    }

    int gap_err = 0;
    slong global_max_de = -1000000000L;
    int64_t global_visited = 0;
    int64_t global_surviving = 0;

    /* Certified AVX-512 double-ball fast path for scalar Stage-1 calls (N_pts == 1, prec <= 64) */
    if (N_pts == 1 && prec <= 64 && n_cosets >= 8) {
        int fits_si = 1;
        slong *e0_si = (slong *)malloc((size_t)n_cosets * sizeof(slong));
        slong *ez_si = is_shifted ? (slong *)malloc((size_t)n_cosets * sizeof(slong)) : NULL;
        double *d0_lb_ord = (double *)malloc((size_t)n_cosets * sizeof(double));
        for (slong i = 0; i < n_cosets; i++) {
            d0_lb_ord[i] = d0_lb[ord0[i]];
            if (fmpz_bits(e0 + i) > 50 || (is_shifted && fmpz_bits(ez + i) > 50)) {
                fits_si = 0; break;
            }
            e0_si[i] = fmpz_get_si(e0 + i);
            if (is_shifted) ez_si[i] = fmpz_get_si(ez + i);
        }
        int fast_ok = 0;
        if (fits_si) {
            s1_dball_ws_t dws;
            s1_dball_ws_init(&dws, n_cosets, is_shifted);
            slong skip_de_th = -(prec + s + 8);
            if (!is_shifted) {
                /* Exact Cauchy-Schwarz suffix sum-of-squares matching stage1_fast_ball contract */
                mag_ptr suf_sq = (mag_ptr)malloc((size_t)n_cosets * sizeof(mag_struct));
                mag_t msq;
                mag_init(msq);
                for (slong i = 0; i < n_cosets; i++) mag_init(suf_sq + i);
                mag_mul(suf_sq + (n_cosets - 1), mag_g0 + ord0[n_cosets - 1], mag_g0 + ord0[n_cosets - 1]);
                for (slong i = n_cosets - 2; i >= 0; i--) {
                    mag_mul(msq, mag_g0 + ord0[i], mag_g0 + ord0[i]);
                    mag_add(suf_sq + i, suf_sq + (i + 1), msq);
                }
                mag_clear(msq);
                fast_ok = s1_fast_doubling_sparse_unshifted(
                    G_out, g0_in, u0, inv_m0, e0_si,
                    d0_lb, d0_lb_ord, d0_ub, gap_lb, ord0, rank0,
                    suf_sq, max_pair_tail + 0, cs_gap_tail + 0,
                    eps_cut_arr[0], shift_bits, skip_de_th,
                    n_cosets, prec, &dws, &global_max_de);
                for (slong i = 0; i < n_cosets; i++) mag_clear(suf_sq + i);
                free(suf_sq);
            } else {
                fast_ok = s1_fast_doubling_sparse_shifted(
                    G_out, g0_in, gz_in, u0, uz, inv_mz, e0_si, ez_si,
                    d0_lb, d0_lb_ord, dz_lb, dz_ub, gap_lb, ord0,
                    suf_mag_g0, max_mag_gz + 0, max_pair_tail + 0, cs_gap_tail + 0,
                    eps_cut_arr[0], shift_bits, skip_de_th,
                    n_cosets, prec, &dws, &global_max_de);
            }
            s1_dball_ws_clear(&dws);
        }
        free(e0_si);
        if (ez_si) free(ez_si);
        free(d0_lb_ord);

        if (fast_ok) {
            for (slong q = 0; q < N_pts; q++) {
                mag_clear(max_pair_tail + q);
                mag_clear(cs_gap_tail + q);
            }
            free(max_pair_tail); free(cs_gap_tail);
            if (gap_lb) free(gap_lb);
            for (slong i = 0; i < total; i++) { mag_clear(mag_g0 + i); mag_clear(suf_mag_g0 + i); }
            free(mag_g0); free(suf_mag_g0);
            _fmpz_vec_clear(e0, total); _acb_vec_clear(u0, total); _acb_vec_clear(inv_m0, total);
            if (is_shifted) {
                for (slong i = 0; i < total; i++) mag_clear(mag_gz + i);
                free(mag_gz);
                for (slong q = 0; q < N_pts; q++) mag_clear(max_mag_gz + q);
                free(max_mag_gz);
                _fmpz_vec_clear(ez, total); _acb_vec_clear(uz, total); _acb_vec_clear(inv_mz, total);
                free(dz_lb); free(dz_ub);
            }
            free(d0_lb); free(d0_ub); free(ord0); free(rank0);
            free(tau_re_lb); free(eps_cut_arr);
            if (metrics != NULL) {
                metrics->L_buckets = 0; metrics->L_pop = 0; metrics->P_work = prec;
                metrics->total_pairs = (int64_t)n_cosets * (int64_t)n_cosets;
                metrics->visited_pairs = metrics->total_pairs;
                metrics->surviving_pairs = metrics->total_pairs;
            }
            if (stats != NULL) {
                stats->ldexp_calls++;
                if (stats->ldexp_calls == 1 || global_max_de > stats->max_delta_exp)
                    stats->max_delta_exp = global_max_de;
            }
            return 0;
        }
    }

    #pragma omp parallel if (!omp_in_parallel() && (n_cosets >= 512 || (prec >= 4096 && n_cosets >= 8) || (total >= 1024 && N_pts > 1 && n_cosets >= 16)))
    {
        fmpz_t de; fmpz_init(de);
        acb_t prod, acc_q; acb_init(prod); acb_init(acc_q);
        fmpq_t gap_chk; fmpq_init(gap_chk);
        mag_t neg_err, tmag; mag_init(neg_err); mag_init(tmag);
        slong loc_max_de = -1000000000L;
        int64_t loc_visited = 0;
        int64_t loc_surv = 0;

        #pragma omp for schedule(dynamic, 8)
        for (slong a = 0; a < n_cosets; a++) {
            const double half_gap_a = (gap_lb != NULL) ? (0.5 * gap_lb[a]) : 0.0;
            for (slong q = 0; q < N_pts; q++) {
                const slong aq = a * N_pts + q;
                const double eps_q = eps_cut_arr[q];

                /* Per-Coset Certified Parallelogram-Gap O(1) Collapse!
                 * Whenever gap(a)/2 > eps_q, EVERY c not in {0, a} (unshifted) or c != 0 (shifted)
                 * has d[a^c] + d0[c] - d[a] >= gap(a)/2 > eps_q -> strictly <= 2^{-shift_bits}! */
                if (half_gap_a > eps_q) {
                    if (!is_shifted) {
                        if (a == 0) acb_sqr(G_out + aq, g0_in + q, prec);
                        else {
                            acb_mul(G_out + aq, g0_in + q, g0_in + aq, prec);
                            acb_mul_2exp_si(G_out + aq, G_out + aq, 1);
                        }
                        loc_visited += (a == 0) ? 1 : 2;
                        loc_surv += (a == 0) ? 1 : 2;
                    } else {
                        acb_mul(G_out + aq, gz_in + aq, g0_in + q, prec);
                        loc_visited += 1;
                        loc_surv += 1;
                    }
                    mag_add(arb_radref(acb_realref(G_out + aq)), arb_radref(acb_realref(G_out + aq)), cs_gap_tail + q);
                    mag_add(arb_radref(acb_imagref(G_out + aq)), arb_radref(acb_imagref(G_out + aq)), cs_gap_tail + q);
                    continue;
                }

                acb_zero(acc_q);
                mag_zero(neg_err);
                const fmpz *ea = (is_shifted ? ez : e0) + aq;
                ulong skipped_cnt = 0;

                if (!is_shifted) {
                    /* Binary-search half-cutoff: d0_lb[ord0[k_half]] > 0.5 * (d0_ub[a] + eps_q) */
                    double half_thresh = 0.5 * (d0_ub[a] + eps_q) * (1.0 + 1e-11);
                    slong k_half = lower_bound_d0(d0_lb, ord0, n_cosets, half_thresh);

                    /* Enclose ALL (2^s - k_half)^2 skipped pairs in O(1) via suffix mag_t! */
                    if (k_half < n_cosets) {
                        const mag_struct *sm = suf_mag_g0 + q * n_cosets + k_half;
                        mag_mul(tmag, sm, sm);
                        mag_mul_2exp_si(tmag, tmag, -shift_bits);
                        mag_add(neg_err, neg_err, tmag);
                    }

                    const double da_ub = d0_ub[a];
                    for (slong i = 0; i < k_half; i++) {
                        slong c = ord0[i];
                        slong ca = c ^ a;
                        slong r_ca = rank0[ca];
                        if (r_ca < k_half && c > ca)
                            continue; /* Symmetric half already processed */
                        loc_visited += (c == ca) ? 1 : 2;

                        double delta_lb = (d0_lb[c] + d0_lb[ca]) - da_ub;
                        if (delta_lb > eps_q) {
                            /* O(1)-cycle dead-pair skip: enclosed in batch via max_pair_tail[q] */
                            skipped_cnt += (c == ca) ? 1UL : 2UL;
                            continue;
                        }

                        loc_surv += (c == ca) ? 1 : 2;
                        slong cq = c * N_pts + q;
                        slong caq = ca * N_pts + q;
                        fmpz_add(de, e0 + cq, e0 + caq);
                        fmpz_sub(de, de, ea);
                        if (fmpz_sgn(de) > 0) {
                            fmpq_add(gap_chk, d0 + c, d0 + ca);
                            fmpq_sub(gap_chk, gap_chk, d0 + a);
                            if (fmpq_sgn(gap_chk) < 0) {
                                #pragma omp atomic write
                                gap_err = 1;
                            }
                        }
                        if (fmpz_fits_si(de)) {
                            slong de_si = fmpz_get_si(de);
                            if (de_si > loc_max_de) loc_max_de = de_si;
                        }

                        if (c == ca) {
                            acb_sqr(prod, u0 + cq, prec);
                        } else {
                            acb_mul(prod, u0 + cq, u0 + caq, prec);
                            acb_mul_2exp_si(prod, prod, 1);
                        }
                        acb_mul_2exp_fmpz(prod, prod, de);
                        acb_add(acc_q, acc_q, prod, prec);
                    }

                    if (skipped_cnt > 0) {
                        mag_mul_ui(tmag, max_pair_tail + q, skipped_cnt);
                        mag_add(neg_err, neg_err, tmag);
                    }

                    /* Add exact rescaled neg_err directly to output (already unnormalized by inv_m0!) */
                    acb_mul(G_out + aq, acc_q, inv_m0 + aq, prec);
                    if (!mag_is_zero(neg_err)) {
                        mag_add(arb_radref(acb_realref(G_out + aq)), arb_radref(acb_realref(G_out + aq)), neg_err);
                        mag_add(arb_radref(acb_imagref(G_out + aq)), arb_radref(acb_imagref(G_out + aq)), neg_err);
                    }
                } else {
                    /* Shifted: binary-search k_full where d0_lb[ord0[k_full]] > dz_ub[a] + eps_q */
                    double full_thresh = (dz_ub[a] + eps_q) * (1.0 + 1e-11);
                    slong k_full = lower_bound_d0(d0_lb, ord0, n_cosets, full_thresh);

                    if (k_full < n_cosets) {
                        mag_mul(tmag, suf_mag_g0 + q * n_cosets + k_full, max_mag_gz + q);
                        mag_mul_2exp_si(tmag, tmag, -shift_bits);
                        mag_add(neg_err, neg_err, tmag);
                    }

                    const double dza_ub = dz_ub[a];
                    for (slong i = 0; i < k_full; i++) {
                        slong c = ord0[i];
                        slong ca = c ^ a;
                        loc_visited++;

                        double delta_lb = (dz_lb[ca] + d0_lb[c]) - dza_ub;
                        if (delta_lb > eps_q) {
                            skipped_cnt++;
                            continue;
                        }

                        loc_surv++;
                        slong cq = c * N_pts + q;
                        slong caq = ca * N_pts + q;
                        fmpz_add(de, ez + caq, e0 + cq);
                        fmpz_sub(de, de, ea);
                        if (fmpz_sgn(de) > 0) {
                            fmpq_add(gap_chk, dz + ca, d0 + c);
                            fmpq_sub(gap_chk, gap_chk, dz + a);
                            if (fmpq_sgn(gap_chk) < 0) {
                                #pragma omp atomic write
                                gap_err = 1;
                            }
                        }
                        if (fmpz_fits_si(de)) {
                            slong de_si = fmpz_get_si(de);
                            if (de_si > loc_max_de) loc_max_de = de_si;
                        }

                        acb_mul(prod, uz + caq, u0 + cq, prec);
                        acb_mul_2exp_fmpz(prod, prod, de);
                        acb_add(acc_q, acc_q, prod, prec);
                    }

                    if (skipped_cnt > 0) {
                        mag_mul_ui(tmag, max_pair_tail + q, skipped_cnt);
                        mag_add(neg_err, neg_err, tmag);
                    }

                    acb_mul(G_out + aq, acc_q, inv_mz + aq, prec);
                    if (!mag_is_zero(neg_err)) {
                        mag_add(arb_radref(acb_realref(G_out + aq)), arb_radref(acb_realref(G_out + aq)), neg_err);
                        mag_add(arb_radref(acb_imagref(G_out + aq)), arb_radref(acb_imagref(G_out + aq)), neg_err);
                    }
                }
            }
        }

        #pragma omp critical(sparse_reduce)
        {
            if (loc_max_de > global_max_de) global_max_de = loc_max_de;
            global_visited += loc_visited;
            global_surviving += loc_surv;
        }

        mag_clear(neg_err); mag_clear(tmag);
        fmpz_clear(de); acb_clear(prod); acb_clear(acc_q); fmpq_clear(gap_chk);
    }

    _mag_vec_clear(max_pair_tail, N_pts);
    _mag_vec_clear(cs_gap_tail, N_pts);
    if (gap_lb) free(gap_lb);

    _mag_vec_clear(mag_g0, total);
    _mag_vec_clear(suf_mag_g0, total);
    _fmpz_vec_clear(e0, total);
    _acb_vec_clear(u0, total);
    _acb_vec_clear(inv_m0, total);
    if (is_shifted) {
        _mag_vec_clear(mag_gz, total);
        _mag_vec_clear(max_mag_gz, N_pts);
        _fmpz_vec_clear(ez, total);
        _acb_vec_clear(uz, total);
        _acb_vec_clear(inv_mz, total);
        free(dz_lb); free(dz_ub);
    }
    free(d0_lb); free(d0_ub); free(ord0); free(rank0);
    free(tau_re_lb); free(eps_cut_arr);

    if (metrics != NULL) {
        metrics->L_buckets = 0;
        metrics->L_pop = 0;
        metrics->P_work = prec;
        metrics->total_pairs = (int64_t)n_cosets * (int64_t)n_cosets * (int64_t)N_pts;
        metrics->visited_pairs = global_visited;
        metrics->surviving_pairs = global_surviving;
    }
    if (stats != NULL) {
        stats->ldexp_calls++;
        if (stats->ldexp_calls == 1 || global_max_de > stats->max_delta_exp)
            stats->max_delta_exp = global_max_de;
    }

    return gap_err ? -3 : 0;
}

int theta_doubling_tropical_sparse_batch(
    acb_ptr G_out,
    acb_srcptr g0_in,
    acb_srcptr gz_in,
    const fmpq *d0,
    const fmpq *dz,
    acb_srcptr tau_c,
    slong s,
    slong N_pts,
    slong prec,
    theta_doubling_stats_t *stats,
    theta_sub2s_metrics_t *metrics)
{
    return theta_doubling_tropical_sparse_batch_gap(
        G_out, g0_in, gz_in, d0, dz, NULL, tau_c, s, N_pts, prec, stats, metrics);
}

/* ============================================================================
 * Tier 0: Certified Parallelogram-Gap O(2^s) Doubling Collapse
 * ============================================================================ */

int theta_doubling_gap_collapse_batch(
    acb_ptr G_out,
    acb_srcptr g0_in,
    acb_srcptr gz_in,
    const fmpq_t gap,
    acb_srcptr tau_c,
    slong s,
    slong N_pts,
    slong prec,
    theta_doubling_stats_t *stats)
{
    if (gap == NULL || fmpq_sgn(gap) <= 0) return -4;

    const slong n_cosets = WORD(1) << s;
    const int is_shifted = (gz_in != NULL);
    const slong shift_bits = prec + s + 20;

    /* Certify strictly in Arb: (pi/2) * Re(tau_c[q]) * gap >= shift_bits * ln(2) for all q */
    arb_t pi_half_gap, rhs, lhs, tmp;
    arb_init(pi_half_gap); arb_init(rhs); arb_init(lhs); arb_init(tmp);

    arb_const_pi(pi_half_gap, 96);
    arb_mul_2exp_si(pi_half_gap, pi_half_gap, -1);
    arb_set_fmpq(tmp, gap, 96);
    arb_mul(pi_half_gap, pi_half_gap, tmp, 96);

    arb_const_log2(rhs, 96);
    arb_mul_si(rhs, rhs, shift_bits, 96);

    int ok = 1;
    for (slong q = 0; q < N_pts; q++) {
        if (!arb_is_positive(acb_realref(tau_c + q))) { ok = 0; break; }
        arb_mul(lhs, acb_realref(tau_c + q), pi_half_gap, 96);
        if (!arb_ge(lhs, rhs)) { ok = 0; break; }
    }
    arb_clear(pi_half_gap); arb_clear(rhs); arb_clear(lhs); arb_clear(tmp);
    if (!ok) return -4;

    /* Exact O(2^s * N_pts) evaluation + rigorous O(1) Cauchy-Schwarz mag_t tail ball */
    mag_ptr tail_err = (mag_ptr)malloc((size_t)N_pts * sizeof(mag_struct));
    for (slong q = 0; q < N_pts; q++) {
        mag_init(tail_err + q);
        mag_zero(tail_err + q);
    }

    mag_t m_c, m_sq, m_sum, m_maxz;
    mag_init(m_c); mag_init(m_sq); mag_init(m_sum); mag_init(m_maxz);

    for (slong q = 0; q < N_pts; q++) {
        mag_zero(m_sum);
        if (!is_shifted) {
            /* Cauchy-Schwarz: sum_{c not in {0,a}} |g0[a^c]| |g0[c]| <= sum_{c=1}^{2^s-1} |g0[c]|^2 */
            for (slong c = 1; c < n_cosets; c++) {
                acb_get_mag(m_c, g0_in + c * N_pts + q);
                mag_mul(m_sq, m_c, m_c);
                mag_add(m_sum, m_sum, m_sq);
            }
            mag_mul_2exp_si(tail_err + q, m_sum, -shift_bits);
        } else {
            /* Shifted: sum_{c != 0} |gz[a^c]| |g0[c]| <= (max_c |gz[c]|) * sum_{c=1}^{2^s-1} |g0[c]| */
            mag_zero(m_maxz);
            for (slong c = 0; c < n_cosets; c++) {
                acb_get_mag(m_c, gz_in + c * N_pts + q);
                mag_max(m_maxz, m_maxz, m_c);
                if (c >= 1) {
                    acb_get_mag(m_c, g0_in + c * N_pts + q);
                    mag_add(m_sum, m_sum, m_c);
                }
            }
            mag_mul(tail_err + q, m_maxz, m_sum);
            mag_mul_2exp_si(tail_err + q, tail_err + q, -shift_bits);
        }
    }
    mag_clear(m_c); mag_clear(m_sq); mag_clear(m_sum); mag_clear(m_maxz);

    if (!is_shifted) {
        for (slong q = 0; q < N_pts; q++) {
            acb_sqr(G_out + q, g0_in + q, prec);
            mag_add(arb_radref(acb_realref(G_out + q)), arb_radref(acb_realref(G_out + q)), tail_err + q);
            mag_add(arb_radref(acb_imagref(G_out + q)), arb_radref(acb_imagref(G_out + q)), tail_err + q);
        }
        #pragma omp parallel for schedule(static) if (!omp_in_parallel() && (n_cosets >= 1024 || (prec >= 4096 && n_cosets >= 8)))
        for (slong a = 1; a < n_cosets; a++) {
            for (slong q = 0; q < N_pts; q++) {
                slong aq = a * N_pts + q;
                acb_mul(G_out + aq, g0_in + q, g0_in + aq, prec);
                acb_mul_2exp_si(G_out + aq, G_out + aq, 1);
                mag_add(arb_radref(acb_realref(G_out + aq)), arb_radref(acb_realref(G_out + aq)), tail_err + q);
                mag_add(arb_radref(acb_imagref(G_out + aq)), arb_radref(acb_imagref(G_out + aq)), tail_err + q);
            }
        }
    } else {
        #pragma omp parallel for schedule(static) if (!omp_in_parallel() && (n_cosets >= 1024 || (prec >= 4096 && n_cosets >= 8)))
        for (slong a = 0; a < n_cosets; a++) {
            for (slong q = 0; q < N_pts; q++) {
                slong aq = a * N_pts + q;
                acb_mul(G_out + aq, gz_in + aq, g0_in + q, prec);
                mag_add(arb_radref(acb_realref(G_out + aq)), arb_radref(acb_realref(G_out + aq)), tail_err + q);
                mag_add(arb_radref(acb_imagref(G_out + aq)), arb_radref(acb_imagref(G_out + aq)), tail_err + q);
            }
        }
    }

    for (slong q = 0; q < N_pts; q++) mag_clear(tail_err + q);
    free(tail_err);

    if (stats != NULL) {
        stats->ldexp_calls++;
    }
    return 0;
}

/* ============================================================================
 * Automatic 4-Tier Sub-2^{2s} Dispatcher (Gap-Collapse + FWHT + Sparse)
 * ============================================================================ */

int theta_doubling_step_batch_gap(
    acb_ptr G_out,
    acb_srcptr g0_in,
    acb_srcptr gz_in,
    const fmpq *d0,
    const fmpq *dz,
    const fmpq_t d_max,
    const fmpq_t gap,
    const fmpq *gap_per_coset,
    acb_srcptr tau_c,
    slong s,
    slong N_pts,
    slong prec,
    slong L_bits,
    slong B_bits,
    int allow_fwht,
    theta_doubling_stats_t *stats)
{
    /* Tier 0: Certified Global Parallelogram-Gap O(2^s) Collapse (zero-exp, O(2^s) time & RAM!) */
    if (gap != NULL && fmpq_sgn(gap) > 0) {
        if (theta_doubling_gap_collapse_batch(
                G_out, g0_in, gz_in, gap, tau_c, s, N_pts, prec, stats) == 0) {
            return 0;
        }
    }

    /* When per-coset gaps are available at s >= 5, try FWHT tiers only when eligible,
     * otherwise dispatch to Per-Coset Parallelogram-Gap + Tropical-Sparse doubling! */
    if (gap_per_coset != NULL && s >= 5) {
        if (allow_fwht && d_max != NULL) {
            arb_t max_re; arb_init(max_re);
            arb_set(max_re, acb_realref(tau_c + 0));
            for (slong q = 1; q < N_pts; q++)
                arb_max(max_re, max_re, acb_realref(tau_c + q), 64);
            slong P_fwht = 0;
            int can_single_fwht = theta_doubling_should_use_fwht(
                &P_fwht, s, prec, max_re, d_max, L_bits, B_bits, 1);
            arb_clear(max_re);
            if (can_single_fwht) {
                return theta_doubling_step_batch(
                    G_out, g0_in, gz_in, d0, dz, d_max, tau_c, s, N_pts, prec, L_bits, B_bits, allow_fwht, stats);
            }
        }
        return theta_doubling_tropical_sparse_batch_gap(
            G_out, g0_in, gz_in, d0, dz, gap_per_coset, tau_c, s, N_pts, prec, stats, NULL);
    }

    return theta_doubling_step_batch(
        G_out, g0_in, gz_in, d0, dz, d_max, tau_c, s, N_pts, prec, L_bits, B_bits, allow_fwht, stats);
}

int theta_doubling_step_scalar_gap(
    acb_ptr G_out,
    acb_srcptr g0_in,
    acb_srcptr gz_in,
    const fmpq *d0,
    const fmpq *dz,
    const fmpq_t d_max,
    const fmpq_t gap,
    const fmpq *gap_per_coset,
    const acb_t tau_c_scalar,
    slong s,
    slong prec,
    slong L_bits,
    slong B_bits,
    int allow_fwht,
    theta_doubling_stats_t *stats)
{
    return theta_doubling_step_batch_gap(
        G_out, g0_in, gz_in, d0, dz, d_max, gap, gap_per_coset, tau_c_scalar,
        s, 1, prec, L_bits, B_bits, allow_fwht, stats);
}

int theta_doubling_step_batch(
    acb_ptr G_out,
    acb_srcptr g0_in,
    acb_srcptr gz_in,
    const fmpq *d0,
    const fmpq *dz,
    const fmpq_t d_max,
    acb_srcptr tau_c,
    slong s,
    slong N_pts,
    slong prec,
    slong L_bits,
    slong B_bits,
    int allow_fwht,
    theta_doubling_stats_t *stats)
{
    const slong n_cosets = WORD(1) << s;

    if (allow_fwht && d_max != NULL) {
        arb_t max_re;
        arb_init(max_re);
        arb_set(max_re, acb_realref(tau_c + 0));
        for (slong q = 1; q < N_pts; q++)
            arb_max(max_re, max_re, acb_realref(tau_c + q), 64);

        /* Compute max input ball radius once for both single-band & 3-band FWHT guards */
        const slong total = n_cosets * N_pts;
        mag_t mx_rad, r_re, r_im, lim_rad, test_rad;
        mag_init(mx_rad); mag_init(r_re); mag_init(r_im); mag_init(lim_rad); mag_init(test_rad);
        mag_zero(mx_rad);
        for (slong i = 0; i < total; i++) {
            mag_set(r_re, arb_radref(acb_realref(g0_in + i)));
            mag_set(r_im, arb_radref(acb_imagref(g0_in + i)));
            mag_max(r_re, r_re, r_im);
            mag_max(mx_rad, mx_rad, r_re);
            if (gz_in != NULL) {
                mag_set(r_re, arb_radref(acb_realref(gz_in + i)));
                mag_set(r_im, arb_radref(acb_imagref(gz_in + i)));
                mag_max(r_re, r_re, r_im);
                mag_max(mx_rad, mx_rad, r_re);
            }
        }
        mag_set_ui_2exp_si(lim_rad, 1, -(prec - 16));

        /* Tier 2a: Single-band global Exact FWHT (Theorem 4.1(4)) */
        slong P_fwht = 0;
        int use_fwht = theta_doubling_should_use_fwht(
            &P_fwht, s, prec, max_re, d_max, L_bits, B_bits, 1);
        if (use_fwht) {
            mag_mul_2exp_si(test_rad, mx_rad, P_fwht - prec);
            if (mag_cmp(test_rad, lim_rad) > 0)
                use_fwht = 0;
        }

        if (use_fwht) {
            arb_clear(max_re);
            mag_clear(mx_rad); mag_clear(r_re); mag_clear(r_im); mag_clear(lim_rad); mag_clear(test_rad);
            return theta_doubling_fwht_batch(
                G_out, g0_in, gz_in, d0, dz, tau_c, s, N_pts, P_fwht, prec, stats);
        }

        /* Tier 2b: 3-Band 2D-Bucketed Exact FWHT when s >= 6 and input balls are sharp */
        if (s >= 6) {
            slong P_pad = prec + s + 24;
            mag_mul_2exp_si(test_rad, mx_rad, 2 * P_pad + s);
            if (mag_cmp(test_rad, lim_rad) <= 0) {
                arb_t dm_a, pr_a, pi_ln2;
                arf_t ub_a;
                arb_init(dm_a); arb_init(pr_a); arb_init(pi_ln2); arf_init(ub_a);
                arb_const_pi(pi_ln2, 64);
                arb_const_log2(pr_a, 64);
                arb_div(pi_ln2, pi_ln2, pr_a, 64);
                arb_set_fmpq(dm_a, d_max, 64);
                arb_mul(pr_a, max_re, dm_a, 64);
                arb_mul(pr_a, pr_a, pi_ln2, 64);
                arb_get_ubound_arf(ub_a, pr_a, 64);
                double bits_span = arf_get_d(ub_a, ARF_RND_UP);
                arb_clear(dm_a); arb_clear(pr_a); arb_clear(pi_ln2); arf_clear(ub_a);

                if (isfinite(bits_span) && bits_span > 0.0) {
                    double L_est = ceil(bits_span / (double)P_pad) + 1.0;
                    double P_work_d = (double)(3 * prec + 3 * s + 80);
                    double bkt_cost = 2.0 * L_est * (double)s * mul_cost_bits(P_work_d);
                    double dense_cost = 0.25 * (double)n_cosets * mul_cost_bits((double)prec);
                    if (L_est <= 64.0 && bkt_cost < dense_cost) {
                        arb_clear(max_re);
                        mag_clear(mx_rad); mag_clear(r_re); mag_clear(r_im); mag_clear(lim_rad); mag_clear(test_rad);
                        if (theta_doubling_bucket_fwht_batch(
                                G_out, g0_in, gz_in, d0, dz, tau_c, s, N_pts, prec, stats, NULL) == 0) {
                            return 0;
                        }
                        goto fallback_sparse;
                    }
                }
            }
        }

        arb_clear(max_re);
        mag_clear(mx_rad); mag_clear(r_re); mag_clear(r_im); mag_clear(lim_rad); mag_clear(test_rad);
    }

fallback_sparse:
    /* Tier 3: Sorted-d_a Tropical-Slack Sparse Doubling (O(2^s) RAM, zero ball amplification) */
    if (s >= 5) {
        return theta_doubling_tropical_sparse_batch(
            G_out, g0_in, gz_in, d0, dz, tau_c, s, N_pts, prec, stats, NULL);
    }

    return theta_doubling_ldexp_batch(
        G_out, g0_in, gz_in, d0, dz, tau_c, s, N_pts, prec, stats);
}

int theta_doubling_step_scalar(
    acb_ptr G_out,
    acb_srcptr g0_in,
    acb_srcptr gz_in,
    const fmpq *d0,
    const fmpq *dz,
    const fmpq_t d_max,
    const acb_t tau_c_scalar,
    slong s,
    slong prec,
    slong L_bits,
    slong B_bits,
    int allow_fwht,
    theta_doubling_stats_t *stats)
{
    return theta_doubling_step_batch(
        G_out, g0_in, gz_in, d0, dz, d_max, tau_c_scalar,
        s, 1, prec, L_bits, B_bits, allow_fwht, stats);
}

/* ============================================================================
 * Stage-2 O(2^s * B) Top-Down arb_sqrt Exponential Stepper & Cached-Exp Doubling
 *
 * Eliminates redundant per-level arb_const_pi, arb_const_log2, and arb_exp calls
 * across Stage-2 backward doubling j = J_hi - 1 .. 0 (real tau_c = 2^{j+1}),
 * while preserving exact fmpz/fmpq subadditivity checks, outward-rounded Arb rigor,
 * pair-parallel low-RAM streaming accumulation, cached-exp FWHT, and tropical-sparse
 * doubling for both unshifted and shifted evaluations.
 * ============================================================================ */

static void normalize_arb_2exp_internal(fmpz_t e_io, arb_t m_io)
{
    arf_struct *mid = arb_midref(m_io);
    if (arf_sgn(mid) > 0 && arf_is_finite(mid)) {
        fmpz_t me, mm, sh;
        fmpz_init(me); fmpz_init(mm); fmpz_init(sh);
        arf_get_fmpz_2exp(mm, me, mid);
        slong mb = (slong)fmpz_bits(mm);
        fmpz_add_si(sh, me, mb - 1);
        if (!fmpz_is_zero(sh)) {
            fmpz_neg(sh, sh);
            arb_mul_2exp_fmpz(m_io, m_io, sh);
            fmpz_sub(e_io, e_io, sh);
        }
        fmpz_clear(me); fmpz_clear(mm); fmpz_clear(sh);
    }
}

void theta_exp_stepper_init(
    fmpz *e_cur,
    arb_ptr m_cur,
    const fmpq *d,
    slong n_cosets,
    slong k_init,
    slong exp_prec,
    slong init_prec)
{
    if (init_prec < exp_prec) init_prec = exp_prec;

    arb_t pi_val, ln2_val, pi_over_ln2, tau_re;
    arb_init(pi_val); arb_init(ln2_val); arb_init(pi_over_ln2); arb_init(tau_re);
    arb_const_pi(pi_val, init_prec);
    arb_const_log2(ln2_val, init_prec);
    arb_div(pi_over_ln2, pi_val, ln2_val, init_prec);
    arb_one(tau_re);
    arb_mul_2exp_si(tau_re, tau_re, k_init);

    #pragma omp parallel for schedule(static) num_threads(dbl_clamp_threads(n_cosets)) if (!omp_in_parallel() && (n_cosets >= 512 || (init_prec >= 4096 && n_cosets >= 4)))
    for (slong c = 0; c < n_cosets; c++) {
        if (fmpq_is_zero(d + c)) {
            fmpz_zero(e_cur + c);
            arb_one(m_cur + c);
            continue;
        }
        arb_t d_arb, x_log2, r_re, e_ln2;
        arb_init(d_arb); arb_init(x_log2); arb_init(r_re); arb_init(e_ln2);

        arb_set_fmpq(d_arb, d + c, init_prec);
        arb_mul(d_arb, d_arb, tau_re, init_prec);
        arb_mul(x_log2, d_arb, pi_over_ln2, init_prec);
        arb_neg(x_log2, x_log2);
        arf_get_fmpz(e_cur + c, arb_midref(x_log2), ARF_RND_FLOOR);

        arb_mul(r_re, d_arb, pi_val, init_prec);
        arb_neg(r_re, r_re);
        arb_mul_fmpz(e_ln2, ln2_val, e_cur + c, init_prec);
        arb_sub(r_re, r_re, e_ln2, init_prec);
        arb_exp(m_cur + c, r_re, init_prec);
        normalize_arb_2exp_internal(e_cur + c, m_cur + c);
        if (init_prec > exp_prec) {
            arb_set_round(m_cur + c, m_cur + c, exp_prec);
            normalize_arb_2exp_internal(e_cur + c, m_cur + c);
        }

        arb_clear(d_arb); arb_clear(x_log2); arb_clear(r_re); arb_clear(e_ln2);
    }

    arb_clear(pi_val); arb_clear(ln2_val); arb_clear(pi_over_ln2); arb_clear(tau_re);
}

void theta_exp_stepper_step_down(
    fmpz *e_cur,
    arb_ptr m_cur,
    slong n_cosets,
    slong exp_prec)
{
    #pragma omp parallel for schedule(static) num_threads(dbl_clamp_threads(n_cosets)) if (!omp_in_parallel() && (n_cosets >= 256 || (exp_prec >= 512 && n_cosets >= 4)))
    for (slong c = 0; c < n_cosets; c++) {
        if (fmpz_is_zero(e_cur + c) && arb_is_one(m_cur + c)) continue;
        if (fmpz_is_odd(e_cur + c)) {
            fmpz_sub_ui(e_cur + c, e_cur + c, 1);
            arb_mul_2exp_si(m_cur + c, m_cur + c, 1);
        }
        fmpz_fdiv_q_2exp(e_cur + c, e_cur + c, 1);
        arb_sqrt(m_cur + c, m_cur + c, exp_prec);
        normalize_arb_2exp_internal(e_cur + c, m_cur + c);
    }
}

/* Cached-exp real-scale FWHT (ZERO arb_const_pi / arb_exp calls, real arb_inv). */
static int doubling_fwht_scalar_cached_real(
    acb_ptr G_out,
    acb_srcptr g0_in,
    acb_srcptr gz_in,
    const fmpz *e0_lv,
    arb_srcptr m0_lv,
    const fmpz *ez_lv,
    arb_srcptr mz_lv,
    slong s,
    slong P_fwht,
    slong prec_out,
    theta_doubling_stats_t *stats)
{
    const slong n_cosets = WORD(1) << s;
    const int is_shifted = (gz_in != NULL);
    acb_ptr f0 = _acb_vec_init(n_cosets);
    acb_ptr fz = is_shifted ? _acb_vec_init(n_cosets) : NULL;
    arb_ptr inv_m = _arb_vec_init(n_cosets);

    #pragma omp parallel for schedule(static) num_threads(dbl_clamp_threads(n_cosets)) if (!omp_in_parallel() && (n_cosets >= 256 || (P_fwht >= 512 && n_cosets >= 4)))
    for (slong c = 0; c < n_cosets; c++) {
        arb_t mc; arb_init(mc);
        arb_set_round(mc, m0_lv + c, P_fwht);
        acb_mul_arb(f0 + c, g0_in + c, mc, P_fwht);
        acb_mul_2exp_fmpz(f0 + c, f0 + c, e0_lv + c);
        if (!is_shifted) {
            arb_inv(inv_m + c, mc, P_fwht);
        } else {
            arb_set_round(mc, mz_lv + c, P_fwht);
            acb_mul_arb(fz + c, gz_in + c, mc, P_fwht);
            acb_mul_2exp_fmpz(fz + c, fz + c, ez_lv + c);
            arb_inv(inv_m + c, mc, P_fwht);
        }
        arb_clear(mc);
    }

    fwht_inplace_acb(f0, n_cosets, P_fwht);
    if (is_shifted) {
        fwht_inplace_acb(fz, n_cosets, P_fwht);
        #pragma omp parallel for schedule(static) num_threads(dbl_clamp_threads(n_cosets)) if (!omp_in_parallel() && (n_cosets >= 256 || (P_fwht >= 512 && n_cosets >= 4)))
        for (slong i = 0; i < n_cosets; i++)
            acb_mul(fz + i, fz + i, f0 + i, P_fwht);
        fwht_inplace_acb(fz, n_cosets, P_fwht);
    } else {
        #pragma omp parallel for schedule(static) num_threads(dbl_clamp_threads(n_cosets)) if (!omp_in_parallel() && (n_cosets >= 256 || (P_fwht >= 512 && n_cosets >= 4)))
        for (slong i = 0; i < n_cosets; i++)
            acb_sqr(f0 + i, f0 + i, P_fwht);
        fwht_inplace_acb(f0, n_cosets, P_fwht);
    }

    acb_ptr conv = is_shifted ? fz : f0;
    const fmpz *e_out = is_shifted ? ez_lv : e0_lv;
    #pragma omp parallel for schedule(static) num_threads(dbl_clamp_threads(n_cosets)) if (!omp_in_parallel() && (n_cosets >= 256 || (P_fwht >= 512 && n_cosets >= 4)))
    for (slong a = 0; a < n_cosets; a++) {
        fmpz_t neg_e; fmpz_init(neg_e);
        fmpz_neg(neg_e, e_out + a);
        acb_mul_2exp_si(conv + a, conv + a, -s);
        acb_mul_arb(conv + a, conv + a, inv_m + a, P_fwht);
        acb_mul_2exp_fmpz(conv + a, conv + a, neg_e);
        acb_set_round(G_out + a, conv + a, prec_out);
        fmpz_clear(neg_e);
    }

    _arb_vec_clear(inv_m, n_cosets);
    _acb_vec_clear(f0, n_cosets);
    if (is_shifted) _acb_vec_clear(fz, n_cosets);
    if (stats != NULL) stats->fwht_calls++;
    return 0;
}

/* Cached-exp real-scale zero-exp ldexp doubling (ZERO arb_const_pi / arb_exp calls,
 * real arb_inv, and pair-parallel low-RAM streaming when n_cosets < 2 * max_threads). */
static int doubling_ldexp_scalar_cached_real(
    acb_ptr G_out,
    acb_srcptr g0_in,
    acb_srcptr gz_in,
    const fmpq *d0,
    const fmpq *dz,
    const fmpz *e0_lv,
    arb_srcptr m0_lv,
    const fmpz *ez_lv,
    arb_srcptr mz_lv,
    slong s,
    slong prec,
    theta_doubling_stats_t *stats)
{
    const slong n_cosets = WORD(1) << s;
    const int is_shifted = (gz_in != NULL);
    if (is_shifted && (dz == NULL || ez_lv == NULL || mz_lv == NULL)) return -1;

    acb_ptr u0 = _acb_vec_init(n_cosets);
    arb_ptr inv_m_out = _arb_vec_init(n_cosets);
    mag_ptr mag_u0 = (mag_ptr)malloc((size_t)n_cosets * sizeof(mag_struct));
    for (slong i = 0; i < n_cosets; i++) mag_init(mag_u0 + i);

    acb_ptr uz = is_shifted ? _acb_vec_init(n_cosets) : NULL;
    mag_ptr mag_uz = is_shifted ? (mag_ptr)malloc((size_t)n_cosets * sizeof(mag_struct)) : NULL;
    if (mag_uz) for (slong i = 0; i < n_cosets; i++) mag_init(mag_uz + i);

    #pragma omp parallel for schedule(static) num_threads(dbl_clamp_threads(n_cosets)) if (!omp_in_parallel() && (n_cosets >= 256 || (prec >= 512 && n_cosets >= 4)))
    for (slong c = 0; c < n_cosets; c++) {
        arb_t mc; arb_init(mc);
        arb_set_round(mc, m0_lv + c, prec);
        acb_mul_arb(u0 + c, g0_in + c, mc, prec);
        acb_get_mag(mag_u0 + c, u0 + c);
        if (!is_shifted) {
            arb_inv(inv_m_out + c, mc, prec);
        } else {
            arb_set_round(mc, mz_lv + c, prec);
            acb_mul_arb(uz + c, gz_in + c, mc, prec);
            acb_get_mag(mag_uz + c, uz + c);
            arb_inv(inv_m_out + c, mc, prec);
        }
        arb_clear(mc);
    }

    int gap_err = 0;
    slong global_max_de = -1000000000L;
    const slong skip_de_thresh = -(prec + 16);

    int use_pair_par = 0;
#ifdef _OPENMP
    if (!omp_in_parallel() && prec >= 4096) {
        int max_t = omp_get_max_threads();
        if (max_t > 1 && n_cosets < 2 * max_t)
            use_pair_par = 1;
    }
#endif

    if (use_pair_par) {
        typedef struct {
            slong a;
            slong c;
            slong ca;
            int active;
            int is_diag;
        } cached_pair_t;

        const slong max_pairs = is_shifted ? (n_cosets * n_cosets) : (n_cosets * (n_cosets + 1) / 2);
        cached_pair_t *pairs = (cached_pair_t *)malloc((size_t)max_pairs * sizeof(cached_pair_t));
        fmpz *pair_de = _fmpz_vec_init(max_pairs);
        fmpq_t gap_chk; fmpq_init(gap_chk);
        slong n_pairs = 0;

        slong n_active = 0;
        for (slong a = 0; a < n_cosets; a++) {
            acb_zero(G_out + a);
            const fmpz *ea = (is_shifted ? ez_lv : e0_lv) + a;
            for (slong c = 0; c < n_cosets; c++) {
                slong ca = c ^ a;
                if (!is_shifted && c > ca) continue;
                fmpz_add(pair_de + n_pairs, (is_shifted ? ez_lv : e0_lv) + ca, e0_lv + c);
                fmpz_sub(pair_de + n_pairs, pair_de + n_pairs, ea);
                if (fmpz_sgn(pair_de + n_pairs) > 0) {
                    fmpq_add(gap_chk, (is_shifted ? dz : d0) + ca, d0 + c);
                    fmpq_sub(gap_chk, gap_chk, (is_shifted ? dz : d0) + a);
                    if (fmpq_sgn(gap_chk) < 0) gap_err = 1;
                }
                if (fmpz_fits_si(pair_de + n_pairs)) {
                    slong de_si = fmpz_get_si(pair_de + n_pairs);
                    if (de_si > global_max_de) global_max_de = de_si;
                }
                pairs[n_pairs].a = a;
                pairs[n_pairs].c = c;
                pairs[n_pairs].ca = ca;
                pairs[n_pairs].is_diag = (!is_shifted && c == ca);
                pairs[n_pairs].active = (fmpz_cmp_si(pair_de + n_pairs, skip_de_thresh) >= 0);
                if (pairs[n_pairs].active) n_active++;
                n_pairs++;
            }
        }
        fmpq_clear(gap_chk);

#ifdef _OPENMP
        omp_lock_t *locks = (omp_lock_t *)malloc((size_t)n_cosets * sizeof(omp_lock_t));
        for (slong a = 0; a < n_cosets; a++) omp_init_lock(&locks[a]);
#endif

        slong pair_work = (prec < 262144 && n_active > n_cosets) ? n_cosets : n_active;
        #pragma omp parallel num_threads(dbl_clamp_threads(pair_work))
        {
            acb_t prod; acb_init(prod);
            mag_t tmag; mag_init(tmag);

            #pragma omp for schedule(dynamic, 1)
            for (slong p = 0; p < n_pairs; p++) {
                slong a = pairs[p].a;
                slong c = pairs[p].c;
                slong ca = pairs[p].ca;
                if (!pairs[p].active) {
                    mag_mul(tmag, (is_shifted ? mag_uz : mag_u0) + ca, mag_u0 + c);
                    if (!is_shifted && !pairs[p].is_diag) mag_mul_2exp_si(tmag, tmag, 1);
                    mag_mul_2exp_fmpz(tmag, tmag, pair_de + p);
#ifdef _OPENMP
                    omp_set_lock(&locks[a]);
#endif
                    mag_add(arb_radref(acb_realref(G_out + a)), arb_radref(acb_realref(G_out + a)), tmag);
                    mag_add(arb_radref(acb_imagref(G_out + a)), arb_radref(acb_imagref(G_out + a)), tmag);
#ifdef _OPENMP
                    omp_unset_lock(&locks[a]);
#endif
                    continue;
                }
                if (pairs[p].is_diag) {
                    acb_sqr(prod, u0 + c, prec);
                } else {
                    acb_mul(prod, (is_shifted ? uz : u0) + ca, u0 + c, prec);
                    if (!is_shifted) acb_mul_2exp_si(prod, prod, 1);
                }
                acb_mul_2exp_fmpz(prod, prod, pair_de + p);
#ifdef _OPENMP
                omp_set_lock(&locks[a]);
#endif
                acb_add(G_out + a, G_out + a, prod, prec);
#ifdef _OPENMP
                omp_unset_lock(&locks[a]);
#endif
            }

            mag_clear(tmag);
            acb_clear(prod);
        }

#ifdef _OPENMP
        for (slong a = 0; a < n_cosets; a++) omp_destroy_lock(&locks[a]);
        free(locks);
#endif

        #pragma omp parallel for schedule(static) num_threads(dbl_clamp_threads(n_cosets))
        for (slong a = 0; a < n_cosets; a++) {
            acb_mul_arb(G_out + a, G_out + a, inv_m_out + a, prec);
        }

        _fmpz_vec_clear(pair_de, max_pairs);
        free(pairs);
    } else {
        #pragma omp parallel if (!omp_in_parallel() && (n_cosets >= 1024 || (prec >= 4096 && n_cosets >= 8)))
        {
            fmpz_t de; fmpz_init(de);
            acb_t prod, acc; acb_init(prod); acb_init(acc);
            fmpq_t gap_chk; fmpq_init(gap_chk);
            mag_t neg_err, tmag; mag_init(neg_err); mag_init(tmag);
            slong loc_max_de = -1000000000L;

            #pragma omp for schedule(static)
            for (slong a = 0; a < n_cosets; a++) {
                acb_zero(acc);
                mag_zero(neg_err);
                const fmpz *ea = (is_shifted ? ez_lv : e0_lv) + a;
                for (slong c = 0; c < n_cosets; c++) {
                    slong ca = c ^ a;
                    if (!is_shifted && c > ca) continue;
                    fmpz_add(de, (is_shifted ? ez_lv : e0_lv) + ca, e0_lv + c);
                    fmpz_sub(de, de, ea);
                    if (fmpz_sgn(de) > 0) {
                        fmpq_add(gap_chk, (is_shifted ? dz : d0) + ca, d0 + c);
                        fmpq_sub(gap_chk, gap_chk, (is_shifted ? dz : d0) + a);
                        if (fmpq_sgn(gap_chk) < 0) {
                            #pragma omp atomic write
                            gap_err = 1;
                        }
                    }
                    if (fmpz_fits_si(de)) {
                        slong de_si = fmpz_get_si(de);
                        if (de_si > loc_max_de) loc_max_de = de_si;
                    }
                    if (fmpz_cmp_si(de, skip_de_thresh) < 0) {
                        mag_mul(tmag, (is_shifted ? mag_uz : mag_u0) + ca, mag_u0 + c);
                        if (!is_shifted && c != ca) mag_mul_2exp_si(tmag, tmag, 1);
                        mag_mul_2exp_fmpz(tmag, tmag, de);
                        mag_add(neg_err, neg_err, tmag);
                        continue;
                    }
                    if (!is_shifted && c == ca) {
                        acb_sqr(prod, u0 + c, prec);
                    } else {
                        acb_mul(prod, (is_shifted ? uz : u0) + ca, u0 + c, prec);
                        if (!is_shifted) acb_mul_2exp_si(prod, prod, 1);
                    }
                    acb_mul_2exp_fmpz(prod, prod, de);
                    acb_add(acc, acc, prod, prec);
                }
                if (!mag_is_zero(neg_err)) {
                    mag_add(arb_radref(acb_realref(acc)), arb_radref(acb_realref(acc)), neg_err);
                    mag_add(arb_radref(acb_imagref(acc)), arb_radref(acb_imagref(acc)), neg_err);
                }
                acb_mul_arb(G_out + a, acc, inv_m_out + a, prec);
            }

            #pragma omp critical(cached_ldexp_reduce)
            {
                if (loc_max_de > global_max_de) global_max_de = loc_max_de;
            }
            mag_clear(neg_err); mag_clear(tmag);
            fmpz_clear(de); acb_clear(prod); acb_clear(acc); fmpq_clear(gap_chk);
        }
    }

    for (slong i = 0; i < n_cosets; i++) mag_clear(mag_u0 + i);
    free(mag_u0);
    _acb_vec_clear(u0, n_cosets);
    _arb_vec_clear(inv_m_out, n_cosets);
    if (is_shifted) {
        for (slong i = 0; i < n_cosets; i++) mag_clear(mag_uz + i);
        free(mag_uz);
        _acb_vec_clear(uz, n_cosets);
    }

    if (stats != NULL) {
        stats->ldexp_calls++;
        if (stats->ldexp_calls == 1 || global_max_de > stats->max_delta_exp)
            stats->max_delta_exp = global_max_de;
    }
    return gap_err ? -3 : 0;
}

/* Cached-exp real-scale Tropical-Slack Sparse doubling for s >= 5 (ZERO arb_exp / arb_const_pi). */
static int doubling_tropical_sparse_scalar_cached_real(
    acb_ptr G_out,
    acb_srcptr g0_in,
    acb_srcptr gz_in,
    const fmpq *d0,
    const fmpq *dz,
    const fmpq *gap_per_coset,
    const fmpz *e0_lv,
    arb_srcptr m0_lv,
    const fmpz *ez_lv,
    arb_srcptr mz_lv,
    const acb_t tau_c,
    slong s,
    slong prec,
    theta_doubling_stats_t *stats)
{
    const slong n_cosets = WORD(1) << s;
    const int is_shifted = (gz_in != NULL);
    if (is_shifted && (dz == NULL || ez_lv == NULL || mz_lv == NULL)) return -1;

    double *d0_lb = (double *)malloc((size_t)n_cosets * sizeof(double));
    double *d0_ub = (double *)malloc((size_t)n_cosets * sizeof(double));
    double *dz_lb = is_shifted ? (double *)malloc((size_t)n_cosets * sizeof(double)) : NULL;
    double *dz_ub = is_shifted ? (double *)malloc((size_t)n_cosets * sizeof(double)) : NULL;
    double *gap_lb = (gap_per_coset != NULL) ? (double *)malloc((size_t)n_cosets * sizeof(double)) : NULL;
    d_sort_key_t *keys = (d_sort_key_t *)malloc((size_t)n_cosets * sizeof(d_sort_key_t));

    arb_t da_tmp; arf_t lb_a, ub_a;
    arb_init(da_tmp); arf_init(lb_a); arf_init(ub_a);
    double d_max_ub = 0.0;
    for (slong c = 0; c < n_cosets; c++) {
        arb_set_fmpq(da_tmp, d0 + c, 64);
        arb_get_lbound_arf(lb_a, da_tmp, 64);
        arb_get_ubound_arf(ub_a, da_tmp, 64);
        d0_lb[c] = arf_get_d(lb_a, ARF_RND_DOWN);
        d0_ub[c] = arf_get_d(ub_a, ARF_RND_UP);
        if (d0_ub[c] > d_max_ub) d_max_ub = d0_ub[c];
        keys[c].d_approx = d0_lb[c];
        keys[c].idx = c;
        if (is_shifted) {
            arb_set_fmpq(da_tmp, dz + c, 64);
            arb_get_lbound_arf(lb_a, da_tmp, 64);
            arb_get_ubound_arf(ub_a, da_tmp, 64);
            dz_lb[c] = arf_get_d(lb_a, ARF_RND_DOWN);
            dz_ub[c] = arf_get_d(ub_a, ARF_RND_UP);
            if (dz_ub[c] > d_max_ub) d_max_ub = dz_ub[c];
        }
        if (gap_lb != NULL) {
            arb_set_fmpq(da_tmp, gap_per_coset + c, 64);
            arb_get_lbound_arf(lb_a, da_tmp, 64);
            gap_lb[c] = arf_get_d(lb_a, ARF_RND_DOWN);
        }
    }
    arb_get_lbound_arf(lb_a, acb_realref(tau_c), 64);
    double tau_re_lb = arf_get_d(lb_a, ARF_RND_DOWN);
    arb_clear(da_tmp); arf_clear(lb_a); arf_clear(ub_a);

    if (!(d_max_ub > 0.0 && d_max_ub < 1e12 && isfinite(d_max_ub) && tau_re_lb > 0.0 && isfinite(tau_re_lb))) {
        free(d0_lb); free(d0_ub); free(keys);
        if (dz_lb) free(dz_lb);
        if (dz_ub) free(dz_ub);
        if (gap_lb) free(gap_lb);
        return doubling_ldexp_scalar_cached_real(
            G_out, g0_in, gz_in, d0, dz, e0_lv, m0_lv, ez_lv, mz_lv, s, prec, stats);
    }

    qsort(keys, (size_t)n_cosets, sizeof(d_sort_key_t), cmp_d_sort_key);
    slong *ord0 = (slong *)malloc((size_t)n_cosets * sizeof(slong));
    slong *rank0 = (slong *)malloc((size_t)n_cosets * sizeof(slong));
    for (slong i = 0; i < n_cosets; i++) {
        ord0[i] = keys[i].idx;
        rank0[keys[i].idx] = i;
    }
    free(keys);

    acb_ptr u0 = _acb_vec_init(n_cosets);
    arb_ptr inv_m_out = _arb_vec_init(n_cosets);
    mag_ptr mag_g0 = _mag_vec_init(n_cosets);
    acb_ptr uz = is_shifted ? _acb_vec_init(n_cosets) : NULL;
    mag_ptr mag_gz = is_shifted ? _mag_vec_init(n_cosets) : NULL;

    #pragma omp parallel for schedule(static) if (!omp_in_parallel() && (n_cosets >= 256 || (prec >= 512 && n_cosets >= 8)))
    for (slong c = 0; c < n_cosets; c++) {
        arb_t mc; arb_init(mc);
        arb_set_round(mc, m0_lv + c, prec);
        acb_mul_arb(u0 + c, g0_in + c, mc, prec);
        acb_get_mag(mag_g0 + c, g0_in + c);
        if (!is_shifted) {
            arb_inv(inv_m_out + c, mc, prec);
        } else {
            arb_set_round(mc, mz_lv + c, prec);
            acb_mul_arb(uz + c, gz_in + c, mc, prec);
            acb_get_mag(mag_gz + c, gz_in + c);
            arb_inv(inv_m_out + c, mc, prec);
        }
        arb_clear(mc);
    }

    const slong shift_bits = prec + s + 20;
    mag_ptr suf_mag_g0 = _mag_vec_init(n_cosets);
    mag_t max_mag_gz, max_pair_tail, cs_gap_tail, mg0_max, m_sq, m_cs_sum;
    mag_init(max_mag_gz); mag_init(max_pair_tail); mag_init(cs_gap_tail);
    mag_init(mg0_max); mag_init(m_sq); mag_init(m_cs_sum);
    mag_zero(max_mag_gz); mag_zero(mg0_max); mag_zero(m_cs_sum);

    mag_set(suf_mag_g0 + (n_cosets - 1), mag_g0 + ord0[n_cosets - 1]);
    mag_max(mg0_max, mg0_max, mag_g0 + ord0[n_cosets - 1]);
    for (slong i = n_cosets - 2; i >= 0; i--) {
        const mag_struct *cur_m = mag_g0 + ord0[i];
        mag_add(suf_mag_g0 + i, suf_mag_g0 + (i + 1), cur_m);
        mag_max(mg0_max, mg0_max, cur_m);
    }
    if (is_shifted) {
        for (slong c = 0; c < n_cosets; c++) {
            mag_max(max_mag_gz, max_mag_gz, mag_gz + c);
            if (c >= 1) mag_add(m_cs_sum, m_cs_sum, mag_g0 + c);
        }
        mag_mul(max_pair_tail, mg0_max, max_mag_gz);
        mag_mul(cs_gap_tail, max_mag_gz, m_cs_sum);
    } else {
        for (slong c = 1; c < n_cosets; c++) {
            mag_mul(m_sq, mag_g0 + c, mag_g0 + c);
            mag_add(m_cs_sum, m_cs_sum, m_sq);
        }
        mag_mul(max_pair_tail, mg0_max, mg0_max);
        mag_set(cs_gap_tail, m_cs_sum);
    }
    mag_mul_2exp_si(max_pair_tail, max_pair_tail, -shift_bits);
    mag_mul_2exp_si(cs_gap_tail, cs_gap_tail, -shift_bits);
    mag_clear(mg0_max); mag_clear(m_sq); mag_clear(m_cs_sum);

    double eps_q = 0.0;
    {
        /* Pure-Arb certified sparse cutoff eps_q (same strict rounding-cushion verification) */
        arb_t pi_c, ln2_c, req_c, denom_c, eps_a, cush_a, eff_a, lhs_c, rhs_c;
        arf_t ub_e;
        arb_init(pi_c); arb_init(ln2_c); arb_init(req_c); arb_init(denom_c);
        arb_init(eps_a); arb_init(cush_a); arb_init(eff_a); arb_init(lhs_c); arb_init(rhs_c);
        arf_init(ub_e);
        arb_const_pi(pi_c, 96);
        arb_const_log2(ln2_c, 96);
        arb_mul_si(rhs_c, ln2_c, shift_bits, 96);
        arb_mul_si(req_c, ln2_c, shift_bits + 2, 96);
        arb_mul(denom_c, pi_c, acb_realref(tau_c), 96);
        arb_div(eps_a, req_c, denom_c, 96);
        arb_set_d(cush_a, 3.0 * d_max_ub);
        arb_add(cush_a, cush_a, eps_a, 96);
        arb_mul_2exp_si(cush_a, cush_a, -44);
        arb_add(eps_a, eps_a, cush_a, 96);
        arb_get_ubound_arf(ub_e, eps_a, 96);
        eps_q = arf_get_d(ub_e, ARF_RND_UP);
        int eq_ok = (isfinite(eps_q) && eps_q > 0.0);
        if (eq_ok) {
            arb_set_d(eps_a, eps_q);
            arb_set_d(cush_a, 3.0 * d_max_ub + eps_q);
            arb_mul_2exp_si(cush_a, cush_a, -45);
            arb_sub(eff_a, eps_a, cush_a, 96);
            arb_mul(lhs_c, denom_c, eff_a, 96);
            if (!arb_gt(lhs_c, rhs_c)) eq_ok = 0;
        }
        arf_clear(ub_e);
        arb_clear(pi_c); arb_clear(ln2_c); arb_clear(req_c); arb_clear(denom_c);
        arb_clear(eps_a); arb_clear(cush_a); arb_clear(eff_a); arb_clear(lhs_c); arb_clear(rhs_c);
        if (!eq_ok) {
            free(d0_lb); free(d0_ub);
            if (dz_lb) free(dz_lb);
            if (dz_ub) free(dz_ub);
            if (gap_lb) free(gap_lb);
            free(ord0); free(rank0);
            _mag_vec_clear(mag_g0, n_cosets); if (mag_gz) _mag_vec_clear(mag_gz, n_cosets);
            _mag_vec_clear(suf_mag_g0, n_cosets);
            mag_clear(max_mag_gz); mag_clear(max_pair_tail); mag_clear(cs_gap_tail);
            _acb_vec_clear(u0, n_cosets); if (uz) _acb_vec_clear(uz, n_cosets);
            _arb_vec_clear(inv_m_out, n_cosets);
            return -4;
        }
    }

    int gap_err = 0;
    slong global_max_de = -1000000000L;

    #pragma omp parallel if (!omp_in_parallel() && (n_cosets >= 512 || (prec >= 4096 && n_cosets >= 8)))
    {
        fmpz_t de; fmpz_init(de);
        acb_t prod, acc; acb_init(prod); acb_init(acc);
        fmpq_t gap_chk; fmpq_init(gap_chk);
        mag_t neg_err, tmag; mag_init(neg_err); mag_init(tmag);
        slong loc_max_de = -1000000000L;

        #pragma omp for schedule(dynamic, 4)
        for (slong a = 0; a < n_cosets; a++) {
            const double half_gap_a = (gap_lb != NULL) ? (0.5 * gap_lb[a]) : 0.0;
            if (half_gap_a > eps_q) {
                if (!is_shifted) {
                    if (a == 0) acb_sqr(G_out + 0, g0_in + 0, prec);
                    else {
                        acb_mul(G_out + a, g0_in + 0, g0_in + a, prec);
                        acb_mul_2exp_si(G_out + a, G_out + a, 1);
                    }
                } else {
                    acb_mul(G_out + a, gz_in + a, g0_in + 0, prec);
                }
                mag_add(arb_radref(acb_realref(G_out + a)), arb_radref(acb_realref(G_out + a)), cs_gap_tail);
                mag_add(arb_radref(acb_imagref(G_out + a)), arb_radref(acb_imagref(G_out + a)), cs_gap_tail);
                continue;
            }

            acb_zero(acc);
            mag_zero(neg_err);
            const fmpz *ea = (is_shifted ? ez_lv : e0_lv) + a;
            ulong skipped_cnt = 0;

            if (!is_shifted) {
                double half_thresh = 0.5 * (d0_ub[a] + eps_q) * (1.0 + 1e-11);
                slong k_half = lower_bound_d0(d0_lb, ord0, n_cosets, half_thresh);
                if (k_half < n_cosets) {
                    mag_mul(tmag, suf_mag_g0 + k_half, suf_mag_g0 + k_half);
                    mag_mul_2exp_si(tmag, tmag, -shift_bits);
                    mag_add(neg_err, neg_err, tmag);
                }
                const double da_ub = d0_ub[a];
                for (slong i = 0; i < k_half; i++) {
                    slong c = ord0[i];
                    slong ca = c ^ a;
                    slong r_ca = rank0[ca];
                    if (r_ca < k_half && c > ca) continue;
                    if ((d0_lb[c] + d0_lb[ca]) - da_ub > eps_q) {
                        skipped_cnt += (c == ca) ? 1UL : 2UL;
                        continue;
                    }
                    fmpz_add(de, e0_lv + c, e0_lv + ca);
                    fmpz_sub(de, de, ea);
                    if (fmpz_sgn(de) > 0) {
                        fmpq_add(gap_chk, d0 + c, d0 + ca);
                        fmpq_sub(gap_chk, gap_chk, d0 + a);
                        if (fmpq_sgn(gap_chk) < 0) {
                            #pragma omp atomic write
                            gap_err = 1;
                        }
                    }
                    if (fmpz_fits_si(de)) {
                        slong de_si = fmpz_get_si(de);
                        if (de_si > loc_max_de) loc_max_de = de_si;
                    }
                    if (c == ca) acb_sqr(prod, u0 + c, prec);
                    else {
                        acb_mul(prod, u0 + c, u0 + ca, prec);
                        acb_mul_2exp_si(prod, prod, 1);
                    }
                    acb_mul_2exp_fmpz(prod, prod, de);
                    acb_add(acc, acc, prod, prec);
                }
                if (skipped_cnt > 0) {
                    mag_mul_ui(tmag, max_pair_tail, skipped_cnt);
                    mag_add(neg_err, neg_err, tmag);
                }
                acb_mul_arb(G_out + a, acc, inv_m_out + a, prec);
                if (!mag_is_zero(neg_err)) {
                    mag_add(arb_radref(acb_realref(G_out + a)), arb_radref(acb_realref(G_out + a)), neg_err);
                    mag_add(arb_radref(acb_imagref(G_out + a)), arb_radref(acb_imagref(G_out + a)), neg_err);
                }
            } else {
                double full_thresh = (dz_ub[a] + eps_q) * (1.0 + 1e-11);
                slong k_full = lower_bound_d0(d0_lb, ord0, n_cosets, full_thresh);
                if (k_full < n_cosets) {
                    mag_mul(tmag, suf_mag_g0 + k_full, max_mag_gz);
                    mag_mul_2exp_si(tmag, tmag, -shift_bits);
                    mag_add(neg_err, neg_err, tmag);
                }
                const double dza_ub = dz_ub[a];
                for (slong i = 0; i < k_full; i++) {
                    slong c = ord0[i];
                    slong ca = c ^ a;
                    if ((dz_lb[ca] + d0_lb[c]) - dza_ub > eps_q) {
                        skipped_cnt++;
                        continue;
                    }
                    fmpz_add(de, ez_lv + ca, e0_lv + c);
                    fmpz_sub(de, de, ea);
                    if (fmpz_sgn(de) > 0) {
                        fmpq_add(gap_chk, dz + ca, d0 + c);
                        fmpq_sub(gap_chk, gap_chk, dz + a);
                        if (fmpq_sgn(gap_chk) < 0) {
                            #pragma omp atomic write
                            gap_err = 1;
                        }
                    }
                    if (fmpz_fits_si(de)) {
                        slong de_si = fmpz_get_si(de);
                        if (de_si > loc_max_de) loc_max_de = de_si;
                    }
                    acb_mul(prod, uz + ca, u0 + c, prec);
                    acb_mul_2exp_fmpz(prod, prod, de);
                    acb_add(acc, acc, prod, prec);
                }
                if (skipped_cnt > 0) {
                    mag_mul_ui(tmag, max_pair_tail, skipped_cnt);
                    mag_add(neg_err, neg_err, tmag);
                }
                acb_mul_arb(G_out + a, acc, inv_m_out + a, prec);
                if (!mag_is_zero(neg_err)) {
                    mag_add(arb_radref(acb_realref(G_out + a)), arb_radref(acb_realref(G_out + a)), neg_err);
                    mag_add(arb_radref(acb_imagref(G_out + a)), arb_radref(acb_imagref(G_out + a)), neg_err);
                }
            }
        }

        #pragma omp critical(cached_sparse_reduce)
        {
            if (loc_max_de > global_max_de) global_max_de = loc_max_de;
        }
        mag_clear(neg_err); mag_clear(tmag);
        fmpz_clear(de); acb_clear(prod); acb_clear(acc); fmpq_clear(gap_chk);
    }

    mag_clear(max_mag_gz); mag_clear(max_pair_tail); mag_clear(cs_gap_tail);
    _mag_vec_clear(mag_g0, n_cosets);
    _mag_vec_clear(suf_mag_g0, n_cosets);
    _acb_vec_clear(u0, n_cosets);
    _arb_vec_clear(inv_m_out, n_cosets);
    if (is_shifted) {
        _mag_vec_clear(mag_gz, n_cosets);
        _acb_vec_clear(uz, n_cosets);
        free(dz_lb); free(dz_ub);
    }
    if (gap_lb) free(gap_lb);
    free(d0_lb); free(d0_ub); free(ord0); free(rank0);

    if (stats != NULL) {
        stats->ldexp_calls++;
        if (stats->ldexp_calls == 1 || global_max_de > stats->max_delta_exp)
            stats->max_delta_exp = global_max_de;
    }
    return gap_err ? -3 : 0;
}

int theta_doubling_step_scalar_cached_exp(
    acb_ptr G_out,
    acb_srcptr g0_in,
    acb_srcptr gz_in,
    const fmpq *d0,
    const fmpq *dz,
    const fmpq_t d_max,
    const fmpq_t gap,
    const fmpq *gap_per_coset,
    const fmpz *e0_lv,
    arb_srcptr m0_lv,
    const fmpz *ez_lv,
    arb_srcptr mz_lv,
    slong exp_prec,
    const acb_t tau_c_scalar,
    slong s,
    slong prec,
    slong L_bits,
    slong B_bits,
    int allow_fwht,
    theta_doubling_stats_t *stats)
{
    const slong n_cosets = WORD(1) << s;

    /* Tier 0: Certified Global Parallelogram-Gap O(2^s) Collapse */
    if (gap != NULL && fmpq_sgn(gap) > 0) {
        if (theta_doubling_gap_collapse_batch(
                G_out, g0_in, gz_in, gap, tau_c_scalar, s, 1, prec, stats) == 0) {
            return 0;
        }
    }

    /* Tier 2a: Cached-exp Exact FWHT (ZERO arb_exp when P_fwht + 16 <= exp_prec) */
    if (allow_fwht && d_max != NULL) {
        slong P_fwht = 0;
        if (theta_doubling_should_use_fwht(
                &P_fwht, s, prec, acb_realref(tau_c_scalar), d_max, L_bits, B_bits, 1)) {
            mag_t mx_rad, r_re, r_im, lim_rad, test_rad;
            mag_init(mx_rad); mag_init(r_re); mag_init(r_im); mag_init(lim_rad); mag_init(test_rad);
            mag_zero(mx_rad);
            for (slong i = 0; i < n_cosets; i++) {
                mag_set(r_re, arb_radref(acb_realref(g0_in + i)));
                mag_set(r_im, arb_radref(acb_imagref(g0_in + i)));
                mag_max(r_re, r_re, r_im);
                mag_max(mx_rad, mx_rad, r_re);
                if (gz_in != NULL) {
                    mag_set(r_re, arb_radref(acb_realref(gz_in + i)));
                    mag_set(r_im, arb_radref(acb_imagref(gz_in + i)));
                    mag_max(r_re, r_re, r_im);
                    mag_max(mx_rad, mx_rad, r_re);
                }
            }
            slong safe_bits = (B_bits > 0 && B_bits + 48 < prec - 16) ? (B_bits + 48) : (prec - 16);
            if (safe_bits < 32) safe_bits = 32;
            mag_set_ui_2exp_si(lim_rad, 1, -safe_bits);
            mag_mul_2exp_si(test_rad, mx_rad, P_fwht - prec);
            int rad_ok = (mag_cmp(test_rad, lim_rad) <= 0);
            mag_clear(mx_rad); mag_clear(r_re); mag_clear(r_im); mag_clear(lim_rad); mag_clear(test_rad);

            if (rad_ok) {
                if (P_fwht + 16 <= exp_prec) {
                    return doubling_fwht_scalar_cached_real(
                        G_out, g0_in, gz_in, e0_lv, m0_lv, ez_lv, mz_lv, s, P_fwht, prec, stats);
                }
                /* For s >= 5, uncached FWHT can still beat O(4^s) when n_cosets >> arb_exp factor */
                if (s >= 5 && 20.0 * mul_cost_bits((double)P_fwht) < (double)n_cosets * mul_cost_bits((double)prec)) {
                    return theta_doubling_fwht_batch(
                        G_out, g0_in, gz_in, d0, dz, tau_c_scalar, s, 1, P_fwht, prec, stats);
                }
            }
        }
    }

    /* Tier 3: Cached-exp Tropical-Slack Sparse for s >= 5 (ZERO arb_exp / arb_const_pi) */
    if (s >= 5) {
        return doubling_tropical_sparse_scalar_cached_real(
            G_out, g0_in, gz_in, d0, dz, gap_per_coset,
            e0_lv, m0_lv, ez_lv, mz_lv, tau_c_scalar, s, prec, stats);
    }

    /* Tier 4: Cached-exp zero-exp ldexp with pair-parallel low-RAM streaming */
    return doubling_ldexp_scalar_cached_real(
        G_out, g0_in, gz_in, d0, dz, e0_lv, m0_lv, ez_lv, mz_lv, s, prec, stats);
}
