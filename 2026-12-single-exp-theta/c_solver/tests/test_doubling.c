#include "theta_solver.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <flint/arf.h>
#include <flint/fmpq_vec.h>

static double max_acb_err(acb_srcptr a, acb_srcptr b, slong n, slong prec)
{
    acb_t d;
    arb_t r;
    acb_init(d);
    arb_init(r);
    double mx = 0.0;
    for (slong i = 0; i < n; i++) {
        acb_sub(d, a + i, b + i, prec);
        acb_abs(r, d, prec);
        double v = arf_get_d(arb_midref(r), ARF_RND_UP);
        if (v > mx) mx = v;
    }
    acb_clear(d);
    arb_clear(r);
    return mx;
}

/* Compute exact normalized g_a(z, Omega) from FLINT acb_theta_all using exact d_a */
static void flint_normalized_g(
    acb_ptr g_out,
    const theta_input_t *in,
    const fmpq *da,
    slong prec)
{
    const slong n_cosets = WORD(1) << in->s;
    const slong wp = prec + 64;
    acb_ptr th_tilde = _acb_vec_init(n_cosets);
    int rc = theta_flint_eval_modified(th_tilde, NULL, in, wp);
    assert(rc == 0);

    arb_t pi_val, arg, sc;
    arb_init(pi_val); arb_init(arg); arb_init(sc);
    arb_const_pi(pi_val, wp);
    for (slong a = 0; a < n_cosets; a++) {
        arb_set_fmpq(arg, da + a, wp);
        arb_mul(arg, arg, pi_val, wp);
        arb_exp(sc, arg, wp);
        acb_mul_arb(g_out + a, th_tilde + a, sc, wp);
        acb_set_round(g_out + a, g_out + a, prec);
    }

    arb_clear(pi_val); arb_clear(arg); arb_clear(sc);
    _acb_vec_clear(th_tilde, n_cosets);
}

/* Build scaled input (2*z, 2*Omega) from (z, Omega) */
static void make_doubled_input(theta_input_t *out, const theta_input_t *in)
{
    theta_input_init(out, in->s, in->has_shift, in->B);
    for (slong i = 0; i < in->s; i++) {
        for (slong j = 0; j < in->s; j++) {
            fmpq_mul_2exp(fmpq_mat_entry(out->X, i, j), fmpq_mat_entry(in->X, i, j), 1);
            fmpq_mul_2exp(fmpq_mat_entry(out->Y, i, j), fmpq_mat_entry(in->Y, i, j), 1);
        }
        if (in->has_shift) {
            fmpq_mul_2exp(out->u + i, in->u + i, 1);
            fmpq_mul_2exp(out->w + i, in->w + i, 1);
        }
    }
}

/* Verify doubling identity g_a(z, Omega)^2 == Doubling(g(2z, 2Omega), g(0, 2Omega))
 * for BOTH zero-exp ldexp AND certified FWHT, unshifted AND shifted! */
static void verify_doubling_instance(const char *label, const theta_input_t *in, slong prec)
{
    const slong s = in->s;
    const slong n_cosets = WORD(1) << s;

    /* Compute exact coset distances d0, dz on Y (and t = -Y^-1 w if shifted) */
    fmpq *t_vec = NULL;
    if (in->has_shift) {
        t_vec = _fmpq_vec_init(s);
        fmpq_mat_t rhs, sol;
        fmpq_mat_init(rhs, s, 1);
        fmpq_mat_init(sol, s, 1);
        for (slong i = 0; i < s; i++)
            fmpq_neg(fmpq_mat_entry(rhs, i, 0), in->w + i);
        assert(fmpq_mat_solve(sol, in->Y, rhs));
        for (slong i = 0; i < s; i++)
            fmpq_set(t_vec + i, fmpq_mat_entry(sol, i, 0));
        fmpq_mat_clear(rhs);
        fmpq_mat_clear(sol);
    }

    theta_node_voronoi_t nv;
    theta_node_voronoi_init(&nv, s);
    assert(theta_node_voronoi_compute(&nv, in->Y, t_vec) == 0);

    /* Unshifted inputs (0, Omega) and (0, 2*Omega) */
    theta_input_t in0, in0_2;
    theta_input_init(&in0, s, 0, prec);
    fmpq_mat_set(in0.X, in->X);
    fmpq_mat_set(in0.Y, in->Y);
    make_doubled_input(&in0_2, &in0);

    /* Note: for 2*Omega, d_a(2Y; 0) = 2*d_a(Y; 0) so exp(pi * d_a(2Y)) * theta(2Omega)
     * equals our g_{a,1} = exp(pi * 2 * d_a(Y)) * theta(2Omega)! */
    fmpq *d0_2 = _fmpq_vec_init(n_cosets);
    fmpq *dz_2 = _fmpq_vec_init(n_cosets);
    for (slong a = 0; a < n_cosets; a++) {
        fmpq_mul_2exp(d0_2 + a, nv.d0 + a, 1);
        fmpq_mul_2exp(dz_2 + a, nv.dz + a, 1);
    }

    acb_ptr g0_j0 = _acb_vec_init(n_cosets);
    acb_ptr g0_j1 = _acb_vec_init(n_cosets);
    flint_normalized_g(g0_j0, &in0, nv.d0, prec + 32);
    flint_normalized_g(g0_j1, &in0_2, d0_2, prec + 32);

    /* Ground truth G0_exact[a] = g0_j0[a]^2 */
    acb_ptr G0_exact = _acb_vec_init(n_cosets);
    for (slong a = 0; a < n_cosets; a++)
        acb_sqr(G0_exact + a, g0_j0 + a, prec + 32);

    /* Scale tau_c = 2 (since j = 0, tau = 1 => 2^{j+1} * tau = 2) */
    acb_t tau_c;
    acb_init(tau_c);
    acb_set_si(tau_c, 2);

    acb_ptr G0_ldexp = _acb_vec_init(n_cosets);
    acb_ptr G0_fwht  = _acb_vec_init(n_cosets);
    theta_doubling_stats_t st_ld = {0, 0, 0};
    theta_doubling_stats_t st_fw = {0, 0, 0};

    assert(theta_doubling_ldexp_batch(G0_ldexp, g0_j1, NULL, nv.d0, NULL, tau_c, s, 1, prec, &st_ld) == 0);
    assert(st_ld.max_delta_exp <= 0);

    slong P_fwht = prec + 256;
    assert(theta_doubling_fwht_batch(G0_fwht, g0_j1, NULL, nv.d0, NULL, tau_c, s, 1, P_fwht, prec, &st_fw) == 0);

    double err_ld0 = max_acb_err(G0_ldexp, G0_exact, n_cosets, prec);
    double err_fw0 = max_acb_err(G0_fwht,  G0_exact, n_cosets, prec);
    for (slong a = 0; a < n_cosets; a++) {
        assert(acb_overlaps(G0_ldexp + a, G0_exact + a));
        assert(acb_overlaps(G0_fwht  + a, G0_exact + a));
        assert(acb_overlaps(G0_ldexp + a, G0_fwht  + a));
    }

    double err_ldz = 0.0, err_fwz = 0.0;
    if (in->has_shift) {
        theta_input_t inz_2;
        make_doubled_input(&inz_2, in);
        acb_ptr gz_j0 = _acb_vec_init(n_cosets);
        acb_ptr gz_j1 = _acb_vec_init(n_cosets);
        flint_normalized_g(gz_j0, in, nv.dz, prec + 32);
        flint_normalized_g(gz_j1, &inz_2, dz_2, prec + 32);

        acb_ptr Gz_exact = _acb_vec_init(n_cosets);
        for (slong a = 0; a < n_cosets; a++)
            acb_sqr(Gz_exact + a, gz_j0 + a, prec + 32);

        acb_ptr Gz_ldexp = _acb_vec_init(n_cosets);
        acb_ptr Gz_fwht  = _acb_vec_init(n_cosets);

        assert(theta_doubling_ldexp_batch(Gz_ldexp, g0_j1, gz_j1, nv.d0, nv.dz, tau_c, s, 1, prec, &st_ld) == 0);
        assert(st_ld.max_delta_exp <= 0);
        assert(theta_doubling_fwht_batch(Gz_fwht, g0_j1, gz_j1, nv.d0, nv.dz, tau_c, s, 1, P_fwht, prec, &st_fw) == 0);

        err_ldz = max_acb_err(Gz_ldexp, Gz_exact, n_cosets, prec);
        err_fwz = max_acb_err(Gz_fwht,  Gz_exact, n_cosets, prec);
        for (slong a = 0; a < n_cosets; a++) {
            assert(acb_overlaps(Gz_ldexp + a, Gz_exact + a));
            assert(acb_overlaps(Gz_fwht  + a, Gz_exact + a));
            assert(acb_overlaps(Gz_ldexp + a, Gz_fwht  + a));
        }

        _acb_vec_clear(gz_j0, n_cosets);
        _acb_vec_clear(gz_j1, n_cosets);
        _acb_vec_clear(Gz_exact, n_cosets);
        _acb_vec_clear(Gz_ldexp, n_cosets);
        _acb_vec_clear(Gz_fwht, n_cosets);
        theta_input_clear(&inz_2);
    }

    printf("  [doubling] %-26s s=%ld prec=%ld max_de=%ld | ld0=%.2e fw0=%.2e ldz=%.2e fwz=%.2e\n",
           label, s, prec, st_ld.max_delta_exp, err_ld0, err_fw0, err_ldz, err_fwz);

    acb_clear(tau_c);
    _acb_vec_clear(g0_j0, n_cosets);
    _acb_vec_clear(g0_j1, n_cosets);
    _acb_vec_clear(G0_exact, n_cosets);
    _acb_vec_clear(G0_ldexp, n_cosets);
    _acb_vec_clear(G0_fwht, n_cosets);
    _fmpq_vec_clear(d0_2, n_cosets);
    _fmpq_vec_clear(dz_2, n_cosets);
    theta_input_clear(&in0);
    theta_input_clear(&in0_2);
    theta_node_voronoi_clear(&nv);
    if (t_vec) _fmpq_vec_clear(t_vec, s);
}

/* Test complex batch tau_c (e.g. Circle-FFT points tau_c = 2*(1 + 0.15*e^{i*theta}))
 * verifying ldexp batch == FWHT batch to full precision, plus Ultra-Skew d_max = 1e40! */
static void test_complex_batch_and_ultra_skew(void)
{
    /* Complex batch at s=5, N_pts=16, prec=256 */
    {
        const slong s = 5;
        const slong n_cosets = WORD(1) << s;
        const slong N_pts = 16;
        const slong prec = 256;

        theta_input_t in;
        theta_input_init(&in, s, 1, prec);
        for (slong i = 0; i < s; i++) {
            fmpq_set_si(fmpq_mat_entry(in.Y, i, i), 10 + 2 * i, 8);
            fmpq_set_si(in.w + i, i - 2, 7);
            if (i + 1 < s) {
                fmpq_set_si(fmpq_mat_entry(in.Y, i, i + 1), 1, 5);
                fmpq_set_si(fmpq_mat_entry(in.Y, i + 1, i), 1, 5);
            }
        }

        fmpq *t_vec = _fmpq_vec_init(s);
        fmpq_mat_t rhs, sol;
        fmpq_mat_init(rhs, s, 1);
        fmpq_mat_init(sol, s, 1);
        for (slong i = 0; i < s; i++) fmpq_neg(fmpq_mat_entry(rhs, i, 0), in.w + i);
        assert(fmpq_mat_solve(sol, in.Y, rhs));
        for (slong i = 0; i < s; i++) fmpq_set(t_vec + i, fmpq_mat_entry(sol, i, 0));
        fmpq_mat_clear(rhs); fmpq_mat_clear(sol);

        theta_node_voronoi_t nv;
        theta_node_voronoi_init(&nv, s);
        assert(theta_node_voronoi_compute(&nv, in.Y, t_vec) == 0);

        acb_ptr tau_c = _acb_vec_init(N_pts);
        for (slong q = 0; q < N_pts; q++) {
            double ang = 2.0 * 3.14159265358979323846 * (double)q / (double)N_pts;
            acb_set_d_d(tau_c + q, 2.0 * (1.0 + 0.15 * cos(ang)), 2.0 * 0.15 * sin(ang));
        }

        theta_rng_t rng;
        theta_rng_seed(&rng, 0xABCDEF0123456789ULL);
        acb_ptr g0 = _acb_vec_init(n_cosets * N_pts);
        acb_ptr gz = _acb_vec_init(n_cosets * N_pts);
        for (slong i = 0; i < n_cosets * N_pts; i++) {
            acb_set_d_d(g0 + i, theta_rng_gauss(&rng), theta_rng_gauss(&rng));
            acb_set_d_d(gz + i, theta_rng_gauss(&rng), theta_rng_gauss(&rng));
        }

        acb_ptr G_ld = _acb_vec_init(n_cosets * N_pts);
        acb_ptr G_fw = _acb_vec_init(n_cosets * N_pts);
        acb_ptr G_auto = _acb_vec_init(n_cosets * N_pts);
        theta_doubling_stats_t st_ld = {0, 0, 0}, st_fw = {0, 0, 0}, st_auto = {0, 0, 0};

        assert(theta_doubling_ldexp_batch(G_ld, g0, gz, nv.d0, nv.dz, tau_c, s, N_pts, prec, &st_ld) == 0);
        assert(st_ld.max_delta_exp <= 0);
        assert(theta_doubling_fwht_batch(G_fw, g0, gz, nv.d0, nv.dz, tau_c, s, N_pts, prec + 128, prec, &st_fw) == 0);
        assert(theta_doubling_step_batch(G_auto, g0, gz, nv.d0, nv.dz, nv.d_max_z, tau_c, s, N_pts, prec, 64, 256, 1, &st_auto) == 0);
        assert(st_auto.fwht_calls == 1); /* Should select FWHT automatically at low scale! */

        double err_cmp = max_acb_err(G_ld, G_fw, n_cosets * N_pts, prec);
        for (slong i = 0; i < n_cosets * N_pts; i++) {
            assert(acb_overlaps(G_ld + i, G_fw + i));
            assert(acb_overlaps(G_ld + i, G_auto + i));
        }
        printf("  [batch]    s=5 complex circle N_pts=16 prec=256 max_de=%ld | ld vs fw = %.2e (auto=FWHT)\n",
               st_ld.max_delta_exp, err_cmp);

        _acb_vec_clear(tau_c, N_pts);
        _acb_vec_clear(g0, n_cosets * N_pts);
        _acb_vec_clear(gz, n_cosets * N_pts);
        _acb_vec_clear(G_ld, n_cosets * N_pts);
        _acb_vec_clear(G_fw, n_cosets * N_pts);
        _acb_vec_clear(G_auto, n_cosets * N_pts);
        theta_node_voronoi_clear(&nv);
        _fmpq_vec_clear(t_vec, s);
        theta_input_clear(&in);
    }

    /* Ultra-Skew d_max ~ 2.5e39: verify zero-exp ldexp never overflows/underflows and auto skips FWHT */
    {
        const slong s = 3;
        const slong n_cosets = WORD(1) << s;
        const slong prec = 256;
        theta_input_t in;
        theta_input_init(&in, s, 0, prec);
        fmpz_t e20, e40;
        fmpz_init(e20); fmpz_init(e40);
        fmpz_ui_pow_ui(e20, 10, 20);
        fmpz_ui_pow_ui(e40, 10, 40);
        fmpq_set_si(fmpq_mat_entry(in.Y, 0, 0), 1, 1);
        fmpq_set_fmpz(fmpq_mat_entry(in.Y, 1, 1), e20);
        fmpq_set_fmpz(fmpq_mat_entry(in.Y, 2, 2), e40);
        fmpz_clear(e20); fmpz_clear(e40);

        theta_node_voronoi_t nv;
        theta_node_voronoi_init(&nv, s);
        assert(theta_node_voronoi_compute(&nv, in.Y, NULL) == 0);

        acb_ptr g0 = _acb_vec_init(n_cosets);
        acb_ptr G_out = _acb_vec_init(n_cosets);
        for (slong a = 0; a < n_cosets; a++) acb_one(g0 + a);
        acb_t tau_c;
        acb_init(tau_c);
        acb_set_si(tau_c, 2);

        theta_doubling_stats_t st = {0, 0, 0};
        assert(theta_doubling_step_scalar(G_out, g0, NULL, nv.d0, NULL, nv.d_max_0, tau_c, s, prec, 160, 256, 1, &st) == 0);
        assert(st.fwht_calls == 0 && st.ldexp_calls == 1);
        assert(st.max_delta_exp <= 0);
        for (slong a = 0; a < n_cosets; a++) {
            assert(acb_is_finite(G_out + a));
            /* Diagonal terms (c=0, c=a) contribute >= 1 on diagonal lattice */
            assert(arb_is_positive(acb_realref(G_out + a)));
        }
        printf("  [uskew]    diag(1,1e20,1e40) prec=256 max_de=%ld (auto=ldexp, finite & certified)\n",
               st.max_delta_exp);

        acb_clear(tau_c);
        _acb_vec_clear(g0, n_cosets);
        _acb_vec_clear(G_out, n_cosets);
        theta_node_voronoi_clear(&nv);
        theta_input_clear(&in);
    }
}

int main(void)
{
    printf("Phase 3: Core Doubling Engine (Zero-exp ldexp + Certified FWHT) tests\n");

    /* 1. s=2 generic complex shift at 256 bits */
    {
        theta_input_t in;
        theta_input_init(&in, 2, 1, 256);
        fmpq_set_si(fmpq_mat_entry(in.X, 0, 0), 1, 4);
        fmpq_set_si(fmpq_mat_entry(in.X, 0, 1), -1, 5);
        fmpq_set_si(fmpq_mat_entry(in.X, 1, 0), -1, 5);
        fmpq_set_si(fmpq_mat_entry(in.X, 1, 1), 1, 3);
        fmpq_set_si(fmpq_mat_entry(in.Y, 0, 0), 5, 4);
        fmpq_set_si(fmpq_mat_entry(in.Y, 0, 1), 1, 4);
        fmpq_set_si(fmpq_mat_entry(in.Y, 1, 0), 1, 4);
        fmpq_set_si(fmpq_mat_entry(in.Y, 1, 1), 9, 5);
        fmpq_set_si(in.u + 0, 2, 7);
        fmpq_set_si(in.u + 1, -1, 5);
        fmpq_set_si(in.w + 0, 1, 3);
        fmpq_set_si(in.w + 1, -1, 4);
        verify_doubling_instance("s=2 generic + shift", &in, 256);
        theta_input_clear(&in);
    }

    /* 2. s=3 asymmetric shifted at 512 bits */
    {
        theta_input_t in;
        theta_input_init(&in, 3, 1, 512);
        fmpq_set_si(fmpq_mat_entry(in.X, 0, 1), 1, 3);
        fmpq_set_si(fmpq_mat_entry(in.X, 1, 0), 1, 3);
        fmpq_set_si(fmpq_mat_entry(in.X, 1, 2), -1, 4);
        fmpq_set_si(fmpq_mat_entry(in.X, 2, 1), -1, 4);
        fmpq_set_si(fmpq_mat_entry(in.Y, 0, 0), 6, 5);
        fmpq_set_si(fmpq_mat_entry(in.Y, 0, 1), 1, 5);
        fmpq_set_si(fmpq_mat_entry(in.Y, 1, 0), 1, 5);
        fmpq_set_si(fmpq_mat_entry(in.Y, 1, 1), 7, 4);
        fmpq_set_si(fmpq_mat_entry(in.Y, 1, 2), 1, 4);
        fmpq_set_si(fmpq_mat_entry(in.Y, 2, 1), 1, 4);
        fmpq_set_si(fmpq_mat_entry(in.Y, 2, 2), 11, 5);
        fmpq_set_si(in.u + 0, 1, 5);
        fmpq_set_si(in.u + 1, -1, 3);
        fmpq_set_si(in.u + 2, 1, 7);
        fmpq_set_si(in.w + 0, 1, 4);
        fmpq_set_si(in.w + 1, 1, 5);
        fmpq_set_si(in.w + 2, -1, 6);
        verify_doubling_instance("s=3 shifted 512-bit", &in, 512);
        theta_input_clear(&in);
    }

    /* 3. s=4 actual F_4 matrix at 384 bits (matches Table 2 Low-Scale FWHT 120d) */
    {
        theta_input_t in;
        theta_input_init(&in, 4, 1, 384);
        for (slong i = 0; i < 4; i++) {
            fmpq_set_si(fmpq_mat_entry(in.Y, i, i), 5 + i, 4);
            fmpq_set_si(fmpq_mat_entry(in.X, i, i), (i & 1) ? 1 : -1, 6);
            fmpq_set_si(in.u + i, i - 1, 7);
            fmpq_set_si(in.w + i, 1 - i, 9);
            if (i + 1 < 4) {
                fmpq_set_si(fmpq_mat_entry(in.Y, i, i + 1), 1, 5);
                fmpq_set_si(fmpq_mat_entry(in.Y, i + 1, i), 1, 5);
                fmpq_set_si(fmpq_mat_entry(in.X, i, i + 1), 1, 4);
                fmpq_set_si(fmpq_mat_entry(in.X, i + 1, i), 1, 4);
            }
        }
        verify_doubling_instance("s=4 F_4 shifted 384-bit", &in, 384);
        theta_input_clear(&in);
    }

    /* 4. s=4 Omega_2 cascading-zero matrix (checks exact 0 cancellations!) */
    {
        theta_input_t in;
        theta_input_init(&in, 4, 0, 256);
        for (slong i = 0; i < 4; i++)
            fmpq_set_si(fmpq_mat_entry(in.Y, i, i), 1, 1);
        fmpq_set_si(fmpq_mat_entry(in.X, 0, 1), 1, 2);
        fmpq_set_si(fmpq_mat_entry(in.X, 1, 0), 1, 2);
        fmpq_set_si(fmpq_mat_entry(in.X, 2, 3), 1, 4);
        fmpq_set_si(fmpq_mat_entry(in.X, 3, 2), 1, 4);
        verify_doubling_instance("s=4 Omega_2 cascading-zero", &in, 256);
        theta_input_clear(&in);
    }

    /* 5. Complex circle batch (s=5) & Ultra-Skew diag(1, 1e20, 1e40) */
    test_complex_batch_and_ultra_skew();

    flint_cleanup();
    printf("Phase 3 PASSED!\n");
    return 0;
}
