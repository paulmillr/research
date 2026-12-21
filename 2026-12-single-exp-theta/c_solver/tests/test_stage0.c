#include "theta_solver.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <flint/arf.h>
#include <flint/fmpq_vec.h>

static double fmpq_to_d(const fmpq_t q)
{
    arb_t a;
    arb_init(a);
    arb_set_fmpq(a, q, 64);
    double v = arf_get_d(arb_midref(a), ARF_RND_NEAR);
    arb_clear(a);
    return v;
}

static void check_stage0_and_perturb(const char *label, const theta_input_t *in, int check_kannan)
{
    const slong s = in->s;
    theta_stage0_t st;
    theta_stage0_init(&st, s);

    int rc = theta_stage0_prepare(&st, in, 0);
    assert(rc == 0);
    assert(st.w_unit_certified == 1);
    assert(st.n_vr >= 2 * s);

    /* Verify Abel bound K_{W_unit_hat}(Y_red) <= s/4 on all coset minimizers v_*(a; 0) */
    double mu_sq_d = arf_get_d(arb_midref(st.mu_sq), ARF_RND_NEAR);
    double max_k_w = 0.0;
    fmpq *v_q = _fmpq_vec_init(s);
    fmpq_t vw_q, tmp_q;
    fmpz_t two_z;
    fmpq_init(vw_q); fmpq_init(tmp_q);
    fmpz_init_set_si(two_z, 2);
    for (slong a = 0; a < st.n_cosets; a++) {
        for (slong i = 0; i < s; i++)
            fmpq_set_fmpz_frac(v_q + i, fmpz_mat_entry(st.v0_0_doubled, a, i), two_z);
        fmpq_zero(vw_q);
        for (slong i = 0; i < s; i++) {
            for (slong j = 0; j < s; j++) {
                fmpq_mul(tmp_q, v_q + i, v_q + j);
                fmpq_mul(tmp_q, tmp_q, fmpq_mat_entry(st.W_unit_hat, i, j));
                fmpq_add(vw_q, vw_q, tmp_q);
            }
        }
        double ratio = fmpq_to_d(vw_q) / mu_sq_d;
        if (ratio > max_k_w) max_k_w = ratio;
    }
    fmpz_clear(two_z);
    _fmpq_vec_clear(v_q, s);
    fmpq_clear(vw_q); fmpq_clear(tmp_q);
    assert(max_k_w <= 0.25 * (double)s + 1e-6);

    /* Draw perturbation & certify Invariant (i), then build node at zeta = 1/8 and certify Invariant (ii) */
    theta_rng_t rng;
    theta_rng_seed(&rng, 0xC0FFEE123456ULL + (uint64_t)s * 17ULL);
    theta_perturb_t pt;
    theta_perturb_init(&pt, s, st.has_shift);
    int tries = 0;
    while (theta_perturb_draw_and_certify(&pt, &st, &rng, 64) != 0) {
        tries++;
        assert(tries < 16);
    }
    assert(pt.inv1_certified == 1);

    fmpq_mat_t X_k, Y_k;
    fmpq_mat_init(X_k, s, s);
    fmpq_mat_init(Y_k, s, s);
    fmpq *u_k = st.has_shift ? _fmpq_vec_init(s) : NULL;
    fmpq *w_k = st.has_shift ? _fmpq_vec_init(s) : NULL;
    fmpq *t_k = st.has_shift ? _fmpq_vec_init(s) : NULL;
    fmpq_t zeta_k;
    fmpq_init(zeta_k);
    fmpq_set_si(zeta_k, 1, 8);

    rc = theta_perturb_build_node(X_k, Y_k, u_k, w_k, t_k, &st, &pt, zeta_k);
    assert(rc == 0);

    theta_node_voronoi_t nv;
    theta_node_voronoi_init(&nv, s);
    rc = theta_node_voronoi_compute(&nv, Y_k, t_k);
    assert(rc == 0);
    assert(fmpq_sgn(nv.gap_0) > 0);
    assert(fmpq_sgn(nv.gap_z) > 0);
    assert(nv.vr_gap_evals < 2 * (WORD(1) << (2 * s)));

    if (check_kannan && st.has_shift) {
        int kb = theta_verify_kannan_bijection(Y_k, t_k);
        assert(kb == 0);
    }

    printf("  [stage0] %-28s s=%ld n_vr=%ld p_W=%ld K_W=%.4f<=%.2f gap0=%.3e gapz=%.3e%s\n",
           label, s, st.n_vr, st.p_W, max_k_w, 0.25 * (double)s,
           fmpq_to_d(nv.gap_0), fmpq_to_d(nv.gap_z),
           (check_kannan && st.has_shift) ? " [Kannan OK]" : "");

    theta_node_voronoi_clear(&nv);
    fmpq_clear(zeta_k);
    if (u_k) _fmpq_vec_clear(u_k, s);
    if (w_k) _fmpq_vec_clear(w_k, s);
    if (t_k) _fmpq_vec_clear(t_k, s);
    fmpq_mat_clear(X_k);
    fmpq_mat_clear(Y_k);
    theta_perturb_clear(&pt);
    theta_stage0_clear(&st);
}

int main(void)
{
    printf("Phase 2: Stage 0 Lattice Engine (Alg A.1) & Perturbations (Inv i-ii) tests\n");

    /* 1. Skewed diag(1, 50, 2500) */
    {
        theta_input_t in;
        theta_input_init(&in, 3, 0, 128);
        fmpq_set_si(fmpq_mat_entry(in.Y, 0, 0), 1, 1);
        fmpq_set_si(fmpq_mat_entry(in.Y, 1, 1), 50, 1);
        fmpq_set_si(fmpq_mat_entry(in.Y, 2, 2), 2500, 1);
        check_stage0_and_perturb("Skewed diag(1,50,2500)", &in, 0);
        theta_input_clear(&in);
    }

    /* 2. Ultra-Skew diag(1, 1e20, 1e40) with complex shift (tests K_Y = 2.5e39!) */
    {
        theta_input_t in;
        theta_input_init(&in, 3, 1, 128);
        fmpz_t e20, e40;
        fmpz_init(e20); fmpz_init(e40);
        fmpz_ui_pow_ui(e20, 10, 20);
        fmpz_ui_pow_ui(e40, 10, 40);
        fmpq_set_si(fmpq_mat_entry(in.Y, 0, 0), 1, 1);
        fmpq_set_fmpz(fmpq_mat_entry(in.Y, 1, 1), e20);
        fmpq_set_fmpz(fmpq_mat_entry(in.Y, 2, 2), e40);
        fmpq_set_si(in.u + 0, 1, 3);
        fmpq_set_si(in.u + 1, -1, 5);
        fmpq_set_si(in.u + 2, 2, 7);
        fmpq_set_si(in.w + 0, 1, 4);
        fmpq_set_fmpz(in.w + 1, e20);
        fmpq_div_2exp(in.w + 1, in.w + 1, 2); /* t_1 = -1/4 */
        fmpq_set_si(in.w + 2, 0, 1);
        check_stage0_and_perturb("Ultra-Skew diag(1,1e20,1e40)", &in, 0);
        fmpz_clear(e20); fmpz_clear(e40);
        theta_input_clear(&in);
    }

    /* 3. Large lam_1: 1e40 * I_3 */
    {
        theta_input_t in;
        theta_input_init(&in, 3, 0, 128);
        fmpz_t e40;
        fmpz_init(e40);
        fmpz_ui_pow_ui(e40, 10, 40);
        for (slong i = 0; i < 3; i++)
            fmpq_set_fmpz(fmpq_mat_entry(in.Y, i, i), e40);
        check_stage0_and_perturb("Large lam1 (1e40 * I_3)", &in, 0);
        fmpz_clear(e40);
        theta_input_clear(&in);
    }

    /* 4. Unimodular-sheared U^T diag(1, 1e10, 1e20) U */
    {
        theta_input_t in;
        theta_input_init(&in, 3, 0, 128);
        fmpq_mat_t D, U, UT, tmp;
        fmpq_mat_init(D, 3, 3);
        fmpq_mat_init(U, 3, 3);
        fmpq_mat_init(UT, 3, 3);
        fmpq_mat_init(tmp, 3, 3);
        fmpz_t e10, e20;
        fmpz_init(e10); fmpz_init(e20);
        fmpz_ui_pow_ui(e10, 10, 10);
        fmpz_ui_pow_ui(e20, 10, 20);
        fmpq_set_si(fmpq_mat_entry(D, 0, 0), 1, 1);
        fmpq_set_fmpz(fmpq_mat_entry(D, 1, 1), e10);
        fmpq_set_fmpz(fmpq_mat_entry(D, 2, 2), e20);
        /* Unimodular shear U */
        fmpq_mat_one(U);
        fmpq_set_si(fmpq_mat_entry(U, 0, 1), 3, 1);
        fmpq_set_si(fmpq_mat_entry(U, 0, 2), -5, 1);
        fmpq_set_si(fmpq_mat_entry(U, 1, 2), 4, 1);
        fmpq_set_si(fmpq_mat_entry(U, 2, 1), 2, 1);
        /* Note det(U) = 1 - 8 = -7 if we touch both (1,2) and (2,1); keep upper triangular! */
        fmpq_set_si(fmpq_mat_entry(U, 2, 1), 0, 1);
        fmpq_mat_transpose(UT, U);
        fmpq_mat_mul(tmp, UT, D);
        fmpq_mat_mul(in.Y, tmp, U);
        check_stage0_and_perturb("Sheared U^T diag(1,1e10,1e20) U", &in, 0);
        fmpz_clear(e10); fmpz_clear(e20);
        fmpq_mat_clear(D); fmpq_mat_clear(U); fmpq_mat_clear(UT); fmpq_mat_clear(tmp);
        theta_input_clear(&in);
    }

    /* 5. s=3 non-diagonal + large shift w=(50, 50, -37) + Kannan rank-(s+1) bijection check */
    {
        theta_input_t in;
        theta_input_init(&in, 3, 1, 128);
        fmpq_set_si(fmpq_mat_entry(in.Y, 0, 0), 5, 4);
        fmpq_set_si(fmpq_mat_entry(in.Y, 0, 1), 1, 3);
        fmpq_set_si(fmpq_mat_entry(in.Y, 1, 0), 1, 3);
        fmpq_set_si(fmpq_mat_entry(in.Y, 0, 2), -1, 5);
        fmpq_set_si(fmpq_mat_entry(in.Y, 2, 0), -1, 5);
        fmpq_set_si(fmpq_mat_entry(in.Y, 1, 1), 2, 1);
        fmpq_set_si(fmpq_mat_entry(in.Y, 1, 2), 2, 5);
        fmpq_set_si(fmpq_mat_entry(in.Y, 2, 1), 2, 5);
        fmpq_set_si(fmpq_mat_entry(in.Y, 2, 2), 11, 4);
        fmpq_set_si(in.u + 0, 7, 10);
        fmpq_set_si(in.u + 1, -13, 5);
        fmpq_set_si(in.u + 2, 11, 4);
        fmpq_set_si(in.w + 0, 50, 1);
        fmpq_set_si(in.w + 1, 50, 1);
        fmpq_set_si(in.w + 2, -37, 1);
        check_stage0_and_perturb("s=3 large w=(50,50,-37)", &in, 1);
        theta_input_clear(&in);
    }

    /* 6. s=4 Omega_2 tie-rich matrix + complex shift + Kannan rank-5 bijection check */
    {
        theta_input_t in;
        theta_input_init(&in, 4, 1, 128);
        for (slong i = 0; i < 4; i++)
            fmpq_set_si(fmpq_mat_entry(in.Y, i, i), 1, 1);
        fmpq_set_si(fmpq_mat_entry(in.X, 0, 1), 1, 2);
        fmpq_set_si(fmpq_mat_entry(in.X, 1, 0), 1, 2);
        fmpq_set_si(fmpq_mat_entry(in.X, 2, 3), 1, 4);
        fmpq_set_si(fmpq_mat_entry(in.X, 3, 2), 1, 4);
        fmpq_set_si(in.u + 0, 1, 2);
        fmpq_set_si(in.u + 1, 1, 3);
        fmpq_set_si(in.w + 0, 1, 4);
        fmpq_set_si(in.w + 2, -1, 3);
        check_stage0_and_perturb("s=4 Omega_2 + shift", &in, 1);
        theta_input_clear(&in);
    }

    /* 7. s=5 non-trivial F_5 lattice */
    {
        theta_input_t in;
        theta_input_init(&in, 5, 1, 128);
        for (slong i = 0; i < 5; i++) {
            fmpq_set_si(fmpq_mat_entry(in.Y, i, i), 10 + 3 * i, 8);
            fmpq_set_si(in.u + i, i - 2, 7);
            fmpq_set_si(in.w + i, 2 * i - 3, 9);
            if (i + 1 < 5) {
                fmpq_set_si(fmpq_mat_entry(in.Y, i, i + 1), 1, 4);
                fmpq_set_si(fmpq_mat_entry(in.Y, i + 1, i), 1, 4);
            }
        }
        check_stage0_and_perturb("s=5 shifted F_5 lattice", &in, 0);
        theta_input_clear(&in);
    }

    flint_cleanup();
    printf("Phase 2 PASSED!\n");
    return 0;
}
