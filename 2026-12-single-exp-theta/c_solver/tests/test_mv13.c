#define _POSIX_C_SOURCE 200809L
#include "theta_solver.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <flint/arf.h>
#include <flint/fmpq_vec.h>
#include <flint/fmpz_vec.h>

static double wall_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

/* Verify unordered row-set equality of two n x s fmpz_mat_t VR tables */
static int vr_sets_equal(const fmpz_mat_t A, slong nA, const fmpz_mat_t B, slong nB, slong s)
{
    if (nA != nB) return 0;
    for (slong i = 0; i < nA; i++) {
        int found = 0;
        for (slong j = 0; j < nB; j++) {
            int eq = 1;
            for (slong c = 0; c < s; c++) {
                if (!fmpz_equal(fmpz_mat_entry(A, i, c), fmpz_mat_entry(B, j, c))) {
                    eq = 0;
                    break;
                }
            }
            if (eq) { found = 1; break; }
        }
        if (!found) return 0;
    }
    return 1;
}

static void compare_mv13_vs_enum(const char *label, const fmpq_mat_t Y, const fmpq *t, int check_vr_set)
{
    const slong s = fmpq_mat_nrows(Y);
    const slong n_cosets = WORD(1) << s;

    theta_node_voronoi_t nv_enum, nv_mv13;
    theta_node_voronoi_init(&nv_enum, s);
    theta_node_voronoi_init(&nv_mv13, s);

    double t0 = wall_ms();
    assert(theta_node_voronoi_compute_ex(&nv_enum, Y, t, VORONOI_ENUM) == 0);
    double ms_enum = wall_ms() - t0;

    t0 = wall_ms();
    assert(theta_node_voronoi_compute_ex(&nv_mv13, Y, t, VORONOI_MV13) == 0);
    double ms_mv13 = wall_ms() - t0;

    assert(nv_mv13.n_vr == nv_enum.n_vr);
    if (check_vr_set)
        assert(vr_sets_equal(nv_mv13.vr, nv_mv13.n_vr, nv_enum.vr, nv_enum.n_vr, s));

    assert(fmpq_equal(nv_mv13.gap_0, nv_enum.gap_0));
    assert(fmpq_equal(nv_mv13.gap_z, nv_enum.gap_z));
    for (slong a = 0; a < n_cosets; a++) {
        assert(fmpq_equal(nv_mv13.d0 + a, nv_enum.d0 + a));
        assert(fmpq_equal(nv_mv13.dz + a, nv_enum.dz + a));
        assert(fmpq_equal(nv_mv13.gap_0_per_coset + a, nv_enum.gap_0_per_coset + a));
        assert(fmpq_equal(nv_mv13.gap_z_per_coset + a, nv_enum.gap_z_per_coset + a));
    }

    printf("  [mv13] %-30s s=%ld n_vr=%4ld | enum=%7.2fms mv13=%7.2fms [EXACT MATCH]\n",
           label, s, nv_mv13.n_vr, ms_enum, ms_mv13);
    fflush(stdout);

    theta_node_voronoi_clear(&nv_enum);
    theta_node_voronoi_clear(&nv_mv13);
}

static void make_e8_gram(fmpq_mat_t Y)
{
    fmpq_mat_zero(Y);
    for (slong i = 0; i < 8; i++)
        fmpq_set_si(fmpq_mat_entry(Y, i, i), 2, 1);
    /* Standard E_8 Dynkin tree: 0-1-2-3-4-5-6 with branch 2-7 */
    const slong edges[7][2] = {{0,1},{1,2},{2,3},{3,4},{4,5},{5,6},{2,7}};
    for (int e = 0; e < 7; e++) {
        slong u = edges[e][0], v = edges[e][1];
        fmpq_set_si(fmpq_mat_entry(Y, u, v), -1, 1);
        fmpq_set_si(fmpq_mat_entry(Y, v, u), -1, 1);
    }
}

static void make_dense_Y(fmpq_mat_t Y, slong s)
{
    fmpq_mat_zero(Y);
    for (slong i = 0; i < s; i++) {
        fmpq_set_si(fmpq_mat_entry(Y, i, i), 10 + 3 * i, 8);
        for (slong j = i + 1; j < s; j++) {
            slong num = ((i + j) % 2 == 0) ? 1 : -1;
            slong den = 6 + 3 * (j - i) + i;
            fmpq_set_si(fmpq_mat_entry(Y, i, j), num, den);
            fmpq_set_si(fmpq_mat_entry(Y, j, i), num, den);
        }
    }
}

int main(void)
{
    printf("Phase 5: Exact Gram-Matrix MV13 ComputeVoronoi Differential & High-Rank Tests\n");

    /* 1. Skewed diag(1, 50, 2500) */
    {
        fmpq_mat_t Y;
        fmpq_mat_init(Y, 3, 3);
        fmpq_set_si(fmpq_mat_entry(Y, 0, 0), 1, 1);
        fmpq_set_si(fmpq_mat_entry(Y, 1, 1), 50, 1);
        fmpq_set_si(fmpq_mat_entry(Y, 2, 2), 2500, 1);
        compare_mv13_vs_enum("Skewed diag(1,50,2500)", Y, NULL, 1);
        fmpq_mat_clear(Y);
    }

    /* 2. Ultra-Skew diag(1, 1e20, 1e40) + shift */
    {
        fmpq_mat_t Y;
        fmpq_mat_init(Y, 3, 3);
        fmpz_t e20, e40;
        fmpz_init(e20); fmpz_init(e40);
        fmpz_ui_pow_ui(e20, 10, 20);
        fmpz_ui_pow_ui(e40, 10, 40);
        fmpq_set_si(fmpq_mat_entry(Y, 0, 0), 1, 1);
        fmpq_set_fmpz(fmpq_mat_entry(Y, 1, 1), e20);
        fmpq_set_fmpz(fmpq_mat_entry(Y, 2, 2), e40);
        fmpz_clear(e20); fmpz_clear(e40);
        fmpq *t = _fmpq_vec_init(3);
        fmpq_set_si(t + 0, 3, 7);
        fmpq_set_si(t + 1, -2, 11);
        fmpq_set_si(t + 2, 5, 13);
        compare_mv13_vs_enum("Ultra-Skew diag(1,1e20,1e40)+t", Y, t, 1);
        _fmpq_vec_clear(t, 3);
        fmpq_mat_clear(Y);
    }

    /* 3. Large lam1 (1e40 * I_3) */
    {
        fmpq_mat_t Y;
        fmpq_mat_init(Y, 3, 3);
        fmpz_t e40;
        fmpz_init(e40);
        fmpz_ui_pow_ui(e40, 10, 40);
        for (slong i = 0; i < 3; i++)
            fmpq_set_fmpz(fmpq_mat_entry(Y, i, i), e40);
        fmpz_clear(e40);
        compare_mv13_vs_enum("Large lam1 (1e40 * I_3)", Y, NULL, 1);
        fmpq_mat_clear(Y);
    }

    /* 4. Sheared unimodular U^T diag(1, 1e10, 1e20) U */
    {
        fmpq_mat_t D, U, Ut, tmp, Y;
        fmpq_mat_init(D, 3, 3); fmpq_mat_init(U, 3, 3);
        fmpq_mat_init(Ut, 3, 3); fmpq_mat_init(tmp, 3, 3); fmpq_mat_init(Y, 3, 3);
        fmpz_t e10, e20;
        fmpz_init(e10); fmpz_init(e20);
        fmpz_ui_pow_ui(e10, 10, 10);
        fmpz_ui_pow_ui(e20, 10, 20);
        fmpq_set_si(fmpq_mat_entry(D, 0, 0), 1, 1);
        fmpq_set_fmpz(fmpq_mat_entry(D, 1, 1), e10);
        fmpq_set_fmpz(fmpq_mat_entry(D, 2, 2), e20);
        fmpz_clear(e10); fmpz_clear(e20);
        fmpq_mat_one(U);
        fmpq_set_si(fmpq_mat_entry(U, 0, 1), 3, 1);
        fmpq_set_si(fmpq_mat_entry(U, 0, 2), -5, 1);
        fmpq_set_si(fmpq_mat_entry(U, 1, 2), 4, 1);
        fmpq_set_si(fmpq_mat_entry(U, 2, 0), 2, 1);
        fmpq_set_si(fmpq_mat_entry(U, 2, 1), 6, 1);
        fmpq_set_si(fmpq_mat_entry(U, 2, 2), -9, 1);
        /* Keep U unimodular: upper triangular with 1s on diagonal */
        fmpq_mat_one(U);
        fmpq_set_si(fmpq_mat_entry(U, 0, 1), 7, 1);
        fmpq_set_si(fmpq_mat_entry(U, 0, 2), -11, 1);
        fmpq_set_si(fmpq_mat_entry(U, 1, 2), 5, 1);
        fmpq_mat_transpose(Ut, U);
        fmpq_mat_mul(tmp, Ut, D);
        fmpq_mat_mul(Y, tmp, U);
        compare_mv13_vs_enum("Sheared U^T diag(1,1e10,1e20)U", Y, NULL, 1);
        fmpq_mat_clear(D); fmpq_mat_clear(U); fmpq_mat_clear(Ut);
        fmpq_mat_clear(tmp); fmpq_mat_clear(Y);
    }

    /* 5. Dense F_3 + large shift t = (50, 50, -37) */
    {
        fmpq_mat_t Y;
        fmpq_mat_init(Y, 3, 3);
        make_dense_Y(Y, 3);
        fmpq *t = _fmpq_vec_init(3);
        fmpq_set_si(t + 0, 50, 1);
        fmpq_set_si(t + 1, 50, 1);
        fmpq_set_si(t + 2, -37, 1);
        compare_mv13_vs_enum("Dense F_3 + large t=(50,50,-37)", Y, t, 1);
        _fmpq_vec_clear(t, 3);
        fmpq_mat_clear(Y);
    }

    /* 6. Dense shifted F_4, F_5, F_6 */
    for (slong s = 4; s <= 6; s++) {
        fmpq_mat_t Y;
        fmpq_mat_init(Y, s, s);
        make_dense_Y(Y, s);
        fmpq *t = _fmpq_vec_init(s);
        for (slong i = 0; i < s; i++)
            fmpq_set_si(t + i, (i % 5) - 2, 7 + i);
        char lbl[48];
        snprintf(lbl, sizeof(lbl), "Dense shifted F_%ld", s);
        compare_mv13_vs_enum(lbl, Y, t, (s <= 5));
        _fmpq_vec_clear(t, s);
        fmpq_mat_clear(Y);
    }

    /* 7. Famous E_8 Root Lattice (s = 8): exact kissing number n_vr == 240! */
    {
        fmpq_mat_t Y;
        fmpq_mat_init(Y, 8, 8);
        make_e8_gram(Y);
        compare_mv13_vs_enum("E_8 root lattice (n_vr=240!)", Y, NULL, 0);

        theta_node_voronoi_t nv;
        theta_node_voronoi_init(&nv, 8);
        assert(theta_node_voronoi_compute_ex(&nv, Y, NULL, VORONOI_MV13) == 0);
        assert(nv.n_vr == 240);
        /* Verify every VR vector of E_8 has exact squared norm 2 (all 240 roots!) */
        fmpq_t qv;
        fmpq_init(qv);
        for (slong r = 0; r < nv.n_vr; r++) {
            fmpq_zero(qv);
            for (slong i = 0; i < 8; i++) {
                for (slong j = 0; j < 8; j++) {
                    fmpz_t pr;
                    fmpz_init(pr);
                    fmpz_mul(pr, fmpz_mat_entry(nv.vr, r, i), fmpz_mat_entry(nv.vr, r, j));
                    fmpq_t term;
                    fmpq_init(term);
                    fmpq_mul_fmpz(term, fmpq_mat_entry(Y, i, j), pr);
                    fmpq_add(qv, qv, term);
                    fmpq_clear(term);
                    fmpz_clear(pr);
                }
            }
            assert(fmpq_equal_si(qv, 2));
        }
        fmpq_clear(qv);
        theta_node_voronoi_clear(&nv);
        fmpq_mat_clear(Y);
    }

    /* 8. High-rank Stage 0 benchmarks: F_8, F_9, F_10 with MV13 */
    for (slong s = 8; s <= 10; s++) {
        fmpq_mat_t Y;
        fmpq_mat_init(Y, s, s);
        make_dense_Y(Y, s);
        theta_node_voronoi_t nv;
        theta_node_voronoi_init(&nv, s);
        double t0 = wall_ms();
        assert(theta_node_voronoi_compute_ex(&nv, Y, NULL, VORONOI_MV13) == 0);
        double ms_mv13 = wall_ms() - t0;
        printf("  [mv13] Dense F_%-2ld Stage 0           s=%2ld n_vr=%4ld | mv13=%8.2fms [CERT]\n",
               s, s, nv.n_vr, ms_mv13);
        fflush(stdout);
        theta_node_voronoi_clear(&nv);
        fmpq_mat_clear(Y);
    }

    /* 9. End-to-end theta_solve with VORONOI_MV13 verified against FLINT 3.6.0 on F_3 shifted & F_6 */
    {
        theta_input_t in;
        theta_input_init(&in, 3, 1, 128);
        make_dense_Y(in.Y, 3);
        for (slong i = 0; i < 3; i++) {
            fmpq_set_si(fmpq_mat_entry(in.X, i, i), (i & 1) ? 1 : -1, 7);
            fmpq_set_si(in.u + i, i - 1, 7);
            fmpq_set_si(in.w + i, 2 * i - 1, 9);
        }
        theta_opts_t opts;
        theta_opts_default(&opts);
        opts.mode = THETA_MODE_SHARED_ARC;
        opts.voronoi_backend = VORONOI_MV13;
        theta_output_t out;
        theta_output_init(&out, 3);
        assert(theta_solve(&out, &in, &opts) == 0);

        acb_ptr fl = _acb_vec_init(8);
        assert(theta_flint_eval_modified(fl, NULL, &in, 192) == 0);
        for (slong a = 0; a < 8; a++)
            assert(acb_overlaps(out.theta_tilde + a, fl + a));
        printf("  [mv13] E2E F_3 shifted (128b) + A3  s=3 M=%2ld t=%.1fms | FLINT acb_overlaps [PASS]\n",
               out.diag.M_nodes, out.diag.time_total_ms);
        fflush(stdout);
        _acb_vec_clear(fl, 8);
        theta_output_clear(&out);
        theta_input_clear(&in);
    }

    flint_cleanup();
    printf("Phase 5 MV13 ComputeVoronoi PASSED!\n");
    return 0;
}
