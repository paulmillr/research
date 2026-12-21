#define _POSIX_C_SOURCE 200809L
#include "theta_solver.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <flint/arf.h>
#include <flint/fmpq_vec.h>

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static double max_acb_diff(acb_srcptr a, acb_srcptr b, slong n, slong prec)
{
    acb_t d; arb_t r;
    acb_init(d); arb_init(r);
    double mx = 0.0;
    for (slong i = 0; i < n; i++) {
        acb_sub(d, a + i, b + i, prec);
        acb_abs(r, d, prec);
        double v = arf_get_d(arb_midref(r), ARF_RND_UP);
        if (v > mx) mx = v;
    }
    acb_clear(d); arb_clear(r);
    return mx;
}

/* Build E_8 Gram matrix (exact integer even unimodular root lattice, lam1^2 = 2) */
static void make_e8_gram(fmpq_mat_t Y)
{
    static const slong E8[8][8] = {
        { 2,-1, 0, 0, 0, 0, 0, 0},
        {-1, 2,-1, 0, 0, 0, 0, 0},
        { 0,-1, 2,-1, 0, 0, 0, 0},
        { 0, 0,-1, 2,-1, 0, 0, 0},
        { 0, 0, 0,-1, 2,-1, 0,-1},
        { 0, 0, 0, 0,-1, 2,-1, 0},
        { 0, 0, 0, 0, 0,-1, 2, 0},
        { 0, 0, 0, 0,-1, 0, 0, 2}
    };
    for (slong i = 0; i < 8; i++)
        for (slong j = 0; j < 8; j++)
            fmpq_set_si(fmpq_mat_entry(Y, i, j), E8[i][j], 1);
}

/* Build D_s checkerboard root lattice Gram matrix (lam1^2 = 2) */
static void make_ds_gram(fmpq_mat_t Y, slong s)
{
    /* Basis of D_s: e_0 + e_1, e_0 - e_1, e_1 - e_2, ..., e_{s-2} - e_{s-1} */
    fmpq_mat_zero(Y);
    for (slong i = 0; i < s; i++)
        fmpq_set_si(fmpq_mat_entry(Y, i, i), 2, 1);
    if (s >= 3) {
        fmpq_set_si(fmpq_mat_entry(Y, 0, 2), 1, 1);
        fmpq_set_si(fmpq_mat_entry(Y, 2, 0), 1, 1);
        fmpq_set_si(fmpq_mat_entry(Y, 1, 2), -1, 1);
        fmpq_set_si(fmpq_mat_entry(Y, 2, 1), -1, 1);
    }
    for (slong i = 2; i + 1 < s; i++) {
        fmpq_set_si(fmpq_mat_entry(Y, i, i + 1), -1, 1);
        fmpq_set_si(fmpq_mat_entry(Y, i + 1, i), -1, 1);
    }
}

/* Build sheared smooth-spectrum Gram matrix Y = R^T * diag((1 + delta_num/delta_den)^i) * R */
static void make_sheared_smooth_gram(fmpq_mat_t Y, slong s, slong delta_num, slong delta_den)
{
    fmpq_mat_t R, D, Rt;
    fmpq_mat_init(R, s, s);
    fmpq_mat_init(D, s, s);
    fmpq_mat_init(Rt, s, s);

    fmpq_t ratio, dcur;
    fmpq_init(ratio); fmpq_init(dcur);
    fmpq_set_si(ratio, delta_den + delta_num, delta_den);
    fmpq_one(dcur);

    for (slong i = 0; i < s; i++) {
        fmpq_set_si(fmpq_mat_entry(R, i, i), 1, 1);
        fmpq_set(fmpq_mat_entry(D, i, i), dcur);
        fmpq_mul(dcur, dcur, ratio);
        for (slong j = i + 1; j < s; j++) {
            slong num = ((i + j) % 2 == 0) ? 1 : -1;
            slong den = 4 + (j - i);
            fmpq_set_si(fmpq_mat_entry(R, i, j), num, den);
        }
    }
    fmpq_mat_transpose(Rt, R);
    fmpq_mat_t DR;
    fmpq_mat_init(DR, s, s);
    fmpq_mat_mul(DR, D, R);
    fmpq_mat_mul(Y, Rt, DR);

    fmpq_mat_clear(DR); fmpq_mat_clear(R); fmpq_mat_clear(D); fmpq_mat_clear(Rt);
    fmpq_clear(ratio); fmpq_clear(dcur);
}

/* Build dense F_s Gram matrix */
static void make_dense_fs_gram(fmpq_mat_t Y, slong s)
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

/* Exact overlap verification of BOTH 3-Band 2D-Bucketed FWHT and Sorted-d_a Tropical-Slack Sparse
 * against exact Zero-exp ldexp across real & complex scales, shifted & unshifted. */
static void verify_sub2s_case(
    const char *label,
    const fmpq_mat_t Y,
    int shifted,
    double tau_re,
    double tau_im,
    slong prec,
    int test_bucket_fwht)
{
    const slong s = fmpq_mat_nrows(Y);
    const slong n_cosets = WORD(1) << s;

    fmpq *t_vec = NULL;
    if (shifted) {
        t_vec = _fmpq_vec_init(s);
        for (slong i = 0; i < s; i++)
            fmpq_set_si(t_vec + i, (i % 3) - 1, 7);
    }

    theta_node_voronoi_t nv;
    theta_node_voronoi_init(&nv, s);
    assert(theta_node_voronoi_compute_ex(&nv, Y, t_vec, VORONOI_MV13) == 0);

    theta_rng_t rng;
    theta_rng_seed(&rng, 0x20260000ULL ^ (uint64_t)s ^ ((uint64_t)shifted << 16));
    acb_ptr g0 = _acb_vec_init(n_cosets);
    acb_ptr gz = shifted ? _acb_vec_init(n_cosets) : NULL;
    for (slong c = 0; c < n_cosets; c++) {
        acb_set_d_d(g0 + c, 1.0 + 0.3 * theta_rng_gauss(&rng), 0.3 * theta_rng_gauss(&rng));
        if (shifted)
            acb_set_d_d(gz + c, 1.0 + 0.3 * theta_rng_gauss(&rng), 0.3 * theta_rng_gauss(&rng));
    }

    acb_t tau_c;
    acb_init(tau_c);
    acb_set_d_d(tau_c, tau_re, tau_im);

    acb_ptr G_ld  = _acb_vec_init(n_cosets);
    acb_ptr G_sp  = _acb_vec_init(n_cosets);
    acb_ptr G_bkt = test_bucket_fwht ? _acb_vec_init(n_cosets) : NULL;

    theta_doubling_stats_t st_ld = {0, 0, 0}, st_sp = {0, 0, 0}, st_bkt = {0, 0, 0};
    theta_sub2s_metrics_t m_sp, m_bkt;
    memset(&m_sp, 0, sizeof(m_sp));
    memset(&m_bkt, 0, sizeof(m_bkt));

    double t0 = now_ms();
    assert(theta_doubling_ldexp_batch(G_ld, g0, gz, nv.d0, shifted ? nv.dz : NULL, tau_c, s, 1, prec, &st_ld) == 0);
    double ms_ld = now_ms() - t0;

    t0 = now_ms();
    assert(theta_doubling_tropical_sparse_batch(G_sp, g0, gz, nv.d0, shifted ? nv.dz : NULL, tau_c, s, 1, prec, &st_sp, &m_sp) == 0);
    double ms_sp = now_ms() - t0;
    assert(st_sp.max_delta_exp <= 0);

    double err_sp = max_acb_diff(G_ld, G_sp, n_cosets, prec);
    for (slong a = 0; a < n_cosets; a++)
        assert(acb_overlaps(G_ld + a, G_sp + a));
    assert(err_sp < ldexp(1.0, -(int)(prec - 16)));

    double ms_bkt = -1.0, err_bkt = -1.0;
    if (test_bucket_fwht) {
        t0 = now_ms();
        int rcb = theta_doubling_bucket_fwht_batch(G_bkt, g0, gz, nv.d0, shifted ? nv.dz : NULL, tau_c, s, 1, prec, &st_bkt, &m_bkt);
        ms_bkt = now_ms() - t0;
        assert(rcb == 0);
        err_bkt = max_acb_diff(G_ld, G_bkt, n_cosets, prec);
        for (slong a = 0; a < n_cosets; a++)
            assert(acb_overlaps(G_ld + a, G_bkt + a));
        assert(err_bkt < ldexp(1.0, -(int)(prec - 16)));
    }

    double k_surv = log2((double)m_sp.surviving_pairs) / (double)s;
    double k_vis  = log2((double)m_sp.visited_pairs) / (double)s;

    printf("  [verify] %-26s s=%2ld tau=%6.1f | ld=%.2fms sp=%.2fms (k_s=%.3f k_v=%.3f err=%.1e)",
           label, s, tau_re, ms_ld, ms_sp, k_surv, k_vis, err_sp);
    if (test_bucket_fwht)
        printf(" | bkt=%.2fms (L=%ld/%ld err=%.1e)", ms_bkt, m_bkt.L_pop, m_bkt.L_buckets, err_bkt);
    printf(" [PASS]\n");
    fflush(stdout);

    acb_clear(tau_c);
    _acb_vec_clear(g0, n_cosets);
    if (gz) _acb_vec_clear(gz, n_cosets);
    _acb_vec_clear(G_ld, n_cosets);
    _acb_vec_clear(G_sp, n_cosets);
    if (G_bkt) _acb_vec_clear(G_bkt, n_cosets);
    theta_node_voronoi_clear(&nv);
    if (t_vec) _fmpq_vec_clear(t_vec, s);
}

/* Empirical scaling sweep measuring exact k_surv, k_vis, and wall-clock speedup of
 * Tropical-Slack Sparse & 3-Band 2D-Bucketed FWHT vs Dense Zero-exp ldexp across s = 6..s_max */
static void run_scaling_sweep(const char *family_name, int family_kind, slong s_max, double tau_re, slong prec)
{
    printf("\n--- Empirical Sub-2^{2s} Scaling Sweep: %s (tau=%.1f, prec=%ld) ---\n",
           family_name, tau_re, prec);
    printf("  %2s | %8s | %8s | %8s | %7s | %7s | %6s | %6s | %5s | %8s\n",
           "s", "ldexp", "sparse", "bktFWHT", "sp/ld", "bkt/ld", "k_surv", "k_vis", "L_pop", "N_surv");

    for (slong s = 6; s <= s_max; s++) {
        const slong n_cosets = WORD(1) << s;
        fmpq_mat_t Y;
        fmpq_mat_init(Y, s, s);
        if (family_kind == 0) make_dense_fs_gram(Y, s);
        else if (family_kind == 1) make_sheared_smooth_gram(Y, s, 1, 4); /* delta = 0.25 */
        else make_ds_gram(Y, s);

        theta_node_voronoi_t nv;
        theta_node_voronoi_init(&nv, s);
        assert(theta_node_voronoi_compute_ex(&nv, Y, NULL, VORONOI_MV13) == 0);

        theta_rng_t rng;
        theta_rng_seed(&rng, 0x77770000ULL ^ (uint64_t)s);
        acb_ptr g0 = _acb_vec_init(n_cosets);
        for (slong c = 0; c < n_cosets; c++)
            acb_set_d_d(g0 + c, 1.0 + 0.2 * theta_rng_gauss(&rng), 0.2 * theta_rng_gauss(&rng));

        acb_t tau_c;
        acb_init(tau_c);
        acb_set_d_d(tau_c, tau_re, 0.05 * tau_re);

        acb_ptr G_ld  = _acb_vec_init(n_cosets);
        acb_ptr G_sp  = _acb_vec_init(n_cosets);
        acb_ptr G_bkt = _acb_vec_init(n_cosets);
        theta_doubling_stats_t st_ld = {0, 0, 0}, st_sp = {0, 0, 0}, st_bkt = {0, 0, 0};
        theta_sub2s_metrics_t m_sp, m_bkt;
        memset(&m_sp, 0, sizeof(m_sp));
        memset(&m_bkt, 0, sizeof(m_bkt));

        int reps = (s <= 8) ? 5 : ((s <= 10) ? 3 : 1);

        /* Warmup + timed runs */
        assert(theta_doubling_ldexp_batch(G_ld, g0, NULL, nv.d0, NULL, tau_c, s, 1, prec, &st_ld) == 0);
        double t0 = now_ms();
        for (int r = 0; r < reps; r++)
            assert(theta_doubling_ldexp_batch(G_ld, g0, NULL, nv.d0, NULL, tau_c, s, 1, prec, &st_ld) == 0);
        double ms_ld = (now_ms() - t0) / (double)reps;

        assert(theta_doubling_tropical_sparse_batch(G_sp, g0, NULL, nv.d0, NULL, tau_c, s, 1, prec, &st_sp, &m_sp) == 0);
        t0 = now_ms();
        for (int r = 0; r < reps; r++)
            assert(theta_doubling_tropical_sparse_batch(G_sp, g0, NULL, nv.d0, NULL, tau_c, s, 1, prec, &st_sp, &m_sp) == 0);
        double ms_sp = (now_ms() - t0) / (double)reps;

        for (slong a = 0; a < n_cosets; a++)
            assert(acb_overlaps(G_ld + a, G_sp + a));

        int rcb = theta_doubling_bucket_fwht_batch(G_bkt, g0, NULL, nv.d0, NULL, tau_c, s, 1, prec, &st_bkt, &m_bkt);
        double ms_bkt = -1.0;
        if (rcb == 0) {
            t0 = now_ms();
            for (int r = 0; r < reps; r++)
                assert(theta_doubling_bucket_fwht_batch(G_bkt, g0, NULL, nv.d0, NULL, tau_c, s, 1, prec, &st_bkt, &m_bkt) == 0);
            ms_bkt = (now_ms() - t0) / (double)reps;
            for (slong a = 0; a < n_cosets; a++)
                assert(acb_overlaps(G_ld + a, G_bkt + a));
        }

        double k_surv = log2((double)m_sp.surviving_pairs) / (double)s;
        double k_vis  = log2((double)m_sp.visited_pairs) / (double)s;
        if (rcb == 0) {
            printf("  %2ld | %6.2fms | %6.2fms | %6.2fms | %6.2fx | %6.2fx | %.4f | %.4f | %5ld | %8lld\n",
                   s, ms_ld, ms_sp, ms_bkt, ms_ld / ms_sp, ms_ld / ms_bkt, k_surv, k_vis,
                   m_bkt.L_pop, (long long)m_sp.surviving_pairs);
        } else {
            printf("  %2ld | %6.2fms | %6.2fms |      --- | %6.2fx |     --- | %.4f | %.4f |   --- | %8lld\n",
                   s, ms_ld, ms_sp, ms_ld / ms_sp, k_surv, k_vis,
                   (long long)m_sp.surviving_pairs);
        }
        fflush(stdout);

        acb_clear(tau_c);
        _acb_vec_clear(g0, n_cosets);
        _acb_vec_clear(G_ld, n_cosets);
        _acb_vec_clear(G_sp, n_cosets);
        _acb_vec_clear(G_bkt, n_cosets);
        theta_node_voronoi_clear(&nv);
        fmpq_mat_clear(Y);
    }
}

int main(void)
{
    printf("Certified Sub-2^{2s} Doubling (3-Band 2D-Bucketed FWHT & Tropical-Slack Sparse) Tests\n");

    /* 1. F_4 shifted complex scale (256b) */
    {
        fmpq_mat_t Y;
        fmpq_mat_init(Y, 4, 4);
        make_dense_fs_gram(Y, 4);
        verify_sub2s_case("F_4 shifted complex", Y, 1, 8.0, 1.2, 256, 1);
        fmpq_mat_clear(Y);
    }

    /* 2. Sheared smooth-spectrum s=6 (delta=0.25), unshifted & shifted, multi-bucket */
    {
        fmpq_mat_t Y;
        fmpq_mat_init(Y, 6, 6);
        make_sheared_smooth_gram(Y, 6, 1, 4);
        verify_sub2s_case("ShearedSmooth s=6 unsh", Y, 0, 24.0, 3.0, 128, 1);
        verify_sub2s_case("ShearedSmooth s=6 shft", Y, 1, 24.0, 3.0, 128, 1);
        /* High tau forcing L_pop > 24 to exercise the true 1D-FFT bucket-axis path! */
        verify_sub2s_case("ShearedSmooth s=6 2D-FFT", Y, 0, 600.0, 15.0, 96, 1);
        fmpq_mat_clear(Y);
    }

    /* 3. E_8 root lattice (s=8, 256 cosets): low-tau + high-tau exact zero-slack N_0 = 8,071! */
    {
        fmpq_mat_t Y;
        fmpq_mat_init(Y, 8, 8);
        make_e8_gram(Y);
        verify_sub2s_case("E_8 root lattice low-tau", Y, 0, 4.0, 0.5, 128, 1);
        verify_sub2s_case("E_8 root lattice hi-tau", Y, 0, 512.0, 10.0, 128, 1);
        fmpq_mat_clear(Y);
    }

    /* 4. D_8 checkerboard root lattice (s=8) shifted & unshifted */
    {
        fmpq_mat_t Y;
        fmpq_mat_init(Y, 8, 8);
        make_ds_gram(Y, 8);
        verify_sub2s_case("D_8 unshifted hi-tau", Y, 0, 256.0, 5.0, 128, 1);
        verify_sub2s_case("D_8 shifted mid-tau", Y, 1, 32.0, 2.0, 128, 1);
        fmpq_mat_clear(Y);
    }

    /* 5. Empirical sub-2^{2s} scaling sweeps across s = 6..12 */
    run_scaling_sweep("Dense F_s (high-tau sparse)", 0, 11, 512.0, 128);
    run_scaling_sweep("Sheared Smooth delta=0.25 (2D-FWHT)", 1, 11, 16.0, 128);
    run_scaling_sweep("D_s Checkerboard (high-tau sparse)", 2, 12, 512.0, 128);
    run_scaling_sweep("D_s Checkerboard (mid-tau 2D-FWHT)", 2, 12, 16.0, 128);

    flint_cleanup();
    printf("\nCertified Sub-2^{2s} Doubling Tests & Scaling Sweeps PASSED!\n");
    return 0;
}
