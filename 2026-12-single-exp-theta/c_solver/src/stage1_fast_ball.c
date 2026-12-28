#define _POSIX_C_SOURCE 200809L
#include "stage1_fast_ball.h"

#if defined(__FAST_MATH__)
#error "stage1_fast_ball.c requires strict IEEE-754 arithmetic (do not compile with -ffast-math)"
#endif

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <flint/arf.h>
#include <flint/mag.h>

/* Floating-Point & libm Certification Contract:
 *   This fast Stage-1 path assumes IEEE-754 binary64 round-to-nearest-even
 *   arithmetic (no -ffast-math) and a standard C math library whose exp(x)
 *   for |x| <= 2.1 and sin(x)/cos(x) for |x| <= pi have error <= 1 ULP
 *   (<= 2.22e-16; satisfied by glibc >= 2.27 and musl libm; fixed allowances
 *   4.5e-16 and 8.0e-16 provide > 2x ULP headroom). Setting the environment
 *   variable THETA_STAGE1_PURE_ARB=1 disables this fast path completely so
 *   Stage 1 executes exclusively in FLINT/Arb arbitrary-precision balls. */
static int s1_pure_arb_forced(void)
{
    const char *v = getenv("THETA_STAGE1_PURE_ARB");
    return (v != NULL && v[0] != '\0' && v[0] != '0');
}

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__AVX512F__)
#include <immintrin.h>
_Static_assert(sizeof(slong) == 8, "64-bit slong required for AVX-512 epi64 loads");
#endif

/* ============================================================================
 * Memory Allocation (64-Byte Aligned for AVX-512 Cache-Line XOR Shuffles)
 * ============================================================================ */

static double *s1_alloc_aligned_d(slong n)
{
    if (n <= 0) return NULL;
    size_t bytes = (size_t)n * sizeof(double);
    if (bytes < 64) bytes = 64;
    void *ptr = NULL;
    if (posix_memalign(&ptr, 64, bytes) != 0)
        return NULL;
    return (double *)ptr;
}


/* Underflow/overflow-safe Euclidean norm with inline vsqrtsd fast path (zero PLT overhead). */
static inline double s1_hypot(double x, double y)
{
    double ax = fabs(x), ay = fabs(y);
    double mx = (ax >= ay) ? ax : ay;
    if (__builtin_expect(mx >= 1e-140 && mx <= 1e140, 1))
        return sqrt(x * x + y * y);
    return hypot(x, y);
}

void s1_dball_ws_init(s1_dball_ws_t *ws, slong n_cosets, int is_shifted)
{
    s1_dball_ws_init_full(ws, n_cosets, 0, is_shifted);
}

void s1_dball_ws_init_full(s1_dball_ws_t *ws, slong n_cosets, slong J_cap, int is_shifted)
{
    memset(ws, 0, sizeof(*ws));
    if (s1_pure_arb_forced()) return;
    if (n_cosets < 8 || J_cap < 0) return;
    if (J_cap > 0 && n_cosets > WORD_MAX / J_cap) return;
    ws->n_cap      = n_cosets;
    ws->J_cap      = J_cap;
    ws->is_shifted = is_shifted;
    ws->u0_re      = s1_alloc_aligned_d(n_cosets);
    ws->u0_im      = s1_alloc_aligned_d(n_cosets);
    ws->u0_abs     = s1_alloc_aligned_d(n_cosets);
    ws->u0_rad     = s1_alloc_aligned_d(n_cosets);
    ws->fw_re0     = s1_alloc_aligned_d(n_cosets);
    ws->fw_im0     = s1_alloc_aligned_d(n_cosets);
    ws->suf_sq_g0  = s1_alloc_aligned_d(n_cosets);
    int ok = (ws->u0_re && ws->u0_im && ws->u0_abs && ws->u0_rad &&
              ws->fw_re0 && ws->fw_im0 && ws->suf_sq_g0);
    if (ok && n_cosets >= 65536) {
        slong max_nblk = n_cosets >> 8;
        ws->bkt_c   = (slong *)malloc((size_t)n_cosets * sizeof(slong));
        ws->bkt_i   = (slong *)malloc((size_t)n_cosets * sizeof(slong));
        ws->bkt_off = (slong *)malloc((size_t)(max_nblk + 1) * sizeof(slong));
        ws->bkt_cur = (slong *)malloc((size_t)max_nblk * sizeof(slong));
        ok = (ws->bkt_c && ws->bkt_i && ws->bkt_off && ws->bkt_cur);
    }
    if (ok && is_shifted) {
        ws->uz_re  = s1_alloc_aligned_d(n_cosets);
        ws->uz_im  = s1_alloc_aligned_d(n_cosets);
        ws->uz_abs = s1_alloc_aligned_d(n_cosets);
        ws->uz_rad = s1_alloc_aligned_d(n_cosets);
        ws->fw_rez = s1_alloc_aligned_d(n_cosets);
        ws->fw_imz = s1_alloc_aligned_d(n_cosets);
        ok = (ws->uz_re && ws->uz_im && ws->uz_abs && ws->uz_rad && ws->fw_rez && ws->fw_imz);
    }
    int full_ok = 0;
    if (ok && J_cap > 0) {
        slong tot = J_cap * n_cosets;
        ws->e0_lvl      = (slong *)malloc((size_t)tot * sizeof(slong));
        ws->m0_re_lvl   = s1_alloc_aligned_d(tot);
        ws->m0_im_lvl   = s1_alloc_aligned_d(tot);
        ws->m0_rad_lvl  = s1_alloc_aligned_d(tot);
        ws->im0_re_lvl  = s1_alloc_aligned_d(tot);
        ws->im0_im_lvl  = s1_alloc_aligned_d(tot);
        ws->im0_rad_lvl = s1_alloc_aligned_d(tot);
        ws->cur0_re     = s1_alloc_aligned_d(n_cosets);
        ws->cur0_im     = s1_alloc_aligned_d(n_cosets);
        ws->cur0_rad    = s1_alloc_aligned_d(n_cosets);
        ws->G0_re       = s1_alloc_aligned_d(n_cosets);
        ws->G0_im       = s1_alloc_aligned_d(n_cosets);
        ws->G0_rad      = s1_alloc_aligned_d(n_cosets);
        ws->D_inc_0     = s1_alloc_aligned_d(tot);
        ws->D_dr_0      = s1_alloc_aligned_d(tot);
        ws->D_di_0      = s1_alloc_aligned_d(tot);
        ws->D_drad_0    = s1_alloc_aligned_d(tot);
        full_ok = (ws->e0_lvl && ws->m0_re_lvl && ws->m0_im_lvl && ws->m0_rad_lvl &&
                   ws->im0_re_lvl && ws->im0_im_lvl && ws->im0_rad_lvl &&
                   ws->cur0_re && ws->cur0_im && ws->cur0_rad &&
                   ws->G0_re && ws->G0_im && ws->G0_rad &&
                   ws->D_inc_0 && ws->D_dr_0 && ws->D_di_0 && ws->D_drad_0);
        if (full_ok && is_shifted) {
            ws->ez_lvl      = (slong *)malloc((size_t)tot * sizeof(slong));
            ws->mz_re_lvl   = s1_alloc_aligned_d(tot);
            ws->mz_im_lvl   = s1_alloc_aligned_d(tot);
            ws->mz_rad_lvl  = s1_alloc_aligned_d(tot);
            ws->imz_re_lvl  = s1_alloc_aligned_d(tot);
            ws->imz_im_lvl  = s1_alloc_aligned_d(tot);
            ws->imz_rad_lvl = s1_alloc_aligned_d(tot);
            ws->curz_re     = s1_alloc_aligned_d(n_cosets);
            ws->curz_im     = s1_alloc_aligned_d(n_cosets);
            ws->curz_rad    = s1_alloc_aligned_d(n_cosets);
            ws->Gz_re       = s1_alloc_aligned_d(n_cosets);
            ws->Gz_im       = s1_alloc_aligned_d(n_cosets);
            ws->Gz_rad      = s1_alloc_aligned_d(n_cosets);
            ws->D_inc_z     = s1_alloc_aligned_d(tot);
            ws->D_dr_z      = s1_alloc_aligned_d(tot);
            ws->D_di_z      = s1_alloc_aligned_d(tot);
            ws->D_drad_z    = s1_alloc_aligned_d(tot);
            full_ok = (ws->ez_lvl && ws->mz_re_lvl && ws->mz_im_lvl && ws->mz_rad_lvl &&
                       ws->imz_re_lvl && ws->imz_im_lvl && ws->imz_rad_lvl &&
                       ws->curz_re && ws->curz_im && ws->curz_rad &&
                       ws->Gz_re && ws->Gz_im && ws->Gz_rad &&
                       ws->D_inc_z && ws->D_dr_z && ws->D_di_z && ws->D_drad_z);
        }
        if (!full_ok) ok = 0;
    }
    if (!ok) {
        s1_dball_ws_clear(ws);
        return;
    }
    ws->valid = 1;
    ws->full_valid = full_ok;
}

void s1_dball_ws_clear(s1_dball_ws_t *ws)
{
    free(ws->e0_lvl);     free(ws->m0_re_lvl);  free(ws->m0_im_lvl);  free(ws->m0_rad_lvl);
    free(ws->im0_re_lvl); free(ws->im0_im_lvl); free(ws->im0_rad_lvl);
    free(ws->ez_lvl);     free(ws->mz_re_lvl);  free(ws->mz_im_lvl);  free(ws->mz_rad_lvl);
    free(ws->imz_re_lvl); free(ws->imz_im_lvl); free(ws->imz_rad_lvl);
    free(ws->cur0_re);    free(ws->cur0_im);    free(ws->cur0_rad);
    free(ws->curz_re);    free(ws->curz_im);    free(ws->curz_rad);
    free(ws->G0_re);      free(ws->G0_im);      free(ws->G0_rad);
    free(ws->Gz_re);      free(ws->Gz_im);      free(ws->Gz_rad);
    free(ws->u0_re);      free(ws->u0_im);      free(ws->u0_abs);     free(ws->u0_rad);
    free(ws->uz_re);      free(ws->uz_im);      free(ws->uz_abs);     free(ws->uz_rad);
    free(ws->fw_re0);     free(ws->fw_im0);     free(ws->fw_rez);     free(ws->fw_imz);
    free(ws->suf_sq_g0);  free(ws->D_inc_0);    free(ws->D_inc_z);
    free(ws->D_dr_0);     free(ws->D_di_0);     free(ws->D_drad_0);
    free(ws->D_dr_z);     free(ws->D_di_z);     free(ws->D_drad_z);
    free(ws->bkt_c);      free(ws->bkt_i);      free(ws->bkt_off);    free(ws->bkt_cur);
    memset(ws, 0, sizeof(*ws));
}

/* ============================================================================
 * Tight Per-Coset Euclidean acb_t -> IEEE-754 Double-Ball Unpacker
 *
 * For every coset c, computes:
 *   ur[c], ui[c]  : IEEE-754 midpoint (rounded to nearest)
 *   uabs[c]       : certified upper bound on |ur[c] + i*ui[c]|_2
 *   urad[c]       : certified Euclidean ball radius |u[c] - (ur[c] + i*ui[c])|_2
 *
 * Exact Euclidean complex ball product identity (ZERO sqrt(2) inflation per level!):
 *   |u[p]*u[q] - tilde_u[p]*tilde_u[q]|_2 <= uabs[p]*urad[q] + urad[p]*(uabs[q] + urad[q])
 * and by Cauchy-Schwarz, IEEE-754 complex mul rounding per component is
 *   <= 2.01 * 2^{-53} * uabs[p] * uabs[q] + 4 * eta.
 * ============================================================================ */

static int s1_unpack_acb_to_dball(
    double *ur,
    double *ui,
    double *uabs,
    double *urad,
    double *M_max_out,
    acb_srcptr u,
    slong n)
{
    double M_max = 0.0;
    const double lim = 1e54; /* < 2^180: products <= 2^362 << 2^1023, zero overflow */

    for (slong c = 0; c < n; c++) {
        if (!acb_is_finite(u + c))
            return 0;
        const arb_struct *re = acb_realref(u + c);
        const arb_struct *im = acb_imagref(u + c);

        double xr = arf_get_d(arb_midref(re), ARF_RND_NEAR);
        double xi = arf_get_d(arb_midref(im), ARF_RND_NEAR);
        if (!isfinite(xr) || !isfinite(xi) || fabs(xr) > lim || fabs(xi) > lim)
            return 0;

        /* mag_get_d rounds UP rigorously in FLINT.
         * arf_get_d(..., ARF_RND_NEAR) rounding error <= 2^{-53}*|x| + 2^{-1074}. */
        double rr_in = mag_get_d(arb_radref(re));
        double ri_in = mag_get_d(arb_radref(im));
        if (!isfinite(rr_in) || !isfinite(ri_in) || rr_in > lim || ri_in > lim)
            return 0;

        double rr = rr_in * 1.000001 + fabs(xr) * 1.12e-16 + 1e-300;
        double ri = ri_in * 1.000001 + fabs(xi) * 1.12e-16 + 1e-300;
        /* Tight Euclidean upper bounds (exact sqrt * (1 + 2e-15)) */
        double ac = s1_hypot(xr, xi) * 1.000001;
        double rc = s1_hypot(rr, ri) * 1.000001;
        double mc = ac + rc;

        ur[c]   = xr;
        ui[c]   = xi;
        uabs[c] = ac;
        urad[c] = rc;
        if (mc > M_max) M_max = mc;
    }

    if (!isfinite(M_max))
        return 0;
    *M_max_out = M_max;
    return 1;
}

static inline double s1_pow2_exact(slong k)
{
    if (k < -1022) return 0.0;
    if (k > 1023) return INFINITY;
    union {
        uint64_t u;
        double d;
    } v;
    v.u = ((uint64_t)(k + 1023)) << 52;
    return v.d;
}

static inline uint64_t s1_ord0_signature(const slong *ord0, slong n)
{
    uint64_t h = 14695981039346656037ULL ^ (uint64_t)n;
    slong stride = (n > 64) ? (n / 32) : 1;
    for (slong i = 0; i < n; i += stride) {
        h ^= (uint64_t)ord0[i] + 0x9e3779b97f4a7c15ULL;
        h *= 1099511628211ULL;
    }
    if (n > 0) {
        h ^= (uint64_t)ord0[n - 1];
        h *= 1099511628211ULL;
    }
    return h;
}

static inline slong s1_lower_bound_d(const double *d_lb_ord, slong n, double thresh)
{
    slong lo = 0, hi = n;
    while (lo < hi) {
        slong mid = lo + ((hi - lo) >> 1);
        if (d_lb_ord[mid] <= thresh)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

/* ============================================================================
 * Kernel 1: Certified AVX-512 Double-Ball Unshifted Sparse XOR-Doubling
 *
 * Processes 8 aligned cosets a = base..base+7 simultaneously via 1-cycle
 * cache-line XOR shuffles with tight per-coset Euclidean ball propagation!
 * ============================================================================ */

int s1_fast_doubling_sparse_unshifted(
    acb_ptr G_out,
    acb_srcptr g0_in,
    acb_srcptr u0,
    acb_srcptr inv_m0,
    const slong *e0_si,
    const double *d0_lb,
    const double *d0_lb_ord,
    const double *d0_ub,
    const double *gap0_lb,
    const slong *ord0,
    const slong *rank0,
    mag_srcptr suf_mag_g0,
    const mag_t max_pair_tail,
    const mag_t cs_gap_tail,
    double eps_q,
    slong shift_bits,
    slong skip_de_thresh,
    slong n_cosets,
    slong P_pc,
    s1_dball_ws_t *dws,
    slong *max_de_out)
{
    if (P_pc > 64 || n_cosets < 8 || (n_cosets & 7) != 0 || dws == NULL || !dws->valid || dws->n_cap < n_cosets)
        return 0;

    double M_max = 0.0;
    if (!s1_unpack_acb_to_dball(dws->u0_re, dws->u0_im, dws->u0_abs, dws->u0_rad, &M_max, u0, n_cosets))
        return 0;

    const double *ur   = dws->u0_re;
    const double *ui   = dws->u0_im;
    const double *uabs = dws->u0_abs;
    const double *urad = dws->u0_rad;
    const slong fast_skip_de = (skip_de_thresh > -900) ? skip_de_thresh : -900;
    const double skip_de_unit = (M_max * M_max) * s1_pow2_exact(fast_skip_de) * 1.00001;
    if (!isfinite(skip_de_unit))
        return 0;

#if defined(__AVX512F__)
    static const int64_t perm_tbl[8][8] __attribute__((aligned(64))) = {
        {0, 1, 2, 3, 4, 5, 6, 7},
        {1, 0, 3, 2, 5, 4, 7, 6},
        {2, 3, 0, 1, 6, 7, 4, 5},
        {3, 2, 1, 0, 7, 6, 5, 4},
        {4, 5, 6, 7, 0, 1, 2, 3},
        {5, 4, 7, 6, 1, 0, 3, 2},
        {6, 7, 4, 5, 2, 3, 0, 1},
        {7, 6, 5, 4, 3, 2, 1, 0}
    };
#endif

    int fallback = 0;
    slong global_max_de = -1000000000L;

    #pragma omp parallel if (!omp_in_parallel() && n_cosets >= 256)
    {
        acb_t acc_acb;
        mag_t neg_err, tmag;
        acb_init(acc_acb);
        mag_init(neg_err);
        mag_init(tmag);
        slong loc_max_de = -1000000000L;

        #pragma omp for schedule(dynamic, 4)
        for (slong base = 0; base < n_cosets; base += 8) {
            int fb_chk;
            #pragma omp atomic read
            fb_chk = fallback;
            if (fb_chk) continue;

            int any_non_collapse = 0;
            slong k_half_arr[8];
            double cut_arr[8];
            slong tile_k_half = 0;

            for (int r = 0; r < 8; r++) {
                slong a = base + r;
                if (gap0_lb != NULL && 0.5 * gap0_lb[a] > eps_q) {
                    k_half_arr[r] = 0;
                    cut_arr[r] = -1.0;
                    if (a == 0) {
                        acb_sqr(G_out + 0, g0_in + 0, P_pc);
                    } else {
                        acb_mul(G_out + a, g0_in + 0, g0_in + a, P_pc);
                        acb_mul_2exp_si(G_out + a, G_out + a, 1);
                    }
                    mag_add(arb_radref(acb_realref(G_out + a)), arb_radref(acb_realref(G_out + a)), cs_gap_tail);
                    mag_add(arb_radref(acb_imagref(G_out + a)), arb_radref(acb_imagref(G_out + a)), cs_gap_tail);
                    if (0 > loc_max_de) loc_max_de = 0;
                } else {
                    any_non_collapse = 1;
                    double cut_a = d0_ub[a] + eps_q;
                    double half_thresh = 0.5 * cut_a * (1.0 + 1e-11);
                    slong kh = s1_lower_bound_d(d0_lb_ord, n_cosets, half_thresh);
                    k_half_arr[r] = kh;
                    cut_arr[r] = cut_a;
                    if (kh > tile_k_half) tile_k_half = kh;
                }
            }
            if (!any_non_collapse) continue;

            double acc_re_arr[8]  __attribute__((aligned(64)));
            double acc_im_arr[8]  __attribute__((aligned(64)));
            double rad_acc_arr[8] __attribute__((aligned(64)));
            double mag_acc_arr[8] __attribute__((aligned(64)));
            int64_t term_cnt_arr[8]    __attribute__((aligned(64)));
            int64_t skip_cnt_arr[8]    __attribute__((aligned(64)));
            int64_t skip_de_cnt_arr[8] __attribute__((aligned(64)));
            int64_t max_de_arr[8]      __attribute__((aligned(64)));

#if defined(__AVX512F__)
            __m512d acc_re  = _mm512_setzero_pd();
            __m512d acc_im  = _mm512_setzero_pd();
            __m512d rad_acc = _mm512_setzero_pd();
            __m512d mag_acc = _mm512_setzero_pd();
            __m512i term_cnt_v    = _mm512_setzero_si512();
            __m512i skip_cnt_v    = _mm512_setzero_si512();
            __m512i skip_de_cnt_v = _mm512_setzero_si512();
            __m512i max_de_v      = _mm512_set1_epi64(-1000000000LL);

            __m512i kh_v    = _mm512_loadu_si512((const void *)k_half_arr);
            __m512d cut_v   = _mm512_loadu_pd(cut_arr);
            __m512i ea_v    = _mm512_loadu_si512((const void *)(e0_si + base));
            __m512i zero_i  = _mm512_set1_epi64(200LL);
            __m512i one_i   = _mm512_set1_epi64(1LL);
            __m512i fskip_v = _mm512_set1_epi64((long long)fast_skip_de);
            __m512i bias_v  = _mm512_set1_epi64(1023LL);
            __m512i sym_sh_v = (base == 0)
                ? _mm512_setr_epi64(0, 1, 1, 1, 1, 1, 1, 1)
                : _mm512_set1_epi64(1);
            __m512i sym_wt_v = (base == 0)
                ? _mm512_setr_epi64(1, 2, 2, 2, 2, 2, 2, 2)
                : _mm512_set1_epi64(2);

            __m512i perm_v[8];
            for (int r = 0; r < 8; r++)
                perm_v[r] = _mm512_load_si512((const void *)perm_tbl[r]);

            for (slong i = 0; i < tile_k_half; i++) {
                const slong c = ord0[i];
                const int c_low = (int)(c & 7);
                const slong blk = (c ^ base) & ~((slong)7);
                const __m512i pv = perm_v[c_low];

                __m512i i_v = _mm512_set1_epi64((long long)i);
                __mmask8 m_in = _mm512_cmpgt_epi64_mask(kh_v, i_v);

                __m512i ca_v  = _mm512_add_epi64(_mm512_set1_epi64((long long)blk), pv);
                __m512i rca_v = _mm512_permutexvar_epi64(pv, _mm512_loadu_si512((const void *)(rank0 + blk)));
                __mmask8 m_rk = _mm512_cmplt_epi64_mask(rca_v, kh_v);
                __mmask8 m_gt = _mm512_cmpgt_epi64_mask(_mm512_set1_epi64((long long)c), ca_v);
                __mmask8 m_visit = (__mmask8)(m_in & ~(m_rk & m_gt));
                if (!m_visit) continue;

                __m512d dc_v  = _mm512_set1_pd(d0_lb_ord[i]);
                __m512d dca_v = _mm512_permutexvar_pd(pv, _mm512_loadu_pd(d0_lb + blk));
                __mmask8 m_dead = _mm512_mask_cmp_pd_mask(m_visit, _mm512_add_pd(dc_v, dca_v), cut_v, _CMP_GT_OQ);
                if (m_dead)
                    skip_cnt_v = _mm512_mask_add_epi64(skip_cnt_v, m_dead, skip_cnt_v, sym_wt_v);

                __mmask8 m_alive = (__mmask8)(m_visit & ~m_dead);
                if (!m_alive) continue;

                __m512i eca_v = _mm512_permutexvar_epi64(pv, _mm512_loadu_si512((const void *)(e0_si + blk)));
                __m512i ec_v  = _mm512_set1_epi64((long long)e0_si[c]);
                __m512i de_v  = _mm512_sub_epi64(_mm512_add_epi64(eca_v, ec_v), ea_v);

                if (__builtin_expect(_mm512_mask_cmpgt_epi64_mask(m_alive, de_v, zero_i) != 0, 0)) {
                    #pragma omp atomic write
                    fallback = 1;
                    break;
                }
                max_de_v = _mm512_mask_max_epi64(max_de_v, m_alive, max_de_v, de_v);

                __mmask8 m_tiny = _mm512_mask_cmplt_epi64_mask(m_alive, de_v, fskip_v);
                if (m_tiny)
                    skip_de_cnt_v = _mm512_mask_add_epi64(skip_de_cnt_v, m_tiny, skip_de_cnt_v, sym_wt_v);

                __mmask8 m_do = (__mmask8)(m_alive & ~m_tiny);
                if (!m_do) continue;

                __m512i k_v = _mm512_add_epi64(de_v, sym_sh_v);
                __m512d scale_v = _mm512_castsi512_pd(
                    _mm512_slli_epi64(_mm512_maskz_add_epi64(m_do, k_v, bias_v), 52));

                __m512d ur_c  = _mm512_set1_pd(ur[c]);
                __m512d ui_c  = _mm512_set1_pd(ui[c]);
                __m512d ur_ca = _mm512_permutexvar_pd(pv, _mm512_load_pd(ur + blk));
                __m512d ui_ca = _mm512_permutexvar_pd(pv, _mm512_load_pd(ui + blk));

                __m512d pr = _mm512_fmsub_pd(ur_c, ur_ca, _mm512_mul_pd(ui_c, ui_ca));
                __m512d pi = _mm512_fmadd_pd(ur_c, ui_ca, _mm512_mul_pd(ui_c, ur_ca));

                acc_re = _mm512_mask3_fmadd_pd(scale_v, pr, acc_re, m_do);
                acc_im = _mm512_mask3_fmadd_pd(scale_v, pi, acc_im, m_do);

                /* Tight per-coset Euclidean ball propagation (matches Arb sharpness!):
                 *   r_term = a_c * r_ca + r_c * (a_ca + r_ca),   m_term = a_c * a_ca */
                __m512d a_c  = _mm512_set1_pd(uabs[c]);
                __m512d r_c  = _mm512_set1_pd(urad[c]);
                __m512d a_ca = _mm512_permutexvar_pd(pv, _mm512_load_pd(uabs + blk));
                __m512d r_ca = _mm512_permutexvar_pd(pv, _mm512_load_pd(urad + blk));

                __m512d r_term = _mm512_fmadd_pd(a_c, r_ca, _mm512_mul_pd(r_c, _mm512_add_pd(a_ca, r_ca)));
                __m512d m_term = _mm512_mul_pd(a_c, a_ca);
                rad_acc = _mm512_mask3_fmadd_pd(scale_v, r_term, rad_acc, m_do);
                mag_acc = _mm512_mask3_fmadd_pd(scale_v, m_term, mag_acc, m_do);
                term_cnt_v = _mm512_mask_add_epi64(term_cnt_v, m_do, term_cnt_v, one_i);
            }

            _mm512_store_pd(acc_re_arr,  acc_re);
            _mm512_store_pd(acc_im_arr,  acc_im);
            _mm512_store_pd(rad_acc_arr, rad_acc);
            _mm512_store_pd(mag_acc_arr, mag_acc);
            _mm512_store_si512((void *)term_cnt_arr,    term_cnt_v);
            _mm512_store_si512((void *)skip_cnt_arr,    skip_cnt_v);
            _mm512_store_si512((void *)skip_de_cnt_arr, skip_de_cnt_v);
            _mm512_store_si512((void *)max_de_arr,      max_de_v);
#else
            for (int r = 0; r < 8; r++) {
                acc_re_arr[r] = 0.0; acc_im_arr[r] = 0.0;
                rad_acc_arr[r] = 0.0; mag_acc_arr[r] = 0.0;
                term_cnt_arr[r] = 0; skip_cnt_arr[r] = 0;
                skip_de_cnt_arr[r] = 0; max_de_arr[r] = -1000000000LL;
            }
            for (int r = 0; r < 8; r++) {
                slong kh = k_half_arr[r];
                if (kh <= 0) continue;
                slong a = base + r;
                slong ea = e0_si[a];
                double cut_a = cut_arr[r];
                int sym_sh = (a == 0) ? 0 : 1;
                int sym_wt = (a == 0) ? 1 : 2;
                double ar = 0.0, ai = 0.0, ra = 0.0, ma = 0.0;
                int64_t tc = 0, sc = 0, sdc = 0, mde = -1000000000LL;
                for (slong i = 0; i < kh; i++) {
                    slong c = ord0[i];
                    slong ca = c ^ a;
                    if (rank0[ca] < kh && c > ca) continue;
                    if (d0_lb_ord[i] + d0_lb[ca] > cut_a) { sc += sym_wt; continue; }
                    slong de = e0_si[ca] + e0_si[c] - ea;
                    if (de > 200) {
                        #pragma omp atomic write
                        fallback = 1;
                        break;
                    }
                    if (de > mde) mde = de;
                    if (de < fast_skip_de) { sdc += sym_wt; continue; }
                    double scale = s1_pow2_exact(de + sym_sh);
                    double pr = ur[c] * ur[ca] - ui[c] * ui[ca];
                    double pi = ur[c] * ui[ca] + ui[c] * ur[ca];
                    ar += scale * pr;
                    ai += scale * pi;
                    ra += scale * (uabs[c] * urad[ca] + urad[c] * (uabs[ca] + urad[ca]));
                    ma += scale * (uabs[c] * uabs[ca]);
                    tc++;
                }
                acc_re_arr[r] = ar; acc_im_arr[r] = ai;
                rad_acc_arr[r] = ra; mag_acc_arr[r] = ma;
                term_cnt_arr[r] = tc; skip_cnt_arr[r] = sc;
                skip_de_cnt_arr[r] = sdc; max_de_arr[r] = mde;
            }
#endif

            #pragma omp atomic read
            fb_chk = fallback;
            if (fb_chk) continue;

            for (int r = 0; r < 8; r++) {
                if (k_half_arr[r] <= 0) continue;
                slong a = base + r;
                if ((slong)max_de_arr[r] > loc_max_de) loc_max_de = (slong)max_de_arr[r];

                double cnt_d = (double)term_cnt_arr[r];
                double err_a = rad_acc_arr[r] * 1.00001 +
                               (1.15e-16 * (cnt_d + 3.0)) * mag_acc_arr[r] +
                               (cnt_d + 8.0) * 1e-300 +
                               (double)skip_de_cnt_arr[r] * skip_de_unit;
                if (!isfinite(acc_re_arr[r]) || !isfinite(acc_im_arr[r]) ||
                    !isfinite(err_a) || err_a < 0.0) {
                    #pragma omp atomic write
                    fallback = 1;
                    break;
                }

                arb_set_d(acb_realref(acc_acb), acc_re_arr[r]);
                arb_set_d(acb_imagref(acc_acb), acc_im_arr[r]);
                mag_set_d(arb_radref(acb_realref(acc_acb)), err_a);
                mag_set_d(arb_radref(acb_imagref(acc_acb)), err_a);

                acb_mul(G_out + a, acc_acb, inv_m0 + a, P_pc);

                mag_zero(neg_err);
                if (k_half_arr[r] < n_cosets) {
                    mag_mul_2exp_si(tmag, suf_mag_g0 + k_half_arr[r], -shift_bits);
                    mag_add(neg_err, neg_err, tmag);
                }
                if (skip_cnt_arr[r] > 0) {
                    mag_mul_ui(tmag, max_pair_tail, (ulong)skip_cnt_arr[r]);
                    mag_add(neg_err, neg_err, tmag);
                }
                if (!mag_is_zero(neg_err)) {
                    mag_add(arb_radref(acb_realref(G_out + a)), arb_radref(acb_realref(G_out + a)), neg_err);
                    mag_add(arb_radref(acb_imagref(G_out + a)), arb_radref(acb_imagref(G_out + a)), neg_err);
                }
                if (!acb_is_finite(G_out + a)) {
                    #pragma omp atomic write
                    fallback = 1;
                    break;
                }
            }
        }

        #pragma omp critical(s1_fast_unsh_mde)
        {
            if (loc_max_de > global_max_de) global_max_de = loc_max_de;
        }
        acb_clear(acc_acb);
        mag_clear(neg_err);
        mag_clear(tmag);
    }

    if (fallback) return 0;
    if (max_de_out) *max_de_out = global_max_de;
    return 1;
}

/* ============================================================================
 * Kernel 2: Certified AVX-512 Double-Ball Shifted Sparse XOR-Doubling
 * ============================================================================ */

int s1_fast_doubling_sparse_shifted(
    acb_ptr G_out,
    acb_srcptr g0_in,
    acb_srcptr gz_in,
    acb_srcptr u0,
    acb_srcptr uz,
    acb_srcptr inv_mz,
    const slong *e0_si,
    const slong *ez_si,
    const double *d0_lb,
    const double *d0_lb_ord,
    const double *dz_lb,
    const double *dz_ub,
    const double *gapz_lb,
    const slong *ord0,
    mag_srcptr suf_mag_g0,
    const mag_t max_mag_gz,
    const mag_t max_pair_tail,
    const mag_t cs_gap_tail,
    double eps_q,
    slong shift_bits,
    slong skip_de_thresh,
    slong n_cosets,
    slong P_pc,
    s1_dball_ws_t *dws,
    slong *max_de_out)
{
    (void)d0_lb;
    if (P_pc > 64 || n_cosets < 8 || (n_cosets & 7) != 0 || dws == NULL || !dws->valid ||
        dws->n_cap < n_cosets || dws->uz_re == NULL)
        return 0;

    double M0 = 0.0, Mz = 0.0;
    if (!s1_unpack_acb_to_dball(dws->u0_re, dws->u0_im, dws->u0_abs, dws->u0_rad, &M0, u0, n_cosets))
        return 0;
    if (!s1_unpack_acb_to_dball(dws->uz_re, dws->uz_im, dws->uz_abs, dws->uz_rad, &Mz, uz, n_cosets))
        return 0;

    const double *u0r = dws->u0_re, *u0i = dws->u0_im, *a0 = dws->u0_abs, *r0 = dws->u0_rad;
    const double *uzr = dws->uz_re, *uzi = dws->uz_im, *az = dws->uz_abs, *rz = dws->uz_rad;
    const slong fast_skip_de = (skip_de_thresh > -900) ? skip_de_thresh : -900;
    const double skip_de_unit = (M0 * Mz) * s1_pow2_exact(fast_skip_de) * 1.00001;
    if (!isfinite(skip_de_unit))
        return 0;

#if defined(__AVX512F__)
    static const int64_t perm_tbl[8][8] __attribute__((aligned(64))) = {
        {0, 1, 2, 3, 4, 5, 6, 7},
        {1, 0, 3, 2, 5, 4, 7, 6},
        {2, 3, 0, 1, 6, 7, 4, 5},
        {3, 2, 1, 0, 7, 6, 5, 4},
        {4, 5, 6, 7, 0, 1, 2, 3},
        {5, 4, 7, 6, 1, 0, 3, 2},
        {6, 7, 4, 5, 2, 3, 0, 1},
        {7, 6, 5, 4, 3, 2, 1, 0}
    };
#endif

    int fallback = 0;
    slong global_max_de = -1000000000L;

    #pragma omp parallel if (!omp_in_parallel() && n_cosets >= 256)
    {
        acb_t acc_acb;
        mag_t neg_err, tmag;
        acb_init(acc_acb);
        mag_init(neg_err);
        mag_init(tmag);
        slong loc_max_de = -1000000000L;

        #pragma omp for schedule(dynamic, 4)
        for (slong base = 0; base < n_cosets; base += 8) {
            int fb_chk;
            #pragma omp atomic read
            fb_chk = fallback;
            if (fb_chk) continue;

            int any_non_collapse = 0;
            slong k_full_arr[8];
            double cut_arr[8];
            slong tile_k_full = 0;

            for (int r = 0; r < 8; r++) {
                slong a = base + r;
                if (gapz_lb != NULL && 0.5 * gapz_lb[a] > eps_q) {
                    k_full_arr[r] = 0;
                    cut_arr[r] = -1.0;
                    acb_mul(G_out + a, gz_in + a, g0_in + 0, P_pc);
                    mag_add(arb_radref(acb_realref(G_out + a)), arb_radref(acb_realref(G_out + a)), cs_gap_tail);
                    mag_add(arb_radref(acb_imagref(G_out + a)), arb_radref(acb_imagref(G_out + a)), cs_gap_tail);
                    if (0 > loc_max_de) loc_max_de = 0;
                } else {
                    any_non_collapse = 1;
                    double cut_za = dz_ub[a] + eps_q;
                    double full_thresh = cut_za * (1.0 + 1e-11);
                    slong kf = s1_lower_bound_d(d0_lb_ord, n_cosets, full_thresh);
                    k_full_arr[r] = kf;
                    cut_arr[r] = cut_za;
                    if (kf > tile_k_full) tile_k_full = kf;
                }
            }
            if (!any_non_collapse) continue;

            double acc_re_arr[8]  __attribute__((aligned(64)));
            double acc_im_arr[8]  __attribute__((aligned(64)));
            double rad_acc_arr[8] __attribute__((aligned(64)));
            double mag_acc_arr[8] __attribute__((aligned(64)));
            int64_t term_cnt_arr[8]    __attribute__((aligned(64)));
            int64_t skip_cnt_arr[8]    __attribute__((aligned(64)));
            int64_t skip_de_cnt_arr[8] __attribute__((aligned(64)));
            int64_t max_de_arr[8]      __attribute__((aligned(64)));

#if defined(__AVX512F__)
            __m512d acc_re  = _mm512_setzero_pd();
            __m512d acc_im  = _mm512_setzero_pd();
            __m512d rad_acc = _mm512_setzero_pd();
            __m512d mag_acc = _mm512_setzero_pd();
            __m512i term_cnt_v    = _mm512_setzero_si512();
            __m512i skip_cnt_v    = _mm512_setzero_si512();
            __m512i skip_de_cnt_v = _mm512_setzero_si512();
            __m512i max_de_v      = _mm512_set1_epi64(-1000000000LL);

            __m512i kf_v    = _mm512_loadu_si512((const void *)k_full_arr);
            __m512d cut_v   = _mm512_loadu_pd(cut_arr);
            __m512i ea_v    = _mm512_loadu_si512((const void *)(ez_si + base));
            __m512i zero_i  = _mm512_set1_epi64(200LL);
            __m512i one_i   = _mm512_set1_epi64(1LL);
            __m512i fskip_v = _mm512_set1_epi64((long long)fast_skip_de);
            __m512i bias_v  = _mm512_set1_epi64(1023LL);

            __m512i perm_v[8];
            for (int r = 0; r < 8; r++)
                perm_v[r] = _mm512_load_si512((const void *)perm_tbl[r]);

            for (slong i = 0; i < tile_k_full; i++) {
                const slong c = ord0[i];
                const int c_low = (int)(c & 7);
                const slong blk = (c ^ base) & ~((slong)7);
                const __m512i pv = perm_v[c_low];

                __mmask8 m_in = _mm512_cmpgt_epi64_mask(kf_v, _mm512_set1_epi64((long long)i));
                if (!m_in) continue;

                __m512d dc_v  = _mm512_set1_pd(d0_lb_ord[i]);
                __m512d dca_v = _mm512_permutexvar_pd(pv, _mm512_loadu_pd(dz_lb + blk));
                __mmask8 m_dead = _mm512_mask_cmp_pd_mask(m_in, _mm512_add_pd(dc_v, dca_v), cut_v, _CMP_GT_OQ);
                if (m_dead)
                    skip_cnt_v = _mm512_mask_add_epi64(skip_cnt_v, m_dead, skip_cnt_v, one_i);

                __mmask8 m_alive = (__mmask8)(m_in & ~m_dead);
                if (!m_alive) continue;

                __m512i eca_v = _mm512_permutexvar_epi64(pv, _mm512_loadu_si512((const void *)(ez_si + blk)));
                __m512i ec_v  = _mm512_set1_epi64((long long)e0_si[c]);
                __m512i de_v  = _mm512_sub_epi64(_mm512_add_epi64(eca_v, ec_v), ea_v);

                if (__builtin_expect(_mm512_mask_cmpgt_epi64_mask(m_alive, de_v, zero_i) != 0, 0)) {
                    #pragma omp atomic write
                    fallback = 1;
                    break;
                }
                max_de_v = _mm512_mask_max_epi64(max_de_v, m_alive, max_de_v, de_v);

                __mmask8 m_tiny = _mm512_mask_cmplt_epi64_mask(m_alive, de_v, fskip_v);
                if (m_tiny)
                    skip_de_cnt_v = _mm512_mask_add_epi64(skip_de_cnt_v, m_tiny, skip_de_cnt_v, one_i);

                __mmask8 m_do = (__mmask8)(m_alive & ~m_tiny);
                if (!m_do) continue;

                __m512d scale_v = _mm512_castsi512_pd(
                    _mm512_slli_epi64(_mm512_maskz_add_epi64(m_do, de_v, bias_v), 52));

                __m512d ur_c  = _mm512_set1_pd(u0r[c]);
                __m512d ui_c  = _mm512_set1_pd(u0i[c]);
                __m512d ur_ca = _mm512_permutexvar_pd(pv, _mm512_load_pd(uzr + blk));
                __m512d ui_ca = _mm512_permutexvar_pd(pv, _mm512_load_pd(uzi + blk));

                __m512d pr = _mm512_fmsub_pd(ur_ca, ur_c, _mm512_mul_pd(ui_ca, ui_c));
                __m512d pi = _mm512_fmadd_pd(ur_ca, ui_c, _mm512_mul_pd(ui_ca, ur_c));

                acc_re = _mm512_mask3_fmadd_pd(scale_v, pr, acc_re, m_do);
                acc_im = _mm512_mask3_fmadd_pd(scale_v, pi, acc_im, m_do);

                __m512d a_c  = _mm512_set1_pd(a0[c]);
                __m512d r_c  = _mm512_set1_pd(r0[c]);
                __m512d a_ca = _mm512_permutexvar_pd(pv, _mm512_load_pd(az + blk));
                __m512d r_ca = _mm512_permutexvar_pd(pv, _mm512_load_pd(rz + blk));

                __m512d r_term = _mm512_fmadd_pd(a_c, r_ca, _mm512_mul_pd(r_c, _mm512_add_pd(a_ca, r_ca)));
                __m512d m_term = _mm512_mul_pd(a_c, a_ca);
                rad_acc = _mm512_mask3_fmadd_pd(scale_v, r_term, rad_acc, m_do);
                mag_acc = _mm512_mask3_fmadd_pd(scale_v, m_term, mag_acc, m_do);
                term_cnt_v = _mm512_mask_add_epi64(term_cnt_v, m_do, term_cnt_v, one_i);
            }

            _mm512_store_pd(acc_re_arr,  acc_re);
            _mm512_store_pd(acc_im_arr,  acc_im);
            _mm512_store_pd(rad_acc_arr, rad_acc);
            _mm512_store_pd(mag_acc_arr, mag_acc);
            _mm512_store_si512((void *)term_cnt_arr,    term_cnt_v);
            _mm512_store_si512((void *)skip_cnt_arr,    skip_cnt_v);
            _mm512_store_si512((void *)skip_de_cnt_arr, skip_de_cnt_v);
            _mm512_store_si512((void *)max_de_arr,      max_de_v);
#else
            for (int r = 0; r < 8; r++) {
                acc_re_arr[r] = 0.0; acc_im_arr[r] = 0.0;
                rad_acc_arr[r] = 0.0; mag_acc_arr[r] = 0.0;
                term_cnt_arr[r] = 0; skip_cnt_arr[r] = 0;
                skip_de_cnt_arr[r] = 0; max_de_arr[r] = -1000000000LL;
            }
            for (int r = 0; r < 8; r++) {
                slong kf = k_full_arr[r];
                if (kf <= 0) continue;
                slong a = base + r;
                slong ea = ez_si[a];
                double cut_za = cut_arr[r];
                double ar = 0.0, ai = 0.0, ra = 0.0, ma = 0.0;
                int64_t tc = 0, sc = 0, sdc = 0, mde = -1000000000LL;
                for (slong i = 0; i < kf; i++) {
                    slong c = ord0[i];
                    slong ca = c ^ a;
                    if (dz_lb[ca] + d0_lb_ord[i] > cut_za) { sc++; continue; }
                    slong de = ez_si[ca] + e0_si[c] - ea;
                    if (de > 200) {
                        #pragma omp atomic write
                        fallback = 1;
                        break;
                    }
                    if (de > mde) mde = de;
                    if (de < fast_skip_de) { sdc++; continue; }
                    double scale = s1_pow2_exact(de);
                    double pr = uzr[ca] * u0r[c] - uzi[ca] * u0i[c];
                    double pi = uzr[ca] * u0i[c] + uzi[ca] * u0r[c];
                    ar += scale * pr;
                    ai += scale * pi;
                    ra += scale * (a0[c] * rz[ca] + r0[c] * (az[ca] + rz[ca]));
                    ma += scale * (a0[c] * az[ca]);
                    tc++;
                }
                acc_re_arr[r] = ar; acc_im_arr[r] = ai;
                rad_acc_arr[r] = ra; mag_acc_arr[r] = ma;
                term_cnt_arr[r] = tc; skip_cnt_arr[r] = sc;
                skip_de_cnt_arr[r] = sdc; max_de_arr[r] = mde;
            }
#endif

            #pragma omp atomic read
            fb_chk = fallback;
            if (fb_chk) continue;

            for (int r = 0; r < 8; r++) {
                if (k_full_arr[r] <= 0) continue;
                slong a = base + r;
                if ((slong)max_de_arr[r] > loc_max_de) loc_max_de = (slong)max_de_arr[r];

                double cnt_d = (double)term_cnt_arr[r];
                double err_a = rad_acc_arr[r] * 1.00001 +
                               (1.15e-16 * (cnt_d + 3.0)) * mag_acc_arr[r] +
                               (cnt_d + 8.0) * 1e-300 +
                               (double)skip_de_cnt_arr[r] * skip_de_unit;
                if (!isfinite(acc_re_arr[r]) || !isfinite(acc_im_arr[r]) ||
                    !isfinite(err_a) || err_a < 0.0) {
                    #pragma omp atomic write
                    fallback = 1;
                    break;
                }

                arb_set_d(acb_realref(acc_acb), acc_re_arr[r]);
                arb_set_d(acb_imagref(acc_acb), acc_im_arr[r]);
                mag_set_d(arb_radref(acb_realref(acc_acb)), err_a);
                mag_set_d(arb_radref(acb_imagref(acc_acb)), err_a);

                acb_mul(G_out + a, acc_acb, inv_mz + a, P_pc);

                mag_zero(neg_err);
                if (k_full_arr[r] < n_cosets) {
                    mag_mul(tmag, suf_mag_g0 + k_full_arr[r], max_mag_gz);
                    mag_mul_2exp_si(tmag, tmag, -shift_bits);
                    mag_add(neg_err, neg_err, tmag);
                }
                if (skip_cnt_arr[r] > 0) {
                    mag_mul_ui(tmag, max_pair_tail, (ulong)skip_cnt_arr[r]);
                    mag_add(neg_err, neg_err, tmag);
                }
                if (!mag_is_zero(neg_err)) {
                    mag_add(arb_radref(acb_realref(G_out + a)), arb_radref(acb_realref(G_out + a)), neg_err);
                    mag_add(arb_radref(acb_imagref(G_out + a)), arb_radref(acb_imagref(G_out + a)), neg_err);
                }
                if (!acb_is_finite(G_out + a)) {
                    #pragma omp atomic write
                    fallback = 1;
                    break;
                }
            }
        }

        #pragma omp critical(s1_fast_sh_mde)
        {
            if (loc_max_de > global_max_de) global_max_de = loc_max_de;
        }
        acb_clear(acc_acb);
        mag_clear(neg_err);
        mag_clear(tmag);
    }

    if (fallback) return 0;
    if (max_de_out) *max_de_out = global_max_de;
    return 1;
}

/* ============================================================================
 * Kernel 3: Certified AVX-512 Double-Ball General XOR-Convolution
 * ============================================================================ */

int s1_fast_xor_conv_general(
    acb_ptr out,
    acb_srcptr u_L,
    acb_srcptr u_R,
    acb_srcptr inv_out,
    const slong *e_L,
    const slong *e_R,
    const slong *e_out,
    const slong *ord_R,
    const slong *e_R_desc,
    slong max_e_L,
    int symmetric_LR,
    slong skip_de_thresh,
    slong n_cosets,
    slong P_pc,
    s1_dball_ws_t *dws,
    slong *max_de_out)
{
    if (P_pc > 64 || n_cosets < 8 || (n_cosets & 7) != 0 || dws == NULL || !dws->valid || dws->n_cap < n_cosets)
        return 0;
    if (!symmetric_LR && dws->uz_re == NULL)
        return 0;

    double ML = 0.0, MR = 0.0;
    if (!s1_unpack_acb_to_dball(dws->u0_re, dws->u0_im, dws->u0_abs, dws->u0_rad, &ML, u_L, n_cosets))
        return 0;
    if (symmetric_LR) {
        MR = ML;
    } else {
        if (!s1_unpack_acb_to_dball(dws->uz_re, dws->uz_im, dws->uz_abs, dws->uz_rad, &MR, u_R, n_cosets))
            return 0;
    }

    const double *uLr = dws->u0_re, *uLi = dws->u0_im, *aL = dws->u0_abs, *rL = dws->u0_rad;
    const double *uRr = symmetric_LR ? dws->u0_re  : dws->uz_re;
    const double *uRi = symmetric_LR ? dws->u0_im  : dws->uz_im;
    const double *aR  = symmetric_LR ? dws->u0_abs : dws->uz_abs;
    const double *rR  = symmetric_LR ? dws->u0_rad : dws->uz_rad;

    const slong fast_skip_de = (skip_de_thresh > -900) ? skip_de_thresh : -900;
    const double skip_de_unit = (ML * MR) * s1_pow2_exact(fast_skip_de) * 1.00001;
    if (!isfinite(skip_de_unit))
        return 0;

#if defined(__AVX512F__)
    static const int64_t perm_tbl[8][8] __attribute__((aligned(64))) = {
        {0, 1, 2, 3, 4, 5, 6, 7},
        {1, 0, 3, 2, 5, 4, 7, 6},
        {2, 3, 0, 1, 6, 7, 4, 5},
        {3, 2, 1, 0, 7, 6, 5, 4},
        {4, 5, 6, 7, 0, 1, 2, 3},
        {5, 4, 7, 6, 1, 0, 3, 2},
        {6, 7, 4, 5, 2, 3, 0, 1},
        {7, 6, 5, 4, 3, 2, 1, 0}
    };
#endif

    int fallback = 0;
    slong global_max_de = -1000000000L;

    #pragma omp parallel if (!omp_in_parallel() && n_cosets >= 256)
    {
        acb_t acc_acb;
        acb_init(acc_acb);
        slong loc_max_de = -1000000000L;

        #pragma omp for schedule(dynamic, 4)
        for (slong base = 0; base < n_cosets; base += 8) {
            int fb_chk;
            #pragma omp atomic read
            fb_chk = fallback;
            if (fb_chk) continue;

            slong p_lim = n_cosets;
            if (ord_R != NULL && e_R_desc != NULL) {
                slong min_eo = e_out[base];
                for (int r = 1; r < 8; r++)
                    if (e_out[base + r] < min_eo) min_eo = e_out[base + r];
                slong tile_thresh = min_eo - max_e_L + fast_skip_de;
                slong lo = 0, hi = n_cosets;
                while (lo < hi) {
                    slong mid = lo + ((hi - lo) >> 1);
                    if (e_R_desc[mid] >= tile_thresh)
                        lo = mid + 1;
                    else
                        hi = mid;
                }
                p_lim = lo;
            }
            const int64_t tail_rem = (int64_t)(n_cosets - p_lim);

            double acc_re_arr[8]  __attribute__((aligned(64)));
            double acc_im_arr[8]  __attribute__((aligned(64)));
            double rad_acc_arr[8] __attribute__((aligned(64)));
            double mag_acc_arr[8] __attribute__((aligned(64)));
            int64_t term_cnt_arr[8]    __attribute__((aligned(64)));
            int64_t skip_de_cnt_arr[8] __attribute__((aligned(64)));
            int64_t max_de_arr[8]      __attribute__((aligned(64)));

#if defined(__AVX512F__)
            __m512d acc_re  = _mm512_setzero_pd();
            __m512d acc_im  = _mm512_setzero_pd();
            __m512d rad_acc = _mm512_setzero_pd();
            __m512d mag_acc = _mm512_setzero_pd();
            __m512i term_cnt_v    = _mm512_setzero_si512();
            __m512i skip_de_cnt_v = _mm512_set1_epi64((long long)tail_rem);
            __m512i max_de_v      = _mm512_set1_epi64(-1000000000LL);

            __m512i eo_v    = _mm512_loadu_si512((const void *)(e_out + base));
            __m512i zero_i  = _mm512_set1_epi64(200LL);
            __m512i one_i   = _mm512_set1_epi64(1LL);
            __m512i fskip_v = _mm512_set1_epi64((long long)fast_skip_de);
            __m512i bias_v  = _mm512_set1_epi64(1023LL);

            __m512i perm_v[8];
            for (int r = 0; r < 8; r++)
                perm_v[r] = _mm512_load_si512((const void *)perm_tbl[r]);

            for (slong p = 0; p < p_lim; p++) {
                const slong cr = (ord_R != NULL) ? ord_R[p] : p;
                const int cr_low = (int)(cr & 7);
                const slong blk = (cr ^ base) & ~((slong)7);
                const __m512i pv = perm_v[cr_low];

                __m512i eL_v = _mm512_permutexvar_epi64(pv, _mm512_loadu_si512((const void *)(e_L + blk)));
                __m512i eR_v = _mm512_set1_epi64((long long)e_R[cr]);
                __m512i de_v = _mm512_sub_epi64(_mm512_add_epi64(eL_v, eR_v), eo_v);

                if (__builtin_expect(_mm512_cmpgt_epi64_mask(de_v, zero_i) != 0, 0)) {
                    #pragma omp atomic write
                    fallback = 1;
                    break;
                }
                max_de_v = _mm512_max_epi64(max_de_v, de_v);

                __mmask8 m_tiny = _mm512_cmplt_epi64_mask(de_v, fskip_v);
                if (m_tiny)
                    skip_de_cnt_v = _mm512_mask_add_epi64(skip_de_cnt_v, m_tiny, skip_de_cnt_v, one_i);

                __mmask8 m_do = (__mmask8)(~m_tiny);
                if (!m_do) continue;

                __m512d scale_v = _mm512_castsi512_pd(
                    _mm512_slli_epi64(_mm512_maskz_add_epi64(m_do, de_v, bias_v), 52));

                __m512d r_re = _mm512_set1_pd(uRr[cr]);
                __m512d r_im = _mm512_set1_pd(uRi[cr]);
                __m512d l_re = _mm512_permutexvar_pd(pv, _mm512_load_pd(uLr + blk));
                __m512d l_im = _mm512_permutexvar_pd(pv, _mm512_load_pd(uLi + blk));

                __m512d pr = _mm512_fmsub_pd(l_re, r_re, _mm512_mul_pd(l_im, r_im));
                __m512d pi = _mm512_fmadd_pd(l_re, r_im, _mm512_mul_pd(l_im, r_re));

                acc_re = _mm512_mask3_fmadd_pd(scale_v, pr, acc_re, m_do);
                acc_im = _mm512_mask3_fmadd_pd(scale_v, pi, acc_im, m_do);

                __m512d ar_v = _mm512_set1_pd(aR[cr]);
                __m512d rr_v = _mm512_set1_pd(rR[cr]);
                __m512d al_v = _mm512_permutexvar_pd(pv, _mm512_load_pd(aL + blk));
                __m512d rl_v = _mm512_permutexvar_pd(pv, _mm512_load_pd(rL + blk));

                __m512d r_term = _mm512_fmadd_pd(ar_v, rl_v, _mm512_mul_pd(rr_v, _mm512_add_pd(al_v, rl_v)));
                __m512d m_term = _mm512_mul_pd(al_v, ar_v);
                rad_acc = _mm512_mask3_fmadd_pd(scale_v, r_term, rad_acc, m_do);
                mag_acc = _mm512_mask3_fmadd_pd(scale_v, m_term, mag_acc, m_do);
                term_cnt_v = _mm512_mask_add_epi64(term_cnt_v, m_do, term_cnt_v, one_i);
            }

            _mm512_store_pd(acc_re_arr,  acc_re);
            _mm512_store_pd(acc_im_arr,  acc_im);
            _mm512_store_pd(rad_acc_arr, rad_acc);
            _mm512_store_pd(mag_acc_arr, mag_acc);
            _mm512_store_si512((void *)term_cnt_arr,    term_cnt_v);
            _mm512_store_si512((void *)skip_de_cnt_arr, skip_de_cnt_v);
            _mm512_store_si512((void *)max_de_arr,      max_de_v);
#else
            for (int r = 0; r < 8; r++) {
                slong a = base + r;
                slong eo = e_out[a];
                double ar = 0.0, ai = 0.0, ra = 0.0, ma = 0.0;
                int64_t tc = 0, sdc = tail_rem, mde = -1000000000LL;
                for (slong p = 0; p < p_lim; p++) {
                    slong cr = (ord_R != NULL) ? ord_R[p] : p;
                    slong cl = cr ^ a;
                    slong de = e_L[cl] + e_R[cr] - eo;
                    if (de > 200) {
                        #pragma omp atomic write
                        fallback = 1;
                        break;
                    }
                    if (de > mde) mde = de;
                    if (de < fast_skip_de) { sdc++; continue; }
                    double scale = s1_pow2_exact(de);
                    double pr = uLr[cl] * uRr[cr] - uLi[cl] * uRi[cr];
                    double pi = uLr[cl] * uRi[cr] + uLi[cl] * uRr[cr];
                    ar += scale * pr;
                    ai += scale * pi;
                    ra += scale * (aR[cr] * rL[cl] + rR[cr] * (aL[cl] + rL[cl]));
                    ma += scale * (aL[cl] * aR[cr]);
                    tc++;
                }
                acc_re_arr[r] = ar; acc_im_arr[r] = ai;
                rad_acc_arr[r] = ra; mag_acc_arr[r] = ma;
                term_cnt_arr[r] = tc; skip_de_cnt_arr[r] = sdc; max_de_arr[r] = mde;
            }
#endif

            #pragma omp atomic read
            fb_chk = fallback;
            if (fb_chk) continue;

            for (int r = 0; r < 8; r++) {
                slong a = base + r;
                if ((slong)max_de_arr[r] > loc_max_de) loc_max_de = (slong)max_de_arr[r];

                double cnt_d = (double)term_cnt_arr[r];
                double err_a = rad_acc_arr[r] * 1.00001 +
                               (1.15e-16 * (cnt_d + 3.0)) * mag_acc_arr[r] +
                               (cnt_d + 8.0) * 1e-300 +
                               (double)skip_de_cnt_arr[r] * skip_de_unit;
                if (!isfinite(acc_re_arr[r]) || !isfinite(acc_im_arr[r]) ||
                    !isfinite(err_a) || err_a < 0.0) {
                    #pragma omp atomic write
                    fallback = 1;
                    break;
                }

                arb_set_d(acb_realref(acc_acb), acc_re_arr[r]);
                arb_set_d(acb_imagref(acc_acb), acc_im_arr[r]);
                mag_set_d(arb_radref(acb_realref(acc_acb)), err_a);
                mag_set_d(arb_radref(acb_imagref(acc_acb)), err_a);

                if (inv_out != NULL)
                    acb_mul(out + a, acc_acb, inv_out + a, P_pc);
                else
                    acb_set(out + a, acc_acb);

                if (!acb_is_finite(out + a)) {
                    #pragma omp atomic write
                    fallback = 1;
                    break;
                }
            }
        }

        #pragma omp critical(s1_fast_gen_mde)
        {
            if (loc_max_de > global_max_de) global_max_de = loc_max_de;
        }
        acb_clear(acc_acb);
    }

    if (fallback) return 0;
    if (max_de_out) *max_de_out = global_max_de;
    return 1;
}

/* ============================================================================
 * Kernel 4: Certified AVX-512 Double-Ball 1-Band Exact FWHT Doubling O(s * 2^s)
 * ============================================================================ */

static void s1_fwht_inplace_d(double *re, double *im, slong n)
{
    for (slong h = 1; h < n && h < 8; h <<= 1) {
        slong step = h << 1;
        for (slong i = 0; i < n; i += step) {
            for (slong j = i; j < i + h; j++) {
                double ur = re[j], wr = re[j + h];
                double ui = im[j], wi = im[j + h];
                re[j] = ur + wr; re[j + h] = ur - wr;
                im[j] = ui + wi; im[j + h] = ui - wi;
            }
        }
    }
    for (slong h = 8; h < n; h <<= 1) {
        slong step = h << 1;
        for (slong i = 0; i < n; i += step) {
#if defined(__AVX512F__)
            for (slong j = i; j < i + h; j += 8) {
                __m512d ur = _mm512_load_pd(re + j);
                __m512d wr = _mm512_load_pd(re + j + h);
                __m512d ui = _mm512_load_pd(im + j);
                __m512d wi = _mm512_load_pd(im + j + h);
                _mm512_store_pd(re + j,     _mm512_add_pd(ur, wr));
                _mm512_store_pd(re + j + h, _mm512_sub_pd(ur, wr));
                _mm512_store_pd(im + j,     _mm512_add_pd(ui, wi));
                _mm512_store_pd(im + j + h, _mm512_sub_pd(ui, wi));
            }
#else
            for (slong j = i; j < i + h; j++) {
                double ur = re[j], wr = re[j + h];
                double ui = im[j], wi = im[j + h];
                re[j] = ur + wr; re[j + h] = ur - wr;
                im[j] = ui + wi; im[j + h] = ui - wi;
            }
#endif
        }
    }
}

int s1_fast_fwht_doubling(
    acb_ptr G_out,
    acb_srcptr u0,
    acb_srcptr uz,
    acb_srcptr inv_out,
    const slong *e0_si,
    const slong *ez_si,
    slong s,
    slong target_bits,
    slong P_pc,
    s1_dball_ws_t *dws)
{
    const slong n = WORD(1) << s;
    const int is_shifted = (uz != NULL && ez_si != NULL);
    if (P_pc > 64 || s < 5 || dws == NULL || !dws->valid || dws->n_cap < n)
        return 0;
    if (is_shifted && (dws->fw_rez == NULL || dws->fw_imz == NULL))
        return 0;

    slong e0_min = e0_si[0], e0_max = e0_si[0];
    for (slong c = 1; c < n; c++) {
        if (e0_si[c] < e0_min) e0_min = e0_si[c];
        if (e0_si[c] > e0_max) e0_max = e0_si[c];
    }
    slong ez_min = 0, ez_max = 0;
    if (is_shifted) {
        ez_min = ez_si[0]; ez_max = ez_si[0];
        for (slong c = 1; c < n; c++) {
            if (ez_si[c] < ez_min) ez_min = ez_si[c];
            if (ez_si[c] > ez_max) ez_max = ez_si[c];
        }
    }
    slong max_amp = is_shifted ? (ez_max + e0_max - ez_min) : (2 * e0_max - e0_min);
    slong amp_pos = (max_amp > 0) ? max_amp : 0;
    if (amp_pos + target_bits > 48)
        return 0;

    double M0 = 0.0, Mz = 0.0;
    if (!s1_unpack_acb_to_dball(dws->u0_re, dws->u0_im, dws->u0_abs, dws->u0_rad, &M0, u0, n))
        return 0;
    if (is_shifted) {
        if (!s1_unpack_acb_to_dball(dws->uz_re, dws->uz_im, dws->uz_abs, dws->uz_rad, &Mz, uz, n))
            return 0;
    }

    double *f0r = dws->fw_re0, *f0i = dws->fw_im0;
    double L1_0 = 0.0, R1_0 = 0.0;
    for (slong c = 0; c < n; c++) {
        slong sh = e0_si[c] - e0_max;
        if (sh < -900) {
            f0r[c] = 0.0; f0i[c] = 0.0;
            R1_0 += M0 * s1_pow2_exact(-900);
        } else {
            double sc = s1_pow2_exact(sh);
            f0r[c] = dws->u0_re[c] * sc;
            f0i[c] = dws->u0_im[c] * sc;
            L1_0 += dws->u0_abs[c] * sc;
            R1_0 += dws->u0_rad[c] * sc;
        }
    }

    double *fzr = dws->fw_rez, *fzi = dws->fw_imz;
    double L1_z = 0.0, R1_z = 0.0;
    if (is_shifted) {
        for (slong c = 0; c < n; c++) {
            slong sh = ez_si[c] - ez_max;
            if (sh < -900) {
                fzr[c] = 0.0; fzi[c] = 0.0;
                R1_z += Mz * s1_pow2_exact(-900);
            } else {
                double sc = s1_pow2_exact(sh);
                fzr[c] = dws->uz_re[c] * sc;
                fzi[c] = dws->uz_im[c] * sc;
                L1_z += dws->uz_abs[c] * sc;
                R1_z += dws->uz_rad[c] * sc;
            }
        }
    }

    const double u_eps = 1.1102230246251565e-16; /* 2^{-53} */
    const double g_s = 1.02 * (double)s * u_eps;
    s1_fwht_inplace_d(f0r, f0i, n);
    double err_F0 = R1_0 * 1.00001 + g_s * 1.42 * L1_0 + (double)s * (double)n * 1e-300;
    double err_Fz = err_F0;
    if (is_shifted) {
        s1_fwht_inplace_d(fzr, fzi, n);
        err_Fz = R1_z * 1.00001 + g_s * 1.42 * L1_z + (double)s * (double)n * 1e-300;
    }

    double *cr = is_shifted ? fzr : f0r;
    double *ci = is_shifted ? fzi : f0i;
    double sum_err_prod = 0.0;
    double L1_prod = 0.0;
    for (slong i = 0; i < n; i++) {
        double ar = f0r[i], ai = f0i[i];
        double br = is_shifted ? fzr[i] : ar;
        double bi = is_shifted ? fzi[i] : ai;
        double pr = ar * br - ai * bi;
        double pi = ar * bi + ai * br;
        if (!isfinite(pr) || !isfinite(pi))
            return 0;
        cr[i] = pr;
        ci[i] = pi;

        double Aa = s1_hypot(ar, ai) * 1.000001;
        double Ab = is_shifted ? (s1_hypot(br, bi) * 1.000001) : Aa;
        double ep = (Aa * err_Fz + Ab * err_F0 + err_F0 * err_Fz) * 1.00001 +
                    2.25e-16 * Aa * Ab + 1e-300;
        sum_err_prod += ep;
        L1_prod += fabs(pr) + fabs(pi);
    }

    s1_fwht_inplace_d(cr, ci, n);
    const double inv_n = s1_pow2_exact(-s);
    const double err_conv = (sum_err_prod * 1.00001 + g_s * L1_prod + (double)s * (double)n * 1e-300) * inv_n;

    if (!isfinite(err_conv) || err_conv * s1_pow2_exact(amp_pos) > s1_pow2_exact(-target_bits))
        return 0;

    acb_t acc_acb;
    acb_init(acc_acb);
    int ok = 1;
    for (slong a = 0; a < n; a++) {
        slong sh_a = (is_shifted ? (ez_max + e0_max - ez_si[a]) : (2 * e0_max - e0_si[a])) - s;
        if (sh_a < -900 || sh_a > 900) { ok = 0; break; }
        double sc = s1_pow2_exact(sh_a);
        double vr = cr[a] * sc;
        double vi = ci[a] * sc;
        double ea = err_conv * s1_pow2_exact(sh_a + s);
        if (!isfinite(vr) || !isfinite(vi) || !isfinite(ea)) { ok = 0; break; }

        arb_set_d(acb_realref(acc_acb), vr);
        arb_set_d(acb_imagref(acc_acb), vi);
        mag_set_d(arb_radref(acb_realref(acc_acb)), ea);
        mag_set_d(arb_radref(acb_imagref(acc_acb)), ea);

        acb_mul(G_out + a, acc_acb, inv_out + a, P_pc);
        if (!acb_is_finite(G_out + a)) { ok = 0; break; }
    }
    acb_clear(acc_acb);
    return ok;
}

/* ============================================================================
 * Full-Point Certified Euclidean AVX-512 Double-Ball Engine
 *
 * Runs an ENTIRE circle point (Stream-PC) from
 * j_top down to l = 0 strictly inside Euclidean complex balls (re, im, rad):
 *   - ZERO Arb calls inside the per-level doubling, squaring, sqrt, or D_sum!
 *   - ZERO sqrt(2) per-level inflation (Euclidean radius preserved end-to-end)!
 *   - Atomic D_sum commit: only updates arb_ptr D_sum after ALL levels succeed!
 *   - Automatic 0-return fallback to exact Arb on ANY edge case.
 * ============================================================================ */

int s1_acb_vec_to_eballs(
    double *re_out,
    double *im_out,
    double *rad_out,
    acb_srcptr src,
    slong n)
{
    const double lim = 1e54;
    for (slong c = 0; c < n; c++) {
        if (!acb_is_finite(src + c)) return 0;
        const arb_struct *re = acb_realref(src + c);
        const arb_struct *im = acb_imagref(src + c);
        double xr = arf_get_d(arb_midref(re), ARF_RND_NEAR);
        double xi = arf_get_d(arb_midref(im), ARF_RND_NEAR);
        if (!isfinite(xr) || !isfinite(xi) || fabs(xr) > lim || fabs(xi) > lim)
            return 0;
        double rr_in = mag_get_d(arb_radref(re));
        double ri_in = mag_get_d(arb_radref(im));
        if (!isfinite(rr_in) || !isfinite(ri_in) || rr_in > lim || ri_in > lim)
            return 0;
        double rr = rr_in * 1.000001 + fabs(xr) * 1.12e-16 + 1e-300;
        double ri = ri_in * 1.000001 + fabs(xi) * 1.12e-16 + 1e-300;
        re_out[c]  = xr;
        im_out[c]  = xi;
        rad_out[c] = s1_hypot(rr, ri) * 1.000001;
    }
    return 1;
}

void s1_dball_ctx_init(
    s1_dball_ctx_t *dctx,
    slong s,
    slong n_cosets,
    slong J_cap,
    int is_shifted,
    arb_srcptr d0_arb,
    arb_srcptr dz_arb,
    acb_srcptr lead_0,
    acb_srcptr lead_z)
{
    memset(dctx, 0, sizeof(*dctx));
    dctx->s = s;
    dctx->n_cosets = n_cosets;
    dctx->J_cap = J_cap;
    dctx->is_shifted = is_shifted;
    if (n_cosets < 8 || (n_cosets & 7) != 0 || J_cap <= 0)
        return;

    const slong tot = J_cap * n_cosets;
    dctx->d0_mid    = s1_alloc_aligned_d(n_cosets);
    dctx->d0_rad    = s1_alloc_aligned_d(n_cosets);
    dctx->lead0_re  = s1_alloc_aligned_d(tot);
    dctx->lead0_im  = s1_alloc_aligned_d(tot);
    dctx->lead0_rad = s1_alloc_aligned_d(tot);
    int ok = (dctx->d0_mid && dctx->d0_rad && dctx->lead0_re && dctx->lead0_im && dctx->lead0_rad);
    if (is_shifted) {
        dctx->dz_mid    = s1_alloc_aligned_d(n_cosets);
        dctx->dz_rad    = s1_alloc_aligned_d(n_cosets);
        dctx->leadz_re  = s1_alloc_aligned_d(tot);
        dctx->leadz_im  = s1_alloc_aligned_d(tot);
        dctx->leadz_rad = s1_alloc_aligned_d(tot);
        ok = ok && (dctx->dz_mid && dctx->dz_rad && dctx->leadz_re && dctx->leadz_im && dctx->leadz_rad);
    }

    for (slong a = 0; a < n_cosets && ok; a++) {
        if (!arb_is_finite(d0_arb + a)) { ok = 0; break; }
        double dm = arf_get_d(arb_midref(d0_arb + a), ARF_RND_NEAR);
        double dr = arb_is_zero(d0_arb + a) ? 0.0
                  : (mag_get_d(arb_radref(d0_arb + a)) * 1.000001 + fabs(dm) * 1.12e-16 + 1e-300);
        if (!isfinite(dm) || !isfinite(dr) || dm < 0.0 || dm > 1e12) { ok = 0; break; }
        dctx->d0_mid[a] = dm;
        dctx->d0_rad[a] = dr;
        if (is_shifted) {
            if (!arb_is_finite(dz_arb + a)) { ok = 0; break; }
            double zm = arf_get_d(arb_midref(dz_arb + a), ARF_RND_NEAR);
            double zr = arb_is_zero(dz_arb + a) ? 0.0
                      : (mag_get_d(arb_radref(dz_arb + a)) * 1.000001 + fabs(zm) * 1.12e-16 + 1e-300);
            if (!isfinite(zm) || !isfinite(zr) || zm < 0.0 || zm > 1e12) { ok = 0; break; }
            dctx->dz_mid[a] = zm;
            dctx->dz_rad[a] = zr;
        }
    }
    if (ok)
        ok = s1_acb_vec_to_eballs(dctx->lead0_re, dctx->lead0_im, dctx->lead0_rad, lead_0, tot);
    if (ok && is_shifted)
        ok = s1_acb_vec_to_eballs(dctx->leadz_re, dctx->leadz_im, dctx->leadz_rad, lead_z, tot);

    dctx->valid = ok;
}

void s1_dball_ctx_clear(s1_dball_ctx_t *dctx)
{
    free(dctx->d0_mid);    free(dctx->d0_rad);
    free(dctx->dz_mid);    free(dctx->dz_rad);
    free(dctx->lead0_re);  free(dctx->lead0_im);  free(dctx->lead0_rad);
    free(dctx->leadz_re);  free(dctx->leadz_im);  free(dctx->leadz_rad);
    memset(dctx, 0, sizeof(*dctx));
}

/* Prepare exp(-pi * 2^l * (2*tau_pt) * d_a) = 2^{e_l} * m_l and inv_m_l = 1/m_l
 * for l = 0..j_top-1 entirely in certified Euclidean double balls! */
static int s1_eb_factor_and_square_vec(
    slong *e_lvl,
    double *m_re_lvl, double *m_im_lvl, double *m_rad_lvl,
    double *im_re_lvl, double *im_im_lvl, double *im_rad_lvl,
    const double *d_mid, const double *d_rad,
    double tr, double ti, double t_rad,
    slong n_cosets, slong j_top)
{
    /* Exact 106-bit IEEE-754 double-double splits of pi and ln(2) for FMA reduction */
    static const double PI_HI  = 0x1.921fb54442d18p+1;   /* 3.1415926535897931 */
    static const double PI_LO  = 0x1.1a62633145c07p-53;  /* PI_HI + PI_LO == pi to 106 bits */
    static const double LN2_HI = 0x1.62e42fefa39efp-1;   /* 0.69314718055994529 */
    static const double LN2_LO = 0x1.abc9e3b39803fp-56;  /* LN2_HI + LN2_LO == ln2 to 106 bits */
    static const double PI_OVER_LN2 = 4.532360141827193809627682945716;
    static const double PI_D        = 3.141592653589793238462643383280;

    const int tau_is_real = (ti == 0.0 && t_rad == 0.0);
    int all_ok = 1;

    #pragma omp parallel for schedule(static) if (!omp_in_parallel() && n_cosets >= 512)
    for (slong a = 0; a < n_cosets; a++) {
        int ok_flag;
        #pragma omp atomic read
        ok_flag = all_ok;
        if (!ok_flag) continue;

        const double dm = d_mid[a];
        const double dr = d_rad[a];
        if (dm == 0.0 && dr == 0.0) {
            for (slong l = 0; l < j_top; l++) {
                slong idx = l * n_cosets + a;
                e_lvl[idx] = 0;
                m_re_lvl[idx]  = 1.0; m_im_lvl[idx]  = 0.0; m_rad_lvl[idx]  = 0.0;
                im_re_lvl[idx] = 1.0; im_im_lvl[idx] = 0.0; im_rad_lvl[idx] = 0.0;
            }
            continue;
        }

        const double td_re = tr * dm;
        const double td_re_lo = fma(tr, dm, -td_re);
        const double td_im = ti * dm;
        const double td_im_lo = fma(ti, dm, -td_im);
        if (fabs(td_re) > 1e11 || fabs(td_im) > 1e11) {
            #pragma omp atomic write
            all_ok = 0;
            continue;
        }

        /* l = 0: exp(-pi * (td_re + td_re_lo)) = 2^{e0} * exp(r_re) with r_re in [-ln2, 0] */
        double x_log2 = -td_re * PI_OVER_LN2;
        slong e0 = (slong)floor(x_log2);
        if (e0 < -1000000000000LL || e0 > 1000000000000LL) {
            #pragma omp atomic write
            all_ok = 0;
            continue;
        }

        /* Cancellation-free 106-bit FMA double-double residual (Sterbenz-exact p_hi - q_hi) */
        double e0_d  = (double)e0;
        double p_hi  = -td_re * PI_HI;
        double p_err = fma(-td_re, PI_HI, -p_hi);
        double q_hi  = e0_d * LN2_HI;
        double q_err = fma(e0_d, LN2_HI, -q_hi);
        double d_hi  = p_hi - q_hi;
        if (fabs(d_hi) > 2.0 || !isfinite(d_hi)) {
            #pragma omp atomic write
            all_ok = 0;
            continue;
        }
        double r_re  = d_hi + ((p_err - q_err) + (-td_re_lo * PI_HI - td_re * PI_LO - e0_d * LN2_LO));

        double err_td_re = (t_rad * dm + fabs(tr) * dr + t_rad * dr) * 1.00001;
        double err_r = 3.15 * err_td_re + 8.0e-16 + 1e-28 * fabs(td_re) + 1e-300;
        if (err_r > 0.1 || !isfinite(r_re) || !(fabs(r_re) <= 2.1)) {
            #pragma omp atomic write
            all_ok = 0;
            continue;
        }

        double exp_re = exp(r_re);
        double err_exp = exp_re * (err_r * (1.0 + err_r) + 4.5e-16);

        double m0r, m0i, m0rad;
        if (tau_is_real) {
            m0r = exp_re;
            m0i = 0.0;
            m0rad = err_exp * 1.0001 + 1e-300;
        } else {
            double theta = -td_im;
            double k2 = nearbyint(0.5 * theta);
            double theta_red = fma(-2.0, k2, theta) - td_im_lo;
            /* Re-reduce after folding the FMA low residual so half-integer ties
             * cannot push |ang| strictly above pi outside the <= 1 ULP libm contract. */
            double k2_fix = nearbyint(0.5 * theta_red);
            if (k2_fix != 0.0) {
                theta_red = fma(-2.0, k2_fix, theta_red);
            }
            double ang = PI_D * theta_red;
            if (!(fabs(ang) <= PI_D) || !isfinite(ang)) {
                #pragma omp atomic write
                all_ok = 0;
                continue;
            }
            double cv = cos(ang);
            double sv = sin(ang);
            double err_td_im = (t_rad * dm + fabs(ti) * dr + t_rad * dr) * 1.00001;
            double err_ang = 3.15 * (err_td_im + 8.0e-16 + 1e-28 * fabs(td_im));
            if (err_ang > 0.1) {
                #pragma omp atomic write
                all_ok = 0;
                continue;
            }
            m0r = exp_re * cv;
            m0i = exp_re * sv;
            m0rad = (err_exp + exp_re * (err_ang + 8.0e-16)) * 1.0001 + 1e-300;
        }

        /* Inverse inv_m0 = conj(m0) / |m0|^2 */
        double mg2 = m0r * m0r + m0i * m0i;
        double mg  = s1_hypot(m0r, m0i);
        if (!(mg > 0.0) || !isfinite(mg) || !(mg2 > 0.0) || !isfinite(mg2) || m0rad >= 0.25 * mg) {
            #pragma omp atomic write
            all_ok = 0;
            continue;
        }
        double inv_mg2 = 1.0 / mg2;
        double im0r =  m0r * inv_mg2;
        double im0i = -m0i * inv_mg2;
        double im0rad = (m0rad / (mg * (mg - m0rad))) * 1.0001 + 8.0e-16 / mg + 1e-300;

        e_lvl[a] = e0;
        m_re_lvl[a] = m0r;   m_im_lvl[a] = m0i;   m_rad_lvl[a] = m0rad;
        im_re_lvl[a] = im0r; im_im_lvl[a] = im0i; im_rad_lvl[a] = im0rad;

        /* l = 1..j_top-1: bottom-up complex squaring + exact 2^k renormalization */
        slong ep = e0;
        double mpr = m0r, mpi = m0i, mprad = m0rad;
        int sq_ok = 1;
        for (slong l = 1; l < j_top; l++) {
            slong ec = ep * 2;
            double mp_abs = s1_hypot(mpr, mpi) * 1.000001;
            double mcr = mpr * mpr - mpi * mpi;
            double mci = 2.0 * mpr * mpi;
            double mcrad = (2.0 * mp_abs * mprad + mprad * mprad) * 1.00001 +
                           4.0e-16 * (mp_abs * mp_abs) + 1e-300;

            /* Exact power-of-2 shift so |mc| stays in [0.5, 1) via IEEE-754 exponent on mc2 (zero sqrt/frexp!) */
            double mc2 = mcr * mcr + mci * mci;
            if (!(mc2 > 0.0) || !isfinite(mc2)) { sq_ok = 0; break; }
            union { double d; uint64_t u; } mc2_u;
            mc2_u.d = mc2;
            int e2 = (int)((mc2_u.u >> 52) & 0x7FFU) - 1023;
            int sh = ((e2 >= 0) ? (e2 / 2) : ((e2 - 1) / 2)) + 1;
            if (sh != 0) {
                double sc = s1_pow2_exact(-sh);
                mcr *= sc; mci *= sc; mcrad *= sc;
                ec += (slong)sh;
            }
            if (ec < -1000000000000000LL || ec > 1000000000000000LL) { sq_ok = 0; break; }

            double n2 = mcr * mcr + mci * mci;
            double n1 = s1_hypot(mcr, mci);
            if (!(n1 > 0.0) || !isfinite(n1) || !(n2 > 0.0) || !isfinite(n2) || mcrad >= 0.25 * n1) { sq_ok = 0; break; }
            double inv_n2 = 1.0 / n2;
            double imcr =  mcr * inv_n2;
            double imci = -mci * inv_n2;
            double imcrad = (mcrad / (n1 * (n1 - mcrad))) * 1.0001 + 8.0e-16 / n1 + 1e-300;

            slong idx = l * n_cosets + a;
            e_lvl[idx] = ec;
            m_re_lvl[idx] = mcr;   m_im_lvl[idx] = mci;   m_rad_lvl[idx] = mcrad;
            im_re_lvl[idx] = imcr; im_im_lvl[idx] = imci; im_rad_lvl[idx] = imcrad;

            ep = ec; mpr = mcr; mpi = mci; mprad = mcrad;
        }
        if (!sq_ok) {
            #pragma omp atomic write
            all_ok = 0;
        }
    }
    return all_ok;
}

/* Certified Euclidean double-ball doubling at level l (ZERO Arb inside!):
 * Computes G_out = (G_re, G_im, G_rad) from g_in = (g_re, g_im, g_rad)
 * using pre-squared (e_lvl, m_lvl, inv_m_lvl) in dws. */
static int s1_eb_doubling_step(
    double *G_re, double *G_im, double *G_rad,
    const double *g0_re, const double *g0_im, const double *g0_rad,
    const double *gz_re, const double *gz_im, const double *gz_rad,
    const slong *e0_si,
    const double *m0_re, const double *m0_im, const double *m0_rad,
    const double *im0_re, const double *im0_im, const double *im0_rad,
    const slong *ez_si,
    const double *mz_re, const double *mz_im, const double *mz_rad,
    const double *imz_re, const double *imz_im, const double *imz_rad,
    const double *d0_lb, const double *d0_lb_ord, const double *d0_ub,
    const double *dz_lb, const double *dz_ub,
    const double *gap_lb,
    const slong *ord0, const slong *rank0,
    double tau_l_re_lb,
    double d_max_ub,
    double min_gap_lb,
    double max_gap_lb,
    int sparse_bounds_ok,
    slong s, slong n_cosets, slong shift_bits, slong skip_de_thresh,
    s1_dball_ws_t *dws,
    theta_doubling_stats_t *stats)
{
    const int is_shifted = (gz_re != NULL);
    const slong fast_skip_de = (skip_de_thresh > -900) ? skip_de_thresh : -900;
    const double pow_neg_shift = (shift_bits <= 900) ? s1_pow2_exact(-shift_bits) : 0.0;
    const double lim = 1e54;

    /* Pure-double rigorous eps_q certification (zero arb_const_pi per level!):
     * We need pi * tau_l_re_lb * (eps_q - 2^{-45}*(3*d_max_ub + eps_q)) > shift_bits * ln(2).
     * Choosing eps_q = (shift_bits + 2) * (ln2 / pi) / tau_l_re_lb + cushion and verifying
     * using conservative pi_lb = 3.14159265358979, ln2_ub = 0.693147180559946 is 100% rigorous! */
    double eps_q = 0.0;
    int eps_ok = 0;
    if (sparse_bounds_ok && tau_l_re_lb > 0.0 && isfinite(tau_l_re_lb) && pow_neg_shift > 0.0) {
        const double PI_LB  = 3.14159265358979;
        const double LN2_UB = 0.693147180559946;
        double eq = ((double)(shift_bits + 3) * (LN2_UB / PI_LB)) / tau_l_re_lb;
        eq += (3.0 * d_max_ub + eq) * s1_pow2_exact(-43);
        double eff = eq - (3.0 * d_max_ub + eq) * s1_pow2_exact(-44);
        if (isfinite(eq) && eq > 0.0 && eff > 0.0 &&
            (PI_LB * tau_l_re_lb) * eff > (double)shift_bits * LN2_UB * 1.0001) {
            eps_q = eq;
            eps_ok = 1;
        }
    }

    /* Fast Path 0: ALL cosets collapse in O(1) via Parallelogram-Gap! */
    if (eps_ok && 0.5 * min_gap_lb > eps_q) {
        double cs_tail = 0.0;
        if (!is_shifted) {
            for (slong c = 1; c < n_cosets; c++) {
                double m = s1_hypot(g0_re[c], g0_im[c]) + g0_rad[c];
                cs_tail += m * m;
            }
        } else {
            double max_gz = 0.0, sum_g0 = 0.0;
            for (slong c = 0; c < n_cosets; c++) {
                double mz_c = s1_hypot(gz_re[c], gz_im[c]) + gz_rad[c];
                if (mz_c > max_gz) max_gz = mz_c;
                if (c >= 1) sum_g0 += s1_hypot(g0_re[c], g0_im[c]) + g0_rad[c];
            }
            cs_tail = max_gz * sum_g0;
        }
        cs_tail = cs_tail * pow_neg_shift * 1.0001;
        if (!isfinite(cs_tail)) return 0;

        const double g0r0 = g0_re[0], g0i0 = g0_im[0], g0rad0 = g0_rad[0];
        const double g0a0 = s1_hypot(g0r0, g0i0) * 1.000001;
        for (slong a = 0; a < n_cosets; a++) {
            if (!is_shifted) {
                if (a == 0) {
                    G_re[0]  = g0r0 * g0r0 - g0i0 * g0i0;
                    G_im[0]  = 2.0 * g0r0 * g0i0;
                    G_rad[0] = (2.0 * g0a0 * g0rad0 + g0rad0 * g0rad0) * 1.00001 +
                               3.5e-16 * (g0a0 * g0a0) + cs_tail + 1e-300;
                } else {
                    double ar = g0_re[a], ai = g0_im[a], arad = g0_rad[a];
                    double aa = s1_hypot(ar, ai) * 1.000001;
                    G_re[a]  = 2.0 * (g0r0 * ar - g0i0 * ai);
                    G_im[a]  = 2.0 * (g0r0 * ai + g0i0 * ar);
                    G_rad[a] = 2.0 * ((g0a0 * arad + g0rad0 * (aa + arad)) * 1.00001 +
                               3.5e-16 * g0a0 * aa) + cs_tail + 1e-300;
                }
            } else {
                double ar = gz_re[a], ai = gz_im[a], arad = gz_rad[a];
                double aa = s1_hypot(ar, ai) * 1.000001;
                G_re[a]  = ar * g0r0 - ai * g0i0;
                G_im[a]  = ar * g0i0 + ai * g0r0;
                G_rad[a] = (aa * g0rad0 + arad * (g0a0 + g0rad0)) * 1.00001 +
                           3.5e-16 * aa * g0a0 + cs_tail + 1e-300;
            }
            if (!isfinite(G_re[a]) || !isfinite(G_im[a]) || !isfinite(G_rad[a]) ||
                fabs(G_re[a]) > lim || fabs(G_im[a]) > lim || G_rad[a] > lim)
                return 0;
        }
        if (stats) {
            stats->ldexp_calls++;
            if (0 > stats->max_delta_exp) stats->max_delta_exp = 0;
        }
        return 1;
    }

    /* Compute u0 = g0 * m0 (and uz = gz * mz) in SoA Euclidean double balls */
    double *u0r = dws->u0_re, *u0i = dws->u0_im, *a0 = dws->u0_abs, *r0 = dws->u0_rad;
    double *uzr = dws->uz_re, *uzi = dws->uz_im, *az = dws->uz_abs, *rz = dws->uz_rad;
    double M0 = 0.0, Mz = 0.0;
    int u_ok = 1;
    #pragma omp parallel for schedule(static) reduction(max:M0,Mz) if (!omp_in_parallel() && n_cosets >= 256)
    for (slong c = 0; c < n_cosets; c++) {
        double gr = g0_re[c], gi = g0_im[c], grad = g0_rad[c];
        double mr = m0_re[c], mi = m0_im[c], mrad = m0_rad[c];
        double ga = s1_hypot(gr, gi) * 1.000001;
        double ma = s1_hypot(mr, mi) * 1.000001;
        double pr = gr * mr - gi * mi;
        double pi = gr * mi + gi * mr;
        double prad = (ga * mrad + grad * (ma + mrad)) * 1.00001 + 3.5e-16 * ga * ma + 1e-300;
        double pa = s1_hypot(pr, pi) * 1.000001;
        if (!isfinite(pa) || !isfinite(prad) || pa > lim || prad > lim) {
            #pragma omp atomic write
            u_ok = 0;
            continue;
        }
        u0r[c] = pr; u0i[c] = pi; a0[c] = pa; r0[c] = prad;
        if (pa + prad > M0) M0 = pa + prad;

        if (is_shifted) {
            double zgr = gz_re[c], zgi = gz_im[c], zgrad = gz_rad[c];
            double zmr = mz_re[c], zmi = mz_im[c], zmrad = mz_rad[c];
            double zga = s1_hypot(zgr, zgi) * 1.000001;
            double zma = s1_hypot(zmr, zmi) * 1.000001;
            double zpr = zgr * zmr - zgi * zmi;
            double zpi = zgr * zmi + zgi * zmr;
            double zprad = (zga * zmrad + zgrad * (zma + zmrad)) * 1.00001 + 3.5e-16 * zga * zma + 1e-300;
            double zpa = s1_hypot(zpr, zpi) * 1.000001;
            if (!isfinite(zpa) || !isfinite(zprad) || zpa > lim || zprad > lim) {
                #pragma omp atomic write
                u_ok = 0;
                continue;
            }
            uzr[c] = zpr; uzi[c] = zpi; az[c] = zpa; rz[c] = zprad;
            if (zpa + zprad > Mz) Mz = zpa + zprad;
        }
    }
    if (!u_ok) return 0;

    /* Scalar relative-radius envelope rho_rad: ONLY activate when strictly <= 1e-10
     * so one near-zero coset can NEVER inflate other cosets' radii! */
    int use_rrel = 1;
    double r0_rel_max = 0.0, rL_rel_max = 0.0;
    for (slong c = 0; c < n_cosets; c++) {
        if (!(a0[c] > 0.0)) { use_rrel = 0; break; }
        double q0 = r0[c] / a0[c];
        if (q0 > r0_rel_max) r0_rel_max = q0;
        if (is_shifted) {
            if (!(az[c] > 0.0)) { use_rrel = 0; break; }
            double qL = rz[c] / az[c];
            if (qL > rL_rel_max) rL_rel_max = qL;
        }
    }
    if (!is_shifted) rL_rel_max = r0_rel_max;
    double rho_rad = (r0_rel_max + rL_rel_max + r0_rel_max * rL_rel_max) * 1.00001;
    if (!isfinite(rho_rad) || rho_rad > 1e-10) use_rrel = 0;

    /* Tier 1: Certified AVX-512 1-Band FWHT directly in Euclidean double balls (s >= 6) */
    if (s >= 6) {
        slong e0_min = e0_si[0], e0_max = e0_si[0];
        for (slong c = 1; c < n_cosets; c++) {
            if (e0_si[c] < e0_min) e0_min = e0_si[c];
            if (e0_si[c] > e0_max) e0_max = e0_si[c];
        }
        slong ez_min = 0, ez_max = 0;
        if (is_shifted) {
            ez_min = ez_si[0]; ez_max = ez_si[0];
            for (slong c = 1; c < n_cosets; c++) {
                if (ez_si[c] < ez_min) ez_min = ez_si[c];
                if (ez_si[c] > ez_max) ez_max = ez_si[c];
            }
        }
        slong max_amp = is_shifted ? (ez_max + e0_max - ez_min) : (2 * e0_max - e0_min);
        slong amp_pos = (max_amp > 0) ? max_amp : 0;
        if (amp_pos <= 24) {
            double *f0r = dws->fw_re0, *f0i = dws->fw_im0;
            double L1_0 = 0.0, R1_0 = 0.0;
            for (slong c = 0; c < n_cosets; c++) {
                slong sh = e0_si[c] - e0_max;
                if (sh < -900) { f0r[c] = 0.0; f0i[c] = 0.0; R1_0 += M0 * s1_pow2_exact(-900); }
                else {
                    double sc = s1_pow2_exact(sh);
                    f0r[c] = u0r[c] * sc; f0i[c] = u0i[c] * sc;
                    L1_0 += a0[c] * sc; R1_0 += r0[c] * sc;
                }
            }
            double *fzr = dws->fw_rez, *fzi = dws->fw_imz;
            double L1_z = 0.0, R1_z = 0.0;
            if (is_shifted) {
                for (slong c = 0; c < n_cosets; c++) {
                    slong sh = ez_si[c] - ez_max;
                    if (sh < -900) { fzr[c] = 0.0; fzi[c] = 0.0; R1_z += Mz * s1_pow2_exact(-900); }
                    else {
                        double sc = s1_pow2_exact(sh);
                        fzr[c] = uzr[c] * sc; fzi[c] = uzi[c] * sc;
                        L1_z += az[c] * sc; R1_z += rz[c] * sc;
                    }
                }
            }
            const double g_s = 1.02 * (double)s * 1.1102230246251565e-16;
            s1_fwht_inplace_d(f0r, f0i, n_cosets);
            double err_F0 = R1_0 * 1.00001 + g_s * 1.42 * L1_0 + (double)s * (double)n_cosets * 1e-300;
            double err_Fz = err_F0;
            if (is_shifted) {
                s1_fwht_inplace_d(fzr, fzi, n_cosets);
                err_Fz = R1_z * 1.00001 + g_s * 1.42 * L1_z + (double)s * (double)n_cosets * 1e-300;
            }
            double *cr = is_shifted ? fzr : f0r;
            double *ci = is_shifted ? fzi : f0i;
            double sum_ep = 0.0, L1_p = 0.0;
            int fw_ok = 1;
            for (slong i = 0; i < n_cosets; i++) {
                double xr = f0r[i], xi = f0i[i];
                double yr = is_shifted ? fzr[i] : xr;
                double yi = is_shifted ? fzi[i] : xi;
                double pr = xr * yr - xi * yi;
                double pi = xr * yi + xi * yr;
                if (!isfinite(pr) || !isfinite(pi)) { fw_ok = 0; break; }
                cr[i] = pr; ci[i] = pi;
                double xa = s1_hypot(xr, xi) * 1.000001;
                double ya = is_shifted ? (s1_hypot(yr, yi) * 1.000001) : xa;
                sum_ep += (xa * err_Fz + ya * err_F0 + err_F0 * err_Fz) * 1.00001 + 3.5e-16 * xa * ya + 1e-300;
                L1_p += s1_hypot(pr, pi);
            }
            if (fw_ok) {
                s1_fwht_inplace_d(cr, ci, n_cosets);
                double inv_n = s1_pow2_exact(-s);
                double err_c = (sum_ep * 1.00001 + g_s * 1.42 * L1_p + (double)s * (double)n_cosets * 1e-300) * inv_n;
                if (isfinite(err_c) && err_c * s1_pow2_exact(amp_pos) <= s1_pow2_exact(-22)) {
                    const double *imr = is_shifted ? imz_re : im0_re;
                    const double *imi = is_shifted ? imz_im : im0_im;
                    const double *imrad = is_shifted ? imz_rad : im0_rad;
                    for (slong a = 0; a < n_cosets; a++) {
                        slong sh_a = (is_shifted ? (ez_max + e0_max - ez_si[a]) : (2 * e0_max - e0_si[a])) - s;
                        if (sh_a < -900 || sh_a > 900) { fw_ok = 0; break; }
                        double sc = s1_pow2_exact(sh_a);
                        double vr = cr[a] * sc, vi = ci[a] * sc;
                        double va = s1_hypot(vr, vi) * 1.000001;
                        double vrad = err_c * s1_pow2_exact(sh_a + s);
                        double mr = imr[a], mi = imi[a], mrad = imrad[a];
                        double ma = s1_hypot(mr, mi) * 1.000001;
                        G_re[a]  = vr * mr - vi * mi;
                        G_im[a]  = vr * mi + vi * mr;
                        G_rad[a] = (va * mrad + vrad * (ma + mrad)) * 1.00001 + 3.5e-16 * va * ma + 1e-300;
                        if (!isfinite(G_re[a]) || !isfinite(G_im[a]) || !isfinite(G_rad[a]) ||
                            fabs(G_re[a]) > lim || fabs(G_im[a]) > lim || G_rad[a] > lim) {
                            fw_ok = 0;
                            break;
                        }
                    }
                    if (fw_ok) {
                        if (stats) stats->fwht_calls++;
                        return 1;
                    }
                }
            }
        }

    }

    /* Tier 2 (Sparse) or Dense: 8-coset AVX-512 cache-line XOR-shuffle directly into (G_re, G_im, G_rad) */
    const int use_sparse = (eps_ok && ord0 != NULL && (eps_q < 2.0 * d_max_ub || eps_q < 0.5 * max_gap_lb));
    double max_pair_tail = 0.0, cs_gap_tail = 0.0, max_gz = 0.0;
    double *suf_g0 = dws->suf_sq_g0;
    if (use_sparse) {
        double max_g0 = 0.0;
        if (!is_shifted) {
            double last_m = s1_hypot(g0_re[ord0[n_cosets - 1]], g0_im[ord0[n_cosets - 1]]) + g0_rad[ord0[n_cosets - 1]];
            suf_g0[n_cosets - 1] = last_m * last_m;
            max_g0 = last_m;
            for (slong i = n_cosets - 2; i >= 0; i--) {
                slong c = ord0[i];
                double cm = s1_hypot(g0_re[c], g0_im[c]) + g0_rad[c];
                suf_g0[i] = suf_g0[i + 1] + cm * cm;
                if (cm > max_g0) max_g0 = cm;
            }
            for (slong c = 1; c < n_cosets; c++) {
                double cm = s1_hypot(g0_re[c], g0_im[c]) + g0_rad[c];
                cs_gap_tail += cm * cm;
            }
            max_pair_tail = max_g0 * max_g0 * pow_neg_shift * 1.0001;
            cs_gap_tail   = cs_gap_tail * pow_neg_shift * 1.0001;
        } else {
            double last_m = s1_hypot(g0_re[ord0[n_cosets - 1]], g0_im[ord0[n_cosets - 1]]) + g0_rad[ord0[n_cosets - 1]];
            suf_g0[n_cosets - 1] = last_m;
            max_g0 = last_m;
            for (slong i = n_cosets - 2; i >= 0; i--) {
                slong c = ord0[i];
                double cm = s1_hypot(g0_re[c], g0_im[c]) + g0_rad[c];
                suf_g0[i] = suf_g0[i + 1] + cm;
                if (cm > max_g0) max_g0 = cm;
            }
            double sum_g0 = 0.0;
            for (slong c = 0; c < n_cosets; c++) {
                double zm = s1_hypot(gz_re[c], gz_im[c]) + gz_rad[c];
                if (zm > max_gz) max_gz = zm;
                if (c >= 1) sum_g0 += s1_hypot(g0_re[c], g0_im[c]) + g0_rad[c];
            }
            max_pair_tail = max_g0 * max_gz * pow_neg_shift * 1.0001;
            cs_gap_tail   = max_gz * sum_g0 * pow_neg_shift * 1.0001;
        }
    }

    const double M_prod = is_shifted ? (M0 * Mz) : (M0 * M0);
    const double skip_de_unit = M_prod * s1_pow2_exact(fast_skip_de) * 1.00001;
    if (!isfinite(skip_de_unit) || !isfinite(max_pair_tail) || !isfinite(cs_gap_tail))
        return 0;

#if defined(__AVX512F__)
    static const int64_t perm_tbl[8][8] __attribute__((aligned(64))) = {
        {0, 1, 2, 3, 4, 5, 6, 7},
        {1, 0, 3, 2, 5, 4, 7, 6},
        {2, 3, 0, 1, 6, 7, 4, 5},
        {3, 2, 1, 0, 7, 6, 5, 4},
        {4, 5, 6, 7, 0, 1, 2, 3},
        {5, 4, 7, 6, 1, 0, 3, 2},
        {6, 7, 4, 5, 2, 3, 0, 1},
        {7, 6, 5, 4, 3, 2, 1, 0}
    };
#endif

    const double *uLr = is_shifted ? uzr : u0r;
    const double *uLi = is_shifted ? uzi : u0i;
    const double *aL  = is_shifted ? az  : a0;
    const double *rL  = is_shifted ? rz  : r0;
    const slong  *eL  = is_shifted ? ez_si : e0_si;
    const double *imr = is_shifted ? imz_re  : im0_re;
    const double *imi = is_shifted ? imz_im  : im0_im;
    const double *imrad = is_shifted ? imz_rad : im0_rad;
    const double g0r0 = g0_re[0], g0i0 = g0_im[0], g0rad0 = g0_rad[0];
    const double g0a0 = s1_hypot(g0r0, g0i0) * 1.000001;

    int fallback = 0;
    slong global_max_de = -1000000000L;

#if defined(__AVX512F__)
    /* L1/L2 XOR-Closed Cache-Blocked AVX-512 Path for s >= 16 (n_cosets >= 65536):
     * Below s = 16 (n_cosets <= 32768), the hot filter arrays (rank0 + dL_lb + eL <= 768 KB)
     * fit inside each core's 1 MB L2 cache (verified by A/B benchmark at s = 14: unblocked
     * 109.7 s vs B_XOR=256 116.4 s vs B_L2=4096 136.5 s). At s >= 16 (>= 1.5 MB hot / 3.5 MB
     * total -> L3 spill), partitioning into power-of-2 blocks of B_XOR = 256 (32 AVX-512 tiles)
     * keeps D_blk = A_blk ^ C_blk (14 KB) + accumulators (20 KB) L1D/L2-resident. */
    if (n_cosets >= 65536 && dws->bkt_c != NULL && dws->bkt_i != NULL &&
        dws->bkt_off != NULL && dws->bkt_cur != NULL &&
        (!use_sparse || d0_lb_ord[n_cosets >> 2] <= (is_shifted ? (d_max_ub + eps_q) : (0.5 * (d_max_ub + eps_q))))) {
        const slong b_shift = 8;               /* B_XOR = 256 cosets (14 KB D_blk in L1D) */
        const slong n_cblk  = n_cosets >> 8;   /* 256 at s=16 */
        const slong A_GRP   = 256;             /* 32 AVX-512 tiles per OpenMP chunk */
        const slong n_agrp  = n_cosets >> 8;
        const slong n_tiles = 32;

        slong *bkt_c   = dws->bkt_c;
        slong *bkt_i   = dws->bkt_i;
        slong *bkt_off = dws->bkt_off;
        slong *bkt_cur = dws->bkt_cur;

        uint64_t ord_sig = use_sparse ? s1_ord0_signature(ord0, n_cosets) : 0;
        if (use_sparse && (dws->bkt_ord0_ptr != ord0 || dws->bkt_n_cached != n_cosets || dws->bkt_ord0_sig != ord_sig)) {
            memset(bkt_off, 0, (size_t)(n_cblk + 1) * sizeof(slong));
            for (slong i = 0; i < n_cosets; i++)
                bkt_off[(ord0[i] >> b_shift) + 1]++;
            for (slong b = 0; b < n_cblk; b++) {
                bkt_off[b + 1] += bkt_off[b];
                bkt_cur[b] = bkt_off[b];
            }
            for (slong i = 0; i < n_cosets; i++) {
                slong c = ord0[i];
                slong cb = c >> b_shift;
                slong pos = bkt_cur[cb]++;
                bkt_c[pos] = c;
                bkt_i[pos] = i;
            }
            dws->bkt_ord0_ptr = ord0;
            dws->bkt_n_cached = n_cosets;
            dws->bkt_ord0_sig = ord_sig;
        }

        const double *dL_lb = is_shifted ? dz_lb : d0_lb;

        #pragma omp parallel if (!omp_in_parallel())
        {
            slong loc_max_de = -1000000000L;
            __m512i perm_v[8];
            for (int r = 0; r < 8; r++)
                perm_v[r] = _mm512_load_si512((const void *)perm_tbl[r]);
            const __m512i zero_i  = _mm512_set1_epi64(200LL);
            const __m512i one_i   = _mm512_set1_epi64(1LL);
            const __m512i fskip_v = _mm512_set1_epi64((long long)fast_skip_de);
            const __m512i bias_v  = _mm512_set1_epi64(1023LL);

            /* 20 KB stack-resident accumulators per thread (100% L1D!) */
            double  acc_re_b[256]      __attribute__((aligned(64)));
            double  acc_im_b[256]      __attribute__((aligned(64)));
            double  rad_acc_b[256]     __attribute__((aligned(64)));
            double  mag_acc_b[256]     __attribute__((aligned(64)));
            int64_t term_cnt_b[256]    __attribute__((aligned(64)));
            int64_t skip_cnt_b[256]    __attribute__((aligned(64)));
            int64_t skip_de_cnt_b[256] __attribute__((aligned(64)));
            int64_t max_de_b[256]      __attribute__((aligned(64)));
            slong   k_blk[256]         __attribute__((aligned(64)));
            double  cut_blk[256]       __attribute__((aligned(64)));
            slong   tile_k_blk[32];

            #pragma omp for schedule(dynamic, 1)
            for (slong A_grp = 0; A_grp < n_agrp; A_grp++) {
                int fb_chk;
                #pragma omp atomic read
                fb_chk = fallback;
                if (fb_chk) continue;

                const slong a_base0 = A_grp << 8;
                slong blk_max_k = 0;

                for (slong t = 0; t < n_tiles; t++) {
                    slong tk = 0;
                    const slong off_t = t << 3;
                    for (int r = 0; r < 8; r++) {
                        slong loc = off_t + r;
                        slong a = a_base0 + loc;
                        if (use_sparse && gap_lb != NULL && 0.5 * gap_lb[a] > eps_q) {
                            k_blk[loc] = 0;
                            cut_blk[loc] = -1.0;
                            if (!is_shifted) {
                                if (a == 0) {
                                    G_re[0]  = g0r0 * g0r0 - g0i0 * g0i0;
                                    G_im[0]  = 2.0 * g0r0 * g0i0;
                                    G_rad[0] = (2.0 * g0a0 * g0rad0 + g0rad0 * g0rad0) * 1.00001 +
                                               3.5e-16 * (g0a0 * g0a0) + cs_gap_tail + 1e-300;
                                } else {
                                    double ar = g0_re[a], ai = g0_im[a], arad = g0_rad[a];
                                    double aa = s1_hypot(ar, ai) * 1.000001;
                                    G_re[a]  = 2.0 * (g0r0 * ar - g0i0 * ai);
                                    G_im[a]  = 2.0 * (g0r0 * ai + g0i0 * ar);
                                    G_rad[a] = 2.0 * ((g0a0 * arad + g0rad0 * (aa + arad)) * 1.00001 +
                                               3.5e-16 * g0a0 * aa) + cs_gap_tail + 1e-300;
                                }
                            } else {
                                double ar = gz_re[a], ai = gz_im[a], arad = gz_rad[a];
                                double aa = s1_hypot(ar, ai) * 1.000001;
                                G_re[a]  = ar * g0r0 - ai * g0i0;
                                G_im[a]  = ar * g0i0 + ai * g0r0;
                                G_rad[a] = (aa * g0rad0 + arad * (g0a0 + g0rad0)) * 1.00001 +
                                           3.5e-16 * aa * g0a0 + cs_gap_tail + 1e-300;
                            }
                            if (0 > loc_max_de) loc_max_de = 0;
                        } else {
                            if (use_sparse) {
                                double cut_a = (is_shifted ? dz_ub[a] : d0_ub[a]) + eps_q;
                                double th = (is_shifted ? cut_a : (0.5 * cut_a)) * (1.0 + 1e-11);
                                slong kv = s1_lower_bound_d(d0_lb_ord, n_cosets, th);
                                k_blk[loc] = kv;
                                cut_blk[loc] = cut_a;
                                if (kv > tk) tk = kv;
                            } else {
                                k_blk[loc] = n_cosets;
                                cut_blk[loc] = 1e300;
                                tk = n_cosets;
                            }
                        }
                    }
                    tile_k_blk[t] = tk;
                    if (tk > blk_max_k) blk_max_k = tk;
                }
                if (blk_max_k <= 0) continue;

                memset(acc_re_b,      0, (size_t)A_GRP * sizeof(double));
                memset(acc_im_b,      0, (size_t)A_GRP * sizeof(double));
                memset(rad_acc_b,     0, (size_t)A_GRP * sizeof(double));
                memset(mag_acc_b,     0, (size_t)A_GRP * sizeof(double));
                memset(term_cnt_b,    0, (size_t)A_GRP * sizeof(int64_t));
                memset(skip_cnt_b,    0, (size_t)A_GRP * sizeof(int64_t));
                memset(skip_de_cnt_b, 0, (size_t)A_GRP * sizeof(int64_t));
                for (slong loc = 0; loc < A_GRP; loc++) max_de_b[loc] = -1000000000LL;

                for (slong C_blk = 0; C_blk < n_cblk; C_blk++) {
                    #pragma omp atomic read
                    fb_chk = fallback;
                    if (fb_chk) break;

                    const slong b_start = use_sparse ? bkt_off[C_blk]     : (C_blk << b_shift);
                    const slong b_end   = use_sparse ? bkt_off[C_blk + 1] : ((C_blk + 1) << b_shift);
                    if (b_start >= b_end) continue;
                    if (use_sparse && bkt_i[b_start] >= blk_max_k) continue;

                    for (slong t = 0; t < n_tiles; t++) {
                        const slong tile_k = tile_k_blk[t];
                        if (tile_k <= 0) continue;
                        if (use_sparse && bkt_i[b_start] >= tile_k) continue;

                        const slong off_t = t << 3;
                        const slong base  = a_base0 + off_t;

                        __m512d acc_re  = _mm512_load_pd(acc_re_b  + off_t);
                        __m512d acc_im  = _mm512_load_pd(acc_im_b  + off_t);
                        __m512d rad_acc = _mm512_load_pd(rad_acc_b + off_t);
                        __m512d mag_acc = _mm512_load_pd(mag_acc_b + off_t);
                        __m512i term_cnt_v    = _mm512_load_si512((const void *)(term_cnt_b    + off_t));
                        __m512i skip_cnt_v    = _mm512_load_si512((const void *)(skip_cnt_b    + off_t));
                        __m512i skip_de_cnt_v = _mm512_load_si512((const void *)(skip_de_cnt_b + off_t));
                        __m512i max_de_v      = _mm512_load_si512((const void *)(max_de_b      + off_t));

                        const __m512i kv_v  = _mm512_load_si512((const void *)(k_blk + off_t));
                        const __m512d cut_v = _mm512_load_pd(cut_blk + off_t);
                        const __m512i ea_v  = _mm512_loadu_si512((const void *)(eL + base));
                        const __m512i sym_sh_v = (!is_shifted)
                            ? ((base == 0) ? _mm512_setr_epi64(0, 1, 1, 1, 1, 1, 1, 1) : _mm512_set1_epi64(1))
                            : _mm512_setzero_si512();
                        const __m512i sym_wt_v = (!is_shifted)
                            ? ((base == 0) ? _mm512_setr_epi64(1, 2, 2, 2, 2, 2, 2, 2) : _mm512_set1_epi64(2))
                            : one_i;

                        for (slong p = b_start; p < b_end; p++) {
                            const slong i = use_sparse ? bkt_i[p] : p;
                            if (i >= tile_k) break;
                            const slong c = use_sparse ? bkt_c[p] : p;
                            const int c_low = (int)(c & 7);
                            const slong blk = (c ^ base) & ~((slong)7);
                            const __m512i pv = perm_v[c_low];

                            __mmask8 m_visit = _mm512_cmpgt_epi64_mask(kv_v, _mm512_set1_epi64((long long)i));
                            if (!is_shifted) {
                                __m512i ca_v = _mm512_add_epi64(_mm512_set1_epi64((long long)blk), pv);
                                __mmask8 m_gt = _mm512_cmpgt_epi64_mask(_mm512_set1_epi64((long long)c), ca_v);
                                if (use_sparse) {
                                    __m512i rca_v = _mm512_permutexvar_epi64(pv, _mm512_loadu_si512((const void *)(rank0 + blk)));
                                    __mmask8 m_rk = _mm512_cmplt_epi64_mask(rca_v, kv_v);
                                    m_visit = (__mmask8)(m_visit & ~(m_rk & m_gt));
                                } else {
                                    m_visit = (__mmask8)(m_visit & ~m_gt);
                                }
                            }
                            if (!m_visit) continue;

                            __mmask8 m_alive = m_visit;
                            if (use_sparse) {
                                __m512d dc_v  = _mm512_set1_pd(d0_lb_ord[i]);
                                __m512d dca_v = _mm512_permutexvar_pd(pv, _mm512_loadu_pd(dL_lb + blk));
                                __mmask8 m_dead = _mm512_mask_cmp_pd_mask(m_visit, _mm512_add_pd(dc_v, dca_v), cut_v, _CMP_GT_OQ);
                                if (m_dead)
                                    skip_cnt_v = _mm512_mask_add_epi64(skip_cnt_v, m_dead, skip_cnt_v, sym_wt_v);
                                m_alive = (__mmask8)(m_visit & ~m_dead);
                                if (!m_alive) continue;
                            }

                            __m512i eca_v = _mm512_permutexvar_epi64(pv, _mm512_loadu_si512((const void *)(eL + blk)));
                            __m512i ec_v  = _mm512_set1_epi64((long long)e0_si[c]);
                            __m512i de_v  = _mm512_sub_epi64(_mm512_add_epi64(eca_v, ec_v), ea_v);

                            if (__builtin_expect(_mm512_mask_cmpgt_epi64_mask(m_alive, de_v, zero_i) != 0, 0)) {
                                #pragma omp atomic write
                                fallback = 1;
                                break;
                            }
                            max_de_v = _mm512_mask_max_epi64(max_de_v, m_alive, max_de_v, de_v);

                            __mmask8 m_tiny = _mm512_mask_cmplt_epi64_mask(m_alive, de_v, fskip_v);
                            if (m_tiny)
                                skip_de_cnt_v = _mm512_mask_add_epi64(skip_de_cnt_v, m_tiny, skip_de_cnt_v, sym_wt_v);

                            __mmask8 m_do = (__mmask8)(m_alive & ~m_tiny);
                            if (!m_do) continue;

                            __m512i k_v = _mm512_add_epi64(de_v, sym_sh_v);
                            __m512d scale_v = _mm512_castsi512_pd(
                                _mm512_slli_epi64(_mm512_maskz_add_epi64(m_do, k_v, bias_v), 52));

                            __m512d ur_c  = _mm512_set1_pd(u0r[c]);
                            __m512d ui_c  = _mm512_set1_pd(u0i[c]);
                            __m512d ur_ca = _mm512_permutexvar_pd(pv, _mm512_load_pd(uLr + blk));
                            __m512d ui_ca = _mm512_permutexvar_pd(pv, _mm512_load_pd(uLi + blk));

                            __m512d pr = _mm512_fmsub_pd(ur_ca, ur_c, _mm512_mul_pd(ui_ca, ui_c));
                            __m512d pi = _mm512_fmadd_pd(ur_ca, ui_c, _mm512_mul_pd(ui_ca, ur_c));

                            acc_re = _mm512_mask3_fmadd_pd(scale_v, pr, acc_re, m_do);
                            acc_im = _mm512_mask3_fmadd_pd(scale_v, pi, acc_im, m_do);

                            __m512d a_c  = _mm512_set1_pd(a0[c]);
                            __m512d r_c  = _mm512_set1_pd(r0[c]);
                            __m512d a_ca = _mm512_permutexvar_pd(pv, _mm512_load_pd(aL + blk));
                            __m512d r_ca = _mm512_permutexvar_pd(pv, _mm512_load_pd(rL + blk));

                            __m512d r_term = _mm512_fmadd_pd(a_c, r_ca, _mm512_mul_pd(r_c, _mm512_add_pd(a_ca, r_ca)));
                            __m512d m_term = _mm512_mul_pd(a_c, a_ca);
                            rad_acc = _mm512_mask3_fmadd_pd(scale_v, r_term, rad_acc, m_do);
                            mag_acc = _mm512_mask3_fmadd_pd(scale_v, m_term, mag_acc, m_do);
                            term_cnt_v = _mm512_mask_add_epi64(term_cnt_v, m_do, term_cnt_v, one_i);
                        }

                        _mm512_store_pd(acc_re_b  + off_t, acc_re);
                        _mm512_store_pd(acc_im_b  + off_t, acc_im);
                        _mm512_store_pd(rad_acc_b + off_t, rad_acc);
                        _mm512_store_pd(mag_acc_b + off_t, mag_acc);
                        _mm512_store_si512((void *)(term_cnt_b    + off_t), term_cnt_v);
                        _mm512_store_si512((void *)(skip_cnt_b    + off_t), skip_cnt_v);
                        _mm512_store_si512((void *)(skip_de_cnt_b + off_t), skip_de_cnt_v);
                        _mm512_store_si512((void *)(max_de_b      + off_t), max_de_v);
                    }
                }

                #pragma omp atomic read
                fb_chk = fallback;
                if (fb_chk) continue;

                for (slong loc = 0; loc < A_GRP; loc++) {
                    if (k_blk[loc] <= 0) continue;
                    slong a = a_base0 + loc;
                    if ((slong)max_de_b[loc] > loc_max_de) loc_max_de = (slong)max_de_b[loc];

                    double cnt_d = (double)term_cnt_b[loc];
                    double acc_rad = rad_acc_b[loc] * 1.00001 +
                                     (1.65e-16 * (cnt_d + 3.0)) * mag_acc_b[loc] +
                                     (cnt_d + 8.0) * 1e-300 +
                                     (double)skip_de_cnt_b[loc] * skip_de_unit;
                    double ar = acc_re_b[loc], ai = acc_im_b[loc];
                    double aa = s1_hypot(ar, ai) * 1.000001;

                    double mr = imr[a], mi = imi[a], mrad = imrad[a];
                    double ma = s1_hypot(mr, mi) * 1.000001;
                    double gr = ar * mr - ai * mi;
                    double gi = ar * mi + ai * mr;
                    double grad = (aa * mrad + acc_rad * (ma + mrad)) * 1.00001 + 3.5e-16 * aa * ma + 1e-300;

                    if (use_sparse) {
                        if (k_blk[loc] < n_cosets) {
                            double t_suf = is_shifted ? (suf_g0[k_blk[loc]] * max_gz * pow_neg_shift * 1.0001)
                                                      : (suf_g0[k_blk[loc]] * pow_neg_shift * 1.0001);
                            grad += t_suf;
                        }
                        if (skip_cnt_b[loc] > 0)
                            grad += (double)skip_cnt_b[loc] * max_pair_tail;
                    }

                    if (!isfinite(gr) || !isfinite(gi) || !isfinite(grad) || grad < 0.0 ||
                        fabs(gr) > lim || fabs(gi) > lim || grad > lim) {
                        #pragma omp atomic write
                        fallback = 1;
                        break;
                    }
                    G_re[a]  = gr;
                    G_im[a]  = gi;
                    G_rad[a] = grad;
                }
            }

            #pragma omp critical(s1_eb_step_blk_mde)
            {
                if (loc_max_de > global_max_de) global_max_de = loc_max_de;
            }
        }

        if (fallback) return 0;
        if (stats) {
            stats->ldexp_calls++;
            if (global_max_de > stats->max_delta_exp)
                stats->max_delta_exp = global_max_de;
        }
        return 1;
    }
#endif

    #pragma omp parallel if (!omp_in_parallel() && n_cosets >= 256)
    {
        slong loc_max_de = -1000000000L;

        #pragma omp for schedule(dynamic, 4)
        for (slong base = 0; base < n_cosets; base += 8) {
            int fb_chk;
            #pragma omp atomic read
            fb_chk = fallback;
            if (fb_chk) continue;

            int any_work = 0;
            slong k_arr[8];
            double cut_arr[8];
            slong tile_k = 0;

            for (int r = 0; r < 8; r++) {
                slong a = base + r;
                if (use_sparse && gap_lb != NULL && 0.5 * gap_lb[a] > eps_q) {
                    k_arr[r] = 0;
                    cut_arr[r] = -1.0;
                    if (!is_shifted) {
                        if (a == 0) {
                            G_re[0]  = g0r0 * g0r0 - g0i0 * g0i0;
                            G_im[0]  = 2.0 * g0r0 * g0i0;
                            G_rad[0] = (2.0 * g0a0 * g0rad0 + g0rad0 * g0rad0) * 1.00001 +
                                       3.5e-16 * (g0a0 * g0a0) + cs_gap_tail + 1e-300;
                        } else {
                            double ar = g0_re[a], ai = g0_im[a], arad = g0_rad[a];
                            double aa = s1_hypot(ar, ai) * 1.000001;
                            G_re[a]  = 2.0 * (g0r0 * ar - g0i0 * ai);
                            G_im[a]  = 2.0 * (g0r0 * ai + g0i0 * ar);
                            G_rad[a] = 2.0 * ((g0a0 * arad + g0rad0 * (aa + arad)) * 1.00001 +
                                       3.5e-16 * g0a0 * aa) + cs_gap_tail + 1e-300;
                        }
                    } else {
                        double ar = gz_re[a], ai = gz_im[a], arad = gz_rad[a];
                        double aa = s1_hypot(ar, ai) * 1.000001;
                        G_re[a]  = ar * g0r0 - ai * g0i0;
                        G_im[a]  = ar * g0i0 + ai * g0r0;
                        G_rad[a] = (aa * g0rad0 + arad * (g0a0 + g0rad0)) * 1.00001 +
                                   3.5e-16 * aa * g0a0 + cs_gap_tail + 1e-300;
                    }
                    if (0 > loc_max_de) loc_max_de = 0;
                } else {
                    any_work = 1;
                    if (use_sparse) {
                        double cut_a = (is_shifted ? dz_ub[a] : d0_ub[a]) + eps_q;
                        double th = (is_shifted ? cut_a : (0.5 * cut_a)) * (1.0 + 1e-11);
                        slong kv = s1_lower_bound_d(d0_lb_ord, n_cosets, th);
                        k_arr[r] = kv;
                        cut_arr[r] = cut_a;
                        if (kv > tile_k) tile_k = kv;
                    } else {
                        k_arr[r] = n_cosets;
                        cut_arr[r] = 1e300;
                        tile_k = n_cosets;
                    }
                }
            }
            if (!any_work) continue;

            double acc_re_arr[8]  __attribute__((aligned(64)));
            double acc_im_arr[8]  __attribute__((aligned(64)));
            double rad_acc_arr[8] __attribute__((aligned(64)));
            double mag_acc_arr[8] __attribute__((aligned(64)));
            int64_t term_cnt_arr[8]    __attribute__((aligned(64)));
            int64_t skip_cnt_arr[8]    __attribute__((aligned(64)));
            int64_t skip_de_cnt_arr[8] __attribute__((aligned(64)));
            int64_t max_de_arr[8]      __attribute__((aligned(64)));

#if defined(__AVX512F__)
            __m512d acc_re  = _mm512_setzero_pd();
            __m512d acc_im  = _mm512_setzero_pd();
            __m512d rad_acc = _mm512_setzero_pd();
            __m512d mag_acc = _mm512_setzero_pd();
            __m512i term_cnt_v    = _mm512_setzero_si512();
            __m512i skip_cnt_v    = _mm512_setzero_si512();
            __m512i skip_de_cnt_v = _mm512_setzero_si512();
            __m512i max_de_v      = _mm512_set1_epi64(-1000000000LL);

            __m512i kv_v    = _mm512_loadu_si512((const void *)k_arr);
            __m512d cut_v   = _mm512_loadu_pd(cut_arr);
            __m512i ea_v    = _mm512_loadu_si512((const void *)(eL + base));
            __m512i zero_i  = _mm512_set1_epi64(200LL);
            __m512i one_i   = _mm512_set1_epi64(1LL);
            __m512i fskip_v = _mm512_set1_epi64((long long)fast_skip_de);
            __m512i bias_v  = _mm512_set1_epi64(1023LL);
            __m512i sym_sh_v = (!is_shifted)
                ? ((base == 0) ? _mm512_setr_epi64(0, 1, 1, 1, 1, 1, 1, 1) : _mm512_set1_epi64(1))
                : _mm512_setzero_si512();
            __m512i sym_wt_v = (!is_shifted)
                ? ((base == 0) ? _mm512_setr_epi64(1, 2, 2, 2, 2, 2, 2, 2) : _mm512_set1_epi64(2))
                : one_i;

            __m512i perm_v[8];
            for (int r = 0; r < 8; r++)
                perm_v[r] = _mm512_load_si512((const void *)perm_tbl[r]);

            const double *dL_lb_u = is_shifted ? dz_lb : d0_lb;
            for (slong i = 0; i < tile_k; i++) {
                const slong c = use_sparse ? ord0[i] : i;
                const int c_low = (int)(c & 7);
                const slong c_blk = c & ~((slong)7);
                const slong blk = (c ^ base) & ~((slong)7);
                const __m512i pv = perm_v[c_low];

                __mmask8 m_visit = _mm512_cmpgt_epi64_mask(kv_v, _mm512_set1_epi64((long long)i));
                if (!is_shifted && blk <= c_blk) {
                    /* When blk > c_blk, every lane has ca >= blk > c, so m_gt == 0 identically! */
                    __m512i ca_v = _mm512_add_epi64(_mm512_set1_epi64((long long)blk), pv);
                    __mmask8 m_gt = _mm512_cmpgt_epi64_mask(_mm512_set1_epi64((long long)c), ca_v);
                    if (use_sparse) {
                        __m512i rca_v = _mm512_permutexvar_epi64(pv, _mm512_loadu_si512((const void *)(rank0 + blk)));
                        __mmask8 m_rk = _mm512_cmplt_epi64_mask(rca_v, kv_v);
                        m_visit = (__mmask8)(m_visit & ~(m_rk & m_gt));
                    } else {
                        m_visit = (__mmask8)(m_visit & ~m_gt);
                    }
                }
                if (!m_visit) continue;

                __mmask8 m_alive = m_visit;
                if (use_sparse) {
                    __m512d dc_v  = _mm512_set1_pd(d0_lb_ord[i]);
                    __m512d dca_v = _mm512_permutexvar_pd(pv, _mm512_loadu_pd(dL_lb_u + blk));
                    __mmask8 m_dead = _mm512_mask_cmp_pd_mask(m_visit, _mm512_add_pd(dc_v, dca_v), cut_v, _CMP_GT_OQ);
                    if (m_dead)
                        skip_cnt_v = _mm512_mask_add_epi64(skip_cnt_v, m_dead, skip_cnt_v, sym_wt_v);
                    m_alive = (__mmask8)(m_visit & ~m_dead);
                    if (!m_alive) continue;
                }

                __m512i eca_v = _mm512_permutexvar_epi64(pv, _mm512_loadu_si512((const void *)(eL + blk)));
                __m512i ec_v  = _mm512_set1_epi64((long long)e0_si[c]);
                __m512i de_v  = _mm512_sub_epi64(_mm512_add_epi64(eca_v, ec_v), ea_v);

                if (__builtin_expect(_mm512_mask_cmpgt_epi64_mask(m_alive, de_v, zero_i) != 0, 0)) {
                    #pragma omp atomic write
                    fallback = 1;
                    break;
                }
                max_de_v = _mm512_mask_max_epi64(max_de_v, m_alive, max_de_v, de_v);

                __mmask8 m_tiny = _mm512_mask_cmplt_epi64_mask(m_alive, de_v, fskip_v);
                if (m_tiny)
                    skip_de_cnt_v = _mm512_mask_add_epi64(skip_de_cnt_v, m_tiny, skip_de_cnt_v, sym_wt_v);

                __mmask8 m_do = (__mmask8)(m_alive & ~m_tiny);
                if (!m_do) continue;

                __m512i k_v = _mm512_add_epi64(de_v, sym_sh_v);
                __m512d scale_v = _mm512_castsi512_pd(
                    _mm512_slli_epi64(_mm512_maskz_add_epi64(m_do, k_v, bias_v), 52));

                __m512d ur_c  = _mm512_set1_pd(u0r[c]);
                __m512d ui_c  = _mm512_set1_pd(u0i[c]);
                __m512d ur_ca = _mm512_permutexvar_pd(pv, _mm512_load_pd(uLr + blk));
                __m512d ui_ca = _mm512_permutexvar_pd(pv, _mm512_load_pd(uLi + blk));

                __m512d pr = _mm512_fmsub_pd(ur_ca, ur_c, _mm512_mul_pd(ui_ca, ui_c));
                __m512d pi = _mm512_fmadd_pd(ur_ca, ui_c, _mm512_mul_pd(ui_ca, ur_c));

                acc_re = _mm512_mask3_fmadd_pd(scale_v, pr, acc_re, m_do);
                acc_im = _mm512_mask3_fmadd_pd(scale_v, pi, acc_im, m_do);

                __m512d a_c  = _mm512_set1_pd(a0[c]);
                __m512d a_ca = _mm512_permutexvar_pd(pv, _mm512_load_pd(aL + blk));
                __m512d m_term = _mm512_mul_pd(a_c, a_ca);
                mag_acc = _mm512_mask3_fmadd_pd(scale_v, m_term, mag_acc, m_do);
                if (!use_rrel) {
                    __m512d r_c  = _mm512_set1_pd(r0[c]);
                    __m512d r_ca = _mm512_permutexvar_pd(pv, _mm512_load_pd(rL + blk));
                    __m512d r_term = _mm512_fmadd_pd(a_c, r_ca, _mm512_mul_pd(r_c, _mm512_add_pd(a_ca, r_ca)));
                    rad_acc = _mm512_mask3_fmadd_pd(scale_v, r_term, rad_acc, m_do);
                }
                term_cnt_v = _mm512_mask_add_epi64(term_cnt_v, m_do, term_cnt_v, one_i);
            }

            if (use_rrel) {
                rad_acc = _mm512_mul_pd(_mm512_set1_pd(rho_rad), mag_acc);
            }

            _mm512_store_pd(acc_re_arr,  acc_re);
            _mm512_store_pd(acc_im_arr,  acc_im);
            _mm512_store_pd(rad_acc_arr, rad_acc);
            _mm512_store_pd(mag_acc_arr, mag_acc);
            _mm512_store_si512((void *)term_cnt_arr,    term_cnt_v);
            _mm512_store_si512((void *)skip_cnt_arr,    skip_cnt_v);
            _mm512_store_si512((void *)skip_de_cnt_arr, skip_de_cnt_v);
            _mm512_store_si512((void *)max_de_arr,      max_de_v);
#else
            for (int r = 0; r < 8; r++) {
                acc_re_arr[r] = 0.0; acc_im_arr[r] = 0.0;
                rad_acc_arr[r] = 0.0; mag_acc_arr[r] = 0.0;
                term_cnt_arr[r] = 0; skip_cnt_arr[r] = 0;
                skip_de_cnt_arr[r] = 0; max_de_arr[r] = -1000000000LL;
            }
            for (int r = 0; r < 8; r++) {
                slong kv = k_arr[r];
                if (kv <= 0) continue;
                slong a = base + r;
                slong ea = eL[a];
                double cut_a = cut_arr[r];
                int sym_sh = (!is_shifted && a != 0) ? 1 : 0;
                int sym_wt = (!is_shifted && a != 0) ? 2 : 1;
                double ar = 0.0, ai = 0.0, ra = 0.0, ma = 0.0;
                int64_t tc = 0, sc = 0, sdc = 0, mde = -1000000000LL;
                const double *dL_lb = is_shifted ? dz_lb : d0_lb;
                for (slong i = 0; i < kv; i++) {
                    slong c = use_sparse ? ord0[i] : i;
                    slong ca = c ^ a;
                    if (!is_shifted) {
                        if (use_sparse ? (rank0[ca] < kv && c > ca) : (c > ca)) continue;
                    }
                    if (use_sparse && d0_lb_ord[i] + dL_lb[ca] > cut_a) { sc += sym_wt; continue; }
                    slong de = eL[ca] + e0_si[c] - ea;
                    if (de > 200) {
                        #pragma omp atomic write
                        fallback = 1;
                        break;
                    }
                    if (de > mde) mde = de;
                    if (de < fast_skip_de) { sdc += sym_wt; continue; }
                    double scale = s1_pow2_exact(de + sym_sh);
                    ar += scale * (uLr[ca] * u0r[c] - uLi[ca] * u0i[c]);
                    ai += scale * (uLr[ca] * u0i[c] + uLi[ca] * u0r[c]);
                    ra += scale * (a0[c] * rL[ca] + r0[c] * (aL[ca] + rL[ca]));
                    ma += scale * (a0[c] * aL[ca]);
                    tc++;
                }
                acc_re_arr[r] = ar; acc_im_arr[r] = ai;
                rad_acc_arr[r] = ra; mag_acc_arr[r] = ma;
                term_cnt_arr[r] = tc; skip_cnt_arr[r] = sc;
                skip_de_cnt_arr[r] = sdc; max_de_arr[r] = mde;
            }
#endif

            #pragma omp atomic read
            fb_chk = fallback;
            if (fb_chk) continue;

            for (int r = 0; r < 8; r++) {
                if (k_arr[r] <= 0) continue;
                slong a = base + r;
                if ((slong)max_de_arr[r] > loc_max_de) loc_max_de = (slong)max_de_arr[r];

                /* Euclidean ball radius of acc (NOTE: sqrt(2) applies ONLY to the 2^{-53}
                 * floating-point rounding term, NOT to rad_acc which is ALREADY Euclidean!) */
                double cnt_d = (double)term_cnt_arr[r];
                double acc_rad = rad_acc_arr[r] * 1.00001 +
                                 (1.65e-16 * (cnt_d + 3.0)) * mag_acc_arr[r] +
                                 (cnt_d + 8.0) * 1e-300 +
                                 (double)skip_de_cnt_arr[r] * skip_de_unit;
                double ar = acc_re_arr[r], ai = acc_im_arr[r];
                double aa = s1_hypot(ar, ai) * 1.000001;

                /* Multiply acc by inv_m[a] in Euclidean ball arithmetic */
                double mr = imr[a], mi = imi[a], mrad = imrad[a];
                double ma = s1_hypot(mr, mi) * 1.000001;
                double gr = ar * mr - ai * mi;
                double gi = ar * mi + ai * mr;
                double grad = (aa * mrad + acc_rad * (ma + mrad)) * 1.00001 + 3.5e-16 * aa * ma + 1e-300;

                /* Add exact tropical-slack tail enclosure (already unnormalized by inv_m!) */
                if (use_sparse) {
                    if (k_arr[r] < n_cosets) {
                        double t_suf = is_shifted ? (suf_g0[k_arr[r]] * max_gz * pow_neg_shift * 1.0001)
                                                  : (suf_g0[k_arr[r]] * pow_neg_shift * 1.0001);
                        grad += t_suf;
                    }
                    if (skip_cnt_arr[r] > 0)
                        grad += (double)skip_cnt_arr[r] * max_pair_tail;
                }

                if (!isfinite(gr) || !isfinite(gi) || !isfinite(grad) || grad < 0.0 ||
                    fabs(gr) > lim || fabs(gi) > lim || grad > lim) {
                    #pragma omp atomic write
                    fallback = 1;
                    break;
                }
                G_re[a]  = gr;
                G_im[a]  = gi;
                G_rad[a] = grad;
            }
        }

        #pragma omp critical(s1_eb_step_mde)
        {
            if (loc_max_de > global_max_de) global_max_de = loc_max_de;
        }
    }

    if (fallback) return 0;
    if (stats) {
        stats->ldexp_calls++;
        if (global_max_de > stats->max_delta_exp)
            stats->max_delta_exp = global_max_de;
    }
    return 1;
}

/* Certified Euclidean complex sqrt locked to half-plane of `hint` (strict_arc=0: Re > 0;
 * strict_arc=1: Re >= 3/4 |w||h| AND |w - h|/max(|w|,|h|) < 0.35).
 * Uses exact Maclaurin positivity bound: |sqrt(G+d) - sqrt(G)| <= r / (sqrt(|G|) + sqrt(|G|-r)). */
static inline int s1_eb_sqrt_lock_one(
    double *wr_out, double *wi_out, double *wrad_out,
    double gr, double gi, double grad,
    double hr, double hi, double hrad,
    int strict_arc,
    double *step_rat_io)
{
    double r = s1_hypot(gr, gi);
    double r_lb = r * (1.0 - 1e-14) - grad;
    if (!(r_lb > 0.0) || !isfinite(r_lb))
        return 0;

    double wr, wi;
    if (gr >= 0.0) {
        wr = sqrt(0.5 * (r + gr));
        wi = (wr > 0.0) ? (0.5 * gi / wr) : 0.0;
    } else {
        double wi_abs = sqrt(0.5 * (r - gr));
        wr = (wi_abs > 0.0) ? (0.5 * fabs(gi) / wi_abs) : 0.0;
        wi = (gi >= 0.0) ? wi_abs : -wi_abs;
    }
    double sr = sqrt(r);
    double wrad = (grad / (sr + sqrt(r_lb))) * 1.00001 + 8.0e-16 * sr + 1e-300;
    if (!isfinite(wr) || !isfinite(wi) || !isfinite(wrad))
        return 0;

    double ha = s1_hypot(hr, hi);
    double wa = sr;
    double dot = wr * hr + wi * hi;
    double dot_err = (wrad * (ha + hrad) + hrad * wa) * 1.00001 + 6.0e-16 * wa * ha + 1e-300;

    if (dot < -dot_err) {
        wr = -wr;
        wi = -wi;
        dot = -dot;
    } else if (!(dot > dot_err)) {
        return 0;
    }

    if (strict_arc) {
        double w_ub = wa * 1.000001 + wrad;
        double h_ub = ha * 1.000001 + hrad;
        double w_lb = wa * (1.0 - 1e-14) - wrad;
        double h_lb = ha * (1.0 - 1e-14) - hrad;
        if (dot - dot_err < 0.75 * w_ub * h_ub) {
            if (w_lb > 0.0 && h_lb > 0.0 && dot + dot_err < 0.75 * w_lb * h_lb)
                return -1; /* certified reject: definitely violates 3/4 cosine guard */
            return 0;
        }
        double dr = wr - hr, di = wi - hi;
        double dn = s1_hypot(dr, di);
        double diff_ub = dn * 1.000001 + wrad + hrad + 1e-300;
        double diff_lb = dn * (1.0 - 1e-14) - wrad - hrad;
        double mx_lb = (w_lb > h_lb) ? w_lb : h_lb;
        double mx_ub = (w_ub > h_ub) ? w_ub : h_ub;
        if (!(mx_lb > 0.0)) return 0;
        double srat = (diff_ub / mx_lb) * 1.00001;
        if (!(srat < 0.35)) {
            if (diff_lb > 0.0 && diff_lb >= 0.35 * mx_ub)
                return -1; /* certified reject: definitely violates 0.35 step guard */
            return 0;
        }
        if (step_rat_io && srat > *step_rat_io) *step_rat_io = srat;
    }

    *wr_out   = wr;
    *wi_out   = wi;
    *wrad_out = wrad;
    return 1;
}

/* ============================================================================
 * Public Full-Point Certified Euclidean AVX-512 Pass for Stream-PC
 * ============================================================================ */

int s1_fast_stream_circle_point(
    arb_ptr D_sum_0,
    arb_ptr D_sum_z,
    double *D2_0,
    double *D2_z,
    double *F1_re_0,
    double *F1_im_0,
    double *F1_rad_0,
    double *F1_re_z,
    double *F1_im_z,
    double *F1_rad_z,
    double cm,
    double sm,
    double *max_rel_out,
    const uint8_t *act0,
    const uint8_t *actz,
    const double *G0_ctr_re,
    const double *G0_ctr_im,
    const double *G0_ctr_rad,
    const double *G0_ctr_abs_lb,
    const double *Gz_ctr_re,
    const double *Gz_ctr_im,
    const double *Gz_ctr_rad,
    const double *Gz_ctr_abs_lb,
    const double *lock0_re,
    const double *lock0_im,
    const double *lock0_rad,
    const double *lockz_re,
    const double *lockz_im,
    const double *lockz_rad,
    const acb_t w_m,
    double pre_tail0_ub,
    double pre_tailz_ub,
    const s1_dball_ctx_t *dctx,
    const double *d0_lb,
    const double *d0_lb_ord,
    const double *d0_ub,
    const double *dz_lb,
    const double *dz_ub,
    const double *gap0_lb,
    const double *gapz_lb,
    const slong *ord0,
    const slong *rank0,
    double d_max_ub,
    double min_gap0_lb,
    double max_gap0_lb,
    double min_gapz_lb,
    double max_gapz_lb,
    int sparse_bounds_ok,
    slong stage1_eff_bits,
    slong j_top,
    slong J_act_top,
    slong J_seed,
    slong P_pc,
    s1_dball_ws_t *dws,
    theta_doubling_stats_t *stats)
{
    if (P_pc > 64 || dctx == NULL || !dctx->valid || dws == NULL ||
        !dws->full_valid || j_top <= J_act_top || j_top >= 1022 ||
        j_top >= dws->J_cap || j_top >= dctx->J_cap || J_seed >= dctx->J_cap)
        return 0;

    const slong s = dctx->s;
    const slong n_cosets = dctx->n_cosets;
    const int is_shifted = ((D_sum_z != NULL || D2_z != NULL) && dctx->is_shifted && lockz_re != NULL);

    /* Unpack tau_0 = 2 * w_m into certified Euclidean double ball */
    if (!acb_is_finite(w_m)) return 0;
    double wr0 = arf_get_d(arb_midref(acb_realref(w_m)), ARF_RND_NEAR);
    double wi0 = arf_get_d(arb_midref(acb_imagref(w_m)), ARF_RND_NEAR);
    double wr_rad = mag_get_d(arb_radref(acb_realref(w_m))) * 1.000001 + fabs(wr0) * 1.12e-16 + 1e-300;
    double wi_rad = mag_get_d(arb_radref(acb_imagref(w_m))) * 1.000001 + fabs(wi0) * 1.12e-16 + 1e-300;
    double tr = 2.0 * wr0, ti = 2.0 * wi0;
    double t_rad = 2.0 * s1_hypot(wr_rad, wi_rad) * 1.000001;
    double tau0_re_lb = tr * (1.0 - 1e-14) - t_rad;
    if (!(tau0_re_lb > 0.0) || !isfinite(tr) || !isfinite(ti) || !isfinite(t_rad))
        return 0;

    const slong shift_bits = stage1_eff_bits + s + 6;
    const slong skip_de_thresh = -(stage1_eff_bits + s + 4);

    /* Find j_exp <= j_top: levels l >= j_exp collapse in O(1) via Tier-0 Parallelogram-Gap
     * and NEVER touch e_lvl/m_lvl/inv_m_lvl! Avoiding useless squarings saves work AND
     * eliminates 2^{j_top} squaring radius blowup / exponent overflow at high tau. */
    slong j_exp = j_top;
    if (sparse_bounds_ok && shift_bits <= 900) {
        double mg_both = is_shifted ? ((min_gap0_lb < min_gapz_lb) ? min_gap0_lb : min_gapz_lb) : min_gap0_lb;
        const double PI_LB  = 3.14159265358979;
        const double LN2_UB = 0.693147180559946;
        while (j_exp > 0) {
            double tl = tau0_re_lb * s1_pow2_exact(j_exp - 1);
            if (!isfinite(tl) || !(tl > 0.0)) break;
            double eq = ((double)(shift_bits + 3) * (LN2_UB / PI_LB)) / tl;
            eq += (3.0 * d_max_ub + eq) * s1_pow2_exact(-43);
            double eff = eq - (3.0 * d_max_ub + eq) * s1_pow2_exact(-44);
            if (isfinite(eq) && eq > 0.0 && eff > 0.0 &&
                (PI_LB * tl) * eff > (double)shift_bits * LN2_UB * 1.0001 &&
                0.5 * mg_both > eq) {
                j_exp--;
            } else {
                break;
            }
        }
    }

    /* Prepare ONLY the needed j_exp exponential levels via 1 FMA-split exp + squarings */
    if (j_exp > 0) {
        if (!s1_eb_factor_and_square_vec(
                dws->e0_lvl, dws->m0_re_lvl, dws->m0_im_lvl, dws->m0_rad_lvl,
                dws->im0_re_lvl, dws->im0_im_lvl, dws->im0_rad_lvl,
                dctx->d0_mid, dctx->d0_rad, tr, ti, t_rad, n_cosets, j_exp))
            return 0;
        if (is_shifted) {
            if (!s1_eb_factor_and_square_vec(
                    dws->ez_lvl, dws->mz_re_lvl, dws->mz_im_lvl, dws->mz_rad_lvl,
                    dws->imz_re_lvl, dws->imz_im_lvl, dws->imz_rad_lvl,
                    dctx->dz_mid, dctx->dz_rad, tr, ti, t_rad, n_cosets, j_exp))
                return 0;
        }
    }

    /* Seed top level j_top from precomputed Euclidean leading terms + certified tail */
    const slong top_off = j_top * n_cosets;
    for (slong a = 0; a < n_cosets; a++) {
        dws->cur0_re[a]  = dctx->lead0_re[top_off + a];
        dws->cur0_im[a]  = dctx->lead0_im[top_off + a];
        dws->cur0_rad[a] = dctx->lead0_rad[top_off + a] + pre_tail0_ub;
        if (is_shifted) {
            dws->curz_re[a]  = dctx->leadz_re[top_off + a];
            dws->curz_im[a]  = dctx->leadz_im[top_off + a];
            dws->curz_rad[a] = dctx->leadz_rad[top_off + a] + pre_tailz_ub;
        }
    }

    double max_rel = 0.0;
    theta_doubling_stats_t loc_stats = {0, 0, -1000000000L};

    for (slong l = j_top - 1; l >= 0; l--) {
        const slong off = l * n_cosets;
        const double tau_l_lb = tau0_re_lb * s1_pow2_exact(l);

        if (!s1_eb_doubling_step(
                dws->G0_re, dws->G0_im, dws->G0_rad,
                dws->cur0_re, dws->cur0_im, dws->cur0_rad,
                NULL, NULL, NULL,
                dws->e0_lvl + off,
                dws->m0_re_lvl + off, dws->m0_im_lvl + off, dws->m0_rad_lvl + off,
                dws->im0_re_lvl + off, dws->im0_im_lvl + off, dws->im0_rad_lvl + off,
                NULL, NULL, NULL, NULL, NULL, NULL, NULL,
                d0_lb, d0_lb_ord, d0_ub, NULL, NULL, gap0_lb, ord0, rank0,
                tau_l_lb, d_max_ub, min_gap0_lb, max_gap0_lb, sparse_bounds_ok,
                s, n_cosets, shift_bits, skip_de_thresh, dws, &loc_stats))
            return 0;

        if (is_shifted) {
            if (!s1_eb_doubling_step(
                    dws->Gz_re, dws->Gz_im, dws->Gz_rad,
                    dws->cur0_re, dws->cur0_im, dws->cur0_rad,
                    dws->curz_re, dws->curz_im, dws->curz_rad,
                    dws->e0_lvl + off,
                    dws->m0_re_lvl + off, dws->m0_im_lvl + off, dws->m0_rad_lvl + off,
                    dws->im0_re_lvl + off, dws->im0_im_lvl + off, dws->im0_rad_lvl + off,
                    dws->ez_lvl + off,
                    dws->mz_re_lvl + off, dws->mz_im_lvl + off, dws->mz_rad_lvl + off,
                    dws->imz_re_lvl + off, dws->imz_im_lvl + off, dws->imz_rad_lvl + off,
                    d0_lb, d0_lb_ord, d0_ub, dz_lb, dz_ub, gapz_lb, ord0, rank0,
                    tau_l_lb, d_max_ub, min_gapz_lb, max_gapz_lb, sparse_bounds_ok,
                    s, n_cosets, shift_bits, skip_de_thresh, dws, &loc_stats))
                return 0;
        }

        if (l <= J_act_top) {
            const int want_f1 = (F1_re_0 != NULL && F1_im_0 != NULL && F1_rad_0 != NULL);
            int fin_ok = 1;
            double loc_mr = max_rel;
            #pragma omp parallel for schedule(static) reduction(max:loc_mr) if (!omp_in_parallel() && n_cosets >= 512)
            for (slong a = 0; a < n_cosets; a++) {
                if (act0 == NULL || act0[off + a]) {
                    double dr = dws->G0_re[a] - G0_ctr_re[off + a];
                    double di = dws->G0_im[a] - G0_ctr_im[off + a];
                    double dn = s1_hypot(dr, di);
                    double drad = dws->G0_rad[a] + G0_ctr_rad[off + a] +
                                  4.0e-16 * (fabs(dws->G0_re[a]) + fabs(dws->G0_im[a]) +
                                             fabs(G0_ctr_re[off + a]) + fabs(G0_ctr_im[off + a])) + 1e-300;
                    double dub = dn * 1.000001 + drad;
                    if (!isfinite(dub) || !isfinite(drad)) {
                        #pragma omp atomic write
                        fin_ok = 0;
                        continue;
                    }
                    dws->D_inc_0[off + a] = dub;
                    if (want_f1) {
                        dws->D_dr_0[off + a] = dr;
                        dws->D_di_0[off + a] = di;
                        dws->D_drad_0[off + a] = drad;
                    }
                    if (max_rel_out && G0_ctr_abs_lb[off + a] > 0.0) {
                        double rel = dub / G0_ctr_abs_lb[off + a];
                        if (rel > loc_mr) loc_mr = rel;
                    }
                }
                if (is_shifted && (actz == NULL || actz[off + a])) {
                    double dr = dws->Gz_re[a] - Gz_ctr_re[off + a];
                    double di = dws->Gz_im[a] - Gz_ctr_im[off + a];
                    double dn = s1_hypot(dr, di);
                    double drad = dws->Gz_rad[a] + Gz_ctr_rad[off + a] +
                                  4.0e-16 * (fabs(dws->Gz_re[a]) + fabs(dws->Gz_im[a]) +
                                             fabs(Gz_ctr_re[off + a]) + fabs(Gz_ctr_im[off + a])) + 1e-300;
                    double dub = dn * 1.000001 + drad;
                    if (!isfinite(dub) || !isfinite(drad)) {
                        #pragma omp atomic write
                        fin_ok = 0;
                        continue;
                    }
                    dws->D_inc_z[off + a] = dub;
                    if (want_f1) {
                        dws->D_dr_z[off + a] = dr;
                        dws->D_di_z[off + a] = di;
                        dws->D_drad_z[off + a] = drad;
                    }
                    if (max_rel_out && Gz_ctr_abs_lb[off + a] > 0.0) {
                        double rel = dub / Gz_ctr_abs_lb[off + a];
                        if (rel > loc_mr) loc_mr = rel;
                    }
                }
            }
            if (!fin_ok) return 0;
            max_rel = loc_mr;
        }

        if (l == 0) break;

        /* Half-plane locked Euclidean complex square root for next level */
        const double *h0r   = (l <= J_seed) ? (lock0_re  + off) : (dctx->lead0_re  + off);
        const double *h0i   = (l <= J_seed) ? (lock0_im  + off) : (dctx->lead0_im  + off);
        const double *h0rad = (l <= J_seed) ? (lock0_rad + off) : (dctx->lead0_rad + off);
        const double *hzr   = is_shifted ? ((l <= J_seed) ? (lockz_re  + off) : (dctx->leadz_re  + off)) : NULL;
        const double *hzi   = is_shifted ? ((l <= J_seed) ? (lockz_im  + off) : (dctx->leadz_im  + off)) : NULL;
        const double *hzrad = is_shifted ? ((l <= J_seed) ? (lockz_rad + off) : (dctx->leadz_rad + off)) : NULL;

        int sq_ok = 1;
        #pragma omp parallel for schedule(static) if (!omp_in_parallel() && n_cosets >= 512)
        for (slong a = 0; a < n_cosets; a++) {
            int ok_chk;
            #pragma omp atomic read
            ok_chk = sq_ok;
            if (!ok_chk) continue;
            if (!s1_eb_sqrt_lock_one(
                    dws->cur0_re + a, dws->cur0_im + a, dws->cur0_rad + a,
                    dws->G0_re[a], dws->G0_im[a], dws->G0_rad[a],
                    h0r[a], h0i[a], h0rad[a], 0, NULL)) {
                #pragma omp atomic write
                sq_ok = 0;
                continue;
            }
            if (is_shifted) {
                if (!s1_eb_sqrt_lock_one(
                        dws->curz_re + a, dws->curz_im + a, dws->curz_rad + a,
                        dws->Gz_re[a], dws->Gz_im[a], dws->Gz_rad[a],
                        hzr[a], hzi[a], hzrad[a], 0, NULL)) {
                    #pragma omp atomic write
                    sq_ok = 0;
                    continue;
                }
            }
        }
        if (!sq_ok) return 0;
    }

    /* Atomic commit: ALL levels succeeded! Add exact upper-bound SQUARED balls into D2 (double) or D_sum (Arb) */
    const slong L_lim = (j_top - 1 < J_act_top) ? (j_top - 1) : J_act_top;
    if (D2_0 != NULL) {
        const slong tot_lim = (L_lim + 1) * n_cosets;
        const int want_f1 = (F1_re_0 != NULL && F1_im_0 != NULL && F1_rad_0 != NULL);
        const int want_f1z = (is_shifted && want_f1 && F1_re_z != NULL && F1_im_z != NULL && F1_rad_z != NULL);
        int d2_ok = 1;
        #pragma omp parallel for schedule(static) if (!omp_in_parallel() && tot_lim >= 4096)
        for (slong idx = 0; idx < tot_lim; idx++) {
            if (act0 == NULL || act0[idx]) {
                double d = dws->D_inc_0[idx];
                double d2 = d * d;
                double nv = D2_0[idx] + d2;
                if (!isfinite(nv)) {
                    #pragma omp atomic write
                    d2_ok = 0;
                } else {
                    D2_0[idx] = nv;
                    if (want_f1) {
                        double dr = dws->D_dr_0[idx], di = dws->D_di_0[idx];
                        double fr = dr * cm + di * sm;
                        double fi = di * cm - dr * sm;
                        double frad = dws->D_drad_0[idx] * 1.000001 +
                                      8.0e-16 * (fabs(dr) + fabs(di)) + 1e-300;
                        F1_re_0[idx]  += fr;
                        F1_im_0[idx]  += fi;
                        F1_rad_0[idx] += frad;
                    }
                }
            }
            if (is_shifted && D2_z != NULL && (actz == NULL || actz[idx])) {
                double d = dws->D_inc_z[idx];
                double d2 = d * d;
                double nv = D2_z[idx] + d2;
                if (!isfinite(nv)) {
                    #pragma omp atomic write
                    d2_ok = 0;
                } else {
                    D2_z[idx] = nv;
                    if (want_f1z) {
                        double dr = dws->D_dr_z[idx], di = dws->D_di_z[idx];
                        double fr = dr * cm + di * sm;
                        double fi = di * cm - dr * sm;
                        double frad = dws->D_drad_z[idx] * 1.000001 +
                                      8.0e-16 * (fabs(dr) + fabs(di)) + 1e-300;
                        F1_re_z[idx]  += fr;
                        F1_im_z[idx]  += fi;
                        F1_rad_z[idx] += frad;
                    }
                }
            }
        }
        if (!d2_ok) return 0;
    } else {
        arb_t inc_a;
        arb_init(inc_a);
        for (slong l = 0; l <= L_lim; l++) {
            const slong off = l * n_cosets;
            for (slong a = 0; a < n_cosets; a++) {
                if (act0 == NULL || act0[off + a]) {
                    arb_set_d(inc_a, dws->D_inc_0[off + a]);
                    arb_sqr(inc_a, inc_a, P_pc);
                    arb_add(D_sum_0 + off + a, D_sum_0 + off + a, inc_a, P_pc);
                }
                if (is_shifted && (actz == NULL || actz[off + a])) {
                    arb_set_d(inc_a, dws->D_inc_z[off + a]);
                    arb_sqr(inc_a, inc_a, P_pc);
                    arb_add(D_sum_z + off + a, D_sum_z + off + a, inc_a, P_pc);
                }
            }
        }
        arb_clear(inc_a);
    }

    if (max_rel_out) *max_rel_out = max_rel;
    if (stats) {
        stats->fwht_calls  += loc_stats.fwht_calls;
        stats->ldexp_calls += loc_stats.ldexp_calls;
        if (loc_stats.max_delta_exp > stats->max_delta_exp)
            stats->max_delta_exp = loc_stats.max_delta_exp;
    }
    return 1;
}


/* ============================================================================
 * Public Full-Point Certified Euclidean AVX-512 Pass for Stream-PC Centers
 * ============================================================================ */

int s1_fast_eval_point_all_levels(
    acb_ptr G0_all,
    acb_ptr Gz_all,
    double *min_G_out,
    acb_ptr save_h0,
    acb_ptr save_hz,
    acb_srcptr lock_h0,
    acb_srcptr lock_hz,
    const acb_t tau_pt,
    double pre_tail0_ub,
    double pre_tailz_ub,
    const s1_dball_ctx_t *dctx,
    const double *d0_lb,
    const double *d0_lb_ord,
    const double *d0_ub,
    const double *dz_lb,
    const double *dz_ub,
    const double *gap0_lb,
    const double *gapz_lb,
    const slong *ord0,
    const slong *rank0,
    double d_max_ub,
    double min_gap0_lb,
    double max_gap0_lb,
    double min_gapz_lb,
    double max_gapz_lb,
    int sparse_bounds_ok,
    slong stage1_eff_bits,
    slong j_top,
    slong J_act_top,
    slong J_seed,
    slong P_pc,
    s1_dball_ws_t *dws,
    theta_doubling_stats_t *stats)
{
    if (P_pc > 64 || dctx == NULL || !dctx->valid || dws == NULL ||
        !dws->full_valid || j_top <= J_act_top || j_top >= 1022 ||
        j_top >= dws->J_cap || j_top >= dctx->J_cap || J_seed >= dctx->J_cap)
        return 0;

    const slong s = dctx->s;
    const slong n_cosets = dctx->n_cosets;
    const int is_shifted = (lock_hz != NULL && dctx->is_shifted);

    if (!acb_is_finite(tau_pt)) return 0;
    double wr0 = arf_get_d(arb_midref(acb_realref(tau_pt)), ARF_RND_NEAR);
    double wi0 = arf_get_d(arb_midref(acb_imagref(tau_pt)), ARF_RND_NEAR);
    double wr_rad = mag_get_d(arb_radref(acb_realref(tau_pt))) * 1.000001 + fabs(wr0) * 1.12e-16 + 1e-300;
    double wi_rad = mag_get_d(arb_radref(acb_imagref(tau_pt))) * 1.000001 + fabs(wi0) * 1.12e-16 + 1e-300;
    double tr = 2.0 * wr0, ti = 2.0 * wi0;
    double t_rad = 2.0 * s1_hypot(wr_rad, wi_rad) * 1.000001;
    double tau0_re_lb = tr * (1.0 - 1e-14) - t_rad;
    if (!(tau0_re_lb > 0.0) || !isfinite(tr) || !isfinite(ti) || !isfinite(t_rad))
        return 0;

    const slong shift_bits = stage1_eff_bits + s + 6;
    const slong skip_de_thresh = -(stage1_eff_bits + s + 4);

    slong j_exp = j_top;
    if (sparse_bounds_ok && shift_bits <= 900) {
        double mg_both = is_shifted ? ((min_gap0_lb < min_gapz_lb) ? min_gap0_lb : min_gapz_lb) : min_gap0_lb;
        const double PI_LB  = 3.14159265358979;
        const double LN2_UB = 0.693147180559946;
        while (j_exp > 0) {
            double tl = tau0_re_lb * s1_pow2_exact(j_exp - 1);
            if (!isfinite(tl) || !(tl > 0.0)) break;
            double eq = ((double)(shift_bits + 3) * (LN2_UB / PI_LB)) / tl;
            eq += (3.0 * d_max_ub + eq) * s1_pow2_exact(-43);
            double eff = eq - (3.0 * d_max_ub + eq) * s1_pow2_exact(-44);
            if (isfinite(eq) && eq > 0.0 && eff > 0.0 &&
                (PI_LB * tl) * eff > (double)shift_bits * LN2_UB * 1.0001 &&
                0.5 * mg_both > eq) {
                j_exp--;
            } else {
                break;
            }
        }
    }

    if (j_exp > 0) {
        if (!s1_eb_factor_and_square_vec(
                dws->e0_lvl, dws->m0_re_lvl, dws->m0_im_lvl, dws->m0_rad_lvl,
                dws->im0_re_lvl, dws->im0_im_lvl, dws->im0_rad_lvl,
                dctx->d0_mid, dctx->d0_rad, tr, ti, t_rad, n_cosets, j_exp))
            return 0;
        if (is_shifted) {
            if (!s1_eb_factor_and_square_vec(
                    dws->ez_lvl, dws->mz_re_lvl, dws->mz_im_lvl, dws->mz_rad_lvl,
                    dws->imz_re_lvl, dws->imz_im_lvl, dws->imz_rad_lvl,
                    dctx->dz_mid, dctx->dz_rad, tr, ti, t_rad, n_cosets, j_exp))
                return 0;
        }
    }

    /* Unpack lock_h0/lock_hz once into small temporary arrays */
    const slong h_len = (J_seed + 1) * n_cosets;
    double *l0r = (double *)malloc((size_t)h_len * sizeof(double));
    double *l0i = (double *)malloc((size_t)h_len * sizeof(double));
    double *l0d = (double *)malloc((size_t)h_len * sizeof(double));
    double *lzr = is_shifted ? (double *)malloc((size_t)h_len * sizeof(double)) : NULL;
    double *lzi = is_shifted ? (double *)malloc((size_t)h_len * sizeof(double)) : NULL;
    double *lzd = is_shifted ? (double *)malloc((size_t)h_len * sizeof(double)) : NULL;
    int lock_ok = (l0r && l0i && l0d && (!is_shifted || (lzr && lzi && lzd)));
    if (lock_ok)
        lock_ok = s1_acb_vec_to_eballs(l0r, l0i, l0d, lock_h0, h_len);
    if (lock_ok && is_shifted)
        lock_ok = s1_acb_vec_to_eballs(lzr, lzi, lzd, lock_hz, h_len);
    if (!lock_ok) {
        free(l0r); free(l0i); free(l0d);
        free(lzr); free(lzi); free(lzd);
        return 0;
    }

    const slong top_off = j_top * n_cosets;
    for (slong a = 0; a < n_cosets; a++) {
        dws->cur0_re[a]  = dctx->lead0_re[top_off + a];
        dws->cur0_im[a]  = dctx->lead0_im[top_off + a];
        dws->cur0_rad[a] = dctx->lead0_rad[top_off + a] + pre_tail0_ub;
        if (is_shifted) {
            dws->curz_re[a]  = dctx->leadz_re[top_off + a];
            dws->curz_im[a]  = dctx->leadz_im[top_off + a];
            dws->curz_rad[a] = dctx->leadz_rad[top_off + a] + pre_tailz_ub;
        }
    }

    if (save_h0 != NULL) {
        for (slong l = j_top; l <= J_seed; l++) {
            const slong off = l * n_cosets;
            for (slong a = 0; a < n_cosets; a++) {
                arb_set_d(acb_realref(save_h0 + off + a), dctx->lead0_re[off + a]);
                arb_set_d(acb_imagref(save_h0 + off + a), dctx->lead0_im[off + a]);
                mag_set_d(arb_radref(acb_realref(save_h0 + off + a)), dctx->lead0_rad[off + a]);
                mag_set_d(arb_radref(acb_imagref(save_h0 + off + a)), dctx->lead0_rad[off + a]);
                if (is_shifted && save_hz) {
                    arb_set_d(acb_realref(save_hz + off + a), dctx->leadz_re[off + a]);
                    arb_set_d(acb_imagref(save_hz + off + a), dctx->leadz_im[off + a]);
                    mag_set_d(arb_radref(acb_realref(save_hz + off + a)), dctx->leadz_rad[off + a]);
                    mag_set_d(arb_radref(acb_imagref(save_hz + off + a)), dctx->leadz_rad[off + a]);
                }
            }
        }
    }

    theta_doubling_stats_t loc_stats = {0, 0, -1000000000L};
    int ok = 1;

    for (slong l = j_top - 1; l >= 0 && ok; l--) {
        const slong off = l * n_cosets;
        const double tau_l_lb = tau0_re_lb * s1_pow2_exact(l);

        if (!s1_eb_doubling_step(
                dws->G0_re, dws->G0_im, dws->G0_rad,
                dws->cur0_re, dws->cur0_im, dws->cur0_rad,
                NULL, NULL, NULL,
                dws->e0_lvl + off,
                dws->m0_re_lvl + off, dws->m0_im_lvl + off, dws->m0_rad_lvl + off,
                dws->im0_re_lvl + off, dws->im0_im_lvl + off, dws->im0_rad_lvl + off,
                NULL, NULL, NULL, NULL, NULL, NULL, NULL,
                d0_lb, d0_lb_ord, d0_ub, NULL, NULL, gap0_lb, ord0, rank0,
                tau_l_lb, d_max_ub, min_gap0_lb, max_gap0_lb, sparse_bounds_ok,
                s, n_cosets, shift_bits, skip_de_thresh, dws, &loc_stats)) {
            ok = 0; break;
        }

        if (is_shifted) {
            if (!s1_eb_doubling_step(
                    dws->Gz_re, dws->Gz_im, dws->Gz_rad,
                    dws->cur0_re, dws->cur0_im, dws->cur0_rad,
                    dws->curz_re, dws->curz_im, dws->curz_rad,
                    dws->e0_lvl + off,
                    dws->m0_re_lvl + off, dws->m0_im_lvl + off, dws->m0_rad_lvl + off,
                    dws->im0_re_lvl + off, dws->im0_im_lvl + off, dws->im0_rad_lvl + off,
                    dws->ez_lvl + off,
                    dws->mz_re_lvl + off, dws->mz_im_lvl + off, dws->mz_rad_lvl + off,
                    dws->imz_re_lvl + off, dws->imz_im_lvl + off, dws->imz_rad_lvl + off,
                    d0_lb, d0_lb_ord, d0_ub, dz_lb, dz_ub, gapz_lb, ord0, rank0,
                    tau_l_lb, d_max_ub, min_gapz_lb, max_gapz_lb, sparse_bounds_ok,
                    s, n_cosets, shift_bits, skip_de_thresh, dws, &loc_stats)) {
                ok = 0; break;
            }
        }

        if (l <= J_act_top) {
            double mg = 1e300;
            for (slong a = 0; a < n_cosets; a++) {
                double gr = dws->G0_re[a], gi = dws->G0_im[a], gd = dws->G0_rad[a];
                if (G0_all != NULL) {
                    arb_set_d(acb_realref(G0_all + off + a), gr);
                    arb_set_d(acb_imagref(G0_all + off + a), gi);
                    mag_set_d(arb_radref(acb_realref(G0_all + off + a)), gd);
                    mag_set_d(arb_radref(acb_imagref(G0_all + off + a)), gd);
                }
                if (min_G_out != NULL) {
                    double v = s1_hypot(gr, gi) * (1.0 - 1e-14) - gd;
                    if (!(v > 0.0)) { ok = 0; break; }
                    if (v < mg) mg = v;
                }
                if (is_shifted) {
                    double zr = dws->Gz_re[a], zi = dws->Gz_im[a], zd = dws->Gz_rad[a];
                    if (Gz_all != NULL) {
                        arb_set_d(acb_realref(Gz_all + off + a), zr);
                        arb_set_d(acb_imagref(Gz_all + off + a), zi);
                        mag_set_d(arb_radref(acb_realref(Gz_all + off + a)), zd);
                        mag_set_d(arb_radref(acb_imagref(Gz_all + off + a)), zd);
                    }
                    if (min_G_out != NULL) {
                        double v = s1_hypot(zr, zi) * (1.0 - 1e-14) - zd;
                        if (!(v > 0.0)) { ok = 0; break; }
                        if (v < mg) mg = v;
                    }
                }
            }
            if (!ok) break;
            if (min_G_out != NULL) min_G_out[l] = mg;
        }

        if (l == 0 && save_h0 == NULL)
            break;

        const double *h0r   = (l <= J_seed) ? (l0r + off) : (dctx->lead0_re  + off);
        const double *h0i   = (l <= J_seed) ? (l0i + off) : (dctx->lead0_im  + off);
        const double *h0rad = (l <= J_seed) ? (l0d + off) : (dctx->lead0_rad + off);
        const double *hzr   = is_shifted ? ((l <= J_seed) ? (lzr + off) : (dctx->leadz_re  + off)) : NULL;
        const double *hzi   = is_shifted ? ((l <= J_seed) ? (lzi + off) : (dctx->leadz_im  + off)) : NULL;
        const double *hzrad = is_shifted ? ((l <= J_seed) ? (lzd + off) : (dctx->leadz_rad + off)) : NULL;

        #pragma omp parallel for schedule(static) if (!omp_in_parallel() && n_cosets >= 512)
        for (slong a = 0; a < n_cosets; a++) {
            int ok_flag;
            #pragma omp atomic read
            ok_flag = ok;
            if (!ok_flag) continue;

            if (s1_eb_sqrt_lock_one(
                    dws->cur0_re + a, dws->cur0_im + a, dws->cur0_rad + a,
                    dws->G0_re[a], dws->G0_im[a], dws->G0_rad[a],
                    h0r[a], h0i[a], h0rad[a], 0, NULL) <= 0) {
                #pragma omp atomic write
                ok = 0;
                continue;
            }
            if (save_h0 != NULL && l <= J_seed) {
                arb_set_d(acb_realref(save_h0 + off + a), dws->cur0_re[a]);
                arb_set_d(acb_imagref(save_h0 + off + a), dws->cur0_im[a]);
                mag_set_d(arb_radref(acb_realref(save_h0 + off + a)), dws->cur0_rad[a]);
                mag_set_d(arb_radref(acb_imagref(save_h0 + off + a)), dws->cur0_rad[a]);
            }
            if (is_shifted) {
                if (s1_eb_sqrt_lock_one(
                        dws->curz_re + a, dws->curz_im + a, dws->curz_rad + a,
                        dws->Gz_re[a], dws->Gz_im[a], dws->Gz_rad[a],
                        hzr[a], hzi[a], hzrad[a], 0, NULL) <= 0) {
                    #pragma omp atomic write
                    ok = 0;
                    continue;
                }
                if (save_hz != NULL && l <= J_seed) {
                    arb_set_d(acb_realref(save_hz + off + a), dws->curz_re[a]);
                    arb_set_d(acb_imagref(save_hz + off + a), dws->curz_im[a]);
                    mag_set_d(arb_radref(acb_realref(save_hz + off + a)), dws->curz_rad[a]);
                    mag_set_d(arb_radref(acb_imagref(save_hz + off + a)), dws->curz_rad[a]);
                }
            }
        }
    }

    free(l0r); free(l0i); free(l0d);
    free(lzr); free(lzi); free(lzd);

    if (!ok) return 0;
    if (stats) {
        stats->fwht_calls  += loc_stats.fwht_calls;
        stats->ldexp_calls += loc_stats.ldexp_calls;
        if (loc_stats.max_delta_exp > stats->max_delta_exp)
            stats->max_delta_exp = loc_stats.max_delta_exp;
    }
    return 1;
}

int s1_fast_eval_x0_real_point(
    double *M_lvl_out,
    double *max_tail0_out,
    double tau_real,
    double pre_tail0_ub,
    double pre_tailz_ub,
    int is_shifted,
    const s1_dball_ctx_t *dctx,
    const double *d0_lb,
    const double *d0_lb_ord,
    const double *d0_ub,
    const double *dz_lb,
    const double *dz_ub,
    const double *gap0_lb,
    const double *gapz_lb,
    const slong *ord0,
    const slong *rank0,
    double d_max_ub,
    double min_gap0_lb,
    double max_gap0_lb,
    double min_gapz_lb,
    double max_gapz_lb,
    int sparse_bounds_ok,
    slong stage1_eff_bits,
    slong j_top,
    s1_dball_ws_t *dws)
{
    if (dctx == NULL || !dctx->valid || dws == NULL || !dws->full_valid ||
        M_lvl_out == NULL || !(tau_real > 0.0) || !isfinite(tau_real) ||
        j_top <= 0 || j_top >= 1020 || j_top >= dws->J_cap || j_top >= dctx->J_cap)
        return 0;

    const slong s = dctx->s;
    const slong n_cosets = dctx->n_cosets;
    const double tr = 2.0 * tau_real;
    const double ti = 0.0;
    const double t_rad = 0.0;
    const double tau0_re_lb = tr * (1.0 - 1e-14);
    const slong eff_bits = (stage1_eff_bits >= 24 && stage1_eff_bits <= 56) ? stage1_eff_bits : 28;
    const slong shift_bits = eff_bits + 4;
    const slong skip_de_thresh = -(eff_bits + 14);

    if (!s1_eb_factor_and_square_vec(
            dws->e0_lvl, dws->m0_re_lvl, dws->m0_im_lvl, dws->m0_rad_lvl,
            dws->im0_re_lvl, dws->im0_im_lvl, dws->im0_rad_lvl,
            dctx->d0_mid, dctx->d0_rad, tr, ti, t_rad, n_cosets, j_top))
        return 0;
    if (is_shifted) {
        if (!s1_eb_factor_and_square_vec(
                dws->ez_lvl, dws->mz_re_lvl, dws->mz_im_lvl, dws->mz_rad_lvl,
                dws->imz_re_lvl, dws->imz_im_lvl, dws->imz_rad_lvl,
                dctx->dz_mid, dctx->dz_rad, tr, ti, t_rad, n_cosets, j_top))
            return 0;
    }

    for (slong a = 0; a < n_cosets; a++) {
        dws->cur0_re[a]  = (a == 0) ? 1.0 : 2.0;
        dws->cur0_im[a]  = 0.0;
        dws->cur0_rad[a] = pre_tail0_ub;
        if (is_shifted) {
            dws->curz_re[a]  = 1.0;
            dws->curz_im[a]  = 0.0;
            dws->curz_rad[a] = pre_tailz_ub;
        }
    }

    theta_doubling_stats_t loc_stats = {0, 0, -1000000000L};
    for (slong l = j_top - 1; l >= 0; l--) {
        const slong off = l * n_cosets;
        const double tau_l_lb = tau0_re_lb * s1_pow2_exact(l);

        if (!s1_eb_doubling_step(
                dws->G0_re, dws->G0_im, dws->G0_rad,
                dws->cur0_re, dws->cur0_im, dws->cur0_rad,
                NULL, NULL, NULL,
                dws->e0_lvl + off,
                dws->m0_re_lvl + off, dws->m0_im_lvl + off, dws->m0_rad_lvl + off,
                dws->im0_re_lvl + off, dws->im0_im_lvl + off, dws->im0_rad_lvl + off,
                NULL, NULL, NULL, NULL, NULL, NULL, NULL,
                d0_lb, d0_lb_ord, d0_ub, NULL, NULL, gap0_lb, ord0, rank0,
                tau_l_lb, d_max_ub, min_gap0_lb, max_gap0_lb, sparse_bounds_ok,
                s, n_cosets, shift_bits, skip_de_thresh, dws, &loc_stats))
            return 0;

        if (is_shifted) {
            if (!s1_eb_doubling_step(
                    dws->Gz_re, dws->Gz_im, dws->Gz_rad,
                    dws->cur0_re, dws->cur0_im, dws->cur0_rad,
                    dws->curz_re, dws->curz_im, dws->curz_rad,
                    dws->e0_lvl + off,
                    dws->m0_re_lvl + off, dws->m0_im_lvl + off, dws->m0_rad_lvl + off,
                    dws->im0_re_lvl + off, dws->im0_im_lvl + off, dws->im0_rad_lvl + off,
                    dws->ez_lvl + off,
                    dws->mz_re_lvl + off, dws->mz_im_lvl + off, dws->mz_rad_lvl + off,
                    dws->imz_re_lvl + off, dws->imz_im_lvl + off, dws->imz_rad_lvl + off,
                    d0_lb, d0_lb_ord, d0_ub, dz_lb, dz_ub, gapz_lb, ord0, rank0,
                    tau_l_lb, d_max_ub, min_gapz_lb, max_gapz_lb, sparse_bounds_ok,
                    s, n_cosets, shift_bits, skip_de_thresh, dws, &loc_stats))
                return 0;
        }

        double m_max = 0.0;
        double t_max = 0.0;
        for (slong a = 0; a < n_cosets; a++) {
            double gr = dws->G0_re[a], grad = dws->G0_rad[a];
            double g_lb = gr - grad;
            double g_ub = (gr + grad) * (1.0 + 1e-14);
            if (!(g_lb > 0.0) || !isfinite(g_ub)) return 0;
            if (g_ub > m_max) m_max = g_ub;
            double sr = sqrt(gr);
            double s_lb = sqrt(g_lb);
            double srad = (grad / (sr + s_lb)) * 1.00001 + 8.0e-16 * sr + 1e-300;
            if (!isfinite(sr) || !isfinite(srad)) return 0;
            dws->cur0_re[a] = sr; dws->cur0_im[a] = 0.0; dws->cur0_rad[a] = srad;
            if (l == 0 && max_tail0_out != NULL) {
                double tl = (sr + srad) - ((a == 0) ? 1.0 : 2.0);
                if (tl > t_max) t_max = tl;
            }
            if (is_shifted) {
                double zgr = dws->Gz_re[a], zgrad = dws->Gz_rad[a];
                double zg_lb = zgr - zgrad;
                double zg_ub = (zgr + zgrad) * (1.0 + 1e-14);
                if (!(zg_lb > 0.0) || !isfinite(zg_ub)) return 0;
                if (zg_ub > m_max) m_max = zg_ub;
                double zsr = sqrt(zgr);
                double zs_lb = sqrt(zg_lb);
                double zsrad = (zgrad / (zsr + zs_lb)) * 1.00001 + 8.0e-16 * zsr + 1e-300;
                if (!isfinite(zsr) || !isfinite(zsrad)) return 0;
                dws->curz_re[a] = zsr; dws->curz_im[a] = 0.0; dws->curz_rad[a] = zsrad;
                if (l == 0 && max_tail0_out != NULL) {
                    double tl = (zsr + zsrad) - 1.0;
                    if (tl > t_max) t_max = tl;
                }
            }
        }
        M_lvl_out[l] = m_max;
        if (l == 0 && max_tail0_out != NULL) *max_tail0_out = t_max;
    }
    return 1;
}


/* ============================================================================
 * Full-Point Certified AVX-512 Euclidean Double-Ball Engine for Algorithm A.5
 * ============================================================================ */

void s1_aux_ctx_init(
    s1_aux_ctx_t *actx,
    slong s,
    slong J_cap,
    int is_unshifted_z,
    int n_act,
    const int *active_ms,
    const fmpq *const *d_by_m,
    const fmpq_t *gap_by_m,
    acb_srcptr const *lead_by_slot,
    acb_srcptr lead_all_j0)
{
    memset(actx, 0, sizeof(*actx));
    if (s < 3 || s > THETA_MAX_RANK || J_cap <= 0 || n_act < 2 || n_act > 4 ||
        (!is_unshifted_z && n_act < 4))
        return;
    const slong n_cosets = WORD(1) << s;
    const int n_all_m = is_unshifted_z ? 3 : 6;
    actx->s = s;
    actx->n_cosets = n_cosets;
    actx->J_cap = J_cap;
    actx->is_unshifted_z = is_unshifted_z;
    actx->n_act = n_act;
    actx->n_all_m = n_all_m;
    for (int k = 0; k < n_act; k++) actx->active_ms[k] = active_ms[k];

    if (n_cosets < 8 || (n_cosets & 7) != 0 || n_cosets > WORD_MAX / J_cap)
        return;

    int ok = 1;
    arb_t tmp;
    arf_t lb_a;
    arb_init(tmp); arf_init(lb_a);

    for (int m = 0; m < n_all_m && ok; m++) {
        if (!is_unshifted_z && m == 3) continue;
        actx->d_mid[m] = s1_alloc_aligned_d(n_cosets);
        actx->d_rad[m] = s1_alloc_aligned_d(n_cosets);
        if (!actx->d_mid[m] || !actx->d_rad[m]) { ok = 0; break; }
        for (slong a = 0; a < n_cosets; a++) {
            arb_set_fmpq(tmp, d_by_m[m] + a, 96);
            if (!arb_is_finite(tmp)) { ok = 0; break; }
            double dm = arf_get_d(arb_midref(tmp), ARF_RND_NEAR);
            double dr = arb_is_zero(tmp) ? 0.0
                      : (mag_get_d(arb_radref(tmp)) * 1.000001 + fabs(dm) * 1.12e-16 + 1e-300);
            if (!isfinite(dm) || !isfinite(dr) || dm < 0.0 || dm > 1e12) { ok = 0; break; }
            actx->d_mid[m][a] = dm;
            actx->d_rad[m][a] = dr;
        }
        if (ok && gap_by_m != NULL && fmpq_sgn(gap_by_m[m]) > 0) {
            arb_set_fmpq(tmp, gap_by_m[m], 64);
            arb_get_lbound_arf(lb_a, tmp, 64);
            double glb = arf_get_d(lb_a, ARF_RND_DOWN);
            actx->gap_lb[m] = (isfinite(glb) && glb > 0.0) ? glb : 0.0;
        }
    }
    arb_clear(tmp); arf_clear(lb_a);

    const slong tot = J_cap * n_cosets;
    for (int k = 0; k < n_act && ok; k++) {
        actx->lead_re[k]  = s1_alloc_aligned_d(tot);
        actx->lead_im[k]  = s1_alloc_aligned_d(tot);
        actx->lead_rad[k] = s1_alloc_aligned_d(tot);
        if (!actx->lead_re[k] || !actx->lead_im[k] || !actx->lead_rad[k]) { ok = 0; break; }
        ok = s1_acb_vec_to_eballs(actx->lead_re[k], actx->lead_im[k], actx->lead_rad[k],
                                  lead_by_slot[k], tot);
    }

    if (ok && lead_all_j0 != NULL) {
        const slong n_all = n_cosets * n_cosets;
        actx->lead_all_re  = s1_alloc_aligned_d(n_all);
        actx->lead_all_im  = s1_alloc_aligned_d(n_all);
        actx->lead_all_rad = s1_alloc_aligned_d(n_all);
        if (!actx->lead_all_re || !actx->lead_all_im || !actx->lead_all_rad) {
            ok = 0;
        } else {
            ok = s1_acb_vec_to_eballs(actx->lead_all_re, actx->lead_all_im, actx->lead_all_rad,
                                      lead_all_j0, n_all);
        }
    }

    actx->valid = ok;
}

void s1_aux_ctx_clear(s1_aux_ctx_t *actx)
{
    if (!actx) return;
    for (int m = 0; m < 6; m++) {
        free(actx->d_mid[m]);
        free(actx->d_rad[m]);
    }
    for (int k = 0; k < 4; k++) {
        free(actx->lead_re[k]);
        free(actx->lead_im[k]);
        free(actx->lead_rad[k]);
    }
    free(actx->lead_all_re);
    free(actx->lead_all_im);
    free(actx->lead_all_rad);
    memset(actx, 0, sizeof(*actx));
}

void s1_aux_ws_init(s1_aux_ws_t *aws, slong n_cosets, slong J_cap, int n_act, int is_unshifted_z)
{
    memset(aws, 0, sizeof(*aws));
    if (s1_pure_arb_forced()) return;
    if (n_cosets < 8 || J_cap <= 0 || n_act < 2 || n_act > 4 || (!is_unshifted_z && n_act < 4)) return;
    if (n_cosets > WORD_MAX / J_cap) return;
    const int n_all_m = is_unshifted_z ? 3 : 6;
    const slong tot = J_cap * n_cosets;
    aws->n_cap   = n_cosets;
    aws->J_cap   = J_cap;
    aws->n_act   = n_act;
    aws->n_all_m = n_all_m;

    int ok = 1;
    for (int m = 0; m < n_all_m && ok; m++) {
        if (!is_unshifted_z && m == 3) continue;
        aws->e_lvl[m]  = (slong *)malloc((size_t)tot * sizeof(slong));
        aws->m_re[m]   = s1_alloc_aligned_d(tot);
        aws->m_im[m]   = s1_alloc_aligned_d(tot);
        aws->m_rad[m]  = s1_alloc_aligned_d(tot);
        aws->im_re[m]  = s1_alloc_aligned_d(tot);
        aws->im_im[m]  = s1_alloc_aligned_d(tot);
        aws->im_rad[m] = s1_alloc_aligned_d(tot);
        ok = (aws->e_lvl[m] && aws->m_re[m] && aws->m_im[m] && aws->m_rad[m] &&
              aws->im_re[m] && aws->im_im[m] && aws->im_rad[m]);
    }
    for (int k = 0; k < n_act && ok; k++) {
        aws->cur_re[k]  = s1_alloc_aligned_d(n_cosets);
        aws->cur_im[k]  = s1_alloc_aligned_d(n_cosets);
        aws->cur_rad[k] = s1_alloc_aligned_d(n_cosets);
        aws->nxt_re[k]  = s1_alloc_aligned_d(n_cosets);
        aws->nxt_im[k]  = s1_alloc_aligned_d(n_cosets);
        aws->nxt_rad[k] = s1_alloc_aligned_d(n_cosets);
        ok = (aws->cur_re[k] && aws->cur_im[k] && aws->cur_rad[k] &&
              aws->nxt_re[k] && aws->nxt_im[k] && aws->nxt_rad[k]);
    }
    if (ok) {
        aws->cur0_re  = s1_alloc_aligned_d(n_cosets);
        aws->cur0_im  = s1_alloc_aligned_d(n_cosets);
        aws->cur0_rad = s1_alloc_aligned_d(n_cosets);
        aws->g1p1_re  = s1_alloc_aligned_d(n_cosets);
        aws->g1p1_im  = s1_alloc_aligned_d(n_cosets);
        aws->g1p1_rad = s1_alloc_aligned_d(n_cosets);
        aws->G_re     = s1_alloc_aligned_d(n_cosets);
        aws->G_im     = s1_alloc_aligned_d(n_cosets);
        aws->G_rad    = s1_alloc_aligned_d(n_cosets);
        aws->uL_re    = s1_alloc_aligned_d(n_cosets);
        aws->uL_im    = s1_alloc_aligned_d(n_cosets);
        aws->uL_abs   = s1_alloc_aligned_d(n_cosets);
        aws->uL_rad   = s1_alloc_aligned_d(n_cosets);
        aws->uR_re    = s1_alloc_aligned_d(n_cosets);
        aws->uR_im    = s1_alloc_aligned_d(n_cosets);
        aws->uR_abs   = s1_alloc_aligned_d(n_cosets);
        aws->uR_rad   = s1_alloc_aligned_d(n_cosets);
        aws->fw_re0   = s1_alloc_aligned_d(n_cosets);
        aws->fw_im0   = s1_alloc_aligned_d(n_cosets);
        aws->fw_rez   = s1_alloc_aligned_d(n_cosets);
        aws->fw_imz   = s1_alloc_aligned_d(n_cosets);
        aws->e02_si   = (slong *)malloc((size_t)n_cosets * sizeof(slong));
        aws->ord      = (slong *)malloc((size_t)n_cosets * sizeof(slong));
        aws->eR_desc  = (slong *)malloc((size_t)n_cosets * sizeof(slong));
        ok = (aws->cur0_re && aws->cur0_im && aws->cur0_rad &&
              aws->g1p1_re && aws->g1p1_im && aws->g1p1_rad &&
              aws->G_re && aws->G_im && aws->G_rad &&
              aws->uL_re && aws->uL_im && aws->uL_abs && aws->uL_rad &&
              aws->uR_re && aws->uR_im && aws->uR_abs && aws->uR_rad &&
              aws->fw_re0 && aws->fw_im0 && aws->fw_rez && aws->fw_imz &&
              aws->e02_si && aws->ord && aws->eR_desc);
    }
    if (!ok) {
        s1_aux_ws_clear(aws);
        return;
    }
    aws->valid = 1;
}

void s1_aux_ws_clear(s1_aux_ws_t *aws)
{
    if (!aws) return;
    for (int m = 0; m < 6; m++) {
        free(aws->e_lvl[m]);
        free(aws->m_re[m]);  free(aws->m_im[m]);  free(aws->m_rad[m]);
        free(aws->im_re[m]); free(aws->im_im[m]); free(aws->im_rad[m]);
    }
    for (int k = 0; k < 4; k++) {
        free(aws->cur_re[k]); free(aws->cur_im[k]); free(aws->cur_rad[k]);
        free(aws->nxt_re[k]); free(aws->nxt_im[k]); free(aws->nxt_rad[k]);
    }
    free(aws->cur0_re); free(aws->cur0_im); free(aws->cur0_rad);
    free(aws->g1p1_re); free(aws->g1p1_im); free(aws->g1p1_rad);
    free(aws->G_re);    free(aws->G_im);    free(aws->G_rad);
    free(aws->uL_re);   free(aws->uL_im);   free(aws->uL_abs);   free(aws->uL_rad);
    free(aws->uR_re);   free(aws->uR_im);   free(aws->uR_abs);   free(aws->uR_rad);
    free(aws->fw_re0);  free(aws->fw_im0);  free(aws->fw_rez);   free(aws->fw_imz);
    free(aws->e02_si);  free(aws->ord);     free(aws->eR_desc);
    memset(aws, 0, sizeof(*aws));
}

/* Certified Euclidean double-ball XOR convolution for Alg. A.5:
 *   If div_re == NULL (doubling):
 *     out[a] = inv_m_out[a] * sum_c 2^{eL[c^a] + eR[c] - e_out[a]} * (gL[c^a]*mL[c^a]) * (gR[c]*mR[c])
 *   If div_re != NULL (algebraic g0 recovery, symmetric_LR=1):
 *     out[a] = (inv_m0[a] * inv_m2[a] / div[a]) * sum_c 2^{eL[c^a] + eL[c] - e_out[a]} * uL[c^a] * uL[c].
 * Supports Tier-0 Parallelogram-Gap O(1) collapse, Tier-1 AVX-512 1-band FWHT (s>=5),
 * and Tier-2 AVX-512 8-coset cache-line XOR-shuffle with exact per-coset Euclidean bounds. */
static int s1_eb_aux_xor_conv(
    double *out_re, double *out_im, double *out_rad,
    const double *gL_re, const double *gL_im, const double *gL_rad,
    const double *gR_re, const double *gR_im, const double *gR_rad,
    const slong *eL, const double *mL_re, const double *mL_im, const double *mL_rad,
    const slong *eR, const double *mR_re, const double *mR_im, const double *mR_rad,
    const slong *e_out,
    const double *imo_re, const double *imo_im, const double *imo_rad,
    const double *imo2_re, const double *imo2_im, const double *imo2_rad, /* non-NULL for g0 recovery */
    const double *div_re, const double *div_im, const double *div_rad,    /* non-NULL for g0 recovery */
    int symmetric_LR,
    double gap_lb,
    double tau_l_re_lb,
    slong s, slong n_cosets,
    s1_aux_ws_t *aws,
    theta_doubling_stats_t *stats)
{
    if (!aws || !aws->valid) return 0;
    const double lim = 1e54;
    const slong shift_bits = 52 + s + 8;

    /* Tier 0: Exact O(2^s) Parallelogram-Gap collapse for doubling (when gR == cur_0) */
    if (!symmetric_LR && div_re == NULL && gap_lb > 0.0 && tau_l_re_lb > 0.0 && shift_bits <= 900) {
        const double PI_LB  = 3.14159265358979;
        const double LN2_UB = 0.693147180559946;
        if (0.5 * PI_LB * tau_l_re_lb * gap_lb > (double)shift_bits * LN2_UB * 1.001) {
            double max_gL = 0.0, sum_gR = 0.0;
            for (slong c = 0; c < n_cosets; c++) {
                double mL = s1_hypot(gL_re[c], gL_im[c]) + gL_rad[c];
                if (mL > max_gL) max_gL = mL;
                if (c >= 1) sum_gR += s1_hypot(gR_re[c], gR_im[c]) + gR_rad[c];
            }
            double cs_tail = max_gL * sum_gR * s1_pow2_exact(-shift_bits) * 1.0001;
            if (isfinite(cs_tail) && isfinite(max_gL) && isfinite(sum_gR)) {
                double r0r = gR_re[0], r0i = gR_im[0], r0d = gR_rad[0];
                double r0a = s1_hypot(r0r, r0i) * 1.000001;
                if (!isfinite(r0a) || !isfinite(r0d) || r0a > lim || r0d > lim) return 0;
                for (slong a = 0; a < n_cosets; a++) {
                    double lr = gL_re[a], li = gL_im[a], ld = gL_rad[a];
                    double la = s1_hypot(lr, li) * 1.000001;
                    double or_v = lr * r0r - li * r0i;
                    double oi_v = lr * r0i + li * r0r;
                    double od_v = (la * r0d + ld * (r0a + r0d)) * 1.00001 +
                                  3.5e-16 * la * r0a + cs_tail + 1e-300;
                    if (!isfinite(or_v) || !isfinite(oi_v) || !isfinite(od_v) ||
                        fabs(or_v) > lim || fabs(oi_v) > lim || od_v > lim)
                        return 0;
                    out_re[a]  = or_v;
                    out_im[a]  = oi_v;
                    out_rad[a] = od_v;
                }
                if (stats) stats->ldexp_calls++;
                return 1;
            }
        }
    }

    /* Compute uL = gL * mL (and uR = gR * mR if !symmetric_LR) in Euclidean double balls */
    double *uLr = aws->uL_re, *uLi = aws->uL_im, *aL = aws->uL_abs, *rL = aws->uL_rad;
    double *uRr = symmetric_LR ? uLr : aws->uR_re;
    double *uRi = symmetric_LR ? uLi : aws->uR_im;
    double *aR  = symmetric_LR ? aL  : aws->uR_abs;
    double *rR  = symmetric_LR ? rL  : aws->uR_rad;

    double ML = 0.0, MR = 0.0;
    slong eL_min = eL[0], eL_max = eL[0];
    slong eR_min = eR[0], eR_max = eR[0];
    for (slong c = 0; c < n_cosets; c++) {
        if (eL[c] < eL_min) eL_min = eL[c];
        if (eL[c] > eL_max) eL_max = eL[c];
        double gr = gL_re[c], gi = gL_im[c], gd = gL_rad[c];
        double mr = mL_re[c], mi = mL_im[c], md = mL_rad[c];
        double ga = s1_hypot(gr, gi) * 1.000001;
        double ma = s1_hypot(mr, mi) * 1.000001;
        double pr = gr * mr - gi * mi;
        double pi = gr * mi + gi * mr;
        double pd = (ga * md + gd * (ma + md)) * 1.00001 + 3.5e-16 * ga * ma + 1e-300;
        double pa = s1_hypot(pr, pi) * 1.000001;
        if (!isfinite(pa) || !isfinite(pd) || pa > lim || pd > lim) return 0;
        uLr[c] = pr; uLi[c] = pi; aL[c] = pa; rL[c] = pd;
        if (pa + pd > ML) ML = pa + pd;

        if (!symmetric_LR) {
            if (eR[c] < eR_min) eR_min = eR[c];
            if (eR[c] > eR_max) eR_max = eR[c];
            double rgr = gR_re[c], rgi = gR_im[c], rgd = gR_rad[c];
            double rmr = mR_re[c], rmi = mR_im[c], rmd = mR_rad[c];
            double rga = s1_hypot(rgr, rgi) * 1.000001;
            double rma = s1_hypot(rmr, rmi) * 1.000001;
            double rpr = rgr * rmr - rgi * rmi;
            double rpi = rgr * rmi + rgi * rmr;
            double rpd = (rga * rmd + rgd * (rma + rmd)) * 1.00001 + 3.5e-16 * rga * rma + 1e-300;
            double rpa = s1_hypot(rpr, rpi) * 1.000001;
            if (!isfinite(rpa) || !isfinite(rpd) || rpa > lim || rpd > lim) return 0;
            uRr[c] = rpr; uRi[c] = rpi; aR[c] = rpa; rR[c] = rpd;
            if (rpa + rpd > MR) MR = rpa + rpd;
        }
    }
    if (symmetric_LR) {
        MR = ML; eR_min = eL_min; eR_max = eL_max;
    }

    /* Tier 1: Certified AVX-512 1-Band FWHT (O(s * 2^s)) for s >= 5 when spread is small */
    if (s >= 5) {
        slong eo_min = e_out[0];
        for (slong a = 1; a < n_cosets; a++)
            if (e_out[a] < eo_min) eo_min = e_out[a];
        slong max_amp = eL_max + eR_max - eo_min;
        slong amp_pos = (max_amp > 0) ? max_amp : 0;
        if (amp_pos <= 24) {
            double *fLr = aws->fw_re0, *fLi = aws->fw_im0;
            double L1_L = 0.0, R1_L = 0.0;
            for (slong c = 0; c < n_cosets; c++) {
                slong sh = eL[c] - eL_max;
                if (sh < -900) { fLr[c] = 0.0; fLi[c] = 0.0; R1_L += ML * s1_pow2_exact(-900); }
                else {
                    double sc = s1_pow2_exact(sh);
                    fLr[c] = uLr[c] * sc; fLi[c] = uLi[c] * sc;
                    L1_L += aL[c] * sc; R1_L += rL[c] * sc;
                }
            }
            double *fRr = aws->fw_rez, *fRi = aws->fw_imz;
            double L1_R = L1_L, R1_R = R1_L;
            if (!symmetric_LR) {
                L1_R = 0.0; R1_R = 0.0;
                for (slong c = 0; c < n_cosets; c++) {
                    slong sh = eR[c] - eR_max;
                    if (sh < -900) { fRr[c] = 0.0; fRi[c] = 0.0; R1_R += MR * s1_pow2_exact(-900); }
                    else {
                        double sc = s1_pow2_exact(sh);
                        fRr[c] = uRr[c] * sc; fRi[c] = uRi[c] * sc;
                        L1_R += aR[c] * sc; R1_R += rR[c] * sc;
                    }
                }
            }
            const double g_s = 1.02 * (double)s * 1.1102230246251565e-16;
            s1_fwht_inplace_d(fLr, fLi, n_cosets);
            double err_FL = R1_L * 1.00001 + g_s * 1.42 * L1_L + (double)s * (double)n_cosets * 1e-300;
            double err_FR = err_FL;
            if (!symmetric_LR) {
                s1_fwht_inplace_d(fRr, fRi, n_cosets);
                err_FR = R1_R * 1.00001 + g_s * 1.42 * L1_R + (double)s * (double)n_cosets * 1e-300;
            }
            double *cr = symmetric_LR ? fLr : fRr;
            double *ci = symmetric_LR ? fLi : fRi;
            double sum_ep = 0.0, L1_p = 0.0;
            int fw_ok = 1;
            for (slong i = 0; i < n_cosets; i++) {
                double xr = fLr[i], xi = fLi[i];
                double yr = symmetric_LR ? xr : fRr[i];
                double yi = symmetric_LR ? xi : fRi[i];
                double pr = xr * yr - xi * yi;
                double pi = xr * yi + xi * yr;
                if (!isfinite(pr) || !isfinite(pi)) { fw_ok = 0; break; }
                cr[i] = pr; ci[i] = pi;
                double xa = s1_hypot(xr, xi) * 1.000001;
                double ya = symmetric_LR ? xa : (s1_hypot(yr, yi) * 1.000001);
                sum_ep += (xa * err_FR + ya * err_FL + err_FL * err_FR) * 1.00001 + 3.5e-16 * xa * ya + 1e-300;
                L1_p += s1_hypot(pr, pi);
            }
            if (fw_ok) {
                s1_fwht_inplace_d(cr, ci, n_cosets);
                double inv_n = s1_pow2_exact(-s);
                double err_c = (sum_ep * 1.00001 + g_s * 1.42 * L1_p + (double)s * (double)n_cosets * 1e-300) * inv_n;
                if (isfinite(err_c) && err_c * s1_pow2_exact(amp_pos) <= s1_pow2_exact(-20)) {
                    for (slong a = 0; a < n_cosets; a++) {
                        slong sh_a = (eL_max + eR_max - e_out[a]) - s;
                        if (sh_a < -900 || sh_a > 900) { fw_ok = 0; break; }
                        double sc = s1_pow2_exact(sh_a);
                        double vr = cr[a] * sc, vi = ci[a] * sc;
                        double va = s1_hypot(vr, vi) * 1.000001;
                        double vd = err_c * s1_pow2_exact(sh_a + s);

                        double mr = imo_re[a], mi = imo_im[a], md = imo_rad[a];
                        if (imo2_re != NULL) {
                            double m1a = s1_hypot(mr, mi) * 1.000001;
                            double m2r = imo2_re[a], m2i = imo2_im[a], m2d = imo2_rad[a];
                            double m2a = s1_hypot(m2r, m2i) * 1.000001;
                            double nr = mr * m2r - mi * m2i;
                            double ni = mr * m2i + mi * m2r;
                            md = (m1a * m2d + md * (m2a + m2d)) * 1.00001 + 3.5e-16 * m1a * m2a + 1e-300;
                            mr = nr; mi = ni;
                        }
                        double ma = s1_hypot(mr, mi) * 1.000001;
                        double nr = vr * mr - vi * mi;
                        double ni = vr * mi + vi * mr;
                        double nd = (va * md + vd * (ma + md)) * 1.00001 + 3.5e-16 * va * ma + 1e-300;

                        if (div_re != NULL) {
                            double br = div_re[a], bi = div_im[a], bd = div_rad[a];
                            double b2 = br * br + bi * bi;
                            double ba = sqrt(b2);
                            double b_lb = ba * (1.0 - 1e-14) - bd;
                            if (!(b_lb > 0.0) || !isfinite(b_lb)) { fw_ok = 0; break; }
                            double inv_b2 = 1.0 / b2;
                            double qr = (nr * br + ni * bi) * inv_b2;
                            double qi = (ni * br - nr * bi) * inv_b2;
                            double na = s1_hypot(nr, ni) * 1.000001;
                            double qd = ((na * bd + ba * nd) / (ba * b_lb)) * 1.00001 +
                                        8.0e-16 * (na / ba) + 1e-300;
                            if (!isfinite(qr) || !isfinite(qi) || !isfinite(qd) ||
                                fabs(qr) > lim || fabs(qi) > lim || qd > lim) { fw_ok = 0; break; }
                            out_re[a] = qr; out_im[a] = qi; out_rad[a] = qd;
                        } else {
                            if (!isfinite(nr) || !isfinite(ni) || !isfinite(nd) ||
                                fabs(nr) > lim || fabs(ni) > lim || nd > lim) { fw_ok = 0; break; }
                            out_re[a] = nr; out_im[a] = ni; out_rad[a] = nd;
                        }
                    }
                    if (fw_ok) {
                        if (stats) stats->fwht_calls++;
                        return 1;
                    }
                }
            }
        }
    }

    /* Tier 2: 8-coset cache-line AVX-512 XOR-shuffle directly in Euclidean double balls */
    const slong fast_skip_de = -64;
    const double skip_de_unit = (ML * MR) * s1_pow2_exact(fast_skip_de) * 1.00001;
    if (!isfinite(skip_de_unit)) return 0;

    /* For n_cosets >= 64, sort eR descending for O(1) suffix skip */
    slong *ord = NULL;
    slong *eR_desc = NULL;
    if (n_cosets >= 64) {
        ord = aws->ord;
        eR_desc = aws->eR_desc;
        for (slong i = 0; i < n_cosets; i++) ord[i] = i;
        /* Simple Shell sort descending on eR (fast, zero allocations, O(n log n)) */
        for (slong gap = n_cosets >> 1; gap > 0; gap >>= 1) {
            for (slong i = gap; i < n_cosets; i++) {
                slong tmp_i = ord[i];
                slong key = eR[tmp_i];
                slong j = i;
                while (j >= gap && eR[ord[j - gap]] < key) {
                    ord[j] = ord[j - gap];
                    j -= gap;
                }
                ord[j] = tmp_i;
            }
        }
        for (slong p = 0; p < n_cosets; p++) eR_desc[p] = eR[ord[p]];
    }

#if defined(__AVX512F__)
    static const int64_t perm_tbl[8][8] __attribute__((aligned(64))) = {
        {0, 1, 2, 3, 4, 5, 6, 7},
        {1, 0, 3, 2, 5, 4, 7, 6},
        {2, 3, 0, 1, 6, 7, 4, 5},
        {3, 2, 1, 0, 7, 6, 5, 4},
        {4, 5, 6, 7, 0, 1, 2, 3},
        {5, 4, 7, 6, 1, 0, 3, 2},
        {6, 7, 4, 5, 2, 3, 0, 1},
        {7, 6, 5, 4, 3, 2, 1, 0}
    };
#endif

    int fallback = 0;
    #pragma omp parallel for schedule(dynamic, 4) if (!omp_in_parallel() && n_cosets >= 1024)
    for (slong base = 0; base < n_cosets; base += 8) {
        int fb_chk;
        #pragma omp atomic read
        fb_chk = fallback;
        if (fb_chk) continue;

        slong min_eo = e_out[base];
        for (int r = 1; r < 8; r++)
            if (e_out[base + r] < min_eo) min_eo = e_out[base + r];

        slong p_lim = n_cosets;
        if (ord != NULL) {
            slong thr = min_eo - eL_max + fast_skip_de;
            slong lo = 0, hi = n_cosets;
            while (lo < hi) {
                slong mid = lo + ((hi - lo) >> 1);
                if (eR_desc[mid] >= thr) lo = mid + 1;
                else hi = mid;
            }
            p_lim = lo;
        }
        const int64_t tail_rem = (int64_t)(n_cosets - p_lim);

        double acc_re_arr[8]  __attribute__((aligned(64)));
        double acc_im_arr[8]  __attribute__((aligned(64)));
        double rad_acc_arr[8] __attribute__((aligned(64)));
        double mag_acc_arr[8] __attribute__((aligned(64)));
        int64_t term_cnt_arr[8]    __attribute__((aligned(64)));
        int64_t skip_de_cnt_arr[8] __attribute__((aligned(64)));

#if defined(__AVX512F__)
        __m512d acc_re  = _mm512_setzero_pd();
        __m512d acc_im  = _mm512_setzero_pd();
        __m512d rad_acc = _mm512_setzero_pd();
        __m512d mag_acc = _mm512_setzero_pd();
        __m512i term_cnt_v    = _mm512_setzero_si512();
        __m512i skip_de_cnt_v = _mm512_set1_epi64((long long)tail_rem);
        __m512i eo_v    = _mm512_loadu_si512((const void *)(e_out + base));
        __m512i max_de_v = _mm512_set1_epi64(200LL);
        __m512i one_i   = _mm512_set1_epi64(1LL);
        __m512i fskip_v = _mm512_set1_epi64((long long)fast_skip_de);
        __m512i bias_v  = _mm512_set1_epi64(1023LL);

        __m512i perm_v[8];
        for (int r = 0; r < 8; r++)
            perm_v[r] = _mm512_load_si512((const void *)perm_tbl[r]);

        for (slong p = 0; p < p_lim; p++) {
            const slong cr = (ord != NULL) ? ord[p] : p;
            const int cr_low = (int)(cr & 7);
            const slong blk = (cr ^ base) & ~((slong)7);
            const __m512i pv = perm_v[cr_low];

            __m512i el_v = _mm512_permutexvar_epi64(pv, _mm512_loadu_si512((const void *)(eL + blk)));
            __m512i er_v = _mm512_set1_epi64((long long)eR[cr]);
            __m512i de_v = _mm512_sub_epi64(_mm512_add_epi64(el_v, er_v), eo_v);

            if (__builtin_expect(_mm512_cmpgt_epi64_mask(de_v, max_de_v) != 0, 0)) {
                #pragma omp atomic write
                fallback = 1;
                break;
            }
            __mmask8 m_tiny = _mm512_cmplt_epi64_mask(de_v, fskip_v);
            if (m_tiny)
                skip_de_cnt_v = _mm512_mask_add_epi64(skip_de_cnt_v, m_tiny, skip_de_cnt_v, one_i);

            __mmask8 m_do = (__mmask8)(~m_tiny);
            if (!m_do) continue;

            __m512d scale_v = _mm512_castsi512_pd(
                _mm512_slli_epi64(_mm512_maskz_add_epi64(m_do, de_v, bias_v), 52));

            __m512d uRr_v = _mm512_set1_pd(uRr[cr]);
            __m512d uRi_v = _mm512_set1_pd(uRi[cr]);
            __m512d uLr_v = _mm512_permutexvar_pd(pv, _mm512_load_pd(uLr + blk));
            __m512d uLi_v = _mm512_permutexvar_pd(pv, _mm512_load_pd(uLi + blk));

            __m512d pr = _mm512_fmsub_pd(uLr_v, uRr_v, _mm512_mul_pd(uLi_v, uRi_v));
            __m512d pi = _mm512_fmadd_pd(uLr_v, uRi_v, _mm512_mul_pd(uLi_v, uRr_v));

            acc_re = _mm512_mask3_fmadd_pd(scale_v, pr, acc_re, m_do);
            acc_im = _mm512_mask3_fmadd_pd(scale_v, pi, acc_im, m_do);

            __m512d aR_v = _mm512_set1_pd(aR[cr]);
            __m512d rR_v = _mm512_set1_pd(rR[cr]);
            __m512d aL_v = _mm512_permutexvar_pd(pv, _mm512_load_pd(aL + blk));
            __m512d rL_v = _mm512_permutexvar_pd(pv, _mm512_load_pd(rL + blk));

            __m512d r_term = _mm512_fmadd_pd(aR_v, rL_v, _mm512_mul_pd(rR_v, _mm512_add_pd(aL_v, rL_v)));
            __m512d m_term = _mm512_mul_pd(aL_v, aR_v);
            rad_acc = _mm512_mask3_fmadd_pd(scale_v, r_term, rad_acc, m_do);
            mag_acc = _mm512_mask3_fmadd_pd(scale_v, m_term, mag_acc, m_do);
            term_cnt_v = _mm512_mask_add_epi64(term_cnt_v, m_do, term_cnt_v, one_i);
        }

        _mm512_store_pd(acc_re_arr,  acc_re);
        _mm512_store_pd(acc_im_arr,  acc_im);
        _mm512_store_pd(rad_acc_arr, rad_acc);
        _mm512_store_pd(mag_acc_arr, mag_acc);
        _mm512_store_si512((void *)term_cnt_arr,    term_cnt_v);
        _mm512_store_si512((void *)skip_de_cnt_arr, skip_de_cnt_v);
#else
        for (int r = 0; r < 8; r++) {
            slong a = base + r;
            slong eo = e_out[a];
            double ar = 0.0, ai = 0.0, ra = 0.0, ma = 0.0;
            int64_t tc = 0, sdc = tail_rem;
            for (slong p = 0; p < p_lim; p++) {
                slong cr = (ord != NULL) ? ord[p] : p;
                slong cl = cr ^ a;
                slong de = eL[cl] + eR[cr] - eo;
                if (de > 200) {
                    #pragma omp atomic write
                    fallback = 1;
                    break;
                }
                if (de < fast_skip_de) { sdc++; continue; }
                double sc = s1_pow2_exact(de);
                ar += sc * (uLr[cl] * uRr[cr] - uLi[cl] * uRi[cr]);
                ai += sc * (uLr[cl] * uRi[cr] + uLi[cl] * uRr[cr]);
                ra += sc * (aR[cr] * rL[cl] + rR[cr] * (aL[cl] + rL[cl]));
                ma += sc * (aL[cl] * aR[cr]);
                tc++;
            }
            acc_re_arr[r] = ar; acc_im_arr[r] = ai;
            rad_acc_arr[r] = ra; mag_acc_arr[r] = ma;
            term_cnt_arr[r] = tc; skip_de_cnt_arr[r] = sdc;
        }
#endif

        #pragma omp atomic read
        fb_chk = fallback;
        if (fb_chk) continue;

        for (int r = 0; r < 8; r++) {
            slong a = base + r;
            double cnt_d = (double)term_cnt_arr[r];
            double acc_rad = rad_acc_arr[r] * 1.00001 +
                             (1.65e-16 * (cnt_d + 3.0)) * mag_acc_arr[r] +
                             (cnt_d + 8.0) * 1e-300 +
                             (double)skip_de_cnt_arr[r] * skip_de_unit;
            double vr = acc_re_arr[r], vi = acc_im_arr[r];
            double va = s1_hypot(vr, vi) * 1.000001;

            double mr = imo_re[a], mi = imo_im[a], md = imo_rad[a];
            if (imo2_re != NULL) {
                double m1a = s1_hypot(mr, mi) * 1.000001;
                double m2r = imo2_re[a], m2i = imo2_im[a], m2d = imo2_rad[a];
                double m2a = s1_hypot(m2r, m2i) * 1.000001;
                double t_r = mr * m2r - mi * m2i;
                double t_i = mr * m2i + mi * m2r;
                md = (m1a * m2d + md * (m2a + m2d)) * 1.00001 + 3.5e-16 * m1a * m2a + 1e-300;
                mr = t_r; mi = t_i;
            }
            double ma = s1_hypot(mr, mi) * 1.000001;
            double nr = vr * mr - vi * mi;
            double ni = vr * mi + vi * mr;
            double nd = (va * md + acc_rad * (ma + md)) * 1.00001 + 3.5e-16 * va * ma + 1e-300;

            if (div_re != NULL) {
                double br = div_re[a], bi = div_im[a], bd = div_rad[a];
                double b2 = br * br + bi * bi;
                double ba = sqrt(b2);
                double b_lb = ba * (1.0 - 1e-14) - bd;
                if (!(b_lb > 0.0) || !isfinite(b_lb)) {
                    #pragma omp atomic write
                    fallback = 1;
                    break;
                }
                double inv_b2 = 1.0 / b2;
                double qr = (nr * br + ni * bi) * inv_b2;
                double qi = (ni * br - nr * bi) * inv_b2;
                double na = s1_hypot(nr, ni) * 1.000001;
                double qd = ((na * bd + ba * nd) / (ba * b_lb)) * 1.00001 +
                            8.0e-16 * (na / ba) + 1e-300;
                if (!isfinite(qr) || !isfinite(qi) || !isfinite(qd) ||
                    fabs(qr) > lim || fabs(qi) > lim || qd > lim) {
                    #pragma omp atomic write
                    fallback = 1;
                    break;
                }
                out_re[a] = qr; out_im[a] = qi; out_rad[a] = qd;
            } else {
                if (!isfinite(nr) || !isfinite(ni) || !isfinite(nd) ||
                    fabs(nr) > lim || fabs(ni) > lim || nd > lim) {
                    #pragma omp atomic write
                    fallback = 1;
                    break;
                }
                out_re[a] = nr; out_im[a] = ni; out_rad[a] = nd;
            }
        }
    }

    if (fallback) return 0;
    if (stats) stats->ldexp_calls++;
    return 1;
}

int s1_fast_aux_eval_point(
    acb_ptr *g_out,
    acb_ptr *G_out,
    acb_ptr g_all_den_out,
    acb_ptr G_all_den_out,
    double **D_acc_d,
    double *Dall_acc_d,
    int square_D,
    double **F1_re,
    double **F1_im,
    double **F1_rad,
    double cm,
    double sm,
    const double *const *G_ctr_re,
    const double *const *G_ctr_im,
    const double *const *G_ctr_rad,
    const double *Gall_ctr_re,
    const double *Gall_ctr_im,
    const double *Gall_ctr_rad,
    const s1_aux_ctx_t *actx,
    const acb_t tau_w,
    double tail_p1_ub,
    double tail_top_ub,
    const double *tail_save_ub,
    const double *const *lock_re,
    const double *const *lock_im,
    const double *const *lock_rad,
    const double *lock_all_re,
    const double *lock_all_im,
    const double *lock_all_rad,
    slong J_lock_max,
    slong J_save,
    slong J_act_save,
    slong j_top,
    slong prec,
    s1_aux_ws_t *aws,
    theta_doubling_stats_t *stats)
{
    if (prec > 64 || actx == NULL || !actx->valid || aws == NULL ||
        j_top < 0 || j_top + 2 > aws->J_cap || j_top + 2 > actx->J_cap)
        return 0;
    if (!isfinite(tail_p1_ub) || !isfinite(tail_top_ub))
        return 0;
    if ((g_all_den_out != NULL || G_all_den_out != NULL || Dall_acc_d != NULL) &&
        lock_all_re == NULL && actx->lead_all_re == NULL)
        return 0;

    /* Staging buffer for atomic D_acc_d & F1 commit (so partial failure never corrupts caller!) */
    const int use_D_acc = (D_acc_d != NULL && G_ctr_re != NULL && J_act_save >= 0);
    const int want_f1 = (use_D_acc && square_D && F1_re != NULL && F1_im != NULL && F1_rad != NULL);
    if (actx == NULL || !actx->valid || aws == NULL || !aws->valid ||
        actx->n_act < 2 || (!actx->is_unshifted_z && actx->n_act < 4) ||
        j_top >= 1021 || j_top + 1 >= actx->J_cap || j_top + 1 >= aws->J_cap)
        return 0;

    const int use_Dall_acc = (Dall_acc_d != NULL && Gall_ctr_re != NULL);
    const slong D_len = use_D_acc ? ((J_act_save + 1) * actx->n_cosets) : 0;
    double *D_tmp[4]   = {NULL, NULL, NULL, NULL};
    double *F1r_tmp[4] = {NULL, NULL, NULL, NULL};
    double *F1i_tmp[4] = {NULL, NULL, NULL, NULL};
    double *F1d_tmp[4] = {NULL, NULL, NULL, NULL};
    double *Dall_tmp = NULL;
    if (use_D_acc) {
        int aok = 1;
        for (int k = 0; k < actx->n_act; k++) {
            D_tmp[k] = (double *)malloc((size_t)D_len * sizeof(double));
            if (!D_tmp[k]) aok = 0;
            if (want_f1) {
                F1r_tmp[k] = (double *)malloc((size_t)D_len * sizeof(double));
                F1i_tmp[k] = (double *)malloc((size_t)D_len * sizeof(double));
                F1d_tmp[k] = (double *)malloc((size_t)D_len * sizeof(double));
                if (!F1r_tmp[k] || !F1i_tmp[k] || !F1d_tmp[k]) aok = 0;
            }
        }
        if (!aok) {
            for (int k = 0; k < actx->n_act; k++) {
                free(D_tmp[k]); free(F1r_tmp[k]); free(F1i_tmp[k]); free(F1d_tmp[k]);
            }
            return 0;
        }
    }
    if (use_Dall_acc) {
        Dall_tmp = (double *)malloc((size_t)actx->n_cosets * (size_t)actx->n_cosets * sizeof(double));
        if (!Dall_tmp) {
            for (int k = 0; k < actx->n_act; k++) {
                free(D_tmp[k]); free(F1r_tmp[k]); free(F1i_tmp[k]); free(F1d_tmp[k]);
            }
            return 0;
        }
    }

#define S1_AUX_CLEANUP_AND_FAIL() do { \
    for (int _k = 0; _k < actx->n_act; _k++) { \
        free(D_tmp[_k]); free(F1r_tmp[_k]); free(F1i_tmp[_k]); free(F1d_tmp[_k]); \
    } \
    free(Dall_tmp); \
    return 0; \
} while (0)

    const slong s = actx->s;
    const slong n_cosets = actx->n_cosets;
    const int n_act = actx->n_act;
    const int n_all_m = actx->n_all_m;

    if (!acb_is_finite(tau_w)) S1_AUX_CLEANUP_AND_FAIL();
    double tr = arf_get_d(arb_midref(acb_realref(tau_w)), ARF_RND_NEAR);
    double ti = arf_get_d(arb_midref(acb_imagref(tau_w)), ARF_RND_NEAR);
    double wr_rad = mag_get_d(arb_radref(acb_realref(tau_w))) * 1.000001 + fabs(tr) * 1.12e-16 + 1e-300;
    double wi_rad = mag_get_d(arb_radref(acb_imagref(tau_w))) * 1.000001 + fabs(ti) * 1.12e-16 + 1e-300;
    double t_rad = s1_hypot(wr_rad, wi_rad) * 1.000001;
    double tau_re_lb = tr * (1.0 - 1e-14) - t_rad;
    if (!(tau_re_lb > 0.0) || !isfinite(tr) || !isfinite(ti) || !isfinite(t_rad))
        S1_AUX_CLEANUP_AND_FAIL();

    /* Prepare all j_top + 2 exponential levels for every needed auxiliary slot m */
    const slong n_lvls = j_top + 2;
    for (int m = 0; m < n_all_m; m++) {
        if (!actx->is_unshifted_z && m == 3) continue;
        if (!s1_eb_factor_and_square_vec(
                aws->e_lvl[m], aws->m_re[m], aws->m_im[m], aws->m_rad[m],
                aws->im_re[m], aws->im_im[m], aws->im_rad[m],
                actx->d_mid[m], actx->d_rad[m], tr, ti, t_rad, n_cosets, n_lvls))
            S1_AUX_CLEANUP_AND_FAIL();
    }

    /* Local swappable pointers so aws-owned allocations remain intact */
    double *cr[4] = {0}, *ci[4] = {0}, *cd[4] = {0}, *nr[4] = {0}, *ni[4] = {0}, *nd[4] = {0};
    for (int k = 0; k < n_act; k++) {
        cr[k] = aws->cur_re[k]; ci[k] = aws->cur_im[k]; cd[k] = aws->cur_rad[k];
        nr[k] = aws->nxt_re[k]; ni[k] = aws->nxt_im[k]; nd[k] = aws->nxt_rad[k];
    }

    /* Seed level j_top + 1 (slot 0, m = 1) and level j_top (all active slots) */
    const slong off_p1  = (j_top + 1) * n_cosets;
    const slong off_top = j_top * n_cosets;
    for (slong a = 0; a < n_cosets; a++) {
        aws->g1p1_re[a]  = actx->lead_re[0][off_p1 + a];
        aws->g1p1_im[a]  = actx->lead_im[0][off_p1 + a];
        aws->g1p1_rad[a] = actx->lead_rad[0][off_p1 + a] + tail_p1_ub;
    }
    for (int k = 0; k < n_act; k++) {
        for (slong a = 0; a < n_cosets; a++) {
            cr[k][a] = actx->lead_re[k][off_top + a];
            ci[k][a] = actx->lead_im[k][off_top + a];
            cd[k][a] = actx->lead_rad[k][off_top + a] + tail_top_ub;
            if (g_out != NULL && j_top <= J_save) {
                arb_set_d(acb_realref(g_out[k] + off_top + a), cr[k][a]);
                arb_set_d(acb_imagref(g_out[k] + off_top + a), ci[k][a]);
                mag_set_d(arb_radref(acb_realref(g_out[k] + off_top + a)), cd[k][a]);
                mag_set_d(arb_radref(acb_imagref(g_out[k] + off_top + a)), cd[k][a]);
            }
        }
    }
    if (g_out != NULL && tail_save_ub != NULL) {
        for (slong j = j_top + 1; j <= J_save; j++) {
            if (j >= actx->J_cap || !isfinite(tail_save_ub[j])) S1_AUX_CLEANUP_AND_FAIL();
            const slong off_j = j * n_cosets;
            for (int k = 0; k < n_act; k++) {
                for (slong a = 0; a < n_cosets; a++) {
                    double rad_j = actx->lead_rad[k][off_j + a] + tail_save_ub[j];
                    arb_set_d(acb_realref(g_out[k] + off_j + a), actx->lead_re[k][off_j + a]);
                    arb_set_d(acb_imagref(g_out[k] + off_j + a), actx->lead_im[k][off_j + a]);
                    mag_set_d(arb_radref(acb_realref(g_out[k] + off_j + a)), rad_j);
                    mag_set_d(arb_radref(acb_imagref(g_out[k] + off_j + a)), rad_j);
                }
            }
        }
    }

    theta_doubling_stats_t loc_stats = {0, 0, -1000000000L};

    /* Initial algebraic recovery of cur_0 at level j_top */
    for (slong a = 0; a < n_cosets; a++)
        aws->e02_si[a] = aws->e_lvl[0][off_top + a] + aws->e_lvl[2][off_top + a];
    if (!s1_eb_aux_xor_conv(
            aws->cur0_re, aws->cur0_im, aws->cur0_rad,
            aws->g1p1_re, aws->g1p1_im, aws->g1p1_rad,
            aws->g1p1_re, aws->g1p1_im, aws->g1p1_rad,
            aws->e_lvl[1] + off_p1, aws->m_re[1] + off_p1, aws->m_im[1] + off_p1, aws->m_rad[1] + off_p1,
            aws->e_lvl[1] + off_p1, aws->m_re[1] + off_p1, aws->m_im[1] + off_p1, aws->m_rad[1] + off_p1,
            aws->e02_si,
            aws->im_re[0] + off_top, aws->im_im[0] + off_top, aws->im_rad[0] + off_top,
            aws->im_re[2] + off_top, aws->im_im[2] + off_top, aws->im_rad[2] + off_top,
            cr[1], ci[1], cd[1],
            1, 0.0, 0.0, s, n_cosets, aws, &loc_stats))
        S1_AUX_CLEANUP_AND_FAIL();

    /* Backward pass j = j_top - 1 down to 0 */
    for (slong j = j_top - 1; j >= 0; j--) {
        const slong off_hi = (j + 1) * n_cosets;
        const slong off_lo = j * n_cosets;
        const double tau_hi_lb = tau_re_lb * s1_pow2_exact(j + 1);

        for (int k = 0; k < n_act; k++) {
            const int m_id = actx->active_ms[k];
            if (!s1_eb_aux_xor_conv(
                    aws->G_re, aws->G_im, aws->G_rad,
                    cr[k], ci[k], cd[k],
                    aws->cur0_re, aws->cur0_im, aws->cur0_rad,
                    aws->e_lvl[m_id] + off_hi, aws->m_re[m_id] + off_hi, aws->m_im[m_id] + off_hi, aws->m_rad[m_id] + off_hi,
                    aws->e_lvl[0]    + off_hi, aws->m_re[0]    + off_hi, aws->m_im[0]    + off_hi, aws->m_rad[0]    + off_hi,
                    aws->e_lvl[m_id] + off_hi,
                    aws->im_re[m_id] + off_hi, aws->im_im[m_id] + off_hi, aws->im_rad[m_id] + off_hi,
                    NULL, NULL, NULL, NULL, NULL, NULL,
                    0, actx->gap_lb[m_id], tau_hi_lb, s, n_cosets, aws, &loc_stats))
                S1_AUX_CLEANUP_AND_FAIL();

            if (use_D_acc && j <= J_act_save) {
                const double *ctr_r = G_ctr_re[k]  + off_lo;
                const double *ctr_i = G_ctr_im[k]  + off_lo;
                const double *ctr_d = G_ctr_rad[k] + off_lo;
                double *dst_d = D_tmp[k] + off_lo;
                double *dst_fr = want_f1 ? (F1r_tmp[k] + off_lo) : NULL;
                double *dst_fi = want_f1 ? (F1i_tmp[k] + off_lo) : NULL;
                double *dst_fd = want_f1 ? (F1d_tmp[k] + off_lo) : NULL;
                for (slong a = 0; a < n_cosets; a++) {
                    double ga_est = fabs(aws->G_re[a]) + fabs(aws->G_im[a]);
                    if (aws->G_rad[a] > 0.35 * ga_est) S1_AUX_CLEANUP_AND_FAIL();
                    double dr = aws->G_re[a] - ctr_r[a];
                    double di = aws->G_im[a] - ctr_i[a];
                    double drad = aws->G_rad[a] + ctr_d[a] +
                                  4.0e-16 * (fabs(aws->G_re[a]) + fabs(aws->G_im[a]) +
                                             fabs(ctr_r[a]) + fabs(ctr_i[a])) + 1e-300;
                    double dub = s1_hypot(dr, di) * 1.000001 + drad;
                    if (!isfinite(dub) || !isfinite(drad)) S1_AUX_CLEANUP_AND_FAIL();
                    dst_d[a] = dub;
                    if (want_f1) {
                        dst_fr[a] = dr * cm + di * sm;
                        dst_fi[a] = di * cm - dr * sm;
                        dst_fd[a] = drad * 1.000001 + 8.0e-16 * (fabs(dr) + fabs(di)) + 1e-300;
                    }
                }
            } else if (G_out != NULL && j <= J_act_save) {
                for (slong a = 0; a < n_cosets; a++) {
                    double ga_est = fabs(aws->G_re[a]) + fabs(aws->G_im[a]);
                    if (aws->G_rad[a] > 0.35 * ga_est) S1_AUX_CLEANUP_AND_FAIL();
                    arb_set_d(acb_realref(G_out[k] + off_lo + a), aws->G_re[a]);
                    arb_set_d(acb_imagref(G_out[k] + off_lo + a), aws->G_im[a]);
                    mag_set_d(arb_radref(acb_realref(G_out[k] + off_lo + a)), aws->G_rad[a]);
                    mag_set_d(arb_radref(acb_imagref(G_out[k] + off_lo + a)), aws->G_rad[a]);
                }
            }

            if (j == 0 && g_out == NULL && !use_Dall_acc && g_all_den_out == NULL && G_all_den_out == NULL)
                continue;

            const int use_lock = (lock_re != NULL && lock_re[k] != NULL && j <= J_lock_max);
            const double *hr = use_lock ? (lock_re[k]  + off_lo) : (actx->lead_re[k]  + off_lo);
            const double *hi = use_lock ? (lock_im[k]  + off_lo) : (actx->lead_im[k]  + off_lo);
            const double *hd = use_lock ? (lock_rad[k] + off_lo) : (actx->lead_rad[k] + off_lo);

            for (slong a = 0; a < n_cosets; a++) {
                if (s1_eb_sqrt_lock_one(
                        nr[k] + a, ni[k] + a, nd[k] + a,
                        aws->G_re[a], aws->G_im[a], aws->G_rad[a],
                        hr[a], hi[a], hd[a], 0, NULL) <= 0)
                    S1_AUX_CLEANUP_AND_FAIL();
                if (g_out != NULL && j <= J_save) {
                    arb_set_d(acb_realref(g_out[k] + off_lo + a), nr[k][a]);
                    arb_set_d(acb_imagref(g_out[k] + off_lo + a), ni[k][a]);
                    mag_set_d(arb_radref(acb_realref(g_out[k] + off_lo + a)), nd[k][a]);
                    mag_set_d(arb_radref(acb_imagref(g_out[k] + off_lo + a)), nd[k][a]);
                }
            }
        }

        /* Optional all-4^s j=0 denominator Level-0 FWHT directly in Euclidean double balls! */
        if (j == 0 && (g_all_den_out != NULL || G_all_den_out != NULL || use_Dall_acc)) {
            const int slot_den = actx->is_unshifted_z ? 1 : 3;
            const int m_den    = actx->active_ms[slot_den];
            const slong *e0_hi = aws->e_lvl[0]     + off_hi;
            const slong *em_hi = aws->e_lvl[m_den] + off_hi;
            const double *m0r = aws->m_re[0]     + off_hi, *m0i = aws->m_im[0]     + off_hi, *m0d = aws->m_rad[0]     + off_hi;
            const double *mmr = aws->m_re[m_den] + off_hi, *mmi = aws->m_im[m_den] + off_hi, *mmd = aws->m_rad[m_den] + off_hi;
            const double *imr = aws->im_re[m_den]+ off_hi, *imi = aws->im_im[m_den]+ off_hi, *imd = aws->im_rad[m_den]+ off_hi;

            double *u0r = aws->uR_re, *u0i = aws->uR_im, *a0 = aws->uR_abs, *r0 = aws->uR_rad;
            double *umr = aws->uL_re, *umi = aws->uL_im, *am = aws->uL_abs, *rm = aws->uL_rad;
            const double lim = 1e54;
            double M0 = 0.0, Mm = 0.0;
            for (slong c = 0; c < n_cosets; c++) {
                double g0r = aws->cur0_re[c], g0i = aws->cur0_im[c], g0d = aws->cur0_rad[c];
                double g0a = s1_hypot(g0r, g0i) * 1.000001;
                double ma0 = s1_hypot(m0r[c], m0i[c]) * 1.000001;
                u0r[c] = g0r * m0r[c] - g0i * m0i[c];
                u0i[c] = g0r * m0i[c] + g0i * m0r[c];
                r0[c]  = (g0a * m0d[c] + g0d * (ma0 + m0d[c])) * 1.00001 + 3.5e-16 * g0a * ma0 + 1e-300;
                a0[c]  = s1_hypot(u0r[c], u0i[c]) * 1.000001;
                if (!isfinite(a0[c]) || !isfinite(r0[c]) || a0[c] > lim || r0[c] > lim) S1_AUX_CLEANUP_AND_FAIL();
                if (a0[c] + r0[c] > M0) M0 = a0[c] + r0[c];

                double gmr = cr[slot_den][c], gmi = ci[slot_den][c], gmd = cd[slot_den][c];
                double gma = s1_hypot(gmr, gmi) * 1.000001;
                double mam = s1_hypot(mmr[c], mmi[c]) * 1.000001;
                umr[c] = gmr * mmr[c] - gmi * mmi[c];
                umi[c] = gmr * mmi[c] + gmi * mmr[c];
                rm[c]  = (gma * mmd[c] + gmd * (mam + mmd[c])) * 1.00001 + 3.5e-16 * gma * mam + 1e-300;
                am[c]  = s1_hypot(umr[c], umi[c]) * 1.000001;
                if (!isfinite(am[c]) || !isfinite(rm[c]) || am[c] > lim || rm[c] > lim) S1_AUX_CLEANUP_AND_FAIL();
                if (am[c] + rm[c] > Mm) Mm = am[c] + rm[c];
            }

            const slong skip_de = -64;
            const double skip_unit = M0 * Mm * s1_pow2_exact(skip_de) * 1.00001;
            const double g_s = 1.02 * (double)s * 1.1102230246251565e-16;
            const double *lh_r = (lock_all_re != NULL) ? lock_all_re  : actx->lead_all_re;
            const double *lh_i = (lock_all_im != NULL) ? lock_all_im  : actx->lead_all_im;
            const double *lh_d = (lock_all_rad != NULL) ? lock_all_rad : actx->lead_all_rad;
            double *row_r = aws->fw_re0, *row_i = aws->fw_im0;

            for (slong a = 0; a < n_cosets; a++) {
                double R1_row = 0.0, L1_row = 0.0;
                for (slong c = 0; c < n_cosets; c++) {
                    slong ac = a ^ c;
                    slong de = em_hi[ac] + e0_hi[c] - em_hi[a];
                    if (de > 200) S1_AUX_CLEANUP_AND_FAIL();
                    if (de < skip_de) {
                        row_r[c] = 0.0; row_i[c] = 0.0;
                        R1_row += skip_unit;
                    } else {
                        double sc = s1_pow2_exact(de);
                        double pr = umr[ac] * u0r[c] - umi[ac] * u0i[c];
                        double pi = umr[ac] * u0i[c] + umi[ac] * u0r[c];
                        double pd = (a0[c] * rm[ac] + r0[c] * (am[ac] + rm[ac])) * 1.00001 +
                                    3.5e-16 * a0[c] * am[ac] + 1e-300;
                        row_r[c] = sc * pr; row_i[c] = sc * pi;
                        R1_row += sc * pd;
                        L1_row += sc * s1_hypot(pr, pi);
                    }
                }
                s1_fwht_inplace_d(row_r, row_i, n_cosets);
                double err_row = R1_row * 1.00001 + g_s * 1.42 * L1_row + (double)s * (double)n_cosets * 1e-300;
                double ma = s1_hypot(imr[a], imi[a]) * 1.000001;
                for (slong b = 0; b < n_cosets; b++) {
                    double vr = row_r[b], vi = row_i[b];
                    double va = s1_hypot(vr, vi) * 1.000001;
                    double gr = vr * imr[a] - vi * imi[a];
                    double gi = vr * imi[a] + vi * imr[a];
                    double gd = (va * imd[a] + err_row * (ma + imd[a])) * 1.00001 + 3.5e-16 * va * ma + 1e-300;
                    if (__builtin_popcountll((unsigned long long)(a & b)) & 1) {
                        gr = -gr; gi = -gi;
                    }
                    if (!isfinite(gr) || !isfinite(gi) || !isfinite(gd)) S1_AUX_CLEANUP_AND_FAIL();
                    slong idx = a * n_cosets + b;
                    if (use_Dall_acc) {
                        double dr = gr - Gall_ctr_re[idx];
                        double di = gi - Gall_ctr_im[idx];
                        double dub = s1_hypot(dr, di) * 1.000001 + gd + Gall_ctr_rad[idx] + 1e-300;
                        if (!isfinite(dub)) S1_AUX_CLEANUP_AND_FAIL();
                        Dall_tmp[idx] = dub;
                    } else if (G_all_den_out != NULL) {
                        arb_set_d(acb_realref(G_all_den_out + idx), gr);
                        arb_set_d(acb_imagref(G_all_den_out + idx), gi);
                        mag_set_d(arb_radref(acb_realref(G_all_den_out + idx)), gd);
                        mag_set_d(arb_radref(acb_imagref(G_all_den_out + idx)), gd);
                    }
                    if (g_all_den_out != NULL) {
                        double wr, wi, wd;
                        if (s1_eb_sqrt_lock_one(&wr, &wi, &wd, gr, gi, gd,
                                                lh_r[idx], lh_i[idx], lh_d[idx], 0, NULL) <= 0)
                            S1_AUX_CLEANUP_AND_FAIL();
                        arb_set_d(acb_realref(g_all_den_out + idx), wr);
                        arb_set_d(acb_imagref(g_all_den_out + idx), wi);
                        mag_set_d(arb_radref(acb_realref(g_all_den_out + idx)), wd);
                        mag_set_d(arb_radref(acb_imagref(g_all_den_out + idx)), wd);
                    }
                }
            }
        }

        if (j > 0) {
            for (slong a = 0; a < n_cosets; a++)
                aws->e02_si[a] = aws->e_lvl[0][off_lo + a] + aws->e_lvl[2][off_lo + a];
            if (!s1_eb_aux_xor_conv(
                    aws->cur0_re, aws->cur0_im, aws->cur0_rad,
                    cr[0], ci[0], cd[0],
                    cr[0], ci[0], cd[0],
                    aws->e_lvl[1] + off_hi, aws->m_re[1] + off_hi, aws->m_im[1] + off_hi, aws->m_rad[1] + off_hi,
                    aws->e_lvl[1] + off_hi, aws->m_re[1] + off_hi, aws->m_im[1] + off_hi, aws->m_rad[1] + off_hi,
                    aws->e02_si,
                    aws->im_re[0] + off_lo, aws->im_im[0] + off_lo, aws->im_rad[0] + off_lo,
                    aws->im_re[2] + off_lo, aws->im_im[2] + off_lo, aws->im_rad[2] + off_lo,
                    nr[1], ni[1], nd[1],
                    1, 0.0, 0.0, s, n_cosets, aws, &loc_stats))
                S1_AUX_CLEANUP_AND_FAIL();
        }

        for (int k = 0; k < n_act; k++) {
            double *sw;
            sw = cr[k]; cr[k] = nr[k]; nr[k] = sw;
            sw = ci[k]; ci[k] = ni[k]; ni[k] = sw;
            sw = cd[k]; cd[k] = nd[k]; nd[k] = sw;
        }
    }

    /* Atomic commit of D_tmp -> D_acc_d (and F1_tmp -> F1) ONLY when ALL levels succeeded! */
    if (use_D_acc) {
        const slong lim_len = ((j_top - 1 < J_act_save) ? (j_top) : (J_act_save + 1)) * n_cosets;
        for (int k = 0; k < n_act; k++) {
            for (slong i = 0; i < lim_len; i++) {
                double d = D_tmp[k][i];
                D_acc_d[k][i] += square_D ? (d * d) : d;
                if (want_f1) {
                    F1_re[k][i]  += F1r_tmp[k][i];
                    F1_im[k][i]  += F1i_tmp[k][i];
                    F1_rad[k][i] += F1d_tmp[k][i];
                }
            }
            free(D_tmp[k]); free(F1r_tmp[k]); free(F1i_tmp[k]); free(F1d_tmp[k]);
        }
    }
    if (use_Dall_acc) {
        const slong n_all = n_cosets * n_cosets;
        for (slong i = 0; i < n_all; i++) {
            double d = Dall_tmp[i];
            Dall_acc_d[i] += square_D ? (d * d) : d;
        }
        free(Dall_tmp);
    }
#undef S1_AUX_CLEANUP_AND_FAIL

    if (stats) {
        stats->fwht_calls  += loc_stats.fwht_calls;
        stats->ldexp_calls += loc_stats.ldexp_calls;
    }
    return 1;
}

int s1_fast_aux_eval_x0_real_point(
    double *M_lvl_out,
    double tau_real,
    double tail_p1_ub,
    double tail_top_ub,
    const s1_aux_ctx_t *actx,
    slong j_top,
    s1_aux_ws_t *aws)
{
    if (M_lvl_out == NULL || actx == NULL || !actx->valid || aws == NULL || !aws->valid ||
        !(tau_real > 0.0) || !isfinite(tau_real) || !isfinite(tail_p1_ub) || !isfinite(tail_top_ub) ||
        j_top <= 0 || j_top >= 1020 || j_top + 2 > aws->J_cap || j_top + 2 > actx->J_cap)
        return 0;

    const slong s = actx->s;
    const slong n_cosets = actx->n_cosets;
    const int n_act = actx->n_act;
    const int n_all_m = actx->n_all_m;
    const double tr = tau_real;
    const double ti = 0.0;
    const double t_rad = 0.0;
    const double tau_re_lb = tr * (1.0 - 1e-14);
    const slong n_lvls = j_top + 2;

    for (int m = 0; m < n_all_m; m++) {
        if (!actx->is_unshifted_z && m == 3) continue;
        if (!s1_eb_factor_and_square_vec(
                aws->e_lvl[m], aws->m_re[m], aws->m_im[m], aws->m_rad[m],
                aws->im_re[m], aws->im_im[m], aws->im_rad[m],
                actx->d_mid[m], actx->d_rad[m], tr, ti, t_rad, n_cosets, n_lvls))
            return 0;
    }

    double *cr[4] = {0}, *ci[4] = {0}, *cd[4] = {0}, *nr[4] = {0}, *ni[4] = {0}, *nd[4] = {0};
    for (int k = 0; k < n_act; k++) {
        cr[k] = aws->cur_re[k]; ci[k] = aws->cur_im[k]; cd[k] = aws->cur_rad[k];
        nr[k] = aws->nxt_re[k]; ni[k] = aws->nxt_im[k]; nd[k] = aws->nxt_rad[k];
    }

    /* At X = 0, u = 0, every shifted slot m_k has unique Voronoi minimizer => lead = +1.0! */
    for (slong a = 0; a < n_cosets; a++) {
        aws->g1p1_re[a] = 1.0; aws->g1p1_im[a] = 0.0; aws->g1p1_rad[a] = tail_p1_ub;
        for (int k = 0; k < n_act; k++) {
            cr[k][a] = 1.0; ci[k][a] = 0.0; cd[k][a] = tail_top_ub;
        }
    }

    theta_doubling_stats_t loc_stats = {0, 0, -1000000000L};
    const slong off_p1  = (j_top + 1) * n_cosets;
    const slong off_top = j_top * n_cosets;
    for (slong a = 0; a < n_cosets; a++)
        aws->e02_si[a] = aws->e_lvl[0][off_top + a] + aws->e_lvl[2][off_top + a];
    if (!s1_eb_aux_xor_conv(
            aws->cur0_re, aws->cur0_im, aws->cur0_rad,
            aws->g1p1_re, aws->g1p1_im, aws->g1p1_rad,
            aws->g1p1_re, aws->g1p1_im, aws->g1p1_rad,
            aws->e_lvl[1] + off_p1, aws->m_re[1] + off_p1, aws->m_im[1] + off_p1, aws->m_rad[1] + off_p1,
            aws->e_lvl[1] + off_p1, aws->m_re[1] + off_p1, aws->m_im[1] + off_p1, aws->m_rad[1] + off_p1,
            aws->e02_si,
            aws->im_re[0] + off_top, aws->im_im[0] + off_top, aws->im_rad[0] + off_top,
            aws->im_re[2] + off_top, aws->im_im[2] + off_top, aws->im_rad[2] + off_top,
            cr[1], ci[1], cd[1],
            1, 0.0, 0.0, s, n_cosets, aws, &loc_stats))
        return 0;

    for (slong j = j_top - 1; j >= 0; j--) {
        const slong off_hi = (j + 1) * n_cosets;
        const slong off_lo = j * n_cosets;
        const double tau_hi_lb = tau_re_lb * s1_pow2_exact(j + 1);
        double m_max = 0.0;

        for (int k = 0; k < n_act; k++) {
            const int m_id = actx->active_ms[k];
            if (!s1_eb_aux_xor_conv(
                    aws->G_re, aws->G_im, aws->G_rad,
                    cr[k], ci[k], cd[k],
                    aws->cur0_re, aws->cur0_im, aws->cur0_rad,
                    aws->e_lvl[m_id] + off_hi, aws->m_re[m_id] + off_hi, aws->m_im[m_id] + off_hi, aws->m_rad[m_id] + off_hi,
                    aws->e_lvl[0]    + off_hi, aws->m_re[0]    + off_hi, aws->m_im[0]    + off_hi, aws->m_rad[0]    + off_hi,
                    aws->e_lvl[m_id] + off_hi,
                    aws->im_re[m_id] + off_hi, aws->im_im[m_id] + off_hi, aws->im_rad[m_id] + off_hi,
                    NULL, NULL, NULL, NULL, NULL, NULL,
                    0, actx->gap_lb[m_id], tau_hi_lb, s, n_cosets, aws, &loc_stats))
                return 0;

            for (slong a = 0; a < n_cosets; a++) {
                double gr = aws->G_re[a], grad = aws->G_rad[a];
                double g_lb = gr - grad;
                double g_ub = (gr + grad) * (1.0 + 1e-14);
                if (!(g_lb > 0.0) || !isfinite(g_ub)) return 0;
                if (g_ub > m_max) m_max = g_ub;
                if (j > 0) {
                    double sr = sqrt(gr);
                    double s_lb = sqrt(g_lb);
                    double srad = (grad / (sr + s_lb)) * 1.00001 + 8.0e-16 * sr + 1e-300;
                    if (!isfinite(sr) || !isfinite(srad)) return 0;
                    nr[k][a] = sr; ni[k][a] = 0.0; nd[k][a] = srad;
                }
            }
        }
        M_lvl_out[j] = m_max;

        if (j > 0) {
            for (slong a = 0; a < n_cosets; a++)
                aws->e02_si[a] = aws->e_lvl[0][off_lo + a] + aws->e_lvl[2][off_lo + a];
            if (!s1_eb_aux_xor_conv(
                    aws->cur0_re, aws->cur0_im, aws->cur0_rad,
                    cr[0], ci[0], cd[0],
                    cr[0], ci[0], cd[0],
                    aws->e_lvl[1] + off_hi, aws->m_re[1] + off_hi, aws->m_im[1] + off_hi, aws->m_rad[1] + off_hi,
                    aws->e_lvl[1] + off_hi, aws->m_re[1] + off_hi, aws->m_im[1] + off_hi, aws->m_rad[1] + off_hi,
                    aws->e02_si,
                    aws->im_re[0] + off_lo, aws->im_im[0] + off_lo, aws->im_rad[0] + off_lo,
                    aws->im_re[2] + off_lo, aws->im_im[2] + off_lo, aws->im_rad[2] + off_lo,
                    nr[1], ni[1], nd[1],
                    1, 0.0, 0.0, s, n_cosets, aws, &loc_stats))
                return 0;
        }
        for (int k = 0; k < n_act; k++) {
            double *sw;
            sw = cr[k]; cr[k] = nr[k]; nr[k] = sw;
            sw = ci[k]; ci[k] = ni[k]; ni[k] = sw;
            sw = cd[k]; cd[k] = nd[k]; nd[k] = sw;
        }
    }
    return 1;
}
