#define _POSIX_C_SOURCE 200809L
#include "theta_solver.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <flint/arf.h>
#include <flint/fmpq_vec.h>
#include <flint/fmpz_vec.h>
#include <flint/mag.h>

#ifdef _OPENMP
#include <omp.h>
#endif

/* Internal Stage-2 cached-k=0 exponential handoff (defined in src/stage2_interp.c) */
extern int theta_stage2_scalar_pass_cached(
    acb_ptr g0_out, acb_ptr gz_out,
    fmpz *e_k0_out, arb_ptr m_k0_out, int *k0_cached_out,
    const fmpq_mat_t X_k, const fmpq_mat_t Y_k, const fmpq *u_k,
    const theta_node_voronoi_t *nv, acb_srcptr hints_0, acb_srcptr hints_z,
    slong J_seed, slong J_hi, slong P_hi, slong L_bits, slong B_bits,
    theta_doubling_stats_t *stats);
extern int theta_stage2_finalize_output_cached(
    theta_output_t *out, acb_srcptr g_red_zprime,
    const theta_stage0_t *st, const theta_input_t *in, const arb_t cheb_err_ub,
    const fmpz *e_k0_cached, arb_srcptr m_k0_cached,
    slong P_hi, slong B_target);

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static slong input_bit_length(const theta_input_t *in)
{
    slong mx = 1;
    for (slong i = 0; i < in->s; i++) {
        for (slong j = 0; j < in->s; j++) {
            slong bx = fmpz_bits(fmpq_numref(fmpq_mat_entry(in->X, i, j))) +
                       fmpz_bits(fmpq_denref(fmpq_mat_entry(in->X, i, j)));
            slong by = fmpz_bits(fmpq_numref(fmpq_mat_entry(in->Y, i, j))) +
                       fmpz_bits(fmpq_denref(fmpq_mat_entry(in->Y, i, j)));
            if (bx > mx) mx = bx;
            if (by > mx) mx = by;
        }
        if (in->has_shift) {
            slong bu = fmpz_bits(fmpq_numref(in->u + i)) + fmpz_bits(fmpq_denref(in->u + i));
            slong bw = fmpz_bits(fmpq_numref(in->w + i)) + fmpz_bits(fmpq_denref(in->w + i));
            if (bu > mx) mx = bu;
            if (bw > mx) mx = bw;
        }
    }
    return mx;
}

static double fmpq_to_double_down(const fmpq_t q)
{
    arb_t a;
    arf_t lb;
    arb_init(a);
    arf_init(lb);
    arb_set_fmpq(a, q, 64);
    arb_get_lbound_arf(lb, a, 64);
    double v = arf_get_d(lb, ARF_RND_DOWN);
    arb_clear(a);
    arf_clear(lb);
    return v;
}

static slong next_pow2_slong(slong x)
{
    slong p = 16;
    while (p < x) p <<= 1;
    return p;
}

/* Compute Stage-1 parameters (J_seed, J_init, d_ord, N_fft) from gap_d and P_sign.
 * Uses exact exp(-pi * 0.87 * 2^J * gap) decay constant (ln(2) / (0.87 * pi) ~ 0.254). */
static void compute_stage1_schedule(
    slong *J_seed_out,
    slong *J_init_out,
    slong *d_ord_out,
    slong *N_fft_out,
    slong s,
    double gap_d,
    slong P_sign)
{
    const double c_dec = 0.26; /* > ln(2) / (0.87 * pi) */
    double j_seed_d = ceil(log2(fmax(2.0, c_dec * (double)(s + 6) / gap_d)));
    slong J_seed = (slong)j_seed_d;
    if (J_seed < 1) J_seed = 1;

    double j_init_d = ceil(log2(fmax(2.0, c_dec * (double)(P_sign + s + 24) / gap_d)));
    slong J_init = (slong)j_init_d;
    if (J_init < J_seed) J_init = J_seed;

    /* W=8 (R_an=7.2, r_max=1.58 => 2.19 bits/coeff) for P_sign < 256;
     * W=16 (R_an=14.4, r_max=2.08 => 2.79 bits/coeff) for P_sign >= 256. */
    double rate = (P_sign >= 256) ? 2.75 : 2.15;
    slong d_ord = (slong)ceil((0.55 * (double)P_sign + 10.0) / rate) + 2;
    if (d_ord < 18) d_ord = 18;
    slong N_fft = next_pow2_slong(2 * d_ord + 4);

    *J_seed_out = J_seed;
    *J_init_out = J_init;
    *d_ord_out = d_ord;
    *N_fft_out = N_fft;
}

/* Stage-1 engine selector: 0 = Alg A.2 Circle-FFT, 1 = Alg A.3 Shared-Arc, 2 = Streaming Poisson-Cauchy LV */
static int run_node_stage1_adaptive(
    acb_ptr *hints_0_ptr,
    acb_ptr *hints_z_ptr,
    slong *J_seed_out,
    slong *P_sign_out,
    const fmpq_mat_t X_k,
    const fmpq_mat_t Y_k,
    const fmpq *u_k,
    const theta_node_voronoi_t *nv,
    double gap_d,
    slong L_bits,
    slong B_bits,
    int max_esc,
    int s1_kind,
    uint64_t arc_seed,
    theta_stage1_cert_t *cert_out,
    theta_doubling_stats_t *stats)
{
    const slong s = nv->s;
    const slong n_cosets = nv->n_cosets;
    const int is_shifted = (u_k != NULL && hints_z_ptr != NULL);

    double j_seed_est_d = ceil(log2(fmax(2.0, 0.26 * (double)(s + 6) / gap_d)));
    slong J_seed_est = (slong)j_seed_est_d;
    if (J_seed_est < 1) J_seed_est = 1;

    /* Streaming-PC (s1_kind == 2) does not compound errors across homotopy steps,
     * so starting at single-limb 64-bit Arb on normal d_max (and scaling with
     * log2(d_max) + 2*J_seed on extreme-scale matrices like 1e40*I_3 so w_m*d_a
     * retains sharp phase) gives full pure-Arb certification at peak speed. */
    slong dmax_bits = 0;
    if (!fmpq_is_zero(nv->d_max_0)) {
        slong b = (slong)fmpz_bits(fmpq_numref(nv->d_max_0)) - (slong)fmpz_bits(fmpq_denref(nv->d_max_0)) + 2;
        if (b > dmax_bits) dmax_bits = b;
    }
    if (is_shifted && !fmpq_is_zero(nv->d_max_z)) {
        slong b = (slong)fmpz_bits(fmpq_numref(nv->d_max_z)) - (slong)fmpz_bits(fmpq_denref(nv->d_max_z)) + 2;
        if (b > dmax_bits) dmax_bits = b;
    }
    slong P_sign;
    if (s1_kind == 2) {
        P_sign = (dmax_bits <= 8 && J_seed_est <= 16) ? 64 : (dmax_bits + 2 * J_seed_est + 64);
        if (P_sign < 64) P_sign = 64;
    } else {
        P_sign = (s1_kind != 0) ? (72 + 4 * J_seed_est + 2 * s) : (80 + (s + 9) * J_seed_est);
        if (P_sign < 104) P_sign = 104;
    }

    for (int esc = 0; esc < max_esc; esc++) {
        slong J_seed = 0, J_init = 0, d_ord = 0, N_fft = 0;
        compute_stage1_schedule(&J_seed, &J_init, &d_ord, &N_fft, s, gap_d, P_sign);
        if (getenv("THETA_DEBUG")) {
            const char *mstr = (s1_kind == 2) ? "StreamPC" : (s1_kind == 1 ? "A3" : "A2");
            fprintf(stderr, "[DBG stage1] mode=%s esc=%d gap=%.3e J_seed=%ld J_init=%ld P_sign=%ld d_ord=%ld N_fft=%ld\n",
                    mstr, esc, gap_d, J_seed, J_init, P_sign,
                    s1_kind ? 1L : d_ord, s1_kind ? 1L : N_fft);
            fflush(stderr);
        }

        acb_ptr h0 = _acb_vec_init((J_seed + 1) * n_cosets);
        acb_ptr hz = is_shifted ? _acb_vec_init((J_seed + 1) * n_cosets) : NULL;

        theta_stage1_cert_t cert;
        memset(&cert, 0, sizeof(cert));
        int rc;
        if (s1_kind == 2) {
            rc = theta_stage1_stream_pc_sign_lock(
                h0, hz, X_k, Y_k, u_k, nv,
                J_seed, J_init, P_sign, L_bits, B_bits,
                arc_seed + (uint64_t)esc * 0x9E3779B9ULL, &cert, stats);
        } else if (s1_kind == 1) {
            rc = theta_stage1_shared_arc_sign_lock(
                h0, hz, X_k, Y_k, u_k, nv,
                J_seed, J_init, P_sign, L_bits, B_bits,
                arc_seed + (uint64_t)esc * 0x9E3779B9ULL, &cert, stats);
        } else {
            rc = theta_stage1_circle_sign_lock(
                h0, hz, X_k, Y_k, u_k, nv,
                J_seed, J_init, P_sign, d_ord, N_fft, L_bits, B_bits,
                &cert, stats);
        }

        if (rc == 0 && cert.inv3_certified) {
            *hints_0_ptr = h0;
            if (is_shifted) *hints_z_ptr = hz;
            *J_seed_out = J_seed;
            *P_sign_out = P_sign;
            if (cert_out) *cert_out = cert;
            return 0;
        }

        _acb_vec_clear(h0, (J_seed + 1) * n_cosets);
        if (hz) _acb_vec_clear(hz, (J_seed + 1) * n_cosets);
        if (rc == -2)
            return -2;
        P_sign = (P_sign * 3) / 2 + 16;
    }

    /* Automatic zero-error fallback: if Single-Circle Streaming PC fails a node,
     * try classic Alg. A.2 Circle-FFT once before rejecting the Las Vegas trial. */
    if (s1_kind == 2) {
        return run_node_stage1_adaptive(
            hints_0_ptr, hints_z_ptr, J_seed_out, P_sign_out,
            X_k, Y_k, u_k, nv, gap_d, L_bits, B_bits, 2, 0, arc_seed, cert_out, stats);
    }

    return -1;
}

/* ============================================================================
 * Output Lifecycle
 * ============================================================================ */

void theta_output_init(theta_output_t *out, slong s)
{
    memset(out, 0, sizeof(*out));
    out->s = s;
    out->n_cosets = WORD(1) << s;
    out->g = _acb_vec_init(out->n_cosets);
    out->theta_tilde = _acb_vec_init(out->n_cosets);
    out->raw_log_scale = _arb_vec_init(out->n_cosets);
}

void theta_output_clear(theta_output_t *out)
{
    if (out->g) _acb_vec_clear(out->g, out->n_cosets);
    if (out->theta_tilde) _acb_vec_clear(out->theta_tilde, out->n_cosets);
    if (out->raw_log_scale) _arb_vec_clear(out->raw_log_scale, out->n_cosets);
    memset(out, 0, sizeof(*out));
}

/* ============================================================================
 * Direct Tie-Free Fast Path (Theorem 4.3(2), M = 1, O~(2^{2s} poly(L) B))
 * ============================================================================ */

static int try_direct_tiefree(
    theta_output_t *out,
    const theta_stage0_t *st,
    const theta_input_t *in,
    slong L_bits,
    int s1_kind,
    theta_voronoi_backend_t v_backend,
    uint64_t seed)
{
    const slong s = st->s;
    const slong n_cosets = st->n_cosets;
    const slong B = in->B;
    const int is_shifted = st->has_shift;

    theta_node_voronoi_t nv;
    theta_node_voronoi_init(&nv, s);
    if (theta_node_voronoi_compute_ex(&nv, st->Y_red, is_shifted ? st->t_prime : NULL, v_backend) != 0) {
        theta_node_voronoi_clear(&nv);
        return -1;
    }

    double g0 = fmpq_to_double_down(nv.gap_0);
    double gz = fmpq_to_double_down(nv.gap_z);
    double gap_d = is_shifted ? fmin(g0, gz) : g0;
    if (!(gap_d > 1e-12)) {
        /* Tie or near-tie: direct unperturbed path is ineligible */
        theta_node_voronoi_clear(&nv);
        return 1;
    }

    double t1_start = now_ms();
    acb_ptr hints_0 = NULL, hints_z = NULL;
    slong J_seed = 0, P_sign = 0;
    theta_stage1_cert_t cert;
    memset(&cert, 0, sizeof(cert));
    theta_doubling_stats_t dbl_stats = {0, 0, 0};

    int rc1 = run_node_stage1_adaptive(
        &hints_0, is_shifted ? &hints_z : NULL,
        &J_seed, &P_sign,
        st->X_red, st->Y_red, is_shifted ? st->u_prime : NULL,
        &nv, gap_d, L_bits, B, 3, s1_kind, seed, &cert, &dbl_stats);
    double t1_ms = now_ms() - t1_start;

    if (rc1 != 0) {
        theta_node_voronoi_clear(&nv);
        return 2; /* Stage 1 failed (e.g. near-zero on unperturbed path); fall back to Alg A.4 */
    }

    double t2_start = now_ms();
    slong J_hi = (slong)ceil(log2(fmax(2.0, 0.23 * (double)(B + s + 32) / gap_d)));
    if (J_hi < J_seed) J_hi = J_seed;

    slong P_hi = B + 4 * J_hi + 2 * s + 64;
    acb_ptr g0_res = _acb_vec_init(n_cosets);
    acb_ptr gz_res = is_shifted ? _acb_vec_init(n_cosets) : NULL;
    fmpz *e_k0 = _fmpz_vec_init(n_cosets);
    arb_ptr m_k0 = _arb_vec_init(n_cosets);
    int ok = 0;

    for (int esc = 0; esc < 4; esc++) {
        int k0_cached = 0;
        if (theta_stage2_scalar_pass_cached(
                g0_res, gz_res, e_k0, m_k0, &k0_cached,
                st->X_red, st->Y_red, is_shifted ? st->u_prime : NULL,
                &nv, hints_0, hints_z,
                J_seed, J_hi, P_hi, L_bits, B, &dbl_stats) == 0) {
            if (theta_stage2_finalize_output_cached(
                    out, is_shifted ? gz_res : g0_res,
                    st, in, NULL,
                    k0_cached ? e_k0 : NULL,
                    k0_cached ? m_k0 : NULL,
                    P_hi, B) == 0) {
                ok = 1;
                break;
            }
        }
        P_hi += B / 2 + 128 + 4 * J_hi;
    }
    double t2_ms = now_ms() - t2_start;

    _fmpz_vec_clear(e_k0, n_cosets);
    _arb_vec_clear(m_k0, n_cosets);
    _acb_vec_clear(g0_res, n_cosets);
    if (gz_res) _acb_vec_clear(gz_res, n_cosets);
    _acb_vec_clear(hints_0, (J_seed + 1) * n_cosets);
    if (hints_z) _acb_vec_clear(hints_z, (J_seed + 1) * n_cosets);
    theta_node_voronoi_clear(&nv);

    if (!ok) return 3;

    out->diag.mode_used = (s1_kind == 2) ? THETA_MODE_STREAM_PC
                        : ((s1_kind == 1) ? THETA_MODE_SHARED_ARC : THETA_MODE_DIRECT_TIEFREE);
    out->diag.trials = 1;
    out->diag.M_nodes = 1;
    out->diag.max_J_seed = J_seed;
    out->diag.max_J_hi = J_hi;
    out->diag.P_sign_used = P_sign;
    out->diag.P_hi_used = P_hi;
    out->diag.stage1_arc_evals = cert.arc_evals;
    out->diag.stage1_buf_bytes = cert.stage1_buf_bytes;
    out->diag.min_gap_0 = g0;
    out->diag.min_gap_z = gz;
    out->diag.max_bh_ratio = cert.max_bh_ratio;
    out->diag.time_stage1_ms = t1_ms;
    out->diag.time_stage2_ms = t2_ms;
    out->diag.dbl_stats = dbl_stats;
    return 0;
}

/* ============================================================================
 * Main Top-Level Algorithm A.4 Certified Las Vegas Solver
 * ============================================================================ */

int theta_solve(
    theta_output_t *out,
    const theta_input_t *in,
    const theta_opts_t *opts_in)
{
    double t_all_start = now_ms();
    theta_opts_t opts;
    if (opts_in != NULL) opts = *opts_in;
    else theta_opts_default(&opts);

    if (opts.num_threads > 0) {
#ifdef _OPENMP
        omp_set_num_threads(opts.num_threads);
#endif
    }

    const slong s = in->s;
    const slong n_cosets = WORD(1) << s;
    const slong B = in->B;
    const slong L_bits = input_bit_length(in);

    /* Stage 0 (Algorithm A.1) */
    double t0_start = now_ms();
    theta_stage0_t st;
    theta_stage0_init(&st, s);
    int rc0 = theta_stage0_prepare(&st, in, 0);
    double t0_ms = now_ms() - t0_start;
    if (rc0 != 0) {
        theta_stage0_clear(&st);
        return -10 + rc0;
    }

    /* Default zero-error Stage-1 engine is Single-Circle Streaming Poisson-Cauchy (s1_kind = 2),
     * with automatic Alg. A.2 Circle-FFT fallback; explicit Alg. A.2 is available via CIRCLE_FFT/STRICT_DAG. */
    const int s1_kind = (opts.mode == THETA_MODE_SHARED_ARC) ? 1
                      : ((opts.mode == THETA_MODE_CIRCLE_FFT ||
                          opts.mode == THETA_MODE_CIRCLE_FFT_DIRECT ||
                          opts.mode == THETA_MODE_STRICT_DAG) ? 0 : 2);

    /* Optional Theorem 4.3(2) Direct Tie-Free Fast Path */
    const int try_direct = (opts.mode == THETA_MODE_DIRECT_TIEFREE ||
                            opts.mode == THETA_MODE_STREAM_PC ||
                            opts.mode == THETA_MODE_SHARED_ARC ||
                            opts.mode == THETA_MODE_CIRCLE_FFT_DIRECT);
    if (try_direct) {
        int rcd = try_direct_tiefree(out, &st, in, L_bits, s1_kind, opts.voronoi_backend, opts.seed);
        if (rcd == 0) {
            out->diag.time_stage0_ms = t0_ms;
            out->diag.time_total_ms = now_ms() - t_all_start;
            theta_stage0_clear(&st);
            return 0;
        }
    }

    /* Full Algorithm A.4 Zero-Error Las Vegas Perturbed Chebyshev Loop */
    theta_rng_t rng;
    theta_rng_seed(&rng, opts.seed);

    slong B_draw = 64 + 4 * s + (slong)ceil(log2((double)(B + 16)));
    slong P_hi = B + 12 * s + 192;

    theta_params_t pm;
    theta_params_init(&pm);
    theta_params_build(&pm, s, B, st.mu_sq, B_draw, P_hi);
    const slong M = pm.M;

    double delta_floor_d = arf_get_d(arb_midref(pm.delta_floor), ARF_RND_DOWN);
    int max_trials = (opts.max_trials > 0) ? opts.max_trials : 16;

    for (int trial = 1; trial <= max_trials; trial++) {
        theta_perturb_t pt;
        theta_perturb_init(&pt, s, st.has_shift);

        int inv1_ok = 0;
        for (int dr = 0; dr < 16; dr++) {
            if (theta_perturb_draw_and_certify(&pt, &st, &rng, B_draw) == 0) {
                inv1_ok = 1;
                break;
            }
        }
        if (!inv1_ok) {
            theta_perturb_clear(&pt);
            continue;
        }

        /* Per-node storage (Stage 1 hints saved so Stage 2 can escalate P_hi without redoing Stage 1) */
        theta_node_voronoi_t *nvs = (theta_node_voronoi_t *)calloc((size_t)M, sizeof(theta_node_voronoi_t));
        fmpq_mat_t *X_ks = (fmpq_mat_t *)calloc((size_t)M, sizeof(fmpq_mat_t));
        fmpq_mat_t *Y_ks = (fmpq_mat_t *)calloc((size_t)M, sizeof(fmpq_mat_t));
        fmpq **u_ks = (fmpq **)calloc((size_t)M, sizeof(fmpq *));
        fmpq **w_ks = (fmpq **)calloc((size_t)M, sizeof(fmpq *));
        fmpq **t_ks = (fmpq **)calloc((size_t)M, sizeof(fmpq *));
        acb_ptr *hints_0_arr = (acb_ptr *)calloc((size_t)M, sizeof(acb_ptr));
        acb_ptr *hints_z_arr = (acb_ptr *)calloc((size_t)M, sizeof(acb_ptr));
        slong *J_seeds = (slong *)calloc((size_t)M, sizeof(slong));
        slong *J_his   = (slong *)calloc((size_t)M, sizeof(slong));
        slong *P_signs = (slong *)calloc((size_t)M, sizeof(slong));
        double *gap0_arr = (double *)calloc((size_t)M, sizeof(double));
        double *gapz_arr = (double *)calloc((size_t)M, sizeof(double));
        double *bh_arr   = (double *)calloc((size_t)M, sizeof(double));
        slong  *arc_arr  = (slong *)calloc((size_t)M, sizeof(slong));
        size_t *buf_arr  = (size_t *)calloc((size_t)M, sizeof(size_t));

        for (slong k = 0; k < M; k++) {
            theta_node_voronoi_init(&nvs[k], s);
            fmpq_mat_init(X_ks[k], s, s);
            fmpq_mat_init(Y_ks[k], s, s);
            if (st.has_shift) {
                u_ks[k] = _fmpq_vec_init(s);
                w_ks[k] = _fmpq_vec_init(s);
                t_ks[k] = _fmpq_vec_init(s);
            }
        }

        /* Stage 0-node + Stage 1 across all M Chebyshev nodes in parallel (OpenMP) */
        double t1_start = now_ms();
        int trial_ok = 1;
        theta_doubling_stats_t trial_stats = {0, 0, 0};

        #pragma omp parallel for schedule(dynamic)
        for (slong k = 0; k < M; k++) {
            int cur_ok;
            #pragma omp atomic read
            cur_ok = trial_ok;
            if (!cur_ok) continue;

            if (theta_perturb_build_node(
                    X_ks[k], Y_ks[k], u_ks[k], w_ks[k], t_ks[k],
                    &st, &pt, pm.zeta_nodes + k) != 0) {
                #pragma omp atomic write
                trial_ok = 0;
                continue;
            }

            if (theta_node_voronoi_compute_ex(&nvs[k], Y_ks[k], t_ks[k], opts.voronoi_backend) != 0) {
                #pragma omp atomic write
                trial_ok = 0;
                continue;
            }

            double g0 = fmpq_to_double_down(nvs[k].gap_0);
            double gz = fmpq_to_double_down(nvs[k].gap_z);
            double gap_k = st.has_shift ? fmin(g0, gz) : g0;
            gap0_arr[k] = g0;
            gapz_arr[k] = gz;

            /* Invariant (ii): Delta_min >= Delta_floor */
            if (!(gap_k > 0.0) || gap_k < delta_floor_d) {
                #pragma omp atomic write
                trial_ok = 0;
                continue;
            }

            theta_stage1_cert_t cert_k;
            memset(&cert_k, 0, sizeof(cert_k));
            theta_doubling_stats_t loc_st = {0, 0, 0};
            if (run_node_stage1_adaptive(
                    &hints_0_arr[k], st.has_shift ? &hints_z_arr[k] : NULL,
                    &J_seeds[k], &P_signs[k],
                    X_ks[k], Y_ks[k], u_ks[k], &nvs[k],
                    gap_k, L_bits, B, 2, s1_kind,
                    opts.seed ^ ((uint64_t)trial << 32) ^ (uint64_t)k,
                    &cert_k, &loc_st) != 0) {
                #pragma omp atomic write
                trial_ok = 0;
                continue;
            }

            bh_arr[k] = cert_k.max_bh_ratio;
            arc_arr[k] = cert_k.arc_evals;
            buf_arr[k] = cert_k.stage1_buf_bytes;
            slong jh = (slong)ceil(log2(fmax(2.0, 0.23 * (double)(B + pm.g_lam + s + 32) / gap_k)));
            if (jh < J_seeds[k]) jh = J_seeds[k];
            J_his[k] = jh;

            #pragma omp critical
            {
                trial_stats.ldexp_calls += loc_st.ldexp_calls;
                trial_stats.fwht_calls  += loc_st.fwht_calls;
                if (loc_st.ldexp_calls > 0 &&
                    (trial_stats.ldexp_calls == loc_st.ldexp_calls ||
                     loc_st.max_delta_exp > trial_stats.max_delta_exp))
                    trial_stats.max_delta_exp = loc_st.max_delta_exp;
            }
        }
        double t1_ms = now_ms() - t1_start;

        /* Stage 2 scalar pass + centered barycentric interpolation (with P_hi escalation if needed) */
        double t2_start = now_ms();
        int stage2_ok = 0;
        slong P_hi_cur = P_hi;

        if (trial_ok) {
            slong max_Jhi = 0;
            for (slong k = 0; k < M; k++) {
                if (J_his[k] > max_Jhi) max_Jhi = J_his[k];
            }
            if (P_hi_cur < B + 6 * max_Jhi + 4 * s + pm.g_lam + 64)
                P_hi_cur = B + 6 * max_Jhi + 4 * s + pm.g_lam + 64;

            for (int esc2 = 0; esc2 < 4 && !stage2_ok; esc2++) {
                /* Ensure barycentric weights are computed at >= P_hi_cur bits */
                if (pm.P_hi < P_hi_cur)
                    theta_params_build(&pm, s, B, st.mu_sq, B_draw, P_hi_cur);

                acb_ptr H_nodes = _acb_vec_init(M * n_cosets);
                int s2_all_ok = 1;

                #pragma omp parallel for schedule(static)
                for (slong k = 0; k < M; k++) {
                    int c_ok;
                    #pragma omp atomic read
                    c_ok = s2_all_ok;
                    if (!c_ok) continue;

                    acb_ptr g0_k = _acb_vec_init(n_cosets);
                    acb_ptr gz_k = st.has_shift ? _acb_vec_init(n_cosets) : NULL;
                    acb_ptr c_cent = _acb_vec_init(n_cosets);
                    theta_doubling_stats_t loc_st = {0, 0, 0};

                    int rcs = theta_stage2_scalar_pass(
                        g0_k, gz_k,
                        X_ks[k], Y_ks[k], u_ks[k],
                        &nvs[k], hints_0_arr[k], hints_z_arr[k],
                        J_seeds[k], J_his[k], P_hi_cur, L_bits, B, &loc_st);

                    if (rcs != 0) {
                        #pragma omp atomic write
                        s2_all_ok = 0;
                    } else {
                        theta_stage2_centered_factor(
                            c_cent, &st, &pt, pm.zeta_nodes + k,
                            Y_ks[k], t_ks[k], &nvs[k], P_hi_cur);
                        acb_srcptr g_use = st.has_shift ? gz_k : g0_k;
                        for (slong a = 0; a < n_cosets; a++)
                            acb_mul(H_nodes + k * n_cosets + a, c_cent + a, g_use + a, P_hi_cur);

                        #pragma omp critical
                        {
                            trial_stats.ldexp_calls += loc_st.ldexp_calls;
                            trial_stats.fwht_calls  += loc_st.fwht_calls;
                            if (loc_st.ldexp_calls > 0 &&
                                (trial_stats.ldexp_calls == loc_st.ldexp_calls ||
                                 loc_st.max_delta_exp > trial_stats.max_delta_exp))
                                trial_stats.max_delta_exp = loc_st.max_delta_exp;
                        }
                    }

                    _acb_vec_clear(c_cent, n_cosets);
                    _acb_vec_clear(g0_k, n_cosets);
                    if (gz_k) _acb_vec_clear(gz_k, n_cosets);
                }

                if (s2_all_ok) {
                    /* Exact-node barycentric interpolation at zeta = 0 */
                    acb_ptr g_red = _acb_vec_init(n_cosets);
                    acb_t term_b;
                    acb_init(term_b);
                    for (slong a = 0; a < n_cosets; a++) {
                        acb_zero(g_red + a);
                        for (slong k = 0; k < M; k++) {
                            acb_mul_arb(term_b, H_nodes + k * n_cosets + a, pm.bary_w0 + k, P_hi_cur);
                            acb_add(g_red + a, g_red + a, term_b, P_hi_cur);
                        }
                    }
                    acb_clear(term_b);

                    if (theta_stage2_finalize_output(
                            out, g_red, &st, in, pm.cheb_err_ub, P_hi_cur, B) == 0) {
                        stage2_ok = 1;
                    }
                    _acb_vec_clear(g_red, n_cosets);
                }

                _acb_vec_clear(H_nodes, M * n_cosets);
                if (!stage2_ok)
                    P_hi_cur += B / 2 + 128 + 6 * max_Jhi;
            }
        }
        double t2_ms = now_ms() - t2_start;

        /* Collect diagnostics before freeing per-node arrays */
        if (trial_ok && stage2_ok) {
            slong mx_js = 0, mx_jh = 0, mx_ps = 0, tot_arc = 0;
            size_t mx_buf = 0;
            double mn_g0 = 1e300, mn_gz = 1e300, mx_bh = 0.0;
            for (slong k = 0; k < M; k++) {
                if (J_seeds[k] > mx_js) mx_js = J_seeds[k];
                if (J_his[k] > mx_jh) mx_jh = J_his[k];
                if (P_signs[k] > mx_ps) mx_ps = P_signs[k];
                tot_arc += arc_arr[k];
                if (buf_arr[k] > mx_buf) mx_buf = buf_arr[k];
                if (gap0_arr[k] < mn_g0) mn_g0 = gap0_arr[k];
                if (gapz_arr[k] < mn_gz) mn_gz = gapz_arr[k];
                if (bh_arr[k] > mx_bh) mx_bh = bh_arr[k];
            }
            out->diag.mode_used = (s1_kind == 2) ? THETA_MODE_STREAM_PC
                                : ((s1_kind == 1) ? THETA_MODE_SHARED_ARC : THETA_MODE_ADAPTIVE_CERT);
            out->diag.trials = trial;
            out->diag.M_nodes = M;
            out->diag.max_J_seed = mx_js;
            out->diag.max_J_hi = mx_jh;
            out->diag.P_sign_used = mx_ps;
            out->diag.P_hi_used = P_hi_cur;
            out->diag.stage1_arc_evals = tot_arc;
            out->diag.stage1_buf_bytes = mx_buf;
            out->diag.min_gap_0 = mn_g0;
            out->diag.min_gap_z = mn_gz;
            out->diag.max_bh_ratio = mx_bh;
            out->diag.time_stage0_ms = t0_ms;
            out->diag.time_stage1_ms = t1_ms;
            out->diag.time_stage2_ms = t2_ms;
            out->diag.time_total_ms = now_ms() - t_all_start;
            out->diag.dbl_stats = trial_stats;
        }

        /* Clean up trial allocations */
        for (slong k = 0; k < M; k++) {
            theta_node_voronoi_clear(&nvs[k]);
            fmpq_mat_clear(X_ks[k]);
            fmpq_mat_clear(Y_ks[k]);
            if (u_ks[k]) _fmpq_vec_clear(u_ks[k], s);
            if (w_ks[k]) _fmpq_vec_clear(w_ks[k], s);
            if (t_ks[k]) _fmpq_vec_clear(t_ks[k], s);
            if (hints_0_arr[k]) _acb_vec_clear(hints_0_arr[k], (J_seeds[k] + 1) * n_cosets);
            if (hints_z_arr[k]) _acb_vec_clear(hints_z_arr[k], (J_seeds[k] + 1) * n_cosets);
        }
        free(nvs); free(X_ks); free(Y_ks); free(u_ks); free(w_ks); free(t_ks);
        free(hints_0_arr); free(hints_z_arr);
        free(J_seeds); free(J_his); free(P_signs);
        free(gap0_arr); free(gapz_arr); free(bh_arr); free(arc_arr); free(buf_arr);
        theta_perturb_clear(&pt);

        if (trial_ok && stage2_ok) {
            theta_params_clear(&pm);
            theta_stage0_clear(&st);
            return 0;
        }
    }

    theta_params_clear(&pm);
    theta_stage0_clear(&st);
    return -100; /* Exhausted max_trials */
}
