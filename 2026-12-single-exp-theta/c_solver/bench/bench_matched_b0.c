#define _POSIX_C_SOURCE 200809L
#include "theta_solver.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <flint/arf.h>
#include <flint/flint.h>

#ifdef _OPENMP
#include <omp.h>
#endif

/* Reproducible matched b = 0 benchmark driver comparing equal 2^s outputs
 * (modified theta_tilde_a AND normalized g_a) under equal thread ceilings against
 * FLINT 3.6.0 acb_theta_sum (all_a=1, all_b=0, tilde=1) and acb_theta_ql_exact
 * (all=0, shifted_prec=1), reporting both successful-call and total-with-retries
 * FLINT timings (including exp(pi * d_a) rescaling with explicitly shared exact d_a
 * and precision escalation until BOTH theta_tilde_a and g_a have Euclidean radius < 2^{-B}),
 * strict per-output radius checks (< 2^{-B}) on ALL FOUR arrays (solver g, solver tilde,
 * FLINT g, FLINT tilde), and 100% overlap certification for zero-error Stream-PC LV. */

static int fmpz_is_pow2(const fmpz_t n)
{
    if (fmpz_sgn(n) <= 0) return 0;
    fmpz_t m, a;
    fmpz_init(m); fmpz_init(a);
    fmpz_sub_ui(m, n, 1);
    fmpz_and(a, n, m);
    int ok = fmpz_is_zero(a);
    fmpz_clear(m); fmpz_clear(a);
    return ok;
}

/* Exact sufficient check that input Omega = X + i Y lies in the Siegel fundamental domain F_s:
 *  - symmetric X, Y; |X_{ij}| <= 1/2
 *  - Y_{k, k+1} >= 0 and Y_{0,0} <= ... <= Y_{s-1,s-1}
 *  - exact rational LDL^T check that Y - I_s is strictly positive definite (so lam_min(Y) > 1,
 *    which automatically enforces |det(C Omega + D)| >= 1 for all Sp_{2s}(Z))
 *  - exact rational Minkowski reduction certificate for every column j >= 1:
 *      (a) max_{i < j} |Y_{ij}| <= 1/2  (with Y > I_s and |u_i| <= u_i^2, implies
 *          v^T Y v >= Y_{jj} for every v with |v_j| = 1, v_{>j} = 0), and
 *      (b) sum_{i < j} Y_{ij}^2 <= (3/4) Y_{jj}  (completing the square with Y > I_s
 *          implies v^T Y v >= m^2 (Y_{jj} - ||b||^2) >= Y_{jj} for every |v_j| = m >= 2).
 *    Together with Y_{00} <= ... <= Y_{s-1,s-1}, this certifies v^T Y v >= Y_{kk} >= Y_{jj}
 *    for every nonzero integer vector v with last nonzero index k >= j (full Minkowski reduction).
 *  - when require_dyadic != 0, every denominator of X and Y is an exact power of two. */
static int verify_input_in_Fs(const theta_input_t *in, int require_dyadic)
{
    const slong s = in->s;
    fmpq_t half, three_q, abs_x, tmp, sum, rhs;
    fmpq_init(half); fmpq_init(three_q); fmpq_init(abs_x);
    fmpq_init(tmp); fmpq_init(sum); fmpq_init(rhs);
    fmpq_set_si(half, 1, 2);
    fmpq_set_si(three_q, 3, 4);

    int ok = 1;
    for (slong i = 0; i < s && ok; i++) {
        if (i + 1 < s) {
            if (fmpq_cmp(fmpq_mat_entry(in->Y, i, i), fmpq_mat_entry(in->Y, i + 1, i + 1)) > 0)
                ok = 0;
            if (fmpq_sgn(fmpq_mat_entry(in->Y, i, i + 1)) < 0)
                ok = 0;
        }
        for (slong j = 0; j < s && ok; j++) {
            if (!fmpq_equal(fmpq_mat_entry(in->X, i, j), fmpq_mat_entry(in->X, j, i)) ||
                !fmpq_equal(fmpq_mat_entry(in->Y, i, j), fmpq_mat_entry(in->Y, j, i)))
                ok = 0;
            fmpq_abs(abs_x, fmpq_mat_entry(in->X, i, j));
            if (fmpq_cmp(abs_x, half) > 0)
                ok = 0;
            if (require_dyadic) {
                if (!fmpz_is_pow2(fmpq_denref(fmpq_mat_entry(in->X, i, j))) ||
                    !fmpz_is_pow2(fmpq_denref(fmpq_mat_entry(in->Y, i, j))))
                    ok = 0;
            }
        }
    }

    /* Exact rational Minkowski reduction sufficiency checks for every column j >= 1 */
    for (slong j = 1; j < s && ok; j++) {
        fmpq_zero(sum);
        for (slong i = 0; i < j; i++) {
            fmpq_abs(abs_x, fmpq_mat_entry(in->Y, i, j));
            if (fmpq_cmp(abs_x, half) > 0) { ok = 0; break; }
            fmpq_mul(tmp, abs_x, abs_x);
            fmpq_add(sum, sum, tmp);
        }
        if (ok) {
            fmpq_mul(rhs, three_q, fmpq_mat_entry(in->Y, j, j));
            if (fmpq_cmp(sum, rhs) > 0) ok = 0;
        }
    }

    /* Exact rational LDL^T on A = Y - I_s to certify lam_min(Y) > 1 */
    if (ok && s > 0) {
        fmpq_mat_t L;
        fmpq_mat_init(L, s, s);
        fmpq *D = (fmpq *)calloc((size_t)s, sizeof(fmpq));
        for (slong i = 0; i < s; i++) fmpq_init(D + i);
        for (slong i = 0; i < s && ok; i++) {
            fmpq_sub_si(sum, fmpq_mat_entry(in->Y, i, i), 1);
            for (slong k = 0; k < i; k++) {
                fmpq_mul(tmp, fmpq_mat_entry(L, i, k), fmpq_mat_entry(L, i, k));
                fmpq_mul(tmp, tmp, D + k);
                fmpq_sub(sum, sum, tmp);
            }
            fmpq_set(D + i, sum);
            if (fmpq_sgn(D + i) <= 0) { ok = 0; break; }
            fmpq_one(fmpq_mat_entry(L, i, i));
            for (slong j = i + 1; j < s; j++) {
                fmpq_set(sum, fmpq_mat_entry(in->Y, j, i));
                for (slong k = 0; k < i; k++) {
                    fmpq_mul(tmp, fmpq_mat_entry(L, j, k), fmpq_mat_entry(L, i, k));
                    fmpq_mul(tmp, tmp, D + k);
                    fmpq_sub(sum, sum, tmp);
                }
                fmpq_div(fmpq_mat_entry(L, j, i), sum, D + i);
            }
        }
        for (slong i = 0; i < s; i++) fmpq_clear(D + i);
        free(D);
        fmpq_mat_clear(L);
    }

    fmpq_clear(half); fmpq_clear(three_q); fmpq_clear(abs_x);
    fmpq_clear(tmp); fmpq_clear(sum); fmpq_clear(rhs);
    return ok;
}

/* Smooth CLI F_s family (matches theta_cli default instance byte-for-byte,
 * strictly inside F_s with Y_{k,k+1} = +1/(7+k) > 0, |X_{ij}| <= 1/2, Y > I_s). */
static void make_cli_fs(theta_input_t *in, slong s, slong B)
{
    theta_input_init(in, s, 0, B);
    for (slong i = 0; i < s; i++) {
        fmpq_set_si(fmpq_mat_entry(in->Y, i, i), 10 + 3 * i, 8);
        fmpq_set_si(fmpq_mat_entry(in->X, i, i), (i & 1) ? 1 : -1, 7);
        for (slong j = i + 1; j < s; j++) {
            slong ynum = (j == i + 1) ? 1 : (((i + j) % 2 == 0) ? 1 : -1);
            slong den = 5 + 2 * (j - i) + i;
            fmpq_set_si(fmpq_mat_entry(in->Y, i, j), ynum, den);
            fmpq_set_si(fmpq_mat_entry(in->Y, j, i), ynum, den);
            fmpq_set_si(fmpq_mat_entry(in->X, i, j), 1, 5 + (j - i));
            fmpq_set_si(fmpq_mat_entry(in->X, j, i), 1, 5 + (j - i));
        }
    }
}

/* Dense strictly-dyadic F_s family (fixed seed, every denominator is an exact power of 2,
 * Y_{k,k+1} > 0, |X_{ij}| <= 7/16 < 1/2, Y > I_s). */
static void make_dense_dyadic_fs(theta_input_t *in, slong s, slong B)
{
    theta_input_init(in, s, 0, B);
    theta_rng_t rng;
    theta_rng_seed(&rng, 0x20261227ULL ^ (uint64_t)s * 0x9E3779B97F4A7C15ULL);
    for (slong i = 0; i < s; i++) {
        fmpq_set_si(fmpq_mat_entry(in->Y, i, i), 24 + 2 * i, 16);
        slong xi = (slong)(theta_rng_u32(&rng) % 15) - 7;
        fmpq_set_si(fmpq_mat_entry(in->X, i, i), xi, 16);
        for (slong j = i + 1; j < s; j++) {
            slong ynum = (j == i + 1)
                ? (1 + (slong)(theta_rng_u32(&rng) % 3))
                : ((slong)(theta_rng_u32(&rng) % 7) - 3);
            slong xnum = (slong)(theta_rng_u32(&rng) % 15) - 7;
            slong shift = (j - i < 4) ? (j - i) : 4;
            slong yden = WORD(16) << shift;
            fmpq_set_si(fmpq_mat_entry(in->Y, i, j), ynum, yden);
            fmpq_set_si(fmpq_mat_entry(in->Y, j, i), ynum, yden);
            fmpq_set_si(fmpq_mat_entry(in->X, i, j), xnum, 16);
            fmpq_set_si(fmpq_mat_entry(in->X, j, i), xnum, 16);
        }
    }
}

static int acb_meets_euc_rad(const acb_t v, const mag_t lim_sq)
{
    if (!acb_is_finite(v)) return 0;
    mag_t rm, im, r2;
    mag_init(rm); mag_init(im); mag_init(r2);
    mag_mul(rm, arb_radref(acb_realref(v)), arb_radref(acb_realref(v)));
    mag_mul(im, arb_radref(acb_imagref(v)), arb_radref(acb_imagref(v)));
    mag_add(r2, rm, im);
    int ok = (mag_cmp(r2, lim_sq) < 0);
    mag_clear(rm); mag_clear(im); mag_clear(r2);
    return ok;
}

/* Verify solver's own Euclidean output radii (< 2^{-B}) on BOTH theta_tilde and g. */
static int verify_solver_self_rad(const theta_output_t *out, slong B)
{
    const slong n = out->n_cosets;
    mag_t lim_sq;
    mag_init(lim_sq);
    mag_set_ui_2exp_si(lim_sq, 1, -B);
    mag_mul(lim_sq, lim_sq, lim_sq);
    int ok = 1;
    for (slong a = 0; a < n; a++) {
        if (!acb_meets_euc_rad(out->theta_tilde + a, lim_sq) ||
            !acb_meets_euc_rad(out->g + a, lim_sq)) {
            ok = 0;
            break;
        }
    }
    mag_clear(lim_sq);
    return ok;
}

/* Verify 100% overlap AND strict Euclidean radius < 2^{-B} on ALL FOUR outputs:
 * solver theta_tilde_a, solver g_a, FLINT theta_tilde_a, and FLINT g_a. */
static int verify_both_outputs_overlap(
    const theta_output_t *out,
    acb_srcptr fl_tilde,
    acb_srcptr fl_g,
    slong B,
    double *max_rad_g_out,
    double *max_rad_tilde_out)
{
    const slong n = out->n_cosets;
    mag_t lim_sq;
    mag_init(lim_sq);
    mag_set_ui_2exp_si(lim_sq, 1, -B);
    mag_mul(lim_sq, lim_sq, lim_sq);

    int ok = 1;
    for (slong a = 0; a < n; a++) {
        if (!acb_overlaps(out->theta_tilde + a, fl_tilde + a) ||
            !acb_overlaps(out->g + a, fl_g + a) ||
            !acb_meets_euc_rad(out->theta_tilde + a, lim_sq) ||
            !acb_meets_euc_rad(out->g + a, lim_sq) ||
            !acb_meets_euc_rad(fl_tilde + a, lim_sq) ||
            !acb_meets_euc_rad(fl_g + a, lim_sq)) {
            ok = 0;
            break;
        }
    }

    if (max_rad_g_out) *max_rad_g_out = out->diag.max_out_rad_g;
    if (max_rad_tilde_out) *max_rad_tilde_out = out->diag.max_out_rad_tilde;

    mag_clear(lim_sq);
    return ok;
}

/* Fair initial working precision for FLINT matched b = 0 evaluation (tilde + exp(pi d_a) -> g):
 * accounts for exact shared d_max(Y) rescaling loss (pi d_max / ln 2 bits) plus O(s) internal
 * doubling guard bits, avoiding artificial attempt-0 failure and precision doubling. */
static slong flint_fair_init_prec(const fmpq *d0_shared, slong s, slong B, int is_ql)
{
    const slong n_cosets = WORD(1) << s;
    double d_max = 0.0;
    for (slong a = 0; a < n_cosets; a++) {
        double da = fmpq_get_d(d0_shared + a);
        if (da > d_max) d_max = da;
    }
    slong d_bits = (d_max > 0.0) ? (slong)ceil(4.5323601418271938 * d_max) : 0;
    return is_ql ? (B + d_bits + 12 * s + 56) : (B + d_bits + 24);
}

int main(int argc, char **argv)
{
    int threads = 1;
    slong s_min = 3, s_max = 7;
    slong B = 64;
    int use_dyadic = 0;
    int run_sum = 1;
    int run_ql = 1;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--s-min") == 0 && i + 1 < argc) s_min = atol(argv[++i]);
        else if (strcmp(argv[i], "--s-max") == 0 && i + 1 < argc) s_max = atol(argv[++i]);
        else if (strcmp(argv[i], "--B") == 0 && i + 1 < argc) B = atol(argv[++i]);
        else if (strcmp(argv[i], "--dyadic") == 0) use_dyadic = 1;
        else if (strcmp(argv[i], "--no-sum") == 0) run_sum = 0;
        else if (strcmp(argv[i], "--no-ql") == 0) run_ql = 0;
    }
    if (threads < 1) threads = 1;
    flint_set_num_threads(threads);
#ifdef _OPENMP
    omp_set_num_threads(threads);
#endif

    const char *env_pure = getenv("THETA_STAGE1_PURE_ARB");
    const int pure_arb = (env_pure != NULL && strcmp(env_pure, "1") == 0);
    printf("================================================================================================================\n");
    printf("Matched b=0 Benchmark (%s F_s, B=%ld, threads=%d, stage1_arith=%s)\n",
           use_dyadic ? "dense-dyadic" : "smooth-CLI", B, threads,
           pure_arb ? "pure-arb" : "fast-double-ball+arb-fallback");
    printf("Generator: %s; solver_seed=0x5EED123456789ABC.\n",
           use_dyadic ? "dense-dyadic (seed=0x20261227^s*0x9E3779B97F4A7C15, pow2 dens, Y_{k,k+1}>0)"
                      : "theta_cli default (Y_{ii}=(10+3i)/8, Y_{i,i+1}=+1/(7+i), den=5+2(j-i)+i)");
    printf("FLINT timings include exp(pi*d_a) scaling (explicitly shared exact d_a) & retries until BOTH tilde and g < 2^{-%ld}.\n", B);
    printf("================================================================================================================\n");
    printf("  %2s | %19s | %21s | %11s | %15s | %s\n",
           "s", "FLINT sum (ok/tot)", "FLINT ql (ok/tot,r)", "StreamPC LV", "vs ql (ok/tot)", "Verified (tilde+g)");
    printf("  ---+---------------------+-----------------------+-------------+-----------------+--------------------\n");

    int verified_rows = 0;
    int unchecked_rows = 0;
    int failed_rows = 0;
    int total_rows = 0;
    for (slong s = s_min; s <= s_max; s++) {
        total_rows++;
        const slong n_cosets = WORD(1) << s;
        theta_input_t in;
        if (use_dyadic) make_dense_dyadic_fs(&in, s, B);
        else make_cli_fs(&in, s, B);

        if (!verify_input_in_Fs(&in, use_dyadic)) {
            fprintf(stderr, "FATAL: generated rank-%ld input failed F_s / dyadic domain verification!\n", (long)s);
            theta_input_clear(&in);
            flint_cleanup();
            return 2;
        }

        /* Precompute exact Stage-0 coset distances d_a(Y; 0) explicitly shared with FLINT's
         * timed normalization step (our solver still computes Stage 0 inside its own timing). */
        theta_node_voronoi_t nv_shared;
        theta_node_voronoi_init(&nv_shared, s);
        if (theta_node_voronoi_compute(&nv_shared, in.Y, NULL) != 0) {
            fprintf(stderr, "FATAL: exact d_a precomputation failed at s=%ld\n", (long)s);
            theta_node_voronoi_clear(&nv_shared);
            theta_input_clear(&in);
            flint_cleanup();
            return 2;
        }

        /* 1. Stream-PC zero-error Las Vegas (Parseval L2 alpha=7/10) */
        theta_opts_t opts_pc;
        theta_opts_default(&opts_pc);
        opts_pc.mode = THETA_MODE_STREAM_PC;
        opts_pc.num_threads = threads;
        theta_output_t out_pc;
        theta_output_init(&out_pc, s);
        int rc_pc = theta_solve(&out_pc, &in, &opts_pc);
        int self_rad_ok = (rc_pc == 0 && verify_solver_self_rad(&out_pc, B));

        /* 2. FLINT acb_theta_sum (b=0, matched tilde + g) */
        const slong flint_sum_prec = flint_fair_init_prec(nv_shared.d0, s, B, 0);
        const slong flint_ql_prec  = flint_fair_init_prec(nv_shared.d0, s, B, 1);
        double t_sum_ok = -1.0, t_sum_tot = -1.0;
        int sum_retries = 0;
        int ran_sum = 0;
        int pc_sum_ok = 0;
        if (run_sum && s <= 7 && B <= 256) {
            ran_sum = 1;
            acb_ptr fl_sum_tilde = _acb_vec_init(n_cosets);
            acb_ptr fl_sum_g     = _acb_vec_init(n_cosets);
            int rc_sum = theta_flint_eval_sum_b0_matched(
                fl_sum_tilde, fl_sum_g, &in, nv_shared.d0, flint_sum_prec, B,
                &sum_retries, &t_sum_ok, &t_sum_tot);
            if (rc_sum == 0 && rc_pc == 0 &&
                verify_both_outputs_overlap(&out_pc, fl_sum_tilde, fl_sum_g, B, NULL, NULL)) {
                pc_sum_ok = 1;
            }
            _acb_vec_clear(fl_sum_tilde, n_cosets);
            _acb_vec_clear(fl_sum_g, n_cosets);
        }

        /* 3. FLINT acb_theta_ql_exact (b=0, matched tilde + g) */
        double t_ql_ok = -1.0, t_ql_tot = -1.0;
        int ql_retries = 0;
        int ran_ql = 0;
        int pc_ql_ok = 0;
        if (run_ql) {
            ran_ql = 1;
            acb_ptr fl_ql_tilde = _acb_vec_init(n_cosets);
            acb_ptr fl_ql_g     = _acb_vec_init(n_cosets);
            int rc_ql = theta_flint_eval_ql_b0_matched(
                fl_ql_tilde, fl_ql_g, &in, nv_shared.d0, flint_ql_prec, B,
                &ql_retries, &t_ql_ok, &t_ql_tot);
            if (rc_ql == 0 && rc_pc == 0 &&
                verify_both_outputs_overlap(&out_pc, fl_ql_tilde, fl_ql_g, B, NULL, NULL)) {
                pc_ql_ok = 1;
            }
            _acb_vec_clear(fl_ql_tilde, n_cosets);
            _acb_vec_clear(fl_ql_g, n_cosets);
        }

        const int ran_any_ref = (ran_sum || ran_ql);
        const char *pc_status;
        if (!self_rad_ok || (ran_sum && !pc_sum_ok) || (ran_ql && !pc_ql_ok)) {
            pc_status = "FAIL";
            failed_rows++;
        } else if (!ran_any_ref) {
            pc_status = "UNCHECKED";
            unchecked_rows++;
        } else {
            pc_status = "PASS";
            verified_rows++;
        }

        char sum_s[32], ql_s[32], sp_s[32];
        if (t_sum_ok >= 0.0) snprintf(sum_s, sizeof(sum_s), "%6.2f/%6.2fms r=%d", t_sum_ok, t_sum_tot, sum_retries);
        else snprintf(sum_s, sizeof(sum_s), "%19s", "(skipped)");
        if (t_ql_ok >= 0.0) snprintf(ql_s, sizeof(ql_s), "%7.2f/%7.2fms r=%d", t_ql_ok, t_ql_tot, ql_retries);
        else snprintf(ql_s, sizeof(ql_s), "%21s", "(skipped)");
        if (t_ql_ok >= 0.0 && rc_pc == 0 && out_pc.diag.time_total_ms > 0.0)
            snprintf(sp_s, sizeof(sp_s), "%5.2fx / %5.2fx",
                     t_ql_ok / out_pc.diag.time_total_ms,
                     t_ql_tot / out_pc.diag.time_total_ms);
        else
            snprintf(sp_s, sizeof(sp_s), "%15s", "---");

        printf("  %2ld | %19s | %21s | %8.2f ms | %15s | PC:%s\n",
               s, sum_s, ql_s,
               (rc_pc == 0) ? out_pc.diag.time_total_ms : -1.0,
               sp_s,
               pc_status);
        fflush(stdout);

        theta_node_voronoi_clear(&nv_shared);
        theta_output_clear(&out_pc);
        theta_input_clear(&in);
    }
    const char *overall_status = (failed_rows > 0)
        ? "FAIL"
        : ((unchecked_rows > 0) ? "UNCHECKED" : "100% PASS");
    printf("Summary: StreamPC LV %s (%d/%d verified against FLINT on BOTH tilde and g; %d unchecked, %d failed).\n",
           overall_status, verified_rows, total_rows, unchecked_rows, failed_rows);

    flint_cleanup();
    if (failed_rows > 0) return 1;
    return 0;
}
