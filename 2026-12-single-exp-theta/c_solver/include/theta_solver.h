#ifndef THETA_SOLVER_H
#define THETA_SOLVER_H

#define THETA_SOLVER_VERSION_MAJOR 1
#define THETA_SOLVER_VERSION_MINOR 0
#define THETA_SOLVER_VERSION_PATCH 0
#define THETA_SOLVER_VERSION_STRING "1.0.0"

/* Safe rank & precision bounds to prevent shift UB, stack overflow, and allocation wraparound */
#define THETA_MAX_RANK           28
#define THETA_MAX_ALL_CHARS_RANK 14
#define THETA_MAX_PREC_BITS      500000000L
#define THETA_MAX_THREADS        1024

#include <stdint.h>
#include <stddef.h>
#include <flint/flint.h>
#include <flint/fmpz.h>
#include <flint/fmpz_mat.h>
#include <flint/fmpq.h>
#include <flint/fmpq_mat.h>
#include <flint/arb.h>
#include <flint/arb_mat.h>
#include <flint/acb.h>
#include <flint/acb_mat.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Public Input / Options / Output Types
 * ============================================================================ */

typedef enum {
    THETA_MODE_ADAPTIVE_CERT = 0,  /* Alg A.4 with adaptive certified Arb precision */
    THETA_MODE_STRICT_DAG    = 1,  /* Alg A.4 with verbatim Step-0 DAG formulas */
    THETA_MODE_DIRECT_TIEFREE = 2, /* Thm 4.3(2) unperturbed single-node fast path */
    THETA_MODE_KRONECKER_DET = 3,  /* Thm 6.1(2) deterministic Kronecker Delta_Y (z=0) */
    THETA_MODE_STREAM_PC        = 5, /* O(1)-array Streaming Poisson-Cauchy zero-error LV Stage 1 */
    THETA_MODE_CIRCLE_FFT       = 6, /* Explicit Alg A.2 Circle-FFT full Alg A.4 Las Vegas */
    THETA_MODE_CIRCLE_FFT_DIRECT = 7, /* Explicit Alg A.2 Circle-FFT Direct Tie-Free (Thm 4.3(2)) */
    THETA_MODE_AUX_SHIFT        = 8  /* Alg A.5 (Thm 4.5): M=1 6-pt auxiliary shift z_t + W_unit */
} theta_mode_t;

typedef enum {
    VORONOI_AUTO = 0,
    VORONOI_ENUM = 1, /* Exact-leaf Schnorr-Euchner Cholesky enumeration */
    VORONOI_MV13 = 2  /* Exact Gram-matrix MV13 ComputeVoronoi (Phase 5) */
} theta_voronoi_backend_t;

typedef struct {
    slong s;           /* Rank s >= 1 */
    fmpq_mat_t X;      /* s x s symmetric rational real part of Omega */
    fmpq_mat_t Y;      /* s x s symmetric SPD rational imaginary part of Omega */
    int has_shift;     /* 0 if z = 0, 1 if z = u + i w is provided */
    fmpq *u;           /* length s (NULL if !has_shift) */
    fmpq *w;           /* length s (NULL if !has_shift) */
    slong B;           /* target absolute precision in bits (< 2^-B) */
} theta_input_t;

typedef struct {
    theta_mode_t mode;
    theta_voronoi_backend_t voronoi_backend;
    uint64_t seed;
    int num_threads;
    int max_trials;
    const char *checkpoint_dir; /* Optional Stage-2 atomic disk checkpoint directory (NULL = off) */
} theta_opts_t;

typedef struct {
    slong ldexp_calls;
    slong fwht_calls;
    slong max_delta_exp; /* Certified <= 0 across all ldexp terms */
} theta_doubling_stats_t;

void theta_input_init(theta_input_t *in, slong s, int has_shift, slong B);
void theta_input_clear(theta_input_t *in);
void theta_opts_default(theta_opts_t *opts);

/* ============================================================================
 * Phase 1: FLINT acb_theta Convention Bridge & Exact Direct-Sum Oracle
 * ============================================================================ */

/* Evaluate all 2^s raw theta_a(z, Omega) (characteristic a in {0,1}^s, b=0),
 * modified theta_tilde_a(z, Omega) = exp(-pi w^t Y^-1 w) theta_a(z, Omega),
 * and optionally normalized g_a(z, Omega) = exp(pi d_a(Y; t)) theta_tilde_a(z, Omega)
 * via FLINT's acb_theta_all.
 *
 * Characteristic indexing: bit i of a (0 <= i < s) is a_i in {0, 1}, matching
 * Paper 1: theta_a(z, Omega) = sum_{n in Z^s} exp(i pi (n + a/2)^t Omega (n + a/2)
 *                                                 + 2 pi i (n + a/2)^t z).
 * Returns 0 on success, nonzero on failure.
 */
int theta_flint_eval_modified(
    acb_ptr theta_tilde_out,   /* length 2^s, or NULL */
    acb_ptr raw_theta_out,     /* length 2^s, or NULL */
    const theta_input_t *in,
    slong prec);

/* Matched b = 0 FLINT baseline using acb_theta_sum (all_a=1, all_b=0, tilde=1).
 * Evaluates only the 2^s b=0 modified theta values (same output count as theta_solve).
 * Returns 0 iff every output is finite with Euclidean radius < 2^{-target_bits}
 * (when target_bits > 0).
 */
int theta_flint_eval_sum_b0(
    acb_ptr theta_tilde_out,   /* length 2^s */
    const theta_input_t *in,
    slong prec,
    slong target_bits);

/* Matched b = 0 FLINT quasilinear baseline using acb_theta_ql_exact (all=0, shifted_prec=1).
 * Automatically retries at doubled working precision on wide/non-finite intervals,
 * recording retry count, successful-call time (ms), and total time including retries (ms).
 * Returns 0 iff every output is finite with Euclidean radius < 2^{-target_bits}
 * (when target_bits > 0).
 */
int theta_flint_eval_ql_b0(
    acb_ptr theta_tilde_out,   /* length 2^s */
    const theta_input_t *in,
    slong init_prec,
    slong target_bits,
    int *retries_out,
    double *ok_call_ms_out,
    double *total_ms_out);

/* Matched b = 0 FLINT adapters returning BOTH modified theta_tilde_a AND normalized
 * g_a = exp(pi * d_a) * theta_tilde_a (for unshifted inputs using explicitly shared
 * exact coset distances d0_shared, or FLINT's own acb_theta_eld_distances if NULL).
 * Both the FLINT call and the g_a normalization are timed together, and precision is
 * escalated until BOTH theta_tilde_out AND g_out satisfy Euclidean radius < 2^{-target_bits}. */
int theta_flint_eval_sum_b0_matched(
    acb_ptr theta_tilde_out,   /* length 2^s */
    acb_ptr g_out,             /* length 2^s (required) */
    const theta_input_t *in,
    const fmpq *d0_shared,     /* length 2^s exact d_a(Y; 0), or NULL */
    slong init_prec,
    slong target_bits,
    int *retries_out,
    double *ok_call_ms_out,
    double *total_ms_out);

int theta_flint_eval_ql_b0_matched(
    acb_ptr theta_tilde_out,   /* length 2^s */
    acb_ptr g_out,             /* length 2^s (required) */
    const theta_input_t *in,
    const fmpq *d0_shared,     /* length 2^s exact d_a(Y; 0), or NULL */
    slong init_prec,
    slong target_bits,
    int *retries_out,
    double *ok_call_ms_out,
    double *total_ms_out);

/* Independent direct-ellipsoid summation oracle (small s) for verifying
 * FLINT convention alignment and doubling identities without circularity.
 * Evaluates normalized g_a(z, Omega) and/or modified theta_tilde_a(z, Omega)
 * using exact coset distances da (length 2^s, in fmpq) and a certified tail
 * radius padding R2_pad.
 */
int theta_direct_sum_eval(
    acb_ptr g_out,             /* length 2^s, or NULL */
    acb_ptr theta_tilde_out,   /* length 2^s, or NULL */
    const theta_input_t *in,
    const fmpq *da_z,          /* length 2^s, exact d_a(Y; t) where t = -Y^-1 w */
    double R2_pad,
    slong prec);

/* ============================================================================
 * Phase 2: Stage 0 Lattice Engine (Alg. A.1) & Perturbations (Inv. (i)-(ii))
 * ============================================================================ */

typedef struct {
    slong s;
    slong n_cosets;     /* 2^s */

    /* Exact LLL-reduced problem data */
    fmpz_mat_t U;       /* Unimodular GL_s(Z) basis change: Y_red = U^t Y U */
    fmpz_mat_t U_inv;   /* Exact integer inverse U^{-1} */
    fmpq_mat_t X_red;   /* U^t X U (reduced mod 2 on off-diagonals / diag) */
    fmpq_mat_t Y_red;   /* U^t Y U */
    uint64_t *red_to_orig; /* length 2^s: a_orig = U a_red mod 2 */
    uint64_t *orig_to_red; /* length 2^s: inverse permutation */

    /* Exact quasi-periodicity reduction (Alg A.1 Step 1) */
    int has_shift;
    fmpz *m_qp;         /* length s: round(-Y_red^-1 w_red) */
    fmpz *k_qp;         /* length s: round(u_red + X_red m_qp) */
    fmpq *u_prime;      /* length s: reduced u' in [-1/2, 1/2]^s */
    fmpq *w_prime;      /* length s: reduced w' = w_red + Y_red m_qp */
    fmpq *t_prime;      /* length s: reduced t' = -Y_red^-1 w' in [-1/2, 1/2]^s */
    fmpq_t phi_qp_exp;  /* exact rational m^t X_red m + 2 m^t u_red (phi_qp = exp(i pi * exp)) */

    /* Voronoi-relevant vectors VR(Y_red) (exact integer vectors in Z^s) */
    slong n_vr;
    fmpz_mat_t vr;      /* n_vr x s matrix, each row is a vector in VR(Y_red) */

    /* Unshifted coset minimizers in Y_red: v0_0[a] = 2 * v_*(a; 0) in 2 Z^s + a */
    fmpz_mat_t v0_0_doubled; /* 2^s x s integer matrix */
    fmpq *d0;                /* length 2^s: exact d_a(Y_red; 0) */
    fmpq_t lam1_sq;          /* exact lam_1^2(Y_red) = min_{a!=0} 4 d_a(Y_red; 0) */

    /* Shifted coset minimizers in Y_red: v0_z_doubled[a] = 2 * v_*(a; t') in 2 Z^s + a */
    fmpz_mat_t v0_z_doubled; /* 2^s x s integer matrix */
    fmpq *dz;                /* length 2^s: exact d_a(Y_red; t') */

    /* Exact successive minima & Unit-Capped W_unit (Thm 3.1, Alg A.1 Steps 3-4) */
    fmpz_mat_t sm_vecs;  /* s x s rows v_1, ..., v_s in VR(Y_red) */
    fmpq *lam_sq;        /* length s: exact lam_1^2 <= ... <= lam_s^2 */
    arb_t mu_sq;         /* min(sqrt(3)/2, lam_1^2) */
    slong p_W;           /* dyadic bit-length of L_W_hat */
    fmpq_mat_t L_W_hat;  /* exact dyadic L_W_hat in 2^{-p_W} Z^{s x s} */
    fmpq_mat_t W_unit_hat; /* exact rational L_W_hat^t L_W_hat */
    int w_unit_certified;  /* 1 iff (1-2*eps_W)^2 W_unit <= W_unit_hat <= W_unit <= Y_red certified */
} theta_stage0_t;

/* Per-node Voronoi & coset minimizer result (Alg A.4 Step 4(b)) */
typedef struct {
    slong s;
    slong n_cosets;
    slong n_vr;
    fmpz_mat_t vr;           /* n_vr x s integer vectors in VR(Y_k) */
    fmpz_mat_t v0_0_doubled; /* 2^s x s: 2 * v_*(a; 0) */
    fmpq *d0;                /* length 2^s: exact d_a(Y_k; 0) */
    fmpz_mat_t v0_z_doubled; /* 2^s x s: 2 * v_*(a; t_k) */
    fmpq *dz;                /* length 2^s: exact d_a(Y_k; t_k) */
    fmpq_t gap_0;            /* exact VR-certified Delta_min(Y_k; 0) */
    fmpq_t gap_z;            /* exact VR-certified Delta_min(Y_k; t_k) */
    fmpq *gap_0_per_coset;   /* length 2^s: exact VR-certified gap per coset a (unshifted) */
    fmpq *gap_z_per_coset;   /* length 2^s: exact VR-certified gap per coset a (shifted) */
    fmpq_t d_max_0;          /* max_a d_a(Y_k; 0) */
    fmpq_t d_max_z;          /* max_a d_a(Y_k; t_k) */
    slong vr_gap_evals;      /* number of VR scan evaluations (< 2 * 2^{2s}) */
} theta_node_voronoi_t;

void theta_stage0_init(theta_stage0_t *st, slong s);
void theta_stage0_clear(theta_stage0_t *st);

/* Execute Algorithm A.1 on input `in` with dyadic precision `p_W` (if p_W <= 0, auto-chosen). */
int theta_stage0_prepare(theta_stage0_t *st, const theta_input_t *in, slong p_W);

void theta_node_voronoi_init(theta_node_voronoi_t *nv, slong s);
void theta_node_voronoi_clear(theta_node_voronoi_t *nv);

/* Compute exact VR(Y_k), unshifted & shifted coset minimizers, and VR-certified
 * second-shortest gaps Delta_min(Y_k; 0) and Delta_min(Y_k; t_k) (Thm 4.2).
 * If t_k == NULL, only unshifted minimizers/gaps are computed (dz = d0, gap_z = gap_0).
 */
int theta_node_voronoi_compute(
    theta_node_voronoi_t *nv,
    const fmpq_mat_t Y_k,
    const fmpq *t_k);

/* Same as theta_node_voronoi_compute with explicit Stage-0 backend selection
 * (VORONOI_AUTO, VORONOI_ENUM = Schnorr-Euchner, VORONOI_MV13 = exact MV13 ComputeVoronoi). */
int theta_node_voronoi_compute_ex(
    theta_node_voronoi_t *nv,
    const fmpq_mat_t Y_k,
    const fmpq *t_k,
    theta_voronoi_backend_t backend);

/* Reuse Stage-0's already-computed VR(Y_red) and coset minimizers directly, running only
 * the exact VR gap scan (avoids duplicating Voronoi enumeration on the direct path). */
int theta_node_voronoi_from_stage0(
    theta_node_voronoi_t *nv,
    const theta_stage0_t *st);

/* Exact Gram-matrix Micciancio-Voulgaris (MV13) ComputeVoronoi + CVPP backend. */
int theta_mv13_solve_voronoi_and_mins(
    fmpz_mat_t vr_out,          /* (2 * (2^s - 1)) x s */
    slong *n_vr_out,
    fmpz_mat_t v0_0_doubled,    /* 2^s x s */
    fmpq *d0_out,               /* length 2^s */
    fmpz_mat_t v0_z_doubled,    /* 2^s x s, or NULL */
    fmpq *dz_out,               /* length 2^s, or NULL */
    const fmpq_mat_t Y_k,
    const fmpq *t_k);

/* Verify Algorithm A.1 / Thm 4.2(2) Kannan rank-(s+1) zero-slice bijection on (Y, t):
 * builds exact Kannan Gram matrix G_tilde and verifies m=0 slice of VR(G_tilde) == VR(Y)
 * and even/odd slice coset minimizers match direct shifted/unshifted minimizers.
 */
int theta_verify_kannan_bijection(const fmpq_mat_t Y, const fmpq *t);

/* Independent exact Stage-0 / node Voronoi certificate check:
 * verifies Y_k is symmetric & SPD, nv->vr generates Z^s via exact integer HNF,
 * independently reconstructs VR(Y_k) via exact Gram-matrix MV13 ComputeVoronoi
 * for s <= 8 and verifies VR(Y_k) subseteq nv->vr (returning -4 for s > 8 where
 * independent completeness reconstruction is not run), verifies every coset
 * minimizer v0_0/v0_z has exact parity, exact rational quadratic value d0/dz,
 * satisfies Voronoi minimality against nv->vr, and matches exact gaps.
 * Returns 0 iff every check passes.
 */
int theta_verify_node_voronoi_cert(
    const theta_node_voronoi_t *nv,
    const fmpq_mat_t Y_k,
    const fmpq *t_k);

/* Conditional candidate-set Voronoi certificate check (precondition: caller
 * guarantees VR(Y_k) subseteq nv->vr). Verifies Y_k SPD, exact HNF Z-spanning
 * of nv->vr, parity, quadratic values, Voronoi minimality, and exact gaps
 * relative to nv->vr without independently reconstructing VR(Y_k).
 */
int theta_verify_node_voronoi_cert_given_vr(
    const theta_node_voronoi_t *nv,
    const fmpq_mat_t Y_k,
    const fmpq *t_k);

/* Deterministic ChaCha20 CSPRNG for reproducible dyadic GOE/Gaussian draws */
typedef struct {
    uint32_t state[16];
    uint32_t buf[16];
    int buf_pos;
} theta_rng_t;

void theta_rng_seed(theta_rng_t *rng, uint64_t seed);
uint32_t theta_rng_u32(theta_rng_t *rng);
uint64_t theta_rng_u64(theta_rng_t *rng);
double theta_rng_uniform01(theta_rng_t *rng);
double theta_rng_gauss(theta_rng_t *rng);

/* Exact dyadic perturbation bundle (Alg A.4 Step 2 & Invariant (i)) */
typedef struct {
    slong s;
    slong B_draw;
    int has_shift;
    fmpq_mat_t A_X;
    fmpq_mat_t A_Y;
    fmpq *a_u;       /* length s (NULL if !has_shift) */
    fmpq *a_w;       /* length s (NULL if !has_shift) */
    fmpq_mat_t Delta_X;
    fmpq_mat_t Delta_Y;
    fmpq *Delta_u;   /* length s (NULL if !has_shift) */
    fmpq *Delta_w;   /* length s (NULL if !has_shift) */
    int inv1_certified; /* 1 iff SPD norm certificates pass Invariant (i) */
} theta_perturb_t;

void theta_perturb_init(theta_perturb_t *pt, slong s, int has_shift);
void theta_perturb_clear(theta_perturb_t *pt);

/* Draw dyadic (A_X, A_Y, a_u, a_w) at B_draw bits, compute Delta_X/Y/u/w via L_W_hat,
 * and certify Invariant (i) rigorously in arb_t via SPD Cholesky on (R*I +- A).
 * Returns 0 if Invariant (i) passes, 1 if rejected (caller should resample).
 */
int theta_perturb_draw_and_certify(
    theta_perturb_t *pt,
    const theta_stage0_t *st,
    theta_rng_t *rng,
    slong B_draw);

/* Form exact rational node (X_k, Y_k, u_k, w_k, t_k) at dyadic node zeta_k. */
int theta_perturb_build_node(
    fmpq_mat_t X_k,
    fmpq_mat_t Y_k,
    fmpq *u_k,      /* length s, or NULL if !has_shift */
    fmpq *w_k,      /* length s, or NULL if !has_shift */
    fmpq *t_k,      /* length s, or NULL if !has_shift */
    const theta_stage0_t *st,
    const theta_perturb_t *pt,
    const fmpq_t zeta_k);

/* ============================================================================
 * Phase 3: Core Doubling Engine (Zero-exp ldexp + Certified Low-Scale FWHT)
 * ============================================================================ */

/* Check Theorem 4.1(4) FWHT switch eligibility and compute P_fwht:
 *   P_fwht = P_j + ceil((pi/ln 2) * tau_re * d_max) + s + 16
 * Returns 1 iff both speed condition s*M(P_fwht) < 2^s*M(P_j) and
 * space cap P_fwht <= 2*(P_j + s^2 + L + B) hold (with enforce_space_cap).
 */
int theta_doubling_should_use_fwht(
    slong *P_fwht_out,
    slong s,
    slong P_j,
    const arb_t tau_re,
    const fmpq_t d_max,
    slong L_bits,
    slong B_bits,
    int enforce_space_cap);

/* Factored zero-exp ldexp doubling (Thm 4.1(3)) on a batch of N_pts complex scales
 * tau_c[0..N_pts-1] (at level j -> j-1, tau_c = 2^{j+1} * tau(h_q) so exponent is
 * -pi * tau_c[q] * (d_{a^c} + d_c - d_a)):
 *
 * Layout of g0_in, gz_in, G_out: coset-major [a * N_pts + q] (length 2^s * N_pts).
 * - If gz_in == NULL (unshifted mode):
 *     G_out[a, q] = sum_c exp(-pi * tau_c[q] * (d0[a^c] + d0[c] - d0[a]))
 *                         * g0_in[a^c, q] * g0_in[c, q]
 *   (exploiting c <-> a^c symmetry for 2x fewer complex multiplications).
 * - If gz_in != NULL (shifted mode):
 *     G_out[a, q] = sum_c exp(-pi * tau_c[q] * (dz[a^c] + d0[c] - dz[a]))
 *                         * gz_in[a^c, q] * g0_in[c, q].
 *
 * Verifies exact non-negativity of gaps (d[a^c] + d0[c] - d[a] >= 0) and tracks
 * max_delta_exp <= 0 in stats (if non-NULL).
 */
int theta_doubling_ldexp_batch(
    acb_ptr G_out,
    acb_srcptr g0_in,
    acb_srcptr gz_in,        /* NULL for unshifted G^{(0)} = g^{(0)} * g^{(0)} */
    const fmpq *d0,          /* length 2^s */
    const fmpq *dz,          /* length 2^s (NULL if gz_in == NULL) */
    acb_srcptr tau_c,        /* length N_pts: effective scale 2^{j+1} * tau(h_q) */
    slong s,
    slong N_pts,
    slong prec,
    theta_doubling_stats_t *stats);

/* Certified low-scale exact FWHT doubling (Thm 4.1(4)) on a batch of N_pts complex scales
 * tau_c[0..N_pts-1] at elevated working precision P_fwht.
 * Same layout and semantics as theta_doubling_ldexp_batch.
 */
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
    theta_doubling_stats_t *stats);

/* Metrics reported by sub-2^{2s} doubling engines (3-band 2D-bucketed FWHT & tropical-slack sparse). */
typedef struct {
    slong L_buckets;         /* Bucket span for 3-band 2D-FWHT */
    slong L_pop;             /* Populated buckets for 3-band 2D-FWHT */
    slong P_work;            /* Working bit-precision used */
    int64_t total_pairs;     /* 2^{2s} * N_pts */
    int64_t visited_pairs;   /* Pairs checked after sorted half-cutoff */
    int64_t surviving_pairs; /* Pairs with Delta(a, c) <= eps_cut */
} theta_sub2s_metrics_t;

/* Certified 3-Band 2D-Bucketed Exact FWHT Doubling (O~(L * s * 2^s)):
 * Quantizes exact coset distances into width-W buckets (W = (P_pad * ln 2)/(pi * tau_re)),
 * runs XOR-FWHT per populated bucket (plus 1D-FFT along the bucket axis when L > 24),
 * combines the exact 3 diagonal bands K in {k_a - 1, k_a, k_a + 1}, and encloses all
 * omitted K >= k_a + 2 pairs in a rigorous outward-rounded Arb mag_t tail ball.
 * Returns 0 on success, -4 if bucket span exceeds cap (caller should use sparse/ldexp).
 */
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
    theta_sub2s_metrics_t *metrics);

/* Certified Sorted-d_a Tropical-Slack Sparse Doubling (O(2^s) RAM, zero ball amplification):
 * Sorts cosets by exact d0[c], uses binary-searched half-cutoff k_half(a) + outward-rounded
 * slack filter to skip dead pairs Delta(a, c) > eps_cut in sub-2^{2s} time, enclosing every
 * skipped pair in a rigorous outward-rounded Arb mag_t tail ball.
 */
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
    theta_sub2s_metrics_t *metrics);

/* Automatic dispatcher: selects certified single-band FWHT, 3-band 2D-bucketed FWHT,
 * sorted-d_a tropical-slack sparse doubling (s >= 5), or factored zero-exp ldexp doubling.
 */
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
    theta_doubling_stats_t *stats);

/* Convenience scalar wrappers (N_pts = 1, e.g. Stage 2). */
/* Certified Parallelogram-Gap O(2^s) Doubling Collapse:
 * By the exact parallelogram law, for every a and every c not in {0, a} (unshifted)
 * or c != 0 (shifted), d[a^c] + d0[c] - d[a] >= gap / 2.
 * Whenever (pi/2) * Re(tau_c[q]) * gap >= (prec + s + 20) * ln(2) is certified in Arb
 * for all q, every non-trivial pair is provably <= 2^{-(prec+s+20)}, collapsing the
 * entire O(4^s) doubling step to O(2^s) arithmetic + O(1) Cauchy-Schwarz mag_t tail ball.
 * Returns 0 if certified and applied, -4 if threshold not met (caller falls back).
 */
int theta_doubling_gap_collapse_batch(
    acb_ptr G_out,
    acb_srcptr g0_in,
    acb_srcptr gz_in,
    const fmpq_t gap,
    acb_srcptr tau_c,
    slong s,
    slong N_pts,
    slong prec,
    theta_doubling_stats_t *stats);

int theta_doubling_tropical_sparse_batch_gap(
    acb_ptr G_out,
    acb_srcptr g0_in,
    acb_srcptr gz_in,
    const fmpq *d0,
    const fmpq *dz,
    const fmpq *gap_per_coset, /* length 2^s certified gap_0(a) or gap_z(a), or NULL */
    acb_srcptr tau_c,
    slong s,
    slong N_pts,
    slong prec,
    theta_doubling_stats_t *stats,
    theta_sub2s_metrics_t *metrics);

int theta_doubling_step_batch_gap(
    acb_ptr G_out,
    acb_srcptr g0_in,
    acb_srcptr gz_in,
    const fmpq *d0,
    const fmpq *dz,
    const fmpq_t d_max,
    const fmpq_t gap,          /* exact certified global gap_0 or gap_z, or NULL */
    const fmpq *gap_per_coset, /* length 2^s per-coset gap_0(a) or gap_z(a), or NULL */
    acb_srcptr tau_c,
    slong s,
    slong N_pts,
    slong prec,
    slong L_bits,
    slong B_bits,
    int allow_fwht,
    theta_doubling_stats_t *stats);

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
    theta_doubling_stats_t *stats);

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
    theta_doubling_stats_t *stats);

/* ============================================================================
 * Phase 4: Step-0 Parameters, Stage 1 Circle-FFT, Stage 2, & Full Alg. A.4
 * ============================================================================ */

typedef struct {
    slong s;
    slong B;
    slong M;             /* Even Chebyshev node count >= 2 */
    slong g_lam;         /* Lebesgue guard ceil(log2((2/pi) ln M + 2)) */
    slong B_draw;        /* Dyadic bit-length of nodes & perturbations */
    slong P_hi;          /* Stage-2 & barycentric interpolation working precision */
    double log2_E_bern;  /* log2(E_bern_max) on Bernstein ellipse E_{rho_E} */
    arb_t cheb_err_ub;   /* Certified Chebyshev truncation error <= 2^{-B-2} */
    arb_t delta_floor;   /* Certified gap floor Delta_floor */
    fmpq *zeta_nodes;    /* Length M: exact B_draw-bit dyadic Chebyshev nodes in [-1/4, 1/4] */
    arb_ptr bary_w0;     /* Length M: normalized barycentric weights at zeta=0 (sum = 1) */
} theta_params_t;

typedef struct {
    int inv3_certified;
    slong K_steps;
    slong J_seed;
    slong J_init;
    slong P_sign;
    slong d_ord;
    slong N_fft;
    slong arc_evals;        /* Total scalar evaluations (Alg A.3) or 0 (Alg A.2) */
    size_t stage1_buf_bytes;/* Peak Stage-1 circle/scalar working buffer bytes per node */
    double max_bh_ratio;
    double max_step_ratio;
} theta_stage1_cert_t;

typedef struct {
    int mode_used;
    int trials;
    slong M_nodes;
    slong max_J_seed;
    slong max_J_hi;
    slong P_sign_used;
    slong P_hi_used;
    slong stage1_arc_evals;
    size_t stage1_buf_bytes;
    double min_gap_0;
    double min_gap_z;
    double max_bh_ratio;
    double max_out_rad_g;
    double max_out_rad_tilde;
    double max_out_log2_rad_g;     /* Exact log2(max_rad(g)), never clamped at IEEE-754 double min */
    double max_out_log2_rad_tilde; /* Exact log2(max_rad(tilde)), never clamped at IEEE-754 double min */
    double time_stage0_ms;
    double time_stage1_ms;
    double time_stage2_ms;
    double time_total_ms;
    theta_doubling_stats_t dbl_stats;
} theta_diag_t;

typedef struct {
    slong s;
    slong n_cosets;
    acb_ptr g;             /* length 2^s: certified normalized g_a(z, Omega) */
    acb_ptr theta_tilde;   /* length 2^s: certified modified theta_tilde_a(z, Omega) */
    arb_ptr raw_log_scale; /* length 2^s: pi*(w^t Y^-1 w - d_a(Y; t)) */
    theta_diag_t diag;
} theta_output_t;

void theta_output_init(theta_output_t *out, slong s);
void theta_output_clear(theta_output_t *out);

void theta_params_init(theta_params_t *pm);
void theta_params_clear(theta_params_t *pm);

/* Compute certified pure-Arb upper bound on the universal mod-2r shell packing
 * majorant E(s, c) = sum_{r>=1} (2*r)^s * exp(-pi * c * (r - 1)^2) (Thm 2.2 / App B.4)
 * using an Arb-certified adaptive geometric tail (zero IEEE-754 double trust).
 * Fails closed to +inf if scale_lam1_sq is not strictly positive. */
void theta_shell_E_ub_arb(
    arb_t E_ub_out,
    slong s,
    const arb_t scale_lam1_sq,
    slong prec);

/* Compute universal mod-2r shell envelope log2(E(s, scale_lam1_sq)) (Thm 2.2 / App B.4).
 * Thin outward-rounded wrapper around pure-Arb theta_shell_E_ub_arb. */
double theta_shell_log2_E(slong s, double scale_lam1_sq);

/* Build Step-0 Chebyshev schedule, exact dyadic nodes zeta_k, and P_hi-bit
 * normalized barycentric weights at zeta = 0 via product-tree + arb_poly_evaluate_vec_fast. */
int theta_params_build(
    theta_params_t *pm,
    slong s,
    slong B,
    const arb_t mu_sq,
    slong B_draw,
    slong P_hi);

/* Compute pure-Arb certified top-scale tail error bound (Thm 2.2) at level J with gap Delta_min
 * and lam_1^2 on strict positive lower bound tau_scale_lb, summing outer shells r >= 2 until
 * the monotone shell ratio ((r+1)/r)^s * exp(-pi*2^J*tau_lb*lam_1^2*(2r-1)) < 1/2 is certified
 * in Arb and adding the exact geometric remainder (zero hardcoded shell cutoff or double trust). */
void theta_top_tail_bound_arb(
    arb_t err_out,
    slong s,
    slong J,
    const arb_t tau_scale_lb,
    const fmpq_t delta_min,
    const fmpq_t lam1_sq,
    slong prec);

/* Compute certified top-scale tail error bound (Thm 2.2) at level J with gap Delta_min
 * and lam_1^2 on scale factor tau_scale >= 1 (thin wrapper over theta_top_tail_bound_arb). */
void theta_top_tail_bound(
    arb_t err_out,
    slong s,
    slong J,
    double tau_scale,
    const fmpq_t delta_min,
    const fmpq_t lam1_sq,
    slong prec);

/* Stage 1 (Alg. A.2): W=16 Gibbs inward Circle-Cauchy-FFT with deterministic
 * middle-third radius & ray scan and certified Blaschke-Harnack Invariant (iii).
 * Outputs hints_0[j * 2^s + a] (and hints_z[j * 2^s + a] if has_shift) for 0 <= j <= J_seed.
 * Returns 0 iff Invariant (iii) passes on every (m, j, a).
 */
int theta_stage1_circle_sign_lock(
    acb_ptr hints_0_out,        /* length (J_seed + 1) * 2^s */
    acb_ptr hints_z_out,        /* length (J_seed + 1) * 2^s, or NULL if !has_shift */
    const fmpq_mat_t X_k,
    const fmpq_mat_t Y_k,
    const fmpq *u_k,            /* NULL if !has_shift */
    const theta_node_voronoi_t *nv,
    slong J_seed,
    slong J_init,
    slong P_sign,
    slong d_ord,
    slong N_fft,
    slong L_bits,
    slong B_bits,
    theta_stage1_cert_t *cert,
    theta_doubling_stats_t *stats);

/* Stage 1 streaming discrete Poisson-Cauchy sign locking.
 * Stream N samples into per-level RMS and optional first-mode accumulators.
 * Certify all reused roots on the sampling disk, including those certified
 * by leading terms. Only level zero may use the smaller target disk.
 * The accumulators use O(2^s (J_seed + 1)) entries independent of N.
 */
int theta_stage1_stream_pc_sign_lock(
    acb_ptr hints_0_out,        /* length (J_seed + 1) * 2^s */
    acb_ptr hints_z_out,        /* length (J_seed + 1) * 2^s, or NULL if !has_shift */
    const fmpq_mat_t X_k,
    const fmpq_mat_t Y_k,
    const fmpq *u_k,            /* NULL if !has_shift */
    const theta_node_voronoi_t *nv,
    slong J_seed,
    slong J_init,
    slong P_pc,
    slong L_bits,
    slong B_bits,
    uint64_t detour_seed,
    theta_stage1_cert_t *cert,
    theta_doubling_stats_t *stats);

/* Stage 2 (Alg. A.4 Step 4(d)): single scalar pass (K=1, d=1) at P_hi bits from J_hi down to 0,
 * locking square roots onto Stage-1 hints (and leading terms for j > J_seed) and certifying
 * Invariant (iv). Returns 0 on success, nonzero if any half-plane lock or modulus fails.
 */
int theta_stage2_scalar_pass(
    acb_ptr g0_out,             /* length 2^s */
    acb_ptr gz_out,             /* length 2^s, or NULL if !has_shift */
    const fmpq_mat_t X_k,
    const fmpq_mat_t Y_k,
    const fmpq *u_k,            /* NULL if !has_shift */
    const theta_node_voronoi_t *nv,
    acb_srcptr hints_0,         /* length (J_seed + 1) * 2^s */
    acb_srcptr hints_z,         /* length (J_seed + 1) * 2^s, or NULL */
    slong J_seed,
    slong J_hi,
    slong P_hi,
    slong L_bits,
    slong B_bits,
    theta_doubling_stats_t *stats);

/* Centered node-to-H^{cent} conversion factor c_{k,a}^{cent} (Alg A.4 Step 5). */
void theta_stage2_centered_factor(
    acb_ptr c_cent_out,         /* length 2^s */
    const theta_stage0_t *st,
    const theta_perturb_t *pt,
    const fmpq_t zeta_k,
    const fmpq_mat_t Y_k,
    const fmpq *t_k,            /* NULL if !has_shift */
    const theta_node_voronoi_t *nv,
    slong P_hi);

/* Finalize reduced-coordinate interpolated g_a^{red}(z', Omega_red) -> original cosets
 * (g_a, theta_tilde_a, raw_log_scale) with quasi-periodicity phase & coset unpermutation. */
int theta_stage2_finalize_output(
    theta_output_t *out,
    acb_srcptr g_red_zprime,    /* length 2^s */
    const theta_stage0_t *st,
    const theta_input_t *in,
    const arb_t cheb_err_ub,
    slong P_hi,
    slong B_target);

/* Top-level Algorithm A.4 solver (Las Vegas zero-error certified + direct fast path).
 * Returns 0 on certified success (all invariants passed and output radius < 2^-B).
 */
int theta_solve(
    theta_output_t *out,
    const theta_input_t *in,
    const theta_opts_t *opts);

/* Algorithm A.5 (Theorem 4.5): M = 1 Quasi-Linear-B Six-Point Auxiliary-Shift Solver.
 * Evaluates all 2^s cosets (theta_tilde_a, g_a) in expected O~(2^{2s} poly(L) M(B) log B)
 * zero-error Las Vegas time and O~(2^s poly(L, B)) space with ZERO Chebyshev interpolation
 * and ZERO Omega-perturbation (never taking square roots at z = 0; handles 2^s exact ties,
 * Omega_m cascading zeros, odd-characteristic zeros, and arbitrary K_Y / lam_1).
 * Returns 0 on certified success (all output balls certified < 2^-B).
 */
int theta_solve_aux_shift(
    theta_output_t *out,
    const theta_input_t *in,
    const theta_opts_t *opts);

/* Lossless atomic binary/hex ball-vector serialization (via FLINT arb_dump_file /
 * arb_load_file) for separate-process FLINT verification and result persistence.
 * Returns 0 on success, nonzero on I/O or format/metadata mismatch. */
int theta_acb_vec_dump_file(
    const char *path,
    acb_srcptr vec,
    slong len,
    slong s,
    slong B);

int theta_acb_vec_load_file(
    acb_ptr vec,
    slong len,
    slong expected_s,
    slong expected_B,
    const char *path);

/* ============================================================================
 * All-4^s Characteristics Mode (O~(4^s) via Level-0 FWHT Duplication)
 * ============================================================================ */

typedef struct {
    slong s;
    slong n_cosets;          /* 2^s */
    slong n_all;             /* 4^s */
    acb_ptr g_all;           /* length 4^s: [a * 2^s + b], LSB-first */
    acb_ptr theta_tilde_all; /* length 4^s: [a * 2^s + b], LSB-first */
    theta_diag_t diag;
} theta_all_output_t;

void theta_all_output_init(theta_all_output_t *out, slong s);
void theta_all_output_clear(theta_all_output_t *out);

/* Evaluate ALL 4^s characteristics via FLINT acb_theta_all in LSB-first [a * 2^s + b] order. */
int theta_flint_eval_all_chars(
    acb_ptr theta_tilde_all_out, /* length 4^s, or NULL */
    acb_ptr raw_theta_all_out,   /* length 4^s, or NULL */
    const theta_input_t *in,
    slong prec);

/* Certified O~(4^s) all-characteristics solver returning all 4^s balls theta[a, b](z, Omega)
 * to certified Euclidean radius < 2^{-B} (1-to-1 parity with FLINT acb_theta_all). */
int theta_solve_all_chars(
    theta_all_output_t *out,
    const theta_input_t *in,
    const theta_opts_t *opts);

/* Algorithm A.5 (M = 1) + Level-0 FWHT All-4^s Characteristics Solver:
 * evaluates all 4^s characteristics in expected O~(4^s poly(L) M(B) log B) zero-error
 * Las Vegas time with M = 1 (zero Chebyshev interpolation, zero square roots at z). */
int theta_solve_aux_shift_all_chars(
    theta_all_output_t *out,
    const theta_input_t *in,
    const theta_opts_t *opts);

/* ============================================================================
 * Tier 2: Proof-Carrying Certificate Trace & Independent Verification Export
 * ============================================================================ */

typedef struct {
    fmpq_t t_cur_re;
    fmpq_t t_cur_im;
    fmpq_t t_nxt_re;
    fmpq_t t_nxt_im;
    fmpq_t rho;
    fmpq_t delta;
    slong N_use;
    slong j_top;
    slong J_act_top;
    double max_ratio;
} theta_cert_step_t;

typedef struct {
    slong J_seed;
    slong J_init;
    slong P_pc;
    fmpq_t tau_start_re;
    fmpq_t tau_start_im;
    fmpq_t tau_end_re;
    fmpq_t tau_end_im;
    slong n_steps;
    slong cap_steps;
    theta_cert_step_t *steps;
} theta_cert_s1_trace_t;

void theta_cert_s1_trace_init(theta_cert_s1_trace_t *tr);
void theta_cert_s1_trace_reset(theta_cert_s1_trace_t *tr);
void theta_cert_s1_trace_clear(theta_cert_s1_trace_t *tr);

/* Captured witnesses for Tier 2 / Tier 3A Algorithm A.5 (M = 1) certification. */
typedef struct {
    slong s;
    slong n_cosets;
    int is_unshifted_z;
    int n_active;
    int active_ms[4];
    theta_stage0_t st;
    fmpq *t_slot[4];
    fmpq *u_slot[4];
    theta_node_voronoi_t nv_slot[4];
    theta_cert_s1_trace_t trace;
    acb_ptr hints_s1[4];
    slong J_seed;
    slong J_hi;
    slong P_hi;
} theta_aux_shift_cert_t;

void theta_aux_shift_cert_init(theta_aux_shift_cert_t *ac, slong s);
void theta_aux_shift_cert_clear(theta_aux_shift_cert_t *ac);

/* Run Algorithm A.5 (M = 1) and optionally capture full Stage 0/1/2 witnesses for cert export. */
int theta_solve_aux_shift_capture(
    theta_output_t *out,
    theta_aux_shift_cert_t *cert_cap,
    const theta_input_t *in,
    const theta_opts_t *opts);

/* Stage-1 Streaming Poisson-Cauchy with optional exact rational disk-chain trace capture. */
int theta_stage1_stream_pc_sign_lock_trace(
    acb_ptr hints_0_out,
    acb_ptr hints_z_out,
    const fmpq_mat_t X_k,
    const fmpq_mat_t Y_k,
    const fmpq *u_k,
    const theta_node_voronoi_t *nv,
    slong J_seed,
    slong J_init,
    slong P_pc,
    slong L_bits,
    slong B_bits,
    uint64_t detour_seed,
    theta_stage1_cert_t *cert,
    theta_cert_s1_trace_t *trace_out,
    theta_doubling_stats_t *stats);

/* Solve and emit a complete, self-contained proof-carrying JSON certificate
 * (exact Stage-0 algebra & Voronoi minimality, exact rational Stage-1 Streaming
 * Poisson-Cauchy disk chain, Stage-2 locked hints & Chebyshev schedule, and
 * certified output balls) independently verifiable by verify_cert.py.
 * Returns 0 on certified success and sets *cert_json_out (free with theta_ffi_free_str).
 */
int theta_solve_emit_cert_json(
    theta_output_t *out,
    char **cert_json_out,
    const theta_input_t *in,
    const theta_opts_t *opts);

/* ============================================================================
 * Header-Free C FFI (for Python ctypes / Rust / Julia / external callers)
 * ============================================================================ */

const char *theta_solver_version(void);

/* Evaluate rank-s complex Riemann theta from exact ASCII rational strings ("p/q" or "n"):
 *   X_flat, Y_flat : length s*s row-major arrays of exact rational strings
 *   u_vec, w_vec   : length s arrays of exact rational strings, or NULL for unshifted z = 0
 *   B              : target absolute precision in bits (< 2^-B)
 *   all_chars      : 0 for 2^s cosets (a, 0); 1 for all 4^s characteristics (a, b)
 *   mode           : theta_mode_t enum value (0 = default zero-error Stream-PC LV,
 *                    2 = direct tie-free, 5 = Stream-PC LV, 6 = Alg A.2 circle-FFT, 8 = Alg A.5 aux-shift)
 *   num_threads    : OpenMP thread count (0 = auto)
 *   seed           : deterministic RNG seed (0 = default)
 *   digits         : decimal digits for Arb interval strings (0 = ceil(B * log10(2)) + 4)
 * Returns a heap-allocated JSON string (caller must free via theta_ffi_free_str),
 * or NULL on allocation failure. */
char *theta_ffi_eval_json(
    slong s,
    const char *const *X_flat,
    const char *const *Y_flat,
    const char *const *u_vec,
    const char *const *w_vec,
    slong B,
    int all_chars,
    int mode,
    int num_threads,
    uint64_t seed,
    slong digits);

void theta_ffi_free_str(char *ptr);

#ifdef __cplusplus
}
#endif

#endif /* THETA_SOLVER_H */
