#ifndef STAGE1_FAST_BALL_H
#define STAGE1_FAST_BALL_H

#include "theta_solver.h"

/* ============================================================================
 * Certified IEEE-754 AVX-512 Euclidean Double-Ball Engine for Stage 1
 *
 * Strictly rigorous Euclidean midpoint-radius complex ball arithmetic in
 * IEEE-754 double (8-coset cache-line XOR-shuffle SIMD on AVX-512F, portable
 * C11 fallback):
 *   - Every complex ball (re, im, rad) certifies |z - (re + i*im)|_2 <= rad.
 *   - Zero sqrt(2) per-level inflation (stays in Euclidean balls from j_top..0).
 *   - Exact Maclaurin positivity complex sqrt ball bound:
 *       |sqrt(G + d) - sqrt(G)|_2 <= r_G / (sqrt(|G|) + sqrt(|G| - r_G)).
 *   - Exact Dekker high-low split of pi & ln(2) for cancellation-free l=0 exp().
 *   - Any edge case (prec > 64, non-finite, |tau*d| > 1e5, de > 0, or uncertified
 *     lock/ball) returns 0 to trigger immediate exact Arb fallback.
 * ============================================================================ */

/* Per-thread SoA scratch for double-ball doubling AND full-point Euclidean passes. */
typedef struct {
    slong n_cap;
    slong J_cap;
    int is_shifted;
    int valid;
    int full_valid;

    /* Per-level pre-squared exponential tables in SoA Euclidean balls (J_cap * n_cap) */
    slong  *e0_lvl;
    double *m0_re_lvl, *m0_im_lvl, *m0_rad_lvl;
    double *im0_re_lvl, *im0_im_lvl, *im0_rad_lvl;
    slong  *ez_lvl;
    double *mz_re_lvl, *mz_im_lvl, *mz_rad_lvl;
    double *imz_re_lvl, *imz_im_lvl, *imz_rad_lvl;

    /* Level scratch (length n_cap) */
    double *cur0_re, *cur0_im, *cur0_rad;
    double *curz_re, *curz_im, *curz_rad;
    double *G0_re,   *G0_im,   *G0_rad;
    double *Gz_re,   *Gz_im,   *Gz_rad;

    /* Doubling scratch (length n_cap) */
    double *u0_re, *u0_im, *u0_abs, *u0_rad;
    double *uz_re, *uz_im, *uz_abs, *uz_rad;
    double *fw_re0, *fw_im0, *fw_rez, *fw_imz;
    double *suf_sq_g0;  /* suffix sum of |g0[ord0[i]]|^2 (unshifted) or |g0| (shifted) */
    double *D_inc_0;    /* J_cap * n_cap atomic commit buffer for D_sum_0 */
    double *D_inc_z;    /* J_cap * n_cap atomic commit buffer for D_sum_z */
    double *D_dr_0, *D_di_0, *D_drad_0; /* J_cap * n_cap atomic commit buffers for k=1 F1 */
    double *D_dr_z, *D_di_z, *D_drad_z;
    /* Reusable XOR-bucket scratch for L1/L2 cache-blocked doubling (s >= 13) */
    slong  *bkt_c;
    slong  *bkt_i;
    slong  *bkt_off;
    slong  *bkt_cur;
    const slong *bkt_ord0_ptr;
    slong  bkt_n_cached;
    uint64_t bkt_ord0_sig;
} s1_dball_ws_t;

/* Precomputed read-only per-node Euclidean double-ball metadata (built once in Stage 1). */
typedef struct {
    slong s;
    slong n_cosets;
    slong J_cap;
    int is_shifted;
    int valid;

    double *d0_mid, *d0_rad;
    double *dz_mid, *dz_rad;
    double *lead0_re, *lead0_im, *lead0_rad; /* J_cap * n_cosets */
    double *leadz_re, *leadz_im, *leadz_rad; /* J_cap * n_cosets, or NULL */
} s1_dball_ctx_t;

void s1_dball_ws_init(s1_dball_ws_t *ws, slong n_cosets, int is_shifted);
void s1_dball_ws_init_full(s1_dball_ws_t *ws, slong n_cosets, slong J_cap, int is_shifted);
void s1_dball_ws_clear(s1_dball_ws_t *ws);

void s1_dball_ctx_init(
    s1_dball_ctx_t *dctx,
    slong s,
    slong n_cosets,
    slong J_cap,
    int is_shifted,
    arb_srcptr d0_arb,
    arb_srcptr dz_arb,
    acb_srcptr lead_0,
    acb_srcptr lead_z);
void s1_dball_ctx_clear(s1_dball_ctx_t *dctx);

/* Unpack acb_srcptr vector into Euclidean double-ball arrays (re, im, rad).
 * Returns 1 iff all entries are finite and within safe double range (<= 2^180). */
int s1_acb_vec_to_eballs(
    double *re_out,
    double *im_out,
    double *rad_out,
    acb_srcptr src,
    slong n);

/* Full-point certified Euclidean AVX-512 double-ball streaming circle-point pass!
 * Evaluates w_m from j_top down to 0 entirely in Euclidean double balls (zero Arb inside!)
 * and accumulates certified upper bounds on |G(w_m) - G(t_0)| into D_sum_0/z (arb_t)
 * (using only 1 arb_add per active entry at the end of the level, or double buffer!).
 *
 * Returns:
 *   1  iff 100%-certified Euclidean double-ball pass succeeded (D_sum updated, stats updated)
 *   0  iff fallback to exact Arb pc_stream_circle_point is required.
 */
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
    theta_doubling_stats_t *stats);

/* Certified outward-rounded real-axis X = 0, u = 0 sharp majorant pass (Thm x_zero_majorant_triangle_bound):
 * evaluates g^{(X=0)}(tau_real) from j_top down to 0 in positive real outward-rounded Euclidean balls
 * and writes certified upper bounds M_lvl_out[l] >= max_a (g_{a,l}^{(X=0)}(tau_real))^2 for l = 0..j_top-1.
 * Returns 1 on certified success, 0 if fallback to E(s, ...)^2 is needed. */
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
    s1_dball_ws_t *dws);

/* Full-point certified Euclidean AVX-512 double-ball pass for Stream-PC center/endpoint
 * evaluation (pc_eval_point_all_levels): computes G0_all/Gz_all, min_G_out, and/or
 * save_h0/save_hz from j_top down to 0 with ZERO Arb inside the doubling/sqrt loops.
 * Returns 1 on certified success, 0 for automatic exact Arb fallback. */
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
    theta_doubling_stats_t *stats);

/* Certified outward-rounded real-axis X = 0, u = 0 sharp majorant pass (Thm x_zero_majorant_triangle_bound):
 * evaluates g^{(X=0)}(tau_real) from j_top down to 0 in positive real outward-rounded Euclidean balls
 * and writes certified upper bounds M_lvl_out[l] >= max_a (g_{a,l}^{(X=0)}(tau_real))^2 for l = 0..j_top-1.
 * Returns 1 on certified success, 0 if fallback to E(s, ...)^2 is needed. */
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
    s1_dball_ws_t *dws);

/* ============================================================================
 * Full-Point Certified AVX-512 Euclidean Double-Ball Engine for Algorithm A.5
 * (aux_shift.c: 6-point auxiliary shift + algebraic g0 recovery + Level-0 FWHT)
 * ============================================================================ */

typedef struct {
    slong s;
    slong n_cosets;
    slong J_cap;
    int is_unshifted_z;
    int n_act;
    int n_all_m;
    int active_ms[4];
    int valid;

    double *d_mid[6], *d_rad[6];
    double gap_lb[6];
    double *lead_re[4], *lead_im[4], *lead_rad[4]; /* each J_cap * n_cosets */
    double *lead_all_re, *lead_all_im, *lead_all_rad; /* optional 4^s at j=0 */
} s1_aux_ctx_t;

typedef struct {
    slong n_cap;
    slong J_cap;
    int n_act;
    int n_all_m;
    int valid;

    slong  *e_lvl[6];
    double *m_re[6],  *m_im[6],  *m_rad[6];
    double *im_re[6], *im_im[6], *im_rad[6];

    double *cur_re[4], *cur_im[4], *cur_rad[4];
    double *nxt_re[4], *nxt_im[4], *nxt_rad[4];
    double *cur0_re, *cur0_im, *cur0_rad;
    double *g1p1_re, *g1p1_im, *g1p1_rad;
    double *G_re, *G_im, *G_rad;
    double *uL_re, *uL_im, *uL_abs, *uL_rad;
    double *uR_re, *uR_im, *uR_abs, *uR_rad;
    double *fw_re0, *fw_im0, *fw_rez, *fw_imz;
    slong  *e02_si;
    slong  *ord;
    slong  *eR_desc;
} s1_aux_ws_t;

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
    acb_srcptr lead_all_j0);
void s1_aux_ctx_clear(s1_aux_ctx_t *actx);

void s1_aux_ws_init(s1_aux_ws_t *aws, slong n_cosets, slong J_cap, int n_act, int is_unshifted_z);
void s1_aux_ws_clear(s1_aux_ws_t *aws);

/* Full-point certified Euclidean AVX-512 pass for Algorithm A.5 (aux_eval_point_topdown_ex).
 * Returns 1 on 100%-certified success, 0 to fall back cleanly to exact Arb. */
int s1_fast_aux_eval_point(
    acb_ptr *g_out,
    acb_ptr *G_out,
    acb_ptr g_all_den_out,
    acb_ptr G_all_den_out,
    double **D_acc_d,          /* optional: accumulate |G - G_ctr| (or ^2 when square_D) directly in double */
    double *Dall_acc_d,        /* optional: accumulate |G_all - G_all_ctr| (or ^2 when square_D) in double */
    int square_D,              /* 0 = L1 sum of |d|, 1 = Parseval L2 sum of |d|^2 */
    double **F1_re,            /* optional k=1 DFT mode accumulators (length n_act), or NULL */
    double **F1_im,
    double **F1_rad,
    double cm,                 /* cos(2*pi*q/N) for k=1 mode */
    double sm,                 /* sin(2*pi*q/N) for k=1 mode */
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
    const double *tail_save_ub, /* optional length J_save+1 for j > j_top when g_out != NULL */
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
    theta_doubling_stats_t *stats);

/* Certified real-axis X = 0, u = 0 sharp majorant pass for Algorithm A.5 (x_zero_majorant_triangle_bound):
 * fills M_lvl_out[j] >= max_{k, a} (g_{a,j}^{(X=0, u=0)}(i w_{m_k}, tau_real))^2 for j = 0..j_top-1. */
int s1_fast_aux_eval_x0_real_point(
    double *M_lvl_out,
    double tau_real,
    double tail_p1_ub,
    double tail_top_ub,
    const s1_aux_ctx_t *actx,
    slong j_top,
    s1_aux_ws_t *aws);

/* Level-wise certified AVX-512 double-ball kernels (used by doubling.c, aux_shift.c,
 * and fallback paths inside stage1_stream_pc.c). */
int s1_fast_doubling_sparse_unshifted(
    acb_ptr G_out, acb_srcptr g0_in, acb_srcptr u0, acb_srcptr inv_m0,
    const slong *e0_si, const double *d0_lb, const double *d0_lb_ord,
    const double *d0_ub, const double *gap0_lb, const slong *ord0, const slong *rank0,
    mag_srcptr suf_mag_g0, const mag_t max_pair_tail, const mag_t cs_gap_tail,
    double eps_q, slong shift_bits, slong skip_de_thresh,
    slong n_cosets, slong P_pc, s1_dball_ws_t *dws, slong *max_de_out);

int s1_fast_doubling_sparse_shifted(
    acb_ptr G_out, acb_srcptr g0_in, acb_srcptr gz_in, acb_srcptr u0, acb_srcptr uz,
    acb_srcptr inv_mz, const slong *e0_si, const slong *ez_si,
    const double *d0_lb, const double *d0_lb_ord, const double *dz_lb, const double *dz_ub,
    const double *gapz_lb, const slong *ord0, mag_srcptr suf_mag_g0,
    const mag_t max_mag_gz, const mag_t max_pair_tail, const mag_t cs_gap_tail,
    double eps_q, slong shift_bits, slong skip_de_thresh,
    slong n_cosets, slong P_pc, s1_dball_ws_t *dws, slong *max_de_out);

int s1_fast_xor_conv_general(
    acb_ptr out, acb_srcptr u_L, acb_srcptr u_R, acb_srcptr inv_out,
    const slong *e_L, const slong *e_R, const slong *e_out,
    const slong *ord_R, const slong *e_R_desc, slong max_e_L,
    int symmetric_LR, slong skip_de_thresh,
    slong n_cosets, slong P_pc, s1_dball_ws_t *dws, slong *max_de_out);

int s1_fast_fwht_doubling(
    acb_ptr G_out, acb_srcptr u0, acb_srcptr uz, acb_srcptr inv_out,
    const slong *e0_si, const slong *ez_si, slong s, slong target_bits,
    slong P_pc, s1_dball_ws_t *dws);

#endif /* STAGE1_FAST_BALL_H */
