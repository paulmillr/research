#include "theta_solver.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <flint/arf.h>
#include <flint/fmpq_vec.h>

/* ============================================================================
 * Deterministic ChaCha20 CSPRNG
 * ============================================================================ */

static inline uint32_t rotl32(uint32_t x, int n)
{
    return (x << n) | (x >> (32 - n));
}

#define QR(a, b, c, d) do { \
    a += b; d ^= a; d = rotl32(d, 16); \
    c += d; b ^= c; b = rotl32(b, 12); \
    a += b; d ^= a; d = rotl32(d, 8);  \
    c += d; b ^= c; b = rotl32(b, 7);  \
} while (0)

static void chacha20_block(theta_rng_t *rng)
{
    uint32_t x[16];
    memcpy(x, rng->state, sizeof(x));
    for (int i = 0; i < 10; i++) {
        QR(x[0], x[4], x[8],  x[12]);
        QR(x[1], x[5], x[9],  x[13]);
        QR(x[2], x[6], x[10], x[14]);
        QR(x[3], x[7], x[11], x[15]);
        QR(x[0], x[5], x[10], x[15]);
        QR(x[1], x[6], x[11], x[12]);
        QR(x[2], x[7], x[8],  x[13]);
        QR(x[3], x[4], x[9],  x[14]);
    }
    for (int i = 0; i < 16; i++)
        rng->buf[i] = x[i] + rng->state[i];
    rng->state[12]++;
    if (rng->state[12] == 0) rng->state[13]++;
    rng->buf_pos = 0;
}

#undef QR

void theta_rng_seed(theta_rng_t *rng, uint64_t seed)
{
    /* Standard ChaCha20 constants "expand 32-byte k" */
    rng->state[0]  = 0x61707865U;
    rng->state[1]  = 0x3320646EU;
    rng->state[2]  = 0x79622D32U;
    rng->state[3]  = 0x6B206574U;
    /* Expand 64-bit seed via SplitMix64 into 256-bit key + 64-bit nonce */
    uint64_t z = seed;
    for (int i = 0; i < 5; i++) {
        z += 0x9E3779B97F4A7C15ULL;
        uint64_t t = z;
        t = (t ^ (t >> 30)) * 0xBF58476D1CE4E5B9ULL;
        t = (t ^ (t >> 27)) * 0x94D049BB133111EBULL;
        t = t ^ (t >> 31);
        if (i < 4) {
            rng->state[4 + 2 * i]     = (uint32_t)(t & 0xFFFFFFFFULL);
            rng->state[4 + 2 * i + 1] = (uint32_t)(t >> 32);
        } else {
            rng->state[12] = 0;
            rng->state[13] = 0;
            rng->state[14] = (uint32_t)(t & 0xFFFFFFFFULL);
            rng->state[15] = (uint32_t)(t >> 32);
        }
    }
    rng->buf_pos = 16;
}

uint32_t theta_rng_u32(theta_rng_t *rng)
{
    if (rng->buf_pos >= 16)
        chacha20_block(rng);
    return rng->buf[rng->buf_pos++];
}

uint64_t theta_rng_u64(theta_rng_t *rng)
{
    uint64_t lo = (uint64_t)theta_rng_u32(rng);
    uint64_t hi = (uint64_t)theta_rng_u32(rng);
    return lo | (hi << 32);
}

double theta_rng_uniform01(theta_rng_t *rng)
{
    /* Strictly in (0, 1) with 53-bit resolution */
    uint64_t u = theta_rng_u64(rng) >> 11;
    return ((double)u + 0.5) * (1.0 / 9007199254740992.0);
}

double theta_rng_gauss(theta_rng_t *rng)
{
    /* Box-Muller polar method */
    double u1 = theta_rng_uniform01(rng);
    double u2 = theta_rng_uniform01(rng);
    return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
}

/* Draw high-precision standard Gaussian in arb_t (Box-Muller at prec bits)
 * and round scaled value (sigma * G) to exact dyadic 2^{-B_draw} Z. */
static void draw_dyadic_gauss(
    fmpq_t out,
    theta_rng_t *rng,
    const arb_t sigma,
    slong B_draw,
    const fmpz_t pow2_B,
    slong prec)
{
    /* Generate B_draw + 64 uniform bits for u1, u2 in (0, 1) */
    slong nwords = (prec + 63) / 64 + 1;
    fmpz_t z1, z2;
    fmpz_init(z1);
    fmpz_init(z2);
    for (slong i = 0; i < nwords; i++) {
        fmpz_mul_2exp(z1, z1, 64);
        fmpz_add_ui(z1, z1, (ulong)theta_rng_u64(rng));
        fmpz_mul_2exp(z2, z2, 64);
        fmpz_add_ui(z2, z2, (ulong)theta_rng_u64(rng));
    }
    /* Ensure z1 > 0 so log(u1) is finite */
    if (fmpz_is_zero(z1)) fmpz_one(z1);

    arb_t u1, u2, r, th, c, g, pi2;
    arb_init(u1); arb_init(u2); arb_init(r); arb_init(th);
    arb_init(c); arb_init(g); arb_init(pi2);

    slong shift = 64 * nwords;
    arb_set_fmpz(u1, z1);
    arb_mul_2exp_si(u1, u1, -shift);
    arb_set_fmpz(u2, z2);
    arb_mul_2exp_si(u2, u2, -shift);

    arb_log(r, u1, prec);
    arb_mul_si(r, r, -2, prec);
    arb_sqrt(r, r, prec);

    arb_const_pi(pi2, prec);
    arb_mul_2exp_si(pi2, pi2, 1);
    arb_mul(th, pi2, u2, prec);
    arb_cos(c, th, prec);
    arb_mul(g, r, c, prec);
    arb_mul(g, g, sigma, prec);

    /* Round to exact dyadic 2^{-B_draw} Z */
    arb_mul_2exp_si(g, g, B_draw);
    fmpz_t q_int;
    fmpz_init(q_int);
    arf_get_fmpz(q_int, arb_midref(g), ARF_RND_NEAR);
    fmpq_set_fmpz_frac(out, q_int, pow2_B);

    fmpz_clear(q_int);
    fmpz_clear(z1); fmpz_clear(z2);
    arb_clear(u1); arb_clear(u2); arb_clear(r); arb_clear(th);
    arb_clear(c); arb_clear(g); arb_clear(pi2);
}

/* ============================================================================
 * Perturbation Bundle & Certified Invariant (i) (SPD Norm Certificates)
 * ============================================================================ */

void theta_perturb_init(theta_perturb_t *pt, slong s, int has_shift)
{
    memset(pt, 0, sizeof(*pt));
    pt->s = s;
    pt->has_shift = has_shift ? 1 : 0;
    fmpq_mat_init(pt->A_X, s, s);
    fmpq_mat_init(pt->A_Y, s, s);
    fmpq_mat_init(pt->Delta_X, s, s);
    fmpq_mat_init(pt->Delta_Y, s, s);
    if (pt->has_shift) {
        pt->a_u = _fmpq_vec_init(s);
        pt->a_w = _fmpq_vec_init(s);
        pt->Delta_u = _fmpq_vec_init(s);
        pt->Delta_w = _fmpq_vec_init(s);
    }
}

void theta_perturb_clear(theta_perturb_t *pt)
{
    fmpq_mat_clear(pt->A_X);
    fmpq_mat_clear(pt->A_Y);
    fmpq_mat_clear(pt->Delta_X);
    fmpq_mat_clear(pt->Delta_Y);
    if (pt->a_u) _fmpq_vec_clear(pt->a_u, pt->s);
    if (pt->a_w) _fmpq_vec_clear(pt->a_w, pt->s);
    if (pt->Delta_u) _fmpq_vec_clear(pt->Delta_u, pt->s);
    if (pt->Delta_w) _fmpq_vec_clear(pt->Delta_w, pt->s);
    memset(pt, 0, sizeof(*pt));
}

/* Certify ||A||_2 < R_bound rigorously in arb_t by verifying that
 * (R_bound * I - A) and (R_bound * I + A) are BOTH SPD via arb_mat_cho. */
static int certify_sym_spectral_norm_lt(const fmpq_mat_t A, const arb_t R_bound, slong prec)
{
    const slong s = fmpq_mat_nrows(A);
    arb_mat_t M, chol;
    arb_mat_init(M, s, s);
    arb_mat_init(chol, s, s);

    /* Check R*I - A > 0 */
    for (slong i = 0; i < s; i++) {
        for (slong j = 0; j < s; j++) {
            arb_set_fmpq(arb_mat_entry(M, i, j), fmpq_mat_entry(A, i, j), prec);
            arb_neg(arb_mat_entry(M, i, j), arb_mat_entry(M, i, j));
            if (i == j)
                arb_add(arb_mat_entry(M, i, i), arb_mat_entry(M, i, i), R_bound, prec);
        }
    }
    int ok1 = arb_mat_cho(chol, M, prec);

    /* Check R*I + A > 0 */
    int ok2 = 0;
    if (ok1) {
        for (slong i = 0; i < s; i++) {
            for (slong j = 0; j < s; j++) {
                arb_set_fmpq(arb_mat_entry(M, i, j), fmpq_mat_entry(A, i, j), prec);
                if (i == j)
                    arb_add(arb_mat_entry(M, i, i), arb_mat_entry(M, i, i), R_bound, prec);
            }
        }
        ok2 = arb_mat_cho(chol, M, prec);
    }

    arb_mat_clear(M);
    arb_mat_clear(chol);
    return (ok1 && ok2) ? 1 : 0;
}

static int certify_vec_l2_norm_le(const fmpq *v, slong s, const arb_t bound, slong prec)
{
    arb_t acc, t, b2;
    arb_init(acc); arb_init(t); arb_init(b2);
    arb_zero(acc);
    for (slong i = 0; i < s; i++) {
        arb_set_fmpq(t, v + i, prec);
        arb_sqr(t, t, prec);
        arb_add(acc, acc, t, prec);
    }
    arb_sqr(b2, bound, prec);
    int ok = arb_le(acc, b2);
    arb_clear(acc); arb_clear(t); arb_clear(b2);
    return ok;
}

int theta_perturb_draw_and_certify(
    theta_perturb_t *pt,
    const theta_stage0_t *st,
    theta_rng_t *rng,
    slong B_draw)
{
    if (pt == NULL || st == NULL || rng == NULL) return -1;
    if (st->s < 1 || st->s > THETA_MAX_RANK || pt->s != st->s) return -1;
    if (pt->has_shift != st->has_shift || !st->w_unit_certified) return -1;
    if (pt->has_shift && (!pt->a_u || !pt->a_w || !pt->Delta_u || !pt->Delta_w || !st->t_prime))
        return -1;
    if (B_draw > THETA_MAX_PREC_BITS) return -1;

    const slong s = st->s;
    if (B_draw < 32) B_draw = 64;
    pt->B_draw = B_draw;
    pt->inv1_certified = 0;

    const slong prec = B_draw + 96;
    fmpz_t pow2_B;
    fmpz_init(pow2_B);
    fmpz_one(pow2_B);
    fmpz_mul_2exp(pow2_B, pow2_B, B_draw);

    /* Certified Parameter Table (Alg. A.4):
     *   sigma_0   = 1 / (4 * (2*sqrt(2*s) + 6))
     *   sigma_0Y  = 1 / (4 * (s + 2) * (2*sqrt(2*s) + 6))
     *   sigma_u   = sqrt(2) * sigma_0
     *   sigma_w   = sigma_0Y / sqrt(2)
     * GOE(s): diag ~ N(0, 2*sigma^2), off-diag ~ N(0, sigma^2).
     */
    arb_t sqrt2, sqrt2s, denom, sigma0, sigma0Y, diag_s0, diag_s0Y, sigma_u, sigma_w;
    arb_init(sqrt2); arb_init(sqrt2s); arb_init(denom);
    arb_init(sigma0); arb_init(sigma0Y);
    arb_init(diag_s0); arb_init(diag_s0Y);
    arb_init(sigma_u); arb_init(sigma_w);

    arb_sqrt_ui(sqrt2, 2, prec);
    arb_sqrt_ui(sqrt2s, (ulong)(2 * s), prec);
    arb_mul_2exp_si(denom, sqrt2s, 1);
    arb_add_si(denom, denom, 6, prec);
    arb_mul_2exp_si(denom, denom, 2); /* 4 * (2*sqrt(2s) + 6) */

    arb_inv(sigma0, denom, prec);
    arb_div_si(sigma0Y, sigma0, s + 2, prec);
    arb_mul(diag_s0, sigma0, sqrt2, prec);
    arb_mul(diag_s0Y, sigma0Y, sqrt2, prec);
    arb_mul(sigma_u, sigma0, sqrt2, prec);
    arb_div(sigma_w, sigma0Y, sqrt2, prec);

    for (slong i = 0; i < s; i++) {
        draw_dyadic_gauss(fmpq_mat_entry(pt->A_X, i, i), rng, diag_s0, B_draw, pow2_B, prec);
        draw_dyadic_gauss(fmpq_mat_entry(pt->A_Y, i, i), rng, diag_s0Y, B_draw, pow2_B, prec);
        for (slong j = i + 1; j < s; j++) {
            draw_dyadic_gauss(fmpq_mat_entry(pt->A_X, i, j), rng, sigma0, B_draw, pow2_B, prec);
            fmpq_set(fmpq_mat_entry(pt->A_X, j, i), fmpq_mat_entry(pt->A_X, i, j));
            draw_dyadic_gauss(fmpq_mat_entry(pt->A_Y, i, j), rng, sigma0Y, B_draw, pow2_B, prec);
            fmpq_set(fmpq_mat_entry(pt->A_Y, j, i), fmpq_mat_entry(pt->A_Y, i, j));
        }
    }
    if (pt->has_shift) {
        for (slong i = 0; i < s; i++) {
            draw_dyadic_gauss(pt->a_u + i, rng, sigma_u, B_draw, pow2_B, prec);
            draw_dyadic_gauss(pt->a_w + i, rng, sigma_w, B_draw, pow2_B, prec);
        }
    }

    /* Certify Invariant (i):
     *   ||A_X||_2 <= 1/4, ||A_Y||_2 <= 1/(4(s+2)),
     *   ||a_u||_2 <= (sqrt(s)+6)*sigma_u, ||a_w||_2 <= (sqrt(s)+6)*sigma_w.
     */
    arb_t r_ax, r_ay, vec_fac, b_au, b_aw;
    arb_init(r_ax); arb_init(r_ay); arb_init(vec_fac); arb_init(b_au); arb_init(b_aw);
    arb_set_si(r_ax, 1);
    arb_mul_2exp_si(r_ax, r_ax, -2); /* 1/4 */
    arb_div_si(r_ay, r_ax, s + 2, prec); /* 1/(4(s+2)) */

    int ok = certify_sym_spectral_norm_lt(pt->A_X, r_ax, prec) &&
             certify_sym_spectral_norm_lt(pt->A_Y, r_ay, prec);

    if (ok && pt->has_shift) {
        arb_sqrt_ui(vec_fac, (ulong)s, prec);
        arb_add_si(vec_fac, vec_fac, 6, prec);
        arb_mul(b_au, vec_fac, sigma_u, prec);
        arb_mul(b_aw, vec_fac, sigma_w, prec);
        ok = certify_vec_l2_norm_le(pt->a_u, s, b_au, prec) &&
             certify_vec_l2_norm_le(pt->a_w, s, b_aw, prec);
    }

    arb_clear(r_ax); arb_clear(r_ay); arb_clear(vec_fac); arb_clear(b_au); arb_clear(b_aw);
    arb_clear(sqrt2); arb_clear(sqrt2s); arb_clear(denom);
    arb_clear(sigma0); arb_clear(sigma0Y);
    arb_clear(diag_s0); arb_clear(diag_s0Y);
    arb_clear(sigma_u); arb_clear(sigma_w);
    fmpz_clear(pow2_B);

    if (!ok) {
        pt->inv1_certified = 0;
        return 1; /* Rejected: caller retries */
    }

    /* Form exact rational perturbations:
     *   Delta_X = L_W_hat^T * A_X * L_W_hat
     *   Delta_Y = L_W_hat^T * A_Y * L_W_hat
     *   Delta_u = -Delta_X * t' + L_W_hat^T * a_u
     *   Delta_w = -Delta_Y * t' + L_W_hat^T * a_w
     */
    fmpq_mat_t LW_T, tmp_m;
    fmpq_mat_init(LW_T, s, s);
    fmpq_mat_init(tmp_m, s, s);
    fmpq_mat_transpose(LW_T, st->L_W_hat);

    fmpq_mat_mul(tmp_m, LW_T, pt->A_X);
    fmpq_mat_mul(pt->Delta_X, tmp_m, st->L_W_hat);

    fmpq_mat_mul(tmp_m, LW_T, pt->A_Y);
    fmpq_mat_mul(pt->Delta_Y, tmp_m, st->L_W_hat);

    if (pt->has_shift) {
        fmpq_t q_t;
        fmpq_init(q_t);
        for (slong i = 0; i < s; i++) {
            fmpq_zero(pt->Delta_u + i);
            fmpq_zero(pt->Delta_w + i);
            for (slong j = 0; j < s; j++) {
                fmpq_mul(q_t, fmpq_mat_entry(pt->Delta_X, i, j), st->t_prime + j);
                fmpq_sub(pt->Delta_u + i, pt->Delta_u + i, q_t);
                fmpq_mul(q_t, fmpq_mat_entry(LW_T, i, j), pt->a_u + j);
                fmpq_add(pt->Delta_u + i, pt->Delta_u + i, q_t);

                fmpq_mul(q_t, fmpq_mat_entry(pt->Delta_Y, i, j), st->t_prime + j);
                fmpq_sub(pt->Delta_w + i, pt->Delta_w + i, q_t);
                fmpq_mul(q_t, fmpq_mat_entry(LW_T, i, j), pt->a_w + j);
                fmpq_add(pt->Delta_w + i, pt->Delta_w + i, q_t);
            }
        }
        fmpq_clear(q_t);
    }

    fmpq_mat_clear(LW_T);
    fmpq_mat_clear(tmp_m);
    pt->inv1_certified = 1;
    return 0;
}

int theta_perturb_build_node(
    fmpq_mat_t X_k,
    fmpq_mat_t Y_k,
    fmpq *u_k,
    fmpq *w_k,
    fmpq *t_k,
    const theta_stage0_t *st,
    const theta_perturb_t *pt,
    const fmpq_t zeta_k)
{
    if (st == NULL || pt == NULL || st->s < 1 || st->s > THETA_MAX_RANK) return -1;
    if (pt->s != st->s || pt->has_shift != st->has_shift || !pt->inv1_certified) return -1;
    if (fmpz_sgn(fmpq_denref(zeta_k)) <= 0) return -1;
    const slong s = st->s;
    if (fmpq_mat_nrows(X_k) != s || fmpq_mat_ncols(X_k) != s ||
        fmpq_mat_nrows(Y_k) != s || fmpq_mat_ncols(Y_k) != s)
        return -1;
    if (st->has_shift && (u_k == NULL || w_k == NULL || t_k == NULL ||
                          pt->Delta_u == NULL || pt->Delta_w == NULL ||
                          st->u_prime == NULL || st->w_prime == NULL))
        return -1;
    fmpq_t q_t;
    fmpq_init(q_t);

    for (slong i = 0; i < s; i++) {
        for (slong j = 0; j < s; j++) {
            fmpq_mul(q_t, zeta_k, fmpq_mat_entry(pt->Delta_X, i, j));
            fmpq_add(fmpq_mat_entry(X_k, i, j), fmpq_mat_entry(st->X_red, i, j), q_t);
            fmpq_mul(q_t, zeta_k, fmpq_mat_entry(pt->Delta_Y, i, j));
            fmpq_add(fmpq_mat_entry(Y_k, i, j), fmpq_mat_entry(st->Y_red, i, j), q_t);
        }
    }

    if (st->has_shift && u_k != NULL && w_k != NULL && t_k != NULL) {
        for (slong i = 0; i < s; i++) {
            fmpq_mul(q_t, zeta_k, pt->Delta_u + i);
            fmpq_add(u_k + i, st->u_prime + i, q_t);
            fmpq_mul(q_t, zeta_k, pt->Delta_w + i);
            fmpq_add(w_k + i, st->w_prime + i, q_t);
        }
        /* Exact t_k = -Y_k^{-1} w_k */
        fmpq_mat_t rhs, sol;
        fmpq_mat_init(rhs, s, 1);
        fmpq_mat_init(sol, s, 1);
        for (slong i = 0; i < s; i++)
            fmpq_neg(fmpq_mat_entry(rhs, i, 0), w_k + i);
        int ok = fmpq_mat_solve(sol, Y_k, rhs);
        for (slong i = 0; i < s; i++)
            fmpq_set(t_k + i, fmpq_mat_entry(sol, i, 0));
        fmpq_mat_clear(rhs);
        fmpq_mat_clear(sol);
        fmpq_clear(q_t);
        return ok ? 0 : -1;
    }

    fmpq_clear(q_t);
    return 0;
}
