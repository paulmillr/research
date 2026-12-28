#define _POSIX_C_SOURCE 200809L
#include "theta_solver.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#if defined(__GLIBC__)
#include <malloc.h>
#endif
#include <flint/arf.h>
#include <flint/fmpq_vec.h>
#include <flint/fmpz_vec.h>
#include <flint/mag.h>

#ifdef _OPENMP
#include <omp.h>
#endif

static int s2_clamp_threads(slong work)
{
#ifdef _OPENMP
    int mt = omp_get_max_threads();
    if (work < 1) return 1;
    return (work < (slong)mt) ? (int)work : mt;
#else
    (void)work;
    return 1;
#endif
}

/* Internal Stage-2 cached-exponential helpers defined in src/doubling.c */
extern void theta_exp_stepper_init(
    fmpz *e_cur, arb_ptr m_cur, const fmpq *d,
    slong n_cosets, slong k_init, slong exp_prec, slong init_prec);
extern void theta_exp_stepper_step_down(
    fmpz *e_cur, arb_ptr m_cur, slong n_cosets, slong exp_prec);
extern int theta_doubling_step_scalar_cached_exp(
    acb_ptr G_out, acb_srcptr g0_in, acb_srcptr gz_in,
    const fmpq *d0, const fmpq *dz, const fmpq_t d_max,
    const fmpq_t gap, const fmpq *gap_per_coset,
    const fmpz *e0_lv, arb_srcptr m0_lv, const fmpz *ez_lv, arb_srcptr mz_lv,
    slong exp_prec, const acb_t tau_c_scalar,
    slong s, slong prec, slong L_bits, slong B_bits, int allow_fwht,
    theta_doubling_stats_t *stats);

/* ============================================================================
 * Internal Exact Phase Helpers (shared logic with Stage 1)
 * ============================================================================ */

static void s2_exact_quad_doubled(
    fmpq_t out,
    const fmpq_mat_t M,
    const fmpz_mat_t v_doubled,
    slong row,
    slong s)
{
    fmpq_zero(out);
    fmpq_t term;
    fmpz_t prod;
    fmpq_init(term);
    fmpz_init(prod);
    for (slong i = 0; i < s; i++) {
        const fmpz *vi = fmpz_mat_entry(v_doubled, row, i);
        if (fmpz_is_zero(vi)) continue;
        fmpz_mul(prod, vi, vi);
        fmpq_mul_fmpz(term, fmpq_mat_entry(M, i, i), prod);
        fmpq_add(out, out, term);
        for (slong j = i + 1; j < s; j++) {
            const fmpz *vj = fmpz_mat_entry(v_doubled, row, j);
            if (fmpz_is_zero(vj)) continue;
            fmpz_mul(prod, vi, vj);
            fmpz_mul_2exp(prod, prod, 1);
            fmpq_mul_fmpz(term, fmpq_mat_entry(M, i, j), prod);
            fmpq_add(out, out, term);
        }
    }
    fmpq_div_2exp(out, out, 2);
    fmpq_clear(term);
    fmpz_clear(prod);
}

static void s2_exact_linear_doubled(
    fmpq_t out,
    const fmpq *u,
    const fmpz_mat_t v_doubled,
    slong row,
    slong s)
{
    fmpq_zero(out);
    fmpq_t term;
    fmpq_init(term);
    for (slong i = 0; i < s; i++) {
        const fmpz *vi = fmpz_mat_entry(v_doubled, row, i);
        if (fmpz_is_zero(vi) || fmpq_is_zero(u + i)) continue;
        fmpq_mul_fmpz(term, u + i, vi);
        fmpq_add(out, out, term);
    }
    fmpq_clear(term);
}

static void s2_quad_fmpq_vec(fmpq_t out, const fmpq_mat_t M, const fmpq *v, slong s)
{
    fmpq_zero(out);
    fmpq_t term;
    fmpq_init(term);
    for (slong i = 0; i < s; i++) {
        if (fmpq_is_zero(v + i)) continue;
        for (slong j = 0; j < s; j++) {
            if (fmpq_is_zero(v + j)) continue;
            fmpq_mul(term, v + i, v + j);
            fmpq_mul(term, term, fmpq_mat_entry(M, i, j));
            fmpq_add(out, out, term);
        }
    }
    fmpq_clear(term);
}

static void s2_eval_exp_i_pi_fmpq(acb_t out, const fmpq_t phase_q, slong shift_pow2, slong prec)
{
    fmpq_t scaled, half, rem;
    fmpz_t q2;
    fmpq_init(scaled); fmpq_init(half); fmpq_init(rem);
    fmpz_init(q2);

    if (shift_pow2 != 0)
        fmpq_mul_2exp(scaled, phase_q, shift_pow2);
    else
        fmpq_set(scaled, phase_q);

    fmpq_div_2exp(half, scaled, 1);
    fmpz_fdiv_q(q2, fmpq_numref(half), fmpq_denref(half));
    fmpq_set_fmpz(rem, q2);
    fmpq_mul_2exp(rem, rem, 1);
    fmpq_sub(scaled, scaled, rem);

    arb_t ang, sv, cv;
    arb_init(ang); arb_init(sv); arb_init(cv);
    arb_set_fmpq(ang, scaled, prec);
    arb_sin_cos_pi(sv, cv, ang, prec);
    acb_set_arb_arb(out, cv, sv);

    arb_clear(ang); arb_clear(sv); arb_clear(cv);
    fmpq_clear(scaled); fmpq_clear(half); fmpq_clear(rem);
    fmpz_clear(q2);
}

/* Certified Invariant (iv) half-plane square-root lock:
 *   w = sqrt(G) with Re(w * conj(hint)) >= (3/4) * |w| * |hint| (certified via arb_ge!).
 * Evaluates sqrt(-G) * i when Re(G) < 0 to stay 180 deg away from the negative-real branch cut. */
static int s2_sqrt_lock_inv4(acb_t w_out, const acb_t G, const acb_t hint, slong prec)
{
    if (acb_contains_zero(G) || acb_contains_zero(hint))
        return 0;

    if (arf_sgn(arb_midref(acb_realref(G))) < 0) {
        acb_t neg_G;
        acb_init(neg_G);
        acb_neg(neg_G, G);
        acb_sqrt(w_out, neg_G, prec);
        acb_mul_onei(w_out, w_out);
        acb_clear(neg_G);
    } else {
        acb_sqrt(w_out, G, prec);
    }

    const slong chk_prec = (prec < 128) ? prec : 128;
    arb_t dot, t1, t2, aw, ah, rhs;
    arb_init(dot); arb_init(t1); arb_init(t2);
    arb_init(aw); arb_init(ah); arb_init(rhs);

    arb_mul(t1, acb_realref(w_out), acb_realref(hint), chk_prec);
    arb_mul(t2, acb_imagref(w_out), acb_imagref(hint), chk_prec);
    arb_add(dot, t1, t2, chk_prec);

    if (arb_is_negative(dot)) {
        acb_neg(w_out, w_out);
        arb_neg(dot, dot);
    }

    acb_abs(aw, w_out, chk_prec);
    acb_abs(ah, hint, chk_prec);
    arb_mul(rhs, aw, ah, chk_prec);
    arb_mul_si(rhs, rhs, 3, chk_prec);
    arb_mul_2exp_si(rhs, rhs, -2); /* (3/4) * |w| * |hint| */

    int ok = arb_is_positive(dot) && arb_ge(dot, rhs);

    arb_clear(dot); arb_clear(t1); arb_clear(t2);
    arb_clear(aw); arb_clear(ah); arb_clear(rhs);
    return ok;
}

/* ============================================================================
 * Lossless Atomic Ball Serialization & Stage-2 Disk Checkpointing
 * ============================================================================ */

static double s2_now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* Minimal self-contained FIPS 180-4 SHA-256 for collision-resistant checkpoint
 * identity and payload authentication (zero external dependencies). */
typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    unsigned char buf[64];
    size_t buflen;
} s2_sha256_t;

static const uint32_t S2_SHA256_K[64] = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U,
    0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
    0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
    0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
    0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU,
    0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
    0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
    0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
    0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
    0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U,
    0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U,
    0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
    0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U
};

static inline uint32_t s2_rotr32(uint32_t x, unsigned n)
{
    return (x >> n) | (x << (32U - n));
}

static void s2_sha256_compress(s2_sha256_t *ctx, const unsigned char block[64])
{
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[4 * i] << 24) |
               ((uint32_t)block[4 * i + 1] << 16) |
               ((uint32_t)block[4 * i + 2] << 8) |
               ((uint32_t)block[4 * i + 3]);
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = s2_rotr32(w[i - 15], 7) ^ s2_rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = s2_rotr32(w[i - 2], 17) ^ s2_rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
    uint32_t e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = s2_rotr32(e, 6) ^ s2_rotr32(e, 11) ^ s2_rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + S2_SHA256_K[i] + w[i];
        uint32_t S0 = s2_rotr32(a, 2) ^ s2_rotr32(a, 13) ^ s2_rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

static void s2_sha256_init(s2_sha256_t *ctx)
{
    ctx->state[0] = 0x6a09e667U; ctx->state[1] = 0xbb67ae85U;
    ctx->state[2] = 0x3c6ef372U; ctx->state[3] = 0xa54ff53aU;
    ctx->state[4] = 0x510e527fU; ctx->state[5] = 0x9b05688cU;
    ctx->state[6] = 0x1f83d9abU; ctx->state[7] = 0x5be0cd19U;
    ctx->bitlen = 0;
    ctx->buflen = 0;
}

static void s2_sha256_update(s2_sha256_t *ctx, const void *data, size_t len)
{
    const unsigned char *p = (const unsigned char *)data;
    ctx->bitlen += (uint64_t)len * 8ULL;
    while (len > 0) {
        size_t take = 64 - ctx->buflen;
        if (take > len) take = len;
        memcpy(ctx->buf + ctx->buflen, p, take);
        ctx->buflen += take;
        p += take;
        len -= take;
        if (ctx->buflen == 64) {
            s2_sha256_compress(ctx, ctx->buf);
            ctx->buflen = 0;
        }
    }
}

static void s2_sha256_final_hex(s2_sha256_t *ctx, char out_hex[65])
{
    uint64_t total_bits = ctx->bitlen;
    unsigned char pad = 0x80;
    ctx->buf[ctx->buflen++] = pad;
    if (ctx->buflen > 56) {
        while (ctx->buflen < 64) ctx->buf[ctx->buflen++] = 0;
        s2_sha256_compress(ctx, ctx->buf);
        ctx->buflen = 0;
    }
    while (ctx->buflen < 56) ctx->buf[ctx->buflen++] = 0;
    for (int i = 0; i < 8; i++)
        ctx->buf[56 + i] = (unsigned char)((total_bits >> (56 - 8 * i)) & 0xffU);
    s2_sha256_compress(ctx, ctx->buf);
    for (int i = 0; i < 8; i++)
        snprintf(out_hex + 8 * i, 9, "%08x", ctx->state[i]);
    out_hex[64] = '\0';
}

static void s2_sha256_u64(s2_sha256_t *ctx, uint64_t v)
{
    unsigned char b[8];
    for (int i = 0; i < 8; i++) b[i] = (unsigned char)((v >> (56 - 8 * i)) & 0xffU);
    s2_sha256_update(ctx, b, 8);
}

static void s2_sha256_str(s2_sha256_t *ctx, const char *s)
{
    size_t len = s ? strlen(s) : 0;
    s2_sha256_u64(ctx, (uint64_t)len);
    if (len > 0) s2_sha256_update(ctx, s, len);
}

static void s2_sha256_fmpz(s2_sha256_t *ctx, const fmpz_t z)
{
    char *str = fmpz_get_str(NULL, 16, z);
    s2_sha256_str(ctx, str ? str : "");
    if (str) flint_free(str);
}

static void s2_sha256_fmpq(s2_sha256_t *ctx, const fmpq_t q)
{
    s2_sha256_fmpz(ctx, fmpq_numref(q));
    s2_sha256_fmpz(ctx, fmpq_denref(q));
}

static void s2_sha256_arb(s2_sha256_t *ctx, const arb_t x)
{
    char *s = arb_dump_str(x);
    s2_sha256_str(ctx, s ? s : "");
    if (s) flint_free(s);
}

static void s2_sha256_acb(s2_sha256_t *ctx, const acb_t z)
{
    s2_sha256_arb(ctx, acb_realref(z));
    s2_sha256_arb(ctx, acb_imagref(z));
}

/* Complete canonical Stage-2 checkpoint fingerprint (SHA-256 over all canonical
 * input matrices, shifts u_k and w_k, exact signed Voronoi minimizers v0, exact
 * leading phases qX0/qXz, distances, gaps, and Stage-1 sign hints). */
static void s2_compute_ckpt_fp(
    char fp_hex[65],
    slong s, slong B_bits, slong L_bits, int is_shifted,
    slong J_seed, slong J_hi, slong P_hi, slong exp_prec,
    const fmpq_mat_t X_k, const fmpq_mat_t Y_k,
    const fmpq *u_k, const fmpq *w_k,
    const theta_node_voronoi_t *nv,
    const fmpq *qX0, const fmpq *qXz,
    acb_srcptr hints_0, acb_srcptr hints_z)
{
    s2_sha256_t ctx;
    s2_sha256_init(&ctx);
    s2_sha256_str(&ctx, "THETA_CKPT_V2_FP");
    s2_sha256_u64(&ctx, (uint64_t)s);
    s2_sha256_u64(&ctx, (uint64_t)B_bits);
    s2_sha256_u64(&ctx, (uint64_t)L_bits);
    s2_sha256_u64(&ctx, (uint64_t)is_shifted);
    s2_sha256_u64(&ctx, (uint64_t)J_seed);
    s2_sha256_u64(&ctx, (uint64_t)J_hi);
    s2_sha256_u64(&ctx, (uint64_t)P_hi);
    s2_sha256_u64(&ctx, (uint64_t)exp_prec);
    for (slong i = 0; i < s; i++) {
        for (slong j = 0; j < s; j++) {
            s2_sha256_fmpq(&ctx, fmpq_mat_entry(X_k, i, j));
            s2_sha256_fmpq(&ctx, fmpq_mat_entry(Y_k, i, j));
        }
        if (is_shifted && u_k != NULL)
            s2_sha256_fmpq(&ctx, u_k + i);
        if (is_shifted) {
            s2_sha256_u64(&ctx, (uint64_t)(w_k != NULL));
            if (w_k != NULL)
                s2_sha256_fmpq(&ctx, w_k + i);
        }
    }
    s2_sha256_fmpq(&ctx, nv->gap_0);
    s2_sha256_fmpq(&ctx, nv->d_max_0);
    if (is_shifted) {
        s2_sha256_fmpq(&ctx, nv->gap_z);
        s2_sha256_fmpq(&ctx, nv->d_max_z);
    }
    for (slong a = 0; a < nv->n_cosets; a++) {
        s2_sha256_fmpq(&ctx, nv->d0 + a);
        s2_sha256_fmpq(&ctx, nv->gap_0_per_coset + a);
        s2_sha256_fmpq(&ctx, qX0 + a);
        for (slong i = 0; i < s; i++)
            s2_sha256_fmpz(&ctx, fmpz_mat_entry(nv->v0_0_doubled, a, i));
        if (is_shifted) {
            s2_sha256_fmpq(&ctx, nv->dz + a);
            s2_sha256_fmpq(&ctx, nv->gap_z_per_coset + a);
            s2_sha256_fmpq(&ctx, qXz + a);
            for (slong i = 0; i < s; i++)
                s2_sha256_fmpz(&ctx, fmpz_mat_entry(nv->v0_z_doubled, a, i));
        }
    }
    for (slong j = 0; j <= J_seed; j++) {
        for (slong a = 0; a < nv->n_cosets; a++) {
            s2_sha256_acb(&ctx, hints_0 + j * nv->n_cosets + a);
            if (is_shifted && hints_z != NULL)
                s2_sha256_acb(&ctx, hints_z + j * nv->n_cosets + a);
        }
    }
    s2_sha256_final_hex(&ctx, fp_hex);
}

static int s2_write_arb(FILE *fp, const arb_t x)
{
    if (arb_dump_file(fp, x) != 0) return -1;
    if (fputc('\n', fp) == EOF) return -1;
    return 0;
}

static int s2_read_arb(arb_t x, FILE *fp)
{
    return (arb_load_file(x, fp) == 0) ? 0 : -1;
}

static int s2_write_acb(FILE *fp, const acb_t z)
{
    if (s2_write_arb(fp, acb_realref(z)) != 0) return -1;
    return s2_write_arb(fp, acb_imagref(z));
}

static int s2_read_acb(acb_t z, FILE *fp)
{
    if (s2_read_arb(acb_realref(z), fp) != 0) return -1;
    return s2_read_arb(acb_imagref(z), fp);
}

static int s2_write_fmpz_line(FILE *fp, const fmpz_t z)
{
    if (fmpz_fprint(fp, z) <= 0) return -1;
    if (fputc('\n', fp) == EOF) return -1;
    return 0;
}

static int s2_read_fmpz_line(fmpz_t z, FILE *fp)
{
    return (fmpz_fread(fp, z) > 0) ? 0 : -1;
}

static void s2_ckpt_payload_hash(
    char mac_hex[65],
    const char fp_hex[65], slong j_next, int exp0_inited, int expz_inited,
    slong n_cosets, int is_shifted,
    acb_srcptr cur_0, acb_srcptr cur_z,
    const fmpz *e0_cur, arb_srcptr m0_cur,
    const fmpz *ez_cur, arb_srcptr mz_cur,
    long st_ldexp, long st_fwht, long st_dexp)
{
    s2_sha256_t ctx;
    s2_sha256_init(&ctx);
    s2_sha256_str(&ctx, "THETA_CKPT_V2_PAYLOAD");
    s2_sha256_str(&ctx, fp_hex);
    s2_sha256_u64(&ctx, (uint64_t)j_next);
    s2_sha256_u64(&ctx, (uint64_t)exp0_inited);
    s2_sha256_u64(&ctx, (uint64_t)expz_inited);
    s2_sha256_u64(&ctx, (uint64_t)st_ldexp);
    s2_sha256_u64(&ctx, (uint64_t)st_fwht);
    s2_sha256_u64(&ctx, (uint64_t)st_dexp);
    for (slong a = 0; a < n_cosets; a++)
        s2_sha256_acb(&ctx, cur_0 + a);
    if (is_shifted) {
        for (slong a = 0; a < n_cosets; a++)
            s2_sha256_acb(&ctx, cur_z + a);
    }
    if (exp0_inited) {
        for (slong a = 0; a < n_cosets; a++) {
            s2_sha256_fmpz(&ctx, e0_cur + a);
            s2_sha256_arb(&ctx, m0_cur + a);
        }
    }
    if (is_shifted && expz_inited) {
        for (slong a = 0; a < n_cosets; a++) {
            s2_sha256_fmpz(&ctx, ez_cur + a);
            s2_sha256_arb(&ctx, mz_cur + a);
        }
    }
    s2_sha256_final_hex(&ctx, mac_hex);
}

static FILE *s2_open_atomic_tmp(const char *path, char **tmp_path_out)
{
    size_t plen = strlen(path);
    char *tmp_path = (char *)malloc(plen + 16);
    if (!tmp_path) return NULL;
    snprintf(tmp_path, plen + 16, "%s.tmp.XXXXXX", path);
    int fd = mkstemp(tmp_path);
    if (fd < 0) {
        free(tmp_path);
        return NULL;
    }
    FILE *fp = fdopen(fd, "wb");
    if (!fp) {
        close(fd);
        unlink(tmp_path);
        free(tmp_path);
        return NULL;
    }
    *tmp_path_out = tmp_path;
    return fp;
}

int theta_acb_vec_dump_file(
    const char *path,
    acb_srcptr vec,
    slong len,
    slong s,
    slong B)
{
    if (!path || !*path || !vec || len <= 0 || s < 1 || s > THETA_MAX_RANK || B < 1)
        return -1;
    char *tmp_path = NULL;
    FILE *fp = s2_open_atomic_tmp(path, &tmp_path);
    if (!fp) return -2;
    setvbuf(fp, NULL, _IOFBF, 1 << 20);

    int err = 0;
    if (fprintf(fp, "THETA_BALLS_V1 %ld %ld %ld\n", (long)s, (long)B, (long)len) < 0)
        err = -3;
    for (slong i = 0; i < len && err == 0; i++) {
        if (!acb_is_finite(vec + i)) { err = -4; break; }
        if (s2_write_acb(fp, vec + i) != 0) err = -4;
    }
    if (err == 0 && fprintf(fp, "THETA_BALLS_END\n") < 0) err = -5;
    if (err == 0 && fflush(fp) != 0) err = -6;
    if (err == 0 && fsync(fileno(fp)) != 0 && errno != EINVAL && errno != EROFS) err = -6;
    if (fclose(fp) != 0) err = -7;

    if (err == 0) {
        if (rename(tmp_path, path) != 0) err = -8;
    }
    if (err != 0) unlink(tmp_path);
    free(tmp_path);
    return err;
}

int theta_acb_vec_load_file(
    acb_ptr vec,
    slong len,
    slong expected_s,
    slong expected_B,
    const char *path)
{
    if (!path || !*path || !vec || len <= 0 || expected_s < 1 || expected_s > THETA_MAX_RANK || expected_B < 1)
        return -1;
    FILE *fp = fopen(path, "rb");
    if (!fp) return -2;
    setvbuf(fp, NULL, _IOFBF, 1 << 20);

    char magic[32] = {0};
    long fs = 0, fB = 0, flen = 0;
    int err = 0;
    if (fscanf(fp, "%31s %ld %ld %ld", magic, &fs, &fB, &flen) != 4 ||
        strcmp(magic, "THETA_BALLS_V1") != 0 ||
        fs != (long)expected_s || fB != (long)expected_B || flen != (long)len) {
        err = -3;
    }
    /* Validate entirely in separate temporary storage; commit only on complete success. */
    acb_ptr tmp_vec = _acb_vec_init(len);
    for (slong i = 0; i < len && err == 0; i++) {
        if (s2_read_acb(tmp_vec + i, fp) != 0 || !acb_is_finite(tmp_vec + i)) err = -4;
    }
    if (err == 0) {
        char end_tok[32] = {0}, extra_tok[8] = {0};
        if (fscanf(fp, "%31s", end_tok) != 1 || strcmp(end_tok, "THETA_BALLS_END") != 0 ||
            fscanf(fp, "%7s", extra_tok) == 1)
            err = -5;
    }
    fclose(fp);
    if (err == 0)
        _acb_vec_set(vec, tmp_vec, len);
    _acb_vec_clear(tmp_vec, len);
    return err;
}

static int s2_ckpt_save(
    const char *ckpt_path,
    const char fp_hex[65],
    slong s, slong n_cosets, int is_shifted,
    slong J_seed, slong J_hi, slong P_hi, slong exp_prec,
    slong j_next,
    int exp0_inited, int expz_inited,
    acb_srcptr cur_0, acb_srcptr cur_z,
    const fmpz *e0_cur, arb_srcptr m0_cur,
    const fmpz *ez_cur, arb_srcptr mz_cur,
    const theta_doubling_stats_t *stats)
{
    char *tmp_path = NULL;
    FILE *fp = s2_open_atomic_tmp(ckpt_path, &tmp_path);
    if (!fp) return -2;
    setvbuf(fp, NULL, _IOFBF, 1 << 20);

    long st_ldexp = stats ? (long)stats->ldexp_calls : 0;
    long st_fwht  = stats ? (long)stats->fwht_calls : 0;
    long st_dexp  = stats ? (long)stats->max_delta_exp : 0;

    char payload_mac[65];
    s2_ckpt_payload_hash(
        payload_mac, fp_hex, j_next, exp0_inited, expz_inited, n_cosets, is_shifted,
        cur_0, cur_z, e0_cur, m0_cur, ez_cur, mz_cur, st_ldexp, st_fwht, st_dexp);

    int err = 0;
    if (fprintf(fp, "THETA_CKPT_V2 %s %ld %ld %d %ld %ld %ld %ld %ld %d %d %ld %ld %ld\n",
                fp_hex, (long)s, (long)n_cosets, is_shifted,
                (long)J_seed, (long)J_hi, (long)P_hi, (long)exp_prec,
                (long)j_next, exp0_inited, expz_inited,
                st_ldexp, st_fwht, st_dexp) < 0) {
        err = -3;
    }
    for (slong a = 0; a < n_cosets && err == 0; a++) {
        if (s2_write_acb(fp, cur_0 + a) != 0) err = -4;
    }
    if (is_shifted) {
        for (slong a = 0; a < n_cosets && err == 0; a++) {
            if (s2_write_acb(fp, cur_z + a) != 0) err = -5;
        }
    }
    if (exp0_inited) {
        for (slong a = 0; a < n_cosets && err == 0; a++) {
            if (s2_write_fmpz_line(fp, e0_cur + a) != 0 || s2_write_arb(fp, m0_cur + a) != 0)
                err = -6;
        }
    }
    if (is_shifted && expz_inited) {
        for (slong a = 0; a < n_cosets && err == 0; a++) {
            if (s2_write_fmpz_line(fp, ez_cur + a) != 0 || s2_write_arb(fp, mz_cur + a) != 0)
                err = -7;
        }
    }
    if (err == 0 && fprintf(fp, "THETA_CKPT_SHA256 %s\nTHETA_CKPT_END\n", payload_mac) < 0) err = -8;
    if (err == 0 && fflush(fp) != 0) err = -9;
    if (err == 0 && fsync(fileno(fp)) != 0 && errno != EINVAL && errno != EROFS) err = -9;
    if (fclose(fp) != 0) err = -10;

    if (err == 0) {
        if (rename(tmp_path, ckpt_path) != 0) err = -11;
    }
    if (err != 0) unlink(tmp_path);
    free(tmp_path);
    return err;
}

static int s2_ckpt_try_load(
    const char *ckpt_path,
    const char expected_fp[65],
    slong s, slong n_cosets, int is_shifted,
    slong J_seed, slong J_hi, slong P_hi, slong exp_prec,
    slong *j_next_out,
    int *exp0_inited_out, int *expz_inited_out,
    acb_ptr cur_0, acb_ptr cur_z,
    fmpz *e0_cur, arb_ptr m0_cur,
    fmpz *ez_cur, arb_ptr mz_cur,
    theta_doubling_stats_t *stats)
{
    FILE *fp = fopen(ckpt_path, "rb");
    if (!fp) return -1;
    setvbuf(fp, NULL, _IOFBF, 1 << 20);

    char magic[32] = {0};
    char f_fp[80] = {0};
    long fs = 0, fnc = 0, fJseed = 0, fJhi = 0, fPhi = 0, fep = 0, fjnext = 0;
    int fsh = 0, fe0 = 0, fez = 0;
    long st_ldexp = 0, st_fwht = 0, st_dexp = 0;

    if (fscanf(fp, "%31s %79s %ld %ld %d %ld %ld %ld %ld %ld %d %d %ld %ld %ld",
               magic, f_fp, &fs, &fnc, &fsh, &fJseed, &fJhi, &fPhi, &fep,
               &fjnext, &fe0, &fez, &st_ldexp, &st_fwht, &st_dexp) != 15 ||
        strcmp(magic, "THETA_CKPT_V2") != 0 ||
        strcmp(f_fp, expected_fp) != 0 ||
        fs != (long)s || fnc != (long)n_cosets || fsh != is_shifted ||
        fJseed != (long)J_seed || fJhi != (long)J_hi || fPhi != (long)P_hi || fep != (long)exp_prec ||
        fjnext < 0 || fjnext >= (long)J_hi ||
        (fe0 != 0 && fe0 != 1) || (fez != 0 && fez != 1) ||
        st_ldexp < 0 || st_fwht < 0 || st_dexp > 0) {
        fclose(fp);
        return -2;
    }

    /* Stage ALL deserialized arrays in separate temporary storage so a failed
     * or truncated read NEVER mutates the caller's live Stage-2 arrays. */
    acb_ptr tmp_cur_0 = _acb_vec_init(n_cosets);
    acb_ptr tmp_cur_z = is_shifted ? _acb_vec_init(n_cosets) : NULL;
    fmpz *tmp_e0 = fe0 ? _fmpz_vec_init(n_cosets) : NULL;
    arb_ptr tmp_m0 = fe0 ? _arb_vec_init(n_cosets) : NULL;
    fmpz *tmp_ez = (is_shifted && fez) ? _fmpz_vec_init(n_cosets) : NULL;
    arb_ptr tmp_mz = (is_shifted && fez) ? _arb_vec_init(n_cosets) : NULL;

    int err = 0;
    for (slong a = 0; a < n_cosets && err == 0; a++) {
        if (s2_read_acb(tmp_cur_0 + a, fp) != 0 || !acb_is_finite(tmp_cur_0 + a)) err = -3;
    }
    if (is_shifted) {
        for (slong a = 0; a < n_cosets && err == 0; a++) {
            if (s2_read_acb(tmp_cur_z + a, fp) != 0 || !acb_is_finite(tmp_cur_z + a)) err = -4;
        }
    }
    if (fe0) {
        for (slong a = 0; a < n_cosets && err == 0; a++) {
            if (s2_read_fmpz_line(tmp_e0 + a, fp) != 0 || s2_read_arb(tmp_m0 + a, fp) != 0 ||
                !arb_is_finite(tmp_m0 + a) || !arb_is_positive(tmp_m0 + a))
                err = -5;
        }
    }
    if (is_shifted && fez) {
        for (slong a = 0; a < n_cosets && err == 0; a++) {
            if (s2_read_fmpz_line(tmp_ez + a, fp) != 0 || s2_read_arb(tmp_mz + a, fp) != 0 ||
                !arb_is_finite(tmp_mz + a) || !arb_is_positive(tmp_mz + a))
                err = -6;
        }
    }
    if (err == 0) {
        char mac_tok[32] = {0}, f_mac[80] = {0}, end_tok[32] = {0}, extra_tok[8] = {0};
        if (fscanf(fp, "%31s %79s %31s", mac_tok, f_mac, end_tok) != 3 ||
            strcmp(mac_tok, "THETA_CKPT_SHA256") != 0 ||
            strcmp(end_tok, "THETA_CKPT_END") != 0 ||
            fscanf(fp, "%7s", extra_tok) == 1) {
            err = -7;
        } else {
            char calc_mac[65];
            s2_ckpt_payload_hash(
                calc_mac, expected_fp, (slong)fjnext, fe0, fez, n_cosets, is_shifted,
                tmp_cur_0, tmp_cur_z, tmp_e0, tmp_m0, tmp_ez, tmp_mz,
                st_ldexp, st_fwht, st_dexp);
            if (strcmp(f_mac, calc_mac) != 0)
                err = -8;
        }
    }
    fclose(fp);

    if (err == 0) {
        _acb_vec_set(cur_0, tmp_cur_0, n_cosets);
        if (is_shifted) _acb_vec_set(cur_z, tmp_cur_z, n_cosets);
        if (fe0) {
            _fmpz_vec_set(e0_cur, tmp_e0, n_cosets);
            _arb_vec_set(m0_cur, tmp_m0, n_cosets);
        }
        if (is_shifted && fez) {
            _fmpz_vec_set(ez_cur, tmp_ez, n_cosets);
            _arb_vec_set(mz_cur, tmp_mz, n_cosets);
        }
        *j_next_out = (slong)fjnext;
        *exp0_inited_out = fe0;
        *expz_inited_out = fez;
        if (stats) {
            stats->ldexp_calls = (slong)st_ldexp;
            stats->fwht_calls  = (slong)st_fwht;
            stats->max_delta_exp = (slong)st_dexp;
        }
    }

    _acb_vec_clear(tmp_cur_0, n_cosets);
    if (tmp_cur_z) _acb_vec_clear(tmp_cur_z, n_cosets);
    if (tmp_e0) _fmpz_vec_clear(tmp_e0, n_cosets);
    if (tmp_m0) _arb_vec_clear(tmp_m0, n_cosets);
    if (tmp_ez) _fmpz_vec_clear(tmp_ez, n_cosets);
    if (tmp_mz) _arb_vec_clear(tmp_mz, n_cosets);
    return err;
}

/* ============================================================================
 * Algorithm A.4 Step 4(d): Stage 2 Single Scalar Pass (K=1, d=1, P_hi bits)
 * ============================================================================ */

int theta_stage2_scalar_pass_cached_ckpt_w(
    acb_ptr g0_out,
    acb_ptr gz_out,
    fmpz *e_k0_out,             /* length 2^s (optional): cached k=0 exp(-pi*d_base) exponent */
    arb_ptr m_k0_out,           /* length 2^s (optional): cached k=0 exp(-pi*d_base) mantissa */
    int *k0_cached_out,         /* set to 1 iff e_k0_out/m_k0_out populated at >= P_hi bits */
    const fmpq_mat_t X_k,
    const fmpq_mat_t Y_k,
    const fmpq *u_k,
    const fmpq *w_k,
    const theta_node_voronoi_t *nv,
    acb_srcptr hints_0,
    acb_srcptr hints_z,
    slong J_seed,
    slong J_hi,
    slong P_hi,
    slong L_bits,
    slong B_bits,
    const char *checkpoint_dir,
    theta_doubling_stats_t *stats)
{
    const slong s = nv->s;
    const slong n_cosets = nv->n_cosets;
    const int is_shifted = (gz_out != NULL && hints_z != NULL && u_k != NULL);
    const int want_k0 = (e_k0_out != NULL && m_k0_out != NULL);

    if (k0_cached_out != NULL) *k0_cached_out = 0;
    if (J_hi < J_seed) J_hi = J_seed;

    /* Precompute exact leading phases */
    fmpq *qX0 = _fmpq_vec_init(n_cosets);
    fmpq *qXz = is_shifted ? _fmpq_vec_init(n_cosets) : NULL;
    fmpq_t lin_t;
    fmpq_init(lin_t);
    for (slong a = 0; a < n_cosets; a++) {
        s2_exact_quad_doubled(qX0 + a, X_k, nv->v0_0_doubled, a, s);
        if (is_shifted) {
            s2_exact_quad_doubled(qXz + a, X_k, nv->v0_z_doubled, a, s);
            s2_exact_linear_doubled(lin_t, u_k, nv->v0_z_doubled, a, s);
            fmpq_add(qXz + a, qXz + a, lin_t);
        }
    }
    fmpq_clear(lin_t);

    /* Exact lam_1^2(Y_k) and max_d_bits for initial exponential precision pad */
    fmpq_t lam1_sq;
    fmpq_init(lam1_sq);
    fmpq_mul_2exp(lam1_sq, nv->d0 + 1, 2);
    slong max_d_bits = 1;
    for (slong a = 0; a < n_cosets; a++) {
        if (a >= 2) {
            fmpq_t c;
            fmpq_init(c);
            fmpq_mul_2exp(c, nv->d0 + a, 2);
            if (fmpq_cmp(c, lam1_sq) < 0) fmpq_set(lam1_sq, c);
            fmpq_clear(c);
        }
        if (!fmpq_is_zero(nv->d0 + a)) {
            slong b = (slong)fmpz_bits(fmpq_numref(nv->d0 + a)) - (slong)fmpz_bits(fmpq_denref(nv->d0 + a)) + 2;
            if (b > max_d_bits) max_d_bits = b;
        }
        if (is_shifted && !fmpq_is_zero(nv->dz + a)) {
            slong b = (slong)fmpz_bits(fmpq_numref(nv->dz + a)) - (slong)fmpz_bits(fmpq_denref(nv->dz + a)) + 2;
            if (b > max_d_bits) max_d_bits = b;
        }
    }

    acb_ptr cur_0 = _acb_vec_init(n_cosets);
    acb_ptr G_0   = _acb_vec_init(n_cosets);
    acb_ptr cur_z = is_shifted ? _acb_vec_init(n_cosets) : NULL;
    acb_ptr G_z   = is_shifted ? _acb_vec_init(n_cosets) : NULL;

    /* Initialize at top level J_hi from unique shortest vectors + certified 128-bit scalar tail bound */
    arb_t tail_err;
    arb_init(tail_err);
    theta_top_tail_bound(tail_err, s, J_hi, 1.0, nv->gap_0, lam1_sq, 128);
    #pragma omp parallel for schedule(static) num_threads(s2_clamp_threads(n_cosets)) if (!omp_in_parallel() && (n_cosets >= 256 || (P_hi >= 512 && n_cosets >= 4)))
    for (slong a = 0; a < n_cosets; a++) {
        if (a == 0) {
            acb_one(cur_0 + 0);
        } else {
            s2_eval_exp_i_pi_fmpq(cur_0 + a, qX0 + a, J_hi, P_hi);
            acb_mul_2exp_si(cur_0 + a, cur_0 + a, 1);
        }
        acb_add_error_arb(cur_0 + a, tail_err);
    }
    if (is_shifted) {
        theta_top_tail_bound(tail_err, s, J_hi, 1.0, nv->gap_z, lam1_sq, 128);
        #pragma omp parallel for schedule(static) num_threads(s2_clamp_threads(n_cosets)) if (!omp_in_parallel() && (n_cosets >= 256 || (P_hi >= 512 && n_cosets >= 4)))
        for (slong a = 0; a < n_cosets; a++) {
            s2_eval_exp_i_pi_fmpq(cur_z + a, qXz + a, J_hi, P_hi);
            acb_add_error_arb(cur_z + a, tail_err);
        }
    }
    arb_clear(tail_err);

    /* Top-down O(2^s * B) arb_sqrt exponential stepper state (lazily initialized on first
     * non-collapsed level, reusing caller's e_k0_out/m_k0_out in-place when provided).
     * For s >= 8, pad exp_prec by Delta_0 = ceil((2*pi/ln2)*d_max) + 2*s + 64 so Cached-Exp
     * Exact FWHT can fire on low levels (j = 0, 1, 2) with zero arb_exp calls! */
    slong fwht_exp_pad = 0;
    if (s >= 8) {
        arb_t dm_a; arf_t dm_ub;
        arb_init(dm_a); arf_init(dm_ub);
        arb_set_fmpq(dm_a, is_shifted ? nv->d_max_z : nv->d_max_0, 64);
        arb_get_ubound_arf(dm_ub, dm_a, 64);
        double dm_d = arf_get_d(dm_ub, ARF_RND_UP);
        arb_clear(dm_a); arf_clear(dm_ub);
        if (isfinite(dm_d) && dm_d > 0.0 && dm_d < 100.0) {
            fwht_exp_pad = (slong)ceil(9.1 * dm_d) + 2 * s + 64;
            if (fwht_exp_pad > 1024) fwht_exp_pad = 1024;
        }
    }
    const slong exp_prec = P_hi + J_hi + 64 + fwht_exp_pad;
    const int own_e0 = !(want_k0 && !is_shifted);
    const int own_ez = is_shifted && !want_k0;
    fmpz *e0_cur   = own_e0 ? _fmpz_vec_init(n_cosets) : e_k0_out;
    arb_ptr m0_cur = own_e0 ? _arb_vec_init(n_cosets)  : m_k0_out;
    fmpz *ez_cur   = is_shifted ? (own_ez ? _fmpz_vec_init(n_cosets) : e_k0_out) : NULL;
    arb_ptr mz_cur = is_shifted ? (own_ez ? _arb_vec_init(n_cosets)  : m_k0_out) : NULL;
    int exp0_inited = 0;
    int expz_inited = 0;

    /* Optional Stage-2 atomic disk checkpoint/resume */
    char *ckpt_path = NULL;
    char ckpt_fp[65];
    ckpt_fp[0] = '\0';
    slong j_start = J_hi - 1;
    int ckpt_every = (getenv("THETA_CKPT_EVERY_LEVEL") != NULL);
    slong ckpt_stop_j = -1;
    const char *stop_env = getenv("THETA_CKPT_STOP_AT_J");
    if (stop_env != NULL && stop_env[0] != '\0') {
        errno = 0;
        char *endp = NULL;
        long v = strtol(stop_env, &endp, 10);
        if (errno == 0 && endp != stop_env && *endp == '\0' && v >= 0 && v < J_hi)
            ckpt_stop_j = (slong)v;
    }

    if (checkpoint_dir != NULL && checkpoint_dir[0] != '\0') {
        if (mkdir(checkpoint_dir, 0700) != 0 && errno != EEXIST) {
            /* Best-effort: proceed without crashing if parent missing; save will warn */
        }
        size_t dlen = strlen(checkpoint_dir);
        ckpt_path = (char *)malloc(dlen + 32);
        if (ckpt_path) {
            snprintf(ckpt_path, dlen + 32, "%s/stage2_ckpt.dat", checkpoint_dir);
            s2_compute_ckpt_fp(
                ckpt_fp, s, B_bits, L_bits, is_shifted, J_seed, J_hi, P_hi, exp_prec,
                X_k, Y_k, u_k, w_k, nv, qX0, qXz, hints_0, hints_z);
            slong loaded_j_next = -1;
            int loaded_e0 = 0, loaded_ez = 0;
            if (s2_ckpt_try_load(
                    ckpt_path, ckpt_fp, s, n_cosets, is_shifted,
                    J_seed, J_hi, P_hi, exp_prec,
                    &loaded_j_next, &loaded_e0, &loaded_ez,
                    cur_0, cur_z, e0_cur, m0_cur, ez_cur, mz_cur, stats) == 0) {
                j_start = loaded_j_next;
                exp0_inited = loaded_e0;
                expz_inited = loaded_ez;
                if (getenv("THETA_DEBUG")) {
                    fprintf(stderr, "[CKPT] Resumed Stage 2 from %s at j=%ld/%ld (exp0=%d expz=%d)\n",
                            ckpt_path, (long)j_start, (long)(J_hi - 1), exp0_inited, expz_inited);
                    fflush(stderr);
                }
            }
        }
    }

    /* Backward scalar pass j = j_start down to 0 */
    int ok = 1;
    int stopped_early = 0;
    double last_ckpt_sec = s2_now_sec();
    acb_t tau_c;
    acb_init(tau_c);

    for (slong j = j_start; j >= 0 && ok; j--) {
        acb_one(tau_c);
        acb_mul_2exp_si(tau_c, tau_c, j + 1);

        /* Try Tier 0 Parallelogram-Gap O(2^s) collapse before initializing exp stepper */
        int collapsed0 = (theta_doubling_gap_collapse_batch(
                              G_0, cur_0, NULL, nv->gap_0, tau_c, s, 1, P_hi, stats) == 0);
        if (!collapsed0) {
            if (!exp0_inited) {
                slong init_prec = exp_prec + max_d_bits + (j + 1) + 32;
                theta_exp_stepper_init(e0_cur, m0_cur, nv->d0, n_cosets, j + 1, exp_prec, init_prec);
                exp0_inited = 1;
            }
            if (theta_doubling_step_scalar_cached_exp(
                    G_0, cur_0, NULL, nv->d0, NULL, nv->d_max_0, NULL, nv->gap_0_per_coset,
                    e0_cur, m0_cur, NULL, NULL, exp_prec,
                    tau_c, s, P_hi, L_bits, B_bits, 1, stats) != 0) {
                ok = 0;
                break;
            }
        }

        if (is_shifted) {
            int collapsedz = (theta_doubling_gap_collapse_batch(
                                  G_z, cur_0, cur_z, nv->gap_z, tau_c, s, 1, P_hi, stats) == 0);
            if (!collapsedz) {
                if (!exp0_inited) {
                    slong init_prec = exp_prec + max_d_bits + (j + 1) + 32;
                    theta_exp_stepper_init(e0_cur, m0_cur, nv->d0, n_cosets, j + 1, exp_prec, init_prec);
                    exp0_inited = 1;
                }
                if (!expz_inited) {
                    slong init_prec = exp_prec + max_d_bits + (j + 1) + 32;
                    theta_exp_stepper_init(ez_cur, mz_cur, nv->dz, n_cosets, j + 1, exp_prec, init_prec);
                    expz_inited = 1;
                }
                if (theta_doubling_step_scalar_cached_exp(
                        G_z, cur_0, cur_z, nv->d0, nv->dz, nv->d_max_z, NULL, nv->gap_z_per_coset,
                        e0_cur, m0_cur, ez_cur, mz_cur, exp_prec,
                        tau_c, s, P_hi, L_bits, B_bits, 1, stats) != 0) {
                    ok = 0;
                    break;
                }
            }
        }

        #pragma omp parallel num_threads(s2_clamp_threads(n_cosets)) if (!omp_in_parallel() && (n_cosets >= 256 || (P_hi >= 512 && n_cosets >= 4)))
        {
            acb_t lead_hint;
            acb_init(lead_hint);
            #pragma omp for schedule(static)
            for (slong a = 0; a < n_cosets; a++) {
                int cur_ok;
                #pragma omp atomic read
                cur_ok = ok;
                if (!cur_ok) continue;

                acb_srcptr h0_ptr;
                if (j <= J_seed) {
                    h0_ptr = hints_0 + j * n_cosets + a;
                } else {
                    if (a == 0) acb_one(lead_hint);
                    else {
                        s2_eval_exp_i_pi_fmpq(lead_hint, qX0 + a, j, 64);
                        acb_mul_2exp_si(lead_hint, lead_hint, 1);
                    }
                    h0_ptr = lead_hint;
                }
                if (!s2_sqrt_lock_inv4(cur_0 + a, G_0 + a, h0_ptr, P_hi)) {
                    #pragma omp atomic write
                    ok = 0;
                    continue;
                }

                if (is_shifted) {
                    acb_srcptr hz_ptr;
                    if (j <= J_seed) {
                        hz_ptr = hints_z + j * n_cosets + a;
                    } else {
                        s2_eval_exp_i_pi_fmpq(lead_hint, qXz + a, j, 64);
                        hz_ptr = lead_hint;
                    }
                    if (!s2_sqrt_lock_inv4(cur_z + a, G_z + a, hz_ptr, P_hi)) {
                        #pragma omp atomic write
                        ok = 0;
                    }
                }
            }
            acb_clear(lead_hint);
        }

        /* Step exponentials downward k = j + 1 -> j via O(2^s * B) arb_sqrt */
        if (ok) {
            if (exp0_inited && (j > 0 || (want_k0 && !is_shifted))) {
                theta_exp_stepper_step_down(e0_cur, m0_cur, n_cosets, exp_prec);
            }
            if (is_shifted && expz_inited && (j > 0 || want_k0)) {
                theta_exp_stepper_step_down(ez_cur, mz_cur, n_cosets, exp_prec);
            }
#if defined(__GLIBC__)
            if (P_hi >= 1000000) {
                malloc_trim(0);
            }
#endif
            if (ckpt_path != NULL && j > 0) {
                double t_now = s2_now_sec();
                int want_stop = (ckpt_stop_j >= 0 && j == ckpt_stop_j);
                int should_save = want_stop || ckpt_every || (P_hi < 10000000) ||
                                  ((t_now - last_ckpt_sec) >= 30.0);
                if (should_save) {
                    if (s2_ckpt_save(
                            ckpt_path, ckpt_fp, s, n_cosets, is_shifted,
                            J_seed, J_hi, P_hi, exp_prec, j - 1,
                            exp0_inited, expz_inited,
                            cur_0, cur_z, e0_cur, m0_cur, ez_cur, mz_cur, stats) == 0) {
                        last_ckpt_sec = s2_now_sec();
                        if (getenv("THETA_DEBUG")) {
                            fprintf(stderr, "[CKPT] Saved Stage 2 checkpoint %s (j_next=%ld)\n",
                                    ckpt_path, (long)(j - 1));
                            fflush(stderr);
                        }
                    }
                    if (want_stop) {
                        stopped_early = 1;
                        ok = 0;
                        break;
                    }
                }
            }
        }
    }

    if (ok) {
        if (g0_out != NULL) _acb_vec_set(g0_out, cur_0, n_cosets);
        if (is_shifted) _acb_vec_set(gz_out, cur_z, n_cosets);
        if (k0_cached_out != NULL && want_k0) {
            *k0_cached_out = is_shifted ? expz_inited : exp0_inited;
        }
        if (ckpt_path != NULL) {
            remove(ckpt_path);
        }
    }
    if (ckpt_path != NULL) free(ckpt_path);

    if (own_e0) {
        _fmpz_vec_clear(e0_cur, n_cosets);
        _arb_vec_clear(m0_cur, n_cosets);
    }
    if (own_ez) {
        _fmpz_vec_clear(ez_cur, n_cosets);
        _arb_vec_clear(mz_cur, n_cosets);
    }

    acb_clear(tau_c);
    _acb_vec_clear(cur_0, n_cosets);
    _acb_vec_clear(G_0, n_cosets);
    if (is_shifted) {
        _acb_vec_clear(cur_z, n_cosets);
        _acb_vec_clear(G_z, n_cosets);
        _fmpq_vec_clear(qXz, n_cosets);
    }
    _fmpq_vec_clear(qX0, n_cosets);
    fmpq_clear(lam1_sq);

    if (stopped_early) return -99;
    return ok ? 0 : -1;
}

int theta_stage2_scalar_pass_cached_ckpt(
    acb_ptr g0_out,
    acb_ptr gz_out,
    fmpz *e_k0_out,
    arb_ptr m_k0_out,
    int *k0_cached_out,
    const fmpq_mat_t X_k,
    const fmpq_mat_t Y_k,
    const fmpq *u_k,
    const theta_node_voronoi_t *nv,
    acb_srcptr hints_0,
    acb_srcptr hints_z,
    slong J_seed,
    slong J_hi,
    slong P_hi,
    slong L_bits,
    slong B_bits,
    const char *checkpoint_dir,
    theta_doubling_stats_t *stats)
{
    return theta_stage2_scalar_pass_cached_ckpt_w(
        g0_out, gz_out, e_k0_out, m_k0_out, k0_cached_out,
        X_k, Y_k, u_k, NULL, nv, hints_0, hints_z,
        J_seed, J_hi, P_hi, L_bits, B_bits, checkpoint_dir, stats);
}

int theta_stage2_scalar_pass_cached(
    acb_ptr g0_out,
    acb_ptr gz_out,
    fmpz *e_k0_out,
    arb_ptr m_k0_out,
    int *k0_cached_out,
    const fmpq_mat_t X_k,
    const fmpq_mat_t Y_k,
    const fmpq *u_k,
    const theta_node_voronoi_t *nv,
    acb_srcptr hints_0,
    acb_srcptr hints_z,
    slong J_seed,
    slong J_hi,
    slong P_hi,
    slong L_bits,
    slong B_bits,
    theta_doubling_stats_t *stats)
{
    return theta_stage2_scalar_pass_cached_ckpt(
        g0_out, gz_out, e_k0_out, m_k0_out, k0_cached_out,
        X_k, Y_k, u_k, nv, hints_0, hints_z,
        J_seed, J_hi, P_hi, L_bits, B_bits, NULL, stats);
}

int theta_stage2_scalar_pass(
    acb_ptr g0_out,
    acb_ptr gz_out,
    const fmpq_mat_t X_k,
    const fmpq_mat_t Y_k,
    const fmpq *u_k,
    const theta_node_voronoi_t *nv,
    acb_srcptr hints_0,
    acb_srcptr hints_z,
    slong J_seed,
    slong J_hi,
    slong P_hi,
    slong L_bits,
    slong B_bits,
    theta_doubling_stats_t *stats)
{
    return theta_stage2_scalar_pass_cached(
        g0_out, gz_out, NULL, NULL, NULL,
        X_k, Y_k, u_k, nv, hints_0, hints_z,
        J_seed, J_hi, P_hi, L_bits, B_bits, stats);
}

/* ============================================================================
 * Algorithm A.4 Step 5: Centered Prefactor c_{k,a}^{cent} & Output Finalization
 * ============================================================================ */

void theta_stage2_centered_factor(
    acb_ptr c_cent_out,
    const theta_stage0_t *st,
    const theta_perturb_t *pt,
    const fmpq_t zeta_k,
    const fmpq_mat_t Y_k,
    const fmpq *t_k,
    const theta_node_voronoi_t *nv,
    slong P_hi)
{
    const slong s = st->s;
    const slong n_cosets = st->n_cosets;

    arb_t pi_val, re_exp, sc_re;
    arb_init(pi_val); arb_init(re_exp); arb_init(sc_re);
    arb_const_pi(pi_val, P_hi);

    fmpq_t base_shift, node_shift, cent_re_c, cent_im_c, term, diff_q, im_phase;
    fmpq_init(base_shift); fmpq_init(node_shift);
    fmpq_init(cent_re_c); fmpq_init(cent_im_c);
    fmpq_init(term); fmpq_init(diff_q); fmpq_init(im_phase);

    fmpq_zero(base_shift);
    fmpq_zero(node_shift);
    fmpq_zero(cent_re_c);
    fmpq_zero(cent_im_c);
    fmpq_zero(im_phase);

    if (st->has_shift && t_k != NULL) {
        /* base_shift = t'^T Y_red t', node_shift = t_k^T Y_k t_k */
        s2_quad_fmpq_vec(base_shift, st->Y_red, st->t_prime, s);
        s2_quad_fmpq_vec(node_shift, Y_k, t_k, s);

        /* Lw_aw = L_W_hat^T * a_w, Lw_au = L_W_hat^T * a_u */
        fmpq_t t_dy_t, t_dx_t, t_lw_aw, t_lw_au;
        fmpq_init(t_dy_t); fmpq_init(t_dx_t);
        fmpq_init(t_lw_aw); fmpq_init(t_lw_au);

        s2_quad_fmpq_vec(t_dy_t, pt->Delta_Y, st->t_prime, s);
        s2_quad_fmpq_vec(t_dx_t, pt->Delta_X, st->t_prime, s);

        fmpq_zero(t_lw_aw);
        fmpq_zero(t_lw_au);
        for (slong i = 0; i < s; i++) {
            for (slong j = 0; j < s; j++) {
                /* (L_W_hat^T)_{i,j} = L_W_hat[j,i] */
                fmpq_mul(term, st->t_prime + i, fmpq_mat_entry(st->L_W_hat, j, i));
                fmpq_mul(diff_q, term, pt->a_w + j);
                fmpq_add(t_lw_aw, t_lw_aw, diff_q);
                fmpq_mul(diff_q, term, pt->a_u + j);
                fmpq_add(t_lw_au, t_lw_au, diff_q);
            }
        }
        /* cent_re_c = t'^T DY t' - 2 t'^T L_W_hat^T a_w
         * cent_im_c = t'^T DX t' - 2 t'^T L_W_hat^T a_u */
        fmpq_mul_2exp(t_lw_aw, t_lw_aw, 1);
        fmpq_sub(cent_re_c, t_dy_t, t_lw_aw);
        fmpq_mul_2exp(t_lw_au, t_lw_au, 1);
        fmpq_sub(cent_im_c, t_dx_t, t_lw_au);

        fmpq_mul(im_phase, zeta_k, cent_im_c);

        fmpq_clear(t_dy_t); fmpq_clear(t_dx_t);
        fmpq_clear(t_lw_aw); fmpq_clear(t_lw_au);
    }

    acb_t imag_rot;
    acb_init(imag_rot);
    if (fmpq_is_zero(im_phase))
        acb_one(imag_rot);
    else
        s2_eval_exp_i_pi_fmpq(imag_rot, im_phase, 0, P_hi);

    /* For each coset a:
     *   exp_arg = (d_base[a] - base_shift) - zeta_k * cent_re_c - (d_node[a] - node_shift)
     *   c_cent[a] = exp(pi * exp_arg) * exp(i * pi * zeta_k * cent_im_c) */
    const fmpq *d_base = st->has_shift ? st->dz : st->d0;
    const fmpq *d_node = st->has_shift ? nv->dz : nv->d0;

    fmpq_t zk_re;
    fmpq_init(zk_re);
    fmpq_mul(zk_re, zeta_k, cent_re_c);

    for (slong a = 0; a < n_cosets; a++) {
        fmpq_sub(diff_q, d_base + a, base_shift);
        fmpq_sub(diff_q, diff_q, zk_re);
        fmpq_sub(term, d_node + a, node_shift);
        fmpq_sub(diff_q, diff_q, term);

        arb_set_fmpq(re_exp, diff_q, P_hi);
        arb_mul(re_exp, re_exp, pi_val, P_hi);
        arb_exp(sc_re, re_exp, P_hi);
        acb_mul_arb(c_cent_out + a, imag_rot, sc_re, P_hi);
    }

    fmpq_clear(zk_re);
    acb_clear(imag_rot);
    fmpq_clear(base_shift); fmpq_clear(node_shift);
    fmpq_clear(cent_re_c); fmpq_clear(cent_im_c);
    fmpq_clear(term); fmpq_clear(diff_q); fmpq_clear(im_phase);
    arb_clear(pi_val); arb_clear(re_exp); arb_clear(sc_re);
}

int theta_stage2_finalize_output_cached(
    theta_output_t *out,
    acb_srcptr g_red_zprime,
    const theta_stage0_t *st,
    const theta_input_t *in,
    const arb_t cheb_err_ub,
    const fmpz *e_k0_cached,    /* optional length 2^s cached exp(-pi*d_base) exponent */
    arb_srcptr m_k0_cached,     /* optional length 2^s cached exp(-pi*d_base) mantissa */
    slong P_hi,
    slong B_target)
{
    const slong s = st->s;
    const slong n_cosets = st->n_cosets;
    const slong out_prec = B_target + 32;
    const int has_cached_k0 = (e_k0_cached != NULL && m_k0_cached != NULL);

    /* Exact w^T Y^{-1} w for raw_log_scale = pi * (w^T Y^{-1} w - d_a) */
    fmpq_t wyinvw;
    fmpq_init(wyinvw);
    fmpq_zero(wyinvw);
    if (in->has_shift) {
        fmpq_mat_t rhs, sol;
        fmpq_mat_init(rhs, s, 1);
        fmpq_mat_init(sol, s, 1);
        for (slong i = 0; i < s; i++)
            fmpq_set(fmpq_mat_entry(rhs, i, 0), in->w + i);
        int solve_ok = fmpq_mat_solve(sol, in->Y, rhs);
        if (solve_ok) {
            fmpq_t term;
            fmpq_init(term);
            for (slong i = 0; i < s; i++) {
                fmpq_mul(term, in->w + i, fmpq_mat_entry(sol, i, 0));
                fmpq_add(wyinvw, wyinvw, term);
            }
            fmpq_clear(term);
        }
        fmpq_mat_clear(rhs);
        fmpq_mat_clear(sol);
        if (!solve_ok) {
            fmpq_clear(wyinvw);
            return -2;
        }
    }

    acb_t phi_qp;
    acb_init(phi_qp);
    if (st->has_shift && !fmpq_is_zero(st->phi_qp_exp))
        s2_eval_exp_i_pi_fmpq(phi_qp, st->phi_qp_exp, 0, P_hi);
    else
        acb_one(phi_qp);

    arb_t pi_val;
    arb_init(pi_val);
    /* When k=0 exp is cached, pi_val is only needed at out_prec for raw_log_scale
     * (hitting FLINT's TLS cache from theta_exp_stepper_init!). */
    arb_const_pi(pi_val, has_cached_k0 ? out_prec : P_hi);

    const fmpq *d_base = st->has_shift ? st->dz : st->d0;
    double max_rad_g = 0.0;
    double max_rad_tilde = 0.0;
    double max_log2_g = -1e300;
    double max_log2_tilde = -1e300;
    int prec_ok = 1;

    mag_t target_mag;
    mag_init(target_mag);
    mag_set_ui_2exp_si(target_mag, 1, -B_target);

    #pragma omp parallel num_threads(s2_clamp_threads(n_cosets)) if (!omp_in_parallel() && (n_cosets >= 256 || (P_hi >= 512 && n_cosets >= 4)))
    {
        acb_t g_val, t_val;
        arb_t l_darb, l_damp;
        fmpq_t diff_sc;
        mag_t rad_re, rad_im, rad_tot;
        acb_init(g_val); acb_init(t_val);
        arb_init(l_darb); arb_init(l_damp);
        fmpq_init(diff_sc);
        mag_init(rad_re); mag_init(rad_im); mag_init(rad_tot);

        double loc_rad_g = 0.0, loc_rad_t = 0.0;
        double loc_l2_g = -1e300, loc_l2_t = -1e300;
        int loc_ok = 1;

        #pragma omp for schedule(static)
        for (slong a_red = 0; a_red < n_cosets; a_red++) {
            slong a_orig = (slong)st->red_to_orig[a_red];

            acb_set(g_val, g_red_zprime + a_red);
            if (cheb_err_ub != NULL && !arb_is_zero(cheb_err_ub))
                acb_add_error_arb(g_val, cheb_err_ub);

            /* Multiply by phi_qp * (-1)^{a_red^T k_qp} */
            if (st->has_shift) {
                acb_mul(g_val, g_val, phi_qp, P_hi);
                int parity = 0;
                for (slong i = 0; i < s; i++) {
                    if (((a_red >> i) & 1) && fmpz_is_odd(st->k_qp + i))
                        parity ^= 1;
                }
                if (parity) acb_neg(g_val, g_val);
            }

            /* theta_tilde[a_orig] = exp(-pi * d_a) * g_val */
            if (has_cached_k0) {
                arb_set_round(l_damp, m_k0_cached + a_red, P_hi);
                acb_mul_arb(t_val, g_val, l_damp, P_hi);
                acb_mul_2exp_fmpz(t_val, t_val, e_k0_cached + a_red);
            } else {
                arb_set_fmpq(l_darb, d_base + a_red, P_hi);
                arb_mul(l_damp, l_darb, pi_val, P_hi);
                arb_neg(l_damp, l_damp);
                arb_exp(l_damp, l_damp, P_hi);
                acb_mul_arb(t_val, g_val, l_damp, P_hi);
            }

            /* raw_log_scale = pi * (w^T Y^{-1} w - d_a) using O(B) fmpz scaling */
            fmpq_sub(diff_sc, wyinvw, d_base + a_red);
            if (fmpq_is_zero(diff_sc)) {
                arb_zero(out->raw_log_scale + a_orig);
            } else {
                arb_mul_fmpz(out->raw_log_scale + a_orig, pi_val, fmpq_numref(diff_sc), out_prec);
                arb_div_fmpz(out->raw_log_scale + a_orig, out->raw_log_scale + a_orig, fmpq_denref(diff_sc), out_prec);
            }

            acb_set_round(out->g + a_orig, g_val, out_prec);
            acb_set_round(out->theta_tilde + a_orig, t_val, out_prec);

            /* Check certified Euclidean error radius <= sqrt(rad_re^2 + rad_im^2) < 2^{-B} */
            if (!acb_is_finite(out->g + a_orig) || !acb_is_finite(out->theta_tilde + a_orig))
                loc_ok = 0;
            mag_set(rad_re, arb_radref(acb_realref(out->g + a_orig)));
            mag_set(rad_im, arb_radref(acb_imagref(out->g + a_orig)));
            mag_hypot(rad_tot, rad_re, rad_im);
            double rg = mag_get_d(rad_tot);
            double l2g = mag_is_zero(rad_tot) ? -1e300 : mag_get_d_log2_approx(rad_tot);
            if (rg > loc_rad_g) loc_rad_g = rg;
            if (l2g > loc_l2_g) loc_l2_g = l2g;
            if (mag_cmp(rad_tot, target_mag) >= 0) loc_ok = 0;

            mag_set(rad_re, arb_radref(acb_realref(out->theta_tilde + a_orig)));
            mag_set(rad_im, arb_radref(acb_imagref(out->theta_tilde + a_orig)));
            mag_hypot(rad_tot, rad_re, rad_im);
            double rt = mag_get_d(rad_tot);
            double l2t = mag_is_zero(rad_tot) ? -1e300 : mag_get_d_log2_approx(rad_tot);
            if (rt > loc_rad_t) loc_rad_t = rt;
            if (l2t > loc_l2_t) loc_l2_t = l2t;
            if (mag_cmp(rad_tot, target_mag) >= 0) loc_ok = 0;
        }

        #pragma omp critical(s2_fin_reduce)
        {
            if (loc_rad_g > max_rad_g) max_rad_g = loc_rad_g;
            if (loc_rad_t > max_rad_tilde) max_rad_tilde = loc_rad_t;
            if (loc_l2_g > max_log2_g) max_log2_g = loc_l2_g;
            if (loc_l2_t > max_log2_tilde) max_log2_tilde = loc_l2_t;
            if (!loc_ok) prec_ok = 0;
        }

        acb_clear(g_val); acb_clear(t_val);
        arb_clear(l_darb); arb_clear(l_damp);
        fmpq_clear(diff_sc);
        mag_clear(rad_re); mag_clear(rad_im); mag_clear(rad_tot);
    }

    out->diag.max_out_rad_g = max_rad_g;
    out->diag.max_out_rad_tilde = max_rad_tilde;
    out->diag.max_out_log2_rad_g = max_log2_g;
    out->diag.max_out_log2_rad_tilde = max_log2_tilde;

    mag_clear(target_mag);
    arb_clear(pi_val);
    acb_clear(phi_qp);
    fmpq_clear(wyinvw);

    return prec_ok ? 0 : -1;
}

int theta_stage2_finalize_output(
    theta_output_t *out,
    acb_srcptr g_red_zprime,
    const theta_stage0_t *st,
    const theta_input_t *in,
    const arb_t cheb_err_ub,
    slong P_hi,
    slong B_target)
{
    return theta_stage2_finalize_output_cached(
        out, g_red_zprime, st, in, cheb_err_ub, NULL, NULL, P_hi, B_target);
}
