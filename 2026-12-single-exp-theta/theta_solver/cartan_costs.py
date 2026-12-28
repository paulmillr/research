"""Tight 1D UHP & W_unit Cartan cost models and W=16 zero-exp ldexp solver (Sec. 3-4)."""
import cmath
from decimal import Decimal, getcontext
import math

from ._math import (
    TIE_OVERHEAD_BITS,
    bitops_mv13,
    blichfeldt_rho_upper,
    log2_add,
)
from .core import (
    circle_cauchy_sqrt_extract,
    fft_radix2,
    ps_eval,
)
from .wunit import D1, _PI_OVER_LN2_DEC, _cached_shell_log2_E

_B0_TIGHT_CACHE = {}
_B0Z_TIGHT_CACHE = {}
_QPT_TIGHT_CACHE = {}
_B0_WUNIT_CACHE = {}
_B0Z_WUNIT_CACHE = {}
_QPT_WUNIT_CACHE = {}

# ==============================================================================
# Section 2: Sec. 3-4 Tight O(s^3 log s) Cartan & W=16 Zero-exp ldexp Circle-FFT
# ==============================================================================

def _blichfeldt_cyl_tail_split(s: int, B0: float, lam1_sq: float, alpha: float, S_scale: float, delta_min_ratio: float = 1.0) -> float:
    log_om_ratio = math.lgamma(0.5 * s + 1.0) - 0.5 * math.log(math.pi) - math.lgamma(0.5 * (s + 1.0))
    A = math.pi * B0 * lam1_sq
    inv_piS = 1.0 / (math.pi * S_scale * lam1_sq)
    delta_decay = -math.pi * S_scale * lam1_sq * delta_min_ratio

    def log_Neff(u: float) -> float:
        c_factor = math.sqrt(2.0) * math.sqrt(delta_min_ratio + inv_piS + 2.0 * math.sqrt(2.0) * u + 2.0) + 2.0
        return math.log(s + 2.0) + log_om_ratio + (s - 1.0) * math.log(math.sqrt(2.0) * u + 1.0) + math.log(c_factor)

    u_pk = max(alpha, math.sqrt((s + 2.0) / (2.0 * A)))
    u_hi = max(u_pk + 6.0 / math.sqrt(A), alpha + 6.0 / math.sqrt(A))
    steps = 80
    du = (u_hi - alpha) / steps
    u_e = 1.0 / math.sqrt(2.0 * A)
    log_terms = []
    for k in range(steps):
        ul = alpha + k * du
        ur = ul + du
        if ul <= u_e <= ur:
            lue = math.log(u_e) - 0.5
        else:
            lue = max(math.log(ul) - A * ul * ul, math.log(ur) - A * ur * ur)
        log_terms.append(delta_decay + math.log(2.0 * A) + lue + log_Neff(ur) + math.log(du))
    decay = 2.0 * A * u_hi - (s - 1.0) * math.sqrt(2.0) / (math.sqrt(2.0) * u_hi + 1.0) - 2.0 / u_hi
    if decay <= 0.5:
        return 1e99
    log_terms.append(delta_decay + math.log(2.0 * A * u_hi) - A * u_hi * u_hi + log_Neff(u_hi) - math.log(decay))
    ml = max(log_terms)
    if ml > 500.0:
        return 1e99
    return math.exp(ml) * sum(math.exp(t - ml) for t in log_terms)


def find_B0_tight(s: int, lam1_sq: float, S_scale: float, da_over_lam1: float, alpha: float = 0.48, target: float = 0.50) -> float:
    """Thm 3.2(1) optimal O(s / lam1^2) Blichfeldt split-cylinder anchor height B_0(j; d_a)."""
    key = (s, lam1_sq, S_scale, da_over_lam1, alpha, target)
    cached = _B0_TIGHT_CACHE.get(key)
    if cached is not None:
        return cached
    w_near_ratio = max(0.5, 1.0 - 1.0 / (4.0 * max(0.25, da_over_lam1)))
    c1 = 0.87
    sp = 0.28
    t_1d_head = sum(2.0 * math.exp(-math.pi * S_scale * ((c1 + k * sp) ** 2 + (c1 + k * sp)) * lam1_sq) for k in range(15))
    x15 = c1 + 15.0 * sp
    step_15 = sp * (2.0 * x15 + sp + 1.0)
    t_1d_tail = (
        2.0 * math.exp(-math.pi * S_scale * (x15 * x15 + x15) * lam1_sq)
        / (1.0 - math.exp(-math.pi * S_scale * step_15 * lam1_sq))
    )
    t_1d = t_1d_head + t_1d_tail
    rem_target = max(1e-4, target - t_1d)

    def total_out(B0: float) -> float:
        log_t1 = s * math.log(2.0) - math.pi * B0 * w_near_ratio * lam1_sq
        t1 = math.exp(log_t1) if log_t1 < 500.0 else 1e99
        t2_bl = _blichfeldt_cyl_tail_split(s, B0, lam1_sq, alpha, S_scale, delta_min_ratio=1.0)
        t2_sh_terms = []
        r_cap = max(25, int(4 * math.sqrt(s) + 12))
        r_last = 2
        for r in range(2, r_cap):
            r_last = r
            lt = s * math.log(2.0 * r) - math.pi * S_scale * lam1_sq * ((r - 1) ** 2) - math.pi * B0 * alpha * alpha * lam1_sq
            t2_sh_terms.append(lt)
            if r > 5 and lt < max(t2_sh_terms) - 50.0:
                break
        # Closed-form geometric upper bound on remaining r > r_last (step ratio <= exp(s/r_last - pi*S*lam1_sq*(2*r_last-1)))
        log_step = s / float(r_last) - math.pi * S_scale * lam1_sq * float(2 * r_last - 1)
        if log_step < -1e-6:
            lt_tail = t2_sh_terms[-1] + log_step - math.log(1.0 - math.exp(log_step))
            t2_sh_terms.append(lt_tail)
        m2 = max(t2_sh_terms)
        t2_sh = math.exp(m2) * sum(math.exp(t - m2) for t in t2_sh_terms) if m2 < 500.0 else 1e99
        return t1 + min(t2_bl, t2_sh)

    lo, hi = 0.25, 3.0 * s / lam1_sq + 30.0
    while total_out(hi) > rem_target:
        hi *= 2.0
    for _ in range(34):
        mid = 0.5 * (lo + hi)
        if total_out(mid) <= rem_target:
            hi = mid
        else:
            lo = mid
    _B0_TIGHT_CACHE[key] = hi
    return hi


def find_B0_zero_coset(s: int, lam1_sq: float, S_scale: float, target: float = 0.05) -> float:
    """Exact Blichfeldt anchor height for the zero coset a = 0 under Y-metric."""
    key = (s, lam1_sq, S_scale, target)
    cached = _B0Z_TIGHT_CACHE.get(key)
    if cached is not None:
        return cached
    lo, hi = 0.0, 2.0 * s / lam1_sq + 20.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        lp = blichfeldt_rho_upper(s, 1.0 / math.sqrt((S_scale + mid) * lam1_sq))
        tail = (2.0 ** lp) - 1.0 if lp < 50.0 else 1e99
        if tail <= target:
            hi = mid
        else:
            lo = mid
    res = max(0.25, hi)
    _B0Z_TIGHT_CACHE[key] = res
    return res


def exact_tight_level_Qpt(s: int, j: int, M: int, K: float, J: int, K_Y: float, lam1_sq: float, tau_min: float = 1.0) -> float:
    """Thm 3.2(1) + Thm 3.2(2) hyperbolic subinterval Mobius-Polya-Cartan bound Q_pt(j)."""
    if (
        not all(math.isfinite(float(x)) for x in (K, K_Y, lam1_sq, tau_min))
        or s < 1 or j < 0 or M < 1 or J < 1 or K < 0.0 or K_Y < 0.0 or lam1_sq <= 0.0 or tau_min <= 0.0
    ):
        raise ValueError(
            f"Invalid domain parameters: s={s}, j={j}, M={M}, K={K}, J={J}, K_Y={K_Y}, lam1_sq={lam1_sq}, tau_min={tau_min}"
        )
    if j > 1000:
        raise OverflowError(f"Level j={j} exceeds IEEE float64 exponent range for 2^j")
    qkey = (s, j, M, float(K), J, K_Y, lam1_sq, tau_min)
    qval_c = _QPT_TIGHT_CACHE.get(qkey)
    if qval_c is not None:
        return qval_c
    sc = math.ldexp(1.0, j)
    S_tot = sc * tau_min
    ln_inv_eta = s * math.log(2.0) + math.log(
        max(10.0, 1250.0 * M * M * (K + 1.0) * J * (2.0 * math.sqrt(2.0 * s) + 6.0) * math.sqrt(s))
    )

    def eval_for_coset(B0: float, da_r: float, c_anchor: float) -> float:
        best_q = 1e99
        u_cands = [S_tot * f for f in (0.15, 0.30, 0.50, 0.65, 0.75, 0.82, 0.88)]
        if S_tot > 4.0:
            u_cands += [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, min(0.5 * S_tot, B0)]
        for u in u_cands:
            if u <= 0.0 or u >= 0.95 * S_tot:
                continue
            lE_strip = _cached_shell_log2_E(s, (S_tot - u) * lam1_sq)
            ln_M_over_c = lE_strip * math.log(2.0) + math.pi * u * da_r * lam1_sq + math.log(1.0 / c_anchor)
            q = B0 / (2.0 * u)
            r_j = math.sqrt((0.25 + q * q) / (0.25 + (q + 1.0) ** 2))
            one_minus_r = 1.0 - r_j
            n_int = math.ceil(sc / (16.0 * u))
            qp1_sq = (q + 1.0) ** 2
            dydt_over_sc = ((2.0 * q + 1.0) * (qp1_sq - 0.25)) / (2.0 * u * ((qp1_sq + 0.25) ** 2))
            c_part = n_int * (4.0 / (sc * dydt_over_sc))
            ln_hyp_arg = math.log(max(2.0, (6.0 / (q + 1.0)) * c_part)) + ln_inv_eta
            best_th = 1e99
            for th in (0.75, 0.85, 0.90, 0.94, 0.97, 0.985):
                f_in = (1.0 / th) * (math.log(2.0) + ln_hyp_arg)
                f_out = (1.0 / th) * math.log((1.0 + th) / (1.0 - th))
                f_all = max(2.0, f_out, f_in)
                if f_all < best_th:
                    best_th = f_all
            q_val = (best_th / one_minus_r) * ln_M_over_c / math.log(2.0)
            if q_val < best_q:
                best_q = q_val
        return best_q

    da_grid = sorted(set([0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0, min(K_Y, 0.5 * K_Y), K_Y]))
    da_grid = [x for x in da_grid if x <= K_Y + 1e-9]
    worst_Qpt = eval_for_coset(find_B0_zero_coset(s, lam1_sq, S_tot, 0.05), 0.0, 0.95)
    for da_r in da_grid:
        B0 = find_B0_tight(s, lam1_sq, S_tot, da_r, alpha=0.48, target=0.50)
        q_val = eval_for_coset(B0, da_r, 1.50)
        if q_val > worst_Qpt:
            worst_Qpt = q_val
    _QPT_TIGHT_CACHE[qkey] = worst_Qpt
    return worst_Qpt


def tight_cartan_inner_bits(
    s: int,
    B_prec: float,
    kappa_mode: str,
    extra_calls_bits: float = 0.0,
    K_Y_mult: float = 0.5,
    W_inv_eta: float = 16.0,
    return_info: bool = False,
):
    """Exact audited Sec. 3-4 inner rank-s complex Riemann theta bit-ops (Thm 3.2(1) + Thm 3.2(2) + Thm 4.1).

    Includes honest 1-FFT circle walk (5.56x) + multipoint ray walk (11.11x) at P_ray_j = 3*Qc_j + 3*lE_j + 64,
    factored exp precomputation at P_exp_j = P_j + J + ceil(log2(max(1, K_Y_eff))),
    and inward-FFT Parseval loss (+ log2(d_j) + 4).
    """
    eta = 1.0 / W_inv_eta
    K_Y = K_Y_mult * s
    lam1_base = math.sqrt(3.0) / 2.0
    if kappa_mode == "k2":
        delta_Y = 1.0 / (16.0 * K_Y)
        lam1_eff = (1.0 - delta_Y) * lam1_base
        K_Y_eff = K_Y * (1.0 + delta_Y) / (1.0 - delta_Y)
    elif kappa_mode == "k3":
        lam1_eff = lam1_base
        K_Y_eff = K_Y
    else:
        raise ValueError(kappa_mode)

    delta_an = 0.10
    R_an = (1.0 - delta_an) / eta
    r_0 = 1.08
    r_max = min(2.08, max(r_0 + 0.45, 0.30 * R_an))
    Delta_R = r_max - r_0
    rho_cut = min(r_max + 0.5, 0.70 * R_an)
    D_max = max(r_max, rho_cut - r_0)
    delta_avoid = 0.10
    c_markov = 1.25 / (1.0 - delta_avoid)
    ln_R_over_rho = math.log(R_an / rho_cut)
    C_harn = (R_an + r_max) / (R_an - r_max)
    C_out = math.log((R_an * R_an - rho_cut * r_max) / (R_an * (rho_cut - r_max))) / ln_R_over_rho
    const_in = math.log((R_an * R_an + rho_cut * r_max) / (R_an * D_max))
    rate_alias = math.log2(R_an / r_max)
    alias_pad = math.log2(R_an / (R_an - r_max))

    M = math.ceil((B_prec + _cached_shell_log2_E(s, 0.5 * lam1_eff)) / math.log2(2.0 + math.sqrt(3.0)))
    M += M % 2

    P_init = B_prec
    J = max(4, 3 * s if kappa_mode == "k2" else 8)
    for _ in range(7):
        if kappa_mode == "k3":
            J = max(4, math.ceil(math.log2(max(2.0, s + P_init))) + 2)
        else:
            J = 3 * s + math.ceil(math.log2(
                max(16.0, 500.0 * (P_init + s + 4.0) * K_Y * (2.0 * math.sqrt(2.0 * s) + 6.0) * M * M / lam1_base)
            ))
        K = max(4, math.ceil(J * math.log(2.0) / (-math.log(1.0 - eta))))
        if kappa_mode == "k2":
            J_active = max(1, J - max(0, math.floor(math.log2(max(1.0, (P_init + s) / (s + 6.0)))) - 2))
        else:
            J_active = J

        Qpts, lEs = [], []
        for j in range(min(J_active, 10)):
            Qpt = exact_tight_level_Qpt(s, j, M, K, J, K_Y=K_Y_eff, lam1_sq=lam1_eff, tau_min=1.0 / (1.0 - eta))
            lE_an = _cached_shell_log2_E(s, (1 << min(j, 25)) * (delta_an / (1.0 - eta)) * lam1_eff)
            Qpts.append(Qpt)
            lEs.append(lE_an)
        if J_active > 10:
            Qpt10 = exact_tight_level_Qpt(s, 10, M, K, J, K_Y=K_Y_eff, lam1_sq=lam1_eff, tau_min=1.0 / (1.0 - eta))
            lE10_an = _cached_shell_log2_E(s, (1 << 10) * (delta_an / (1.0 - eta)) * lam1_eff)
            for _j in range(10, J_active):
                Qpts.append(Qpt10)
                lEs.append(lE10_an)
        weights = [Qpts[j] + lEs[j] for j in range(J_active)]
        W_tot = sum(weights)
        Qcs, Nas, Ljs, losses = [], [], [], []
        for j in range(J_active):
            L_j = Delta_R * (weights[j] / W_tot)
            C_in = (const_in + c_markov * math.log(2.0 * math.e * D_max / L_j)) / ln_R_over_rho
            C_circ = max(C_harn, C_out, C_in)
            Qc = C_circ * (Qpts[j] + lEs[j])
            Na = (Qpts[j] + lEs[j]) * math.log(2.0) / ln_R_over_rho
            Qcs.append(Qc)
            Nas.append(Na)
            Ljs.append(L_j)
            d_j_est = max(16, math.ceil((P_init + 2.0 * lEs[j] + alias_pad) / rate_alias))
            losses.append(Qc + s + lEs[j] + math.log2(max(2.0, float(d_j_est))) + 4.0)
        for _j in range(J_active, J):
            Qcs.append(1.0)
            Nas.append(0.0)
            d_j_est = max(16, math.ceil((P_init + 2.0 * lEs[-1] + alias_pad) / rate_alias))
            losses.append(1.0 + s + s + math.log2(max(2.0, float(d_j_est))) + 4.0)
        P_init = B_prec + sum(losses)

    step_bits = -math.log2(1.0 - eta)
    cum_loss = [0.0] * (J + 1)
    for j in range(J):
        cum_loss[j + 1] = cum_loss[j] + losses[j]
    work_3a_22s = 0.0
    work_3a_2s = 0.0
    work_3b_2s = 0.0
    base_early = Qpts[0] + 32.0
    exp_prec_pad = J + math.ceil(math.log2(max(1.0, K_Y_eff)))
    p_good_r = 0.18
    p_good_theta = 0.50
    for j in range(J):
        if j == 0:
            cnt_early = max(0, K - 1)
        else:
            m_first = max(0, math.floor((j - 1.0) / step_bits))
            while m_first > 0 and math.ceil(m_first * step_bits) >= j:
                m_first -= 1
            while m_first < K - 1 and math.ceil((m_first + 1) * step_bits) < j:
                m_first += 1
            cnt_early = max(0, (K - 1) - m_first)
        lE_j = lEs[min(j, len(lEs) - 1)]
        Qc_j = Qcs[j]
        Qpt_j = Qpts[j] if j < len(Qpts) else 1.0
        Na_j = Nas[j]
        P_ray_j = max(64.0, 3.0 * Qc_j + 3.0 * lE_j + 64.0)
        mul_cost_ray = P_ray_j * math.log2(max(4.0, P_ray_j))
        d_loc_j = max(
            16.0,
            float(math.ceil((P_ray_j + 2.0 * lE_j + alias_pad) / rate_alias)),
            float(math.ceil(P_ray_j)),
        )
        circ_steps_j = 0.0 if j >= J_active else (8.0 * math.pi * r_max * Na_j) / (delta_avoid * Ljs[j])
        N_circ_j = float(1 << math.ceil(math.log2(max(16.0, circ_steps_j, d_loc_j))))
        circ_ops = (1.0 / p_good_r) * (8.0 * N_circ_j * math.log2(N_circ_j) + 16.0 * N_circ_j)
        ray_steps_j = max(16.0, 20.0 * (Qpt_j + Na_j))
        ray_ops = (1.0 / (p_good_r * p_good_theta)) * (
            8.0 * ray_steps_j * d_loc_j * (math.log2(d_loc_j) ** 2) + 16.0 * ray_steps_j
        )
        b3_one = (circ_ops + ray_ops) * mul_cost_ray
        for mult_cnt, base_m in ((cnt_early, base_early), (1, B_prec)):
            if mult_cnt <= 0:
                continue
            P_j = base_m + cum_loss[j + 1]
            d_j = max(16, math.ceil((P_j + 2.0 * lE_j + alias_pad) / rate_alias))
            mul_cost_Pj = P_j * math.log2(max(4.0, P_j))
            P_exp_j = P_j + exp_prec_pad
            mul_cost_exp_j = P_exp_j * math.log2(max(4.0, P_exp_j))
            work_3a_22s += mult_cnt * (8.0 * d_j) * mul_cost_Pj
            work_3a_2s += mult_cnt * (
                (16.0 * d_j * math.log2(max(4.0, P_exp_j)) + 8.0 * d_j) * mul_cost_exp_j
                + (8.0 * d_j * math.log2(max(4.0, 2.0 * d_j)) + 16.0 * d_j) * mul_cost_Pj
            )
            work_3b_2s += mult_cnt * b3_one

    if kappa_mode == "k3":
        stage0 = 2.0 * s + extra_calls_bits + TIE_OVERHEAD_BITS + bitops_mv13(s, B_prec)
        stage1a = 3.0 * s + extra_calls_bits + 2.0 + 2.0 * math.log2(s) + math.log2(B_prec) + math.log2(math.log2(B_prec))
        stage1b = 2.0 * s + extra_calls_bits + 2.0 * math.log2(s) + math.log2(P_init) + math.log2(math.log2(P_init))
        prep = log2_add(log2_add(stage0, stage1a), stage1b)
    else:
        P_mv = max(B_prec, 6.0 * s + 64.0)
        stage0 = math.log2(M) + 2.0 * s + extra_calls_bits + TIE_OVERHEAD_BITS + bitops_mv13(s, P_mv)
        stage1 = math.log2(M) + 2.0 * s + extra_calls_bits + 2.0 + 2.0 * math.log2(s) + math.log2(P_mv) + math.log2(math.log2(P_mv))
        prep = log2_add(stage0, stage1)

    stage3a = log2_add(
        2.0 * s + extra_calls_bits + math.log2(M) + math.log2(work_3a_22s),
        1.0 * s + extra_calls_bits + math.log2(M) + math.log2(work_3a_2s),
    )
    stage3b = 1.0 * s + extra_calls_bits + math.log2(M) + math.log2(work_3b_2s)
    tot = log2_add(prep, log2_add(stage3a, stage3b))
    if return_info:
        return tot, dict(
            Q0=Qpts[0],
            Qc0=Qcs[0],
            ratio=Qcs[0] / Qpts[0],
            Q10=Qpts[min(10, len(Qpts) - 1)],
            P_init=P_init,
            J=J,
            K=K,
            M=M,
            s3a=stage3a,
            s3b=stage3b,
            prep=prep,
            R_an=R_an,
        )
    return tot


def solve_wider_disk_factored_node(da, top_eval_fn, J, W_inv_eta=16.0, d_ord=18, N_fft=32, return_stats=False):
    """Thm 4.1 W=16 wider-disk non-uniform inward-shrinking Circle-Cauchy-FFT with ZERO-exp ldexp doubling."""
    N2 = len(da)
    eta = 1.0 / W_inv_eta
    ratio = 1.0 - eta
    K_steps = max(1, math.ceil(J * math.log(2.0) / (-math.log(ratio))))
    taus = [ratio ** (m - K_steps) for m in range(K_steps + 1)]
    tau_0 = taus[0]
    assert (1 << J) - 1e-9 <= tau_0 <= (1 << J) / ratio + 1e-9
    assert abs(taus[-2] - 1.0 / ratio) < 1e-12 and abs(taus[-1] - 1.0) < 1e-15

    r_0, r_max = 1.08, 2.08
    weights = [1.0 + 4.0 / (1.0 + j) for j in range(max(1, J))]
    W_tot = sum(weights)
    r_out = [r_0]
    for j in range(J):
        r_out.append(r_out[-1] + (r_max - r_0) * (weights[j] / W_tot))
    assert abs(r_out[-1] - r_max) < 1e-12

    for a in range(N2):
        for c in range(N2):
            raw_gap_init = float(da[c] + da[c ^ a] - da[a])
            if raw_gap_init < -1e-11:
                raise ValueError(f"Negative coset gap detected: da[{c}]+da[{c^a}]-da[{a}]={raw_gap_init}")

    SHIFT = 128
    SCALE = 1 << SHIFT
    MASK = SCALE - 1
    INV_SCALE = math.ldexp(1.0, -SHIFT)
    TWO_PI = 2.0 * math.pi
    old_prec = getcontext().prec
    try:
        getcontext().prec = max(80, old_prec)
        SCALE_D = Decimal(SCALE)
        # Use ceiling quantization + exact subadditive projection so da_fixed[c] + da_fixed[c^a] >= da_fixed[a]
        # holds identically for EVERY valid zero-gap or positive-gap input (including da = [0, 0.49/S, 0.49/S, 0.98/S]).
        # Because re_fac[q] <= 0 and floor(A/S) + floor(B/S) <= floor((A+B)/S) <= floor(C/S) whenever A+B <= C,
        # this mathematically guarantees de_int = e_c[q] + e_ca[q] - e_a[q] <= 0 universally.
        da_fixed = [
            int(((d_val if isinstance(d_val, Decimal) else Decimal(repr(d_val))) * SCALE_D).to_integral_value(rounding="ROUND_CEILING"))
            for d_val in da
        ]
    finally:
        getcontext().prec = old_prec
    changed_sub = True
    while changed_sub:
        changed_sub = False
        for a in range(N2):
            da_fa = da_fixed[a]
            for c in range(1, N2):
                s_pair = da_fixed[c] + da_fixed[c ^ a]
                if s_pair < da_fa:
                    da_fa = s_pair
                    da_fixed[a] = s_pair
                    changed_sub = True

    ang_out = [2.0 * math.pi * q / N_fft for q in range(N_fft)]
    unit_out = [cmath.exp(1j * th) for th in ang_out]
    h_out_all = [[r_out[j] * u for u in unit_out] for j in range(J + 1)]
    inv_N = 1.0 / N_fft
    half_N = N_fft >> 1
    mask_N = N_fft - 1
    d_G = min(N_fft // 2, 20)
    theta_cands_wd = (0.0, 0.618, 1.37, 2.21, 3.14159, 4.19, 5.11)
    ray_fracs = [m / 8.0 for m in range(1, 9)]
    lvl_pre = []
    for j in range(J):
        r_hi, r_lo = r_out[j + 1], r_out[j]
        inv_r_hi = 1.0 / r_hi
        ratio_in = r_lo * inv_r_hi
        g_scales = [inv_N * (inv_r_hi ** k) for k in range(d_G)]
        lo_scales = [ratio_in ** k for k in range(d_ord)]
        one_scales = [inv_N * (inv_r_hi ** k) for k in range(d_ord)]
        ray_pos = [r_hi * f for f in ray_fracs]
        ray_neg = [-r_hi * f for f in ray_fracs]
        lvl_pre.append((r_hi, r_lo, g_scales, lo_scales, one_scales, ray_pos, ray_neg))

    def fast_circle_sqrt(G_circ, sign0, pre_j):
        r_hi, r_lo, g_scales, lo_scales, one_scales, ray_pos, ray_neg = pre_j
        G_fft = fft_radix2(G_circ, inverse=False)
        G_poly = [G_fft[k] * g_scales[k] for k in range(d_G)]
        s0r, s0i = sign0.real, sign0.imag
        s0_2 = s0r * s0r + s0i * s0i
        for q_start, ray in ((0, ray_pos), (half_N, ray_neg)):
            cr, ci = s0r, s0i
            ac2 = s0_2
            min_m2 = ac2
            ok = True
            for hp in ray:
                r1 = cmath.sqrt(ps_eval(G_poly, hp))
                rr, ri = r1.real, r1.imag
                ar2 = rr * rr + ri * ri
                if ar2 < 1e-22:
                    ok = False
                    break
                if rr * cr + ri * ci < 0.0:
                    rr, ri = -rr, -ri
                dr = rr - cr
                di = ri - ci
                mx2 = ac2 if ac2 >= ar2 else ar2
                if dr * dr + di * di >= 0.2025 * mx2:
                    ok = False
                    break
                cr, ci, ac2 = rr, ri, ar2
                if ac2 < min_m2:
                    min_m2 = ac2
            if not ok:
                continue
            vals = [0j] * N_fft
            vals[q_start] = complex(cr, ci)
            for step in range(1, N_fft + 1):
                q = (q_start + step) & mask_N
                r1 = cmath.sqrt(G_circ[q])
                rr, ri = r1.real, r1.imag
                ar2 = rr * rr + ri * ri
                if ar2 < 1e-22:
                    ok = False
                    break
                if rr * cr + ri * ci < 0.0:
                    rr, ri = -rr, -ri
                dr = rr - cr
                di = ri - ci
                mx2 = ac2 if ac2 >= ar2 else ar2
                if dr * dr + di * di >= 0.2025 * mx2:
                    ok = False
                    break
                cr, ci, ac2 = rr, ri, ar2
                if step < N_fft:
                    vals[q] = complex(cr, ci)
                if ac2 < min_m2:
                    min_m2 = ac2
            if not ok:
                continue
            v0 = vals[q_start]
            dr0 = cr - v0.real
            di0 = ci - v0.imag
            if dr0 * dr0 + di0 * di0 > 1e-12 * (v0.real * v0.real + v0.imag * v0.imag):
                continue
            f_fft = fft_radix2(vals, inverse=False)
            d0 = f_fft[0] * inv_N - sign0
            if d0.real * d0.real + d0.imag * d0.imag < 0.0625 * s0_2:
                modes_lo = [0j] * N_fft
                val_at_1 = 0j
                for k in range(d_ord):
                    fk = f_fft[k]
                    modes_lo[k] = fk * lo_scales[k]
                    val_at_1 += fk * one_scales[k]
                return fft_radix2(modes_lo, inverse=True), val_at_1, math.sqrt(min_m2)
        eval_G = lambda h, gp=G_poly: ps_eval(gp, h)
        r_cands = (r_hi, 0.75 * r_hi + 0.25 * r_lo, 0.5 * (r_hi + r_lo), 0.25 * r_hi + 0.75 * r_lo, r_lo)
        f_poly, r_star, _, min_m = circle_cauchy_sqrt_extract(
            eval_G, sign0, d_ord, r_cand_list=r_cands, theta_cand_list=theta_cands_wd, N_fft=N_fft, neg_tol=1e-6
        )
        assert r_lo - 1e-12 <= r_star <= r_hi + 1e-12
        modes_lo = [0j] * N_fft
        rp_lo = float(N_fft)
        for k in range(d_ord):
            modes_lo[k] = f_poly[k] * rp_lo
            rp_lo *= r_lo
        return fft_radix2(modes_lo, inverse=True), ps_eval(f_poly, 1.0), min_m

    max_de_int = -10 ** 9
    # Precompute 128-bit fixed-point unit-circle factors ONCE before the step loop (ZERO Decimal in inner loops!).
    # Note: dt = -eta * t_cur, so:
    #   re_fac(j, q) = -pi/ln(2) * 2^{j+1} * t_cur * (1 - eta * h_re[j+1][q])
    #   im_fac(j, q) = -2^j * (-eta * t_cur * h_im[j+1][q]) = +2^j * eta * t_cur * h_im[j+1][q]
    try:
        getcontext().prec = max(80, old_prec)
        eta_d = Decimal(repr(eta))
        re_unit_fix = [
            [
                int((-_PI_OVER_LN2_DEC * (D1 - eta_d * Decimal(repr(h_out_all[j][q].real))) * SCALE_D).to_integral_value())
                for q in range(half_N + 1)
            ]
            for j in range(J + 1)
        ]
        im_unit_fix = [
            [
                int((eta_d * Decimal(repr(h_out_all[j][q].imag)) * SCALE_D).to_integral_value())
                for q in range(half_N + 1)
            ]
            for j in range(J + 1)
        ]
        # Precompute t_cur fixed-point values once per step (strictly O(2^s) space: gaps computed on the fly)
        t_cur_fix_all = [int((Decimal(repr(taus[m])) * SCALE_D).to_integral_value()) for m in range(len(taus) - 1)]
    finally:
        getcontext().prec = old_prec

    hints = [top_eval_fn(j, tau_0) for j in range(J + 1)]
    for step_idx in range(len(taus) - 1):
        t_cur = taus[step_idx]
        t_nxt = taus[step_idx + 1]
        dt = t_nxt - t_cur
        t_cur_fix = t_cur_fix_all[step_idx]
        j_top = min(J, max(0, math.ceil(J - math.log2(max(1.0, t_nxt))) + 1))
        nxt_hints = [None] * (J + 1)
        for j in range(j_top, J + 1):
            nxt_hints[j] = top_eval_fn(j, t_nxt)
        h_top = h_out_all[j_top]
        top_v0 = top_eval_fn(j_top, t_cur + dt * h_top[0])
        top_v1 = top_eval_fn(j_top, t_cur + dt * h_top[half_N])
        if top_v0 == top_v1:
            cur_circ = [[top_v0[a]] * N_fft for a in range(N2)]
            cur_const = [True] * N2
        else:
            top_vals = [top_eval_fn(j_top, t_cur + dt * h_top[q]) for q in range(N_fft)]
            cur_circ = [[top_vals[q][a] for q in range(N_fft)] for a in range(N2)]
            cur_const = [False] * N2

        for j in range(j_top - 1, -1, -1):
            sc_next = float(1 << (j + 1))
            r_hi, r_lo = r_out[j + 1], r_out[j]
            min_tau_re = t_cur - r_hi * abs(dt)
            thresh_cut = 18.0 / (sc_next * min_tau_re)

            # Check per-coset whether all active terms are constant with zero gap (exact algebraic identity!)
            need_full = [False] * N2
            any_full = False
            const_roots = [0j] * N2
            for a in range(N2):
                da_a = da[a]
                all_c_const = True
                g0_const = 0j
                for c in range(N2):
                    gap = da[c] + da[c ^ a] - da_a
                    if gap > thresh_cut:
                        continue
                    if (not cur_const[c]) or (not cur_const[c ^ a]) or gap > 1e-13:
                        all_c_const = False
                        break
                    g0_const += cur_circ[c][0] * cur_circ[c ^ a][0]
                if all_c_const:
                    r1 = cmath.sqrt(g0_const)
                    sign0 = hints[j][a]
                    r = r1 if abs(r1 - sign0) <= abs(-r1 - sign0) else -r1
                    if abs(r - sign0) < 0.45 * max(abs(sign0), abs(r)):
                        const_roots[a] = r
                        continue
                need_full[a] = True
                any_full = True

            if not any_full:
                cur_circ = [[const_roots[a]] * N_fft for a in range(N2)]
                cur_const = [True] * N2
                nxt_hints[j] = const_roots
                continue

            # Pure integer fixed-point re_fac & im_fac (half-circle conjugate symmetry, ZERO Decimal!)
            ru_j = re_unit_fix[j + 1]
            iu_j = im_unit_fix[j + 1]
            sh_re = SHIFT - (j + 1)
            sh_im = SHIFT - j
            if sh_re >= 0:
                re_fac = [(ru_j[q] * t_cur_fix) >> sh_re for q in range(half_N + 1)]
            else:
                re_fac = [(ru_j[q] * t_cur_fix) << (-sh_re) for q in range(half_N + 1)]
            if sh_im >= 0:
                im_fac = [(iu_j[q] * t_cur_fix) >> sh_im for q in range(half_N + 1)]
            else:
                im_fac = [(iu_j[q] * t_cur_fix) << (-sh_im) for q in range(half_N + 1)]

            exp_int = [[0] * N_fft for _ in range(N2)]
            H_mant = [[0j] * N_fft for _ in range(N2)]
            inv_E_mant = [[0j] * N_fft for _ in range(N2)]
            for c in range(N2):
                dc_fix = da_fixed[c]
                cc = cur_circ[c]
                ec = exp_int[c]
                hmc = H_mant[c]
                invc = inv_E_mant[c]
                for q in range(half_N + 1):
                    u_fix = (re_fac[q] * dc_fix) >> SHIFT
                    e_i = u_fix >> SHIFT
                    f_fr = (u_fix & MASK) * INV_SCALE
                    m_pos = 2.0 ** f_fr
                    inv_m = 1.0 / m_pos
                    if q == 0 or q == half_N:
                        ec[q] = e_i
                        hmc[q] = cc[q] * m_pos
                        invc[q] = complex(inv_m, 0.0)
                    else:
                        t_fix = (im_fac[q] * dc_fix) >> SHIFT
                        phi_m = TWO_PI * ((t_fix & MASK) * INV_SCALE)
                        ph_pos = cmath.exp(1j * phi_m)
                        ph_conj = ph_pos.conjugate()
                        q_mir = N_fft - q
                        ec[q] = e_i
                        ec[q_mir] = e_i
                        hmc[q] = cc[q] * m_pos * ph_pos
                        hmc[q_mir] = cc[q_mir] * m_pos * ph_conj
                        invc[q] = inv_m * ph_conj
                        invc[q_mir] = inv_m * ph_pos

            nxt_circ = []
            nxt_h_lvl = []
            nxt_const = []
            for a in range(N2):
                if not need_full[a]:
                    r = const_roots[a]
                    nxt_circ.append([r] * N_fft)
                    nxt_h_lvl.append(r)
                    nxt_const.append(True)
                    continue
                G_circ = [0j] * N_fft
                e_a = exp_int[a]
                inv_a = inv_E_mant[a]
                da_a = da[a]
                for c in range(N2):
                    ca = c ^ a
                    if a != 0 and c > ca:
                        continue
                    if da[c] + da[ca] - da_a > thresh_cut:
                        continue
                    e_c = exp_int[c]
                    e_ca = exp_int[ca]
                    hm_c = H_mant[c]
                    hm_ca = H_mant[ca]
                    for q in range(N_fft):
                        de_int = e_c[q] + e_ca[q] - e_a[q]
                        assert de_int <= 0, f"Overflow integer exponent de_int={de_int}!"
                        if de_int > max_de_int:
                            max_de_int = de_int
                        if de_int > -80:
                            prod_c = hm_c[q] * hm_ca[q] * inv_a[q]
                            G_circ[q] += complex(
                                math.ldexp(prod_c.real, de_int),
                                math.ldexp(prod_c.imag, de_int),
                            )
                if a != 0:
                    G_circ = [2.0 * v for v in G_circ]
                f_vals_lo, f_at_1, _ = fast_circle_sqrt(G_circ, hints[j][a], lvl_pre[j])
                nxt_circ.append(f_vals_lo)
                nxt_h_lvl.append(f_at_1)
                nxt_const.append(False)
            cur_circ = nxt_circ
            cur_const = nxt_const
            nxt_hints[j] = nxt_h_lvl
        hints = nxt_hints

    out = [hints[0][a] * math.exp(-math.pi * float(da[a])) for a in range(N2)]
    if return_stats:
        return out, max_de_int
    return out


# ==============================================================================
# Section 3: Composed Sec. 3 + Sec. 3-4 100%-Unconditional Evaluator (ZERO K_Y, ZERO lam1!)
# ==============================================================================

def _blichfeldt_cyl_tail_wunit(
    s: int,
    B0: float,
    mu_sq: float,
    alpha: float,
    S_scale: float,
    delta_Y: float,
    rho_start: float,
) -> float:
    """100%-unconditional Blichfeldt (1929) (s-1)-dim cylinder packing tail under W_unit:
    Uses Sec. 3.scale_flattened_exact_lam1_preservation (lam1(W_unit) = mu) for exact Blichfeldt
    separation in W_unit-space AND Sec. 3.perturbed_metric_excess_transfer
    v^T W_unit v <= Delta_v(Y_k) / (1 - delta_Y) + ((1 + delta_Y)/(1 - delta_Y)) * (s/4) * mu^2
    for the longitudinal slice bound (ZERO K_Y, ZERO lam1(Y) dependence!)."""
    log_om_ratio = math.lgamma(0.5 * s + 1.0) - 0.5 * math.log(math.pi) - math.lgamma(0.5 * (s + 1.0))
    A = math.pi * B0 * mu_sq
    inv_piS = 1.0 / (math.pi * S_scale * mu_sq)
    delta_decay = -math.pi * S_scale * mu_sq * rho_start
    c_ratio_sq = (rho_start + inv_piS) / (1.0 - delta_Y) + ((1.0 + delta_Y) / (1.0 - delta_Y)) * (0.25 * s)
    c_factor = math.sqrt(2.0) * math.sqrt(c_ratio_sq) + 1.0
    log_const = delta_decay + math.log(s + 2.0) + log_om_ratio + math.log(c_factor)

    u_pk = max(alpha, math.sqrt((s + 2.0) / (2.0 * A)))
    u_hi = max(u_pk + 6.0 / math.sqrt(A), alpha + 6.0 / math.sqrt(A))
    steps = 80
    du = (u_hi - alpha) / steps
    u_e = 1.0 / math.sqrt(2.0 * A)
    log_terms = []
    for k in range(steps):
        ul = alpha + k * du
        ur = ul + du
        if ul <= u_e <= ur:
            lue = math.log(u_e) - 0.5
        else:
            lue = max(math.log(ul) - A * ul * ul, math.log(ur) - A * ur * ur)
        log_terms.append(
            math.log(2.0 * A) + lue + log_const + (s - 1.0) * math.log(math.sqrt(2.0) * ur + 1.0) + math.log(du)
        )
    decay = 2.0 * A * u_hi - (s - 1.0) * math.sqrt(2.0) / (math.sqrt(2.0) * u_hi + 1.0) - 1.0 / u_hi
    if decay <= 0.5:
        return 1e99
    log_terms.append(
        math.log(2.0 * A * u_hi) - A * u_hi * u_hi + log_const
        + (s - 1.0) * math.log(math.sqrt(2.0) * u_hi + 1.0) - math.log(decay)
    )
    ml = max(log_terms)
    if ml > 500.0:
        return 1e99
    return math.exp(ml) * sum(math.exp(t - ml) for t in log_terms)


def find_B0_wunit(
    s: int,
    mu_sq: float,
    S_scale: float,
    delta_Y: float,
    alpha: float = 4.0 / 9.0,
    c_anchor: float = 1.39,
) -> float:
    """100%-unconditional O(s) Blichfeldt split-cylinder anchor height under Sec. 3's W_unit metric.

    At alpha = 4/9 (Lean-proved Sec. 3.perturbed_cylinder_robust_gap with 2*delta_Y*C_s' < (1/32)*mu^2 < (1/9)*mu^2)
    and c_anchor = 1.39 (< 1.3902 for all s >= 1):
      - Inside cylinder (w_v <= alpha*mu): ZERO |gamma|<=1 vectors; |gamma|>1 telescoping sum <= t_1d.
      - Set A (w_v > alpha*mu, Delta_v(Y_k) < lam1^2(Y_k)): at most 2^s - 2 vectors (Thm 2.2);
        each has EITHER Delta < rho_near*mu^2 (forcing w_v > alpha_near*mu, where alpha_near=0.48 for k2
        and 0.50 for k3 by Sec. 3.perturbed_cylinder_robust_gap since 1/32 < 1/25 = 1 - 2*0.48),
        OR Delta >= rho_near*mu^2 (and w_v > alpha*mu).
      - Set B (w_v > alpha*mu, Delta_v(Y_k) >= lam1^2(Y_k) >= (1 - delta_Y)*mu^2):
        strictly bounded by min(Blichfeldt W_unit cylinder tail, Thm 2.2 shell r >= 2).
    """
    key = (s, mu_sq, S_scale, delta_Y, alpha, c_anchor)
    cached = _B0_WUNIT_CACHE.get(key)
    if cached is not None:
        return cached
    Cs_over_mu2 = ((1.0 + delta_Y) / (1.0 - delta_Y)) * (0.25 * s)
    rho_near = (1.0 - delta_Y) - 2.0 * delta_Y * (1.0 - delta_Y) * Cs_over_mu2
    alpha_near = 0.48 if delta_Y > 0.0 else 0.50
    dk = (1.0 - delta_Y) * (1.0 - 2.0 * alpha)
    t_1d = 2.0 * math.exp(-math.pi * S_scale * mu_sq * rho_near) / (1.0 - math.exp(-math.pi * S_scale * mu_sq * dk))
    target_out = 2.0 - c_anchor - t_1d
    assert target_out > 1e-4, f"Insufficient anchor margin at s={s}, alpha={alpha}, c_anchor={c_anchor}: target_out={target_out}"
    lam1_eff = (1.0 - delta_Y) * mu_sq

    def total_out(B0: float) -> float:
        lt1_a = s * math.log(2.0) - math.pi * B0 * (alpha_near * alpha_near) * mu_sq
        lt1_b = s * math.log(2.0) - math.pi * S_scale * mu_sq * rho_near - math.pi * B0 * (alpha * alpha) * mu_sq
        lt1 = max(lt1_a, lt1_b)
        t1 = math.exp(lt1) if lt1 < 500.0 else 1e99
        t2_bl = _blichfeldt_cyl_tail_wunit(s, B0, mu_sq, alpha, S_scale, delta_Y, 1.0 - delta_Y)
        t2_sh_terms = []
        for r in range(2, max(25, int(4 * math.sqrt(s) + 12))):
            lt = s * math.log(2.0 * r) - math.pi * S_scale * lam1_eff * ((r - 1) ** 2) - math.pi * B0 * alpha * alpha * mu_sq
            t2_sh_terms.append(lt)
            if r > 5 and lt < max(t2_sh_terms) - 50.0:
                break
        m2 = max(t2_sh_terms)
        t2_sh = math.exp(m2) * sum(math.exp(t - m2) for t in t2_sh_terms) if m2 < 500.0 else 1e99
        return t1 + min(t2_bl, t2_sh)

    lo, hi = 0.25, 4.0 * s / mu_sq + 30.0
    while total_out(hi) > target_out:
        hi *= 2.0
    for _ in range(34):
        mid = 0.5 * (lo + hi)
        if total_out(mid) <= target_out:
            hi = mid
        else:
            lo = mid
    _B0_WUNIT_CACHE[key] = hi
    return hi


def find_B0_zero_wunit(s: int, mu_sq: float, S_scale: float, delta_Y: float, target: float = 0.05) -> float:
    """Exact Blichfeldt anchor height for the zero coset a = 0 under W_unit (Y_k >= (1 - delta_Y) W_unit)."""
    key = (s, mu_sq, S_scale, delta_Y, target)
    cached = _B0Z_WUNIT_CACHE.get(key)
    if cached is not None:
        return cached
    lo, hi = 0.0, 2.0 * s / mu_sq + 20.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        lp = blichfeldt_rho_upper(s, 1.0 / math.sqrt((S_scale * (1.0 - delta_Y) + mid) * mu_sq))
        tail = (2.0 ** lp) - 1.0 if lp < 50.0 else 1e99
        if tail <= target:
            hi = mid
        else:
            lo = mid
    res = max(0.25, hi)
    _B0Z_WUNIT_CACHE[key] = res
    return res


def exact_wunit_tight_level_Qpt(
    s: int,
    j: int,
    M: int,
    K: float,
    J: int,
    delta_Y: float,
    mu_sq: float = math.sqrt(3.0) / 2.0,
    tau_min: float = 16.0 / 15.0,
    alpha: float = 4.0 / 9.0,
    c_anchor: float = 1.39,
) -> float:
    """100%-unconditional composed Sec. 3 + Sec. 3-4 global 2^s-coset Cartan bound Q_pt(j) (ZERO K_Y, ZERO lam1).

    Combines:
      - Sec. 3 unit-capped metric W_unit (K_W <= s/4, lam1^2(W_unit) = mu^2 = sqrt(3)/2,
        perturbed Abel strip transfer v^T W_unit v <= Delta_v(Y_k)/(1 - delta_Y) + ((1+delta_Y)/(1-delta_Y))*(s/4)*mu^2);
      - Sec. 3-4 Thm 3.2(1) O(s) Blichfeldt cylinder packing on W_unit;
      - Sec. 3-4 Thm 3.2(2) hyperbolic subinterval Mobius-Polya-Cartan with optimal strip depth u in (0, (1 - delta_Y)*S_tot).
    Strictly non-increasing in lam1^2(Y) >= sqrt(3)/2; worst case attained at lam1^2(Y) = mu^2 = sqrt(3)/2.
    """
    qkey = (s, j, M, float(K), J, delta_Y, mu_sq, tau_min, alpha, c_anchor)
    cached = _QPT_WUNIT_CACHE.get(qkey)
    if cached is not None:
        return cached
    sc = math.ldexp(1.0, min(j, 500))  # exact for j <= 500; Q_pt is monotone non-increasing in j
    S_tot = sc * tau_min
    lam1_eff = (1.0 - delta_Y) * mu_sq
    kw_eff = ((1.0 + delta_Y) / (1.0 - delta_Y)) * (0.25 * s)
    ln_inv_eta = s * math.log(2.0) + math.log(
        max(10.0, 1250.0 * M * M * (K + 1.0) * J * (2.0 * math.sqrt(2.0 * s) + 6.0) * math.sqrt(s))
    )

    def eval_coset(B0: float, kw_term: float, c_anc: float) -> float:
        best_q = 1e99
        u_max = (1.0 - delta_Y) * S_tot
        u_cands = [u_max * f for f in (0.15, 0.30, 0.50, 0.65, 0.75, 0.82, 0.88)]
        if u_max > 4.0:
            u_cands += [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, min(0.5 * u_max, B0)]
        for u in u_cands:
            if u <= 0.0 or u >= 0.95 * u_max:
                continue
            S_strip = S_tot - u / (1.0 - delta_Y)
            lE_strip = _cached_shell_log2_E(s, S_strip * lam1_eff)
            ln_M_over_c = lE_strip * math.log(2.0) + math.pi * u * kw_term * mu_sq + math.log(1.0 / c_anc)
            q = B0 / (2.0 * u)
            r_j = math.sqrt((0.25 + q * q) / (0.25 + (q + 1.0) ** 2))
            one_minus_r = 1.0 - r_j
            n_int = math.ceil(sc / (16.0 * u))
            qp1_sq = (q + 1.0) ** 2
            dydt_over_sc = ((2.0 * q + 1.0) * (qp1_sq - 0.25)) / (2.0 * u * ((qp1_sq + 0.25) ** 2))
            c_part = n_int * (4.0 / (sc * dydt_over_sc))
            ln_hyp_arg = math.log(max(2.0, (6.0 / (q + 1.0)) * c_part)) + ln_inv_eta
            best_th = 1e99
            for th in (0.75, 0.85, 0.90, 0.94, 0.97, 0.985):
                f_in = (1.0 / th) * (math.log(2.0) + ln_hyp_arg)
                f_out = (1.0 / th) * math.log((1.0 + th) / (1.0 - th))
                f_all = max(2.0, f_out, f_in)
                if f_all < best_th:
                    best_th = f_all
            q_val = (best_th / one_minus_r) * ln_M_over_c / math.log(2.0)
            if q_val < best_q:
                best_q = q_val
        return best_q

    q_z = eval_coset(find_B0_zero_wunit(s, mu_sq, S_tot, delta_Y, 0.05), 0.0, 0.95)
    q_nz = eval_coset(find_B0_wunit(s, mu_sq, S_tot, delta_Y, alpha=alpha, c_anchor=c_anchor), kw_eff, c_anchor)
    res = max(q_z, q_nz)
    _QPT_WUNIT_CACHE[qkey] = res
    return res


def wunit_uncond_inner_bits(
    s: int,
    B_prec: float,
    kappa_mode: str,
    extra_calls_bits: float = 0.0,
    W_inv_eta: float = 16.0,
    alpha: float = 4.0 / 9.0,
    c_anchor: float = 1.39,
    return_info: bool = False,
):
    """Exact audited Sec. 3 + Sec. 3-4 100%-UNCONDITIONAL inner bit-ops — ZERO K_Y & ZERO lam1 assumption!

    Valid for EVERY Siegel-reduced Omega in F_s with entry bit-length <= B_prec:
      - Unit-capped metric W_unit (K_W <= s/4, lam1^2(W_unit) = mu^2 = sqrt(3)/2, delta_Y = 1/(16*(s+2)) for k2);
      - O(s) Blichfeldt W_unit cylinder anchor (alpha = 4/9, c_anchor = 1.39) + Thm 3.2(2) hyperbolic Mobius-Polya-Cartan;
      - Thm 4.1 wider-disk W = 16 (R_an = 14.4) Gibbs non-uniform Circle-FFT + honest Stage 3b split (5.56x / 11.11x);
      - K_Y-free O(2^s) factored ldexp precomputation at P_exp_j = P_j + J + B_prec + ceil(log2(s));
      - Full two-tier Stage 0/0b/1a/1b preprocessing including Gram-Schmidt L_{W_unit} and P_q = max(P_mv, P_init).
    """
    eta = 1.0 / W_inv_eta
    mu_sq = math.sqrt(3.0) / 2.0
    if kappa_mode == "k2":
        delta_Y = 1.0 / (16.0 * (s + 2.0))
    elif kappa_mode == "k3":
        delta_Y = 0.0
    else:
        raise ValueError(kappa_mode)
    lam1_eff = (1.0 - delta_Y) * mu_sq

    delta_an = 0.10
    R_an = (1.0 - delta_an) / eta
    r_0 = 1.08
    r_max = min(2.08, max(r_0 + 0.45, 0.30 * R_an))
    Delta_R = r_max - r_0
    rho_cut = min(r_max + 0.5, 0.70 * R_an)
    D_max = max(r_max, rho_cut - r_0)
    delta_avoid = 0.10
    c_markov = 1.25 / (1.0 - delta_avoid)
    ln_R_over_rho = math.log(R_an / rho_cut)
    C_harn = (R_an + r_max) / (R_an - r_max)
    C_out = math.log((R_an * R_an - rho_cut * r_max) / (R_an * (rho_cut - r_max))) / ln_R_over_rho
    const_in = math.log((R_an * R_an + rho_cut * r_max) / (R_an * D_max))
    rate_alias = math.log2(R_an / r_max)
    alias_pad = math.log2(R_an / (R_an - r_max))

    log2_E_bern = _cached_shell_log2_E(s, 0.75 * mu_sq) + (math.pi * s * mu_sq) / (16.0 * math.log(2.0))
    M = math.ceil((B_prec + log2_E_bern) / math.log2(2.0 + math.sqrt(3.0)))
    M += M % 2

    P_init = B_prec
    J = max(4, 3 * s if kappa_mode == "k2" else 8)
    for _ in range(7):
        if kappa_mode == "k3":
            J = max(4, math.ceil(math.log2(max(2.0, s + P_init))) + 2)
        else:
            J = 3 * s + math.ceil(math.log2(
                max(16.0, 500.0 * (P_init + s + 4.0) * (s + 2.0) * (2.0 * math.sqrt(2.0 * s) + 6.0) * M * M / mu_sq)
            ))
        K = max(4, math.ceil(J * math.log(2.0) / (-math.log(1.0 - eta))))
        if kappa_mode == "k2":
            J_active = max(1, J - max(0, math.floor(math.log2(max(1.0, (P_init + s) / (s + 6.0)))) - 2))
        else:
            J_active = J

        Qpts, lEs = [], []
        for j in range(min(J_active, 10)):
            Qpt = exact_wunit_tight_level_Qpt(
                s, j, M, K, J, delta_Y=delta_Y, mu_sq=mu_sq, tau_min=1.0 / (1.0 - eta),
                alpha=alpha, c_anchor=c_anchor,
            )
            lE_an = _cached_shell_log2_E(s, (1 << min(j, 25)) * (delta_an / (1.0 - eta)) * lam1_eff)
            Qpts.append(Qpt)
            lEs.append(lE_an)
        if J_active > 10:
            Qpt10 = exact_wunit_tight_level_Qpt(
                s, 10, M, K, J, delta_Y=delta_Y, mu_sq=mu_sq, tau_min=1.0 / (1.0 - eta),
                alpha=alpha, c_anchor=c_anchor,
            )
            lE10_an = _cached_shell_log2_E(s, (1 << 10) * (delta_an / (1.0 - eta)) * lam1_eff)
            for _j in range(10, J_active):
                Qpts.append(Qpt10)
                lEs.append(lE10_an)
        weights = [Qpts[j] + lEs[j] for j in range(J_active)]
        W_tot = sum(weights)
        Qcs, Nas, Ljs, losses = [], [], [], []
        for j in range(J_active):
            L_j = Delta_R * (weights[j] / W_tot)
            C_in = (const_in + c_markov * math.log(2.0 * math.e * D_max / L_j)) / ln_R_over_rho
            C_circ = max(C_harn, C_out, C_in)
            Qc = C_circ * (Qpts[j] + lEs[j])
            Na = (Qpts[j] + lEs[j]) * math.log(2.0) / ln_R_over_rho
            Qcs.append(Qc)
            Nas.append(Na)
            Ljs.append(L_j)
            d_j_est = max(16, math.ceil((P_init + 2.0 * lEs[j] + alias_pad) / rate_alias))
            losses.append(Qc + s + lEs[j] + math.log2(max(2.0, float(d_j_est))) + 4.0)
        for _j in range(J_active, J):
            Qcs.append(1.0)
            Nas.append(0.0)
            d_j_est = max(16, math.ceil((P_init + 2.0 * lEs[-1] + alias_pad) / rate_alias))
            losses.append(1.0 + s + s + math.log2(max(2.0, float(d_j_est))) + 4.0)
        P_init = B_prec + sum(losses)

    step_bits = -math.log2(1.0 - eta)
    cum_loss = [0.0] * (J + 1)
    for j in range(J):
        cum_loss[j + 1] = cum_loss[j] + losses[j]
    work_3a_22s = 0.0
    work_3a_2s = 0.0
    work_3b_2s = 0.0
    base_early = Qpts[0] + 32.0
    # 100% K_Y-free O(2^s) exp precomputation precision pad (covers arbitrary d_max <= s * 2^{B_prec})
    exp_prec_pad = J + B_prec + math.ceil(math.log2(max(2, s)))
    p_good_r = 0.18
    p_good_theta = 0.50
    for j in range(J):
        if j == 0:
            cnt_early = max(0, K - 1)
        else:
            m_first = max(0, math.floor((j - 1.0) / step_bits))
            while m_first > 0 and math.ceil(m_first * step_bits) >= j:
                m_first -= 1
            while m_first < K - 1 and math.ceil((m_first + 1) * step_bits) < j:
                m_first += 1
            cnt_early = max(0, (K - 1) - m_first)
        lE_j = lEs[min(j, len(lEs) - 1)]
        Qc_j = Qcs[j]
        Qpt_j = Qpts[j] if j < len(Qpts) else 1.0
        Na_j = Nas[j]
        P_ray_j = max(64.0, 3.0 * Qc_j + 3.0 * lE_j + 64.0)
        mul_cost_ray = P_ray_j * math.log2(max(4.0, P_ray_j))
        d_loc_j = max(
            16.0,
            float(math.ceil((P_ray_j + 2.0 * lE_j + alias_pad) / rate_alias)),
            float(math.ceil(P_ray_j)),
        )
        circ_steps_j = 0.0 if j >= J_active else (8.0 * math.pi * r_max * Na_j) / (delta_avoid * Ljs[j])
        N_circ_j = float(1 << math.ceil(math.log2(max(16.0, circ_steps_j, d_loc_j))))
        circ_ops = (1.0 / p_good_r) * (8.0 * N_circ_j * math.log2(N_circ_j) + 16.0 * N_circ_j)
        ray_steps_j = max(16.0, 20.0 * (Qpt_j + Na_j))
        ray_ops = (1.0 / (p_good_r * p_good_theta)) * (
            8.0 * ray_steps_j * d_loc_j * (math.log2(d_loc_j) ** 2) + 16.0 * ray_steps_j
        )
        b3_one = (circ_ops + ray_ops) * mul_cost_ray
        for mult_cnt, base_m in ((cnt_early, base_early), (1, B_prec)):
            if mult_cnt <= 0:
                continue
            P_j = base_m + cum_loss[j + 1]
            d_j = max(16, math.ceil((P_j + 2.0 * lE_j + alias_pad) / rate_alias))
            mul_cost_Pj = P_j * math.log2(max(4.0, P_j))
            P_exp_j = P_j + exp_prec_pad
            mul_cost_exp_j = P_exp_j * math.log2(max(4.0, P_exp_j))
            work_3a_22s += mult_cnt * (8.0 * d_j) * mul_cost_Pj
            work_3a_2s += mult_cnt * (
                (16.0 * d_j * math.log2(max(4.0, P_exp_j)) + 8.0 * d_j) * mul_cost_exp_j
                + (8.0 * d_j * math.log2(max(4.0, 2.0 * d_j)) + 16.0 * d_j) * mul_cost_Pj
            )
            work_3b_2s += mult_cnt * b3_one

    if kappa_mode == "k3":
        P_gso = max(B_prec, s * math.log2(max(2.0, s)) + 64.0)
        stage0 = 2.0 * s + extra_calls_bits + TIE_OVERHEAD_BITS + bitops_mv13(s, B_prec)
        stage0b = 1.0 * s + extra_calls_bits + 3.0 * math.log2(s) + math.log2(P_gso) + math.log2(math.log2(P_gso))
        stage1a = 3.0 * s + extra_calls_bits + 2.0 + 2.0 * math.log2(s) + math.log2(B_prec) + math.log2(math.log2(B_prec))
        stage1b = 2.0 * s + extra_calls_bits + 2.0 * math.log2(s) + math.log2(P_init) + math.log2(math.log2(P_init))
        prep = log2_add(log2_add(stage0, stage0b), log2_add(stage1a, stage1b))
    else:
        P_mv = max(B_prec, 6.0 * s + 64.0)
        P_gso = max(P_mv, s * math.log2(max(2.0, s)) + 64.0)
        P_q = max(P_mv, P_init)
        stage0 = math.log2(M) + 2.0 * s + extra_calls_bits + TIE_OVERHEAD_BITS + bitops_mv13(s, P_mv)
        stage0b = 1.0 * s + extra_calls_bits + 3.0 * math.log2(s) + math.log2(P_gso) + math.log2(math.log2(P_gso))
        stage1a = math.log2(M) + 2.0 * s + extra_calls_bits + 2.0 + 2.0 * math.log2(s) + math.log2(P_mv) + math.log2(math.log2(P_mv))
        stage1b = math.log2(M) + 2.0 * s + extra_calls_bits + 2.0 * math.log2(s) + math.log2(P_q) + math.log2(math.log2(P_q))
        prep = log2_add(log2_add(stage0, stage0b), log2_add(stage1a, stage1b))

    stage3a = log2_add(
        2.0 * s + extra_calls_bits + math.log2(M) + math.log2(work_3a_22s),
        1.0 * s + extra_calls_bits + math.log2(M) + math.log2(work_3a_2s),
    )
    stage3b = 1.0 * s + extra_calls_bits + math.log2(M) + math.log2(work_3b_2s)
    tot = log2_add(prep, log2_add(stage3a, stage3b))
    if return_info:
        return tot, dict(
            Q0=Qpts[0],
            Qc0=Qcs[0],
            ratio=Qcs[0] / Qpts[0],
            Q10=Qpts[min(10, len(Qpts) - 1)],
            P_init=P_init,
            J=J,
            K=K,
            M=M,
            s3a=stage3a,
            s3b=stage3b,
            prep=prep,
            R_an=R_an,
        )
    return tot


