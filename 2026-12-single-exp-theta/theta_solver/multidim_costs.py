"""Unified Y/W_unit Q_pt, Signed Path-Laplacian, and even-unimodular B_0 cost models (Sec. 3-4)."""
import math

from ._math import (
    TIE_OVERHEAD_BITS,
    bitops_mv13,
    blichfeldt_rho_upper,
    log2_add,
)
from .core import exact_shell_log2_E
from .cartan_costs import (
    exact_tight_level_Qpt,
    find_B0_zero_coset as _find_B0_zero_coset_v5,
)
from .shifted import MU_SQ

_SHELL_CACHE = {}
_B0_Y_CACHE = {}
_B0_Z_CACHE = {}
_B0_W0_CACHE = {}
_QPT_Y_CACHE = {}
_QPT_W_CACHE = {}


def _cached_shell_log2_E(s, scale_lam1_sq):
    key = (s, scale_lam1_sq)
    v = _SHELL_CACHE.get(key)
    if v is None:
        v = exact_shell_log2_E(s, scale_lam1_sq)
        _SHELL_CACHE[key] = v
    return v


def _find_B0_y(s, lam1_sq, S_tot, da_r, alpha=0.48, target=0.50):
    key = (s, lam1_sq, S_tot, da_r, alpha, target)
    v = _B0_Y_CACHE.get(key)
    if v is not None:
        return v
    rB = math.sqrt(0.5 * lam1_sq)
    R0 = alpha * math.sqrt(lam1_sq)
    near_w2 = lam1_sq * max(0.5, 1.0 - 0.25 / max(0.25, da_r))
    c1 = math.sqrt(max(0.0, 1.0 - alpha * alpha))
    sp = math.sqrt(max(0.0, 1.0 - 4.0 * alpha * alpha))
    t_1d = 0.0
    for k in range(15):
        xk = c1 + k * sp
        t_1d += 2.0 * math.exp(-math.pi * S_tot * lam1_sq * (xk * xk + xk))
    x15 = c1 + 15.0 * sp
    d15 = sp * (2.0 * x15 + sp + 1.0)
    t_1d += (2.0 * math.exp(-math.pi * S_tot * lam1_sq * (x15 * x15 + x15))) / max(
        1e-12, 1.0 - math.exp(-math.pi * S_tot * lam1_sq * d15)
    )
    rem_tgt = max(0.05, target - t_1d)
    log_pref = (
        math.log(0.5 * (s + 2))
        + (math.lgamma(0.5 * s + 1.0) - math.lgamma(0.5 * (s - 1) + 1.0))
        - 0.5 * math.log(math.pi)
        - math.log(rB)
    )

    def tail_y(B0):
        t_near = math.exp(s * math.log(2.0) - math.pi * B0 * near_w2)
        lE_f = _cached_shell_log2_E(s, 0.5 * S_tot * lam1_sq)
        fe = lE_f * math.log(2.0) - 0.5 * math.pi * S_tot * lam1_sq - math.pi * B0 * R0 * R0
        t_split = t_near + (math.exp(fe) if fe < 30.0 else 1e12)
        R_pk = max(R0, math.sqrt(max(1.0, s) / (2.0 * math.pi * B0)))
        R_hi = max(R_pk + 7.0 / math.sqrt(B0), R0 + 9.0 / math.sqrt(B0))
        steps = 60
        dR = (R_hi - R0) / steps
        c_log = log_pref + math.log(2.0 * math.pi * B0)
        mean_del = 1.0 / (math.pi * S_tot)
        l_terms = []
        for i in range(steps):
            Rl = R0 + i * dR
            Rr = Rl + dR
            c_slice = 2.0 * (math.sqrt(mean_del + 4.0 * rB * (Rr + rB)) + 2.0 * rB)
            l_terms.append(
                c_log + math.log(c_slice) + math.log(Rr) - math.pi * B0 * Rl * Rl
                + (s - 1) * math.log((Rr + rB) / rB) + math.log(dR)
            )
        rate = 2.0 * math.pi * B0 * R_hi - (s - 1) / (R_hi + rB) - 1.5 / R_hi
        if rate > 0.1:
            c_slice_h = 2.0 * (math.sqrt(mean_del + 4.0 * rB * (R_hi + rB)) + 2.0 * rB)
            l_terms.append(
                c_log + math.log(c_slice_h) + math.log(R_hi) - math.pi * B0 * R_hi * R_hi
                + (s - 1) * math.log((R_hi + rB) / rB) - math.log(rate)
            )
            mx = max(l_terms)
            t_blich = 1e12 if mx > 30.0 else t_near + math.exp(mx) * sum(math.exp(x - mx) for x in l_terms)
        else:
            t_blich = 1e12
        return min(t_split, t_blich)

    lo, hi = 0.05, 4.0 * s + 15.0
    while tail_y(hi) > rem_tgt:
        hi *= 2.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if tail_y(mid) <= rem_tgt:
            hi = mid
        else:
            lo = mid
    _B0_Y_CACHE[key] = hi
    return hi


def find_B0_zero_coset_perturbed(s, lam1_sq, S_tot, target=0.05, delta_Y=0.0):
    """Exact Blichfeldt s-dim anchor on zero coset a = 0 (Thm 3.2/4.3)."""
    key = (s, lam1_sq, S_tot, target, delta_Y)
    v = _B0_Z_CACHE.get(key)
    if v is not None:
        return v
    S_eff = (1.0 - delta_Y) * S_tot
    lE_far = _cached_shell_log2_E(s, 0.5 * S_eff * lam1_sq)
    lo, hi = 0.05, 2.0 * s + 10.0
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        l2_rho = blichfeldt_rho_upper(s, 1.0 / math.sqrt((S_eff + mid) * lam1_sq))
        t_blich = (2.0 ** l2_rho) - 1.0 if l2_rho < 20.0 else 1e12
        fe = lE_far * math.log(2.0) - 0.5 * math.pi * S_eff * lam1_sq - math.pi * mid * lam1_sq
        t_split = math.exp(s * math.log(2.0) - math.pi * mid * lam1_sq) + (math.exp(fe) if fe < 30.0 else 1e12)
        if min(t_blich, t_split) <= target:
            hi = mid
        else:
            lo = mid
    _B0_Z_CACHE[key] = hi
    return hi


def find_B0_wunit_0table(s, S_tot, alpha=4.0 / 9.0, target=0.05, delta_Y=0.0):
    """Thm 3.2/4.3 100%-K_Y-free 0-table W_unit Blichfeldt anchor with Lean perturbed near-vector gap (31/64)^2*mu^2."""
    key = (s, S_tot, alpha, target, delta_Y)
    v = _B0_W0_CACHE.get(key)
    if v is not None:
        return v
    rB = math.sqrt(0.5 * MU_SQ)
    R0 = alpha * math.sqrt(MU_SQ)
    near_w2 = (((31.0 / 64.0) ** 2) if delta_Y > 0.0 else 0.25) * MU_SQ
    S_eff = (1.0 - delta_Y) * S_tot
    pert_ratio = (1.0 + delta_Y) / (1.0 - delta_Y)
    log_pref = (
        math.log(0.5 * (s + 2))
        + (math.lgamma(0.5 * s + 1.0) - math.lgamma(0.5 * (s - 1) + 1.0))
        - 0.5 * math.log(math.pi)
        - math.log(rB)
    )
    lE_far = _cached_shell_log2_E(s, 0.5 * S_eff * MU_SQ)

    def tail_w(B0):
        t_near = math.exp(s * math.log(2.0) - math.pi * B0 * near_w2)
        fe = lE_far * math.log(2.0) - 0.5 * math.pi * S_eff * MU_SQ - math.pi * B0 * R0 * R0
        t_split = t_near + (math.exp(fe) if fe < 30.0 else 1e12)
        mean_c = 2.0 * (math.sqrt(1.0 / (math.pi * S_eff) + 0.25 * s * MU_SQ * pert_ratio) + 2.0 * rB)
        R_pk = max(R0, math.sqrt(max(1.0, s) / (2.0 * math.pi * B0)))
        R_hi = max(R_pk + 7.0 / math.sqrt(B0), R0 + 9.0 / math.sqrt(B0))
        steps = 60
        dR = (R_hi - R0) / steps
        c_log = log_pref + math.log(mean_c) + math.log(2.0 * math.pi * B0)
        l_terms = [
            c_log + math.log(R0 + (i + 1) * dR) - math.pi * B0 * (R0 + i * dR) ** 2
            + (s - 1) * math.log((R0 + (i + 1) * dR + rB) / rB) + math.log(dR)
            for i in range(steps)
        ]
        rate = 2.0 * math.pi * B0 * R_hi - (s - 1) / (R_hi + rB) - 1.0 / R_hi
        if rate > 0.1:
            l_terms.append(
                c_log + math.log(R_hi) - math.pi * B0 * R_hi * R_hi
                + (s - 1) * math.log((R_hi + rB) / rB) - math.log(rate)
            )
            mx = max(l_terms)
            t_blich = 1e12 if mx > 30.0 else t_near + math.exp(mx) * sum(math.exp(x - mx) for x in l_terms)
        else:
            t_blich = 1e12
        return min(t_split, t_blich)

    lo, hi = 0.2, 4.0 * s + 20.0
    while tail_w(hi) > target:
        hi *= 2.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if tail_w(mid) <= target:
            hi = mid
        else:
            lo = mid
    _B0_W0_CACHE[key] = hi
    return hi


def _eval_hyperbolic_polya_qpt(s, sc, S_tot, lam1_eff, ln_inv_eta, B0, kw_r, c_anchor, delta_Y=0.0, use_wunit=False):
    best_q = 1e99
    u_cands = [S_tot * f for f in (0.15, 0.30, 0.50, 0.65, 0.75, 0.82, 0.88)]
    if S_tot > 4.0:
        u_cands += [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, min(0.5 * S_tot, B0)]
    for u in u_cands:
        rem = (S_tot - u / (1.0 - delta_Y)) if use_wunit else (S_tot - u)
        if u <= 0.0 or rem <= 0.05 * S_tot:
            continue
        lE_strip = _cached_shell_log2_E(s, rem * lam1_eff)
        scale_sq = MU_SQ if use_wunit else lam1_eff
        ln_M_over_c = lE_strip * math.log(2.0) + math.pi * u * kw_r * scale_sq + math.log(1.0 / c_anchor)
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


def exact_qpt_y_metric(s, j, M_eff, K, J, K_Y, lam1_sq, tau_min=16.0 / 15.0):
    if s < 1 or j < 0 or M_eff < 1 or J < 1 or K < 0.0 or K_Y < 0.0 or lam1_sq <= 0.0 or tau_min <= 0.0:
        raise ValueError(
            f"Invalid domain parameters: s={s}, j={j}, M_eff={M_eff}, K={K}, J={J}, K_Y={K_Y}, lam1_sq={lam1_sq}, tau_min={tau_min}"
        )
    if j > 1000:
        raise OverflowError(f"Level j={j} exceeds IEEE float64 exponent range for 2^j")
    key = (s, j, M_eff, float(K), J, K_Y, lam1_sq, tau_min)
    v = _QPT_Y_CACHE.get(key)
    if v is not None:
        return v
    sc = math.ldexp(1.0, j)
    S_tot = sc * tau_min
    ln_inv_eta = s * math.log(2.0) + math.log(
        max(10.0, 1250.0 * M_eff * M_eff * (K + 1.0) * J * (2.0 * math.sqrt(2.0 * s) + 6.0) * math.sqrt(s))
    )
    B0_0 = find_B0_zero_coset_perturbed(s, lam1_sq, S_tot, 0.05, 0.0)
    worst = _eval_hyperbolic_polya_qpt(s, sc, S_tot, lam1_sq, ln_inv_eta, B0_0, 0.0, 0.95)
    for da_r in sorted(set([0.25, 0.5, 1.0, 2.0, 4.0, min(K_Y, 0.5 * K_Y), K_Y])):
        if da_r > K_Y + 1e-9:
            continue
        B0_a = _find_B0_y(s, lam1_sq, S_tot, da_r, alpha=0.48, target=0.50)
        qv = _eval_hyperbolic_polya_qpt(s, sc, S_tot, lam1_sq, ln_inv_eta, B0_a, da_r, 1.50)
        if qv > worst:
            worst = qv
    _QPT_Y_CACHE[key] = worst
    return worst


def exact_qpt_wunit_metric(s, j, M_eff, K, J, tau_min=16.0 / 15.0, delta_Y=None, zero_coset_only=False):
    if delta_Y is None:
        delta_Y = 1.0 / (16.0 * (s + 2.0))
    if s < 1 or j < 0 or M_eff < 1 or J < 1 or K < 0.0 or tau_min <= 0.0 or not (0.0 <= delta_Y < 1.0):
        raise ValueError(
            f"Invalid domain parameters: s={s}, j={j}, M_eff={M_eff}, K={K}, J={J}, tau_min={tau_min}, delta_Y={delta_Y}"
        )
    if j > 1000:
        raise OverflowError(f"Level j={j} exceeds IEEE float64 exponent range for 2^j")
    key = (s, j, M_eff, float(K), J, tau_min, delta_Y, zero_coset_only)
    v = _QPT_W_CACHE.get(key)
    if v is not None:
        return v
    sc = math.ldexp(1.0, j)
    S_tot = sc * tau_min
    lam1_eff = (1.0 - delta_Y) * MU_SQ
    Kw_eff = 0.25 * s * (1.0 + delta_Y) / (1.0 - delta_Y)
    ln_inv_eta = s * math.log(2.0) + math.log(
        max(10.0, 1250.0 * M_eff * M_eff * (K + 1.0) * J * (2.0 * math.sqrt(2.0 * s) + 6.0) * math.sqrt(s))
    )
    B0_z = find_B0_zero_coset_perturbed(s, MU_SQ, S_tot, 0.05, delta_Y)
    q0 = _eval_hyperbolic_polya_qpt(s, sc, S_tot, lam1_eff, ln_inv_eta, B0_z, 0.0, 0.95, delta_Y, True)
    if zero_coset_only:
        res = q0
    else:
        B0_a = find_B0_wunit_0table(s, S_tot, 4.0 / 9.0, 0.05, delta_Y)
        qa = _eval_hyperbolic_polya_qpt(s, sc, S_tot, lam1_eff, ln_inv_eta, B0_a, Kw_eff, 1.39, delta_Y, True)
        res = max(q0, qa)
    _QPT_W_CACHE[key] = res
    return res


def unified_inner_bits(
    s,
    B_prec,
    kappa_mode="k2",
    metric="wunit",
    K_Y_mult=0.5,
    shrunk_k3=True,
    W_inv_eta=16.0,
    extra_calls_bits=0.0,
    use_decoupled=True,
    return_info=False,
):
    """Thm 3.2/4.3 Unified Inner Rank-s Complex Theta Cost Evaluator (W_unit, Y, or Stage-0 adaptive)."""
    if metric == "adaptive":
        b_y, info_y = unified_inner_bits(
            s, B_prec, kappa_mode, "y", K_Y_mult, shrunk_k3, W_inv_eta, extra_calls_bits, use_decoupled, True
        )
        b_w, info_w = unified_inner_bits(
            s, B_prec, kappa_mode, "wunit", K_Y_mult, shrunk_k3, W_inv_eta, extra_calls_bits, use_decoupled, True
        )
        best = (b_y, info_y) if b_y <= b_w else (b_w, info_w)
        return best if return_info else best[0]

    eta = 1.0 / W_inv_eta
    use_w = (metric == "wunit")
    if use_w:
        delta_Y = (1.0 / (16.0 * (s + 2.0))) if kappa_mode == "k2" else 0.0
        lam1_eff = (1.0 - delta_Y) * MU_SQ
        K_Y_eff = 0.25 * s * (1.0 + delta_Y) / (1.0 - delta_Y)
        bern_pad = (math.pi * (0.10 * s * MU_SQ + 0.14)) / math.log(2.0) + _cached_shell_log2_E(s, 0.60 * MU_SQ)
    else:
        K_Y = K_Y_mult * s
        delta_Y = (1.0 / (16.0 * K_Y)) if kappa_mode == "k2" else 0.0
        lam1_eff = (1.0 - delta_Y) * MU_SQ
        K_Y_eff = K_Y * (1.0 + delta_Y) / (1.0 - delta_Y)
        bern_pad = _cached_shell_log2_E(s, 0.5 * lam1_eff)

    delta_an = 0.10
    R_an = (1.0 - delta_an) / eta
    r_0, r_max = 1.08, min(2.08, max(1.53, 0.30 * R_an))
    Delta_R = r_max - r_0
    rho_cut = min(r_max + 0.5, 0.70 * R_an)
    D_max = max(r_max, rho_cut - r_0)
    c_markov = 1.25 / 0.90
    ln_R_over_rho = math.log(R_an / rho_cut)
    C_harn = (R_an + r_max) / (R_an - r_max)
    C_out = math.log((R_an * R_an - rho_cut * r_max) / (R_an * (rho_cut - r_max))) / ln_R_over_rho
    const_in = math.log((R_an * R_an + rho_cut * r_max) / (R_an * D_max))
    rate_alias = math.log2(R_an / r_max)
    alias_pad = math.log2(R_an / (R_an - r_max))

    def eval_one(r_sh_bits):
        z0 = 2.0 * (2.0 ** r_sh_bits)
        rate_cheb = math.log2(z0 + math.sqrt(z0 * z0 - 1.0))
        M = math.ceil((B_prec + bern_pad + 5.0) / rate_cheb)
        M = max(4, M + (M % 2))
        M_eff = M if r_sh_bits <= 0.0 else int(M * (2.0 ** (0.5 * r_sh_bits)))
        do_decouple = bool(use_decoupled)
        P_s1 = 64.0 if do_decouple else B_prec
        J = max(4, 3 * s if kappa_mode == "k2" else 8)
        for _ in range(6):
            if kappa_mode == "k3":
                J = max(4, math.ceil(math.log2(max(2.0, s + max(B_prec, P_s1)))) + 2)
            else:
                k_fac = (s + 2.0) if use_w else (K_Y_mult * s)
                J = 3 * s + math.ceil(math.log2(
                    max(16.0, 500.0 * (max(B_prec, P_s1) + s + 4.0) * k_fac * (2.0 * math.sqrt(2.0 * s) + 6.0) * M * M / MU_SQ)
                ))
            K = max(4, math.ceil(J * math.log(2.0) / (-math.log(1.0 - eta))))
            J_active = max(1, J - max(0, math.floor(math.log2(max(1.0, (P_s1 + s) / (s + 6.0)))) - 2)) if kappa_mode == "k2" else J
            cap_j = 8 if use_w else 10
            Qpts, lEs = [], []
            for j in range(min(J_active, cap_j)):
                qv = (exact_qpt_wunit_metric(s, j, M_eff, K, J, 1.0 / (1.0 - eta), delta_Y) if use_w
                      else exact_qpt_y_metric(s, j, M_eff, K, J, K_Y_eff, lam1_eff, 1.0 / (1.0 - eta)))
                Qpts.append(qv)
                lEs.append(_cached_shell_log2_E(s, (1 << min(j, 25)) * (delta_an / (1.0 - eta)) * lam1_eff))
            if J_active > cap_j:
                q_top = (exact_qpt_wunit_metric(s, cap_j, M_eff, K, J, 1.0 / (1.0 - eta), delta_Y) if use_w
                         else exact_qpt_y_metric(s, cap_j, M_eff, K, J, K_Y_eff, lam1_eff, 1.0 / (1.0 - eta)))
                lE_top = _cached_shell_log2_E(s, (1 << cap_j) * (delta_an / (1.0 - eta)) * lam1_eff)
                for _j in range(cap_j, J_active):
                    Qpts.append(q_top)
                    lEs.append(lE_top)
            weights = [Qpts[j] + lEs[j] for j in range(J_active)]
            W_tot = sum(weights)
            Qcs, Nas, Ljs, losses = [], [], [], []
            for j in range(J_active):
                L_j = Delta_R * (weights[j] / W_tot)
                C_in = (const_in + c_markov * math.log(2.0 * math.e * D_max / L_j)) / ln_R_over_rho
                Qc = max(C_harn, C_out, C_in) * (Qpts[j] + lEs[j])
                Qcs.append(Qc)
                Nas.append((Qpts[j] + lEs[j]) * math.log(2.0) / ln_R_over_rho)
                Ljs.append(L_j)
                d_est = max(16, math.ceil((P_s1 + 2.0 * lEs[j] + alias_pad) / rate_alias))
                losses.append(Qc + s + lEs[j] + math.log2(max(2.0, float(d_est))) + 4.0)
            for _j in range(J_active, J):
                Qcs.append(1.0)
                Nas.append(0.0)
                Ljs.append(Delta_R)
                d_est = max(16, math.ceil((P_s1 + 2.0 * lEs[-1] + alias_pad) / rate_alias))
                losses.append(1.0 + 2.0 * s + math.log2(max(2.0, float(d_est))) + 4.0)
            P_s1 = (64.0 if do_decouple else B_prec) + sum(losses)

        step_bits = -math.log2(1.0 - eta)
        cum_loss = [0.0] * (J + 1)
        for j in range(J):
            cum_loss[j + 1] = cum_loss[j] + losses[j]
        work_s1_22s = work_s1_2s = work_s1_3b = 0.0
        base_early = Qpts[0] + 32.0
        exp_prec_pad = J + math.ceil(math.log2(max(1.0, K_Y_eff)))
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
            lE_j = lEs[j] if j < J_active else lEs[-1]
            P_ray = max(64.0, 3.0 * Qcs[j] + 3.0 * lE_j + 64.0)
            M_ray = P_ray * math.log2(max(4.0, P_ray))
            d_loc = max(16.0, float(math.ceil((P_ray + 2.0 * lE_j + alias_pad) / rate_alias)), float(math.ceil(P_ray)))
            circ_steps = 0.0 if j >= J_active else (8.0 * math.pi * r_max * Nas[j]) / (0.10 * Ljs[j])
            N_circ = float(1 << math.ceil(math.log2(max(16.0, circ_steps, d_loc))))
            circ_ops = (1.0 / 0.18) * (8.0 * N_circ * math.log2(N_circ) + 16.0 * N_circ)
            Qpt_j = Qpts[j] if j < J_active else 1.0
            ray_steps = max(16.0, 20.0 * (Qpt_j + Nas[j]))
            ray_ops = (1.0 / (0.18 * 0.50)) * (8.0 * ray_steps * d_loc * (math.log2(d_loc) ** 2) + 16.0 * ray_steps)
            b3_one = (circ_ops + ray_ops) * M_ray

            for cnt_m, base_m in ((cnt_early, base_early), (1, 64.0 if do_decouple else B_prec)):
                if cnt_m <= 0:
                    continue
                P_j = base_m + cum_loss[j + 1]
                d_j = max(16, math.ceil((P_j + 2.0 * lE_j + alias_pad) / rate_alias))
                M_mul = P_j * math.log2(max(4.0, P_j))
                P_exp = P_j + exp_prec_pad
                M_exp = P_exp * math.log2(max(4.0, P_exp))
                work_s1_22s += cnt_m * (8.0 * d_j) * M_mul
                work_s1_2s += cnt_m * (
                    (16.0 * d_j * math.log2(max(4.0, P_exp)) + 8.0 * d_j) * M_exp
                    + (8.0 * d_j * math.log2(max(4.0, 2.0 * d_j)) + 16.0 * d_j) * M_mul
                )
                work_s1_3b += cnt_m * b3_one

        if kappa_mode == "k3":
            stage0 = 2.0 * s + extra_calls_bits + TIE_OVERHEAD_BITS + bitops_mv13(s, B_prec)
            stage1a = 3.0 * s + extra_calls_bits + 2.0 + 2.0 * math.log2(s) + math.log2(B_prec) + math.log2(math.log2(B_prec))
            stage1b = 2.0 * s + extra_calls_bits + 2.0 * math.log2(s) + math.log2(P_s1) + math.log2(math.log2(P_s1))
            prep = log2_add(log2_add(stage0, stage1a), stage1b)
        else:
            P_mv = max(B_prec, 6.0 * s + 64.0)
            stage0 = math.log2(M) + 2.0 * s + extra_calls_bits + TIE_OVERHEAD_BITS + bitops_mv13(s, P_mv)
            stage1 = math.log2(M) + 2.0 * s + extra_calls_bits + 2.0 + 2.0 * math.log2(s) + math.log2(P_mv) + math.log2(math.log2(P_mv))
            prep = log2_add(stage0, stage1)

        s1_3a = log2_add(
            2.0 * s + extra_calls_bits + math.log2(M) + math.log2(work_s1_22s),
            1.0 * s + extra_calls_bits + math.log2(M) + math.log2(work_s1_2s),
        )
        s1_3b = 1.0 * s + extra_calls_bits + math.log2(M) + math.log2(work_s1_3b)
        s1_tot = log2_add(s1_3a, s1_3b)
        if do_decouple:
            P_hi = B_prec + sum(
                (Qpts[j] if j < J_active else 1.0) + s + (lEs[j] if j < J_active else lEs[-1]) + 4.0
                for j in range(J)
            )
            work_s2_22s = J * 6.0 * P_hi * math.log2(max(4.0, P_hi))
            work_s2_2s = J * 20.0 * math.log2(max(4.0, P_hi)) * P_hi * math.log2(max(4.0, P_hi))
            s2_tot = log2_add(
                2.0 * s + extra_calls_bits + math.log2(M) + math.log2(work_s2_22s),
                1.0 * s + extra_calls_bits + math.log2(M) + math.log2(work_s2_2s),
            )
            tot = log2_add(prep, log2_add(s1_tot, s2_tot))
        else:
            tot = log2_add(prep, s1_tot)
        return tot, dict(M=M, J=J, K=K, Q0=Qpts[0], Qc0=Qcs[0], ratio=Qcs[0] / Qpts[0], P_s1=P_s1, r_sh=r_sh_bits)

    if kappa_mode == "k2" or not shrunk_k3:
        best = eval_one(0.0)
    else:
        best = eval_one(0.0)
        for r_sh in (4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0):
            cand = eval_one(r_sh)
            if cand[0] < best[0]:
                best = cand
    return best if return_info else best[0]


# ==============================================================================
# 2. Sec. 3 Thm 3.3(1) Signed Path-Laplacian O(s^2) & Even-Unimodular a=0 Evaluators
# ==============================================================================
def exact_qpt_signed_path_laplacian(s, j, M_eff, K, J, tau_min=16.0 / 15.0, delta_Y=0.0, use_diag_envelope=True):
    """Thm 3.3(1) Certified Q_pt(s, j) strictly for unperturbed diagonal Y = diag(y_1..y_s) (y_i >= mu^2, k=3):
    Uses the single-valued integer-q variable theta := 2^j |zeta_k| t, q := exp(pi * i * theta), so every term
    carries integer exponent q^{v^T B_a v} for ALL real S_tot = 2^j tau_m >= 1, and |q| = exp(pi * u_q) gives
    damping S_tot (v^T Y v - d_a) - u_q (v^T B_a v) with NO S_tot multiplying u_q.
    Yields O(s * (s + ln(M K J))) with the proved diagonal product envelope (use_diag_envelope=True; O(s^2) when
    ln(MKJ)=O(s)), and O(s log s * (s + ln(M K J))) when use_diag_envelope=False.
    """
    sc = math.ldexp(1.0, min(j, 500))  # exact for j <= 500; Q_pt is monotone non-increasing in j
    S_tot = sc * tau_min
    lam1_eff = (1.0 - delta_Y) * MU_SQ
    ln_inv_eta = s * math.log(2.0) + math.log(
        max(10.0, 1250.0 * M_eff * M_eff * (K + 1.0) * J * (2.0 * math.sqrt(2.0 * s) + 6.0) * math.sqrt(6.0 * s))
    )

    def diag_ln_E(rem_lam1):
        if not use_diag_envelope:
            return _cached_shell_log2_E(s, rem_lam1) * math.log(2.0)
        # Finite sum k=1..34 plus closed-form geometric upper bound on k >= 35
        q_e = math.exp(-math.pi * rem_lam1 * 71.0)
        tail_e = (2.0 * math.exp(-math.pi * rem_lam1 * 1225.0) / max(1e-15, 1.0 - q_e)) if (math.pi * rem_lam1 * 1225.0 < 700.0) else 0.0
        q_o = math.exp(-math.pi * rem_lam1 * 72.0)
        tail_o = (2.0 * math.exp(-math.pi * rem_lam1 * 1260.0) / max(1e-15, 1.0 - q_o)) if (math.pi * rem_lam1 * 1260.0 < 700.0) else 0.0
        s_even = 1.0 + 2.0 * sum(math.exp(-math.pi * rem_lam1 * k * k) for k in range(1, 35)) + tail_e
        s_odd = 2.0 * (1.0 + sum(math.exp(-math.pi * rem_lam1 * k * (k + 1)) for k in range(1, 35))) + tail_o
        return s * math.log(max(s_even, s_odd))

    def eval_coset(slope_excess, c_anchor, is_zero):
        u_max = S_tot / slope_excess
        u_cands = [frac * u_max for frac in (0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75)]
        for u_fix in (0.05, 0.10, 0.20, 0.40, 0.80, 1.5, 3.0):
            if u_fix < 0.90 * u_max:
                u_cands.append(u_fix)
        best_q = 1e99
        for u_q in u_cands:
            rem = S_tot - slope_excess * u_q
            if u_q <= 0.0 or rem <= 0.05 * S_tot:
                continue
            ln_Rq = math.pi * u_q
            ln_E_q = diag_ln_E(rem * lam1_eff)
            ln_M_over_c = ln_E_q + (0.0 if is_zero else math.pi * u_q * s) + math.log(1.0 / c_anchor)
            r_eval = math.exp(-ln_Rq) if ln_Rq < 40.0 else 0.0
            c_harn = (1.0 + r_eval) / max(1e-15, 1.0 - r_eval)
            best_th = 1e99
            for th in (0.20, 0.35, 0.50, 0.65, 0.75):
                denom_j = (1.0 - th) * ln_Rq
                if denom_j <= 1e-9 or th * ln_Rq <= 1e-9:
                    continue
                e_num = math.exp(-(2.0 - th) * ln_Rq) if (2.0 - th) * ln_Rq < 40.0 else 0.0
                e_den = math.exp(-th * ln_Rq) if th * ln_Rq < 40.0 else 0.0
                c_out = 1.0 + math.log((1.0 - e_num) / max(1e-15, 1.0 - e_den)) / denom_j
                c_in = (math.log(8.0) + ln_Rq + ln_inv_eta) / denom_j
                c_all = max(c_harn, c_out, c_in)
                if c_all < best_th:
                    best_th = c_all
            q_val = (best_th * ln_M_over_c) / math.log(2.0)
            if q_val < best_q:
                best_q = q_val
        return best_q

    q0 = eval_coset(1.0 / lam1_eff, 1.0, True)
    qa = eval_coset(4.0 / lam1_eff, 1.95, False)
    return max(q0, qa)


def exact_qpt_zero_coset_integer_B(s, j, M_eff, K, J, C_B, D_denom, B_frob_whitened, tau_min=16.0 / 15.0):
    """Thm 3.3(1) zero-coset (a = 0) integer-q Circle-Jensen bound (e.g., E_8, Leech Lambda_24),
    using single-valued q := exp(pi * i * 2^j |zeta_k| * t / D_denom) for ALL real S_tot >= 1."""
    sc = math.ldexp(1.0, min(j, 500))  # exact for j <= 500; Q_pt is monotone non-increasing in j
    S_tot = sc * tau_min
    ln_inv_eta = s * math.log(2.0) + math.log(
        max(10.0, 1250.0 * M_eff * M_eff * (K + 1.0) * J * (2.0 * math.sqrt(2.0 * s) + 6.0) * B_frob_whitened)
    )
    u_max = S_tot / C_B
    u_cands = [frac * u_max for frac in (0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75)]
    for u_fix in (0.05, 0.10, 0.20, 0.40, 0.80, 1.5, 3.0):
        if u_fix < 0.90 * u_max:
            u_cands.append(u_fix)
    best_q = 1e99
    for u_q in u_cands:
        rem = S_tot - C_B * u_q
        if u_q <= 0.0 or rem <= 0.05 * S_tot:
            continue
        ln_Rq = math.pi * u_q / D_denom
        ln_M_over_c = _cached_shell_log2_E(s, rem * MU_SQ) * math.log(2.0)
        r_eval = math.exp(-ln_Rq) if ln_Rq < 40.0 else 0.0
        c_harn = (1.0 + r_eval) / max(1e-15, 1.0 - r_eval)
        best_th = 1e99
        for th in (0.20, 0.35, 0.50, 0.65, 0.75):
            denom_j = (1.0 - th) * ln_Rq
            if denom_j <= 1e-9 or th * ln_Rq <= 1e-9:
                continue
            e_num = math.exp(-(2.0 - th) * ln_Rq) if (2.0 - th) * ln_Rq < 40.0 else 0.0
            e_den = math.exp(-th * ln_Rq) if th * ln_Rq < 40.0 else 0.0
            c_out = 1.0 + math.log((1.0 - e_num) / max(1e-15, 1.0 - e_den)) / denom_j
            c_in = (math.log(8.0) + ln_Rq + ln_inv_eta) / denom_j
            c_all = max(c_harn, c_out, c_in)
            if c_all < best_th:
                best_th = c_all
        q_val = (best_th * ln_M_over_c) / math.log(2.0)
        if q_val < best_q:
            best_q = q_val
    return best_q


def exact_tight_zero_coset_Qpt(s, j, M_eff, K, J, lam1_sq=MU_SQ, tau_min=16.0 / 15.0):
    """Exact Sec. 3-4 hyperbolic Polya-Cartan bound on zero coset a = 0 (apples-to-apples baseline)."""
    sc = math.ldexp(1.0, min(j, 500))  # exact for j <= 500; Q_pt is monotone non-increasing in j
    S_tot = sc * tau_min
    ln_inv_eta = s * math.log(2.0) + math.log(
        max(10.0, 1250.0 * M_eff * M_eff * (K + 1.0) * J * (2.0 * math.sqrt(2.0 * s) + 6.0) * math.sqrt(s))
    )
    B0 = _find_B0_zero_coset_v5(s, lam1_sq, S_tot, 0.05)
    return _eval_hyperbolic_polya_qpt(s, sc, S_tot, lam1_sq, ln_inv_eta, B0, 0.0, 0.95)


