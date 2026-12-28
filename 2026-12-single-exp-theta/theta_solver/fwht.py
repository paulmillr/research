"""Exact low-scale homotopy-step Walsh-Hadamard (FWHT) convolution and cost model (Sec. 4)."""
from decimal import Decimal
import math

from ._math import (
    TIE_OVERHEAD_BITS,
    bitops_mv13,
    log2_add,
)
from .cartan_costs import exact_tight_level_Qpt
from .multidim_costs import (
    MU_SQ,
    _cached_shell_log2_E,
    exact_qpt_wunit_metric,
    exact_qpt_y_metric,
)

# ==============================================================================
# 3. Sec. 4-5: Thm 4.1 Exact Homotopy-Step Low-Scale FWHT
# ==============================================================================
def xor_conv_fwht_dec(f, g):
    """Exact high-precision XOR convolution via Walsh-Hadamard transform (Decimal complex pairs)."""
    n = len(f)
    if len(g) != n or n < 1 or (n & (n - 1)) != 0:
        raise ValueError(f"xor_conv_fwht_dec requires equal power-of-two lengths (got {len(f)}, {len(g)})")
    a_re = [x[0] for x in f]
    a_im = [x[1] for x in f]
    b_re = [x[0] for x in g]
    b_im = [x[1] for x in g]
    h = 1
    while h < n:
        step = h << 1
        for i in range(0, n, step):
            for j in range(i, i + h):
                u_r, v_r = a_re[j], a_re[j + h]
                u_i, v_i = a_im[j], a_im[j + h]
                a_re[j], a_re[j + h] = u_r + v_r, u_r - v_r
                a_im[j], a_im[j + h] = u_i + v_i, u_i - v_i
                u_r, v_r = b_re[j], b_re[j + h]
                u_i, v_i = b_im[j], b_im[j + h]
                b_re[j], b_re[j + h] = u_r + v_r, u_r - v_r
                b_im[j], b_im[j + h] = u_i + v_i, u_i - v_i
        h = step
    c_re = [a_re[i] * b_re[i] - a_im[i] * b_im[i] for i in range(n)]
    c_im = [a_re[i] * b_im[i] + a_im[i] * b_re[i] for i in range(n)]
    h = 1
    while h < n:
        step = h << 1
        for i in range(0, n, step):
            for j in range(i, i + h):
                u_r, v_r = c_re[j], c_re[j + h]
                u_i, v_i = c_im[j], c_im[j + h]
                c_re[j], c_re[j + h] = u_r + v_r, u_r - v_r
                c_im[j], c_im[j + h] = u_i + v_i, u_i - v_i
        h = step
    inv_n = Decimal(1) / Decimal(n)
    return [(c_re[i] * inv_n, c_im[i] * inv_n) for i in range(n)]


def fwht_inner_bits(
    s: int,
    B_prec: float,
    kappa_mode: str,
    extra_calls_bits: float = 0.0,
    K_Y_mult: float = 0.5,
    use_fwht: bool = True,
    return_info: bool = False,
    enforce_space_cap: bool = True,
):
    """Thm 4.1 Exact Homotopy-Step Low-Scale FWHT Doubling Switch on Sec. 3-4-Y (under K_Y <= s/2)."""
    eta = 1.0 / 16.0
    delta_Y = (1.0 / (16.0 * K_Y_mult * s)) if kappa_mode == "k2" else 0.0
    lam1_eff = (1.0 - delta_Y) * MU_SQ
    K_Y_eff = K_Y_mult * s * (1.0 + delta_Y) / (1.0 - delta_Y)
    d_max_Y = K_Y_eff * lam1_eff

    delta_an = 0.10
    R_an = (1.0 - delta_an) / eta
    r_0 = 1.08
    r_max = min(2.08, max(r_0 + 0.45, 0.30 * R_an))
    circle_scale = 1.0 + eta * r_max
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
    bern_pad = _cached_shell_log2_E(s, 0.5 * lam1_eff)

    def eval_one(r_sh_bits):
        z0 = 2.0 * (2.0 ** r_sh_bits)
        rate_cheb = math.log2(z0 + math.sqrt(z0 * z0 - 1.0))
        M = math.ceil((B_prec + bern_pad) / rate_cheb)
        M = max(4, M + (M % 2))
        M_eff = M if r_sh_bits <= 0.0 else int(M * (2.0 ** (0.5 * r_sh_bits)))
        do_decouple = True
        P_s1 = 64.0 if do_decouple else B_prec
        J = max(4, 3 * s if kappa_mode == "k2" else 8)
        for _ in range(6):
            if kappa_mode == "k3":
                J = max(4, math.ceil(math.log2(max(2.0, (s + max(B_prec, P_s1)) / lam1_eff))) + 2)
            else:
                J = 3 * s + math.ceil(math.log2(
                    max(16.0, 500.0 * (max(B_prec, P_s1) + s + 4.0) * (K_Y_mult * s) * (2.0 * math.sqrt(2.0 * s) + 6.0) * M * M / MU_SQ)
                ))
            K = max(4, math.ceil(J * math.log(2.0) / (-math.log(1.0 - eta))))
            J_active = max(1, J - max(0, math.floor(math.log2(max(1.0, (P_s1 + s) / (s + 6.0)))) - 2)) if kappa_mode == "k2" else J
            Qpts, lEs = [], []
            for j in range(min(J_active, 10)):
                Qpts.append(exact_tight_level_Qpt(s, j, M_eff, K, J, K_Y=K_Y_eff, lam1_sq=lam1_eff, tau_min=1.0 / (1.0 - eta)))
                lEs.append(_cached_shell_log2_E(s, (1 << min(j, 25)) * (delta_an / (1.0 - eta)) * lam1_eff))
            if J_active > 10:
                q_top = exact_tight_level_Qpt(s, 10, M_eff, K, J, K_Y=K_Y_eff, lam1_sq=lam1_eff, tau_min=1.0 / (1.0 - eta))
                lE_top = _cached_shell_log2_E(s, (1 << 10) * (delta_an / (1.0 - eta)) * lam1_eff)
                for _j in range(10, J_active):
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
        fwht_step_pairs = tot_step_pairs = 0
        base_early = Qpts[0] + 32.0
        exp_prec_pad = J + math.ceil(math.log2(max(1.0, K_Y_eff)))
        for j in range(J):
            if j == 0:
                m_first = 0
            else:
                m_first = max(0, math.floor((j - 1.0) / step_bits))
                while m_first > 0 and math.ceil(m_first * step_bits) >= j:
                    m_first -= 1
                while m_first < K - 1 and math.ceil((m_first + 1) * step_bits) < j:
                    m_first += 1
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

            for m_step in range(m_first, K):
                tot_step_pairs += 1
                base_m = (64.0 if do_decouple else B_prec) if (m_step == K - 1) else base_early
                P_j = base_m + cum_loss[j + 1]
                d_j = max(16, math.ceil((P_j + 2.0 * lE_j + alias_pad) / rate_alias))
                M_mul = P_j * math.log2(max(4.0, P_j))
                P_exp = P_j + exp_prec_pad
                M_exp = P_exp * math.log2(max(4.0, P_exp))
                direct_cost = (8.0 * d_j) * M_mul
                log2_tau_mj = (j + 1.0) + ((K - 1) - m_step) * step_bits + math.log2(circle_scale)
                switched = False
                if use_fwht and log2_tau_mj < 80.0:
                    Delta_mj = math.ceil((math.pi / math.log(2.0)) * (2.0 ** log2_tau_mj) * d_max_Y) + s + 16.0
                    P_fwht = P_j + Delta_mj
                    M_fwht = P_fwht * math.log2(max(4.0, P_fwht))
                    fwht_2s_cost = 8.0 * s * d_j * P_fwht + 24.0 * d_j * M_fwht
                    if (not enforce_space_cap or P_fwht <= 2.0 * (P_j + s * s + 64.0 + B_prec)) and math.log2(fwht_2s_cost) < s + math.log2(direct_cost):
                        work_s1_2s += fwht_2s_cost
                        fwht_step_pairs += 1
                        switched = True
                if not switched:
                    work_s1_22s += direct_cost
                work_s1_2s += (
                    (16.0 * d_j * math.log2(max(4.0, P_exp)) + 8.0 * d_j) * M_exp
                    + (8.0 * d_j * math.log2(max(4.0, 2.0 * d_j)) + 16.0 * d_j) * M_mul
                )
                work_s1_3b += b3_one

        if kappa_mode == "k3":
            P_b = max(4.0, float(B_prec))
            stage0 = 2.0 * s + extra_calls_bits + TIE_OVERHEAD_BITS + bitops_mv13(s, P_b)
            stage1a = 3.0 * s + extra_calls_bits + 2.0 + 2.0 * math.log2(s) + math.log2(P_b) + math.log2(math.log2(P_b))
            stage1b = 2.0 * s + extra_calls_bits + 2.0 * math.log2(s) + math.log2(P_s1) + math.log2(math.log2(P_s1))
            prep = log2_add(log2_add(stage0, stage1a), stage1b)
        else:
            P_mv = max(B_prec, 6.0 * s + 64.0)
            stage0 = math.log2(M) + 2.0 * s + extra_calls_bits + TIE_OVERHEAD_BITS + bitops_mv13(s, P_mv)
            stage1 = math.log2(M) + 2.0 * s + extra_calls_bits + 2.0 + 2.0 * math.log2(s) + math.log2(P_mv) + math.log2(math.log2(P_mv))
            prep = log2_add(stage0, stage1)

        s1_22 = (2.0 * s + extra_calls_bits + math.log2(M) + math.log2(work_s1_22s)) if work_s1_22s > 0 else -1e9
        s1_2 = 1.0 * s + extra_calls_bits + math.log2(M) + math.log2(work_s1_2s)
        s1_3a = log2_add(s1_22, s1_2)
        s1_3b = 1.0 * s + extra_calls_bits + math.log2(M) + math.log2(work_s1_3b)
        s1_tot = log2_add(s1_3a, s1_3b)
        if do_decouple:
            P_hi = B_prec + sum((Qpts[j] if j < J_active else 1.0) + s + (lEs[j] if j < J_active else lEs[-1]) + 4.0 for j in range(J))
            w2_22 = w2_2 = 0.0
            M_hi = P_hi * math.log2(max(4.0, P_hi))
            dc = 6.0 * M_hi
            for j in range(J):
                if use_fwht and j < 60:
                    Delta_j = math.ceil((math.pi / math.log(2.0)) * (2.0 ** (j + 1)) * d_max_Y) + s + 16.0
                    Pf = P_hi + Delta_j
                    Mf = Pf * math.log2(max(4.0, Pf))
                    fc = 8.0 * s * Pf + 24.0 * Mf
                    if (not enforce_space_cap or Pf <= 2.0 * (P_hi + s * s + 64.0 + B_prec)) and math.log2(fc) < s + math.log2(dc):
                        w2_2 += fc
                    else:
                        w2_22 += dc
                else:
                    w2_22 += dc
                w2_2 += 20.0 * math.log2(max(4.0, P_hi)) * M_hi
            s2_22 = (2.0 * s + extra_calls_bits + math.log2(M) + math.log2(w2_22)) if w2_22 > 0 else -1e9
            s2_2 = 1.0 * s + extra_calls_bits + math.log2(M) + math.log2(w2_2)
            s2_tot = log2_add(s2_22, s2_2)
            tot = log2_add(prep, log2_add(s1_tot, s2_tot))
        else:
            tot = log2_add(prep, s1_tot)
        return tot, dict(
            prep=prep, s1_3a=s1_3a, s1_3b=s1_3b,
            fwht_pairs=fwht_step_pairs, tot_pairs=tot_step_pairs,
            J=J, M=M, K=K, r_sh=r_sh_bits,
        )

    best = eval_one(0.0)
    if kappa_mode == "k3":
        for r_sh in (4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0):
            cand = eval_one(r_sh)
            if cand[0] < best[0]:
                best = cand
    return best if return_info else best[0]


