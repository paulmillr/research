"""Pure-stdlib mathematical helpers shared by theta_solver (zero external engine imports).

Note: `_up`/`_dn` apply a conservative 4-ULP IEEE-754 safety margin checked against 50-digit
Decimal in `hardening.py` (heuristic outward guard, not full interval arithmetic over libm).
"""
import math

# Conservative Stage-0 overhead constant (dominates the <= 4 Kannan factor of Thm 1.1(2))
TIE_OVERHEAD_BITS = math.log2(12.0)
_BLICH_CACHE: dict = {}


def _up(x: float, ulps: int = 4) -> float:
    """Conservative upward 4-ULP IEEE-754 safety margin (not full interval arithmetic over libm)."""
    v = float(x)
    for _ in range(ulps):
        v = math.nextafter(v, math.inf)
    return v


def _dn(x: float, ulps: int = 4) -> float:
    """Conservative downward 4-ULP IEEE-754 safety margin (not full interval arithmetic over libm)."""
    v = float(x)
    for _ in range(ulps):
        v = math.nextafter(v, -math.inf)
    return v


_PI_UP = _up(math.pi)
_PI_DN = _dn(math.pi)
_LN2_DN = _dn(math.log(2.0))
_SQRT2_UP = _up(math.sqrt(2.0))
_SQRT2_DN = _dn(math.sqrt(2.0))
_INV_LN2_UP = _up(1.0 / _LN2_DN)
_INV_LN2_DN = _dn(1.0 / _up(math.log(2.0)))


def log2_add(a: float, b: float) -> float:
    if a < b:
        a, b = b, a
    if a - b > 60.0:
        return a
    return a + math.log2(1.0 + 2.0 ** (b - a))


def bitops_mv13(D: int, P_mv: float) -> float:
    """MV13 concrete bit-ops: J_steps = log2(P_mv) doubling steps * D * P_mv * log2(P_mv)."""
    P_eff = max(4.0, float(P_mv))
    J_steps = max(4.0, math.log2(P_eff))
    return math.log2(J_steps) + math.log2(D) + math.log2(P_eff) + math.log2(math.log2(P_eff))


def blichfeldt_rho_upper(r: int, u: float) -> float:
    """Outward-rounded rigorous Blichfeldt (1929) upper bound on log2(rho_u(S)) with closed-form tail.

    Uses directed IEEE-754 outward rounding (`_up`/`_dn`, 4 ULPs per op/transcendental) over a
    180-interval upper Riemann sum plus an explicit analytical exponential tail bound above R_hi.
    """
    if u <= 0.0 or not math.isfinite(u):
        raise ValueError(f"blichfeldt_rho_upper requires finite u > 0, got {u!r}")
    key = (r, u)
    if key in _BLICH_CACHE:
        return _BLICH_CACHE[key]
    if u < 1e-100:
        # Avoid u*u underflow: pi / u^2 > 3e200, so Blichfeldt integral tail < 1e-300 cleanly.
        res = _up(1e-300 / _LN2_DN)
        _BLICH_CACHE[key] = res
        return res
    if u > 1e100:
        # Exact closed-form log-space Blichfeldt upper bound (avoids u*u and R_hi overflow up to u=1e308):
        # Using sqrt(2) R + 1 <= (sqrt(2) + 1) R for R >= 1 and substituting t = sqrt(pi) R / u gives
        #   rho_u(S) <= 1 + ((r + 2) / 2) * ((sqrt(2) + 1) u / sqrt(pi))^r * Gamma((r + 2) / 2).
        ln_scale = _up(_up(math.log(_up(_SQRT2_UP + 1.0))) + _up(math.log(u)) - _dn(0.5 * _dn(math.log(_PI_DN))))
        li = _up(_up(math.log(0.5 * (r + 2))) + _up(r * ln_scale) + _up(math.lgamma(0.5 * (r + 2))))
        res = _up(_up(li + 1e-12) / _LN2_DN)
        _BLICH_CACHE[key] = res
        return res
    u2_up = _up(u * u)
    u2_dn = _dn(u * u)
    log_pref = _up(_up(math.log(0.5 * (r + 2))) + _up(math.log(_up(2.0 * _PI_UP / u2_dn))))
    alpha_1 = _dn(_dn(2.0 * _PI_DN / u2_up) - 1.0 - _up(_SQRT2_UP * r / _dn(_SQRT2_DN + 1.0)))
    if alpha_1 > 1.0:
        log_tail_1 = _up(
            log_pref
            - _dn(_PI_DN / u2_up)
            + _up(r * _up(math.log(_up(_SQRT2_UP + 1.0))))
            - _dn(math.log(alpha_1))
        )
        if log_tail_1 < -60.0:
            tail_val = _up(math.exp(log_tail_1)) if log_tail_1 > -700.0 else 1e-300
            res = _up(_up(math.log1p(tail_val)) / _LN2_DN)
            _BLICH_CACHE[key] = res
            return res
    R_pk = max(1.0, u * math.sqrt((r + 1.0) / (2.0 * math.pi)))
    R_hi = max(R_pk + 12.0 * u, 1.0 + 15.0 * u)
    steps = 180
    dR = (R_hi - 1.0) / steps
    dR_up = _up(dR)
    r_peak_e = u / math.sqrt(2.0 * math.pi)
    log_terms = []
    for k in range(steps):
        Rl = _dn(1.0 + k * dR)
        Rr = _up(1.0 + (k + 1) * dR)
        if Rl <= _up(r_peak_e) and _dn(r_peak_e) <= Rr:
            lre = _up(_up(math.log(_up(r_peak_e))) - 0.5)
        else:
            lre = max(
                _up(_up(math.log(Rl)) - _dn(_PI_DN * _dn(Rl * Rl) / u2_up)),
                _up(_up(math.log(Rr)) - _dn(_PI_DN * _dn(Rr * Rr) / u2_up)),
            )
        term_k = _up(
            log_pref
            + lre
            + _up(r * _up(math.log(_up(_SQRT2_UP * Rr + 1.0))))
            + _up(math.log(dR_up))
        )
        log_terms.append(term_k)
    R_hi_dn = _dn(R_hi)
    R_hi_up = _up(R_hi)
    alpha_tail = _dn(
        _dn(2.0 * _PI_DN * R_hi_dn / u2_up)
        - _up(1.0 / R_hi_dn)
        - _up(_SQRT2_UP * r / _dn(_SQRT2_DN * R_hi_dn + 1.0))
    )
    assert alpha_tail > 0.0, f"Tail decay rate non-positive at r={r}, u={u}, R_hi={R_hi}"
    log_tail = _up(
        log_pref
        + _up(math.log(R_hi_up))
        - _dn(_PI_DN * _dn(R_hi_dn * R_hi_dn) / u2_up)
        + _up(r * _up(math.log(_up(_SQRT2_UP * R_hi_up + 1.0))))
        - _dn(math.log(alpha_tail))
    )
    log_terms.append(log_tail)
    ml = max(log_terms)
    if ml < -600.0:
        res = _up(len(log_terms) * math.exp(-600.0) / _LN2_DN)
    else:
        acc = 0.0
        for v in log_terms:
            acc = _up(acc + _up(math.exp(_up(v - ml))))
        li = _up(ml + _up(math.log(acc)))
        if li < 500.0:
            res = _up(_up(math.log2(_up(1.0 + _up(math.exp(li))))))
        else:
            res = _up(_up(li + 1e-12) / _LN2_DN)
    _BLICH_CACHE[key] = res
    return res


def exact_shell_log2_E(s: int, scale_lam1_sq: float) -> float:
    """Outward-rounded upper bound on log2(sum_{r>=1} (2r)^s exp(-pi * scale_lam1_sq * (r-1)^2)).

    Raises ValueError for scale_lam1_sq <= 0. Never clamps tiny positive inputs: uses an exact
    closed-form unimodal Gamma upper bound when scale_lam1_sq < 1e-6, and outward-rounded direct
    summation plus an analytical geometric tail bound otherwise.
    """
    if scale_lam1_sq <= 0.0 or not math.isfinite(scale_lam1_sq):
        raise ValueError(f"exact_shell_log2_E requires finite scale_lam1_sq > 0, got {scale_lam1_sq!r}")
    eff_lam_dn = _dn(scale_lam1_sq)
    if eff_lam_dn <= 0.0:
        eff_lam_dn = scale_lam1_sq
    if scale_lam1_sq < 1e-6:
        # Exact unimodal integral upper bound for all c = pi * scale_lam1_sq > 0:
        #   sum_{r>=1} (2r)^s e^{-c(r-1)^2} <= 2^s + 4^s * ( (s/(2 e c))^{s/2} + (1/2) c^{-(s+1)/2} Gamma((s+1)/2) )
        # Split ln(c) = ln(pi) + ln(eff_lam) to prevent subnormal underflow on tiny positive inputs (e.g. 5e-324).
        ln_c_dn = _dn(_dn(math.log(_PI_DN)) + _dn(math.log(eff_lam_dn)))
        log2_t0 = float(s)
        ln_peak = _up(0.5 * s * _up(math.log(float(s)) - _dn(math.log(2.0 * math.e)) - ln_c_dn))
        ln_int = _up(-_dn(math.log(2.0)) - 0.5 * (s + 1) * ln_c_dn + _up(math.lgamma(0.5 * (s + 1))))
        log2_t1 = _up(2.0 * s + _up(ln_peak * _INV_LN2_UP))
        log2_t2 = _up(2.0 * s + _up(ln_int * _INV_LN2_UP))
        m_hi = max(log2_t0, log2_t1, log2_t2)
        acc = _up(
            _up(2.0 ** _up(log2_t0 - m_hi))
            + _up(_up(2.0 ** _up(log2_t1 - m_hi)) + _up(2.0 ** _up(log2_t2 - m_hi)))
        )
        return _up(m_hi + _up(math.log2(acc)))
    if eff_lam_dn > 1e100 or _dn(_PI_DN * eff_lam_dn) > 700.0 + 4.0 * s:
        # Avoid overflow on large scale_lam1_sq (e.g. 1e308): for r >= 2,
        # (2r)^s exp(-pi * eff_lam * (r-1)^2) < 2^s * 2^{-1000}, so log2(sum) < s + 2^{-998} < _up(float(s)).
        return _up(float(s))
    r_peak = math.sqrt(s / (2.0 * math.pi * scale_lam1_sq)) + 1.0
    r_max = max(60, int(4.0 * r_peak + 4.0 * math.sqrt(s) + 40))
    terms = []
    max_t = -float("inf")
    r_stop = r_max
    for r in range(1, r_max + 1):
        if r == 1:
            log2_t = float(s)
        else:
            log2_t = _up(
                _up(s * _up(math.log2(2.0 * r)))
                - _dn(_PI_DN * eff_lam_dn * ((r - 1) ** 2) * _INV_LN2_DN)
            )
        terms.append(log2_t)
        if log2_t > max_t:
            max_t = log2_t
        if r > r_peak + 5.0 and log2_t < max_t - 80.0:
            r_stop = r
            break
    # Rigorous geometric tail bound for all r > r_stop:
    # ratio(r+1 / r) = ((r+1)/r)^s * exp(-pi * eff_lam * (2r - 1)) < 1/2 once past peak
    log2_ratio = _up(
        _up(s * _up(math.log2(_up((r_stop + 1.0) / r_stop))))
        - _dn(_PI_DN * eff_lam_dn * (2.0 * r_stop - 1.0) * _INV_LN2_DN)
    )
    if log2_ratio < -1.0:
        # sum_{k>=1} ratio^k = ratio / (1 - ratio) < 2 * ratio <= 1 * last_term
        terms.append(_up(terms[-1] + log2_ratio + 1.0))
    else:
        # Fallback: continue summing until ratio < 1/2
        r = r_stop + 1
        while True:
            log2_t = _up(
                _up(s * _up(math.log2(2.0 * r)))
                - _dn(_PI_DN * eff_lam_dn * ((r - 1) ** 2) * _INV_LN2_DN)
            )
            terms.append(log2_t)
            if log2_t > max_t:
                max_t = log2_t
            log2_ratio = _up(
                _up(s * _up(math.log2(_up((r + 1.0) / r))))
                - _dn(_PI_DN * eff_lam_dn * (2.0 * r - 1.0) * _INV_LN2_DN)
            )
            if log2_ratio < -1.0 and log2_t < max_t - 80.0:
                terms.append(_up(log2_t + log2_ratio + 1.0))
                break
            r += 1
    acc = 0.0
    for t in terms:
        acc = _up(acc + _up(2.0 ** _up(t - max_t)))
    return _up(max_t + _up(math.log2(acc)))


def exact_cartan_level_Q(s: int, j: int, M: int, K: float, J: int, K_Y=None, lam1_sq: float = math.sqrt(3.0) / 2.0):
    """Unconditional global 2^s-coset rotational-GOE upper-half-plane Cartan bound at level j."""
    if s < 1 or j < 0 or M < 1 or J < 1 or K < 0.0 or lam1_sq <= 0.0:
        raise ValueError(f"Invalid domain parameters: s={s}, j={j}, M={M}, K={K}, J={J}, lam1_sq={lam1_sq}")
    if K_Y is None:
        K_Y = 0.5 * s
    elif K_Y < 0.0:
        raise ValueError(f"K_Y must be >= 0, got {K_Y}")
    eff_log2 = j + math.log2(lam1_sq)
    if eff_log2 > 800.0:
        # Asymptotic exact regime: 2^j * lam1_sq > 2^800 so all r >= 2 shells are < 2^{-10^200},
        # while the r = 1 shell contributes (2 * 1)^s = 2^s => exact_shell_log2_E = s (NOT 0!).
        log2_E_strip = float(s) + 1e-12
        log2_E_anchor = float(s) + 1e-12
        ln_E_strip = log2_E_strip * math.log(2.0)
        ln_E1 = log2_E_anchor * math.log(2.0)
        beta_sc = (81.0 / (16.0 * math.pi * lam1_sq)) * (ln_E1 + 3.5)
        inv_one_minus_r = 2.0 * (beta_sc + 1.0)
        ln_M_y0_over_c = ln_E_strip + 0.5 * math.pi * K_Y * lam1_sq + math.log(1.0 / 0.95)
        c_part = (4.0 * math.pi * math.e * (beta_sc + 1.0)) / (16.0 * beta_sc) * (1.0 + 1e-12)
    else:
        sc_lam1_sq = math.ldexp(lam1_sq, j)
        log2_E_strip = exact_shell_log2_E(s, 0.5 * sc_lam1_sq)
        log2_E_anchor = exact_shell_log2_E(s, sc_lam1_sq)
        ln_E_strip = log2_E_strip * math.log(2.0)
        ln_E1 = log2_E_anchor * math.log(2.0)
        beta_sc = (81.0 / (16.0 * math.pi * lam1_sq)) * (ln_E1 + 3.5)
        inv_one_minus_r = 2.0 * (beta_sc + 1.0)
        ln_M_y0_over_c = ln_E_strip + 0.5 * math.pi * K_Y * lam1_sq + math.log(1.0 / 0.95)
        if j <= 1000:
            sc = math.ldexp(1.0, j)
            n_int = math.ceil(sc / (16.0 * beta_sc))
            n_int_over_sc = n_int / sc
        else:
            # Exact upper bound for j > 1000 without float overflow: ceil(x)/x <= 1/y + 2^{-j}
            n_int_over_sc = (1.0 / (16.0 * beta_sc)) + math.ldexp(1.0, -1000)
        c_part = n_int_over_sc * (4.0 * math.pi * math.e * (beta_sc + 1.0))
    ln_inv_eta = s * math.log(2.0) + math.log(
        max(10.0, 1250.0 * M * M * (K + 1.0) * J * (2.0 * math.sqrt(2.0 * s) + 6.0) * math.sqrt(s))
    )
    Q_pt = (2.0 * inv_one_minus_r * ln_M_y0_over_c * (1.0 + math.log(2.0 * c_part) + ln_inv_eta)) / math.log(2.0)
    N_a = (Q_pt + log2_E_strip) * math.log(2.0) / math.log(8.0 / 7.0)
    Q_circ = 13.0 * (Q_pt + log2_E_strip) + N_a * math.log2(3.5 * ((16.0 * math.e * J) ** 4))
    return log2_E_strip, Q_pt, Q_circ, N_a


def cartan_inner_bits(
    s: int,
    B_prec: float,
    kappa_mode: str,
    regime: str = "cartan_certified",
    extra_calls_bits: float = 0.0,
    K_Y_mult: float = 0.5,
) -> float:
    """Exact audited inner rank-s complex Riemann theta bit-ops for k3 & k2."""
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

    log2_E0 = exact_shell_log2_E(s, 0.5 * lam1_eff)
    M = math.ceil((B_prec + log2_E0 + 5.0) / math.log2(2.0 + math.sqrt(3.0)))
    M += M % 2

    P_init = B_prec
    J = max(4, 3 * s if kappa_mode == "k2" else 8)
    K = float(max(4, math.ceil(J * math.log(2.0) / math.log(4.0 / 3.0))))
    for _ in range(8):
        if kappa_mode == "k3":
            J = max(4, math.ceil(math.log2(max(2.0, s + P_init))) + 2)
        else:
            J = 3 * s + math.ceil(math.log2(
                max(16.0, 500.0 * (P_init + s + 4.0) * K_Y * (2.0 * math.sqrt(2.0 * s) + 6.0) * M * M / lam1_base)
            ))
        K = float(max(4, math.ceil(J * math.log(2.0) / math.log(4.0 / 3.0))))
        if regime == "empirical_pivot":
            Q0 = float(s + 16)
            Qc0 = 4.0 * Q0 + 4.0 * log2_E0
            N_a0 = 2.0 * Q0
            sum_loss = J * (Qc0 + s + log2_E0 + 6.0)
        elif regime == "cartan_certified":
            _, Q0, Qc0, N_a0 = exact_cartan_level_Q(s, 0, M, K, J, K_Y=K_Y_eff, lam1_sq=lam1_eff)
            sum_loss = 0.0
            for j in range(min(J, 12)):
                lE, _, Qc, _ = exact_cartan_level_Q(s, j, M, K, J, K_Y=K_Y_eff, lam1_sq=lam1_eff)
                sum_loss += Qc + s + lE + 6.0
            if J > 12:
                lE12, _, Qc12, _ = exact_cartan_level_Q(s, 12, M, K, J, K_Y=K_Y_eff, lam1_sq=lam1_eff)
                sum_loss += (J - 12) * (Qc12 + s + lE12 + 6.0)
        else:
            raise ValueError(regime)
        P_init = B_prec + sum_loss

    d = math.ceil((P_init + log2_E0) / math.log2(5.0 / 4.0))

    if kappa_mode == "k3":
        P_b = max(4.0, float(B_prec))
        stage0 = 2.0 * s + extra_calls_bits + TIE_OVERHEAD_BITS + bitops_mv13(s, P_b)
        stage1a = 3.0 * s + extra_calls_bits + 2.0 + 2.0 * math.log2(s) + math.log2(P_b) + math.log2(math.log2(P_b))
        stage1b = 2.0 * s + extra_calls_bits + 2.0 * math.log2(s) + math.log2(P_init) + math.log2(math.log2(P_init))
        prep = log2_add(log2_add(stage0, stage1a), stage1b)
    else:
        P_mv = max(B_prec, 6.0 * s + 64.0)
        stage0 = math.log2(M) + 2.0 * s + extra_calls_bits + TIE_OVERHEAD_BITS + bitops_mv13(s, P_mv)
        stage1 = math.log2(M) + 2.0 * s + extra_calls_bits + 2.0 + 2.0 * math.log2(s) + math.log2(P_mv) + math.log2(math.log2(P_mv))
        prep = log2_add(stage0, stage1)

    stage3a_mults = 16.0 * d + 8.0 * d * math.log2(4.0 * d) + 16.0 * d * math.log2(P_init)
    stage3a = (
        2.0 * s + extra_calls_bits + math.log2(M) + math.log2(K) + math.log2(J)
        + math.log2(stage3a_mults) + math.log2(P_init) + math.log2(math.log2(P_init))
    )
    steps_3b = max(16.0, 20.0 * (Q0 + N_a0))
    d_loc = max(16.0, math.ceil(5.0 * Qc0))
    stage3b = (
        1.0 * s + extra_calls_bits + math.log2(M) + math.log2(K) + math.log2(J)
        + math.log2(8.0 * steps_3b * d_loc * math.log2(d_loc))
        + math.log2(P_init) + math.log2(math.log2(P_init))
    )
    return log2_add(prep, log2_add(stage3a, stage3b))
