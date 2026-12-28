#!/usr/bin/env python3
"""Tier 3A Bridge: Convert a `libthetasolver-cert-v1` JSON certificate into a
Lean 4 kernel-verified proof using `ThetaSolver.CertKernel` (zero-Mathlib pure-`Init`
shards, ~45 MB baseline RSS) + `ThetaSolver.CertChecker` (final Mathlib soundness
linker over `ℝ`, 0 `sorry`, 0 `admit`, 0 `native_decide`, standard axioms only).

4-Layer OOM Defense in Depth:
  1. Zero-Mathlib `CertKernel` shards (75x smaller RSS than importing Mathlib per worker).
  2. Two-dimensional `O(1)`-RAM decomposition:
       - `VR_half` is partitioned into blocks of `<= --vrq-block-size` (default 2,048),
         merged via `vrq_merge_voronoi_sound` so `U_pack` stays <= ~220 KB even at s = 14.
       - Cosets are partitioned into shards auto-sized inversely with `U_pack` byte-length,
         merged via 2-level hierarchical zero-Mathlib `CertG`/`CertJ` joins.
  3. Dynamic `/proc/meminfo` RAM-aware worker clamping + Lean native `-M` heap cap +
     per-process wall-clock timeout.
  4. Live OS-level aggregate `VmRSS` watchdog polling `/proc/<pid>/status` every 100 ms
     across all active `lean` children and immediately `SIGKILL`ing the worker pool if
     aggregate RSS ever exceeds `min(--max-total-mem-mb, 45% of MemAvailable)`.

Usage:
  python3 cert_to_lean.py path/to/cert.json -o /tmp/CheckCert.lean
  python3 cert_to_lean.py path/to/cert.json --verify
  python3 cert_to_lean.py path/to/cert.json --verify --jobs 8 --max-total-mem-mb 16384
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time


# ============================================================================
# 1. Exact Rational / Integer / SWAR Precomputation (immune to python -O)
# ============================================================================

MAX_RANK = 20
MAX_VR = 1 << 20
MAX_STEPS = 100_000


def require(cond: bool, msg: str = "Invalid certificate") -> None:
    if not cond:
        raise ValueError(msg)


def F(s: object) -> Fraction:
    require(isinstance(s, str) and len(s) > 0, f"Expected rational string, got {type(s).__name__}")
    try:
        return Fraction(s)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"Invalid rational {s!r}: {exc}") from exc


_INT_STR_RE = re.compile(r"^[+-]?\d+$")


def strict_int(x: object, name: str = "integer") -> int:
    """Strictly parse an exact integer from JSON (rejects bool, float, and non-integer strings)."""
    if type(x) is int:
        return x
    if isinstance(x, str) and _INT_STR_RE.match(x.strip()):
        return int(x.strip())
    raise ValueError(f"Expected exact integer for {name}, got {type(x).__name__} ({x!r})")


def lcm_all(vals: list[int]) -> int:
    res = 1
    for v in vals:
        if v > 0:
            res = math.lcm(res, v)
    return res


def exact_ldlt(Y: list[list[Fraction]]) -> tuple[list[list[Fraction]], list[Fraction]]:
    s = len(Y)
    require(1 <= s <= MAX_RANK, f"Matrix rank {s} out of range")
    for i in range(s):
        require(len(Y[i]) == s, "Matrix not square")
        for j in range(i + 1, s):
            require(Y[i][j] == Y[j][i], f"Matrix not symmetric at ({i},{j})")
    L = [[Fraction(0)] * s for _ in range(s)]
    D = [Fraction(0)] * s
    for i in range(s):
        L[i][i] = Fraction(1)
        s_diag = Y[i][i] - sum(L[i][k] * L[i][k] * D[k] for k in range(i))
        require(s_diag > 0, f"Matrix not SPD at pivot {i}: {s_diag}")
        D[i] = s_diag
        for j in range(i + 1, s):
            L[j][i] = (Y[j][i] - sum(L[j][k] * L[i][k] * D[k] for k in range(i))) / D[i]
    return L, D


def clear_ldlt_int(Y: list[list[Fraction]]) -> tuple[int, list[int], list[int], list[int], int]:
    """Return (D_Y, Y_Z_flat, L_Z_flat, P_num, P_den) for `checkLDLTInt`."""
    s = len(Y)
    D_Y = lcm_all([Y[i][j].denominator for i in range(s) for j in range(s)])
    Y_Z = [int(Y[i][j] * D_Y) for i in range(s) for j in range(s)]
    L, D = exact_ldlt(Y)
    L_den = [lcm_all([L[i][k].denominator for i in range(s)]) for k in range(s)]
    L_Z = [int(L[i][k] * L_den[k]) for i in range(s) for k in range(s)]
    D_eff = [D[k] * D_Y / (L_den[k] * L_den[k]) for k in range(s)]
    P_den = lcm_all([d.denominator for d in D_eff])
    P_num = [int(d * P_den) for d in D_eff]
    for i in range(s):
        require(L_Z[i * s + i] > 0 and P_num[i] > 0, f"Non-positive LDL^T pivot at {i}")
        for j in range(s):
            if i < j:
                require(L_Z[i * s + j] == 0, f"Upper triangle non-zero at ({i},{j})")
            lhs = P_den * Y_Z[i * s + j]
            rhs = sum(L_Z[i * s + k] * P_num[k] * L_Z[j * s + k] for k in range(s))
            require(lhs == rhs, f"LDL^T mismatch at ({i},{j}): {lhs} != {rhs}")
    return D_Y, Y_Z, L_Z, P_num, P_den


def deduplicate_vr_half(vr: list[list[int]], s: int) -> list[list[int]]:
    """Collapse centrally symmetric `±u` pairs in `VR(Y)` into `VR_half`, validating non-zero,
    no duplicates, exact central symmetry (`-u in vr`), and exact integer HNF Z^s-spanning."""
    require(2 * s <= len(vr) <= MAX_VR, f"Invalid VR length {len(vr)} for s={s}")
    vr_set: set[tuple[int, ...]] = set()
    for r, u in enumerate(vr):
        require(len(u) == s, f"VR[{r}] wrong length")
        require(any(x != 0 for x in u), f"Zero vector in VR at {r}")
        tu = tuple(u)
        require(tu not in vr_set, f"Duplicate vector in VR at {r}")
        vr_set.add(tu)
    for tu in vr_set:
        require(tuple(-x for x in tu) in vr_set, "VR is not centrally symmetric (-u missing)")

    seen: set[tuple[int, ...]] = set()
    half: list[list[int]] = []
    for u in vr:
        tu = tuple(u)
        tneg = tuple(-x for x in u)
        if tu in seen or tneg in seen:
            continue
        canon = tu
        for x in tu:
            if x != 0:
                if x < 0:
                    canon = tneg
                break
        seen.add(canon)
        half.append(list(canon))
    require(len(half) >= s, f"VR_half too small: {len(half)} < {s}")

    # Exact integer Hermite Normal Form (Z^s-spanning) check: rejects proper sublattices such as 3Z^s
    hnf_rows: list[list[int]] = [list(u) for u in half]
    piv_row = 0
    for col in range(s):
        while True:
            nz = [r for r in range(piv_row, len(hnf_rows)) if hnf_rows[r][col] != 0]
            if not nz:
                break
            r_min = min(nz, key=lambda r: abs(hnf_rows[r][col]))
            hnf_rows[piv_row], hnf_rows[r_min] = hnf_rows[r_min], hnf_rows[piv_row]
            if hnf_rows[piv_row][col] < 0:
                hnf_rows[piv_row] = [-x for x in hnf_rows[piv_row]]
            if len(nz) == 1:
                break
            p_val = hnf_rows[piv_row][col]
            for r in range(piv_row + 1, len(hnf_rows)):
                if hnf_rows[r][col] != 0:
                    q = hnf_rows[r][col] // p_val
                    for c in range(col, s):
                        hnf_rows[r][c] -= q * hnf_rows[piv_row][c]
        require(
            piv_row < len(hnf_rows) and hnf_rows[piv_row][col] == 1,
            f"VR does not Z-span Z^{s} at column {col} "
            f"(HNF pivot={hnf_rows[piv_row][col] if piv_row < len(hnf_rows) else 0})",
        )
        piv_row += 1
    return half


def pack_vectors(vecs: list[list[int]]) -> tuple[int, int, list[int]]:
    """Bit-pack integer vectors into `List Nat`: returns `(b_bits, C_off, packed_words)`."""
    all_coords = [x for v in vecs for x in v]
    min_c = min(all_coords) if all_coords else 0
    max_c = max(all_coords) if all_coords else 0
    C_off = max(0, -min_c)
    max_sh = max_c + C_off
    b_bits = max(1, max_sh.bit_length())
    words = []
    for v in vecs:
        w = 0
        for i, x in enumerate(v):
            sh = x + C_off
            require(0 <= sh < (1 << b_bits), "Packed vector coordinate out of bit range")
            w |= sh << (i * b_bits)
        words.append(w)
    return b_bits, C_off, words


def prepare_swar_slot(
    Y: list[list[Fraction]],
    vr: list[list[int]],
    v_dbl_list: list[list[int]],
    t_vec: list[Fraction],
    d_list: list[Fraction],
    gap_list: list[Fraction],
    check_anti: bool,
    strict_gap: bool = True,
) -> dict:
    """Compute exact cleared-denominator pure-`Nat` SWAR parameters & witnesses for one slot."""
    s = len(Y)
    n_cosets = 1 << s
    require(len(v_dbl_list) == n_cosets, f"v_dbl_list length {len(v_dbl_list)} != {n_cosets}")
    require(len(d_list) == n_cosets, f"d_list length {len(d_list)} != {n_cosets}")
    require(len(gap_list) == n_cosets, f"gap_list length {len(gap_list)} != {n_cosets}")
    require(len(t_vec) == s, f"t_vec length {len(t_vec)} != {s}")
    D_Y = lcm_all([Y[i][j].denominator for i in range(s) for j in range(s)])
    Y_Z = [int(Y[i][j] * D_Y) for i in range(s) for j in range(s)]
    D_t = lcm_all([x.denominator for x in t_vec])
    t_Z = [int(x * D_t) for x in t_vec]

    require(isinstance(vr, list), "vr must be a list")
    require(isinstance(v_dbl_list, list), "v_dbl_list must be a list")
    vr_int = [[strict_int(x, f"vr[{r}][{c}]") for c, x in enumerate(row)] for r, row in enumerate(vr)]
    v_dbl_int = [[strict_int(x, f"v_dbl[{a}][{c}]") for c, x in enumerate(row)] for a, row in enumerate(v_dbl_list)]
    for a, row in enumerate(v_dbl_int):
        require(len(row) == s, f"v_dbl_list[{a}] wrong length")
        for i in range(s):
            require((row[i] & 1) == ((a >> i) & 1), f"v_dbl_list[{a}][{i}] parity mismatch")
    if all(x == 0 for x in t_vec):
        require(all(x == 0 for x in v_dbl_int[0]), "Unshifted a=0 minimizer v_dbl[0] must be 0")
        require(d_list[0] == 0, f"Unshifted a=0 distance d[0]={d_list[0]} must be 0")
    vr_half = deduplicate_vr_half(vr_int, s)
    M = len(vr_half)
    require(M >= 1, "Empty VR_half")
    b_u, C_u, vr_packed = pack_vectors(vr_half)
    b_v, C_v, v_packed_list = pack_vectors(v_dbl_int)

    vr_idx: dict[tuple[int, ...], int] = {tuple(u): m for m, u in enumerate(vr_half)}

    C_Y = max(0, -min(Y_Z))
    Y_sh = [v + C_Y for v in Y_Z]
    Y_entry_max = max(Y_sh)
    rowSumsY = [sum(Y_sh[i * s + j] for j in range(s)) for i in range(s)]
    sumAllY = sum(rowSumsY)

    C_w_global = max(0, max(D_t * C_v + 2 * t_Z[i] for i in range(s)))
    t_off = [C_w_global - D_t * C_v - 2 * t_Z[i] for i in range(s)]
    require(all(x >= 0 for x in t_off), "Negative t_off")
    W_max_global = D_t * (1 << b_v) + max(t_off)

    q_list = []
    sumU_list = []
    for u in vr_half:
        yu = [sum(Y_Z[i * s + j] * u[j] for j in range(s)) for i in range(s)]
        q_m = D_t * sum(u[i] * yu[i] for i in range(s))
        require(q_m > 0, "Non-positive VR quadratic form")
        q_list.append(q_m)
        sumU_list.append(sum(u[i] + C_u for i in range(s)))

    coset_rows = []
    min_ya = 0
    for a in range(n_cosets):
        v_dbl = v_dbl_int[a]
        W_a = [D_t * v_dbl[i] - 2 * t_Z[i] for i in range(s)]
        y_a = [sum(Y_Z[i * s + j] * W_a[j] for j in range(s)) for i in range(s)]
        min_ya = min(min_ya, min(y_a))
        d_num = sum(W_a[i] * y_a[i] for i in range(s))
        d_q = d_list[a] * (4 * D_t * D_t * D_Y)
        require(d_q.denominator == 1 and d_q.numerator == d_num, f"d_num mismatch at a={a}: {d_q} != {d_num}")
        g_q = gap_list[a] * (D_t * D_Y)
        if strict_gap:
            require(g_q.denominator == 1 and g_q.numerator > 0, f"non-positive/non-integer gap at a={a}: {g_q}")
        else:
            require(g_q.denominator == 1 and g_q.numerator >= 0, f"negative/non-integer gap at a={a}: {g_q}")
        g_num = g_q.numerator

        anti_opt = None
        if check_anti and a != 0:
            tv = tuple(v_dbl)
            tneg = tuple(-x for x in v_dbl)
            if tv in vr_idx:
                anti_opt = (vr_idx[tv], True)
            elif tneg in vr_idx:
                anti_opt = (vr_idx[tneg], False)
        coset_rows.append((a, v_packed_list[a], d_num, g_num, anti_opt, y_a))

    Q_max = max(max(q_list), max(g_num for (_, _, _, g_num, _, _) in coset_rows))
    C_y_global = max(0, -min_ya)
    U_base_max = max(q_list[m] + C_y_global * sumU_list[m] for m in range(M))
    L_base_max = max((Q_max - q_list[m]) + C_y_global * sumU_list[m] for m in range(M))

    need_Wy = s * Y_entry_max * max(1 << b_u, W_max_global, 1)
    W_y = max(32, need_Wy.bit_length() + 2)

    c_D = Q_max + s * C_u * C_y_global
    U_max = 1 << b_u
    need_H = 1
    for (_, _, _, g_num, _, y_a) in coset_rows:
        ySh = [x + C_y_global for x in y_a]
        Y_a_max = max(ySh)
        sumY = sum(ySh)
        c_hi = (Q_max - g_num) + C_u * sumY
        c_lo = C_u * sumY + g_num
        need_H = max(
            need_H,
            s * U_max * Y_a_max + c_D,
            U_base_max + c_hi + g_num,
            L_base_max + c_lo,
        )
    raw_W = need_H.bit_length() + 2
    W = max(32, ((raw_W + 31) // 32) * 32)
    require(need_H < (1 << (W - 1)), "SWAR bit-width overflow")

    return {
        "s": s,
        "D_Y": D_Y,
        "Y_Z": Y_Z,
        "Y_sh": Y_sh,
        "rowSumsY": rowSumsY,
        "sumAllY": sumAllY,
        "D_t": D_t,
        "t_Z": t_Z,
        "t_off": t_off,
        "b_u": b_u,
        "C_u": C_u,
        "b_v": b_v,
        "C_v": C_v,
        "C_Y": C_Y,
        "Y_entry_max": Y_entry_max,
        "C_w_global": C_w_global,
        "W_y": W_y,
        "W": W,
        "Q_max": Q_max,
        "U_base_max": U_base_max,
        "L_base_max": L_base_max,
        "C_y_global": C_y_global,
        "vr_packed": vr_packed,
        "q_list": q_list,
        "check_anti": check_anti,
        "strict_gap": strict_gap,
        "cosets": [(a, vp, dn, gn, ao) for (a, vp, dn, gn, ao, _) in coset_rows],
        "M_half": M,
    }


def _top_tail_bound_ub(s: int, j: int, tau_re: Fraction, gap_min: Fraction, lam1_sq: Fraction) -> float:
    """Conservative upper bound on Theorem 1.1 Mod-2r tail at level j and real scale tau_re > 0."""
    if tau_re <= 0 or gap_min <= 0 or lam1_sq <= 0:
        return float("inf")
    scale = float(tau_re) * float(1 << j)
    # Inner shell S_a(lam1_sq): <= (2^s - 1) terms with excess >= gap_min
    exp_in = math.pi * scale * float(gap_min)
    t_in = ((1 << s) - 1) * math.exp(-exp_in) if exp_in < 700.0 else 0.0
    # Outer shells r >= 2: sum_{r >= 2} (2r)^s exp(-pi * scale * lam1_sq * (r-1)^2)
    c0 = math.pi * scale * float(lam1_sq)
    t_out = 0.0
    for r in range(2, 64):
        ex = c0 * ((r - 1) ** 2)
        if ex > 700.0:
            break
        term = ((2 * r) ** s) * math.exp(-ex)
        t_out += term
        if r >= 4 and term < 1e-18 * (t_out + 1e-300):
            break
    return t_in + t_out


def prepare_disk_steps_z(
    s1: dict,
    s: int,
    lam1_sq: Fraction,
    min_gap: Fraction,
) -> tuple[int, int, int, list[str]]:
    s1_bound = s1.get("bound", "l1_n_minus_1")
    require(
        s1_bound in ("l1_n_minus_1", "parseval_l2_7_10"),
        f"Unsupported Stage-1 bound mode: {s1_bound!r}",
    )
    use_parseval = (s1_bound == "parseval_l2_7_10")
    require(isinstance(s1.get("tau_start"), list) and len(s1["tau_start"]) == 2, "Invalid Stage-1 tau_start")
    require(isinstance(s1.get("tau_end"), list) and len(s1["tau_end"]) == 2, "Invalid Stage-1 tau_end")
    ts_re, ts_im = F(s1["tau_start"][0]), F(s1["tau_start"][1])
    te_re, te_im = F(s1["tau_end"][0]), F(s1["tau_end"][1])
    require(ts_re > 0 and ts_im == 0, f"Stage-1 tau_start must lie on positive real axis, got ({ts_re}, {ts_im})")
    require(te_re == 1 and te_im == 0, f"Stage-1 tau_end must be (1, 0), got ({te_re}, {te_im})")
    start_den = lcm_all([ts_re.denominator, ts_im.denominator])
    start_re = int(ts_re * start_den)
    start_im = int(ts_im * start_den)
    steps = s1["steps"]
    require(isinstance(steps, list) and 0 <= len(steps) <= MAX_STEPS, "Invalid Stage-1 steps list")
    if len(steps) == 0:
        require(ts_re == 1 and ts_im == 0, "Empty Stage-1 steps allowed only when tau_start == (1, 0)")
    steps_lean = []
    prev_re, prev_im = ts_re, ts_im
    for si, st in enumerate(steps):
        n_use = st["N_use"]
        require(type(n_use) is int and (n_use == 0 or 3 <= n_use <= 100_000), f"Invalid N_use={n_use} (must be 0 or >= 3)")
        cur_re = F(st["t_cur"][0])
        cur_im = F(st["t_cur"][1])
        nxt_re = F(st["t_nxt"][0])
        nxt_im = F(st["t_nxt"][1])
        require(cur_re == prev_re and cur_im == prev_im, f"Stage-1 disk chain discontinuity at step {si}")
        rho = F(st["rho"])
        rho_samp = (Fraction(10, 7) * rho) if (use_parseval and n_use > 0) else rho
        delta = F(st["delta"])
        require(
            rho > 0 and rho <= rho_samp and rho_samp < delta and cur_re - delta > 0,
            f"Invalid Stage-1 disk geometry at step {si}: rho={rho}, rho_samp={rho_samp}, delta={delta}, cur_re={cur_re}",
        )
        require(
            (nxt_re - cur_re) ** 2 + (nxt_im - cur_im) ** 2 <= rho * rho,
            f"Stage-1 step {si} endpoint outside closed disk |t_nxt - t_cur| <= rho",
        )
        if n_use == 0:
            # Constant-disk tail jump: enforce valid j_top >= 1 and rigorous level-0 tail < 1/8 on |t - t_cur| <= rho
            j_top_s = st.get("j_top")
            require(type(j_top_s) is int and 1 <= j_top_s <= 256, f"N_use=0 step {si} missing valid j_top >= 1")
            min_re_disk = cur_re - rho
            tail_ub = _top_tail_bound_ub(s, 0, min_re_disk, min_gap, lam1_sq)
            require(
                tail_ub < 0.125,
                f"Forged N_use=0 tail jump at step {si}: level-0 tail_ub={tail_ub:.3e} >= 1/8 on Re(t) >= {min_re_disk}",
            )
        prev_re, prev_im = nxt_re, nxt_im
        vals = [cur_re, cur_im, nxt_re, nxt_im, rho, rho_samp, delta]
        den = lcm_all([v.denominator for v in vals])
        ints = [int(v * den) for v in vals]
        is_tail = "true" if n_use == 0 else "false"
        steps_lean.append(
            f"  ⟨{ints[0]}, {ints[1]}, {ints[2]}, {ints[3]}, {ints[4]}, {ints[5]}, {ints[6]}, {den}, {n_use}, {is_tail}⟩"
        )
    require(prev_re == 1 and prev_im == 0, f"Stage-1 disk chain ended at ({prev_re}, {prev_im}) != (1, 0)")
    return start_re, start_im, start_den, steps_lean


def _mat_mul_q(A: list[list[Fraction]], B: list[list[Fraction]]) -> list[list[Fraction]]:
    m, k, n = len(A), len(B), len(B[0])
    return [[sum(A[i][p] * B[p][j] for p in range(k)) for j in range(n)] for i in range(m)]


def extract_cert_slots(cert: dict) -> dict:
    """Parse certificate JSON into Stage-0 LDL^T, Stage-1 disk steps, and SWAR Voronoi slots."""
    require(isinstance(cert, dict), "Certificate must be a JSON object")
    require(cert.get("format") == "libthetasolver-cert-v1", f"Unsupported format: {cert.get('format')}")
    s = cert["s"]
    require(type(s) is int and 1 <= s <= MAX_RANK, f"Rank s={s} out of range [1, {MAX_RANK}]")
    require("M_nodes" in cert, "Certificate missing M_nodes")
    M_nodes = cert["M_nodes"]
    require(
        isinstance(M_nodes, int) and not isinstance(M_nodes, bool) and M_nodes == 1,
        f"Lean Tier-3A exporter currently supports M_nodes == 1 only (direct or --aux-shift); "
        f"got M_nodes={M_nodes} (refusing to silently drop interpolation nodes)",
    )
    require("shifted" in cert and type(cert["shifted"]) is bool, "Certificate missing boolean shifted flag")
    shifted = cert["shifted"]
    st0 = cert["stage0"]
    U = [[strict_int(x, f"stage0.U[{i}][{j}]") for j, x in enumerate(row)] for i, row in enumerate(st0["U"])]
    Uinv = [[strict_int(x, f"stage0.U_inv[{i}][{j}]") for j, x in enumerate(row)] for i, row in enumerate(st0["U_inv"])]
    require(len(U) == s and all(len(r) == s for r in U), "U wrong shape")
    require(len(Uinv) == s and all(len(r) == s for r in Uinv), "U_inv wrong shape")
    U_q = [[Fraction(x) for x in row] for row in U]
    Uinv_q = [[Fraction(x) for x in row] for row in Uinv]
    prod_U = _mat_mul_q(U_q, Uinv_q)
    for i in range(s):
        for j in range(s):
            require(prod_U[i][j] == (1 if i == j else 0), "U * U_inv != I")

    X_in = [[F(x) for x in row] for row in cert["input"]["X"]]
    Y_in = [[F(x) for x in row] for row in cert["input"]["Y"]]
    X_red = [[F(x) for x in row] for row in st0["X_red"]]
    Y_red = [[F(x) for x in row] for row in st0["Y_red"]]
    require(len(X_in) == s and all(len(r) == s for r in X_in), "input.X wrong shape")
    require(len(Y_in) == s and all(len(r) == s for r in Y_in), "input.Y wrong shape")
    for i in range(s):
        for j in range(i + 1, s):
            require(X_in[i][j] == X_in[j][i], f"input.X not symmetric at ({i},{j})")
            require(Y_in[i][j] == Y_in[j][i], f"input.Y not symmetric at ({i},{j})")
    require(len(X_red) == s and all(len(r) == s for r in X_red), "X_red wrong shape")
    require(len(Y_red) == s and all(len(r) == s for r in Y_red), "Y_red wrong shape")
    U_T = [[U_q[j][i] for j in range(s)] for i in range(s)]
    require(X_red == _mat_mul_q(_mat_mul_q(U_T, X_in), U_q), "X_red != U^T X U")
    require(Y_red == _mat_mul_q(_mat_mul_q(U_T, Y_in), U_q), "Y_red != U^T Y U")
    D_Y_in = lcm_all([Y_in[i][j].denominator for i in range(s) for j in range(s)])
    Y_in_Z = [int(Y_in[i][j] * D_Y_in) for i in range(s) for j in range(s)]
    ldlt_red = clear_ldlt_int(Y_red)

    n_cosets = 1 << s
    require("red_to_orig" in st0 and isinstance(st0["red_to_orig"], list) and len(st0["red_to_orig"]) == n_cosets,
            "stage0.red_to_orig missing or wrong length")
    red_to_orig = [strict_int(x, f"stage0.red_to_orig[{a}]") for a, x in enumerate(st0["red_to_orig"])]
    require(len(set(red_to_orig)) == n_cosets, "stage0.red_to_orig not a permutation")
    for a_red in range(n_cosets):
        a_orig = 0
        for i in range(s):
            bit = sum(U[i][j] * ((a_red >> j) & 1) for j in range(s)) & 1
            a_orig |= bit << i
        require(red_to_orig[a_red] == a_orig, f"stage0.red_to_orig mismatch at {a_red}")

    u_prime = w_prime = t_prime = None
    if shifted:
        for key in ("u", "w"):
            require(key in cert["input"] and isinstance(cert["input"][key], list) and len(cert["input"][key]) == s,
                    f"Shifted certificate missing valid input.{key}")
        for key in ("m_qp", "k_qp", "u_prime", "w_prime", "t_prime"):
            require(key in st0 and isinstance(st0[key], list) and len(st0[key]) == s,
                    f"Shifted certificate missing valid stage0.{key}")
        require("phi_qp_exp" in st0, "Shifted certificate missing required stage0.phi_qp_exp")
        u_in = [F(x) for x in cert["input"]["u"]]
        w_in = [F(x) for x in cert["input"]["w"]]
        m_qp = [strict_int(x, f"stage0.m_qp[{i}]") for i, x in enumerate(st0["m_qp"])]
        k_qp = [strict_int(x, f"stage0.k_qp[{i}]") for i, x in enumerate(st0["k_qp"])]
        u_prime = [F(x) for x in st0["u_prime"]]
        w_prime = [F(x) for x in st0["w_prime"]]
        t_prime = [F(x) for x in st0["t_prime"]]
        u_red = [sum(U_q[j][i] * u_in[j] for j in range(s)) for i in range(s)]
        w_red = [sum(U_q[j][i] * w_in[j] for j in range(s)) for i in range(s)]
        for i in range(s):
            require(w_prime[i] == w_red[i] + sum(Y_red[i][j] * m_qp[j] for j in range(s)),
                    f"stage0.w_prime[{i}] != (U^T w_in + Y_red m_qp)[{i}]")
            require(sum(Y_red[i][j] * t_prime[j] for j in range(s)) == -w_prime[i],
                    f"(Y_red t_prime)[{i}] != -w_prime[{i}]")
            require(u_prime[i] == u_red[i] + sum(X_red[i][j] * m_qp[j] for j in range(s)) - k_qp[i],
                    f"stage0.u_prime[{i}] != (U^T u_in + X_red m_qp - k_qp)[{i}]")
            require(abs(t_prime[i]) <= Fraction(1, 2), f"stage0.t_prime[{i}] outside [-1/2, 1/2]")
            require(abs(u_prime[i]) <= Fraction(1, 2), f"stage0.u_prime[{i}] outside [-1/2, 1/2]")
        phi_qp = F(st0["phi_qp_exp"])
        m_q = [Fraction(x) for x in m_qp]
        quad_xm = sum(m_q[i] * sum(X_red[i][j] * m_q[j] for j in range(s)) for i in range(s))
        phi_chk = quad_xm + 2 * sum(m_q[i] * u_red[i] for i in range(s))
        require(phi_qp == phi_chk, "stage0.phi_qp_exp mismatch")
    else:
        require(cert["input"].get("u") is None and cert["input"].get("w") is None,
                "Unshifted certificate unexpectedly contains input.u or input.w")
        for key in ("m_qp", "k_qp", "u_prime", "w_prime", "t_prime", "phi_qp_exp", "dz_red"):
            require(st0.get(key) is None, f"Unshifted certificate unexpectedly contains stage0.{key}")

    raw_nodes = cert.get("nodes")
    is_aux = "aux_shift" in cert and cert["aux_shift"] is not None
    has_nodes = (raw_nodes is not None) and not (is_aux and raw_nodes == [])
    require(is_aux != has_nodes, "Certificate must contain exactly one of 'aux_shift' or 'nodes'")
    slots: list[dict] = []
    ldlt_node0 = None

    if is_aux:
        ac = cert["aux_shift"]
        require(isinstance(ac, dict), "aux_shift must be an object")
        s1 = ac["stage1"]
        is_unsh_z = ac["is_unshifted_z"]
        require(type(is_unsh_z) is bool, "aux_shift.is_unshifted_z must be bool")
        if not shifted:
            require(is_unsh_z is True, "Unshifted certificate cannot have aux_shift.is_unshifted_z == False")
        elif is_unsh_z:
            require("t_prime" in st0 and "u_prime" in st0, "Shifted certificate missing stage0.t_prime/u_prime")
            t_p_chk = [F(x) for x in st0["t_prime"]]
            u_p_chk = [F(x) for x in st0["u_prime"]]
            require(all(x == 0 for x in t_p_chk) and all(x == 0 for x in u_p_chk),
                    "aux_shift.is_unshifted_z == True requires zero reduced shift (t_prime, u_prime)")
        require("base_voronoi" in ac and isinstance(ac["base_voronoi"], dict),
                "aux_shift certificate missing required aux_shift.base_voronoi")
        bvor = ac["base_voronoi"]
        require("d0_red" in st0, "aux_shift certificate missing stage0.d0_red")
        d0_red = [F(x) for x in st0["d0_red"]]
        n_cosets = 1 << s
        sw_base0 = prepare_swar_slot(
            Y=Y_red,
            vr=bvor["vr"],
            v_dbl_list=bvor["v0_0_doubled"],
            t_vec=[Fraction(0)] * s,
            d_list=d0_red,
            gap_list=[Fraction(0)] * n_cosets,
            check_anti=False,
            strict_gap=False,
        )
        sw_base0["tag"] = "base0"
        sw_base0["uses_Y0"] = False
        slots.append(sw_base0)
        if shifted:
            require("dz_red" in st0 and "t_prime" in st0, "Shifted aux_shift certificate missing stage0.dz_red/t_prime")
            require("v0_z_doubled" in bvor and bvor["v0_z_doubled"] is not None,
                    "Shifted aux_shift certificate missing aux_shift.base_voronoi.v0_z_doubled")
            t_p_base = [F(x) for x in st0["t_prime"]]
            dz_red = [F(x) for x in st0["dz_red"]]
            if is_unsh_z:
                require(dz_red == d0_red, "aux_shift.is_unshifted_z == True requires dz_red == d0_red")
            sw_basez = prepare_swar_slot(
                Y=Y_red,
                vr=bvor["vr"],
                v_dbl_list=bvor["v0_z_doubled"],
                t_vec=t_p_base,
                d_list=dz_red,
                gap_list=[Fraction(0)] * n_cosets,
                check_anti=False,
                strict_gap=False,
            )
            sw_basez["tag"] = "basez"
            sw_basez["uses_Y0"] = False
            slots.append(sw_basez)
        else:
            require(bvor.get("v0_z_doubled") is None, "Unshifted aux_shift unexpectedly contains base_voronoi.v0_z_doubled")
        expected_slots = 2 if is_unsh_z else 4
        expected_ms = [1, 2] if is_unsh_z else [1, 2, 4, 5]
        require(ac.get("n_active") == expected_slots, f"aux_shift.n_active must be {expected_slots}")
        require(ac.get("active_ms") == expected_ms, f"aux_shift.active_ms must be {expected_ms}")
        raw_slots = ac["slots"]
        require(isinstance(raw_slots, list) and len(raw_slots) == expected_slots, "aux_shift.slots wrong count")
        seen_slot_ids: set[int] = set()
        t_list_aux: list[list[Fraction]] = []
        u_list_aux: list[list[Fraction]] = []
        min_gap_all: Fraction | None = None
        for idx, sl in enumerate(raw_slots):
            sid = sl["slot"]
            require(type(sid) is int and sid == idx and sid not in seen_slot_ids, f"Invalid/duplicate slot id {sid}")
            require(sl.get("m_id") == expected_ms[idx], f"aux_shift slot {idx} m_id mismatch")
            seen_slot_ids.add(sid)
            vor = sl["voronoi"]
            t_m = [F(x) for x in sl["t_m"]]
            u_m = [F(x) for x in sl["u_m"]]
            require(len(t_m) == s and len(u_m) == s, f"aux_shift slot {idx} t_m/u_m wrong length")
            t_list_aux.append(t_m)
            u_list_aux.append(u_m)
            g_list = [F(x) for x in vor["gap_z_per_coset"]]
            slot_min_g = min(g_list)
            if min_gap_all is None or slot_min_g < min_gap_all:
                min_gap_all = slot_min_g
            sw = prepare_swar_slot(
                Y=Y_red,
                vr=vor["vr"],
                v_dbl_list=vor["v0_z_doubled"],
                t_vec=t_m,
                d_list=[F(x) for x in vor["dz"]],
                gap_list=g_list,
                check_anti=False,
            )
            sw["tag"] = f"slot{sid}"
            sw["uses_Y0"] = False
            slots.append(sw)
        require([2 * x for x in t_list_aux[0]] == t_list_aux[1], "aux_shift t_2 != 2 t_1")
        require([2 * x for x in u_list_aux[0]] == u_list_aux[1], "aux_shift u_2 != 2 u_1")
        if not is_unsh_z:
            require(t_prime is not None and u_prime is not None, "Missing stage0.t_prime/u_prime")
            require([t_prime[i] + t_list_aux[0][i] for i in range(s)] == t_list_aux[2], "aux_shift t_4 != t' + t_1")
            require([u_prime[i] + u_list_aux[0][i] for i in range(s)] == u_list_aux[2], "aux_shift u_4 != u' + u_1")
            require([t_prime[i] + t_list_aux[1][i] for i in range(s)] == t_list_aux[3], "aux_shift t_5 != t' + 2 t_1")
            require([u_prime[i] + u_list_aux[1][i] for i in range(s)] == u_list_aux[3], "aux_shift u_5 != u' + 2 u_1")
        lam1_sq = min(4 * d0_red[a] for a in range(1, n_cosets))
        require(lam1_sq > 0 and min_gap_all is not None and min_gap_all > 0, "Invalid aux_shift lam1_sq/min_gap")
    else:
        nodes = cert.get("nodes")
        require(
            isinstance(nodes, list) and len(nodes) == 1,
            f"M_nodes == 1 certificate must contain exactly 1 node (got {len(nodes) if isinstance(nodes, list) else type(nodes).__name__})",
        )
        n0 = nodes[0]
        require(isinstance(n0, dict) and n0.get("k", 0) == 0, "node[0] invalid or k != 0")
        require(F(n0["zeta"]) == 0, f"M=1 node[0].zeta must be 0, got {n0.get('zeta')!r}")
        X0 = [[F(x) for x in row] for row in n0["X_k"]]
        require(X0 == X_red, "M=1 node[0].X_k must equal stage0.X_red")
        Y0 = [[F(x) for x in row] for row in n0["Y_k"]]
        require(Y0 == Y_red, "M=1 node[0].Y_k must equal stage0.Y_red")
        ldlt_node0 = clear_ldlt_int(Y0)
        vor = n0["voronoi"]
        s1 = n0["stage1"]
        d0_node = [F(x) for x in vor["d0"]]
        if "d0_red" in st0:
            require([F(x) for x in st0["d0_red"]] == d0_node, "stage0.d0_red != node[0].voronoi.d0")
        g0_list = [F(x) for x in vor["gap_0_per_coset"]]
        min_gap_all = min(g0_list)
        lam1_sq = min(4 * d0_node[a] for a in range(1, n_cosets))
        sw0 = prepare_swar_slot(
            Y=Y0,
            vr=vor["vr"],
            v_dbl_list=vor["v0_0_doubled"],
            t_vec=[Fraction(0)] * s,
            d_list=d0_node,
            gap_list=g0_list,
            check_anti=True,
        )
        sw0["tag"] = "u0"
        sw0["uses_Y0"] = True
        slots.append(sw0)

        has_sh_vor = ("v0_z_doubled" in vor and vor["v0_z_doubled"] is not None)
        if shifted:
            require(
                has_sh_vor and isinstance(vor["v0_z_doubled"], list) and len(vor["v0_z_doubled"]) == (1 << s),
                "Shifted direct certificate missing required voronoi.v0_z_doubled slot",
            )
            require("dz" in vor and "gap_z_per_coset" in vor, "Shifted direct certificate missing voronoi.dz or gap_z_per_coset")
            require(u_prime is not None and w_prime is not None and t_prime is not None, "Missing stage0 reduced shifts")
            for key, expected_v in (("u_k", u_prime), ("w_k", w_prime), ("t_k", t_prime)):
                require(key in n0, f"Shifted direct certificate missing node[0].{key}")
                val_k = [F(x) for x in n0[key]]
                require(val_k == expected_v, f"M=1 node[0].{key} must equal stage0 reduced shift")
            t_k = [F(x) for x in n0["t_k"]]
            dz_node = [F(x) for x in vor["dz"]]
            if "dz_red" in st0:
                require([F(x) for x in st0["dz_red"]] == dz_node, "stage0.dz_red != node[0].voronoi.dz")
            gz_list = [F(x) for x in vor["gap_z_per_coset"]]
            min_gap_all = min(min_gap_all, min(gz_list))
            swz = prepare_swar_slot(
                Y=Y0,
                vr=vor["vr"],
                v_dbl_list=vor["v0_z_doubled"],
                t_vec=t_k,
                d_list=dz_node,
                gap_list=gz_list,
                check_anti=False,
            )
            swz["tag"] = "sh"
            swz["uses_Y0"] = True
            slots.append(swz)
        else:
            require(not has_sh_vor, "Unshifted direct certificate unexpectedly contains voronoi.v0_z_doubled")
            for key in ("u_k", "w_k", "t_k"):
                require(n0.get(key) is None, f"Unshifted direct certificate unexpectedly contains node[0].{key}")
            for key in ("dz", "gap_z", "gap_z_per_coset"):
                require(vor.get(key) is None, f"Unshifted direct certificate unexpectedly contains voronoi.{key}")

    return {
        "s": s,
        "is_aux": is_aux,
        "U_flat": [U[i][j] for i in range(s) for j in range(s)],
        "Uinv_flat": [Uinv[i][j] for i in range(s) for j in range(s)],
        "D_Y_in": D_Y_in,
        "Y_in_Z": Y_in_Z,
        "ldlt_red": ldlt_red,
        "ldlt_node0": ldlt_node0,
        "slots": slots,
        "disk": prepare_disk_steps_z(s1, s, lam1_sq, min_gap_all),
    }


# ============================================================================
# 2. Compact Balanced-Tree Formatters (`VRQTree` & `CWTree`)
# ============================================================================

def fmt_int_list(xs: list[int]) -> str:
    return "[" + ", ".join(str(x) for x in xs) + "]"


def fmt_cw(c: tuple) -> str:
    a, vp, dn, gn, ao = c
    ao_s = "none" if ao is None else f"(some ({ao[0]}, {'true' if ao[1] else 'false'}))"
    return f"⟨{a}, {vp}, {dn}, {gn}, {ao_s}⟩"


def fmt_vrq_tree(vr_packed: list[int], q_list: list[int]) -> str:
    def build(lo: int, hi: int) -> str:
        n = hi - lo
        if n == 1:
            return f"(.L {vr_packed[lo]} {q_list[lo]})"
        mid = lo + n // 2
        return f"(.N {mid - lo} {build(lo, mid)} {build(mid, hi)})"
    return build(0, len(vr_packed))


def fmt_cw_tree(cosets: list[tuple]) -> str:
    def build(lo: int, hi: int) -> str:
        n = hi - lo
        if n == 1:
            return f"(.L {fmt_cw(cosets[lo])})"
        mid = lo + n // 2
        return f"(.N {build(lo, mid)} {build(mid, hi)})"
    return build(0, len(cosets))


def split_vrq_blocks(M: int, max_leaves: int = 2048) -> list[tuple[int, int]]:
    """Split `[0, M)` into balanced contiguous blocks each `<= max_leaves`."""
    blocks: list[tuple[int, int]] = []
    def rec(lo: int, hi: int) -> None:
        if hi - lo <= max_leaves:
            blocks.append((lo, hi))
        else:
            mid = lo + (hi - lo) // 2
            rec(lo, mid)
            rec(mid, hi)
    rec(0, M)
    return blocks


def build_named_vrq_expr(names: list[str], sizes: list[int]) -> tuple[str, int]:
    if len(names) == 1:
        return names[0], sizes[0]
    mid = len(names) // 2
    le, ls = build_named_vrq_expr(names[:mid], sizes[:mid])
    re, rs = build_named_vrq_expr(names[mid:], sizes[mid:])
    return f"(.N {ls} {le} {re})", ls + rs


def build_balanced_cw_tree_expr(names: list[str]) -> str:
    if len(names) == 1:
        return names[0]
    mid = len(names) // 2
    return f"(.N {build_balanced_cw_tree_expr(names[:mid])} {build_balanced_cw_tree_expr(names[mid:])})"


def _slot_meta_call(
    sw: dict, vrq_expr: str, m_off: int, cw_expr: str, base_prefix: str = ""
) -> str:
    s = sw["s"]
    tag = sw["tag"]
    ca = "true" if sw["check_anti"] else "false"
    sg = "true" if sw["strict_gap"] else "false"
    return (
        f"checkCWTreeMeta {s} {sw['D_t']} {sw['b_u']} {sw['C_u']} {sw['b_v']} {sw['C_v']} "
        f"{sw['C_Y']} {sw['C_w_global']} {sw['W_y']} {sw['W']} "
        f"{sw['Q_max']} {sw['U_base_max']} {sw['L_base_max']} {sw['C_y_global']} "
        f"{base_prefix}Y_pack_{tag} {base_prefix}rowSumsY_{tag} {base_prefix}t_off_{tag} "
        f"{vrq_expr} {m_off} {ca} {sg} {cw_expr}"
    )


def _slot_swar_call(
    sw: dict,
    blk_prefix: str,
    vrq_expr: str,
    m_off: int,
    cw_expr: str,
    base_prefix: str = "",
) -> str:
    s = sw["s"]
    tag = sw["tag"]
    ca = "true" if sw["check_anti"] else "false"
    return (
        f"Nat.beq (checkCWTreeSWARMask {s} {sw['D_t']} {sw['C_u']} {sw['b_v']} "
        f"{sw['C_Y']} {sw['C_w_global']} {sw['W_y']} {sw['W']} {sw['Q_max']} {sw['C_y_global']} "
        f"{base_prefix}Y_pack_{tag} {blk_prefix}U_pack {blk_prefix}U_base {blk_prefix}L_base "
        f"{blk_prefix}slotOnes {blk_prefix}slotMask {blk_prefix}hiBitMask "
        f"{base_prefix}rowSumsY_{tag} {base_prefix}t_off_{tag} "
        f"{m_off} {vrq_expr}.size {ca} {cw_expr}) {blk_prefix}hiBitMask"
    )


def _slot_conj_prop(sw: dict, vrq_expr: str, cw_list_expr: str, prefix: str = "") -> str:
    s = sw["s"]
    tag = sw["tag"]
    ca = "true" if sw["check_anti"] else "false"
    sg = "true" if sw["strict_gap"] else "false"
    return (
        f"    ({vrq_expr}.toList ≠ [] ∧ ∀ cw ∈ {cw_list_expr},\n"
        f"      let v_dbl : Fin {s} → ℤ := unpackVecZ {s} {sw['b_v']} {sw['C_v']} cw.v_packed\n"
        f"      let tQ : Fin {s} → ℚ := fun i => ({prefix}t_{tag}.getD i.val 0 : ℚ) / ({sw['D_t']} : ℚ)\n"
        f"      let wR : Fin {s} → ℝ := vecQToR (fun i => halfIntVec v_dbl i - tQ i)\n"
        f"      let YR : Matrix (Fin {s}) (Fin {s}) ℝ := flatMatR {s} {sw['D_Y']} {prefix}Y_{tag}\n"
        f"      let dR : ℝ := (cw.d_num : ℝ) / (4 * ({sw['D_t']} : ℝ) ^ 2 * ({sw['D_Y']} : ℝ))\n"
        f"      let gR : ℝ := (cw.g_num : ℝ) / (({sw['D_t']} : ℝ) * ({sw['D_Y']} : ℝ))\n"
        f"      (∀ i : Fin {s}, v_dbl i % 2 = (((cw.a_idx / 2 ^ i.val) % 2 : ℕ) : ℤ)) ∧\n"
        f"      (quadFormR YR wR = dR) ∧ ({sg} = true → (0 : ℝ) < gR) ∧\n"
        f"      (∀ m < {vrq_expr}.toList.length,\n"
        f"        let u : Fin {s} → ℤ := unpackVecZ {s} {sw['b_u']} {sw['C_u']} ({vrq_expr}.toList.getD m (0, 0)).1\n"
        f"        quadFormR YR wR ≤ quadFormR YR (wR + intVecR u) ∧\n"
        f"        quadFormR YR wR ≤ quadFormR YR (wR + intVecR (-u)) ∧\n"
        f"        (¬({ca} = true ∧ ∀ i : Fin {s}, v_dbl i + u i = 0) → dR + gR ≤ quadFormR YR (wR + intVecR u)) ∧\n"
        f"        (¬({ca} = true ∧ ∀ i : Fin {s}, v_dbl i - u i = 0) → dR + gR ≤ quadFormR YR (wR + intVecR (-u)))))"
    )


def emit_lean(cert: dict) -> str:
    """Emit a self-contained single-file Lean 4 SWAR proof (best for s <= 10 or negative controls)."""
    info = extract_cert_slots(cert)
    s = info["s"]
    D_Y_r, Y_Z_r, L_Z_r, P_num_r, P_den_r = info["ldlt_red"]
    start_re, start_im, start_den, steps_lean = info["disk"]

    lines = [
        "import ThetaSolver.CertChecker",
        "",
        "set_option maxRecDepth 200000",
        "set_option maxHeartbeats 20000000",
        "",
        "open CertKernel CertChecker Matrix",
        "",
        "namespace CertInstance",
        "",
        f"def U_flat : List ℤ := {fmt_int_list(info['U_flat'])}",
        f"def Uinv_flat : List ℤ := {fmt_int_list(info['Uinv_flat'])}",
        f"def Y_in_Z : List ℤ := {fmt_int_list(info['Y_in_Z'])}",
        f"def Y_red_Z : List ℤ := {fmt_int_list(Y_Z_r)}",
        f"def L_red_Z : List ℤ := {fmt_int_list(L_Z_r)}",
        f"def P_red_num : List ℕ := {fmt_int_list(P_num_r)}",
    ]
    if info["ldlt_node0"] is not None:
        D_Y_0, Y_Z_0, L_Z_0, P_num_0, P_den_0 = info["ldlt_node0"]
        lines += [
            f"def Y0_Z : List ℤ := {fmt_int_list(Y_Z_0)}",
            f"def L0_Z : List ℤ := {fmt_int_list(L_Z_0)}",
            f"def P0_num : List ℕ := {fmt_int_list(P_num_0)}",
        ]
    lines.append("")
    for sw in info["slots"]:
        tag = sw["tag"]
        W_y, W = sw["W_y"], sw["W"]
        y_alias = "Y0_Z" if sw["uses_Y0"] else "Y_red_Z"
        lines += [
            f"abbrev Y_{tag} : List Int := {y_alias}",
            f"def Y_sh_{tag} : List Nat := {fmt_int_list(sw['Y_sh'])}",
            f"def rowSumsY_{tag} : List Nat := {fmt_int_list(sw['rowSumsY'])}",
            f"def t_{tag} : List Int := {fmt_int_list(sw['t_Z'])}",
            f"def t_off_{tag} : List Nat := {fmt_int_list(sw['t_off'])}",
            f"def Y_pack_{tag} : Nat := packYMat {s} {W_y} Y_sh_{tag}",
            f"def vrq_{tag} : VRQTree := {fmt_vrq_tree(sw['vr_packed'], sw['q_list'])}",
            f"def U_pack_{tag} : Nat := packUFromTree {s} {sw['b_u']} {W} vrq_{tag}",
            f"def U_base_{tag} : Nat := Nat.shiftLeft (packUBaseFromTree {s} {sw['b_u']} {W} {sw['C_y_global']} vrq_{tag}) (Nat.mul (Nat.sub {s} 1) {W})",
            f"def L_base_{tag} : Nat := Nat.shiftLeft (packLBaseFromTree {s} {sw['b_u']} {W} {sw['Q_max']} {sw['C_y_global']} vrq_{tag}) (Nat.mul (Nat.sub {s} 1) {W})",
            f"def slotOnes_{tag} : Nat := Nat.shiftLeft (repOnes (Nat.mul (Nat.sub (Nat.mul 2 {s}) 1) {W}) vrq_{tag}.size) (Nat.mul (Nat.sub {s} 1) {W})",
            f"def slotMask_{tag} : Nat := Nat.mul slotOnes_{tag} (Nat.sub (Nat.shiftLeft 1 {W}) 1)",
            f"def hiBitMask_{tag} : Nat := Nat.shiftLeft slotOnes_{tag} (Nat.sub {W} 1)",
            f"def cws_{tag} : CWTree := {fmt_cw_tree(sw['cosets'])}",
            f"private lemma h_hdr_{tag} : checkSlotMeta {s} {sw['D_Y']} {sw['D_t']} {sw['b_u']} {sw['C_u']} "
            f"{sw['b_v']} {sw['C_v']} {sw['C_Y']} {sw['Y_entry_max']} {sw['C_w_global']} {W_y} {W} "
            f"Y_{tag} t_{tag} Y_sh_{tag} rowSumsY_{tag} t_off_{tag} {sw['sumAllY']} Y_pack_{tag} vrq_{tag} = true := rfl",
            f"private lemma h_qtree_{tag} : checkQTree {s} {sw['D_t']} {sw['b_u']} {sw['C_u']} {sw['C_Y']} {W_y} "
            f"{sw['Q_max']} {sw['U_base_max']} {sw['L_base_max']} {sw['C_y_global']} "
            f"Y_pack_{tag} rowSumsY_{tag} {sw['sumAllY']} vrq_{tag} = true := rfl",
            f"private lemma h_meta_{tag} : {_slot_meta_call(sw, f'vrq_{tag}', 0, f'cws_{tag}')} = true := rfl",
            f"private lemma h_swar_{tag} : Nat.beq (checkCWTreeSWARMask {s} {sw['D_t']} {sw['C_u']} {sw['b_v']} "
            f"{sw['C_Y']} {sw['C_w_global']} {W_y} {W} {sw['Q_max']} {sw['C_y_global']} "
            f"Y_pack_{tag} U_pack_{tag} U_base_{tag} L_base_{tag} slotOnes_{tag} slotMask_{tag} hiBitMask_{tag} "
            f"rowSumsY_{tag} t_off_{tag} 0 vrq_{tag}.size {'true' if sw['check_anti'] else 'false'} cws_{tag}) hiBitMask_{tag} = true := rfl",
            "",
        ]
    lines += [
        "def s1_steps_Z : List DiskStepZ := [",
        ",\n".join(steps_lean),
        "]",
        "",
        "private def checkCongruenceFlat (s D_in D_red : Nat) (U_flat Y_in_Z Y_red_Z : List Int) : Bool :=",
        "  (0 < D_in) && (0 < D_red) &&",
        "  (U_flat.length == s * s) && (Y_in_Z.length == s * s) && (Y_red_Z.length == s * s) &&",
        "  allRange s (fun i =>",
        "    allRange s (fun j =>",
        "      let rhs := sumRangeInt s (fun a =>",
        "        sumRangeInt s (fun b =>",
        "          U_flat.getD (a * s + i) 0 * Y_in_Z.getD (a * s + b) 0 * U_flat.getD (b * s + j) 0))",
        "      ((D_in : Int) * Y_red_Z.getD (i * s + j) 0 == (D_red : Int) * rhs)))",
        "",
        "private lemma checkCongruenceFlat_sound (s D_in D_red : ℕ) (U_flat Y_in_Z Y_red_Z : List ℤ)",
        "    (h : checkCongruenceFlat s D_in D_red U_flat Y_in_Z Y_red_Z = true) :",
        "    flatMatQ s D_red Y_red_Z =",
        "      ((flatMatZ s U_flat).map (Int.cast : ℤ → ℚ))ᵀ *",
        "      flatMatQ s D_in Y_in_Z *",
        "      ((flatMatZ s U_flat).map (Int.cast : ℤ → ℚ)) := by",
        "  dsimp only [checkCongruenceFlat] at h",
        "  simp only [Bool.and_eq_true, decide_eq_true_eq, allRange_eq_true, beq_iff_eq] at h",
        "  obtain ⟨⟨⟨⟨⟨hDin, hDred⟩, _⟩, _⟩, _⟩, hall⟩ := h",
        "  have hDinQ : (D_in : ℚ) ≠ 0 := by exact_mod_cast hDin.ne'",
        "  have hDredQ : (D_red : ℚ) ≠ 0 := by exact_mod_cast hDred.ne'",
        "  ext i j",
        "  have hij := hall i.val i.isLt j.val j.isLt",
        "  rw [sumRangeInt_eq_fin] at hij",
        "  have hij' : (D_in : ℤ) * Y_red_Z.getD (i.val * s + j.val) 0 =",
        "      (D_red : ℤ) * ∑ a : Fin s, ∑ b : Fin s,",
        "        U_flat.getD (a.val * s + i.val) 0 * Y_in_Z.getD (a.val * s + b.val) 0 *",
        "        U_flat.getD (b.val * s + j.val) 0 := by",
        "    simpa [sumRangeInt_eq_fin] using hij",
        "  have hq : (D_in : ℚ) * (Y_red_Z.getD (i.val * s + j.val) 0 : ℚ) =",
        "      (D_red : ℚ) * ∑ a : Fin s, ∑ b : Fin s,",
        "        (U_flat.getD (a.val * s + i.val) 0 : ℚ) * (Y_in_Z.getD (a.val * s + b.val) 0 : ℚ) *",
        "        (U_flat.getD (b.val * s + j.val) 0 : ℚ) := by",
        "    exact_mod_cast hij'",
        "  simp only [flatMatQ, flatMatZ, Matrix.mul_apply, Matrix.transpose_apply,",
        "             Matrix.map_apply, Matrix.of_apply, Finset.sum_mul]",
        "  rw [Finset.sum_comm]",
        "  have hsum : (∑ a : Fin s, ∑ b : Fin s,",
        "      (U_flat.getD (a.val * s + i.val) 0 : ℚ) * ((Y_in_Z.getD (a.val * s + b.val) 0 : ℚ) / (D_in : ℚ)) *",
        "      (U_flat.getD (b.val * s + j.val) 0 : ℚ)) =",
        "      (∑ a : Fin s, ∑ b : Fin s,",
        "        (U_flat.getD (a.val * s + i.val) 0 : ℚ) * (Y_in_Z.getD (a.val * s + b.val) 0 : ℚ) *",
        "        (U_flat.getD (b.val * s + j.val) 0 : ℚ)) / (D_in : ℚ) := by",
        "    simp only [Finset.sum_div]",
        "    refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => ?_",
        "    ring",
        "  rw [hsum, div_eq_div_iff hDredQ hDinQ]",
        "  linarith",
        "",
        f"private lemma h_uni : checkUnimodularFlat {s} U_flat Uinv_flat = true := rfl",
        f"private lemma h_cong : checkCongruenceFlat {s} {info['D_Y_in']} {D_Y_r} U_flat Y_in_Z Y_red_Z = true := rfl",
        f"private lemma h_spd_red : checkLDLTInt {s} {D_Y_r} Y_red_Z L_red_Z P_red_num {P_den_r} = true := rfl",
    ]
    if info["ldlt_node0"] is not None:
        lines.append(
            f"private lemma h_spd0 : checkLDLTInt {s} {D_Y_0} Y0_Z L0_Z P0_num {P_den_0} = true := rfl"
        )
    lines.append(
        f"private lemma h_s1_chain : checkDiskChainZ ({start_re}) ({start_im}) {start_den} s1_steps_Z = true := rfl"
    )
    lines.append("")

    conjs = [
        f"    (flatMatZ {s} U_flat * flatMatZ {s} Uinv_flat = 1 ∧ "
        f"flatMatZ {s} Uinv_flat * flatMatZ {s} U_flat = 1)",
        f"    (flatMatQ {s} {D_Y_r} Y_red_Z = ((flatMatZ {s} U_flat).map (Int.cast : ℤ → ℚ))ᵀ * "
        f"flatMatQ {s} {info['D_Y_in']} Y_in_Z * ((flatMatZ {s} U_flat).map (Int.cast : ℤ → ℚ)))",
        f"    ((flatMatQ {s} {D_Y_r} Y_red_Z).IsSymm ∧ "
        f"∀ v : Fin {s} → ℝ, v ≠ 0 → 0 < quadFormR (flatMatR {s} {D_Y_r} Y_red_Z) v)",
    ]
    if info["ldlt_node0"] is not None:
        conjs.append(
            f"    ((flatMatQ {s} {D_Y_0} Y0_Z).IsSymm ∧ "
            f"∀ v : Fin {s} → ℝ, v ≠ 0 → 0 < quadFormR (flatMatR {s} {D_Y_0} Y0_Z) v)"
        )
    for sw in info["slots"]:
        tag = sw["tag"]
        conjs.append(_slot_conj_prop(sw, f"vrq_{tag}", f"cws_{tag}.toList"))
    conjs.append(
        f"    checkDiskChain (({start_re} : ℚ) / {start_den}, ({start_im} : ℚ) / {start_den}) "
        f"(s1_steps_Z.map DiskStepZ.toDiskStep) = true"
    )

    lines.append("theorem stage0_and_node0_kernel_verified :")
    lines.append(" ∧\n".join(conjs) + " := by")
    lines.append("  have hYred := checkLDLTInt_spd_sound _ _ _ _ _ _ h_spd_red")
    if info["ldlt_node0"] is not None:
        lines.append("  have hY0 := checkLDLTInt_spd_sound _ _ _ _ _ _ h_spd0")
    lead = "checkUnimodularFlat_sound _ _ _ h_uni, checkCongruenceFlat_sound _ _ _ _ _ _ h_cong, hYred, "
    if info["ldlt_node0"] is not None:
        lead += "hY0, "
    slot_terms = []
    for sw in info["slots"]:
        tag = sw["tag"]
        hy = "hY0.1" if sw["uses_Y0"] else "hYred.1"
        ca = "true" if sw["check_anti"] else "false"
        sg = "true" if sw["strict_gap"] else "false"
        lines.append(
            f"  have h_head_{tag} : checkSlotHeader {s} {sw['D_Y']} {sw['D_t']} {sw['b_u']} {sw['C_u']} "
            f"{sw['b_v']} {sw['C_v']} {sw['C_Y']} {sw['Y_entry_max']} {sw['C_w_global']} {sw['W_y']} {sw['W']} "
            f"{sw['Q_max']} {sw['U_base_max']} {sw['L_base_max']} {sw['C_y_global']} "
            f"Y_{tag} t_{tag} Y_sh_{tag} rowSumsY_{tag} t_off_{tag} {sw['sumAllY']} Y_pack_{tag} vrq_{tag} = true := "
            f"(Bool.and_eq_true _ _).mpr ⟨h_hdr_{tag}, h_qtree_{tag}⟩"
        )
        slot_terms.append(
            f"checkCWTreeSWAR_sound {s} {sw['D_Y']} {sw['D_t']} {sw['b_u']} {sw['C_u']} "
            f"{sw['b_v']} {sw['C_v']} {sw['C_Y']} {sw['Y_entry_max']} {sw['C_w_global']} {sw['W_y']} {sw['W']} "
            f"{sw['Q_max']} {sw['U_base_max']} {sw['L_base_max']} {sw['C_y_global']} "
            f"Y_{tag} t_{tag} Y_sh_{tag} rowSumsY_{tag} t_off_{tag} {sw['sumAllY']} "
            f"Y_pack_{tag} U_pack_{tag} U_base_{tag} L_base_{tag} slotOnes_{tag} slotMask_{tag} hiBitMask_{tag} "
            f"vrq_{tag} 0 {ca} {sg} cws_{tag} {hy} (Eq.refl U_pack_{tag}) (Eq.refl U_base_{tag}) "
            f"(Eq.refl L_base_{tag}) (Eq.refl slotOnes_{tag}) (Eq.refl slotMask_{tag}) (Eq.refl hiBitMask_{tag}) "
            f"h_head_{tag} h_meta_{tag} h_swar_{tag}"
        )
    mid = ", ".join(slot_terms) + ", " if slot_terms else ""
    lines.append(f"  exact ⟨{lead}{mid}checkDiskChainZ_sound _ _ _ _ h_s1_chain⟩")
    lines += [
        "",
        "end CertInstance",
        "#print axioms CertInstance.stage0_and_node0_kernel_verified",
        "",
    ]
    return "\n".join(lines)


# ============================================================================
# 3. 4-Layer OOM-Safe Zero-Mathlib VR-Block + Coset-Shard Verification Engine
# ============================================================================

def get_mem_available_mb() -> int:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except Exception:
        pass
    return 8192


def _read_proc_rss_kb(pid: int) -> tuple[int, int]:
    rss = 0
    hwm = 0
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1])
                elif line.startswith("VmHWM:"):
                    hwm = int(line.split()[1])
    except Exception:
        pass
    return rss, hwm


class AggregateRSSWatchdog:
    """Layer 4 OOM Defense: polls OS `VmRSS` across all active child `lean` PIDs every 100 ms
    and immediately `SIGKILL`s the entire pool if aggregate RSS ever exceeds `budget_mb`."""

    def __init__(self, budget_mb: int) -> None:
        self.budget_kb = budget_mb * 1024
        self._lock = threading.Lock()
        self._procs: dict[int, subprocess.Popen] = {}
        self._stop = threading.Event()
        self.tripped = False
        self.trip_msg = ""
        self.peak_total_kb = 0
        self.peak_worker_kb = 0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def register(self, proc: subprocess.Popen) -> bool:
        with self._lock:
            if self.tripped:
                kill_now = True
            else:
                self._procs[proc.pid] = proc
                kill_now = False
        if kill_now:
            try:
                proc.kill()
            except Exception:
                pass
            return False
        return True

    def unregister(self, proc: subprocess.Popen) -> None:
        rss, hwm = _read_proc_rss_kb(proc.pid)
        with self._lock:
            self.peak_worker_kb = max(self.peak_worker_kb, rss, hwm)
            self._procs.pop(proc.pid, None)

    def kill_all(self, reason: str) -> None:
        with self._lock:
            self.tripped = True
            self.trip_msg = reason
            procs = list(self._procs.values())
        for p in procs:
            try:
                p.kill()
            except Exception:
                pass

    def _run(self) -> None:
        while not self._stop.wait(0.1):
            with self._lock:
                pids = list(self._procs.keys())
            tot = 0
            for pid in pids:
                rss, hwm = _read_proc_rss_kb(pid)
                tot += rss
                if hwm > self.peak_worker_kb:
                    self.peak_worker_kb = hwm
                if rss > self.peak_worker_kb:
                    self.peak_worker_kb = rss
            if tot > self.peak_total_kb:
                self.peak_total_kb = tot
            if tot > self.budget_kb:
                self.kill_all(
                    f"Aggregate Lean RSS {tot / 1024:.0f} MiB exceeded hard safety budget "
                    f"{self.budget_kb / 1024:.0f} MiB; terminated worker pool cleanly to prevent OOM."
                )
                return

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)


def auto_cosets_per_shard(sw: dict, vrq_block_size: int, worker_mem_mb: int) -> int:
    """Layer 2 OOM Defense: size coset shards inversely with per-block `U_pack` byte-length."""
    s = sw["s"]
    M_blk = min(sw["M_half"], vrq_block_size)
    W = sw["W"]
    u_pack_bytes = max(1, M_blk * (2 * s - 1) * W // 8)
    usable_bytes = max(256 * 1024 * 1024, int((worker_mem_mb - 700) * 1024 * 1024))
    per_coset_bytes = max(1024 * 1024, u_pack_bytes * 70)
    k = max(4, min(256, usable_bytes // per_coset_bytes))
    p = 1
    while p * 2 <= k:
        p *= 2
    return p


def verify_sharded(
    cert: dict,
    lean_dir: str,
    env: dict,
    jobs: int,
    max_total_mem_mb: int,
    max_worker_mem_mb: int,
    cosets_per_shard_override: int | None,
    timeout_s: int,
    vrq_block_size: int = 2048,
    verbose: bool = True,
) -> int:
    """Zero-Mathlib 2D VR-block × coset-shard verification with 4-layer OOM defense."""
    info = extract_cert_slots(cert)
    s = info["s"]
    D_Y_r, Y_Z_r, L_Z_r, P_num_r, P_den_r = info["ldlt_red"]
    start_re, start_im, start_den, steps_lean = info["disk"]

    avail_mb = get_mem_available_mb()
    avail_cap_mb = max(256, int(avail_mb * 0.45))
    safe_budget_mb = max(256, min(max_total_mem_mb, avail_cap_mb))
    worker_mb = max(256, min(max_worker_mem_mb, max(512, safe_budget_mb // max(1, jobs))))
    max_safe_jobs = max(1, safe_budget_mb // max(worker_mb, 512))
    eff_jobs = max(1, min(jobs, max_safe_jobs, os.cpu_count() or 1))
    lean_m_shard = max(256, min(3584, worker_mb))
    lean_m_link = max(256, min(8192, safe_budget_mb))

    if verbose:
        print(
            f"[OOM-Defense] MemAvailable={avail_mb} MiB, hard_budget={safe_budget_mb} MiB, "
            f"eff_jobs={eff_jobs} (req={jobs}), worker_cap={worker_mb} MiB, "
            f"vrq_block_size={vrq_block_size}, timeout={timeout_s}s",
            flush=True,
        )

    watchdog = AggregateRSSWatchdog(safe_budget_mb)
    t0 = time.monotonic()

    try:
        with tempfile.TemporaryDirectory(prefix="theta_lean_k_") as td:
            lp_proc = subprocess.run(
                ["lake", "-d", lean_dir, "env", "printenv", "LEAN_PATH"],
                env=env, capture_output=True, text=True, check=True, timeout=timeout_s,
            )
            run_env = env.copy()
            run_env["LEAN_PATH"] = td + os.pathsep + lp_proc.stdout.strip()

            def run_lean(src: str, out_olean: str | None, mem_mib: int) -> tuple[int, str, str]:
                if watchdog.tripped:
                    return 137, "", watchdog.trip_msg
                cmd = ["lean", "-M", str(mem_mib), "-R", td, src]
                if out_olean is not None:
                    cmd += ["-o", out_olean]
                proc = subprocess.Popen(
                    cmd, env=run_env, cwd=td,
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                )
                if not watchdog.register(proc):
                    proc.communicate()
                    return 137, "", watchdog.trip_msg
                try:
                    out, err = proc.communicate(timeout=timeout_s)
                    rc = proc.returncode
                except subprocess.TimeoutExpired:
                    proc.kill()
                    out, err = proc.communicate()
                    rc = 124
                    err = (err or "") + f"\n[TIMEOUT] Lean exceeded {timeout_s}s on {os.path.basename(src)}"
                finally:
                    watchdog.unregister(proc)
                return rc, out, err

            def run_pool(tasks: list[tuple[str, str, str]], mem_mib: int, label: str = "") -> int:
                n_tot = len(tasks)
                if n_tot == 0:
                    return 0
                t_p = time.monotonic()
                done_cnt = 0
                next_rep = max(1, n_tot // 10)
                with ThreadPoolExecutor(max_workers=eff_jobs) as ex:
                    futs = {
                        ex.submit(run_lean, src, olean, mem_mib): mod
                        for (mod, src, olean) in tasks
                    }
                    for fut in as_completed(futs):
                        mod = futs[fut]
                        rc, out, err = fut.result()
                        if rc != 0:
                            watchdog.kill_all(f"{mod} failed (rc={rc})")
                            sys.stderr.write(f"[FAIL {mod} rc={rc}]\n" + out + err)
                            return rc
                        done_cnt += 1
                        if verbose and label and (done_cnt == n_tot or done_cnt % next_rep == 0):
                            el = time.monotonic() - t_p
                            eta = (n_tot - done_cnt) * el / max(done_cnt, 1)
                            print(
                                f"    {label} {done_cnt}/{n_tot} ({100*done_cnt/n_tot:.0f}%) "
                                f"elapsed={el:.1f}s eta={eta:.1f}s "
                                f"peak_worker={watchdog.peak_worker_kb/1024:.0f}MiB "
                                f"peak_tot={watchdog.peak_total_kb/1024:.0f}MiB",
                                flush=True,
                            )
                return 0

            # 1. `CertBase.lean`: Stage-0, Stage-1, and per-slot scalar arrays (ZERO VR trees!)
            base_lines = [
                "import ThetaSolver.CertKernel",
                "set_option maxRecDepth 200000",
                "set_option maxHeartbeats 20000000",
                "open CertKernel",
                "namespace CertBase",
                f"def U_flat : List Int := {fmt_int_list(info['U_flat'])}",
                f"def Uinv_flat : List Int := {fmt_int_list(info['Uinv_flat'])}",
                f"def Y_in_Z : List Int := {fmt_int_list(info['Y_in_Z'])}",
                f"def Y_red_Z : List Int := {fmt_int_list(Y_Z_r)}",
                f"def L_red_Z : List Int := {fmt_int_list(L_Z_r)}",
                f"def P_red_num : List Nat := {fmt_int_list(P_num_r)}",
            ]
            if info["ldlt_node0"] is not None:
                D_Y_0, Y_Z_0, L_Z_0, P_num_0, P_den_0 = info["ldlt_node0"]
                base_lines += [
                    f"def Y0_Z : List Int := {fmt_int_list(Y_Z_0)}",
                    f"def L0_Z : List Int := {fmt_int_list(L_Z_0)}",
                    f"def P0_num : List Nat := {fmt_int_list(P_num_0)}",
                ]
            for sw in info["slots"]:
                tag = sw["tag"]
                y_alias = "Y0_Z" if sw["uses_Y0"] else "Y_red_Z"
                base_lines += [
                    f"abbrev Y_{tag} : List Int := {y_alias}",
                    f"def Y_sh_{tag} : List Nat := {fmt_int_list(sw['Y_sh'])}",
                    f"def rowSumsY_{tag} : List Nat := {fmt_int_list(sw['rowSumsY'])}",
                    f"def t_{tag} : List Int := {fmt_int_list(sw['t_Z'])}",
                    f"def t_off_{tag} : List Nat := {fmt_int_list(sw['t_off'])}",
                    f"def Y_pack_{tag} : Nat := packYMat {s} {sw['W_y']} Y_sh_{tag}",
                ]
            base_lines += [
                "def s1_steps_Z : List DiskStepZ := [",
                ",\n".join(steps_lean),
                "]",
                "def checkCongruenceFlat (s D_in D_red : Nat) (U_flat Y_in_Z Y_red_Z : List Int) : Bool :=",
                "  (0 < D_in) && (0 < D_red) &&",
                "  (U_flat.length == s * s) && (Y_in_Z.length == s * s) && (Y_red_Z.length == s * s) &&",
                "  allRange s (fun i =>",
                "    allRange s (fun j =>",
                "      let rhs := sumRangeInt s (fun a =>",
                "        sumRangeInt s (fun b =>",
                "          U_flat.getD (a * s + i) 0 * Y_in_Z.getD (a * s + b) 0 * U_flat.getD (b * s + j) 0))",
                "      ((D_in : Int) * Y_red_Z.getD (i * s + j) 0 == (D_red : Int) * rhs)))",
                f"theorem h_uni : checkUnimodularFlat {s} U_flat Uinv_flat = true := rfl",
                f"theorem h_cong : checkCongruenceFlat {s} {info['D_Y_in']} {D_Y_r} U_flat Y_in_Z Y_red_Z = true := rfl",
                f"theorem h_spd_red : checkLDLTInt {s} {D_Y_r} Y_red_Z L_red_Z P_red_num {P_den_r} = true := rfl",
            ]
            if info["ldlt_node0"] is not None:
                base_lines.append(
                    f"theorem h_spd0 : checkLDLTInt {s} {D_Y_0} Y0_Z L0_Z P0_num {P_den_0} = true := rfl"
                )
            base_lines += [
                f"theorem h_s1_chain : checkDiskChainZ ({start_re}) ({start_im}) {start_den} s1_steps_Z = true := rfl",
                "end CertBase",
                "",
            ]
            base_lean = os.path.join(td, "CertBase.lean")
            base_olean = os.path.join(td, "CertBase.olean")
            with open(base_lean, "w", encoding="utf-8") as f:
                f.write("\n".join(base_lines))
            rc0, out0, err0 = run_lean(base_lean, base_olean, lean_m_shard)
            if rc0 != 0:
                sys.stderr.write(f"[FAIL CertBase rc={rc0}]\n" + out0 + err0)
                return rc0
            t_base = time.monotonic() - t0
            if verbose:
                print(
                    f"  [1/5 CertBase] PASS in {t_base:.2f}s (peak_worker={watchdog.peak_worker_kb/1024:.0f} MiB)",
                    flush=True,
                )

            # 2. Emit & compile VR-block modules `CertB_<tag>_<b>` + shared coset-tree modules `CertC_<tag>_<i>`
            t_bc0 = time.monotonic()
            b_tasks: list[tuple[str, str, str]] = []
            c_tasks: list[tuple[str, str, str]] = []
            slot_vr_blocks: dict[str, list[tuple[str, int, int]]] = {}
            slot_cw_mods: dict[str, list[str]] = {}

            for sw in info["slots"]:
                tag = sw["tag"]
                W_y, W = sw["W_y"], sw["W"]
                M = sw["M_half"]
                blocks = split_vrq_blocks(M, max_leaves=vrq_block_size)
                slot_vr_blocks[tag] = []
                for bidx, (lo, hi) in enumerate(blocks):
                    bmod = f"CertB_{tag}_{bidx}"
                    slot_vr_blocks[tag].append((bmod, lo, hi))
                    b_src = "\n".join([
                        "import CertBase",
                        "set_option maxRecDepth 200000",
                        "set_option maxHeartbeats 20000000",
                        "open CertKernel",
                        f"namespace {bmod}",
                        f"def vrq : VRQTree := {fmt_vrq_tree(sw['vr_packed'][lo:hi], sw['q_list'][lo:hi])}",
                        f"def U_pack : Nat := packUFromTree {s} {sw['b_u']} {W} vrq",
                        f"def U_base : Nat := Nat.shiftLeft (packUBaseFromTree {s} {sw['b_u']} {W} {sw['C_y_global']} vrq) (Nat.mul (Nat.sub {s} 1) {W})",
                        f"def L_base : Nat := Nat.shiftLeft (packLBaseFromTree {s} {sw['b_u']} {W} {sw['Q_max']} {sw['C_y_global']} vrq) (Nat.mul (Nat.sub {s} 1) {W})",
                        f"def slotOnes : Nat := Nat.shiftLeft (repOnes (Nat.mul (Nat.sub (Nat.mul 2 {s}) 1) {W}) vrq.size) (Nat.mul (Nat.sub {s} 1) {W})",
                        f"def slotMask : Nat := Nat.mul slotOnes (Nat.sub (Nat.shiftLeft 1 {W}) 1)",
                        f"def hiBitMask : Nat := Nat.shiftLeft slotOnes (Nat.sub {W} 1)",
                        f"theorem h_hdr : checkSlotMeta {s} {sw['D_Y']} {sw['D_t']} {sw['b_u']} {sw['C_u']} "
                        f"{sw['b_v']} {sw['C_v']} {sw['C_Y']} {sw['Y_entry_max']} {sw['C_w_global']} {W_y} {W} "
                        f"CertBase.Y_{tag} CertBase.t_{tag} CertBase.Y_sh_{tag} CertBase.rowSumsY_{tag} "
                        f"CertBase.t_off_{tag} {sw['sumAllY']} CertBase.Y_pack_{tag} vrq = true := rfl",
                        f"theorem h_qtree : checkQTree {s} {sw['D_t']} {sw['b_u']} {sw['C_u']} {sw['C_Y']} {W_y} "
                        f"{sw['Q_max']} {sw['U_base_max']} {sw['L_base_max']} {sw['C_y_global']} "
                        f"CertBase.Y_pack_{tag} CertBase.rowSumsY_{tag} {sw['sumAllY']} vrq = true := rfl",
                        f"end {bmod}",
                        "",
                    ])
                    bl = os.path.join(td, f"{bmod}.lean")
                    bo = os.path.join(td, f"{bmod}.olean")
                    with open(bl, "w", encoding="utf-8") as f:
                        f.write(b_src)
                    b_tasks.append((bmod, bl, bo))

                cosets = sw["cosets"]
                n_c = len(cosets)
                k_per = cosets_per_shard_override or auto_cosets_per_shard(sw, vrq_block_size, worker_mb)
                if cosets_per_shard_override is None and n_c >= eff_jobs and len(blocks) == 1:
                    k_per = min(k_per, max(1, (n_c + eff_jobs - 1) // eff_jobs))
                slot_cw_mods[tag] = []
                for cidx, lo in enumerate(range(0, n_c, k_per)):
                    hi = min(n_c, lo + k_per)
                    cmod = f"CertC_{tag}_{cidx}"
                    slot_cw_mods[tag].append(cmod)
                    c_src = "\n".join([
                        "import ThetaSolver.CertKernel",
                        "set_option maxRecDepth 200000",
                        "open CertKernel",
                        f"namespace {cmod}",
                        f"def cw_sub : CWTree := {fmt_cw_tree(cosets[lo:hi])}",
                        f"end {cmod}",
                        "",
                    ])
                    cl = os.path.join(td, f"{cmod}.lean")
                    co = os.path.join(td, f"{cmod}.olean")
                    with open(cl, "w", encoding="utf-8") as f:
                        f.write(c_src)
                    c_tasks.append((cmod, cl, co))

            rc_bc = run_pool(b_tasks + c_tasks, lean_m_shard)
            if rc_bc != 0:
                return rc_bc
            t_bc = time.monotonic() - t_bc0
            if verbose:
                print(
                    f"  [2/5 CertVRBlocks+CWTrees] {len(b_tasks)} VR-block(s) + {len(c_tasks)} CW-chunk(s) "
                    f"PASS in {t_bc:.2f}s (peak_tot={watchdog.peak_total_kb/1024:.0f} MiB)",
                    flush=True,
                )

            # 3. Emit & compile all `(VR-block, CW-chunk)` SWAR shards in parallel
            t_s0 = time.monotonic()
            s_tasks: list[tuple[str, str, str]] = []
            block_shards: dict[tuple[str, int], list[str]] = {}
            for sw in info["slots"]:
                tag = sw["tag"]
                cmods = slot_cw_mods[tag]
                for bidx, (bmod, lo, _hi) in enumerate(slot_vr_blocks[tag]):
                    smods = []
                    for cidx, cmod in enumerate(cmods):
                        smod = f"CertS_{tag}_{bidx}_{cidx}"
                        smods.append(smod)
                        sh_src = "\n".join([
                            f"import {bmod}",
                            f"import {cmod}",
                            "set_option maxRecDepth 200000",
                            "set_option maxHeartbeats 20000000",
                            "open CertKernel",
                            f"namespace {smod}",
                            f"theorem h_meta : {_slot_meta_call(sw, f'{bmod}.vrq', lo, f'{cmod}.cw_sub', base_prefix='CertBase.')} = true := rfl",
                            f"theorem h_swar : {_slot_swar_call(sw, f'{bmod}.', f'{bmod}.vrq', lo, f'{cmod}.cw_sub', base_prefix='CertBase.')} = true := rfl",
                            f"end {smod}",
                            "",
                        ])
                        sl = os.path.join(td, f"{smod}.lean")
                        so = os.path.join(td, f"{smod}.olean")
                        with open(sl, "w", encoding="utf-8") as f:
                            f.write(sh_src)
                        s_tasks.append((smod, sl, so))
                    block_shards[(tag, bidx)] = smods

            if verbose:
                n_b0 = len(slot_vr_blocks[info["slots"][0]["tag"]])
                n_c0 = len(slot_cw_mods[info["slots"][0]["tag"]])
                print(
                    f"  [3/5 CertShards] Launching {len(s_tasks)} zero-Mathlib SWAR shards "
                    f"({n_b0} VR-block(s) x {n_c0} CW-chunk(s), eff_jobs={eff_jobs})...",
                    flush=True,
                )
            rc_s = run_pool(s_tasks, lean_m_shard, label="shards")
            if rc_s != 0:
                return rc_s
            t_shards = time.monotonic() - t_s0

            # 4. Hierarchical zero-Mathlib join (`CertJC_<tag>` for shared `all_cws`, `CertJ_<tag>_<b>` per VR-block)
            t_l0 = time.monotonic()
            def _meta_join(ps: list[str]) -> str:
                if len(ps) == 1:
                    return ps[0]
                mid = len(ps) // 2
                return f"(checkCWTreeMeta_node {_meta_join(ps[:mid])} {_meta_join(ps[mid:])})"
            def _swar_join(ps: list[str]) -> str:
                if len(ps) == 1:
                    return ps[0]
                mid = len(ps) // 2
                return f"(checkCWTreeSWARMask_node {_swar_join(ps[:mid])} {_swar_join(ps[mid:])})"

            # 4a. Build shared `CertJC_<tag>` (2-level grouped if > 64 CW chunks)
            cg_tasks: list[tuple[str, str, str]] = []
            slot_cw_groups: dict[str, list[tuple[str, list[int]]]] = {}
            for sw in info["slots"]:
                tag = sw["tag"]
                cmods = slot_cw_mods[tag]
                if len(cmods) <= 64:
                    slot_cw_groups[tag] = [(cmods[i], [i]) for i in range(len(cmods))]
                else:
                    glist = []
                    gsize = 32
                    for gidx, lo in enumerate(range(0, len(cmods), gsize)):
                        idxs = list(range(lo, min(len(cmods), lo + gsize)))
                        cgmod = f"CertCG_{tag}_{gidx}"
                        cg_src = "\n".join(
                            ["import ThetaSolver.CertKernel"]
                            + [f"import {cmods[i]}" for i in idxs]
                            + [
                                "set_option maxRecDepth 200000",
                                "open CertKernel",
                                f"namespace {cgmod}",
                                f"def cw_sub : CWTree := {build_balanced_cw_tree_expr([f'{cmods[i]}.cw_sub' for i in idxs])}",
                                f"end {cgmod}",
                                "",
                            ]
                        )
                        cgl = os.path.join(td, f"{cgmod}.lean")
                        cgo = os.path.join(td, f"{cgmod}.olean")
                        with open(cgl, "w", encoding="utf-8") as f:
                            f.write(cg_src)
                        cg_tasks.append((cgmod, cgl, cgo))
                        glist.append((cgmod, idxs))
                    slot_cw_groups[tag] = glist
            rc_cg = run_pool(cg_tasks, lean_m_shard)
            if rc_cg != 0:
                return rc_cg

            jc_tasks: list[tuple[str, str, str]] = []
            for sw in info["slots"]:
                tag = sw["tag"]
                gmods = [gm for (gm, _) in slot_cw_groups[tag]]
                jcmod = f"CertJC_{tag}"
                jc_src = "\n".join(
                    ["import ThetaSolver.CertKernel"]
                    + [f"import {gm}" for gm in gmods]
                    + [
                        "set_option maxRecDepth 200000",
                        "open CertKernel",
                        f"namespace {jcmod}",
                        f"def all_cws : CWTree := {build_balanced_cw_tree_expr([f'{gm}.cw_sub' for gm in gmods])}",
                        f"end {jcmod}",
                        "",
                    ]
                )
                jcl = os.path.join(td, f"{jcmod}.lean")
                jco = os.path.join(td, f"{jcmod}.olean")
                with open(jcl, "w", encoding="utf-8") as f:
                    f.write(jc_src)
                jc_tasks.append((jcmod, jcl, jco))
            rc_jc = run_pool(jc_tasks, lean_m_shard)
            if rc_jc != 0:
                return rc_jc

            # 4b. Per-VR-block proof joins (`CertJG_<tag>_<b>_<g>` if > 64 chunks, then `CertJ_<tag>_<b>`)
            jg_tasks: list[tuple[str, str, str]] = []
            block_top_proof_mods: dict[tuple[str, int], list[str]] = {}
            for sw in info["slots"]:
                tag = sw["tag"]
                cmods = slot_cw_mods[tag]
                groups = slot_cw_groups[tag]
                for bidx, (bmod, lo, _hi) in enumerate(slot_vr_blocks[tag]):
                    smods = block_shards[(tag, bidx)]
                    if len(cmods) <= 64:
                        block_top_proof_mods[(tag, bidx)] = smods
                    else:
                        g_pmods = []
                        for gidx, (cgmod, idxs) in enumerate(groups):
                            jgmod = f"CertJG_{tag}_{bidx}_{gidx}"
                            g_pmods.append(jgmod)
                            sub_smods = [smods[i] for i in idxs]
                            jg_src = "\n".join(
                                [f"import {bmod}", f"import {cgmod}"]
                                + [f"import {sm}" for sm in sub_smods]
                                + [
                                    "set_option maxRecDepth 200000",
                                    "set_option maxHeartbeats 20000000",
                                    "open CertKernel",
                                    f"namespace {jgmod}",
                                    f"theorem h_meta : {_slot_meta_call(sw, f'{bmod}.vrq', lo, f'{cgmod}.cw_sub', base_prefix='CertBase.')} = true := by "
                                    f"rw [{cgmod}.cw_sub]; exact {_meta_join([f'{sm}.h_meta' for sm in sub_smods])}",
                                    f"theorem h_swar : {_slot_swar_call(sw, f'{bmod}.', f'{bmod}.vrq', lo, f'{cgmod}.cw_sub', base_prefix='CertBase.')} = true := by "
                                    f"rw [{cgmod}.cw_sub]; exact {_swar_join([f'{sm}.h_swar' for sm in sub_smods])}",
                                    f"end {jgmod}",
                                    "",
                                ]
                            )
                            jgl = os.path.join(td, f"{jgmod}.lean")
                            jgo = os.path.join(td, f"{jgmod}.olean")
                            with open(jgl, "w", encoding="utf-8") as f:
                                f.write(jg_src)
                            jg_tasks.append((jgmod, jgl, jgo))
                        block_top_proof_mods[(tag, bidx)] = g_pmods
            rc_jg = run_pool(jg_tasks, lean_m_shard)
            if rc_jg != 0:
                return rc_jg

            j_tasks: list[tuple[str, str, str]] = []
            for sw in info["slots"]:
                tag = sw["tag"]
                jcmod = f"CertJC_{tag}"
                for bidx, (bmod, lo, _hi) in enumerate(slot_vr_blocks[tag]):
                    jmod = f"CertJ_{tag}_{bidx}"
                    pmods = block_top_proof_mods[(tag, bidx)]
                    j_src = "\n".join(
                        [f"import {bmod}", f"import {jcmod}"]
                        + [f"import {pm}" for pm in pmods]
                        + [
                            "set_option maxRecDepth 200000",
                            "set_option maxHeartbeats 20000000",
                            "open CertKernel",
                            f"namespace {jmod}",
                            f"theorem h_meta : {_slot_meta_call(sw, f'{bmod}.vrq', lo, f'{jcmod}.all_cws', base_prefix='CertBase.')} = true := by "
                            f"rw [{jcmod}.all_cws]; exact {_meta_join([f'{pm}.h_meta' for pm in pmods])}",
                            f"theorem h_swar : {_slot_swar_call(sw, f'{bmod}.', f'{bmod}.vrq', lo, f'{jcmod}.all_cws', base_prefix='CertBase.')} = true := by "
                            f"rw [{jcmod}.all_cws]; exact {_swar_join([f'{pm}.h_swar' for pm in pmods])}",
                            f"end {jmod}",
                            "",
                        ]
                    )
                    jl = os.path.join(td, f"{jmod}.lean")
                    jo = os.path.join(td, f"{jmod}.olean")
                    with open(jl, "w", encoding="utf-8") as f:
                        f.write(j_src)
                    j_tasks.append((jmod, jl, jo))
            rc_j = run_pool(j_tasks, lean_m_shard)
            if rc_j != 0:
                return rc_j

            # 5. Final single Mathlib soundness linker `CertMain.lean`!
            main_imports = ["import ThetaSolver.CertChecker", "import CertBase"]
            for sw in info["slots"]:
                tag = sw["tag"]
                main_imports.append(f"import CertJC_{tag}")
                for bidx, (bmod, _, _) in enumerate(slot_vr_blocks[tag]):
                    main_imports.append(f"import {bmod}")
                    main_imports.append(f"import CertJ_{tag}_{bidx}")

            main_lines = main_imports + [
                "set_option maxRecDepth 200000",
                "set_option maxHeartbeats 20000000",
                "open CertKernel CertChecker Matrix",
                "namespace CertInstance",
            ]
            for sw in info["slots"]:
                tag = sw["tag"]
                vblocks = slot_vr_blocks[tag]
                vr_expr, tot_m = build_named_vrq_expr(
                    [f"{bmod}.vrq" for (bmod, _, _) in vblocks],
                    [hi - lo for (_, lo, hi) in vblocks],
                )
                require(tot_m == sw["M_half"], f"VR block total {tot_m} != M_half {sw['M_half']}")
                main_lines.append(f"def all_vrq_{tag} : VRQTree := {vr_expr}")

            conjs = [
                f"    (flatMatZ {s} CertBase.U_flat * flatMatZ {s} CertBase.Uinv_flat = 1 ∧ "
                f"flatMatZ {s} CertBase.Uinv_flat * flatMatZ {s} CertBase.U_flat = 1)",
                f"    (flatMatQ {s} {D_Y_r} CertBase.Y_red_Z = ((flatMatZ {s} CertBase.U_flat).map (Int.cast : ℤ → ℚ))ᵀ * "
                f"flatMatQ {s} {info['D_Y_in']} CertBase.Y_in_Z * ((flatMatZ {s} CertBase.U_flat).map (Int.cast : ℤ → ℚ)))",
                f"    ((flatMatQ {s} {D_Y_r} CertBase.Y_red_Z).IsSymm ∧ "
                f"∀ v : Fin {s} → ℝ, v ≠ 0 → 0 < quadFormR (flatMatR {s} {D_Y_r} CertBase.Y_red_Z) v)",
            ]
            if info["ldlt_node0"] is not None:
                conjs.append(
                    f"    ((flatMatQ {s} {D_Y_0} CertBase.Y0_Z).IsSymm ∧ "
                    f"∀ v : Fin {s} → ℝ, v ≠ 0 → 0 < quadFormR (flatMatR {s} {D_Y_0} CertBase.Y0_Z) v)"
                )
            for sw in info["slots"]:
                tag = sw["tag"]
                conjs.append(_slot_conj_prop(sw, f"all_vrq_{tag}", f"CertJC_{tag}.all_cws.toList", prefix="CertBase."))
            conjs.append(
                f"    checkDiskChain (({start_re} : ℚ) / {start_den}, ({start_im} : ℚ) / {start_den}) "
                f"(CertBase.s1_steps_Z.map DiskStepZ.toDiskStep) = true"
            )

            main_lines += [
                "private lemma checkCongruenceFlat_sound (s D_in D_red : ℕ) (U_flat Y_in_Z Y_red_Z : List ℤ)",
                "    (h : CertBase.checkCongruenceFlat s D_in D_red U_flat Y_in_Z Y_red_Z = true) :",
                "    flatMatQ s D_red Y_red_Z =",
                "      ((flatMatZ s U_flat).map (Int.cast : ℤ → ℚ))ᵀ *",
                "      flatMatQ s D_in Y_in_Z *",
                "      ((flatMatZ s U_flat).map (Int.cast : ℤ → ℚ)) := by",
                "  dsimp only [CertBase.checkCongruenceFlat] at h",
                "  simp only [Bool.and_eq_true, decide_eq_true_eq, allRange_eq_true, beq_iff_eq] at h",
                "  obtain ⟨⟨⟨⟨⟨hDin, hDred⟩, _⟩, _⟩, _⟩, hall⟩ := h",
                "  have hDinQ : (D_in : ℚ) ≠ 0 := by exact_mod_cast hDin.ne'",
                "  have hDredQ : (D_red : ℚ) ≠ 0 := by exact_mod_cast hDred.ne'",
                "  ext i j",
                "  have hij := hall i.val i.isLt j.val j.isLt",
                "  rw [sumRangeInt_eq_fin] at hij",
                "  have hij' : (D_in : ℤ) * Y_red_Z.getD (i.val * s + j.val) 0 =",
                "      (D_red : ℤ) * ∑ a : Fin s, ∑ b : Fin s,",
                "        U_flat.getD (a.val * s + i.val) 0 * Y_in_Z.getD (a.val * s + b.val) 0 *",
                "        U_flat.getD (b.val * s + j.val) 0 := by",
                "    simpa [sumRangeInt_eq_fin] using hij",
                "  have hq : (D_in : ℚ) * (Y_red_Z.getD (i.val * s + j.val) 0 : ℚ) =",
                "      (D_red : ℚ) * ∑ a : Fin s, ∑ b : Fin s,",
                "        (U_flat.getD (a.val * s + i.val) 0 : ℚ) * (Y_in_Z.getD (a.val * s + b.val) 0 : ℚ) *",
                "        (U_flat.getD (b.val * s + j.val) 0 : ℚ) := by",
                "    exact_mod_cast hij'",
                "  simp only [flatMatQ, flatMatZ, Matrix.mul_apply, Matrix.transpose_apply,",
                "             Matrix.map_apply, Matrix.of_apply, Finset.sum_mul]",
                "  rw [Finset.sum_comm]",
                "  have hsum : (∑ a : Fin s, ∑ b : Fin s,",
                "      (U_flat.getD (a.val * s + i.val) 0 : ℚ) * ((Y_in_Z.getD (a.val * s + b.val) 0 : ℚ) / (D_in : ℚ)) *",
                "      (U_flat.getD (b.val * s + j.val) 0 : ℚ)) =",
                "      (∑ a : Fin s, ∑ b : Fin s,",
                "        (U_flat.getD (a.val * s + i.val) 0 : ℚ) * (Y_in_Z.getD (a.val * s + b.val) 0 : ℚ) *",
                "        (U_flat.getD (b.val * s + j.val) 0 : ℚ)) / (D_in : ℚ) := by",
                "    simp only [Finset.sum_div]",
                "    refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => ?_",
                "    ring",
                "  rw [hsum, div_eq_div_iff hDredQ hDinQ]",
                "  linarith",
                "",
            ]
            main_lines.append("theorem stage0_and_node0_kernel_verified :")
            main_lines.append(" ∧\n".join(conjs) + " := by")
            main_lines.append("  have hYred := checkLDLTInt_spd_sound _ _ _ _ _ _ CertBase.h_spd_red")
            if info["ldlt_node0"] is not None:
                main_lines.append("  have hY0 := checkLDLTInt_spd_sound _ _ _ _ _ _ CertBase.h_spd0")
            slot_q = "".join("?_, " for _ in info["slots"])
            lead = "checkUnimodularFlat_sound _ _ _ CertBase.h_uni, checkCongruenceFlat_sound _ _ _ _ _ _ CertBase.h_cong, hYred, "
            if info["ldlt_node0"] is not None:
                lead += "hY0, "
            main_lines.append(f"  refine ⟨{lead}{slot_q}checkDiskChainZ_sound _ _ _ _ CertBase.h_s1_chain⟩")
            for sw in info["slots"]:
                tag = sw["tag"]
                hy = "hY0.1" if sw["uses_Y0"] else "hYred.1"
                ca = "true" if sw["check_anti"] else "false"
                sg = "true" if sw["strict_gap"] else "false"
                vblocks = slot_vr_blocks[tag]
                blk_proofs = []
                for bidx, (bmod, lo, _hi) in enumerate(vblocks):
                    jmod = f"CertJ_{tag}_{bidx}"
                    hb = f"hblk_{tag}_{bidx}"
                    blk_proofs.append(hb)
                    prefix_dot = "  · " if bidx == 0 else "    "
                    main_lines.append(
                        f"{prefix_dot}have hh_{bidx} : checkSlotHeader {s} {sw['D_Y']} {sw['D_t']} {sw['b_u']} {sw['C_u']} "
                        f"{sw['b_v']} {sw['C_v']} {sw['C_Y']} {sw['Y_entry_max']} {sw['C_w_global']} {sw['W_y']} {sw['W']} "
                        f"{sw['Q_max']} {sw['U_base_max']} {sw['L_base_max']} {sw['C_y_global']} "
                        f"CertBase.Y_{tag} CertBase.t_{tag} CertBase.Y_sh_{tag} CertBase.rowSumsY_{tag} "
                        f"CertBase.t_off_{tag} {sw['sumAllY']} CertBase.Y_pack_{tag} {bmod}.vrq = true := "
                        f"(Bool.and_eq_true _ _).mpr ⟨{bmod}.h_hdr, {bmod}.h_qtree⟩"
                    )
                    main_lines.append(
                        f"    have {hb} := checkCWTreeSWAR_sound {s} {sw['D_Y']} {sw['D_t']} {sw['b_u']} {sw['C_u']} "
                        f"{sw['b_v']} {sw['C_v']} {sw['C_Y']} {sw['Y_entry_max']} {sw['C_w_global']} {sw['W_y']} {sw['W']} "
                        f"{sw['Q_max']} {sw['U_base_max']} {sw['L_base_max']} {sw['C_y_global']} "
                        f"CertBase.Y_{tag} CertBase.t_{tag} CertBase.Y_sh_{tag} CertBase.rowSumsY_{tag} "
                        f"CertBase.t_off_{tag} {sw['sumAllY']} CertBase.Y_pack_{tag} {bmod}.U_pack "
                        f"{bmod}.U_base {bmod}.L_base {bmod}.slotOnes {bmod}.slotMask {bmod}.hiBitMask "
                        f"{bmod}.vrq {lo} {ca} {sg} CertJC_{tag}.all_cws {hy} "
                        f"(Eq.refl {bmod}.U_pack) (Eq.refl {bmod}.U_base) (Eq.refl {bmod}.L_base) "
                        f"(Eq.refl {bmod}.slotOnes) (Eq.refl {bmod}.slotMask) (Eq.refl {bmod}.hiBitMask) "
                        f"hh_{bidx} {jmod}.h_meta {jmod}.h_swar"
                    )
                def _vr_merge(ps: list[str]) -> str:
                    if len(ps) == 1:
                        return ps[0]
                    mid = len(ps) // 2
                    return f"(vrq_merge_voronoi_sound {_vr_merge(ps[:mid])} {_vr_merge(ps[mid:])})"
                main_lines.append(f"    dsimp only [all_vrq_{tag}]")
                main_lines.append(f"    exact {_vr_merge(blk_proofs)}")
            main_lines += [
                "end CertInstance",
                "#print axioms CertInstance.stage0_and_node0_kernel_verified",
                "",
            ]
            main_lean = os.path.join(td, "CertMain.lean")
            with open(main_lean, "w", encoding="utf-8") as f:
                f.write("\n".join(main_lines))

            rcm, outm, errm = run_lean(main_lean, None, lean_m_link)
            if rcm != 0:
                sys.stderr.write(f"[FAIL CertMain rc={rcm}]\n" + outm + errm)
                return rcm
            t_link = time.monotonic() - t_l0
            t_tot = time.monotonic() - t0
            print(outm.strip())
            tot_checks = sum(len(sw["cosets"]) * 2 * sw["M_half"] for sw in info["slots"])
            print(
                f"Lean 4 Tier-3A SWAR kernel verification PASSED (M=1 Stage-0/Voronoi/Stage-1-chain scope; "
                f"conditional on VR completeness & complex-ball DFT bounds; Stage-2 enclosures verified by verify_cert.py)! "
                f"(s={s}, {len(info['slots'])} slot(s), {tot_checks:,} pairwise Voronoi checks, "
                f"{len(b_tasks)} VR-block(s) x {len(c_tasks)} CW-chunk(s) = {len(s_tasks)} shards, "
                f"jobs={eff_jobs}: base={t_base:.2f}s, vr+cw={t_bc:.2f}s, shards={t_shards:.2f}s, "
                f"link={t_link:.2f}s, total={t_tot:.2f}s, "
                f"peak_worker={watchdog.peak_worker_kb/1024:.0f} MiB, "
                f"peak_total={watchdog.peak_total_kb/1024:.0f} MiB)"
            )
            return 0
    finally:
        watchdog.stop()


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert libthetasolver-cert-v1 JSON to Lean 4 SWAR proof.")
    ap.add_argument("cert_json", help="Path to libthetasolver-cert-v1 JSON certificate")
    ap.add_argument("-o", "--out", help="Output .lean file path (single-file mode)")
    ap.add_argument("--verify", action="store_true", help="Invoke Lean 4 kernel to verify the proof")
    ap.add_argument("--jobs", type=int, default=8, help="Max parallel zero-Mathlib shards (clamped by RAM budget)")
    ap.add_argument("--max-total-mem-mb", type=int, default=16384, help="Hard aggregate RSS budget in MiB (default: 16384)")
    ap.add_argument("--max-worker-mem-mb", type=int, default=2560, help="Per-worker RSS target in MiB (default: 2560)")
    ap.add_argument("--cosets-per-shard", type=int, default=None, help="Override cosets per shard (auto-sized by default)")
    ap.add_argument("--vrq-block-size", type=int, default=2048, help="Max VR_half vectors per VR-block (default: 2048)")
    ap.add_argument("--timeout", type=int, default=120, help="Hard per-Lean-process timeout in seconds (default: 120)")
    ap.add_argument("--quiet", action="store_true", help="Suppress per-shard progress lines")
    ap.add_argument("--lean-dir", default=None, help="Path to Lean ThetaSolver package dir")
    args = ap.parse_args()

    require(args.jobs >= 1, f"--jobs must be >= 1, got {args.jobs}")
    require(args.vrq_block_size >= 1, f"--vrq-block-size must be >= 1, got {args.vrq_block_size}")
    if args.cosets_per_shard is not None:
        require(args.cosets_per_shard >= 1, f"--cosets-per-shard must be >= 1, got {args.cosets_per_shard}")
    require(args.timeout >= 1, f"--timeout must be >= 1, got {args.timeout}")
    require(args.max_total_mem_mb >= 256, f"--max-total-mem-mb must be >= 256, got {args.max_total_mem_mb}")
    require(args.max_worker_mem_mb >= 256, f"--max-worker-mem-mb must be >= 256, got {args.max_worker_mem_mb}")

    with open(args.cert_json, "r", encoding="utf-8") as f:
        cert = json.load(f)

    if not args.out and not args.verify:
        extract_cert_slots(cert)

    if args.out:
        lean_src = emit_lean(cert)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(lean_src)
        print(f"Wrote Lean 4 SWAR certificate proof to {args.out} ({len(lean_src)} bytes)")

    if args.verify:
        lean_dir = args.lean_dir or os.path.abspath(
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lean")
        )
        env = os.environ.copy()
        if args.lean_dir is None:
            for up in (("..", ".."), ("..", "..", "..")):
                repo_root = os.path.abspath(os.path.join(lean_dir, *up))
                tc_bin = os.path.join(repo_root, ".local", "toolchains", "lean-4.36.0-linux", "bin")
                if os.path.isdir(tc_bin):
                    env["PATH"] = tc_bin + os.pathsep + env.get("PATH", "")
                    break

        return verify_sharded(
            cert=cert,
            lean_dir=lean_dir,
            env=env,
            jobs=max(1, args.jobs),
            max_total_mem_mb=args.max_total_mem_mb,
            max_worker_mem_mb=args.max_worker_mem_mb,
            cosets_per_shard_override=args.cosets_per_shard,
            timeout_s=args.timeout,
            vrq_block_size=args.vrq_block_size,
            verbose=not args.quiet,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
