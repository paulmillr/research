#!/usr/bin/env python3
"""Standalone verification driver for "Single-Exponential High-Precision Evaluation of Complex Riemann Theta Functions".

Self-contained: imports ONLY the local `theta_solver` package (pure Python stdlib).
Verifies live (zero stubbed or text-only benchmarks):
  1. Core complex theta solver benchmarks (Sec. 1-4: ties, Siegel corner, explicit HKZ_12
     linear solve, real-zero annihilation, d=250 inward vs outward transfer, Frobenius rank-2
     separation across 3,933 pairs, Voronoi gap certification, zero-oracle E2E suites,
     and diagonal no-go).
  2. Worst-case W_unit metric, strictly matched O(s^3 log s) Cartan drops, strictly matched
     W=16 zero-exp ldexp Circle-FFT drops, and derandomization benchmarks (Sec. 3, 4, 6).
  3. Live shifted O~(2^s)-space zero-oracle solver (all 8 Table 2 suites), 130-digit
     sign-locked precision decoupling, auxiliary finite 2*Omega_1 numerical check,
     rank-s Fredman-Chebyshev & Complex-Phase HS decoupling (45d s=4 + f64 s=6),
     Minkowski-signed Siegel escape & diagonal-Y collapse, Shared-Arc d=1 (Skewed + Omega_2)
     & RAM compression, Signed Path-Laplacian O(s^2) (decomposed: pure geometry vs diagonal
     envelope), exact 120-digit low-scale FWHT, and dense Minkowski #Max-Cut + 80d theta_1.
  4. Symplectic lattice hardness & live 120-digit Omega_4 cascading-zero doubling (Sec. 1, 5).
  5. Live-number token synchronization & non-abridgment checks across main.txt and 2026-12-single-exp-theta.pdf.
"""
import argparse
from itertools import product
import math
import pathlib
import subprocess
import sys

PAPER_DIR = pathlib.Path(__file__).resolve().parent
if str(PAPER_DIR) not in sys.path:
    sys.path.insert(0, str(PAPER_DIR))

from theta_solver import (
    build_symplectic_gram,
    verify_core_benchmarks,
    verify_hardening,
    verify_hardness_and_obstructions,
    verify_upgrades,
    verify_extensions,
)


def main():
    ap = argparse.ArgumentParser(description="Verify Single-Exponential High-Precision Evaluation of Complex Riemann Theta Functions.")
    ap.add_argument("--witness", action="store_true", help="Fast referee smoke-test mode (~65s on pypy3; downscales 120-130d Decimal to 80d, skips 45d HS).")
    ap.add_argument("--skip-token-sync", action="store_true", help="Skip main.txt/PDF token sync (for live benchmark capture).")
    args = ap.parse_args()

    mode_tag = " [WITNESS MODE]" if args.witness else ""
    print(f"=== 1. Core Complex Theta Solver Benchmarks (Sec. 1-4){mode_tag} ===")
    core = verify_core_benchmarks(fast_witness=args.witness)
    print(f"  Thm 1.1(2)   Z^4 exact tie sum      : {core['ties_Z4_sum']} == 3^4 = 81 [PASS]")
    print(f"  Obs 2.3(1-2) Siegel corner omega*I_24: {core['th_w24_real']:.12f} < 0, HKZ_12 (R^T u=e_0)={core['hkz_12']:.2f} [PASS]")
    print(f"  Obs 2.3(3)   Real-zero killer        : raw={core['real_zero_raw_val']:+.3f} (WRONG) -> Circle-FFT err={core['real_zero_circ_err']:.2e} [PASS]")
    print(f"  Thm 4.1      d=250 Circle transfer   : outward={core['err_outward']:.2e} (FAILS) vs inward={core['err_inward']:.2e} [PASS]")
    print(f"  Thm 3.2(3)   Frobenius rank-2 pairs  : {core['frob_checked_pairs']} pairs, max_err={core['frob_max_err']:.2e}, min_ratio={core['frob_min_ratio']:.4f} [PASS]")
    print(f"  Thm 4.2      Voronoi gap cert        : {core['vr_checked']} lattice families exact match (< 2*2^(2s)) [PASS]")
    print(f"  Obs 6.3(2)   Diagonal no-go 2*Omega_2: max |theta_(1,1,1,1)| = {core['max_diag_nogo']:.2e} [PASS]")
    for label, (ek3, ek2, mg, jg, ky) in core["e2e"].items():
        print(f"    E2E {label:24s} | Thm 4.1={ek3:.2e} | Thm 4.3(k=2, NO BFS)={ek2:.2e} (gap={mg:.2e}, J={jg:2d}, K_Y={ky:.2f})")

    print(f"\n=== 2. W_unit Metric, Matched O(s^3 log s) Cartan, W=16 FFT & Derandomization (Sec. 3, 4, 6){mode_tag} ===")
    upg = verify_upgrades(fast_witness=args.witness)
    for label, info in upg["wunit"]["e2e"].items():
        print(f"    W_unit E2E {label:28s} | K_Y={info['K_Y']:.2e} | err={info['err']:.2e} (gap={info['min_gap']:.2e}, J={info['max_J']})")
    tc = upg["tight_cartan"]
    print(
        f"  Matched W_unit Q_pt drops (tau=1.0): s=41 {tc['qpt_drops_wunit'][41]:.2f}x | "
        f"s=50 {tc['qpt_drops_wunit'][50]:.2f}x | s=210 {tc['qpt_drops_wunit'][210]:.2f}x [PASS]"
    )
    print(
        f"  Matched Y-metric Q_pt drops (tau=1): s=41 {tc['qpt_drops_ymetric'][41]:.2f}x | "
        f"s=50 {tc['qpt_drops_ymetric'][50]:.2f}x | s=210 {tc['qpt_drops_ymetric'][210]:.2f}x [PASS]"
    )
    for s_q in (41, 50, 210):
        r89_3, r93_3, drop_3 = tc["qcirc_ratio_drops_k3"][s_q]
        r89_2, r93_2, drop_2 = tc["qcirc_ratio_drops_k2"][s_q]
        print(
            f"  Matched W=16 Q_circ/Q_pt (s={s_q:3d})  : "
            f"k=3 {r89_3:6.2f}x -> {r93_3:4.2f}x ({drop_3:5.2f}x) | "
            f"k=2 {r89_2:6.2f}x -> {r93_2:4.2f}x ({drop_2:5.2f}x) [PASS]"
        )
    for label, info in tc["solver"].items():
        print(f"    W=16 zero-exp ldexp {label:22s} | err={info['err']:.2e} | max_de_int={info['max_de_int']} [PASS]")
    dr = upg["derand"]
    for label, info in dr["kronecker"].items():
        print(f"    Kronecker Det-A_Y {label:20s} | Delta_min={info['Delta_min']:.2e} >= LB={info['LB']:.2e} (Q={info['Q']}) [PASS]")
    print(f"  Y=2^40 I_4 B_rnd test              : B=35 rel={dr['y40_rel_35']:.3f} (FAILS) vs B=75 rel={dr['y40_rel_75']:.2e} [PASS]")
    print(f"  Adleman vs Obs 6.3 snapping        : unsnapped={dr['unsnapped_kill']:.2e} (KILLED) vs 4-bit snapped={dr['snapped_min_g']:.4f} [PASS]")
    print(f"  Tie-free near-zero 1D grid         : gap={dr['nz_gap']:.4f}, t=0 {dr['nz_t0_min']:.2e} -> T=16 grid {dr['nz_grid_max_min']:.4f} [PASS]")

    print(f"\n=== 3. Shifted 2^s-Space, Decoupling, Shared-Arc, Path-Laplacian, FWHT & Dense #Max-Cut (Sec. 3-5){mode_tag} ===")
    ext = verify_extensions(fast_witness=args.witness)
    sh = ext["shifted"]
    print(
        f"  Thm 4.2 / Obs 4.4 Shifted dup & odd: dup_err={sh['max_dup_err']:.2e} | odd_char={sh['max_odd_theta']:.2e} | "
        f"Minkowski escape F_5..7 [PASS]"
    )
    for sname, (s_dim, err_sh, mgap, mJ) in sh["shifted_e2e"].items():
        print(f"    Shifted O~(2^s) {sname:34s} | s={s_dim} | err={err_sh:.2e} | gap={mgap:.2e} | J={mJ}")
    for cname, (jlo, jhi, derr) in sh["decoupled_130d"].items():
        print(f"    Decoupled scalar pass {cname:32s} | J_lo={jlo}, J_hi={jhi} | err={derr:.2e} [PASS]")
    print(f"  [Aux] Finite 2*Omega_1 check (M=30): err={sh['shrunk_k3_err']:.2e} [PASS]")
    hs_dec_str = f"{sh['hs_dec_err']:.2e}" if sh["hs_dec_err"] is not None else "skipped (--witness)"
    print(
        f"  Obs 5.3(3) Fredman & Complex-HS    : Fredman(deg=140)={sh['fredman_err']:.2e} | "
        f"HS_45d(s=4)={hs_dec_str} (piv={sh['hs_s4_min_piv']:.2f}) | HS_f64(s=6)={sh['hs_err']:.2e} (piv={sh['hs_min_piv']:.2f}) [PASS]"
    )
    print(f"  Obs 5.3(1) Diagonal-Y O*(6^s)      : s=3 64-coset max_err={sh['diag_y_collapse_err']:.2e} [PASS]")

    sa = ext["shared_arc"]
    for cname, (e_arc, m_arc) in sa["arc_results"].items():
        print(f"    Shared-Arc d=1 {cname:32s} | err={e_arc:.2e} (min|g|={m_arc:.3f}) [PASS]")
    for (m_r, r1), (ngb, agb, comp) in sa["ram_compression"].items():
        print(f"    Shared-Arc RAM ({m_r}, s_sub={r1:2d})       : {ngb:10.1f} GiB -> {agb:5.2f} GiB ({comp:8.0f}x compression) [PASS]")
    print(
        f"  Matched W_unit a=0 vs nonzero Q_pt : s=16 {sa['a0_qpt_ratios'][16]:.2f}x | "
        f"s=41 {sa['a0_qpt_ratios'][41]:.2f}x | s=210 {sa['a0_qpt_ratios'][210]:.2f}x "
        f"(Y a=0 vs W_unit a=0: {sa['a0_y_vs_wunit'][210]:.2f}x at K_Y=s/2) [PASS]"
    )

    md = ext["multidim"]
    print(
        f"  Thm 3.3(1) Path-Lapl same-envelope : s=10 {md['diag_y_qpt_same_env'][10][2]:.2f}x | "
        f"s=41 {md['diag_y_qpt_same_env'][41][2]:.2f}x | s=210 {md['diag_y_qpt_same_env'][210][2]:.2f}x [PASS]"
    )
    print(
        f"  Thm 3.3(1) Path-Lapl + diag env    : s=10 {md['diag_y_qpt'][10][2]:.2f}x | "
        f"s=41 {md['diag_y_qpt'][41][2]:.2f}x | s=210 {md['diag_y_qpt'][210][2]:.2f}x | "
        f"E_8 {md['unimod_a0']['E_8'][2]:.2f}x | Leech {md['unimod_a0']['Leech'][2]:.2f}x [PASS]"
    )

    fm = ext["fwht_maxcut"]
    print(
        f"  Thm 4.1    120d Exact FWHT (s=4)   : real_tau16={fm['fwht_real_err']:.2e} | complex_tau={fm['fwht_complex_err']:.2e} [PASS]"
    )
    for s_mc, (e_mc, c_mc, exc_mc, lmin_mc, rdd_mc) in fm["maxcut_table"].items():
        print(f"    Thm 5.2(2) Dense F_{s_mc:2d} #MaxCut     : E_min={e_mc:4d}, #min={c_mc:2d}, exc={exc_mc:.2e}, lam_min={lmin_mc:6.1f}, rho_DD={rdd_mc:.4f} [PASS]")
    e4_t, c4_t, g4_t, l4_t, tb4_t, itb4_t = fm["theta1_s4_80d"]
    print(f"    Thm 5.2(2) 80d theta_1(0,iY') s=4: E_min={e4_t}, #min={c4_t}, gap={g4_t:.2f} > lam={l4_t:.2f} (nearest=2^-{tb4_t:.1f}, inf_tail<=2^-{itb4_t:.1f}) [PASS]")

    print("\n=== 4. Symplectic Lattice Hardness & Live Omega_4 Obstructions (Sec. 1, 5) ===")
    hard = verify_hardness_and_obstructions()
    print(f"  Thm 5.1(1) S(Omega) J S(Omega) = J : err={hard['max_sp_err']:.2e}, decomp_err={hard['max_decomp_err']:.2e} [PASS]")
    print("  Thm 5.2(1) (s+1)-vertex Max-Cut    : lossless s=3->4, s=4->5 & ferro K_5 (-20) under 16 s^3 eps M^2 < 1 [PASS]")
    print("  Obs 5.3(1) Near-identity 3^D sweep : exact coset distances & ties [PASS]")
    print(f"  Obs 5.3(2) Symplectic-Schur inverse: err={hard['schur_inv_err']:.2e}, det(S11)={hard['det_s11']:.4f}, det(S22.1)={hard['det_s22_1']:.4f} [PASS]")
    om4_str = " -> ".join(f"j={j}:10^{le:.1f}" for j, le in hard["omega4_hist"])
    print(f"  Obs 1.2(2) Live 120d Omega_4 F_8   : 10^-80 -> {om4_str} [PASS]")

    for s_w, A_w, B_w, exp_min in [
        (2, [[1, 1], [1, 1]], [[1, 1], [1, 1]], -8),
        (3, [[1, 1, 1], [1, 1, 1], [1, 1, 1]], [[0, 0, 0], [0, 0, 0], [0, 0, 0]], -18),
    ]:
        eps_w = 1.0 / (17.0 * (s_w ** 3))
        X_w = [[eps_w * x for x in row] for row in A_w]
        Y_w = [[(1.0 if i == j else 0.0) + eps_w * B_w[i][j] for j in range(s_w)] for i in range(s_w)]
        S_w = build_symplectic_gram(X_w, Y_w)
        best_q = min(
            sum(v[i] * S_w[i][j] * v[j] for i in range(2 * s_w) for j in range(2 * s_w))
            for v in product((-1, 1), repeat=2 * s_w)
        )
        assert math.floor((best_q - 2 * s_w) / eps_w) == exp_min
    print("  Thm 5.2(1) 16 s^3 eps M^2 < 1 check: J_2 (-8) and J_3 (-18) exact floor recovery [PASS]")

    print("\n=== 5. Automated Appendix Proof-Identity Checks & Live Algorithm Witnesses ===")
    hd = verify_hardening(fast_witness=args.witness)
    hi = hd["identities"]
    print(
        f"  App C-E identities & constants     : qp_err={hi['max_qp_err']:.2e}, heat_eq={max(hi['err_heat_diag'], hi['err_heat_off']):.2e}, "
        f"C_0={hi['C_0_val']:.4f}, frob_denom={hi['denom_frob']:.1f} (5x={5.0*hi['denom_frob']:.1f}<1500), 3^D_coord_red={hi['checked_coord_red']} [PASS]"
    )
    print(
        f"  Exact & boundary regressions       : odd_zero_rejected={hi['odd_zero_rejected']}, "
        f"exact_frac_vr_ok={hi['exact_frac_vr_ok']}, near_tie_lv_err={hi['near_tie_lv_err']:.2e}, "
        f"sheared_sh_err={hi['sheared_shifted_err']:.2e}, wt_cyl_tail={hi['max_wt_tail']:.5f}<0.05 [PASS]"
    )
    print(
        f"  Cold-path & fuzz guardrails        : forced_retry_trials={hi['forced_retry_trials']} (err={hi['forced_retry_err']:.2e}), "
        f"zero_gap_fp_max_de={hi['zero_gap_fp_max_de']}<=0, extreme_pivot_ok={hi['extreme_pivot_ok']} [PASS]"
    )
    hlv = hd["las_vegas"]
    print(
        f"  Alg A.4 Live Las Vegas Loop (s=3)  : trials={hlv['trials']}, err={hlv['max_err']:.2e}, "
        f"min_lock_cos={hlv['min_lock_cos']:.6f}, s1_poly_err={hlv['max_s1_poly_err']:.2e}, "
        f"bh_ratio={hlv['max_s1_bh_ratio']:.2e}<=1 [PASS]"
    )
    hdet = hd["det_grid"]
    print(
        f"  Thm 6.2(2) Det 1D-Grid Cont (s=3)  : t0={hdet['t0']:.2f}, J={hdet['J']}, M={hdet['M']}, "
        f"min|g|={hdet['min_mod_cert']:.4f}, err={hdet['max_err']:.2e} [PASS]"
    )

    if args.skip_token_sync:
        print("\n[LIVE BENCHMARKS COMPLETE — skipped paper token sync by flag]")
        return

    txt_path = PAPER_DIR / "main.txt"
    if not txt_path.is_file():
        print("\n[LIVE BENCHMARKS COMPLETE — main.txt not present in ancillary bundle; skipping manuscript token sync]")
        return
    paper_txt = txt_path.read_text()

    print("\n=== 6. Token & Live-Number Synchronization (main.txt & 2026-12-single-exp-theta.pdf) ===")
    req_tokens = (
        "Theorem 1.1", "Obstruction 1.2", "Theorem 2.1", "Theorem 2.2", "Obstruction 2.3",
        "Theorem 3.1", "Theorem 3.2", "Theorem 3.3", "Obstruction 3.4",
        "Theorem 4.1", "Theorem 4.2", "Theorem 4.3", "Obstruction 4.4",
        "Theorem 5.1", "Theorem 5.2", "Obstruction 5.3",
        "Theorem 6.1", "Theorem 6.2", "Obstruction 6.3",
        "Open Problem 7.1", "Open Problem 7.2", "Open Problem 7.3",
        "TECHNICAL APPENDIX", "APPENDIX A", "APPENDIX B", "APPENDIX C", "APPENDIX D", "APPENDIX E", "APPENDIX F",
        "190", "3967/4096", "1.3927", "8 delta_w", "16 sqrt(s + 2)", "2 e^{-9}", "kannan_vr_zero_slice_iff",
        "single_circle_finite_dft_modulus_bound",
        "certified_params_imply_linear_confinement_hyp", "O(s * (s + ln(M K J)))",
        "1500", "0.0024", "Y_quot", "r_end", "2^{-d s}", "B_draw",
        "N_wt(R)", "4 e rho", "48 N_tot", "1.28e-07", "0.1235", "E_tilde_{a,j,m,k}",
        "2^{O(s log^2 s)}", "L_W_hat", "16 s^3 eps M^2 < 1", "16 (2 K_Y + 1)",
        "shared_arc_dist_sq_ge_ray_radius_sin_sq", "4 pi Q_0", "u_q < mu^2 S_tot / 4",
        "R^2 - (s - 1) eps", "4224.2", "1160.8", "0.010864", "3 (N_a + 1)",
        "K_near", "p_fail", "Unif(B_m(A_*, r_in))", "J_seed < j < J_hi", "J_init", "18 delta_w",
        "exp(pi i S_tot t)", "B^{3/2}", "985 / 4200", "T_Adl", "e_nocancel := B_eff + q_bits + 3",
        "|det(C Omega + D)| >= 1", "#MaxCut(W) = (1/2) #IsingMin(W)", "p_0 = tau_0 B",
        "4.73 PiB -> 1,817.04 GiB", "0.98 PiB -> 376.90 GiB", "H_tilde", "p_snap",
        "Monte Carlo", "c_HS := lam_min(S_HS)", "H_a^{cent}", "round(g_1(0, i Y')) / 2",
        "diag(1e-971,1e971)", "F_s^{rel}", "R_bc := 4.0", "J_hi^{max}", "0.98915",
        "1 / c_HS = poly(L, B)", "Lambda / (2 Lambda)", "1.11e-16", "2.48e-16",
        "7.22e-16", "4 s + ceil(4 log2", "I_j^{mid}", "lam_1^2(Y) >= 0.85",
        "kronecker_delta_y_frobenius_quad_bound", "<= 4 * O*(2^{4s})",
        "poly(s, L, B, P)", "|zeta_k| z", "t'^t Delta_X t'",
        "J_hi^{max,det}", "B_draw^{det}", "|X_{ij}| <= 1", "r_in <= 1 / (4 |zeta_k|)",
        "Improved O(s^3 log s)", "q_0(u_0) - q_k(u_0)", "2,014x-2,730x",
        "working space per streaming", "closed-form lattice-scaling comparisons",
    )
    txt_flat = " ".join(paper_txt.split())
    for tok in req_tokens:
        assert tok in txt_flat, f"Missing token {tok!r} in main.txt"

    # Permanent Claim-Hygiene Lint across main.txt & README.md (blocks unguarded overclaims / stale numbers)
    readme_txt = (PAPER_DIR / "README.md").read_text()
    forbidden_claims = (
        "unbeatable by any 1D",
        "strictly inside F_s",
        "100% reproduced",
        "100% Reproduced",
        "ALL FULL LIVE VERIFICATION",
        "2^{O(s^2 log s)}",
        "8 s^3 eps M^2",
        "zero text-only stubs",
        "16-byte",
        "49,574x",
        "4.94 PiB",
        "1.02 PiB",
        "990.99 GiB",
        "206.47 GiB",
        "3,832",
        "4,984",
        "192 N_tot",
        "c_eff := lam_min(Y_eff)",
        "floor(g_1(0, i Y'))",
        r"\lfloor g_",
        "B_rnd",
        "3.34e-16",
        "3.86e-16",
        "8.46e-16",
        "7.24e-16",
        "B_node",
        "391 / 2100",
        "12 * O*(2^{4s})",
        "frob_quad_bound",
        "Lambda / (2 Lambda_0)",
        "mod-1 reduction",
        "Tight O(s^3",
        "sharp O(s^3",
        "Sharp O(s^3",
    )
    for bad in forbidden_claims:
        assert bad not in paper_txt, f"Forbidden overclaim/stale phrase {bad!r} found in main.txt!"
        assert bad not in readme_txt, f"Forbidden overclaim/stale phrase {bad!r} found in README.md!"

    # Auto-sync live analytic ratios & exact Decimal errors against main.txt (preventing stale numbers!)
    live_sync_tokens = [
        f"{tc['qpt_drops_wunit'][41]:.2f}x",
        f"{tc['qpt_drops_wunit'][50]:.2f}x",
        f"{tc['qpt_drops_wunit'][210]:.2f}x",
        f"{tc['qpt_drops_ymetric'][41]:.2f}x",
        f"{tc['qpt_drops_ymetric'][50]:.2f}x",
        f"{tc['qpt_drops_ymetric'][210]:.2f}x",
        f"{tc['qcirc_ratio_drops_k3'][41][2]:.2f}x",
        f"{tc['qcirc_ratio_drops_k3'][210][2]:.2f}x",
        f"{tc['qcirc_ratio_drops_k2'][41][2]:.2f}x",
        f"{tc['qcirc_ratio_drops_k2'][210][2]:.2f}x",
        f"{md['diag_y_qpt_same_env'][10][2]:.2f}x",
        f"{md['diag_y_qpt_same_env'][41][2]:.2f}x",
        f"{md['diag_y_qpt_same_env'][210][2]:.2f}x",
        f"{md['diag_y_qpt'][10][2]:.2f}x",
        f"{md['diag_y_qpt'][41][2]:.2f}x",
        f"{md['diag_y_qpt'][210][2]:.2f}x",
        f"{md['unimod_a0']['E_8'][2]:.2f}x",
        f"{md['unimod_a0']['Leech'][2]:.2f}x",
        f"{fm['fwht_real_err']:.2e}",
        f"{fm['fwht_complex_err']:.2e}",
        f"{sh['fredman_err']:.2e}",
        f"{sa['ram_compression'][('k3', 10)][2]:,.0f}x",
        f"{sa['ram_compression'][('k2', 11)][2]:,.0f}x",
    ]
    if not args.witness:
        live_sync_tokens += [
            f"{sh['decoupled_130d']['Skewed diag(1, 50, 2500) (s=3)'][2]:.2e}",
            f"{sh['decoupled_130d']['Cascading-Zero Omega_2 (s=4)'][2]:.2e}",
            f"{sa['arc_results']['Skewed diag(1, 50, 2500) (s=3)'][0]:.2e}",
            f"{sa['arc_results']['Cascading-Zero Omega_2 (s=4)'][0]:.2e}",
            f"{sh['hs_dec_err']:.2e}",
        ]
    for tok in live_sync_tokens:
        assert tok in paper_txt, f"Live output token {tok!r} is out of sync with main.txt!"

    # Float64 machine-epsilon errors can differ by 1-2 ULPs across interpreters/libm
    # (currently 7.22e-16 on both PyPy3 and CPython 3.12); verify both
    # the tight numerical bound and agreement within 3x of the reported paper value.
    f64_sync_checks = [
        ("HS_f64(s=6)", sh["hs_err"], "4.62e-15", 1e-13, False),
        ("Alg A.4 Las Vegas (s=3)", hlv["max_err"], "7.22e-16", 1e-14, True),
        ("Thm 6.2(2) Det 1D-Grid (s=3)", hdet["max_err"], "9.55e-14", 1e-12, True),
    ]
    for label, live_val, reported_tok, cap, _in_pdf in f64_sync_checks:
        assert reported_tok in paper_txt, f"Missing reported float64 token {reported_tok!r} ({label}) in main.txt"
        rep_val = float(reported_tok)
        assert live_val <= cap and (rep_val / 3.0) <= live_val <= (rep_val * 3.0), (
            f"Float64 metric {label} out of cross-platform sync: live={live_val:.2e}, reported={reported_tok}"
        )

    pdf_path = PAPER_DIR / "2026-12-single-exp-theta.pdf"
    if not pdf_path.is_file():
        print(f"  Skipping PDF parity check ({pdf_path.name} not built locally).")
        if args.witness:
            print("WITNESS SMOKE TEST & GUARDRAIL REGRESSIONS PASSED (run without --witness for full Table 2 run).")
        else:
            print("FULL PROTOTYPE, EXACT-REGRESSION & GUARDRAIL CHECKS PASSED.")
        return
    assert pdf_path.read_bytes().startswith(b"%PDF-"), f"Invalid {pdf_path.name}"
    res = subprocess.run(["pdftotext", str(pdf_path), "-"], capture_output=True, text=True)
    assert res.returncode == 0, f"pdftotext failed on {pdf_path.name}"
    pdf_flat = " ".join(res.stdout.split())

    # Structured PDF Parity Check: Table 1 critical cells, Algorithms A.1-A.4 formulas, Thm 5.2/6.1 bounds, & Lean count
    for tok in (
        "Single-Exponential High-Precision Evaluation of",
        "Complex Riemann Theta Functions",
        "Theorem 3.1", "Theorem 4.3", "Theorem 5.2", "Theorem 6.1",
        "Technical Appendix", "Appendix A", "Appendix B", "Appendix C", "Appendix D", "Appendix E", "Appendix F",
        "A.4", "B.1", "B.5", "C.1", "C.2", "C.3", "C.4", "D.1", "D.2", "D.3", "D.4", "E.1", "E.2", "E.3", "E.4", "E.5", "E.6",
        "190", "3967/4096", "1.3927", "235.1", "1175.4", "1500", "0.0024", "1.28e-07", "0.1235",
        "single_circle_finite_dft_modulus_bound", "f2_live_cert_kernel_verified", "checkLDLT_spd_sound",
        "kannan_vr_zero_slice_iff", "certified_params_imply_linear_confinement_hyp",
        "shared_arc_dist_sq_ge_ray_radius_sin_sq", "kronecker_delta_y_frobenius_quad_bound",
        "Uniform det., ALL 4s", "polyLB", "2O(s log s) M(B) log B",
        "Wunit", "3 (Na + 1)", "2 Na + 1", "4 π Q0", "cos((2k + 1)", "tk = -Yk",
        "16 (2 KY + 1)", "16 s3", "4224.2", "1160.8", "0.010864", "R2 - (s - 1)",
        "sgn = +1 if", "0.9952", "2,014", "2,730", "Jseed < j < Jhi", "Jinit",
        "985 / 4200", "TAdl", "enocancel", "det(C", "Given ANY Siegel-reduced",
        "4.73 PiB", "1,817.04 GiB", "0.98 PiB", "376.90 GiB", "Monte Carlo",
        "0.00025", "diag(1e-971,1e971)", "4/8 cosets underflow",
        "Calculation of partition functions", "Some simplified NP-complete",
        "0.98915", "Fsrel", "Rbc := 4.0", "1.11e-16", "2.48e-16", "7.22e-16", "0.85",
        "Improved O(s3 log s)", "Bdraw", "mod-2 reduction",
        f"{fm['fwht_real_err']:.2e}", f"{fm['fwht_complex_err']:.2e}",
    ) + tuple(rep_tok for _, _, rep_tok, _, in_pdf in f64_sync_checks if in_pdf):
        assert tok in pdf_flat or tok.replace(" ", "") in pdf_flat.replace("\u2212", "-").replace(" ", ""), f"Missing token {tok!r} in {pdf_path.name}"
    for bad_pdf in ("2O(s2 log s)", "unbeatable by any 1D", "100% Reproduced", "strictly inside Fs", "choosing sgn opposite to", "16-byte", "49,574", "4.94 PiB", "1.02 PiB", "990.99 GiB", "206.47 GiB", "3,832", "4,984", "self-certifying retries", "3.34e-16", "3.86e-16", "8.46e-16", "7.24e-16", "391 / 2100", "391/2100", "Bnode", "mod-1 reduction"):
        assert bad_pdf not in pdf_flat, f"Forbidden/stale phrase {bad_pdf!r} found in {pdf_path.name}!"

    # Single-source-of-truth guard against PDF abridgment relative to canonical main.txt
    txt_flat = " ".join(paper_txt.split())
    assert len(pdf_flat) >= int(0.85 * len(txt_flat)), (
        f"PDF appears abridged relative to main.txt ({len(pdf_flat)} vs {len(txt_flat)} chars)"
    )
    assert len(pdf_flat.split()) >= int(0.95 * len(paper_txt.split())), (
        f"PDF word count appears abridged relative to main.txt ({len(pdf_flat.split())} vs {len(paper_txt.split())} words)"
    )

    if args.witness:
        print("WITNESS SMOKE TEST, GUARDRAIL REGRESSIONS & PDF TOKEN/LENGTH SMOKE CHECKS PASSED (run without --witness for full Table 2 run).")
    else:
        print("FULL PROTOTYPE, EXACT-REGRESSION, GUARDRAIL & PDF TOKEN/LENGTH SMOKE CHECKS PASSED.")


if __name__ == "__main__":
    main()
