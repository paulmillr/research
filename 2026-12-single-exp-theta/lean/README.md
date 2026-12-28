# `ThetaSolver` Lean 4 Formalization

Standalone Lean 4 (`v4.36.0`) package mechanizing the algebraic, lattice-geometric, finite-DFT streaming sign-locking (including the full-radius bound for reused roots, continuous branch selection and the terminal $N$-free Parseval $L^2$ $\alpha = 7/10$ and $k = 1$ Pythagorean $\alpha = 4/5$ shrink bounds plus the real-axis $X = 0$ sharp majorant), $M=1$ six-point auxiliary shift (including the tightened $O(s^3)$ / $O(s^2 \log s)$ Polar-Torus margin), combinatorial, and Kronecker-SWAR Tier 3A kernel certificate-checking core of the manuscript (**17 modules**, **250 public theorems/lemmas**, **80 public defs/structures/inductives**, `0 sorry`, `0 admit`, `0 native_decide`, standard axioms `[propext, Classical.choice, Quot.sound]` only).

## Scope

Lean 4 formalizes pure algebraic identities, quadratic-form and matrix-block factorizations, Voronoi/Babai/Abel/LLL inequalities, combinatorial bijections, exact rational proof-carrying certificate checkers (`CertChecker`), and elementary transcendental anchor inequalities. It does not define Riemann theta functions, Siegel spaces $\mathbb{H}_s / \mathcal{F}_s$, GOE probability spaces, holomorphic function theory, FFTs, or floating-point/ball-arithmetic solvers; complete analytic proofs appear in Appendices B–D of [`../main.txt`](../main.txt) (full inventory in Appendix E).

## Build & Axiom Audit

```bash
lake build ThetaSolver

# Verify Tier 3A kernel certificate checker axioms:
lake env lean --stdin <<'EOF'
import ThetaSolver.CertChecker
#print axioms CertChecker.checkLDLT_spd_sound
#print axioms CertChecker.checkCWTreeSWAR_sound
#print axioms CertChecker.vrq_merge_voronoi_sound
#print axioms CertChecker.disk_chain_sign_lock_propagation
#print axioms CertChecker.f2_live_cert_kernel_verified
EOF
```

To kernel-verify any live `libthetasolver-cert-v1` JSON certificate exported by `theta_cli --emit-cert` (using zero-Mathlib `CertKernel` 2D VR-block × coset-chunk sharding with 4-layer OOM defense and live `/proc` aggregate RSS watchdog — verified live on worst-case $s = 11$ with `8.38M` checks in `19.1 s` at `9.5 GiB` peak and $s = 14$ with `536.8M` checks in `12.3 min` at `17.2 GiB` peak on `8` cores):

```bash
python3 ../c_solver/cert_to_lean.py path/to/cert.json --verify --jobs 8 --max-total-mem-mb 16384
```

## Modules (`ThetaSolver.*`)

| Module | Pub Thms | Defs | Mechanized Scope |
|---|---:|---:|---|
| `UnconditionalFourR` | 34 | 9 | Parity-phase constancy, Kannan slices, tie-counting bijection |
| `SymplecticFwhtObstructions` | 2 | 0 | Symplectic isoduality $M^\top J M = J$, $G(J^\top G J) = I$, FWHT radius |
| `SubquadraticThetaDoubling` | 11 | 0 | XOR rectangle bijection, Fredman gating, +Gauss coercivity, $\Omega_m$ pairing |
| `CauchyComplexThetaDoubling` | 13 | 1 | Mod-4 / mod-$2r$ packing, $(r e^{i\pi/24})^{24}$, HKZ $R^{-\top} e_1$, pole amplification |
| `KyFreeComplexThetaSolver` | 12 | 0 | Successive-minima $\mathrm{VR}$, $W_{\mathrm{unit}}$ Loewner/Abel $s/4$, $\alpha = 4/9$ cylinder |
| `CartanDerandomizedThetaSolver` | 14 | 0 | Frobenius rank-2 identity/bound, unshifted 2nd-min $\mathrm{VR}$, UHP margin, diagonal kill |
| `TightCartanCircleBounds` | 16 | 0 | Orthogonal gap identity, hyperbolic/outer Blaschke, Gibbs annuli, `ldexp` triangle |
| `MultidimGoeAnticoncentration` | 14 | 0 | Path-Laplacian $0 \le B_a \le 4 I$, $\Delta_0 \ge 3/2$ $q = 0$ anchor, RN tail |
| `SharedArcAndUnifiedSolver` | 8 | 0 | Two-ray enclosure, $R_z$-free ray distance, sign-lock, $(31/64)^2$ near-vector gap |
| `ShiftedDecoupledThetaAndHardness` | 17 | 0 | Shifted duplication/$\mathrm{VR}$/Kannan zero-slice, centered identity, $(29/32)$ confinement, HS |
| `SymplecticLatticeHardness` | 12 | 0 | Exact $S J S = J$, $S = I + \varepsilon H + \varepsilon^2 R$, $(s+1)$ Max-Cut, Schur compression |
| `ExactFwhtAndDenseMaxCut` | 4 | 0 | FWHT crossover, Minkowski-signed Gershgorin & Ising gap recovery |
| `ThetaSolverDerandomization` | 16 | 0 | LLL back-substitution/$\lambda_{\min}$, base-$Q$ Kronecker $\Delta_Y$, Adleman, single-matrix kill |
| `SingleCircleStreamingSignLock` | 14 | 0 | Full-radius Parseval, continuous root signs, terminal Parseval $L^2$ ($\alpha = 7/10$ & $k=1$ $\alpha = 4/5$), $X=0$ majorant, $L^1$ mean-modulus bounds, aliasing tails, closed-disk sign-lock, top-down $O(NJ)$ lock |
| `CertKernel` | 3 | 41 | Zero-Mathlib (`Init`-only) Tier 3A reflection: bit-packed `VRQTree`/`CWTree` Kronecker-SWAR checkers, flat Int Stage-0/Stage-1 checkers, tree combiners |
| `CertChecker` | 45 | 29 | Tier 3A soundness over $\mathbb{R}$: unimodularity, $LDL^\top$ SPD, Kronecker-SWAR & 2D VR-block merger (`checkCWTreeSWAR_sound`, `vrq_merge_voronoi_sound`), disk-chain lock, live $\mathcal{F}_2$ cert |
| `AuxiliaryShiftQuasilinearTheta` | 15 | 0 | 6-point cancellation/gaps/exp-sep, $W_{\mathrm{unit}}$ shift & $\alpha \in [0,2]$ confinement, Polar-Torus $W_{\mathrm{unit}}$-Voronoi strip Cartan ($O(s^3)$ all $\mathcal{F}_s$ / $O(s^2 \log s)$ orthog.), Lagrange circle / dual cover / $O(s^6)$ fallback, 2-regime error, linear $i\beta$ obstruction |
