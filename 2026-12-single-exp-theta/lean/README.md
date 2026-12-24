# `ThetaSolver` Lean 4 Formalization

Standalone Lean 4 (`v4.36.0`) package mechanizing the algebraic, lattice-geometric, finite-DFT streaming sign-locking, combinatorial, and Tier 3A kernel certificate-checking core of the manuscript (**15 modules**, **190 public theorems/lemmas**, **31 public defs/structures**, `0 sorry`, `0 admit`, `0 native_decide`, standard axioms `[propext, Classical.choice, Quot.sound]` only).

## Scope

Lean 4 formalizes pure algebraic identities, quadratic-form and matrix-block factorizations, Voronoi/Babai/Abel/LLL inequalities, combinatorial bijections, exact rational proof-carrying certificate checkers (`CertChecker`), and elementary transcendental anchor inequalities. It does not define Riemann theta functions, Siegel spaces $\mathbb{H}_s / \mathcal{F}_s$, GOE probability spaces, holomorphic function theory, FFTs, or floating-point/ball-arithmetic solvers; complete analytic proofs appear in Appendices B–E of [`../main.txt`](../main.txt) (full inventory in Appendix F).

## Build & Axiom Audit

```bash
lake build ThetaSolver

# Verify Tier 3A kernel certificate checker axioms:
lake env lean --stdin <<'EOF'
import ThetaSolver.CertChecker
#print axioms CertChecker.checkLDLT_spd_sound
#print axioms CertChecker.checkVoronoiCoset_sound
#print axioms CertChecker.disk_chain_sign_lock_propagation
#print axioms CertChecker.f2_live_cert_kernel_verified
EOF
```

To kernel-verify any live `libthetasolver-cert-v1` JSON certificate exported by `theta_cli --emit-cert`:

```bash
python3 ../c_solver/cert_to_lean.py path/to/cert.json --verify
```

## Modules (`ThetaSolver.*`)

| Module | Pub Thms | Defs | Mechanized Scope |
|---|---:|---:|---|
| `UnconditionalFourR` | 34 | 8 | Parity-phase constancy, Kannan slices, tie-counting bijection |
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
| `SingleCircleStreamingSignLock` | 6 | 0 | Finite-DFT mean-modulus & aliasing tail, closed-disk $(N-1)\bar{D} + T_{\mathrm{alias}}$, top-down $O(NJ)$ lock |
| `CertChecker` | 11 | 21 | Tier 3A kernel checker: unimodularity, $LDL^\top$ SPD, Voronoi min/gap, disk-chain lock, live $\mathcal{F}_2$ cert |
