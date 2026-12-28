## 1. Completed & Included in Paper 1

- **Canonical $M = 1$ single-exponential, quasi-linear-$B$ solver (Theorem 3.4, Algorithm A.2):** Evaluates $\tilde{\theta}_a(z, \Omega)$ and $g_a(z, \Omega)$ across all $2^s$ characteristics on rational $\mathcal{F}_s^{\mathrm{rel}} \times \mathbb{Q}[i]^s$ in expected $\widetilde{O}(2^{2s}\mathrm{poly}(L)M(B)\log B)$ zero-error Las Vegas time and $\widetilde{O}(2^s\mathrm{poly}(L, B))$ space, with $W_{\mathrm{unit}}$, Kannan MV13 preparation, Polar-Torus $O(s^3)$ / $O(s^2 \log s)$ margin, and full-radius Parseval-$L^2$ Single-Circle Streaming-PC sign-locking.
- **Hardness, structured escape & derandomization baselines (Sections 4 & 5.2):** Strictly dense non-orthogonal Siegel #Max-Cut (#P-hard, $2^{\Omega(s)}$ deterministic ETH), $3^D$ / $O^*(6^s)$ collapses, fixed-rank-$k$ Complex-Phase Hubbard-Stratonovich ($\widetilde{O}(2^s\mathrm{poly}(L, B))$ on balanced splits), Kronecker tie-breaking, $B$-free $\mathrm{poly}(s, L)$ Adleman advice, and uniform $\widetilde{O}(2^{3s})$ 1D-grid on tie-free inputs.
- **Certified C11/FLINT library & Lean 4 formalization (Section 5, Appendix E):** `libthetasolver 1.0.0`, matched $b=0$ FLINT 3.6.0 benchmarks (up to 3.63x 1t / 13.14x 12t at $s=11$, scaling to $s=14$), standalone Python JSON replay (`verify_cert.py`), and 17-module Lean 4 package (`ThetaSolver`, 250 theorems, `0 sorry`, kernel cert checks live to $s=14$).

## 2. Solved Follow-Up Research on the $\kappa < 2$ Frontier (Unpublished / Paper 2 Material)

### Positive Sub-$2^{2g}$ Algorithmic Regimes
- **3-Block Triangle-FMM & Grayson/Schur Reductions:**
  - Disjoint block-diagonal energy-shell 3-way Triangle-FMM, Grayson/Harder–Narasimhan canonical filtration peeling with overlattice glue-character lifting, half-integer conditional Schur-centered 3-block FMM, and sub-dimensional block-CVP covering-radius certification.
  - Abel-normalized metric reduction and scale-free Schur-test PSD factor stability ($\eta(E) \le 0.15$) certifying polynomial working precision, extended via a Cholesky-asymmetric $\theta$-balanced 3-block gauge to handle indefinite pair-block forms $M_{ab}$ on multi-scale lattices.
- **Discrete Cramér–Chernoff Excess-Shell Entropy:**
  - Replaced continuous Euclidean ball-volume accounting with exact discrete Cramér–Chernoff excess-shell truncation on decoupled $\mathbb{Z}^{g_k}$ Schur blocks, closing the semistable unipotent-shear family $B_{g,\varepsilon}(C)$ unconditionally under deterministic WXXZ for all $\varepsilon \in (0, 0.50]$, arbitrary $C$, dense $X \neq 0$, and $\mathrm{Im}(z) \neq 0$.
  - Generalized to Voronoi-packing ground-state and convex excess-shell entropy on high-$\rho$ semistable blocks.
- **Non-Schur Global ADRS15 DGS & Short-Vector Deflation:**
  - Broke Schur-block $\gamma$-spread barriers on Haar-generic semistable lattices $X_g \hookrightarrow \mathcal{F}_g$ via basis-invariant non-Schur ADRS15 discrete-Gaussian all-coset sampling, extended across multi-scale Grayson strata via AM–GM macro-stratum coarse-graining and dense-$X$ $\Lambda$-doubling, plus near-$\mathbb{Z}^g$ high-$\rho$ quasi-isometry transfer.
  - Overcame high-smoothing-parameter walls on strictly stable self-dual Construction-A lattices $\Lambda_A(p, C)$ and on $D_g^*$ via short-vector-deflated sub-smoothing non-Schur DGS.

### Sharp Obstructions & Refutations Establishing the Boundary
- **Schur-Block & Unimodular Re-Basing Walls:** Refuted universal $\kappa < 2$ via fixed-basis four-way dichotomy, unimodular $GL_g(\mathbb{Z})$ shear-mixing re-basing, $k \ge 4$ cyclic nested-Schur FMM, and even-shift dual-coset 3-block FMM; proved a Schmidt–Thunder basis-invariant Schur-block $\gamma$-spread and recursive $k$-block divergence obstruction on Haar-generic $X_g \hookrightarrow \mathcal{F}_g$.
- **Non-Schur DGS & Excess-Shell Walls:** Proved primal-vs-dual Poisson mass-certificate obstruction, Reverse-Minkowski smoothing wall, strictly stable self-dual Construction-A high-$\eta$ obstruction (subsequently bypassed via short-vector deflation), and exact $\mathbb{Z}^d$ Cramér–simplex plus non-Schur isotropic DGS covering-radius ($\rho > 0.23420$) and dual unit-vector smoothing walls.

## 3. Open Problems & TODO Research

### Theoretical Frontiers
- [ ] **Universal $\kappa < 2$ vs. $2^{(2-o(1))s}$ lower bound across all $\mathcal{F}_s$ (Paper 1 Open Problem 5.2):**
  - Extend recursive short-vector deflation to arbitrary unstructured high-$\eta$ strictly stable self-dual lattices $L_0$, or prove a non-product obstruction defeating all $2^{o(g)}$-computable sublattice deflations.
  - Prove uniform $O(\sqrt{\delta})$ semistable excess-shell volume continuity and resolve anisotropic/deflated block-3 enumeration on high-$\rho$ non-product blocks.
  - Close the residual thick-Grayson ($g_A > g_1 + g_2$ / $g_A < g_1$) indefinite-$M_{ab}$ precision boundary.
- [ ] **Uniform PIT-adjacent derandomization (Paper 1 Open Problem 5.1):** Construct a uniform deterministic $\mathrm{poly}(s, L, B)$-size hitting set for $(a_w, u_t)$ or $A_X$ on arbitrary tied Siegel matrices, removing Las Vegas randomness from Theorem 3.4.
- [ ] **Tighten Polar-Torus zero-avoidance margin from $O(s^3)$ to $O(s^2 \log s)$ on general $\mathcal{F}_s$ (Paper 1 Open Problem 5.3):** Bypass Banaszczyk's $\mu(\Lambda^*) = \Theta(s)$ Voronoi diameter while staying $K_Y$-, $\lambda_1$-, and $B$-free.

### Engineering & Formalization TODOs
- [ ] **C11 solver completeness (`c_solver/`):** Wire the per-coset Circle-FFT fallback and exact MV13 Stage-0 dispatch into `libthetasolver` (closing the tiny-gap dense dyadic slowdown at $s \ge 8$).
- [ ] **End-to-end Lean 4 formalization:** Formalize the analytic premises from Appendices B–D (holomorphic Cauchy/Jensen/Polya bounds, Banaszczyk transference, VR completeness, and Stage-2 numeric ball replay).
- [ ] **Megabit Stage-2 certificate replay:** Extend full Stage-2 replay in `verify_cert.py` beyond $B = 4{,}096$ bits.
