# Single-Exponential High-Precision Evaluation of Complex Riemann Theta Functions

**Author:** Paul Miller

Standalone computational number theory and lattice algorithms manuscript establishing a canonical simultaneous single-exponential, quasi-linear-precision $\widetilde{O}(2^{2s}\mathrm{poly}(L)M(B)\log B)$-time, $\widetilde{O}(2^s\mathrm{poly}(L,B))$-space zero-error Las Vegas framework (Theorem 3.4 / Algorithm A.2 + Single-Circle Streaming Discrete Poisson–Cauchy: $M = 1$ six-point auxiliary shift $z_t + W_{\mathrm{unit}}$, zero Chebyshev interpolation, zero $\Omega$-perturbation, with $K_Y$-, $\lambda_1$-, and $B$-free $O(s^3)$ zero-avoidance margin across all $\mathcal{F}_s$ and $O(s^2 \log s)$ on orthogonal/diagonal $Y$) for evaluating rank-$s$ complex Riemann theta functions across $\mathcal{F}_s \times (\mathbb{Q}+i\mathbb{Q})^s$, together with polar-cone anti-concentration, symplectic #P / ETH hardness barriers, derandomization limits, a certified proof-carrying C11 library built on FLINT/Arb, and a 17-module Lean 4 formalization (with pure-kernel certificate verification through worst-case genus $s = 14$, `536.8M` pairwise Voronoi checks).

## Contents

| Path | Description |
|---|---|
| [`2026-12-single-exp-theta.pdf`](2026-12-single-exp-theta.pdf) | Typeset 33-page focused journal `pdfLaTeX` manuscript (14 pp main paper + 19 pp Technical Appendices A–E & References). |
| [`main.tex`](main.tex) | Self-contained pure-ASCII `pdfLaTeX` source generated from `main.txt`. |
| [`main.txt`](main.txt) | Canonical plain-text source of the manuscript. |
| [`versions/`](versions/) | Archived TeX snapshots (`v1.tex`, `v2.tex`, `v3.tex`). |
| [`scripts/`](scripts/) | Paper-specific `txt2tex` builder (`build_theta_tex.py`), notation dialect (`theta_notation.py`), and regression tests (`test_paper_txt2tex.py`). |
| [`c_solver/`](c_solver/README.md) | C11 library with direct and six-point auxiliary-shift solvers, all-characteristic evaluation, JSON replay and FLINT comparisons. The full-radius check applies to every root used by lower levels. Table 3 and Figure 2 use the revised build. The matched $b=0$ QL and sum comparisons used zero retries under the guard schedule described in the [benchmark notes](c_solver/README.md#benchmarks-linux-x86_64-flint-360). The precision ladders check overlap against `acb_theta_all` with a separate guard. Full JSON replay is available through 4,096 bits. Larger certificates cover Stages 0 and 1 and output radii. |
| [`lean/`](lean/README.md) | Standalone Lean 4 (`4.36.0`) package (`ThetaSolver`, 17 modules, 250 public theorems/lemmas, 80 public defs/structures/inductives, `0 sorry`, `0 native_decide`, standard axioms only) covering the algebraic, lattice-geometric, finite-DFT Parseval-$L^2$ streaming sign-locking, $M=1$ six-point auxiliary shift (including Polar-Torus $O(s^3) / O(s^2 \log s)$ margin), and bit-packed zero-Mathlib kernel certificate checker (verified live at $s = 11$ in `19.1 s` and $s = 14$ with `536.8M` checks in `12.3 min`). |
| [`theta_solver/`](theta_solver/README.md) | Pure-Python stdlib verification prototype for small-$s$ witnesses, exact rational/Decimal regressions, and cost-formula checks. |
| [`reproduce.py`](reproduce.py) | Standalone verification driver checking `theta_solver/` witnesses, regressions, and `main.txt`/`2026-12-single-exp-theta.pdf` parity. |

## Quick Start

`pypy3` is recommended for `reproduce.py` (standard `python3` also works with zero third-party packages; `pdftotext` is used for PDF parity checks):

```bash
# Fast witness & PDF parity smoke test (~65s on pypy3):
pypy3 reproduce.py --witness

# Full prototype, regression, and PDF parity run (~3 min on pypy3):
pypy3 reproduce.py

# Build & verify libthetasolver 1.0.0 (12 C/FLINT suites, Python FFI, JSON certs, FLINT ladder):
make -C c_solver FLINT_PREFIX=/path/to/flint test
make -C c_solver FLINT_PREFIX=/path/to/flint ladder
make -C c_solver FLINT_PREFIX=/path/to/flint tie-ladder  # Figure 2(b), I_2 through 10M bits
make -C c_solver FLINT_PREFIX=/path/to/flint bench
make -C c_solver FLINT_PREFIX=/path/to/flint bench-matched
python3 c_solver/python/thetasolver.py

# Build the standalone 17-module Lean 4 formalization & kernel certificate checker:
cd lean && lake build ThetaSolver
```
