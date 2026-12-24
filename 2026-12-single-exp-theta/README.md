# Single-Exponential High-Precision Evaluation of Complex Riemann Theta Functions

Standalone computational number theory and lattice algorithms manuscript establishing a single-exponential $\widetilde{O}(2^{2s}\mathrm{poly}(L)B^2)$-time, $\widetilde{O}(2^s\mathrm{poly}(L,B))$-space zero-error Las Vegas algorithm for evaluating rank-$s$ complex Riemann theta functions across $\mathcal{F}_s \times (\mathbb{Q}+i\mathbb{Q})^s$, together with multidimensional anti-concentration, derandomization, symplectic hardness barriers, a certified, proof-carrying C11 library built on FLINT/Arb, and a 15-module Lean 4 formalization.

## Contents

| Path | Description |
|---|---|
| [`2026-12-single-exp-theta.pdf`](2026-12-single-exp-theta.pdf) | Typeset 43-page `pdfLaTeX` manuscript (main paper + Technical Appendices A–F). |
| [`main.tex`](main.tex) | Self-contained pure-ASCII `pdfLaTeX` source generated from `main.txt`. |
| [`main.txt`](main.txt) | Canonical plain-text source of the manuscript. |
| [`c_solver/`](c_solver/README.md) | MIT-licensed C11 library built on FLINT 3.6.0 / Arb (`libthetasolver 1.0.0`): Algorithms A.1–A.4, Single-Circle Streaming PC (default), `--all-chars`, 4-tier sub-$2^{2s}$ doubling, Tier 1 pure-Arb bounds, Tier 2 proof-carrying certs (`verify_cert.py`), Tier 3A Lean exporter (`cert_to_lean.py`), and FLINT cross-checks through 35M decimal digits (`2.75×` faster than FLINT at $s = 3$; `3.7×` at $s = 5$, `13.5×` at $s = 6$, `94.3×` at $s = 7$). |
| [`lean/`](lean/README.md) | Standalone Lean 4 (`4.36.0`) package (`ThetaSolver`, 15 modules, 190 public theorems/lemmas, `0 sorry`, `0 native_decide`, standard axioms only) covering the algebraic, lattice-geometric, finite-DFT streaming, and Tier 3A kernel certificate-checking core. |
| [`theta_solver/`](theta_solver/README.md) | Pure-Python stdlib verification prototype for small-$s$ witnesses, exact rational/Decimal regressions, and cost-formula checks. |
| [`reproduce.py`](reproduce.py) | Standalone verification driver checking `theta_solver/` witnesses, regressions, and `main.txt`/`2026-12-single-exp-theta.pdf` parity. |

## Quick Start

`pypy3` is recommended for `reproduce.py` (standard `python3` also works with zero third-party packages; `pdftotext` is used for PDF parity checks):

```bash
# Fast witness & PDF parity smoke test (~65s on pypy3):
pypy3 reproduce.py --witness

# Full prototype, regression, and PDF parity run (~3 min on pypy3):
pypy3 reproduce.py

# Build & verify libthetasolver 1.0.0 (11 C/FLINT suites, Python FFI, Tier-2 certs, FLINT ladder):
make -C c_solver FLINT_PREFIX=/path/to/flint test
make -C c_solver FLINT_PREFIX=/path/to/flint ladder
make -C c_solver FLINT_PREFIX=/path/to/flint bench
python3 c_solver/python/thetasolver.py

# Build the standalone 15-module Lean 4 formalization & Tier 3A kernel checker:
cd lean && lake build ThetaSolver
```
