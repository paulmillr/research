# Single-Exponential High-Precision Evaluation of Complex Riemann Theta Functions

Standalone computational number theory and lattice algorithms manuscript establishing a single-exponential $`\widetilde{O}(2^{2s}\mathrm{poly}(L)B^2)`$-time, $`\widetilde{O}(2^s\mathrm{poly}(L,B))`$-space zero-error Las Vegas algorithm for evaluating rank-$`s`$ complex Riemann theta functions across $`\mathcal{F}_s \times (\mathbb{Q}+i\mathbb{Q})^s`$, together with multidimensional anti-concentration, derandomization, and symplectic hardness barriers. All theorem statements, proofs, algorithmic specifications, and verification details live in [`2026-12-single-exp-theta.pdf`](2026-12-single-exp-theta.pdf) / [`main.txt`](./2026-12-single-exp-theta/main.txt) (Appendices A–F).

## Files

- [`2026-12-single-exp-theta.pdf`](https://hexagonmath.org/2612.04947v1) — Typeset `pdfLaTeX` manuscript (main paper + Technical Appendices A–F).
- [`main.tex`](main.tex) — Self-contained pure-ASCII `pdfLaTeX` source generated from `main.txt`.
- [`main.txt`](main.txt) — Canonical plain-text source of the manuscript.
- [`reproduce.py`](reproduce.py) — Standalone verification driver (pure Python stdlib; checks prototype witnesses, exact rational/Decimal regressions, cost formulas, and `main.txt`/`2026-12-single-exp-theta.pdf` parity).
- [`theta_solver/`](theta_solver/) — Pure-Python stdlib verification prototype for small-$s$ benchmarks and regressions.
- [`c_solver/`](c_solver/) — (`1.0.0`, MIT-licensed C11 / FLINT 3.6.0 with C FFI, Python `ctypes` bindings, CMake, and `pkg-config`). Implements exact Voronoi reduction (MV13), streaming zero-error Las Vegas Stage 1 (default, with Alg. A.2 fallback), low-RAM Shared-Arc mode (Alg. A.3), certified all-characteristics mode (`--all-chars`), multi-core high-precision Stage 2 (10k–1M bits), and sparse doubling. Certified against FLINT 3.6.0 `acb_theta_all`.
    - **Speedups:** matches FLINT at `s=5`, `2.87x` faster at `s=6`, and `19.05x` faster at `s=7` (171.2 MB peak RSS).
    - **High precision (Stage 2):** `s=3, B=100k` in `259.6 ms`, `s=6, B=10k` in `2.17 s` (`3.12x` faster than FLINT), and `s=3, B=1M` in `4.14 s`.
    - **Scale:** Shared-Arc certified through `s=10` (`45.9 s`, `288 KB` Stage-1 RAM); `--all-chars` verified through 4,096 characteristics; doubling through `s=12`; MV13 through E8/F10 in `< 0.72 s`.=
- [`lean/`](lean/) — Standalone Lean 4 (`4.30.0-rc2`) package (`ThetaSolver`, 14 modules, 179 public theorems/lemmas; `0 sorry`, standard axioms only) mechanizing the algebraic, lattice-geometric, finite-DFT streaming sign-locking, and combinatorial core; analytic proofs appear in Appendices B–E (exact scope in Appendix F).

## Build & Verify

`pypy3` is recommended for `reproduce.py` (standard `python3` also works with zero third-party packages; `pdftotext` is used for PDF parity checks):

```bash
# Fast smoke test (~65s on pypy3):
pypy3 reproduce.py --witness

# Full Table 2 prototype, regression, and PDF parity run (~3 min on pypy3):
pypy3 reproduce.py

# Build & verify the C11/FLINT 3.6.0 library (libthetasolver 1.0.0) & Python ctypes FFI:
make -C c_solver FLINT_PREFIX=/path/to/flint test
make -C c_solver FLINT_PREFIX=/path/to/flint bench
python3 c_solver/python/thetasolver.py

# Build the standalone Lean 4 algebraic/geometric core:
cd lean && lake build ThetaSolver
```
