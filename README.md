# Research

Standalone manuscripts, proofs, implementations, and formal verification artifacts.

## Papers

| Directory | Title | Artifacts |
|---|---|---|
| [`2026-12-single-exp-theta/`](2026-12-single-exp-theta/README.md) | *Single-Exponential High-Precision Evaluation of Complex Riemann Theta Functions* | [PDF on hexagonmath](https://hexagonmath.org/2612.04947), `main.tex`, `main.txt`, `versions/`, `c_solver/` (`libthetasolver 1.0.0`), `lean/` (`ThetaSolver`, 17 modules, 250 theorems), `theta_solver/`, `reproduce.py` |

## Shared Tooling

- [`tools/`](tools/txt2tex.md) — `txt2tex` v2 lossless ASCII math parser, TeX emitter, and PDF audit utilities (`txt2tex_core.py`, `txt2tex_math.py`, `txt2tex.md`).

## Quick Start

```bash
make test            # Run txt2tex & notation regression tests
make paper-lint      # Lint 2026-12-single-exp-theta/main.txt without writing files
make paper-pdf       # Rebuild 2026-12-single-exp-theta/main.tex and PDF
make paper-witness   # Fast Python prototype smoke test
make c-test          # Build & test libthetasolver 1.0.0 against FLINT 3.6.0
make lean-paper      # Build Lean 4 formalization (ThetaSolver)
```
