# paulmillr/research

## 2026-12-20: Single-Exponential High-Precision Evaluation of Complex Riemann Theta Functions

Standalone computational number theory and lattice algorithms manuscript establishing a single-exponential $`\widetilde{O}(2^{2s}\mathrm{poly}(L)B^2)`$-time, $`\widetilde{O}(2^s\mathrm{poly}(L,B))`$-space zero-error Las Vegas algorithm for evaluating rank-$`s`$ complex Riemann theta functions across $`\mathcal{F}_s \times (\mathbb{Q}+i\mathbb{Q})^s`$, together with multidimensional anti-concentration, derandomization, symplectic hardness barriers, and a 15-module Lean 4 formalization (190 public theorems/lemmas, `0 sorry`, standard axioms only, including a Tier-3A kernel certificate checker). All theorem statements, proofs, algorithmic specifications, and verification details live in [`2026-12-single-exp-theta.pdf`](https://hexagonmath.org/2612.04947v1) / [`main.txt`](./2026-12-single-exp-theta/main.txt) (Appendices A–F).

Includes [`libthetasolver`](./2026-12-single-exp-theta/c_solver/) (`1.0.0`, MIT-licensed C11 library built on FLINT 3.6.0 / Arb with C FFI, Python `ctypes` bindings, CMake, and `pkg-config`). Implements exact Gram-matrix Voronoi reduction (MV13), Single-Circle Streaming Discrete Poisson–Cauchy zero-error Las Vegas Stage 1 (default, with Alg. A.2 fallback), certified $`s \ge 6`$ sub-$`2^{2s}`$ doubling (low-scale FWHT, parallelogram-gap $`O(1)`$ collapse, Cauchy–Schwarz tropical-slack sparse), low-RAM Shared-Arc mode (Alg. A.3), certified all-characteristics mode (`--all-chars`), multi-core high-precision Stage 2 (`10k–116.3M` bits / `35M` decimal digits), and three-tier certification (pure-Arb outward-rounded bounds, standalone Python proof-carrying verifier `verify_cert.py`, and Lean 4 kernel checker `cert_to_lean.py`). Certified against FLINT 3.6.0 `acb_theta_all`:

| Benchmark ($`\mathcal{F}_s`$, Linux x86\_64) | Parameters | FLINT 3.6.0 (1t) | `libthetasolver` | Speedup / Verification |
|---|---|---:|---:|---|
| Genus crossover (default 0%-err LV, $`2^s`$ chars) | $`s = 5, B = 64`$ | `374.1 ms` | **`102.2 ms`** | **`3.66×`** (`acb_overlaps` PASS) |
| Genus crossover (default 0%-err LV, $`2^s`$ chars) | $`s = 6, B = 64`$ | `6.29 s` | **`466.6 ms`** | **`13.48×`** (`acb_overlaps` PASS) |
| Genus crossover (default 0%-err LV, $`2^s`$ chars) | $`s = 7, B = 64`$ | `155.4 s` | **`1.65 s`** | **`94.25×`** (`acb_overlaps` PASS) |
| Shared-Arc $`d = 1`$ RAM mode (`--shared-arc`) | $`s = 7 \to 10, B = 64`$ | `155.4 s` ($`s = 7`$) | **`7.25 → 45.89 s`** | **`21.4×`** at $`s = 7`$; $`s = 10`$ uses `288 KB` S1 RAM |
| All $`4^s`$ characteristics (`--all-chars`) | $`s = 2 \dots 6`$ | `acb_theta_all` | **8/8 PASS** | 100% 1-to-1 parity ($`4^6 = 4{,}096`$ chars) |
| High precision, shifted ($`z \ne 0`$, 8t vs 1t) | $`s = 3`$, `1M` dec (`3.32M` b) | `27.01 s` | **`9.05 s`** (`549 MB` RSS) | **`2.99×`** (`acb_overlaps ALL_PASS`) |
| High precision, unshifted (8t vs 1t) | $`s = 3`$, `35M` dec (`116.3M` b) | `886.3 s` (`10.1 GB` tot) | **`321.9 s`** (`5.74 GB` RSS) | **`2.75×`** (`acb_overlaps ALL_PASS`) |
