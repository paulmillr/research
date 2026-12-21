# paulmillr/research

## 2026-12-20: Single-Exponential High-Precision Evaluation of Complex Riemann Theta Functions

PDF: 

Standalone computational number theory and lattice algorithms manuscript establishing a single-exponential $`\widetilde{O}(2^{2s}\mathrm{poly}(L)B^2)`$-time, $`\widetilde{O}(2^s\mathrm{poly}(L,B))`$-space zero-error Las Vegas algorithm for evaluating rank-$`s`$ complex Riemann theta functions across $`\mathcal{F}_s \times (\mathbb{Q}+i\mathbb{Q})^s`$, together with multidimensional anti-concentration, derandomization, and symplectic hardness barriers. All theorem statements, proofs, algorithmic specifications, and verification details live in [`2026-12-single-exp-theta.pdf`](https://hexagonmath.org/2612.04947v1) / [`main.txt`](./2026-12-single-exp-theta/main.txt) (Appendices A–F).

Includes [`libthetasolver`](./2026-12-single-exp-theta/c_solver/) (`1.0.0`, MIT-licensed C11 / FLINT 3.6.0 with C FFI, Python `ctypes` bindings, CMake, and `pkg-config`). Implements exact Voronoi reduction (MV13), streaming zero-error Las Vegas Stage 1 (default, with Alg. A.2 fallback), low-RAM Shared-Arc mode (Alg. A.3), certified all-characteristics mode (`--all-chars`), multi-core high-precision Stage 2 (10k–1M bits), and sparse doubling. Certified against FLINT 3.6.0 `acb_theta_all`:

| Benchmark | Parameters | FLINT 3.6.0 | `libthetasolver` | Speedup / Notes |
|---|---|---:|---:|---|
| **Genus crossover (default 0%-err LV)** | $s=5, B=64$, $F_5$ | 396.9 ms | **395.0 ms** | **1.00×** (crossover at $s=5$, PASS) |
| | $s=6, B=64$, $F_6$ | 6,430.0 ms | **2,241.9 ms** | **2.87×** (PASS) |
| | $s=7, B=64$, $F_7$ | 164,462.0 ms | **8,632.9 ms** | **19.05×** (`S2: 11.1 ms`; A.2 `--circle-fft`: `25.3 s` = `6.50×`) |
| **High-genus end-to-end (`--shared-arc`)** | $s=7 / 8 / 9 / 10$, $B=64$ | `164.5 s` ($s=7$) | **`7.25 / 23.1 / 18.9 / 45.9 s`** | `22.7×` at $s=7$; `s=10` (`1,024` cosets): `288 KB` S1 RAM, `S2: 78.8 ms`, `rad=2.52e-29` |
| **Ultra-high precision (multi-core S2)** | $s=3, B=100\text{k}$ | 289.6 ms | **259.6 ms** | **1.12×** (`S2: 231.9 ms`, `rad = 2^-100030.0`, PASS) |
| | $s=6, B=10\text{k} / 100\text{k}$ | `6,783.8 ms` ($10\text{k}$) | **`2.17 s / 4.01 s`** | **3.12×** at $10\text{k}$ (`PASS`); `100k` `S2: 1.93 s`, `rad = 2^-100030.0` |
| | $s=3, B=1\text{M}$ | — | **4.14 s** | `S2: 4.11 s`, `rad = 2^-1000030.0` (CERT) |
| **Extreme skewness invariance** | $s=3, K_Y = 10^4 \to 10^{40}$ | — | `1.43 s → 3.04 s` | Constant `M=40, J_hi=27, rad=8.78e-22` (PASS) |
| **All $4^s$ chars (`--all-chars`)** | $s=2..6$ ($I_2$, sheared, $F_3..F_6$) | `acb_theta_all` | 8/8 PASS | `0` mismatches through $4^6=4,096$ chars (`F_6` `S2: 8.6 ms`) |
| **Test suites (`make test`)** | 10 C suites + Python FFI | `acb_overlaps` | **100% PASS** | `test_table2` 11/11, `test_differential` 16/16 (`<4 s`), `test_mv13` 13/13 ($E_8, F_{10}$), `test_sub2s_doubling` through $s=12$ |
