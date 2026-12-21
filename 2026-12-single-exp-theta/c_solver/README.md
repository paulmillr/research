# `libthetasolver` (C11 / FLINT 3.6.0)

Certified single-exponential complex Riemann theta solver implementing Algorithms A.1–A.4, Single-Circle Streaming Discrete Poisson–Cauchy zero-error Las Vegas sign-locking (default), certified $\widetilde{O}(4^s)$ all-characteristics evaluation (`--all-chars`), and 4-tier sub-$2^{2s}$ doubling. Every returned `acb_t` ball is certified to Euclidean radius `< 2^{-B}` in exact `fmpz`/`fmpq` and outward-rounded Arb arithmetic (MIT licensed; see [LICENSE](LICENSE)).

## Build, Install & Test

Requires **FLINT 3.6.0+** (with merged Arb and `acb_theta.h`), MPFR, GMP, OpenMP, and C11. `FLINT_PREFIX` auto-detects `../../../.local/flint`, `pkg-config flint`, or `/usr/local`.

```bash
make FLINT_PREFIX=/path/to/flint all              # libthetasolver.{a,so.1.0.0}, theta_cli, example, tests, bench
make install PREFIX=/usr/local FLINT_PREFIX=...   # installs headers, libs, theta_cli, and thetasolver.pc
make dist                                         # builds dist/thetasolver-1.0.0.tar.gz + .sha256
cmake -B build-cmake -DFLINT_PREFIX=... && cmake --build build-cmake -j
```

```bash
# CLI & Python bindings (pure stdlib ctypes, zero extra Python packages)
./build/theta_cli --s 3 --B 128 --direct --check-flint
./build/theta_cli --s 5 --B 64 --all-chars --threads 8 --check-flint
./build/theta_cli --s 10 --B 64 --shared-arc --threads 8
./build/example_basic
python3 python/thetasolver.py

# Full verification (10 C/FLINT suites + Python FFI) & FLINT 3.6.0 benchmarks
make test
RUN_1M_BIT=1 make bench
```

## Layout

| Path | Role |
|---|---|
| `include/theta_solver.h` | Public C11 API (`theta_solve`, `theta_solve_all_chars`, stage APIs, `theta_ffi_eval_json`) |
| `src/stage0_lattice.c`, `src/mv13_voronoi.c` | Alg. A.1: exact LLL, quasi-periodicity, $W_{\mathrm{unit}}$ / $\widehat{L}_W$, exact Gram-matrix MV13 `ComputeVoronoi` + CVPP (with Schnorr–Euchner fallback) |
| `src/perturb.c`, `src/params.c` | ChaCha20 dyadic GOE/shift draws, Invariant (i) Cholesky check, Kannan bijection, Chebyshev nodes & product-tree barycentric weights |
| `src/doubling.c` | 4-tier doubling: per-coset Parallelogram-Gap $O(2^s)$ collapse, zero-exp `ldexp`, single-band & 3-band 2D-bucketed FWHT, sorted-$d_a$ tropical-slack sparse |
| `src/stage1_stream_pc.c` | Default 0%-error Stage 1: Single-Circle Finite-DFT streaming with per-coset constant-disk masking (`89×–139×` less RAM than Alg. A.2) |
| `src/stage1_circle.c`, `src/stage1_shared_arc.c` | Alg. A.2 Circle-FFT (`--circle-fft`, automatic fallback) and Alg. A.3 Shared-Arc $d=1$ (`--shared-arc`, `288×–711×` less RAM) |
| `src/stage2_interp.c`, `src/all_chars.c`, `src/solver.c` | Multi-core high-precision Stage 2 (`prec >= 4096`), Level-0 FWHT all-$4^s$ solver (`--all-chars`), Alg. A.4 Las Vegas & Thm. 4.3(2) direct driver |
| `src/flint_adapter.c`, `src/c_api.c`, `src/main.c` | FLINT MSB/LSB bridge + direct-sum oracle, header-free JSON FFI, `theta_cli` |
| `python/thetasolver.py`, `examples/example_basic.c` | Pure-stdlib Python `ctypes` wrapper and minimal C consumer |

## Verified Benchmarks (Linux x86\_64, FLINT 3.6.0, Peak RSS `171.2 MB`)

Every `PASS` entry is certified via rigorous `acb_overlaps` against FLINT 3.6.0 `acb_theta_all` (or exact 1D-product/multiplicity formulas at $10^{40}$ scale).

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
