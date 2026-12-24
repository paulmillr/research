# `libthetasolver` 1.0.0 (C11 / FLINT 3.6.0)

MIT-licensed C11 / FLINT 3.6.0 single-exponential complex Riemann theta library implementing Algorithms A.1–A.4, Single-Circle Streaming Discrete Poisson–Cauchy zero-error Las Vegas sign-locking (default), certified $\widetilde{O}(4^s)$ all-characteristics evaluation (`--all-chars`), and 4-tier sub-$2^{2s}$ doubling. Every returned `acb_t` ball is certified to Euclidean radius `< 2^{-B}` in exact `fmpz`/`fmpq` and outward-rounded Arb arithmetic (see [LICENSE](LICENSE)).

## Three-Tier Certification

1. **Tier 1 (Pure-Arb Bounds):** Eliminates IEEE-754 `double` and fixed-shell heuristics via adaptive monotone-ratio geometric tails, pure-Arb Chebyshev/Blaschke–Harnack/disk checks, defensive SPD checks, exact Voronoi self-checks, and adversarial + ASan/UBSan tests (`test_cert_adversarial`).
2. **Tier 2 (Independent Proof-Carrying Certificates):** `--emit-cert` exports a self-contained JSON witness (`libthetasolver-cert-v1`), re-checked from scratch by standalone pure-Python [`verify_cert.py`](verify_cert.py) (`Fraction` + `Decimal`, zero `libthetasolver`/FLINT/OpenMP dependency).
3. **Tier 3A (Lean 4 Kernel Checker):** [`cert_to_lean.py`](cert_to_lean.py) compiles any exported JSON certificate into a Lean 4 proof checked by [`ThetaSolver.CertChecker`](../lean/ThetaSolver/CertChecker.lean) (`0 sorry`, `0 native_decide`, standard axioms only).

## Build, Install & Verify

Requires **FLINT 3.6.0+** (with merged Arb and `acb_theta.h`), MPFR, GMP, OpenMP, and C11. `FLINT_PREFIX` auto-detects `../../../.local/flint`, `pkg-config flint`, or `/usr/local`.

```bash
# Build & install
make FLINT_PREFIX=/path/to/flint all
make install PREFIX=/usr/local FLINT_PREFIX=/path/to/flint
make dist                                         # dist/thetasolver-1.0.0.tar.gz + .sha256
cmake -B build-cmake -DFLINT_PREFIX=... && cmake --build build-cmake -j

# CLI, Tier-2 / Tier-3A certificates & Python bindings (pure stdlib ctypes)
./build/theta_cli --s 3 --B 128 --direct --check-flint --emit-cert /tmp/f3.cert.json
python3 verify_cert.py /tmp/f3.cert.json
python3 cert_to_lean.py /tmp/f3.cert.json --verify
./build/theta_cli --s 5 --B 64 --all-chars --threads 8 --check-flint
./build/theta_cli --s 10 --B 64 --shared-arc --threads 8
python3 python/thetasolver.py

# Full verification (11 C/FLINT suites + Python FFI + Tier-2 self-test) & FLINT ladder
make test
make ladder                                       # 100k, 100k-sh, 1M, 1M-dec, 1M-dec-sh w/ FLINT + Tier-2 certs
LADDER_MAX=35M FLINT_MAX_BITS=116267484 make ladder
RUN_1M_BIT=1 make bench
```

## Source Layout

| Path | Role |
|---|---|
| `include/theta_solver.h` | Public C11 API (`theta_solve`, `theta_solve_all_chars`, stage APIs, `theta_solve_emit_cert_json`, `theta_ffi_eval_json`) |
| `src/stage0_lattice.c`, `src/mv13_voronoi.c` | Alg. A.1: exact LLL, quasi-periodicity, $W_{\mathrm{unit}}$ / $\widehat{L}_W$, exact Gram-matrix MV13 `ComputeVoronoi` + CVPP, Voronoi self-checker |
| `src/perturb.c`, `src/params.c` | ChaCha20 dyadic GOE/shift draws, Invariant (i) Cholesky check, pure-Arb shell/tail/Chebyshev bounds, product-tree barycentric weights |
| `src/doubling.c` | 4-tier doubling (Parallelogram-Gap $O(2^s)$, zero-exp `ldexp` w/ pair-parallel streaming, 2D-bucketed FWHT, tropical-slack sparse) & $O(2^s B)$ `arb_sqrt` stepper |
| `src/stage1_stream_pc.c` | Default 0%-error Stage 1: Single-Circle Streaming Discrete Poisson–Cauchy with precomputed pure-Arb tail thresholds & leading terms, single-limb 64-bit Arb first pass, bottom-up `acb_sqr` workspace, certified $s \ge 6$ sub-$2^{2s}$ doubling (low-scale FWHT, parallelogram-gap $O(1)$ collapse, Cauchy–Schwarz tropical-slack sparse), and constant-disk masking (`101×–159×` less RAM than Alg. A.2) |
| `src/stage1_circle.c`, `src/stage1_shared_arc.c` | Alg. A.2 Circle-FFT (`--circle-fft`, automatic fallback) and Alg. A.3 Shared-Arc $d = 1$ (`--shared-arc`, `288×–711×` less RAM) |
| `src/stage2_interp.c`, `src/all_chars.c`, `src/solver.c` | Multi-core Stage 2 (`128`-bit scalar bounds/lock checks, cached $k=0$ finalization), Level-0 FWHT `--all-chars`, Alg. A.4 & Direct driver |
| `src/flint_adapter.c`, `src/cert.c`, `src/c_api.c`, `src/main.c` | FLINT bridge + direct-sum oracle, Tier-2 JSON cert emitter (`--emit-cert`), JSON FFI, `theta_cli` |
| `verify_cert.py`, `cert_to_lean.py`, `bench/reproduce_ladder.py` | Standalone zero-TCB Python verifier, Tier-3A Lean 4 exporter, FLINT-verified ladder driver |
| `python/thetasolver.py`, `examples/example_basic.c` | Pure-stdlib Python `ctypes` wrapper and minimal C consumer |

## Verified Benchmarks (Linux x86\_64, FLINT 3.6.0)

Every `PASS` / `ALL_PASS` entry is certified via rigorous `acb_overlaps` against FLINT 3.6.0 `acb_theta_all` on a 24-core, 62 GiB Linux x86\_64 host.

| Benchmark | Parameters | FLINT 3.6.0 (1t) | `libthetasolver` | Speedup / Verification |
|---|---|---:|---:|---|
| **Genus crossover (default 0%-err LV)** | $s = 5, B = 64$, $\mathcal{F}_5$ | `374.1 ms` | **`102.2 ms`** | **`3.66×`** (`acb_overlaps` PASS) |
| | $s = 6, B = 64$, $\mathcal{F}_6$ | `6,291.2 ms` | **`466.6 ms`** | **`13.48×`** (`acb_overlaps` PASS) |
| | $s = 7, B = 64$, $\mathcal{F}_7$ | `155,441.1 ms` | **`1,649.2 ms`** | **`94.25×`** (`acb_overlaps` PASS) |
| **Shared-Arc $d = 1$ (`--shared-arc`)** | $s = 7 \to 10, B = 64$ | `155.4 s` ($s = 7$) | **`7.25 → 45.89 s`** | **`21.4×`** at $s = 7$; $s = 10$ uses `288 KB` S1 RAM |
| **All $4^s$ chars (`--all-chars`)** | $s = 2 \dots 6$ ($\mathcal{F}_2\text{–}\mathcal{F}_6$, $I_2$) | `acb_theta_all` | **8/8 PASS** | 100% 1-to-1 parity ($4^6 = 4{,}096$ chars, `S2: 8.6 ms`) |
| **Extreme skewness invariance** | $s = 3, K_Y = 10^4 \to 10^{40}$ | — | **`297 → 459 ms`** | Constant `M=40, J_hi=27, rad=7.05e-22` (PASS) |
| **Test suites (`make test`)** | 11 C suites + FFI + Tier 1–3A | `acb_overlaps` + `verify_cert.py` | **100% PASS** | `test_table2` 11/11, `test_differential` 16/16, `test_mv13` 13/13, `test_cert_adversarial` 7/7 (ASan/UBSan), `verify_cert.py` 4/4 E2E + 6/6 tamper |

### High-Precision Ladder ($s = 3$, $\mathcal{F}_3$, `--stream-pc --threads 8`)

Reproduced via `make ladder` (default through `1M` dec) or `LADDER_MAX=35M FLINT_MAX_BITS=116267484 make ladder`.

| Rung | Dec digits | Bits ($B$) | $J_{\mathrm{hi}}$ | `theta_cli` (8t) | FLINT 3.6.0 (1t) | Peak RSS (solver / w/ FLINT) | Certified `max_rad(tilde)` | Verification |
|---:|---:|---:|---:|---:|---:|---:|---|---|
| `0a` | `0.03M` | `100,000` | `21` | `127 ms` | `290 ms` | `20.6 MB` / `28.0 MB` | $2^{-100030.0}$ | **`FLINT ALL_PASS` (`2.28×`) + Tier-2 Cert** |
| `0a-sh` | `0.03M` ($z \ne 0$) | `100,000` | `21` | `263 ms` | `536 ms` | `28.7 MB` | $2^{-100031.0}$ | **`FLINT ALL_PASS` + Tier-2 Cert** |
| `0b` | `0.30M` | `1,000,000` | `24` | `1.18 s` | `4.18 s` | `94.7 MB` / `152.9 MB` | $2^{-1000030.0}$ | **`FLINT ALL_PASS` (`3.54×`)** |
| `1` | **`1.00M`** | `3,321,929` | `26` | `4.64 s` | `15.45 s` | `298.8 MB` / `494.3 MB` | $2^{-3321959.0}$ | **`FLINT ALL_PASS` (`3.33×`)** |
| `1-sh` | **`1.00M`** ($z \ne 0$) | `3,321,929` | `26` | `9.05 s` | `27.01 s` | `549.2 MB` | $2^{-3321960.0}$ | **`FLINT ALL_PASS` (`2.99×`)** |
| `5` | **`35.00M`** | `116,267,484` | `31` | **`321.9 s` (`5.36 m`)** | **`886.3 s` (`14.77 m`)** | **`5.74 GB`** / `10.12 GB` | $2^{-116267514.0}$ | **`FLINT ALL_PASS` (`2.75×`)** |

- **Additional pure-Arb rungs:** Intermediate rungs `2` (`10M` bits: `13.8 s`, `636 MB`), `3` (`10M` dec: `60.0 s`, `1.95 GB`), and `4` (`30M` dec: `274.4 s`, `5.20 GB`) are selectable via `LADDER_MAX`; a checkpointed prototype of the same Stage-2 architecture reached `100M` dec (`20.3 min`) and `300M` dec (`~73 min`, `34.2 GB` peak / `21.6 GB` steady RSS, scaling $\sim B^{1.186}$).
- **Concurrency & Stage-2 optimizations:** At $B = 10^7$ bits, `--threads` scaling is `4t: 23.2 s / 381 MB`, **`8t: 13.8 s / 636 MB`**, `12t: 13.7 s / 2.46 GB`, `24t: 14.9 s / 7.02 GB`—capping at `--threads 8` avoids redundant FLINT FFT scratch and glibc thread arenas (`11×` lower RSS at peak speed). Stage 2 combines `128`-bit outward-rounded scalar bounds/sign-lock checks, an $O(2^s B)$ top-down `arb_sqrt` stepper, and pair-parallel zero-buffer doubling.
