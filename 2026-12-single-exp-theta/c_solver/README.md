# `libthetasolver` 1.0.0 (C11 / FLINT 3.6.0)

MIT-licensed C11 library for complex Riemann theta evaluation. The default driver tries Direct Stream-PC and can switch to the six-point auxiliary shift (`--aux-shift`, Algorithm A.2). Other modes include Chebyshev interpolation (`--chebyshev`) and all-characteristic evaluation (`--all-chars`). Returned balls have Euclidean radius $< 2^{-B}$ under the arithmetic contract below. See [LICENSE](LICENSE).

The implementation screens several auxiliary shifts, uses a larger initial radius cap and fixed 16- or 32-bit dyadic shifts, and bounds the retry count. It omits the per-coset Circle-FFT fallback of Algorithm A.2. Theorem 3.4's success probability and expected runtime depend on the sampling and fallback specified in the paper.

## Three-Tier Certification

1. **Tier 1 (Pure-Arb Bounds):** Stage 2 and all tail/Chebyshev/Blaschke–Harnack/disk bounds run in pure outward-rounded Arb arithmetic, with defensive SPD checks, exact Voronoi self-checks, and adversarial + ASan/UBSan tests (`test_cert_adversarial`). The optional Stage-1 `double`-ball fast path (`src/stage1_fast_ball.c`) operates under a documented IEEE-754/`libm` (`<= 1 ULP`) contract with automatic Arb fallback and a strict pure-Arb opt-out (`THETA_STAGE1_PURE_ARB=1`).
2. **Tier 2 (Independent Proof-Carrying Certificates):** `--emit-cert` exports a self-contained JSON witness (`libthetasolver-cert-v1`), re-checked from scratch by standalone pure-Python [`verify_cert.py`](verify_cert.py) (`Fraction` + outward-rounded directed-`Decimal` complex-ball Stage-1 & Stage-2 replay using exact `copy_negate`/`copy_abs` and outward `sqrt`/`exp` with explicit underflow/overflow handling, HNF + Fincke–Pohst VR completeness enforcement, independent unit-cap $W_{\mathrm{unit}}$ & Cauchy–Hermite node error certification, zero `libthetasolver`/FLINT/OpenMP dependency). Full Stage-2 replay requires $B \le 4096$. For larger certificates, `--stage01-only` verifies Stages 0 and 1 and output radii. It skips the Stage-2 enclosure replay.
3. **Tier 3A (Lean 4 Kronecker-SWAR Kernel Checker):** [`cert_to_lean.py`](cert_to_lean.py) compiles any exported $M = 1$ JSON certificate (`--direct` or `--aux-shift`; rejecting $M > 1$ multi-node certificates, forged `delta <= rho_samp` Parseval disk geometry, or omitted `aux_shift.base_voronoi` / `d0_red` / `dz_red` slots rather than dropping them) into zero-Mathlib [`ThetaSolver.CertKernel`](../lean/ThetaSolver/CertKernel.lean) 2D VR-block × coset-chunk shards linked by [`ThetaSolver.CertChecker`](../lean/ThetaSolver/CertChecker.lean) (`rfl`, `0 sorry`, `0 native_decide`, standard axioms only, certifying unimodularity, $LDL^\top$ SPD, pairwise Voronoi minimality/gaps including `aux_shift.base_voronoi` via `strictGap = false`, and Stage-1 `0 < rho <= rho_samp < delta < Re(t_cur)` disk-chain connectivity conditional on $\mathrm{VR}(Y) \subseteq \mathrm{vr}$ and per-disk complex-ball DFT bounds with numerical replay subject to the Tier 2 limit above; with 4-layer OOM defense + live `/proc` RSS watchdog — verified live through worst-case $s = 11$ [`8.38M` checks in `19.1 s`, `9.5 GiB` peak] and $s = 14$ [`536.8M` checks in `12.3 min`, `17.2 GiB` peak on `8` cores]).

### Which disk must be certified?

For sampling radius $R$ and step radius $\rho$, every sampled root at $j>0$ feeds a lower level at radius $R$. Both the direct and auxiliary paths certify those roots on the **full sampling disk**, including leading-term skips. Only level zero may use the smaller radius $\rho$. The common [Parseval bounds](src/stage1_parseval.h) use $\sqrt{N-1}$ times the RMS variation at full radius, or isolate the first Fourier coefficient and use $\sqrt{N-2}$ on the residual. See Theorem 3.2 and Appendix C.2.

The verifier applies this rule to existing `parseval_l2_7_10` traces. Regenerate a rejected trace with the revised solver. The [rank-one regression](tests/parseval_outer.json) has correct endpoint boxes and an invalid intermediate sign. Run `make test-cert` to check that the verifier rejects this disk and both unsafe skips, then accepts the same endpoint boxes along a chain of twelve smaller disks.

## Build, Install & Verify

Requires **FLINT 3.6.0+** (with merged Arb and `acb_theta.h`), MPFR, GMP, OpenMP, and C11. `FLINT_PREFIX` auto-detects `pkg-config flint` or `/usr/local` (or pass `FLINT_PREFIX=/path/to/flint`).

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
./build/theta_cli --s 2 --B 100000 --aux-shift --check-flint
./build/theta_cli --s 10 --B 64 --direct --stream-pc --threads 12
python3 python/thetasolver.py

# Full verification (12 C/FLINT suites + Python FFI + Tier-2 self-test) & FLINT ladder
make test
make ladder                                       # Smooth ladder through 1M decimal digits
LADDER_MAX=10Mdec FLINT_MAX_BITS=33219281 make ladder
make tie-ladder                                   # Exact ties through 10M bits
RUN_1M_BIT=1 make bench
make bench-matched                                # Matched b=0 vs FLINT acb_theta_sum & acb_theta_ql_exact (tilde + g)
```

## Source Layout

| Path | Role |
|---|---|
| `include/theta_solver.h` | Public C11 API (`theta_solve`, `theta_solve_aux_shift`, `theta_solve_all_chars`, stage APIs, `theta_solve_emit_cert_json`, `theta_ffi_eval_json`) |
| `src/aux_shift.c` | Alg. A.2 (`--aux-shift`, `THETA_MODE_AUX_SHIFT`): canonical $M = 1$ six-point auxiliary shift $z_t + W_{\mathrm{unit}}$ (zero Chebyshev, zero $\Omega$-perturbation), Single-Circle Streaming-PC with bottom-up `acb_sqr` tables & per-coset constant-disk masking, zero square roots at $z = 0$ ($N/g(2z_t)$), and $M = 1$ exponent-separated backward ladder |
| `src/stage0_lattice.c`, `src/mv13_voronoi.c` | Alg. A.1: exact LLL, quasi-periodicity, $W_{\mathrm{unit}}$ / $\widehat{L}_W$, exact Gram-matrix MV13 `ComputeVoronoi` + CVPP, Voronoi self-checker |
| `src/perturb.c`, `src/params.c` | ChaCha20 dyadic GOE/shift draws, Invariant (i) Cholesky check, pure-Arb shell/tail/Chebyshev bounds, product-tree barycentric weights |
| `src/doubling.c` | 4-tier doubling (Parallelogram-Gap $O(2^s)$, zero-exp `ldexp` w/ pair-parallel streaming, 2D-bucketed FWHT, tropical-slack sparse) & $O(2^s B)$ `arb_sqrt` stepper |
| `src/stage1_stream_pc.c` | Default 0%-error Stage 1: Parseval-$L^2$ ($\alpha = 7/10$ & $k=1$ $\alpha = 4/5$ + $X=0$ sharp majorant) Single-Circle Streaming Discrete Poisson–Cauchy with certified 64-bit-first escalation, exact endpoint certification, precomputed pure-Arb tail thresholds & leading terms, bottom-up `acb_sqr` workspace, certified $s \ge 6$ sub-$2^{2s}$ doubling, and constant-disk masking ($O(2^s J P_{\mathrm{pc}})$ live Stage-1 working buffers, zero polynomial Circle-FFT arrays) |
| `src/stage1_circle.c` | Companion Circle-FFT (`--circle-fft`, automatic fallback) |
| `src/stage2_interp.c`, `src/all_chars.c`, `src/solver.c` | Multi-core Stage 2 (`128`-bit scalar bounds/lock checks, cached $k=0$ finalization, atomic SHA-256 `THETA_CKPT_V2` `--checkpoint-dir` disk checkpoint/resume with full-state fingerprinting and staging-buffer rollback, lossless `--dump-balls`/`--verify-flint-balls`, glibc arena trimming), Level-0 FWHT `--all-chars`, Chebyshev and Direct drivers |
| `src/flint_adapter.c`, `src/cert.c`, `src/c_api.c`, `src/main.c` | FLINT bridge + direct-sum oracle, Tier-2 JSON cert emitter (`--emit-cert`), JSON FFI, `theta_cli` |
| `verify_cert.py`, `cert_to_lean.py`, `bench/reproduce_ladder.py` | Standalone Python verifier, Tier-3A Lean 4 exporter, FLINT-verified ladder driver |
| `python/thetasolver.py`, `examples/example_basic.c` | Pure-stdlib Python `ctypes` wrapper and minimal C consumer |

## Benchmarks (Linux x86_64, FLINT 3.6.0)

Table 3 and Figure 2 use the full-radius Stage-1 build on a 12-core Zen 5 host. The all-characteristic path uses unshrunk $L^1$ bounds. The matched $b=0$ driver compares both modified and normalized outputs with FLINT at the same thread ceiling. It checks overlap and the requested radius on all four arrays. Its initial working precisions are `B + ceil(pi d_max / ln 2) + 12 s + 56` for QL and `B + ceil(pi d_max / ln 2) + 24` for direct summation. The matched rows needed zero retries. The precision ladders use a separate FLINT comparison described below.

**Inputs.** In the [smooth CLI family](src/main.c), indices start at zero. Set $Y_{ii}=(10+3i)/8$, $X_{ii}=(-1)^{i+1}/7$. For $i<j$, set $X_{ij}=1/(5+j-i)$ and $Y_{ij}=c_{ij}/(5+2(j-i)+i)$, where $c_{i,i+1}=1$ and otherwise $c_{ij}=(-1)^{i+j}$. Reflect the upper triangle. The default shift is zero. For `--shifted`, use $u_i=(i-1)/7$, $w_i=(2i-1)/9$.

The [dense dyadic generator](bench/bench_matched_b0.c) seeds the library RNG with `0x20261227 ^ (s * 0x9E3779B97F4A7C15)` in 64-bit arithmetic. It sets $Y_{ii}=(24+2i)/16$. Each row draws the diagonal $X$ numerator first, then the $Y$ and $X$ numerators for increasing $j>i$. Reduce each 32-bit draw modulo 15 and subtract 7 for $X$ (denominator 16). For $Y_{ij}$ use the draw modulo 3 plus 1 for adjacent indices or modulo 7 minus 3 otherwise, with denominator $16 \cdot 2^{\min(j-i,4)}$. Reflect the upper triangle.

For the dyadic row, run the following command three times. The [15 paired measurements](bench/dyadic_64.csv) include FLINT's successful and total times (`r = 0`). Each rank uses median times and the median of the three paired FLINT QL / solver ratios. Values below one favor FLINT (FLINT is faster at $s = 3..6$ and roughly tied at $s = 7$, while tiny/exact Voronoi gaps at $s \ge 8$ make the dense dyadic family much slower than FLINT). Each comparison checks overlap and the requested radius on both output arrays.

```bash
./build/bench_matched_b0 --threads 12 --s-min 3 --s-max 7 --B 64 --dyadic --no-sum
```

| Benchmark | Parameters | FLINT 3.6.0 | `libthetasolver` LV | Speedup & Verification |
|---|---|---:|---:|---|
| **Matched $b=0$ vs `acb_theta_sum` (1t)** | $s = 3..7, B = 64$, CLI $\mathcal{F}_s$ | `1.13..4,288.5 ms` | **`2.20..41.18 ms`** (PC) | **`0.51×`** ($s=3$), **`2.57×`** ($s=4$), **`9.75×`** ($s=5$), **`40.8×`** ($s=6$), **`104.1×`** ($s=7$) [`5/5` PASS] |
| **Matched $b=0$ vs `acb_theta_ql_exact` (strict 1t)** | $s = 3..11, B = 64$, CLI $\mathcal{F}_s$ | `0.83 ms..42.43 s` | **`2.29 ms..11.70 s`** (PC) | **`2.85×`** ($s=7$), **`2.94×`** ($s=9$), **`2.89×`** ($s=10$), **`3.63×`** ($s=11$) [`9/9` PASS] |
| | $s = 3..11, B = 2{,}048$, CLI $\mathcal{F}_s$ | `2.14 ms..52.34 s` | **`3.44 ms..27.72 s`** (PC) | **`1.07×`** ($s=5$), **`1.50×`** ($s=7$), **`1.50×`** ($s=9$), **`1.65×`** ($s=10$), **`1.89×`** ($s=11$) [`9/9` PASS] |
| **Matched $b=0$ vs `acb_theta_ql_exact` (12t, CLI)** | $s = 2..11, B = 64$ | `0.32 ms..42.11 s` | **`2.87 ms..3.21 s`** (PC) | **`3.97×`** ($s=7$), **`6.83×`** ($s=9$), **`8.33×`** ($s=10$), **`13.14×`** ($s=11$) [`10/10` PASS] |
| | $s = 2..11, B = 2{,}048$ | `0.77 ms..52.37 s` | **`3.55 ms..4.77 s`** (PC) | **`1.36×`** ($s=5$), **`1.84×`** ($s=7$), **`6.80×`** ($s=9$), **`7.90×`** ($s=10$), **`10.98×`** ($s=11$) [`10/10` PASS] |
| **Matched $b=0$ vs `acb_theta_ql_exact` (12t, Dyadic)** | $s = 3..7, B = 64$ | `0.84..240.08 ms` | `1.84..225.49 ms` | `0.46×, 0.33×, 0.72×, 0.76×, 1.07×` (15/15 PASS) |
| **High-genus Stream-PC LV (12t, smooth)** | $s = 12, 13$, $B = 64 / 2{,}048$, $\mathcal{F}_s$ | off-scale | **`15.00 / 20.60 s`; `55.26 / 80.31 s`** | **`4,096 / 8,192` cosets, `154 / 292 MB` peak RSS, `rad = 2^-94 / 2^-2078`** |
| **Frontier Stream-PC LV (12t, smooth)** | $s = 14, B = 64$, $\mathcal{F}_{14}$ | off-scale | **`201.8 s` (`3.36 min`)** | **`16,384` cosets, `751 MB` peak RSS, `rad = 2^-94`** |
| **All $4^s$ chars (`--all-chars`, 8t/12t vs 1t `all`)** | $s = 5..7$ ($\mathcal{F}_s$, `1k..16k` chars) | `0.38 / 6.25 / 155 s` | **`0.18 / 1.19 / 8.73 s`** | **`2.09× / 5.33× / 17.9×`** (`acb_overlaps`; shifted $F_5$: `1.43×`, `0.62×–1.10×` vs 12t `sum`, `11/11` PASS, 0 ASan/UBSan leaks) |
| | $s = 8..9$ ($\mathcal{F}_s$, `65k..262k` chars) | off-scale | **`1.87 / 26.13 m`** | **`89.7 / 303.3 MB` RSS, `rad = 2^-94`** |
| **Alg. A.2 (`--aux-shift`, $M=1$)** | Smooth $F_5..F_7$; $\Omega_2$ (`64b/10kb`); $I_2$ (`100k..10M` b) | `acb_overlaps` | **`17.9 / 57.0 / 1,316 ms`; `5.2 / 29.3 ms` ($\Omega_2$); `0.18..31.60 s` ($I_2$)** | **`M = 1` zero-Chebyshev (`s1 = 4.3–5.2 ms` on $I_2$ through `10M` bits)**, 17 auxiliary cases passed, including product and limiting-value checks |
| **Lean 4 Kernel SWAR (`cert_to_lean.py`)** | Worst-case $\mathcal{F}_{11}$ & $\mathcal{F}_{14}$ (`rfl`, 8 cores) | Pure Lean 4.36.0 | **`19.1 s` ($s=11$) / `12.3 m` ($s=14$)** | **`8.38M` / `536.8M` Voronoi checks (`9.5 / 17.2 GiB` peak, `0 sorry`, `0 native_decide`, std axioms + 1-ULP tamper reject)** |
| **Test suites (`make test`)** | 12 C suites + Python FFI + JSON verification | `acb_overlaps` + `verify_cert.py` | See test output | Includes 17 auxiliary cases, 9 adversarial checks, and checkpoint truncation tests. The JSON verifier checks 8 full replays, 29 tamper cases and 3 outer-disk rejection cases. Run `cert_to_lean.py --verify` separately for the Lean checker. |

### Precision ladders in Figure 2(b)

Both ladders use eight solver threads by default. The FLINT adapter computes all $4^s$ characteristics with `acb_theta_all` on one thread and checks the $2^s$ modified outputs for overlap. For unshifted inputs, the caller requests $B+64$ bits and [the adapter](src/flint_adapter.c) adds 32. Shifted calls also compensate for the Gaussian rescaling. The differing workloads demonstrate scaling and numerical consistency. The elapsed-time ratios are unsuitable as matched speedups.

**Exact ties.** Run `make tie-ladder` to reproduce the four points with $s=2$, $X=0$, $Y=I_2$, $z=0$, seed `2026263` and $M=1$. The [test driver](tests/test_aux_shift.c) checks both solver radii and FLINT overlap at every rung. It prints solver, Stage-1 and Stage-2 times. The default `make test` retains the shorter sequence through 100,000 bits.

| Bits | 100,000 | 1,000,000 | 3,321,929 | 10,000,000 |
|---|---:|---:|---:|---:|
| Solver time (s) | 0.178 | 2.44 | 9.71 | 31.60 |

**Smooth inputs.** Run `make ladder` for levels 0a through 1-sh. Run `LADDER_MAX=10Mdec FLINT_MAX_BITS=33219281 make ladder` for the whole table, including FLINT verification. Both 100,000-bit rows additionally check JSON certificates with `--stage01-only`.

| Level | Dec digits | Bits ($B$) | $J_{\mathrm{hi}}$ | `theta_cli` (8t) | FLINT 3.6.0 (1t) | Peak RSS (combined or solver / FLINT) | Certified `max_rad(tilde)` | Verification |
|---:|---:|---:|---:|---:|---:|---:|---|---|
| `0a` | `0.03M` | `100,000` | `21` | `86.0 ms` | `294 ms` | `25.9 MiB` | $2^{-100030.0}$ | **`FLINT acb_overlaps` + Stages 0–1 and radii** |
| `0a-sh` | `0.03M` ($z \ne 0$) | `100,000` | `21` | `168.0 ms` | `507 ms` | `26.8 MiB` | $2^{-100031.0}$ | **`FLINT acb_overlaps` + Stages 0–1 and radii** |
| `0b` | `0.30M` | `1,000,000` | `24` | `1.15 s` | `4.17 s` | `125.0 MiB` | $2^{-1000030.0}$ | **`FLINT acb_overlaps`** |
| `1` | **`1.00M`** | `3,321,929` | `26` | `4.59 s` | `15.44 s` | `383.6 MiB` | $2^{-3321959.0}$ | **`FLINT acb_overlaps`** |
| `1-sh` | **`1.00M`** ($z \ne 0$) | `3,321,929` | `26` | `8.59 s` | `26.16 s` | `421.3 MiB` | $2^{-3321960.0}$ | **`FLINT acb_overlaps`** |
| `2` | **`3.01M`** | `10,000,000` | `28` | `13.71 s` | `52.55 s` | `910.9 MiB` | $2^{-10000030.0}$ | **`FLINT acb_overlaps`** |
| `3` | **`10.00M`** | `33,219,281` | `30` | **`60.16 s`** | **`211.15 s`** | **`1.70 GiB`** / `1.97 GiB` | $2^{-33219311.0}$ | **`FLINT acb_overlaps` (`-14%` RSS, sep. proc)** |

*Levels 0a through 2 run `--check-flint` in the solver process. The single peak includes FLINT. Level 3 uses separate `--dump-balls` and `--verify-flint-balls` processes, so the two peaks are reported separately. The [driver](bench/reproduce_ladder.py) measures Linux peak RSS in binary units.*

## Engine Selection & Genus Sizing

| Stage-1 Engine | Error Guarantee | JSON / Lean Cert | Total Stage-1 RAM | Best Regime |
|---|---|---|---|---|
| **`--stream-pc`** (default) | **Zero-error Las Vegas** (closed-disk Parseval-$L^2$ finite-DFT Poisson–Cauchy) | **Yes** | $O(2^s J P_{\mathrm{pc}})$ streaming accumulators (zero polynomial buffers) | Smooth inputs and proof-carrying certificates |
| **`--aux-shift`** | **Zero-error Las Vegas** ($M = 1$ six-point auxiliary shift) | **Yes** | $O(2^s J P_{\mathrm{pc}})$ | Exact-tie and multi-megabit inputs |
| **`--circle-fft`** | **Zero-error Las Vegas** (automatic fallback) | Stage 0 / Stage 2 | $O(2^s N_{\mathrm{fft}})$ polynomial circle arrays + hint tables | Automatic fallback when a circle step needs polynomial Blaschke–Harnack |

**Historical Genus Scaling (matched $b=0$ smooth $\mathcal{F}_s$, 12 physical cores, Parseval-$L^2$ `Stream-PC LV` with AVX-512 Stage 1 + exact Arb fallback):**
- **Measured:** FLINT 3.6.0 `acb_theta_ql_exact` (12t ceiling) takes `41.83 s ok / 124.67 s tot` at $s = 11, 64\text{b}$ and `64.59 s ok / 115.53 s tot` at $s = 11, 2{,}048\text{b}$; the earlier `Stream-PC LV` beat FLINT `ql` by `15.18× ok / 45.25× tot` at $s = 11$ (`2.76 s`, 64b) and `15.37× ok / 27.50× tot` at $s = 11$ (`4.20 s`, 2,048b), and reaches **$s = 12$ (`4,096` cosets) in `12.97 s` / `18.21 s`** (`164 MB` RSS), **$s = 13$ (`8,192` cosets) in `44.78 s` / `71.81 s`** (`313 MB` RSS), and **$s = 14$ (`16,384` cosets) in `168.5 s`** (`735 MB` RSS). General *tied* inputs use `--aux-shift` ($M = 1$) or Chebyshev node parallelism.
