# `theta_solver` (Pure-Python Verification Prototype)

Pure Python standard-library verification prototype accompanying [`../main.txt`](../main.txt) and driven by [`../reproduce.py`](../reproduce.py) (zero third-party dependencies; `pypy3` recommended).

## Scope

`theta_solver/` executes small-$s$ end-to-end witnesses ($s = 2 \dots 6$), exact `Fraction` / high-precision `Decimal` regressions, closed-form cost-formula scaling checks ($s \le 210$), and live Las Vegas / deterministic 1D-grid loops. For certified arbitrary-precision ball arithmetic, exact MV13 `ComputeVoronoi`, high-genus $s \le 10$, and multi-megabit precision up to 100M decimal digits, see the companion C11 / FLINT 3.6.0 library in [`../c_solver/`](../c_solver/README.md).

## Run

```bash
# Fast smoke test & PDF parity check (~65s on pypy3):
pypy3 ../reproduce.py --witness

# Full prototype, regression, and PDF parity suite (~3 min on pypy3):
pypy3 ../reproduce.py
```

## Layout

| File(s) | Role |
|---|---|
| `core.py`, `_math.py` | Base real/complex theta doubling, Siegel/LLL helpers, exact rational/Decimal primitives |
| `wunit.py`, `shifted.py` | $W_{\mathrm{unit}}$ metric, shifted $O(2^s)$-space solver, precision decoupling, Shared-Arc witnesses |
| `fwht.py`, `derand.py`, `hardness.py` | Low-scale exact FWHT, Kronecker/Adleman/1D-grid derandomization, symplectic & `#Max-Cut` witnesses |
| `cartan_costs.py`, `multidim_costs.py` | Closed-form $Q_{\mathrm{pt}}$, $Q_{\mathrm{circ}}$, Path-Laplacian, $E_8$/Leech, and RAM-compression evaluations |
| `live_loops.py`, `proof_checks.py`, `regressions.py`, `formula_regressions.py` | Live Algorithm A.4 / Thm. 6.2(2) loops, Appendix C–E identity checks, exact & boundary regressions |
| `upgrades.py`, `extensions.py`, `hardening.py`, `verify_*.py` | High-level verification entry points invoked by `../reproduce.py` |
