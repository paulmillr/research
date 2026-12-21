"""Backward-compatible facade for hardening proof checks, regressions, and live witnesses.

Implementation is split by concern across:
  - `proof_checks.py`: Appendix mathematical identities, constants, and 50-digit outward-rounding checks
  - `regressions.py`: Exact-rational/Decimal, cold-path Las Vegas, and extreme-pivot code regressions
  - `formula_regressions.py`: HS Schur, H_a^{cent}, h_sh, Kronecker DAG, mod-2 X', and F_s^{rel} stress tests
  - `live_loops.py`: Live Algorithm A.4 Las Vegas loop & Theorem 6.2(2) deterministic 1D-grid witnesses
"""
import math
import random

from .proof_checks import (  # noqa: F401
    _spec_norm_sym,
    verify_appendix_core_identities,
    verify_appendix_tail_and_rounding_checks,
)
from .regressions import (  # noqa: F401
    verify_code_regressions_early,
    verify_code_regressions_late,
)
from .formula_regressions import verify_formula_stress_regressions  # noqa: F401
from .live_loops import (  # noqa: F401
    verify_live_det_1d_grid_continuation,
    verify_live_las_vegas_loop,
)


def verify_appendix_proof_identities():
    """Verify every key displayed identity & numerical constant across Appendices C, D, and E."""
    rng = random.Random(20261220)
    mu_sq = math.sqrt(3.0) / 2.0
    out = {}
    out.update(verify_appendix_core_identities(rng, mu_sq))
    out.update(verify_code_regressions_early(rng, mu_sq))
    out.update(verify_formula_stress_regressions(rng, mu_sq))
    out.update(verify_code_regressions_late(rng, mu_sq))
    out.update(verify_appendix_tail_and_rounding_checks(rng, mu_sq))
    return out


def verify_hardening(fast_witness: bool = False):
    """Run all automated proof-equation checks and live algorithm hardening witnesses."""
    ids = verify_appendix_proof_identities()
    lv = verify_live_las_vegas_loop()
    det = verify_live_det_1d_grid_continuation()
    return dict(identities=ids, las_vegas=lv, det_grid=det)


__all__ = [
    "verify_appendix_proof_identities",
    "verify_live_las_vegas_loop",
    "verify_live_det_1d_grid_continuation",
    "verify_hardening",
]
