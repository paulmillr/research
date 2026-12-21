"""Backward-compatible re-export facade for Sec. 3-5 solver and hardness extensions.

Implementation is split by concern across:
  - `shifted.py`: Decimal complex helpers, shifted O~(2^s)-space solver, and Shared-Arc sign-locking
  - `multidim_costs.py`: Unified Y/W_unit Q_pt, Signed Path-Laplacian, and even-unimodular B_0 costs
  - `fwht.py`: Exact low-scale homotopy-step Walsh-Hadamard (FWHT) convolution and cost model
  - `verify_extensions.py`: Deterministic live verification suite for Sec. 3-5 extensions
"""
from .shifted import (  # noqa: F401
    MU_SQ,
    _PI_CACHE,
    _barycentric_weights_at_zero_dec,
    _build_W_unit_dec,
    _cached_pi_decimal,
    _check_spd_float,
    _compute_vr_dec,
    _compute_vr_small,
    _dec_cabs,
    _dec_cadd,
    _dec_cexp,
    _dec_cmul,
    _dec_cos_sin,
    _dec_csqrt_locked,
    _dec_mod2_pi_float,
    _inv_unimodular_int,
    _jacobi_sym_eigh,
    _mat_inv_dec,
    _mat_inv_f,
    _mat_inv_frac,
    _quad_dec,
    _quad_f,
    brute_normalized_shifted_dec,
    find_shifted_coset_mins_dec,
    shared_arc_scalar_sign_lock,
    solve_shifted_zero_oracle,
    stage1_shifted_circle_fft,
)
from .multidim_costs import (  # noqa: F401
    _B0_W0_CACHE,
    _B0_Y_CACHE,
    _B0_Z_CACHE,
    _QPT_W_CACHE,
    _QPT_Y_CACHE,
    _SHELL_CACHE,
    _cached_shell_log2_E,
    _eval_hyperbolic_polya_qpt,
    _find_B0_y,
    exact_qpt_signed_path_laplacian,
    exact_qpt_wunit_metric,
    exact_qpt_y_metric,
    exact_qpt_zero_coset_integer_B,
    exact_tight_zero_coset_Qpt,
    find_B0_wunit_0table,
    find_B0_zero_coset_perturbed,
    unified_inner_bits,
)
from .fwht import (  # noqa: F401
    fwht_inner_bits,
    xor_conv_fwht_dec,
)
from .verify_extensions import (  # noqa: F401
    _verify_extensions_impl,
    verify_extensions,
)
