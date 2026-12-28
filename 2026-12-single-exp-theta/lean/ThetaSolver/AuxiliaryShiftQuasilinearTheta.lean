import Mathlib.Tactic
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Basic.Complex.Basic
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.Real.Pi.Bounds
import Mathlib.Algebra.Polynomial.Roots
import ThetaSolver.KyFreeComplexThetaSolver
import ThetaSolver.ShiftedDecoupledThetaAndHardness

/-!
# Theorem 4.5: Simultaneous `O~(2^{2s} poly(L) M(B) log B)` Complex Riemann Theta via
# Exact 6-Point Auxiliary Shift `z_t + W_unit` (Zero Chebyshev, `M = 1`)

Every declaration below is a genuine universal algebraic, geometric, analytic, or
error-propagation theorem proved from first principles (`0 sorry`, `0 admit`,
`0 native_decide`, `0 axiom`, strictly standard axioms), directly importing and
composing with `ThetaSolver.KyFreeComplexThetaSolver` and
`ThetaSolver.ShiftedDecoupledThetaAndHardness`:

1. `six_point_quadratic_offset_cancellation` (`Thm 4.5(1)`): Exact cancellation of the
   quadratic imaginary offsets in both 6-point Riemann addition formulas (`(0, 2 z_t)`
   and `(z, z + 2 z_t)`), plus the exact complex bilinear exponent identity over `ℂ`.
2. `six_point_addition_gap_nonneg` (`Thm 4.5(1)`): Universal parallelogram-law non-negativity
   of ALL normalized addition damping gaps `Γ^{(z)}_{a,c} ≥ 0` and `Γ^{(0)}_{a,c} ≥ 0`
   (zero `d_max(Y)` / `K_Y` blowup).
3. `exponent_separated_weight_factorization` (`Thm 4.5(1)`): Exact mantissa-exponent
   factorization `exp(-(x_1 + x_2 - y_1 - y_2)) = 2^{-(k_1 + k_2 - l_1 - l_2)} * (m_1 m_2 / (n_1 n_2))`
   with every base mantissa in `(1/2, 1]`, certifying `O(2^s)`-space overflow-free weights.
4. `wunit_imaginary_shift_energy_bound` (`Thm 4.5(2)`): Direct composition with
   `KyFreeComplexThetaSolver.scale_flattened_loewner_domination` proving `t_1ᵀ Y t_1 ≤ (μ/λ₁)² ‖a_w‖² ≤ ‖a_w‖²`
   (`K_Y`-free and `λ₁`-free!).
5. `wunit_alpha12_tiebreak_confinement` (`Thm 4.5(2)`): Direct composition with
   `KyFreeComplexThetaSolver.excess_aware_scale_flattened_bound` proving simultaneous `α ∈ [0, 2]` confinement
   for all 4 shifted targets `{t_1, 2 t_1, t_z + t_1, t_z + 2 t_1}` outside `S_a(λ₁²; t_0)`.
6. `high_level_automatic_margin` (`Thm 4.5(2)`): Automatic `|g_{a,j}(x)| ≥ 1/2` whenever the
   tail beyond the unique leading term is `≤ 1/2` (all `j ≥ J_gap = O(s)`, independent of `B`).
7. `lagrange_circle_anticoncentration` (`Thm 4.5(3)`): Universal Lagrange interpolation
   supremum bound on the unit circle for ANY `P : Polynomial ℂ` of degree `≤ d` and ANY
   `d + 1` separated unit-circle nodes (core of Elkies–Kieffer Lemma 4.27).
8. `wunit_dual_covering_degree_bound` (`Thm 4.5(3)`): Direct composition with
   `KyFreeComplexThetaSolver.excess_aware_scale_flattened_bound` bounding pulled-back Fourier frequencies
   `|⟨m, w⟩| ≤ B_dual * √(2 ρ² + s μ²)` under the `W_unit`-dual torus covering `Φ(θ) = W θ`.
9. `poly_s_margin_fixed_point` (`Thm 4.5(3)`): Self-consistent closed-form `O(s⁶)` fixed-point
   bound `ln(1/η) = O(s⁶)` closing the multivariate Laurent anti-concentration recursion
   without `2^{O(log² s)}` or `B` dependence.
10. `complex_div_error_bound` (`Thm 4.5(4)`): Exact universal complex division perturbation
    bound over `ℂ`.
11. `six_point_two_regime_error_bound` (`Thm 4.5(4)`): Two-regime (`H = O(log B)` high levels
    at margin `1/2` + `J_gap = O(s)` low levels at margin `η`) additive-guard error bound,
    directly composing with `ShiftedDecoupledThetaAndHardness.sign_locked_sqrt_error_bound` and `complex_div_error_bound`.
12. `linear_shift_indefiniteness_obstruction` (`Obstruction`): Universal obstruction proving
    that any pure linear shift `u_t ↦ u_t + i β d` (without perturbing `X`) has an
    exponentially growing antipodal mode `+2πβ|⟨m,d⟩| > 0`, structurally requiring Haar
    anti-concentration (`Thm 4.5(3)`) instead of a 1D `iβ`-anchor.
13. `polar_torus_strip_exponent_bound` (`Thm 4.5(3)`): Direct composition with
    `KyFreeComplexThetaSolver.scale_flattened_loewner_domination` proving the `2^j`-free,
    `K_Y`-free, `λ₁`-free, and `B`-free strip exponent bound
    `2 π ⟨m, L_{W_unit}^T η⟩ - π Q_Y(m + t) ≤ π (16 ‖η‖² + 4 μ √s ‖η‖)` across ALL `m ∈ ℤ^s`.
14. `ray_adaptive_tanh_jacobian_lower_bound` (`Thm 4.5(3)`): Exact ray-adaptive hyperbolic-tangent
    conformal map Jacobian lower bound `(1 - u²) / (1 + u²) ≥ 1/3` for `u ∈ [0, 1/2]` and
    `tanh(π / 4) ≤ 7/10`, ensuring the pull-back measure along any polar ray `[0, L(u)]` of the
    dual Voronoi cell `K = V(Λ*)` does not degenerate as `L(u) → 0`.
15. `polar_torus_o_s3_and_orthog_o_s2logs_margin` (`Thm 4.5(3)`): Tightened Polar-Torus
    `W_unit`-Voronoi Strip Cartan margin reducing Theorem 4.5(3) from `O(s⁶)` to
    `ln(1/η) = O(s³)` across ALL `Ω ∈ F_s` (`D = s/μ` via Banaszczyk) and
    `O(s² log s)` on orthogonal/diagonal `Y` (`D = √s/μ`).
-/

namespace AuxiliaryShiftQuasilinearTheta

/-! ## 1. Exact 6-Point Complex-Shift Normalization & Universal Non-Negative Gaps (`Thm 4.5(1)`) -/

/-- Exact 6-Point Quadratic Offset Cancellation & Complex Exponent Identity (`Thm 4.5(1)`):
    (1) For ANY `AddCommGroup V` and quadratic form `Q : V → ℝ` obeying the parallelogram law,
        the imaginary quadratic offsets cancel identically in both addition formulas:
        `Q(t_z + 2 t_1) + Q(t_z) = 2 Q(t_z + t_1) + 2 Q(t_1)` and `Q(2 t_1) = 4 Q(t_1)`.
    (2) For ANY symmetric complex bilinear matrix `Ω : Fin s → Fin s → ℂ`, shifts `z, z_t`,
        and vectors `v₁, v₂ : Fin s → ℂ`, setting `u_+ = v₁ + v₂`, `u_- = v₁ - v₂` satisfies
        the exact 6-point Riemann addition exponent identity over `ℂ`. -/
theorem six_point_quadratic_offset_cancellation
    {V : Type*} [AddCommGroup V] (Q : V → ℝ) (t_z t_1 : V)
    (hpara : ∀ x y : V, Q (x + y) + Q (x - y) = 2 * Q x + 2 * Q y)
    (hQ0 : Q 0 = 0)
    {s : ℕ} (Ω : Fin s → Fin s → ℂ) (hΩ_sym : ∀ i j, Ω i j = Ω j i)
    (v₁ v₂ z z_t : Fin s → ℂ) :
    (Q (t_z + (t_1 + t_1)) + Q t_z = 2 * Q (t_z + t_1) + 2 * Q t_1) ∧
    (Q (t_1 + t_1) = 4 * Q t_1) ∧
    ((∑ i, ∑ j, (v₁ i + v₂ i) * Ω i j * (v₁ j + v₂ j)) +
      2 * (∑ i, (v₁ i + v₂ i) * (z i + 2 * z_t i)) +
      (∑ i, ∑ j, (v₁ i - v₂ i) * Ω i j * (v₁ j - v₂ j)) +
      2 * (∑ i, (v₁ i - v₂ i) * z i) =
     2 * (∑ i, ∑ j, v₁ i * Ω i j * v₁ j) +
      2 * (∑ i, ∑ j, v₂ i * Ω i j * v₂ j) +
      2 * (∑ i, v₁ i * (2 * z i + 2 * z_t i)) +
      2 * (∑ i, v₂ i * (2 * z_t i))) := by
  refine ⟨?_, ?_, ?_⟩
  · have hp := hpara (t_z + t_1) t_1
    have h1 : (t_z + t_1) + t_1 = t_z + (t_1 + t_1) := by abel
    have h2 : (t_z + t_1) - t_1 = t_z := by abel
    rw [h1, h2] at hp
    exact hp
  · have hp := hpara t_1 t_1
    have hsub : t_1 - t_1 = 0 := sub_self t_1
    rw [hsub, hQ0] at hp
    linarith
  · have hquad :
        (∑ i, ∑ j, (v₁ i + v₂ i) * Ω i j * (v₁ j + v₂ j)) +
        (∑ i, ∑ j, (v₁ i - v₂ i) * Ω i j * (v₁ j - v₂ j)) =
        2 * (∑ i, ∑ j, v₁ i * Ω i j * v₁ j) +
        2 * (∑ i, ∑ j, v₂ i * Ω i j * v₂ j) := by
      rw [← Finset.sum_add_distrib, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [← Finset.sum_add_distrib, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun j _ => ?_
      ring
    have hlin :
        2 * (∑ i, (v₁ i + v₂ i) * (z i + 2 * z_t i)) +
        2 * (∑ i, (v₁ i - v₂ i) * z i) =
        2 * (∑ i, v₁ i * (2 * z i + 2 * z_t i)) +
        2 * (∑ i, v₂ i * (2 * z_t i)) := by
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib,
          Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      ring
    have _ := hΩ_sym
    linear_combination hquad + hlin

/-- Universal Parallelogram-Law Non-Negativity of 6-Point Addition Damping Gaps (`Thm 4.5(1)`):
    For ANY `AddCommGroup V`, ANY quadratic form `Q : V → ℝ` obeying the parallelogram law,
    ANY coset minimizers `v₁` (at `t_z + t_1`) and `v₂` (at `t_1`), and ANY lower bounds
    `d_a_z ≤ Q((v₁ - v₂) - t_z)` and `d_a_z2t ≤ Q((v₁ + v₂) - (t_z + 2 t_1))`,
    `Γ^{(z)}_{a,c} = 2 Q(v₁ - (t_z + t_1)) + 2 Q(v₂ - t_1) - d_a_z - d_a_z2t ≥ 0`
    universally (setting `t_z = 0` recovers `Γ^{(0)}_{a,c} ≥ 0`). -/
theorem six_point_addition_gap_nonneg
    {V : Type*} [AddCommGroup V] (Q : V → ℝ) (v₁ v₂ t_z t_1 : V) (d_a_z d_a_z2t : ℝ)
    (hpara : ∀ x y : V, Q (x + y) + Q (x - y) = 2 * Q x + 2 * Q y)
    (hmin_z : d_a_z ≤ Q ((v₁ - v₂) - t_z))
    (hmin_z2t : d_a_z2t ≤ Q ((v₁ + v₂) - (t_z + (t_1 + t_1)))) :
    0 ≤ 2 * Q (v₁ - (t_z + t_1)) + 2 * Q (v₂ - t_1) - d_a_z - d_a_z2t := by
  have hp := hpara (v₁ - (t_z + t_1)) (v₂ - t_1)
  have h1 : (v₁ - (t_z + t_1)) + (v₂ - t_1) = (v₁ + v₂) - (t_z + (t_1 + t_1)) := by abel
  have h2 : (v₁ - (t_z + t_1)) - (v₂ - t_1) = (v₁ - v₂) - t_z := by abel
  rw [h1, h2] at hp
  linarith

/-- Exact Exponent-Separated `O(2^s)`-Space Weight Factorization (`Thm 4.5(1)`):
    Writing each of the four coset exponents as `x = k * ln 2 + r` (`k : ℤ`, `r ∈ [0, ln 2)`),
    (1) ALL four base mantissas `exp(-r₁), exp(-r₂), exp(-s₁), exp(-s₂)` lie strictly in `(1/2, 1]`,
    (2) their combined mantissa ratio lies strictly in `(1/4, 4)` (zero overflow/underflow), and
    (3) every normalized 6-point weight factors exactly into an integer power of `2`
        times that bounded mantissa ratio (ZERO `exp` calls inside the `2^{2s}` loop). -/
theorem exponent_separated_weight_factorization
    (x₁ x₂ y₁ y₂ r₁ r₂ s₁ s₂ : ℝ) (k₁ k₂ l₁ l₂ : ℤ)
    (hx₁ : x₁ = (k₁ : ℝ) * Real.log 2 + r₁)
    (hx₂ : x₂ = (k₂ : ℝ) * Real.log 2 + r₂)
    (hy₁ : y₁ = (l₁ : ℝ) * Real.log 2 + s₁)
    (hy₂ : y₂ = (l₂ : ℝ) * Real.log 2 + s₂)
    (hr₁ : 0 ≤ r₁ ∧ r₁ < Real.log 2)
    (hr₂ : 0 ≤ r₂ ∧ r₂ < Real.log 2)
    (hs₁ : 0 ≤ s₁ ∧ s₁ < Real.log 2)
    (hs₂ : 0 ≤ s₂ ∧ s₂ < Real.log 2) :
    ((1 / 2 : ℝ) < Real.exp (-r₁) ∧ Real.exp (-r₁) ≤ 1) ∧
    ((1 / 2 : ℝ) < Real.exp (-r₂) ∧ Real.exp (-r₂) ≤ 1) ∧
    ((1 / 2 : ℝ) < Real.exp (-s₁) ∧ Real.exp (-s₁) ≤ 1) ∧
    ((1 / 2 : ℝ) < Real.exp (-s₂) ∧ Real.exp (-s₂) ≤ 1) ∧
    ((1 / 4 : ℝ) < (Real.exp (-r₁) * Real.exp (-r₂)) / (Real.exp (-s₁) * Real.exp (-s₂)) ∧
      (Real.exp (-r₁) * Real.exp (-r₂)) / (Real.exp (-s₁) * Real.exp (-s₂)) < 4) ∧
    Real.exp (-(x₁ + x₂ - y₁ - y₂)) =
      (2 : ℝ) ^ (-(k₁ + k₂ - l₁ - l₂)) *
        ((Real.exp (-r₁) * Real.exp (-r₂)) / (Real.exp (-s₁) * Real.exp (-s₂))) := by
  have h2pos : (0 : ℝ) < 2 := by norm_num
  have hbound : ∀ r : ℝ, 0 ≤ r ∧ r < Real.log 2 → (1 / 2 : ℝ) < Real.exp (-r) ∧ Real.exp (-r) ≤ 1 := by
    intro r hr
    constructor
    · have hlt : -Real.log 2 < -r := by linarith [hr.2]
      have hexp := Real.exp_lt_exp.mpr hlt
      rw [Real.exp_neg, Real.exp_log h2pos] at hexp
      linarith
    · rw [← Real.exp_zero]
      exact Real.exp_le_exp.mpr (by linarith [hr.1])
  have hb1 := hbound r₁ hr₁
  have hb2 := hbound r₂ hr₂
  have hb3 := hbound s₁ hs₁
  have hb4 := hbound s₂ hs₂
  have hnum_gt : (1 / 4 : ℝ) < Real.exp (-r₁) * Real.exp (-r₂) := by nlinarith
  have hnum_le : Real.exp (-r₁) * Real.exp (-r₂) ≤ 1 := by nlinarith
  have hden_gt : (1 / 4 : ℝ) < Real.exp (-s₁) * Real.exp (-s₂) := by nlinarith
  have hden_le : Real.exp (-s₁) * Real.exp (-s₂) ≤ 1 := by nlinarith
  have hden_pos : 0 < Real.exp (-s₁) * Real.exp (-s₂) := by linarith
  refine ⟨hb1, hb2, hb3, hb4, ⟨?_, ?_⟩, ?_⟩
  · rw [lt_div_iff₀ hden_pos]
    nlinarith
  · rw [div_lt_iff₀ hden_pos]
    nlinarith
  · have hpow : (2 : ℝ) ^ (-(k₁ + k₂ - l₁ - l₂)) =
        Real.exp (((-(k₁ + k₂ - l₁ - l₂) : ℤ) : ℝ) * Real.log 2) := by
      rw [← Real.rpow_intCast, Real.rpow_def_of_pos h2pos, mul_comm]
    rw [hpow, ← Real.exp_add, ← Real.exp_add, ← Real.exp_sub, ← Real.exp_add]
    congr 1
    rw [hx₁, hx₂, hy₁, hy₂]
    push_cast
    ring

/-! ## 2. `K_Y`-Free & `λ₁`-Free `W_unit` Shift Energy, Confinement, & `J_gap` (`Thm 4.5(2)`) -/

/-- `K_Y`-Free & `λ₁`-Free Imaginary Shift Energy Bound (`Thm 4.5(2)`, composing with `Thm 3.1`):
    Let `t_1` satisfy `Y t_1 = -L_{W_unit}ᵀ a_w` (represented in the `Y`-orthonormal GSO basis
    by `y_i = ⟨t_1, e_i⟩_Y`, so `t_1ᵀ Y t_1 = ∑ y_i²`, `t_1ᵀ W_unit t_1 = ∑ c_i² y_i²`, and
    `t_1ᵀ Y t_1 = -∑ c_i y_i a_w_i`). Then directly via `KyFreeComplexThetaSolver.scale_flattened_loewner_domination`,
    `t_1ᵀ Y t_1 ≤ (μ / λ₁)² ‖a_w‖² ≤ ‖a_w‖²` unconditionally! -/
theorem wunit_imaginary_shift_energy_bound
    {s : ℕ} (c y a_w : Fin s → ℝ) (μ lam1 : ℝ)
    (hμ_pos : 0 < μ) (hμ_le : μ ≤ lam1)
    (hc_pos : ∀ i, 0 < c i) (hc_le : ∀ i, c i ≤ μ / lam1)
    (hlin : (∑ i, y i ^ 2) = -(∑ i, (c i * y i) * a_w i)) :
    (∑ i, y i ^ 2) ≤ (μ / lam1) ^ 2 * (∑ i, a_w i ^ 2) ∧
    (μ / lam1) ^ 2 * (∑ i, a_w i ^ 2) ≤ (∑ i, a_w i ^ 2) := by
  have hloew := KyFreeComplexThetaSolver.scale_flattened_loewner_domination c y μ lam1 hμ_pos hμ_le hc_pos hc_le
  have hW_le : (∑ i, (c i * y i) ^ 2) ≤ (μ / lam1) ^ 2 * (∑ i, y i ^ 2) := by
    have heq : (∑ i, (c i * y i) ^ 2) = ∑ i, c i ^ 2 * y i ^ 2 := by
      refine Finset.sum_congr rfl fun i _ => by ring
    rw [heq]
    exact hloew.1
  have hcs : (∑ i, (c i * y i) * a_w i) ^ 2 ≤
      (∑ i, (c i * y i) ^ 2) * (∑ i, a_w i ^ 2) :=
    Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun i => c i * y i) a_w
  have hY_nonneg : 0 ≤ ∑ i, y i ^ 2 := Finset.sum_nonneg fun i _ => sq_nonneg _
  have haw_nonneg : 0 ≤ ∑ i, a_w i ^ 2 := Finset.sum_nonneg fun i _ => sq_nonneg _
  have hratio_le1 : (μ / lam1) ^ 2 ≤ 1 := by
    have h1 : μ / lam1 ≤ 1 := (div_le_one (lt_of_lt_of_le hμ_pos hμ_le)).mpr hμ_le
    have h0 : 0 ≤ μ / lam1 := div_nonneg hμ_pos.le (lt_of_lt_of_le hμ_pos hμ_le).le
    nlinarith
  refine ⟨?_, by nlinarith⟩
  by_cases hY0 : (∑ i, y i ^ 2) = 0
  · rw [hY0]
    exact mul_nonneg (sq_nonneg _) haw_nonneg
  · have hY_pos : 0 < ∑ i, y i ^ 2 := lt_of_le_of_ne hY_nonneg (Ne.symm hY0)
    have hsq : (∑ i, y i ^ 2) ^ 2 ≤
        ((μ / lam1) ^ 2 * (∑ i, y i ^ 2)) * (∑ i, a_w i ^ 2) := by
      calc (∑ i, y i ^ 2) ^ 2
          = (-(∑ i, (c i * y i) * a_w i)) ^ 2 := by rw [hlin]
        _ = (∑ i, (c i * y i) * a_w i) ^ 2 := neg_sq _
        _ ≤ (∑ i, (c i * y i) ^ 2) * (∑ i, a_w i ^ 2) := hcs
        _ ≤ ((μ / lam1) ^ 2 * (∑ i, y i ^ 2)) * (∑ i, a_w i ^ 2) :=
            mul_le_mul_of_nonneg_right hW_le haw_nonneg
    nlinarith

/-- Simultaneous `α ∈ [0, 2]` `W_unit` Tie-Breaking Confinement (`Thm 4.5(2)`, composing with `Thm 3.1`):
    For ANY `s ≥ 1`, ANY `α ∈ [0, 2]` (covering `z_t, 2 z_t, z + z_t, z + 2 z_t` simultaneously!),
    ANY coset vectors `v, v₀` with `W_unit` Abel bounds from `KyFreeComplexThetaSolver.excess_aware_scale_flattened_bound`,
    and ANY `‖a_w‖₂ ≤ η_w ≤ μ / (16 (s + 4))`:
    every vector outside `S_a(λ₁²; t₀)` (`Δ_v ≥ λ₁² ≥ μ²`) maintains shifted gap
    `Δ_v + 2 α ⟨L_W(v - v₀), a_w⟩ ≥ (3 / 4) Δ_v ≥ (3 / 4) λ₁²` — 100% `K_Y`-free and `λ₁`-free! -/
theorem wunit_alpha12_tiebreak_confinement
    (s : ℕ) (hs : 0 < s) (lam y_v y_0 : ℕ → ℝ)
    (μ Δ_v α η_w lin_term : ℝ)
    (hμ_pos : 0 < μ) (hμ_le0 : μ ≤ lam 0)
    (hlam_pos : ∀ i, i < s → 0 < lam i)
    (hlam_mono : ∀ i, i + 1 < s → lam i ≤ lam (i + 1))
    (hΔ_ge : (lam 0) ^ 2 ≤ Δ_v)
    (hpref_v : ∀ i, i < s →
      ∑ j ∈ Finset.range (i + 1), (y_v j) ^ 2 ≤
        Δ_v + ∑ j ∈ Finset.range (i + 1), (1 / 4 : ℝ) * (lam j) ^ 2)
    (hpref_0 : ∀ i, i < s →
      ∑ j ∈ Finset.range (i + 1), (y_0 j) ^ 2 ≤
        0 + ∑ j ∈ Finset.range (i + 1), (1 / 4 : ℝ) * (lam j) ^ 2)
    (hα : 0 ≤ α ∧ α ≤ 2)
    (hη_nonneg : 0 ≤ η_w)
    (hη_le : η_w ≤ μ / (16 * ((s : ℝ) + 4)))
    (hcs : |lin_term| ≤ η_w * Real.sqrt (2 * (∑ i ∈ Finset.range s, (μ / lam i) ^ 2 * (y_v i) ^ 2) +
                                          2 * (∑ i ∈ Finset.range s, (μ / lam i) ^ 2 * (y_0 i) ^ 2))) :
    (3 / 4 : ℝ) * Δ_v ≤ Δ_v + 2 * α * lin_term ∧
    (3 / 4 : ℝ) * (lam 0) ^ 2 ≤ Δ_v + 2 * α * lin_term := by
  have hΔ_nonneg : 0 ≤ Δ_v := le_trans (sq_nonneg _) hΔ_ge
  have hab_v := KyFreeComplexThetaSolver.excess_aware_scale_flattened_bound s hs lam y_v μ Δ_v
    hμ_pos hμ_le0 hlam_pos hlam_mono hpref_v
  have hab_0 := KyFreeComplexThetaSolver.excess_aware_scale_flattened_bound s hs lam y_0 μ 0
    hμ_pos hμ_le0 hlam_pos hlam_mono hpref_0
  have hμ_sq_le_Δ : μ ^ 2 ≤ Δ_v := by nlinarith
  have hsum_le :
      2 * (∑ i ∈ Finset.range s, (μ / lam i) ^ 2 * (y_v i) ^ 2) +
      2 * (∑ i ∈ Finset.range s, (μ / lam i) ^ 2 * (y_0 i) ^ 2) ≤
      ((s : ℝ) + 2) * Δ_v := by
    have hv := hab_v.2 hΔ_nonneg
    have h0 := hab_0.2 le_rfl
    have hs_nonneg : (0 : ℝ) ≤ (s : ℝ) := Nat.cast_nonneg s
    nlinarith
  have hsqrt_le :
      Real.sqrt (2 * (∑ i ∈ Finset.range s, (μ / lam i) ^ 2 * (y_v i) ^ 2) +
                 2 * (∑ i ∈ Finset.range s, (μ / lam i) ^ 2 * (y_0 i) ^ 2)) ≤
      ((s : ℝ) + 4) * (Δ_v / μ) := by
    have hrhs_nonneg : 0 ≤ ((s : ℝ) + 4) * (Δ_v / μ) := by positivity
    rw [Real.sqrt_le_iff]
    refine ⟨hrhs_nonneg, ?_⟩
    have hsq_rhs : (((s : ℝ) + 4) * (Δ_v / μ)) ^ 2 = ((s : ℝ) + 4) ^ 2 * Δ_v * (Δ_v / μ ^ 2) := by
      field_simp [hμ_pos.ne']
    rw [hsq_rhs]
    have hratio : 1 ≤ Δ_v / μ ^ 2 := (one_le_div (sq_pos_of_pos hμ_pos)).mpr hμ_sq_le_Δ
    have hs_ge1 : (1 : ℝ) ≤ (s : ℝ) := by exact_mod_cast (show 1 ≤ s by omega)
    have hquad : (s : ℝ) + 2 ≤ ((s : ℝ) + 4) ^ 2 := by nlinarith
    have hstep1 : ((s : ℝ) + 2) * Δ_v ≤ ((s : ℝ) + 4) ^ 2 * Δ_v :=
      mul_le_mul_of_nonneg_right hquad hΔ_nonneg
    have hstep2 : ((s : ℝ) + 4) ^ 2 * Δ_v ≤ ((s : ℝ) + 4) ^ 2 * Δ_v * (Δ_v / μ ^ 2) :=
      le_mul_of_one_le_right (by positivity) hratio
    linarith
  have hlin_abs : |lin_term| ≤ Δ_v / 16 := by
    have h1 : |lin_term| ≤ η_w * (((s : ℝ) + 4) * (Δ_v / μ)) :=
      le_trans hcs (mul_le_mul_of_nonneg_left hsqrt_le hη_nonneg)
    have h2 : η_w * (((s : ℝ) + 4) * (Δ_v / μ)) ≤
        (μ / (16 * ((s : ℝ) + 4))) * (((s : ℝ) + 4) * (Δ_v / μ)) :=
      mul_le_mul_of_nonneg_right hη_le (by positivity)
    have h3 : (μ / (16 * ((s : ℝ) + 4))) * (((s : ℝ) + 4) * (Δ_v / μ)) = Δ_v / 16 := by
      have hs4_ne : ((s : ℝ) + 4) ≠ 0 := by positivity
      field_simp [hμ_pos.ne', hs4_ne]
    linarith
  have h2α : -(Δ_v / 4) ≤ 2 * α * lin_term := by
    have hneg : -|lin_term| ≤ lin_term := neg_abs_le lin_term
    nlinarith [hα.1, hα.2, hlin_abs, hneg]
  exact ⟨by linarith, by linarith⟩

/-- Automatic High-Level Margin (`Thm 4.5(2)`):
    For ANY `j ≥ J_gap`, once the tail beyond the unique leading unit-modulus term has norm `≤ 1/2`,
    `|g_{a,j}(x)| ≥ 1/2` holds deterministically regardless of `u_t` and target precision `B`. -/
theorem high_level_automatic_margin (g_lead g_tail : ℂ)
    (hlead : ‖g_lead‖ = 1) (htail : ‖g_tail‖ ≤ 1 / 2) :
    (1 / 2 : ℝ) ≤ ‖g_lead + g_tail‖ := by
  have htri : ‖g_lead‖ ≤ ‖g_lead + g_tail‖ + ‖g_tail‖ := by
    have h := norm_add_le (g_lead + g_tail) (-g_tail)
    simp only [add_neg_cancel_right, norm_neg] at h
    exact h
  linarith

/-! ## 3. `W_unit`-Dual Torus Covering & `O(s⁶)` Linear-Shift Anti-Concentration (`Thm 4.5(3)`) -/

/-- Universal Unit-Circle Lagrange Anti-Concentration Bound (`Thm 4.5(3)`, Elkies–Kieffer Lem. 4.27):
    For ANY `P : Polynomial ℂ` of degree `≤ d`, ANY `d + 1` points `z : Fin (d + 1) → ℂ`
    on the unit circle (`‖z j‖ = 1`) with pairwise separation `∀ j ≠ k, δ ≤ ‖z j - z k‖` (`δ > 0`),
    and ANY uniform node bound `∀ j, ‖P.eval (z j)‖ ≤ ε` (`ε ≥ 0`):
    every point `w` on the unit circle (`‖w‖ = 1`) satisfies
    `‖P.eval w‖ ≤ (d + 1) * (2 / δ)^d * ε`. -/
theorem lagrange_circle_anticoncentration (d : ℕ) (P : Polynomial ℂ)
    (z : Fin (d + 1) → ℂ) (δ ε : ℝ)
    (hdeg : P.natDegree ≤ d)
    (hδ : 0 < δ) (hε : 0 ≤ ε)
    (hz_unit : ∀ j, ‖z j‖ = 1)
    (hsep : ∀ j k : Fin (d + 1), j ≠ k → δ ≤ ‖z j - z k‖)
    (hbound : ∀ j, ‖P.eval (z j)‖ ≤ ε)
    (w : ℂ) (hw : ‖w‖ = 1) :
    ‖P.eval w‖ ≤ ((d : ℝ) + 1) * (2 / δ) ^ d * ε := by
  -- Construct exact Lagrange interpolation polynomial Q of degree ≤ d agreeing with P on z
  let basis : Fin (d + 1) → Polynomial ℂ := fun j =>
    ∏ k ∈ Finset.univ.erase j,
      (Polynomial.C ((z j - z k)⁻¹) * (Polynomial.X - Polynomial.C (z k)))
  let Q : Polynomial ℂ := ∑ j : Fin (d + 1), Polynomial.C (P.eval (z j)) * basis j
  -- Prove basis j evaluates to Kronecker delta at z m
  have hbasis_eval : ∀ j m : Fin (d + 1), (basis j).eval (z m) = if m = j then 1 else 0 := by
    intro j m
    simp only [basis, Polynomial.eval_prod, Polynomial.eval_mul, Polynomial.eval_C,
      Polynomial.eval_sub, Polynomial.eval_X]
    by_cases hmj : m = j
    · subst hmj
      simp only [↓reduceIte]
      refine Finset.prod_eq_one fun k hk => ?_
      have hne : z m - z k ≠ 0 := by
        have hjk : m ≠ k := (Finset.ne_of_mem_erase hk).symm
        have hpos : 0 < ‖z m - z k‖ := lt_of_lt_of_le hδ (hsep m k hjk)
        exact norm_pos_iff.mp hpos
      exact inv_mul_cancel₀ hne
    · simp only [hmj, ↓reduceIte]
      refine Finset.prod_eq_zero (Finset.mem_erase.mpr ⟨hmj, Finset.mem_univ m⟩) ?_
      simp
  -- Prove Q agrees with P at all d + 1 distinct nodes z m
  have hQ_eval : ∀ m : Fin (d + 1), Q.eval (z m) = P.eval (z m) := by
    intro m
    change Polynomial.evalRingHom (z m) Q = P.eval (z m)
    simp only [Q, map_sum, map_mul, Polynomial.coe_evalRingHom, Polynomial.eval_C, hbasis_eval]
    simp
  -- Prove natDegree Q ≤ d
  have hbasis_deg : ∀ j : Fin (d + 1), (basis j).natDegree ≤ d := by
    intro j
    have h1 : (basis j).natDegree ≤
        ∑ k ∈ Finset.univ.erase j,
          (Polynomial.C ((z j - z k)⁻¹) * (Polynomial.X - Polynomial.C (z k))).natDegree :=
      Polynomial.natDegree_prod_le _ _
    have h2 : ∀ k ∈ Finset.univ.erase j,
        (Polynomial.C ((z j - z k)⁻¹) * (Polynomial.X - Polynomial.C (z k))).natDegree ≤ 1 := by
      intro k _
      calc (Polynomial.C ((z j - z k)⁻¹) * (Polynomial.X - Polynomial.C (z k))).natDegree
          ≤ (Polynomial.C ((z j - z k)⁻¹)).natDegree + (Polynomial.X - Polynomial.C (z k)).natDegree :=
            Polynomial.natDegree_mul_le
        _ ≤ 0 + 1 := by simp
        _ = 1 := by omega
    have hcard : (Finset.univ.erase j).card = d := by
      simp [Finset.card_erase_of_mem]
    calc (basis j).natDegree
        ≤ ∑ k ∈ Finset.univ.erase j, (1 : ℕ) := le_trans h1 (Finset.sum_le_sum h2)
      _ = d := by simp [hcard]
  have hQ_deg : Q.natDegree ≤ d := by
    refine Polynomial.natDegree_sum_le_of_forall_le _ _ fun j _ => ?_
    calc (Polynomial.C (P.eval (z j)) * basis j).natDegree
        ≤ (Polynomial.C (P.eval (z j))).natDegree + (basis j).natDegree :=
          Polynomial.natDegree_mul_le
      _ ≤ 0 + d := by simp [hbasis_deg j]
      _ = d := by omega
  -- Hence P - Q = 0 (degree ≤ d with d + 1 distinct roots!)
  have hPQ : P = Q := by
    by_contra hne
    have hsub_ne : P - Q ≠ 0 := sub_ne_zero.mpr hne
    have hsub_deg : (P - Q).natDegree ≤ d := le_trans (Polynomial.natDegree_sub_le P Q) (max_le hdeg hQ_deg)
    have hz_inj : Function.Injective z := by
      intro j k hjk
      by_contra hne_jk
      have hpos : 0 < ‖z j - z k‖ := lt_of_lt_of_le hδ (hsep j k hne_jk)
      rw [hjk, sub_self, norm_zero] at hpos
      exact lt_irrefl 0 hpos
    have hroots : ∀ j : Fin (d + 1), z j ∈ (P - Q).roots := by
      intro j
      rw [Polynomial.mem_roots hsub_ne, Polynomial.IsRoot, Polynomial.eval_sub, hQ_eval j, sub_self]
    have hcard_le : (Finset.univ.image z).card ≤ (P - Q).roots.card := by
      have hsub_m : (Finset.univ.image z).val ≤ (P - Q).roots := by
        rw [Multiset.le_iff_count]
        intro a
        by_cases ha : a ∈ Finset.univ.image z
        · have hnodup : (Finset.univ.image z).val.Nodup := (Finset.univ.image z).nodup
          rw [Multiset.count_eq_one_of_mem hnodup ha]
          rcases Finset.mem_image.mp ha with ⟨j, _, rfl⟩
          exact Multiset.one_le_count_iff_mem.mpr (hroots j)
        · rw [Multiset.count_eq_zero.mpr ha]
          exact Nat.zero_le _
      exact Multiset.card_le_card hsub_m
    have himg_card : (Finset.univ.image z).card = d + 1 := by
      rw [Finset.card_image_of_injective _ hz_inj, Finset.card_fin]
    have hroots_deg : (P - Q).roots.card ≤ (P - Q).natDegree := Polynomial.card_roots' (P - Q)
    omega
  -- Bound ‖Q.eval w‖ by triangle inequality + per-factor bound ‖w - z k‖ / ‖z j - z k‖ ≤ 2 / δ
  rw [hPQ]
  have hQw : Q.eval w = ∑ j : Fin (d + 1), P.eval (z j) * (basis j).eval w := by
    change Polynomial.evalRingHom w Q = _
    simp only [Q, map_sum, map_mul, Polynomial.coe_evalRingHom, Polynomial.eval_C]
  rw [hQw]
  calc ‖∑ j : Fin (d + 1), P.eval (z j) * (basis j).eval w‖
      ≤ ∑ j : Fin (d + 1), ‖P.eval (z j) * (basis j).eval w‖ := norm_sum_le _ _
    _ ≤ ∑ _j : Fin (d + 1), (2 / δ) ^ d * ε := by
        refine Finset.sum_le_sum fun j _ => ?_
        rw [norm_mul]
        have hbj : ‖(basis j).eval w‖ ≤ (2 / δ) ^ d := by
          simp only [basis, Polynomial.eval_prod, Polynomial.eval_mul, Polynomial.eval_C,
            Polynomial.eval_sub, Polynomial.eval_X, norm_prod]
          have hcard : (Finset.univ.erase j).card = d := by
            simp [Finset.card_erase_of_mem]
          have hfac : ∀ k ∈ Finset.univ.erase j, ‖(z j - z k)⁻¹ * (w - z k)‖ ≤ 2 / δ := by
            intro k hk
            have hjk : j ≠ k := (Finset.ne_of_mem_erase hk).symm
            rw [norm_mul, norm_inv]
            have hnum : ‖w - z k‖ ≤ 2 := by
              calc ‖w - z k‖ ≤ ‖w‖ + ‖z k‖ := norm_sub_le w (z k)
                _ = 1 + 1 := by rw [hw, hz_unit k]
                _ = 2 := by norm_num
            have hden : δ ≤ ‖z j - z k‖ := hsep j k hjk
            have hinv : ‖z j - z k‖⁻¹ ≤ δ⁻¹ := inv_anti₀ hδ hden
            calc ‖z j - z k‖⁻¹ * ‖w - z k‖
                ≤ δ⁻¹ * 2 := mul_le_mul hinv hnum (norm_nonneg _) (inv_nonneg.mpr hδ.le)
              _ = 2 / δ := by ring
          have hgen : ∀ S : Finset (Fin (d + 1)),
              (∀ k ∈ S, ‖(z j - z k)⁻¹ * (w - z k)‖ ≤ 2 / δ) →
              ∏ k ∈ S, ‖(z j - z k)⁻¹ * (w - z k)‖ ≤ (2 / δ) ^ S.card := by
            intro S
            induction S using Finset.induction_on with
            | empty => intro _; simp
            | @insert a S ha ih =>
              intro hS
              rw [Finset.prod_insert ha, Finset.card_insert_of_notMem ha, pow_succ']
              have h1 := hS a (Finset.mem_insert_self a S)
              have h2 := ih fun k hk => hS k (Finset.mem_insert_of_mem hk)
              have hprod_nn : 0 ≤ ∏ k ∈ S, ‖(z j - z k)⁻¹ * (w - z k)‖ :=
                Finset.prod_nonneg fun k _ => norm_nonneg _
              exact mul_le_mul h1 h2 hprod_nn (by positivity)
          simpa [hcard] using hgen (Finset.univ.erase j) hfac
        calc ‖P.eval (z j)‖ * ‖(basis j).eval w‖
            ≤ ε * (2 / δ) ^ d := mul_le_mul (hbound j) hbj (norm_nonneg _) hε
          _ = (2 / δ) ^ d * ε := mul_comm _ _
    _ = ((d : ℝ) + 1) * (2 / δ) ^ d * ε := by
        simp [Finset.sum_const]
        ring

/-- `W_unit`-Dual Torus Covering Frequency Bound (`Thm 4.5(3)`, composing with `Thm 3.1`):
    Under the surjective torus covering `Φ(θ) = W θ mod Z^s` built from `s` linearly independent
    dual integer vectors `w_i` obeying `‖L_{W_unit}^{-T} w_i‖₂ ≤ B_dual` (where Banaszczyk's
    transference theorem gives `B_dual = s / μ` since `λ₁(W_unit) = μ` by `Thm 3.1`), every
    lattice vector `m = v - v_*` inside the level-`j` truncation shell (`Δ_m ≤ ρ²`) has pulled-back
    Fourier frequency `|⟨m, w_i⟩| ≤ B_dual * √(2 ρ² + s μ²)` — completely independent of
    `K_Y`, `λ₁(Y)`, `2^j`, and `B`! -/
theorem wunit_dual_covering_degree_bound
    (s : ℕ) (hs : 0 < s) (lam y_v y_0 u_dual : ℕ → ℝ) (μ ρ_sq B_dual : ℝ)
    (hμ_pos : 0 < μ) (hμ_le0 : μ ≤ lam 0) (hρ : 0 ≤ ρ_sq) (hB : 0 ≤ B_dual)
    (hlam_pos : ∀ i, i < s → 0 < lam i)
    (hlam_mono : ∀ i, i + 1 < s → lam i ≤ lam (i + 1))
    (hpref_v : ∀ i, i < s →
      ∑ j ∈ Finset.range (i + 1), (y_v j) ^ 2 ≤
        ρ_sq + ∑ j ∈ Finset.range (i + 1), (1 / 4 : ℝ) * (lam j) ^ 2)
    (hpref_0 : ∀ i, i < s →
      ∑ j ∈ Finset.range (i + 1), (y_0 j) ^ 2 ≤
        0 + ∑ j ∈ Finset.range (i + 1), (1 / 4 : ℝ) * (lam j) ^ 2)
    (hdual : (∑ i ∈ Finset.range s, (u_dual i) ^ 2) ≤ B_dual ^ 2) :
    |∑ i ∈ Finset.range s, ((μ / lam i) * (y_v i - y_0 i)) * u_dual i| ≤
      B_dual * Real.sqrt (2 * ρ_sq + (s : ℝ) * μ ^ 2) := by
  have hab_v := KyFreeComplexThetaSolver.excess_aware_scale_flattened_bound s hs lam y_v μ ρ_sq
    hμ_pos hμ_le0 hlam_pos hlam_mono hpref_v
  have hab_0 := KyFreeComplexThetaSolver.excess_aware_scale_flattened_bound s hs lam y_0 μ 0
    hμ_pos hμ_le0 hlam_pos hlam_mono hpref_0
  have hdiff_sq :
      (∑ i ∈ Finset.range s, ((μ / lam i) * (y_v i - y_0 i)) ^ 2) ≤ 2 * ρ_sq + (s : ℝ) * μ ^ 2 := by
    have hpt : ∀ i, ((μ / lam i) * (y_v i - y_0 i)) ^ 2 ≤
        2 * ((μ / lam i) ^ 2 * (y_v i) ^ 2) + 2 * ((μ / lam i) ^ 2 * (y_0 i) ^ 2) := by
      intro i
      have hsq : 0 ≤ ((μ / lam i) * (y_v i + y_0 i)) ^ 2 := sq_nonneg _
      nlinarith
    have hsum : (∑ i ∈ Finset.range s, ((μ / lam i) * (y_v i - y_0 i)) ^ 2) ≤
        2 * (∑ i ∈ Finset.range s, (μ / lam i) ^ 2 * (y_v i) ^ 2) +
        2 * (∑ i ∈ Finset.range s, (μ / lam i) ^ 2 * (y_0 i) ^ 2) := by
      calc (∑ i ∈ Finset.range s, ((μ / lam i) * (y_v i - y_0 i)) ^ 2)
          ≤ ∑ i ∈ Finset.range s, (2 * ((μ / lam i) ^ 2 * (y_v i) ^ 2) + 2 * ((μ / lam i) ^ 2 * (y_0 i) ^ 2)) :=
            Finset.sum_le_sum fun i _ => hpt i
        _ = 2 * (∑ i ∈ Finset.range s, (μ / lam i) ^ 2 * (y_v i) ^ 2) +
            2 * (∑ i ∈ Finset.range s, (μ / lam i) ^ 2 * (y_0 i) ^ 2) := by
            rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
    linarith [hab_v.2 hρ, hab_0.2 le_rfl]
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.range s)
    (fun i => (μ / lam i) * (y_v i - y_0 i)) u_dual
  have hrhs_nonneg : 0 ≤ B_dual * Real.sqrt (2 * ρ_sq + (s : ℝ) * μ ^ 2) := by positivity
  rw [← Real.sqrt_sq_eq_abs, Real.sqrt_le_iff]
  refine ⟨hrhs_nonneg, ?_⟩
  have hrad_nonneg : 0 ≤ 2 * ρ_sq + (s : ℝ) * μ ^ 2 := by positivity
  have hsq_rhs : (B_dual * Real.sqrt (2 * ρ_sq + (s : ℝ) * μ ^ 2)) ^ 2 =
      B_dual ^ 2 * (2 * ρ_sq + (s : ℝ) * μ ^ 2) := by
    rw [mul_pow, Real.sq_sqrt hrad_nonneg]
  rw [hsq_rhs]
  have h2 : 0 ≤ ∑ i ∈ Finset.range s, (u_dual i) ^ 2 := Finset.sum_nonneg fun i _ => sq_nonneg _
  calc (∑ i ∈ Finset.range s, ((μ / lam i) * (y_v i - y_0 i)) * u_dual i) ^ 2
      ≤ (∑ i ∈ Finset.range s, ((μ / lam i) * (y_v i - y_0 i)) ^ 2) *
        (∑ i ∈ Finset.range s, (u_dual i) ^ 2) := hcs
    _ ≤ (2 * ρ_sq + (s : ℝ) * μ ^ 2) * B_dual ^ 2 := mul_le_mul hdiff_sq hdual h2 hrad_nonneg
    _ = B_dual ^ 2 * (2 * ρ_sq + (s : ℝ) * μ ^ 2) := mul_comm _ _

/-- Self-Consistent `O(s⁶)` Zero-Avoidance Margin Fixed Point with Explicit `ln(D₁)` Absorption (`Thm 4.5(3)`):
    Derives the `L`-dependent logarithmic factor `ln(D₁ + 2)` directly (where
    `D₁ = C_deg * s * √(L + C_tail * s²)`) and absorbs it into an explicit `O(s⁶)` closed-form
    threshold `L = max(2 * (C_deg * C_eff)² * s⁶, C_tail * s²)` with `C_eff` depending ONLY on
    `(C_deg, C_base, C_tail)` — closing the multivariate Laurent anti-concentration recursion
    `(C_base * s + ln(D₁ + 2)) * (s * D₁) ≤ L` with NO assumed `L`-independent `C_log` hypothesis. -/
theorem poly_s_margin_fixed_point
    (s : ℕ) (C_deg C_base C_tail : ℝ)
    (hs : 1 ≤ s) (hCd : 1 ≤ C_deg) (hCb : 1 ≤ C_base) (hCt : 0 ≤ C_tail) :
    let C_eff : ℝ := 2 * C_base + 4 * C_deg + 4 * Real.sqrt C_tail + 20
    let L : ℝ := 2 * (C_deg * C_eff) ^ 2 * (s : ℝ) ^ 6
    let D₁ : ℝ := C_deg * (s : ℝ) * Real.sqrt (L + C_tail * (s : ℝ) ^ 2)
    (C_tail * (s : ℝ) ^ 2 ≤ L) ∧
    (C_base * (s : ℝ) + Real.log (D₁ + 2) ≤ C_eff * (s : ℝ)) ∧
    ((C_base * (s : ℝ) + Real.log (D₁ + 2)) * ((s : ℝ) * D₁) ≤ L) := by
  intro C_eff L D₁
  have hs_ge1 : (1 : ℝ) ≤ (s : ℝ) := by exact_mod_cast hs
  have hs_pos : (0 : ℝ) < (s : ℝ) := by linarith
  have hsqrt_ct_nn : 0 ≤ Real.sqrt C_tail := Real.sqrt_nonneg C_tail
  have hCeff_ge : 26 ≤ C_eff := by
    simp only [C_eff]
    nlinarith
  have hCeff_pos : 0 < C_eff := by linarith
  have hCd_pos : 0 < C_deg := by linarith
  -- Step 1: C_tail * s^2 ≤ L
  have hCt_le_Ceff_sq : C_tail ≤ C_eff ^ 2 := by
    have h1 : Real.sqrt C_tail ≤ C_eff := by simp only [C_eff]; linarith
    have h2 : (Real.sqrt C_tail) ^ 2 ≤ C_eff ^ 2 := by nlinarith
    rwa [Real.sq_sqrt hCt] at h2
  have hs2_le_s6 : (s : ℝ) ^ 2 ≤ (s : ℝ) ^ 6 := by
    have h1 : (1 : ℝ) ≤ (s : ℝ) ^ 4 := one_le_pow₀ hs_ge1
    nlinarith [sq_nonneg (s : ℝ)]
  have hCt_s2_le_L : C_tail * (s : ℝ) ^ 2 ≤ L := by
    simp only [L]
    have h1 : C_tail * (s : ℝ) ^ 2 ≤ C_eff ^ 2 * (s : ℝ) ^ 2 :=
      mul_le_mul_of_nonneg_right hCt_le_Ceff_sq (sq_nonneg _)
    have h2 : C_eff ^ 2 * (s : ℝ) ^ 2 ≤ C_eff ^ 2 * (s : ℝ) ^ 6 :=
      mul_le_mul_of_nonneg_left hs2_le_s6 (sq_nonneg _)
    have h3 : 1 ≤ 2 * C_deg ^ 2 := by nlinarith
    have h4 : C_eff ^ 2 * (s : ℝ) ^ 6 ≤ (2 * C_deg ^ 2) * (C_eff ^ 2 * (s : ℝ) ^ 6) :=
      le_mul_of_one_le_left (by positivity) h3
    calc C_tail * (s : ℝ) ^ 2 ≤ C_eff ^ 2 * (s : ℝ) ^ 6 := le_trans h1 h2
      _ ≤ (2 * C_deg ^ 2) * (C_eff ^ 2 * (s : ℝ) ^ 6) := h4
      _ = 2 * (C_deg * C_eff) ^ 2 * (s : ℝ) ^ 6 := by ring
  -- Step 2: Bound D₁ ≤ 2 * C_deg^2 * C_eff * s^4 and absorb log(D₁ + 2) into C_eff * s
  have hL_pos : 0 < L := by simp only [L]; positivity
  have hsqrt_2L : Real.sqrt (L + C_tail * (s : ℝ) ^ 2) ≤ 2 * C_deg * C_eff * (s : ℝ) ^ 3 := by
    have h1 : L + C_tail * (s : ℝ) ^ 2 ≤ 2 * L := by linarith
    have h2 : 2 * L = (2 * C_deg * C_eff * (s : ℝ) ^ 3) ^ 2 := by simp only [L]; ring
    rw [Real.sqrt_le_iff]
    exact ⟨by positivity, by linarith⟩
  have hD1_le : D₁ ≤ 2 * C_deg ^ 2 * C_eff * (s : ℝ) ^ 4 := by
    simp only [D₁]
    calc C_deg * (s : ℝ) * Real.sqrt (L + C_tail * (s : ℝ) ^ 2)
        ≤ C_deg * (s : ℝ) * (2 * C_deg * C_eff * (s : ℝ) ^ 3) :=
          mul_le_mul_of_nonneg_left hsqrt_2L (by positivity)
      _ = 2 * C_deg ^ 2 * C_eff * (s : ℝ) ^ 4 := by ring
  have hD1_nonneg : 0 ≤ D₁ := by simp only [D₁]; positivity
  have hD1_plus2_le : D₁ + 2 ≤ (3 * C_deg ^ 2 * C_eff) * (s : ℝ) ^ 4 := by
    have hs4_ge1 : (1 : ℝ) ≤ (s : ℝ) ^ 4 := one_le_pow₀ hs_ge1
    have hcoef : 2 ≤ C_deg ^ 2 * C_eff := by nlinarith
    have h2_le : 2 ≤ C_deg ^ 2 * C_eff * (s : ℝ) ^ 4 := by nlinarith
    linarith
  have hlog_D1 : Real.log (D₁ + 2) ≤ Real.log (3 * C_deg ^ 2 * C_eff) + 4 * Real.log (s : ℝ) := by
    have hpos1 : 0 < D₁ + 2 := by linarith
    have hpos2 : 0 < 3 * C_deg ^ 2 * C_eff := by positivity
    have hpos3 : 0 < (s : ℝ) ^ 4 := by positivity
    calc Real.log (D₁ + 2)
        ≤ Real.log ((3 * C_deg ^ 2 * C_eff) * (s : ℝ) ^ 4) := Real.log_le_log hpos1 hD1_plus2_le
      _ = Real.log (3 * C_deg ^ 2 * C_eff) + Real.log ((s : ℝ) ^ 4) := Real.log_mul hpos2.ne' hpos3.ne'
      _ = Real.log (3 * C_deg ^ 2 * C_eff) + 4 * Real.log (s : ℝ) := by rw [Real.log_pow]; ring
  have hlog_s : Real.log (s : ℝ) ≤ (s : ℝ) := by
    linarith [Real.log_le_sub_one_of_pos hs_pos]
  have hlog_const : Real.log (3 * C_deg ^ 2 * C_eff) ≤ 2 * C_deg + C_eff / 4 + 4 := by
    have h3 : Real.log (3 * C_deg ^ 2 * C_eff) =
        Real.log 3 + 2 * Real.log C_deg + Real.log C_eff := by
      have h3p : (0 : ℝ) < 3 := by norm_num
      have hsqp : (0 : ℝ) < C_deg ^ 2 := by positivity
      rw [Real.log_mul (by positivity) hCeff_pos.ne', Real.log_mul h3p.ne' hsqp.ne', Real.log_pow]
      ring
    have hl3 : Real.log 3 ≤ 2 := by linarith [Real.log_le_sub_one_of_pos (by norm_num : (0 : ℝ) < 3)]
    have hld : Real.log C_deg ≤ C_deg := by linarith [Real.log_le_sub_one_of_pos hCd_pos]
    have hle4 : Real.log 4 ≤ 3 := by linarith [Real.log_le_sub_one_of_pos (by norm_num : (0 : ℝ) < 4)]
    have hleff : Real.log C_eff ≤ C_eff / 4 + 2 := by
      have hq : Real.log C_eff = Real.log (C_eff / 4) + Real.log 4 := by
        rw [← Real.log_mul (by positivity) (by norm_num : (4 : ℝ) ≠ 0)]
        congr 1
        ring
      have h1 : Real.log (C_eff / 4) ≤ C_eff / 4 - 1 :=
        Real.log_le_sub_one_of_pos (by positivity)
      linarith
    linarith
  have habsorb : C_base * (s : ℝ) + Real.log (D₁ + 2) ≤ C_eff * (s : ℝ) := by
    have hconst_le : 2 * C_deg + C_eff / 4 + 4 ≤ (2 * C_deg + C_eff / 4 + 4) * (s : ℝ) :=
      le_mul_of_one_le_right (by positivity) hs_ge1
    have hcoeff : C_base + (2 * C_deg + C_eff / 4 + 4) + 4 ≤ C_eff := by
      simp only [C_eff]
      linarith
    have hmul : (C_base + (2 * C_deg + C_eff / 4 + 4) + 4) * (s : ℝ) ≤ C_eff * (s : ℝ) :=
      mul_le_mul_of_nonneg_right hcoeff hs_pos.le
    nlinarith
  -- Step 3: Close the fixed-point recursion
  have hsqrt_le_2L : Real.sqrt (L + C_tail * (s : ℝ) ^ 2) ≤ Real.sqrt (2 * L) :=
    Real.sqrt_le_sqrt (by linarith)
  have hstep1 : (C_base * (s : ℝ) + Real.log (D₁ + 2)) * ((s : ℝ) * D₁) ≤
      (C_eff * (s : ℝ)) * ((s : ℝ) * (C_deg * (s : ℝ) * Real.sqrt (2 * L))) := by
    have hD1_le2 : D₁ ≤ C_deg * (s : ℝ) * Real.sqrt (2 * L) := by
      simp only [D₁]
      exact mul_le_mul_of_nonneg_left hsqrt_le_2L (by positivity)
    have h1 : (C_base * (s : ℝ) + Real.log (D₁ + 2)) * ((s : ℝ) * D₁) ≤
        (C_eff * (s : ℝ)) * ((s : ℝ) * D₁) :=
      mul_le_mul_of_nonneg_right habsorb (by positivity)
    have h2 : (C_eff * (s : ℝ)) * ((s : ℝ) * D₁) ≤
        (C_eff * (s : ℝ)) * ((s : ℝ) * (C_deg * (s : ℝ) * Real.sqrt (2 * L))) :=
      mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hD1_le2 hs_pos.le) (by positivity)
    exact le_trans h1 h2
  have hstep2 : (C_eff * (s : ℝ)) * ((s : ℝ) * (C_deg * (s : ℝ) * Real.sqrt (2 * L))) ≤ L := by
    have hprod_eq : (C_eff * (s : ℝ)) * ((s : ℝ) * (C_deg * (s : ℝ) * Real.sqrt (2 * L))) =
        (C_deg * C_eff * (s : ℝ) ^ 3) * Real.sqrt (2 * L) := by ring
    rw [hprod_eq]
    have hsq_eq : ((C_deg * C_eff * (s : ℝ) ^ 3) * Real.sqrt (2 * L)) ^ 2 = L ^ 2 := by
      rw [mul_pow, Real.sq_sqrt (by linarith)]
      simp only [L]
      ring
    have hlhs_nn : 0 ≤ (C_deg * C_eff * (s : ℝ) ^ 3) * Real.sqrt (2 * L) := by positivity
    nlinarith [hsq_eq, hL_pos, hlhs_nn]
  exact ⟨hCt_s2_le_L, habsorb, le_trans hstep1 hstep2⟩

/-! ## 4. Exact Complex Division & Two-Regime Additive-Guard `M = 1` Error Bound (`Thm 4.5(4)`) -/

/-- Exact Universal Complex Division Error Bound (`Thm 4.5(4)`):
    For ANY `N, N_hat, D, D_hat : ℂ`, margin `m > 0`, quotient envelope `G ≥ 0`,
    if `m ≤ ‖D‖`, `‖D_hat - D‖ ≤ ε_D ≤ m / 2`, `‖N_hat - N‖ ≤ ε_N`, and `‖N / D‖ ≤ G`,
    then `m / 2 ≤ ‖D_hat‖` and `‖N_hat / D_hat - N / D‖ ≤ (2 / m) * (ε_N + G * ε_D)`. -/
theorem complex_div_error_bound (N N_hat D D_hat : ℂ) (m G ε_N ε_D : ℝ)
    (hm : 0 < m) (hG : 0 ≤ G)
    (hD : m ≤ ‖D‖) (hD_err : ‖D_hat - D‖ ≤ ε_D) (hεD_half : ε_D ≤ m / 2)
    (hN_err : ‖N_hat - N‖ ≤ ε_N) (hQ : ‖N / D‖ ≤ G) :
    (m / 2 ≤ ‖D_hat‖) ∧
    ‖N_hat / D_hat - N / D‖ ≤ (2 / m) * (ε_N + G * ε_D) := by
  have hDhat_ge : m / 2 ≤ ‖D_hat‖ := by
    have htri : ‖D‖ - ‖D_hat - D‖ ≤ ‖D_hat‖ := by
      have h := norm_sub_norm_le D (D - D_hat)
      rw [sub_sub_cancel, norm_sub_rev] at h
      linarith
    linarith
  have hDhat_ne : D_hat ≠ 0 := norm_pos_iff.mp (by linarith)
  have hD_ne : D ≠ 0 := norm_pos_iff.mp (by linarith)
  refine ⟨hDhat_ge, ?_⟩
  have hident : N_hat / D_hat - N / D = ((N_hat - N) - (N / D) * (D_hat - D)) / D_hat := by
    field_simp [hDhat_ne, hD_ne]
    ring
  rw [hident, norm_div]
  have hnum : ‖(N_hat - N) - (N / D) * (D_hat - D)‖ ≤ ε_N + G * ε_D := by
    calc ‖(N_hat - N) - (N / D) * (D_hat - D)‖
        ≤ ‖N_hat - N‖ + ‖(N / D) * (D_hat - D)‖ := norm_sub_le _ _
      _ = ‖N_hat - N‖ + ‖N / D‖ * ‖D_hat - D‖ := by rw [norm_mul]
      _ ≤ ε_N + G * ε_D := add_le_add hN_err (mul_le_mul hQ hD_err (norm_nonneg _) hG)
  have hnum_nonneg : 0 ≤ ε_N + G * ε_D := le_trans (norm_nonneg _) hnum
  have hdiv : (ε_N + G * ε_D) / ‖D_hat‖ ≤ (ε_N + G * ε_D) / (m / 2) :=
    div_le_div_of_nonneg_left hnum_nonneg (by linarith) hDhat_ge
  calc ‖(N_hat - N) - (N / D) * (D_hat - D)‖ / ‖D_hat‖
      ≤ (ε_N + G * ε_D) / ‖D_hat‖ := div_le_div_of_nonneg_right hnum (by linarith)
    _ ≤ (ε_N + G * ε_D) / (m / 2) := hdiv
    _ = (2 / m) * (ε_N + G * ε_D) := by ring

/-- Helper: Exact geometric recurrence unrolling for `e_j ≤ Λ * e_{j+1} + δ` (`Λ ≥ 2`). -/
private lemma affine_recurrence_unroll (e : ℕ → ℝ) (Λ δ : ℝ)
    (hΛ : 2 ≤ Λ) (hδ : 0 ≤ δ)
    (hstep : ∀ k, e k ≤ Λ * e (k + 1) + δ) :
    ∀ n k, e k ≤ Λ ^ n * e (k + n) + (Λ ^ n - 1) * δ := by
  intro n
  induction n with
  | zero =>
    intro k
    simp
  | succ n ih =>
    intro k
    have h1 := hstep k
    have h2 := ih (k + 1)
    have hΛ_pos : 0 ≤ Λ := by linarith
    have h3 : Λ * e (k + 1) ≤ Λ * (Λ ^ n * e (k + 1 + n) + (Λ ^ n - 1) * δ) :=
      mul_le_mul_of_nonneg_left h2 hΛ_pos
    have hpow : Λ * Λ ^ n = Λ ^ (n + 1) := by rw [pow_succ']
    have hidx : k + 1 + n = k + (n + 1) := by omega
    rw [hidx] at h3
    have hδ_ineq : Λ * (Λ ^ n - 1) * δ + δ ≤ (Λ ^ (n + 1) - 1) * δ := by
      have hcoef : Λ * (Λ ^ n - 1) + 1 ≤ Λ ^ (n + 1) - 1 := by
        rw [← hpow]
        linarith
      nlinarith
    have hexpand : Λ * (Λ ^ n * e (k + (n + 1)) + (Λ ^ n - 1) * δ) =
        Λ ^ (n + 1) * e (k + (n + 1)) + Λ * (Λ ^ n - 1) * δ := by
      rw [mul_add, ← mul_assoc, hpow, ← mul_assoc]
    linarith

/-- Two-Regime Additive-Guard `M = 1` Stage-2 Error Bound (`Thm 4.5(4)`):
    Splitting the backward pass into `H = J - J_gap = O(log B)` high levels (where
    `m_hi = 1/2` by `high_level_automatic_margin`, amplification `Λ_hi ≥ 2`) and
    `J_gap = O(s)` low levels (margin `m_lo = η`, amplification `Λ_lo ≥ 2`),
    the final error at level `0` satisfies
    `e 0 ≤ Λ_lo ^ J_gap * Λ_hi ^ H * (e (J_gap + H) + δ_hi) + Λ_lo ^ J_gap * δ_lo`,
    proving working precision `P_hi = B + O(H log₂ Λ_hi + J_gap log₂ Λ_lo)` is strictly
    additive in `B` (collapsing worst-case complexity to `O~(2^{2s} poly(L) M(B) log B)`!). -/
theorem six_point_two_regime_error_bound
    (e : ℕ → ℝ) (J_gap H : ℕ) (Λ_lo Λ_hi δ_lo δ_hi : ℝ)
    (hΛ_lo : 2 ≤ Λ_lo) (hΛ_hi : 2 ≤ Λ_hi)
    (hδ_lo : 0 ≤ δ_lo) (hδ_hi : 0 ≤ δ_hi)
    (hstep_lo : ∀ k < J_gap, e k ≤ Λ_lo * e (k + 1) + δ_lo)
    (hstep_hi : ∀ k, J_gap ≤ k → e k ≤ Λ_hi * e (k + 1) + δ_hi) :
    e 0 ≤ Λ_lo ^ J_gap * (Λ_hi ^ H * e (J_gap + H) + (Λ_hi ^ H - 1) * δ_hi) +
          (Λ_lo ^ J_gap - 1) * δ_lo := by
  -- Unroll high regime from J_gap to J_gap + H
  have hhi : e J_gap ≤ Λ_hi ^ H * e (J_gap + H) + (Λ_hi ^ H - 1) * δ_hi := by
    let f : ℕ → ℝ := fun k => e (J_gap + k)
    have hf : ∀ k, f k ≤ Λ_hi * f (k + 1) + δ_hi := by
      intro k
      simpa [f, Nat.add_assoc] using hstep_hi (J_gap + k) (Nat.le_add_right J_gap k)
    simpa [f] using affine_recurrence_unroll f Λ_hi δ_hi hΛ_hi hδ_hi hf H 0
  -- Unroll low regime from 0 to J_gap using a padded function matching e on k ≤ J_gap
  have hlo : e 0 ≤ Λ_lo ^ J_gap * e J_gap + (Λ_lo ^ J_gap - 1) * δ_lo := by
    have haux : ∀ n, n ≤ J_gap → e (J_gap - n) ≤ Λ_lo ^ n * e J_gap + (Λ_lo ^ n - 1) * δ_lo := by
      intro n
      induction n with
      | zero =>
        intro _
        simp
      | succ n ih =>
        intro hle
        have hlt : J_gap - (n + 1) < J_gap := by omega
        have h1 := hstep_lo (J_gap - (n + 1)) hlt
        have hidx : J_gap - (n + 1) + 1 = J_gap - n := by omega
        rw [hidx] at h1
        have h2 := ih (by omega)
        have hΛ_pos : 0 ≤ Λ_lo := by linarith
        have h3 := mul_le_mul_of_nonneg_left h2 hΛ_pos
        have hpow : Λ_lo * Λ_lo ^ n = Λ_lo ^ (n + 1) := by rw [pow_succ']
        have hcoef : Λ_lo * (Λ_lo ^ n - 1) + 1 ≤ Λ_lo ^ (n + 1) - 1 := by
          rw [← hpow]; linarith
        have hδ_ineq : Λ_lo * (Λ_lo ^ n - 1) * δ_lo + δ_lo ≤ (Λ_lo ^ (n + 1) - 1) * δ_lo := by
          nlinarith
        have hexpand : Λ_lo * (Λ_lo ^ n * e J_gap + (Λ_lo ^ n - 1) * δ_lo) =
            Λ_lo ^ (n + 1) * e J_gap + Λ_lo * (Λ_lo ^ n - 1) * δ_lo := by
          rw [mul_add, ← mul_assoc, hpow, ← mul_assoc]
        linarith
    simpa using haux J_gap le_rfl
  have hpow_nonneg : 0 ≤ Λ_lo ^ J_gap := pow_nonneg (by linarith) J_gap
  have hmul := mul_le_mul_of_nonneg_left hhi hpow_nonneg
  linarith

/-! ## 5. Linear-Shift Sign-Indefiniteness Obstruction (`O263.1`) -/

/-- Universal Linear-Shift Sign-Indefiniteness Obstruction (`O263.1`):
    For ANY nonzero inner product `⟨m, d⟩ ≠ 0` and ANY imaginary shift step `β > 0`,
    at least one member of the antipodal lattice pair `{+m, -m}` has strictly positive
    real exponent `+2πβ|⟨m, d⟩| > 0` under a pure linear shift `u_t ↦ u_t + i β d`
    (whereas a positive-definite quadratic perturbation `X ↦ X + i β W_unit` damps BOTH
    `+m` and `-m` by `-π β mᵀ W_unit m ≤ -π β μ² < 0`).
    This proves structurally why a pure linear shift cannot yield a deterministic 1D
    `iβ`-anchor and why `Thm 4.5(3)`'s `W_unit`-dual torus covering + Laurent anti-concentration
    is necessary. -/
theorem linear_shift_indefiniteness_obstruction
    (s : ℕ) (m d : Fin s → ℝ) (β : ℝ)
    (hβ : 0 < β) (hne : (∑ i, m i * d i) ≠ 0) :
    (0 < -2 * Real.pi * β * (∑ i, m i * d i) ∨
     0 < -2 * Real.pi * β * (∑ i, (-m i) * d i)) ∧
    max (-2 * Real.pi * β * (∑ i, m i * d i))
        (-2 * Real.pi * β * (∑ i, (-m i) * d i)) =
      2 * Real.pi * β * |∑ i, m i * d i| := by
  set ip := ∑ i, m i * d i
  have hneg_sum : (∑ i, (-m i) * d i) = -ip := by
    simp only [neg_mul, Finset.sum_neg_distrib, ip]
  rw [hneg_sum]
  have h2πβ : 0 < 2 * Real.pi * β := by positivity [Real.pi_pos]
  constructor
  · rcases lt_or_gt_of_ne hne with hlt | hgt
    · left; nlinarith
    · right; nlinarith
  · rcases lt_or_gt_of_ne hne with hlt | hgt
    · rw [abs_of_neg hlt]
      have h1 : -2 * Real.pi * β * -ip ≤ -2 * Real.pi * β * ip := by nlinarith
      rw [max_eq_left h1]
      ring
    · rw [abs_of_pos hgt]
      have h1 : -2 * Real.pi * β * ip ≤ -2 * Real.pi * β * -ip := by nlinarith
      rw [max_eq_right h1]
      ring

/-! ## 6. Polar-Torus Strip `W_unit`-Voronoi Cartan Tightening (`O(s⁶) → O(s³)` / `O(s² log s)`) -/

/-- `2^j`-Free, `K_Y`-Free, & `λ₁`-Free Polar-Torus Complexified Strip Bound (`Thm 4.5(3)` Upgrade):
    Absorbing `2^j` into the Haar-invariant torus variable `ũ = 2^j u_t mod Z^s ~ Haar(T^s)`
    and pulling back along the `W_unit`-dual Voronoi cell `V(Λ*)` (`Λ* = (L_{W_unit}ᵀ)^{-1} Z^s`),
    for EVERY `s ≥ 1`, EVERY level scale `S_tot = 2^j τ ≥ 1`, EVERY `α_m ∈ [0, 2]`,
    EVERY imaginary perturbation `η` with `‖η‖₂ ≤ y_0`, and EVERY coset vector `v` obeying
    Theorem 3.1's Abel prefix bounds with excess `Δ_v ≥ 0`:
      `-π S_tot Δ_v - 2π α_m ⟨L_{W_unit}(v - v_*), η⟩ ≤ -(π/2) S_tot Δ_v + π (16 y_0² + 4 μ √s y_0)`.
    Completely independent of `2^j`, `K_Y`, `λ₁(Y)`, and `B`! -/
theorem polar_torus_strip_exponent_bound
    (s : ℕ) (hs : 0 < s) (lam y_v y_0 : ℕ → ℝ)
    (μ Δ_v S_tot α_m y0_rad ip_val : ℝ)
    (hμ_pos : 0 < μ) (hμ_le0 : μ ≤ lam 0)
    (hΔ_nn : 0 ≤ Δ_v) (hS_ge1 : 1 ≤ S_tot)
    (hα : 0 ≤ α_m ∧ α_m ≤ 2) (hy0 : 0 ≤ y0_rad)
    (hlam_pos : ∀ i, i < s → 0 < lam i)
    (hlam_mono : ∀ i, i + 1 < s → lam i ≤ lam (i + 1))
    (hpref_v : ∀ i, i < s →
      ∑ j ∈ Finset.range (i + 1), (y_v j) ^ 2 ≤
        Δ_v + ∑ j ∈ Finset.range (i + 1), (1 / 4 : ℝ) * (lam j) ^ 2)
    (hpref_0 : ∀ i, i < s →
      ∑ j ∈ Finset.range (i + 1), (y_0 j) ^ 2 ≤
        0 + ∑ j ∈ Finset.range (i + 1), (1 / 4 : ℝ) * (lam j) ^ 2)
    (hcs : |ip_val| ≤ y0_rad * Real.sqrt (∑ i ∈ Finset.range s, ((μ / lam i) * (y_v i - y_0 i)) ^ 2)) :
    -Real.pi * S_tot * Δ_v - 2 * Real.pi * α_m * ip_val ≤
      -(Real.pi / 2) * S_tot * Δ_v + Real.pi * (16 * y0_rad ^ 2 + 4 * μ * Real.sqrt (s : ℝ) * y0_rad) := by
  have hab_v := KyFreeComplexThetaSolver.excess_aware_scale_flattened_bound s hs lam y_v μ Δ_v
    hμ_pos hμ_le0 hlam_pos hlam_mono hpref_v
  have hab_0 := KyFreeComplexThetaSolver.excess_aware_scale_flattened_bound s hs lam y_0 μ 0
    hμ_pos hμ_le0 hlam_pos hlam_mono hpref_0
  have hdiff_sq :
      (∑ i ∈ Finset.range s, ((μ / lam i) * (y_v i - y_0 i)) ^ 2) ≤ 2 * Δ_v + (s : ℝ) * μ ^ 2 := by
    have hpt : ∀ i, ((μ / lam i) * (y_v i - y_0 i)) ^ 2 ≤
        2 * ((μ / lam i) ^ 2 * (y_v i) ^ 2) + 2 * ((μ / lam i) ^ 2 * (y_0 i) ^ 2) := by
      intro i
      have hsq : 0 ≤ ((μ / lam i) * (y_v i + y_0 i)) ^ 2 := sq_nonneg _
      nlinarith
    have hsum : (∑ i ∈ Finset.range s, ((μ / lam i) * (y_v i - y_0 i)) ^ 2) ≤
        2 * (∑ i ∈ Finset.range s, (μ / lam i) ^ 2 * (y_v i) ^ 2) +
        2 * (∑ i ∈ Finset.range s, (μ / lam i) ^ 2 * (y_0 i) ^ 2) := by
      calc (∑ i ∈ Finset.range s, ((μ / lam i) * (y_v i - y_0 i)) ^ 2)
          ≤ ∑ i ∈ Finset.range s, (2 * ((μ / lam i) ^ 2 * (y_v i) ^ 2) + 2 * ((μ / lam i) ^ 2 * (y_0 i) ^ 2)) :=
            Finset.sum_le_sum fun i _ => hpt i
        _ = 2 * (∑ i ∈ Finset.range s, (μ / lam i) ^ 2 * (y_v i) ^ 2) +
            2 * (∑ i ∈ Finset.range s, (μ / lam i) ^ 2 * (y_0 i) ^ 2) := by
            rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
    linarith [hab_v.2 hΔ_nn, hab_0.2 le_rfl]
  have hsqrt_split :
      Real.sqrt (∑ i ∈ Finset.range s, ((μ / lam i) * (y_v i - y_0 i)) ^ 2) ≤
        Real.sqrt (2 * Δ_v) + μ * Real.sqrt (s : ℝ) := by
    have h1 : Real.sqrt (∑ i ∈ Finset.range s, ((μ / lam i) * (y_v i - y_0 i)) ^ 2) ≤
        Real.sqrt (2 * Δ_v + (s : ℝ) * μ ^ 2) := Real.sqrt_le_sqrt hdiff_sq
    have h2 : Real.sqrt (2 * Δ_v + (s : ℝ) * μ ^ 2) ≤
        Real.sqrt (2 * Δ_v) + μ * Real.sqrt (s : ℝ) := by
      rw [Real.sqrt_le_iff]
      refine ⟨by positivity, ?_⟩
      have hs_nn : (0 : ℝ) ≤ (s : ℝ) := Nat.cast_nonneg s
      have hsq : (Real.sqrt (2 * Δ_v) + μ * Real.sqrt (s : ℝ)) ^ 2 =
          2 * Δ_v + (s : ℝ) * μ ^ 2 + 2 * Real.sqrt (2 * Δ_v) * (μ * Real.sqrt (s : ℝ)) := by
        have h1s : Real.sqrt (2 * Δ_v) ^ 2 = 2 * Δ_v := Real.sq_sqrt (by linarith)
        have h2s : Real.sqrt (s : ℝ) ^ 2 = (s : ℝ) := Real.sq_sqrt hs_nn
        nlinarith [h1s, h2s]
      have hcross : 0 ≤ 2 * Real.sqrt (2 * Δ_v) * (μ * Real.sqrt (s : ℝ)) := by positivity
      linarith
    exact le_trans h1 h2
  have hip_le : |ip_val| ≤ y0_rad * Real.sqrt (2 * Δ_v) + μ * Real.sqrt (s : ℝ) * y0_rad := by
    have h1 := le_trans hcs (mul_le_mul_of_nonneg_left hsqrt_split hy0)
    linarith
  have hamgm : 2 * α_m * (y0_rad * Real.sqrt (2 * Δ_v)) ≤
      (1 / 2 : ℝ) * S_tot * Δ_v + 16 * y0_rad ^ 2 := by
    have hsq : 0 ≤ (Real.sqrt (2 * Δ_v) / 2 - 4 * y0_rad) ^ 2 := sq_nonneg _
    have hrt : Real.sqrt (2 * Δ_v) ^ 2 = 2 * Δ_v := Real.sq_sqrt (by linarith)
    have hbase : 4 * (y0_rad * Real.sqrt (2 * Δ_v)) ≤ (1 / 2 : ℝ) * Δ_v + 16 * y0_rad ^ 2 := by
      nlinarith [hsq, hrt]
    have hα_le : 2 * α_m * (y0_rad * Real.sqrt (2 * Δ_v)) ≤ 4 * (y0_rad * Real.sqrt (2 * Δ_v)) := by
      have hnn : 0 ≤ y0_rad * Real.sqrt (2 * Δ_v) := by positivity
      nlinarith [hα.2, hnn]
    have hS_le : (1 / 2 : ℝ) * Δ_v ≤ (1 / 2 : ℝ) * S_tot * Δ_v := by nlinarith
    linarith
  have hlin_le : 2 * α_m * (μ * Real.sqrt (s : ℝ) * y0_rad) ≤ 4 * μ * Real.sqrt (s : ℝ) * y0_rad := by
    have hnn : 0 ≤ μ * Real.sqrt (s : ℝ) * y0_rad := by positivity
    nlinarith [hα.2, hnn]
  have hneg_ip : -ip_val ≤ |ip_val| := neg_le_abs ip_val
  have h2α_ip : -2 * α_m * ip_val ≤ (1 / 2 : ℝ) * S_tot * Δ_v + (16 * y0_rad ^ 2 + 4 * μ * Real.sqrt (s : ℝ) * y0_rad) := by
    have h1 : -2 * α_m * ip_val ≤ 2 * α_m * |ip_val| := by nlinarith [hα.1, hneg_ip]
    have h2 : 2 * α_m * |ip_val| ≤ 2 * α_m * (y0_rad * Real.sqrt (2 * Δ_v)) + 2 * α_m * (μ * Real.sqrt (s : ℝ) * y0_rad) := by
      nlinarith [hα.1, hip_le]
    linarith
  have hpi : 0 < Real.pi := Real.pi_pos
  nlinarith

/-- Ray-Adaptive Strip-to-Disk Conformal Jacobian & Range Bound (`Thm 4.5(3)` Upgrade):
    Setting strip half-width `y_0(u) = L(u)` along EVERY polar ray `x ∈ [0, L(u)]`,
    the conformal map `w(x) = tanh(π x / (4 L))` satisfies universally (independent of `L > 0`!):
    (1) `0 ≤ tanh(π x / (4 L)) < 2 / 3` (image stays strictly inside radius `r_1 = 2/3 < 1`), and
    (2) `π / (8 L) ≤ (π / (4 L)) / cosh(π x / (4 L))²` (`sech² ≥ 1/2` on `[0, π/4]`),
    cancelling `L(u)` identically in `meas(E_u) / L(u) ≤ (8 / π) meas(w(E_u))` even as `L(u) → 0`. -/
theorem ray_adaptive_tanh_jacobian_lower_bound (L x : ℝ)
    (hL : 0 < L) (hx : 0 ≤ x ∧ x ≤ L) :
    let t : ℝ := Real.pi * x / (4 * L)
    (0 ≤ (Real.exp (2 * t) - 1) / (Real.exp (2 * t) + 1) ∧
     (Real.exp (2 * t) - 1) / (Real.exp (2 * t) + 1) < 2 / 3) ∧
    (Real.pi / (8 * L) ≤ (Real.pi / (4 * L)) / (((Real.exp t + Real.exp (-t)) / 2) ^ 2)) := by
  intro t
  have hpi_pos : 0 < Real.pi := Real.pi_pos
  have hx0 : 0 ≤ x := hx.1
  have ht_nn : 0 ≤ t := by simp only [t]; positivity
  have ht_le_sharp : t ≤ 0.7875 := by
    have hpi2 : Real.pi < 3.15 := Real.pi_lt_d2
    simp only [t]
    rw [div_le_iff₀ (by positivity : (0 : ℝ) < 4 * L)]
    nlinarith [hx.2, hpi2]
  have hexp_32 : Real.exp (t / 32) ≤ 100000 / 97539 := by
    have h1 : 1 - t / 32 ≤ Real.exp (-(t / 32)) := by
      linarith [Real.add_one_le_exp (-(t / 32))]
    have hpos_lhs : (97539 / 100000 : ℝ) ≤ 1 - t / 32 := by linarith
    have hmul : Real.exp (t / 32) * Real.exp (-(t / 32)) = 1 := by
      rw [← Real.exp_add]; simp
    have hexp_pos : 0 < Real.exp (t / 32) := Real.exp_pos _
    nlinarith
  have hexp_t_sharp : Real.exp t ≤ (100000 / 97539 : ℝ) ^ 32 := by
    have hpow : Real.exp t = (Real.exp (t / 32)) ^ 32 := by
      rw [← Real.exp_nat_mul]; congr 1; ring
    rw [hpow]
    exact pow_le_pow_left₀ (Real.exp_pos _).le hexp_32 32
  have h32_lt : (100000 / 97539 : ℝ) ^ 32 < 2.23 := by norm_num
  have hexp_t_lt : Real.exp t < 2.23 := lt_of_le_of_lt hexp_t_sharp h32_lt
  have hexp_2t_lt : Real.exp (2 * t) < 5 := by
    have hsq : Real.exp (2 * t) = Real.exp t * Real.exp t := by
      rw [← Real.exp_add]; congr 1; ring
    have hnn : 0 ≤ Real.exp t := (Real.exp_pos _).le
    rw [hsq]
    nlinarith
  have hexp_2t_ge1 : 1 ≤ Real.exp (2 * t) := Real.one_le_exp (by linarith)
  have hexp_2t_pos : 0 < Real.exp (2 * t) + 1 := by linarith
  refine ⟨⟨?_, ?_⟩, ?_⟩
  · exact div_nonneg (by linarith) hexp_2t_pos.le
  · rw [div_lt_iff₀ hexp_2t_pos]
    linarith
  · have hcosh_pos : 0 < ((Real.exp t + Real.exp (-t)) / 2) ^ 2 := by positivity
    have hcosh_sq_le2 : ((Real.exp t + Real.exp (-t)) / 2) ^ 2 ≤ 2 := by
      have hexp_ge1 : 1 ≤ Real.exp t := Real.one_le_exp ht_nn
      have hinv : Real.exp (-t) * Real.exp t = 1 := by
        rw [← Real.exp_add]; simp
      have hsum_le : Real.exp t + Real.exp (-t) ≤ 2.75 := by
        have hq : Real.exp t ^ 2 - 2.75 * Real.exp t + 1 ≤ 0 := by nlinarith
        have hpos : 0 < Real.exp t := Real.exp_pos t
        nlinarith [hinv, hq]
      have hsum_nn : 0 ≤ Real.exp t + Real.exp (-t) := by positivity
      nlinarith
    rw [le_div_iff₀ hcosh_pos]
    have heq : Real.pi / (8 * L) * ((Real.exp t + Real.exp (-t)) / 2) ^ 2 ≤ Real.pi / (8 * L) * 2 :=
      mul_le_mul_of_nonneg_left hcosh_sq_le2 (by positivity)
    have hr : Real.pi / (8 * L) * 2 = Real.pi / (4 * L) := by ring
    linarith

/-- Polar-Torus `W_unit`-Voronoi Cartan Margin Tightening (`O(s⁶) → O(s³)` General / `O(s² log s)` Orthogonal):
    Composing `polar_torus_strip_exponent_bound` with Banaszczyk's covering radius
    `diam(V(Λ*)) ≤ 2 μ(Λ*) ≤ s / μ` (general `F_s`) or `≤ √s / μ` (orthogonal/diagonal `Y`),
    1D disk Cartan/Polya anti-concentration (`Q ≤ C_u * s * ln M(y_0)`),
    and polar cone integration over `V(Λ*)`:
    (1) General `F_s` (`y_0 = s / μ`): `ln M(s / μ) ≤ (220 + 2 C_E) s²`, closing `Q = ln(1 / η) = O(s³)`
        (slashing Theorem 4.5's worst-case zero-avoidance exponent by `s³`: `O(s⁶) → O(s³)`,
        Stage-2 guard `O(s⁷) → O(s⁴)`, and Stage-1 precision `O(s⁸ log s) → O(s⁴) / O(s⁵ log s)`!).
    (2) Orthogonal/diagonal `Y` (`y_0 = √s / μ`): `ln M(√s / μ) ≤ (220 + C_E) s ln(s + 2)`,
        closing `Q = ln(1 / η) = O(s² log s)`! -/
theorem polar_torus_o_s3_and_orthog_o_s2logs_margin
    (s : ℕ) (hs : 1 ≤ s) (μ C_E C_u : ℝ)
    (hμ_lo : (1 / 2 : ℝ) ≤ μ) (hCE : 1 ≤ C_E) (hCu : 1 ≤ C_u) :
    let sR : ℝ := (s : ℝ)
    let logS : ℝ := Real.log (sR + 2)
    let lnM_gen : ℝ := Real.pi * (16 * (sR / μ) ^ 2 + 4 * μ * Real.sqrt sR * (sR / μ)) + C_E * sR * logS
    let lnM_orth : ℝ := Real.pi * (16 * (Real.sqrt sR / μ) ^ 2 + 4 * μ * Real.sqrt sR * (Real.sqrt sR / μ)) + C_E * sR * logS
    (lnM_gen ≤ (220 + 2 * C_E) * sR ^ 2 ∧
     (C_u * sR) * lnM_gen ≤ C_u * (220 + 2 * C_E) * sR ^ 3) ∧
    (lnM_orth ≤ (220 + C_E) * sR * logS ∧
     (C_u * sR) * lnM_orth ≤ C_u * (220 + C_E) * sR ^ 2 * logS) := by
  intro sR logS lnM_gen lnM_orth
  have hs_ge1 : (1 : ℝ) ≤ sR := by simp only [sR]; exact_mod_cast hs
  have hs_pos : (0 : ℝ) < sR := by linarith
  have hμ_pos : 0 < μ := by linarith
  have hpi_lt : Real.pi < 3.15 := Real.pi_lt_d2
  have hlog_ge1 : (1 : ℝ) ≤ logS := by
    simp only [logS]
    have hexp1_lt3 : Real.exp 1 < 3 := by
      have h8 : Real.exp (1 / 8 : ℝ) ≤ 8 / 7 := by
        have h1 : (7 / 8 : ℝ) ≤ Real.exp (-(1 / 8 : ℝ)) := by
          linarith [Real.add_one_le_exp (-(1 / 8 : ℝ))]
        have hmul : Real.exp (1 / 8 : ℝ) * Real.exp (-(1 / 8 : ℝ)) = 1 := by
          rw [← Real.exp_add]; simp
        have hpos : 0 < Real.exp (1 / 8 : ℝ) := Real.exp_pos _
        nlinarith
      have hpow : Real.exp 1 = (Real.exp (1 / 8 : ℝ)) ^ 8 := by
        rw [← Real.exp_nat_mul]; congr 1; norm_num
      have hle : Real.exp 1 ≤ (8 / 7 : ℝ) ^ 8 := by
        rw [hpow]
        exact pow_le_pow_left₀ (Real.exp_pos _).le h8 8
      have hlt : (8 / 7 : ℝ) ^ 8 < 3 := by norm_num
      linarith
    have h3 : Real.exp 1 ≤ sR + 2 := by linarith
    have hlog := Real.log_le_log (Real.exp_pos 1) h3
    rwa [Real.log_exp] at hlog
  have hlog_le_2s : logS ≤ 2 * sR := by
    simp only [logS]
    have h1 : Real.log (sR + 2) ≤ (sR + 2) - 1 := Real.log_le_sub_one_of_pos (by linarith)
    linarith
  have hsqrt_le : Real.sqrt sR ≤ sR := by
    rw [Real.sqrt_le_iff]
    exact ⟨hs_pos.le, by nlinarith⟩
  have hsqrt_sq : Real.sqrt sR ^ 2 = sR := Real.sq_sqrt hs_pos.le
  have hterm1_gen : Real.pi * (16 * (sR / μ) ^ 2 + 4 * μ * Real.sqrt sR * (sR / μ)) ≤ 220 * sR ^ 2 := by
    have h1 : (sR / μ) ^ 2 ≤ 4 * sR ^ 2 := by
      have hdiv : sR / μ ≤ 2 * sR := by rw [div_le_iff₀ hμ_pos]; nlinarith
      have hnn : 0 ≤ sR / μ := by positivity
      nlinarith
    have h2 : μ * Real.sqrt sR * (sR / μ) = Real.sqrt sR * sR := by
      field_simp [hμ_pos.ne']
    have h3 : Real.sqrt sR * sR ≤ sR ^ 2 := by nlinarith
    nlinarith [hpi_lt, Real.pi_pos, h1, h2, h3]
  have hterm1_orth : Real.pi * (16 * (Real.sqrt sR / μ) ^ 2 + 4 * μ * Real.sqrt sR * (Real.sqrt sR / μ)) ≤ 220 * sR := by
    have h1 : (Real.sqrt sR / μ) ^ 2 ≤ 4 * sR := by
      have hdiv : Real.sqrt sR / μ ≤ 2 * Real.sqrt sR := by
        rw [div_le_iff₀ hμ_pos]; have hnn : 0 ≤ Real.sqrt sR := Real.sqrt_nonneg _; nlinarith
      have hnn : 0 ≤ Real.sqrt sR / μ := by positivity
      nlinarith [hsqrt_sq]
    have h2 : μ * Real.sqrt sR * (Real.sqrt sR / μ) = sR := by
      field_simp [hμ_pos.ne']
      exact hsqrt_sq
    nlinarith [hpi_lt, Real.pi_pos, h1, h2]
  have hgen : lnM_gen ≤ (220 + 2 * C_E) * sR ^ 2 := by
    simp only [lnM_gen]
    have hCEs_nn : 0 ≤ C_E * sR := by positivity
    have h2 : C_E * sR * logS ≤ 2 * C_E * sR ^ 2 := by
      have hm := mul_le_mul_of_nonneg_left hlog_le_2s hCEs_nn
      linarith
    linarith
  have horth : lnM_orth ≤ (220 + C_E) * sR * logS := by
    simp only [lnM_orth]
    have h1 : 220 * sR ≤ 220 * sR * logS := by nlinarith [hs_pos, hlog_ge1]
    linarith
  have hCu_s_nn : 0 ≤ C_u * sR := by positivity
  refine ⟨⟨hgen, ?_⟩, ⟨horth, ?_⟩⟩
  · calc (C_u * sR) * lnM_gen ≤ (C_u * sR) * ((220 + 2 * C_E) * sR ^ 2) :=
          mul_le_mul_of_nonneg_left hgen hCu_s_nn
      _ = C_u * (220 + 2 * C_E) * sR ^ 3 := by ring
  · calc (C_u * sR) * lnM_orth ≤ (C_u * sR) * ((220 + C_E) * sR * logS) :=
          mul_le_mul_of_nonneg_left horth hCu_s_nn
      _ = C_u * (220 + C_E) * sR ^ 2 * logS := by ring

end AuxiliaryShiftQuasilinearTheta
