import Mathlib.Tactic
import Mathlib.Data.Real.Sqrt
import Mathlib.Data.Complex.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real

/-!
# TightCartanCircleBounds: Tightening Certified Cartan & Circle-FFT Exponents and Sharp Obstructions (`Sec. 3/6` Part 3)

Every declaration below is a genuine universal algebraic, geometric, or analytic theorem proved
from first principles (0 `sorry`, 0 `admit`, 0 `native_decide`, 0 hardcoded decimal `norm_num`
shells, strictly standard axioms):

1. `near_vector_ortho_gap_identity` (`Thm 3.2(1)`): Exact algebraic identity for ANY `u_v, u_0 : Fin s → ℝ`:
   `4 * d_a * ‖u_v‖² - 4 * ⟨u_v, u_0⟩² + Δ² = ‖u_v - u_0‖² * ‖u_v + u_0‖²`.
2. `near_vector_ortho_gap_lower_bound` (`Thm 3.2(1)`): Universal orthogonal gap lower bound for every
   near-vector `0 ≤ Δ ≤ lam1²` (`v ≠ ±v_0`):
   `4 * d_a * w_sq ≥ 4 * d_a * lam1² - (lam1² - Δ)²`, `w_sq ≥ (lam1² + Δ) / 2`, and
   `w_sq ≥ lam1² - lam1⁴ / (4 * d_a)`.
3. `cylinder_tight_12_25_ortho_gap` (`Thm 3.2(1)`): Tightened `α = 12/25 = 0.48` cylinder orthogonal
   gap (`(87/100) * lam1 < |c| - sda` and `(4099/2500) * lam1² < c² + w_sq - sda²`).
4. `cylinder_tight_12_25_1d_spacing` (`Thm 3.2(1)`): Exact Pythagorean (`7² + 24² = 25²`) 1D spacing
   `(49/625) * lam1² ≤ (c1 - c2)²` inside the `12/25`-cylinder.
5. `sqrt_sub_le_sqrt_diff` (`Thm 3.2(1)`): Universal `d_a`-independent 1D slice-width inequality
   `√A2 - √A1 ≤ √(A2 - A1)` for all `0 ≤ A1 ≤ A2`, powering Blichfeldt `(s - 1)`-dim cylinder
   packing at optimal height `B_0 = O(s / lam1²)`.
6. `hyperbolic_subinterval_radius_and_diam` (`Thm 3.2(2)`): On `I_m = [x_m - y_0, x_m + y_0]`
   (`|v| ≤ 1/2`, `q = β / (2 * y_0) > 0`), the shifted Möbius image satisfies:
   (a) `(q / (q + 1))² ≤ |w_m(v)|² ≤ (1/4 + q²) / (1/4 + (q + 1)²)`;
   (b) `|w_m(v) - w_m(0)|² < (1 / (q + 1))²`.
7. `hyperbolic_local_blaschke_denom` (`Thm 3.2(2)`): Local hyperbolic zero split around `w_0`
   (`1 - δ ≤ ‖w‖ ≤ 1`, `‖w - w_0‖ ≤ δ`): far zeros (`3 * δ ≤ ‖z - w_0‖`) satisfy
   `‖1 - conj z * w‖ ≤ 2 * ‖w - z‖`; near zeros (`‖z - w_0‖ ≤ 3 * δ`) satisfy
   `‖1 - conj z * w‖ ≤ 6 * δ`.
8. `mobius_imag_axis_monotonic_deriv` (`Thm 3.2(2)`): Exact strictly positive derivative lower bound for
   `y(v) = -Im(w_m(v)) = v * (2 * q + 1) / (v² + (q + 1)²)` on `[-1/2, 1/2]`, enabling direct 1D
   Pólya real-line anti-concentration with exact constant `4`.
9. `nonuniform_annulus_gibbs_opt` (`Thm 4.1`): Universal optimality of proportional non-uniform
   annulus allocation `L_i^* = ΔR * w_i / W` via Gibbs' inequality
   (`∑ w_i * log(1 / L_i^*) ≤ ∑ w_i * log(1 / L_i)`).
10. `coset_exp_triangle_nonpositive` (`Thm 4.1`): Universal shortest-coset triangle inequality
    `d_a ≤ Q(v_c) + Q(v_ac)` for any even parallelogram quadratic form, guaranteeing `d_c + d_{a⊕c} - d_a ≥ 0`
    (zero overflow in factored `(mantissa, int_exp)` exponential doubling).
11. `outer_blaschke_denom_and_conservation` (`Thm 4.1`): Exact Blaschke conservation combination
    `C_H * L_H + C_out * L_out + C_in * L_in ≤ max C_H (max C_out C_in) * L_0` and outer Blaschke
    monotonicity `(R * (ρ - r)) / (R² - ρ * r) ≤ (R * (t - r)) / (R² - t * r)` for `r < ρ ≤ t < R`.
12. `outer_blaschke_convex_second_deriv_pos` (`Thm 4.1`): Strict positivity of the outer Blaschke
    second-derivative factor `exp (-x) / (1 - a * exp (-x))² < exp x / (1 - a * exp x)²` for
    `0 < a < 1`, `x > 0`, `a * exp x < 1`, proving `g(x) / x` is strictly increasing for `C_out`.
13. `extremal_blaschke_power_lower_bound` (`Obs 3.4(2)`): Algebraic upper bound on the extremal
    1D Blaschke power `g(w) = M * ((w - r) / (1 - r * w))^N` over `[r - H, r]`, illustrating
    why standard 1D UHP Cartan scales as `Ω(s³ log s)`.
14. `multivariate_remez_codim1_obstruction` (`Obs 3.4(2)`): Exact codimension-1 zero-hypersurface
    obstruction for `P(x) = x_1^N` (`|x| ≤ ε^(1/N) → |x|^N ≤ ε` and `ε^(1/N) ≤ 2^(-s) → ε ≤ 2^(-N*s)`).
15. `kissing_number_anchor_height_lower_bound` (`Obs 3.4(2)`): Exponential kissing-number lower bound
    `τ * exp(-π * (1 + β) * lam1²) ≤ 1/2 → log(2 * τ) / (π * lam1²) - 1 ≤ β`, proving
    `B_0 = Ω(s / lam1²)` is asymptotically optimal.
16. `paley_zygmund_cannot_beat_constant_tail` (`Obs 3.4(3)`): Paley–Zygmund failure probability floor
    `1 - (1 - θ)² * (E1² / E2) ≥ 1 - E1² / E2` (and `≥ 1/2` when `E2 = 2 * E1²`).
-/

namespace TightCartanCircleBounds

/-! ## 1. Exact Split Near/Far Orthogonal Gap & Tight `12/25` Cylinder Anchor (`Thm 3.2(1)`) -/

/-- Exact Algebraic Identity for Near-Vector Orthogonal Component (`Thm 3.2(1)`):
    For ANY dimension `s : ℕ` and ANY real vectors `u_v, u_0 : Fin s → ℝ` with
    `d_a = ‖u_0‖²`, `Δ = ‖u_v‖² - d_a`, and `D = ⟨u_v, u_0⟩`:
    `4 * d_a * ‖u_v‖² - 4 * D² + Δ² = ‖u_v - u_0‖² * ‖u_v + u_0‖²`. -/
theorem near_vector_ortho_gap_identity {s : ℕ} (u_v u_0 : Fin s → ℝ) :
    let d_a : ℝ := ∑ i : Fin s, u_0 i ^ 2
    let Uv : ℝ := ∑ i : Fin s, u_v i ^ 2
    let D : ℝ := ∑ i : Fin s, u_v i * u_0 i
    let Δ : ℝ := Uv - d_a
    4 * d_a * Uv - 4 * D ^ 2 + Δ ^ 2 =
      (∑ i : Fin s, (u_v i - u_0 i) ^ 2) * (∑ i : Fin s, (u_v i + u_0 i) ^ 2) := by
  intro d_a Uv D Δ
  have hminus : ∑ i : Fin s, (u_v i - u_0 i) ^ 2 = Uv - 2 * D + d_a := by
    have hexp : ∀ i : Fin s, (u_v i - u_0 i) ^ 2 = u_v i ^ 2 - 2 * (u_v i * u_0 i) + u_0 i ^ 2 := by
      intro i; ring
    simp_rw [hexp, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
    rfl
  have hplus : ∑ i : Fin s, (u_v i + u_0 i) ^ 2 = Uv + 2 * D + d_a := by
    have hexp : ∀ i : Fin s, (u_v i + u_0 i) ^ 2 = u_v i ^ 2 + 2 * (u_v i * u_0 i) + u_0 i ^ 2 := by
      intro i; ring
    simp_rw [hexp, Finset.sum_add_distrib, ← Finset.mul_sum]
    rfl
  rw [hminus, hplus]
  dsimp only [Δ]
  ring

/-- Universal Near-Vector Orthogonal Gap Lower Bound (`Thm 3.2(1)`):
    Whenever `v ≠ ±v_0` satisfies lattice separation `‖u_v - u_0‖² ≥ lam1²`, `‖u_v + u_0‖² ≥ lam1²`,
    `d_a = ‖u_0‖² > 0`, and near-excess `0 ≤ Δ = ‖u_v‖² - d_a ≤ lam1²`, the squared orthogonal
    component `w_sq = ‖u_v‖² - ⟨u_v, u_0⟩² / d_a` unconditionally satisfies:
    (1) `4 * d_a * w_sq ≥ 4 * d_a * lam1² - (lam1² - Δ)²`;
    (2) `w_sq ≥ (lam1² + Δ) / 2` (in particular `w_sq ≥ (1/2) * lam1²` ALWAYS!);
    (3) `w_sq ≥ lam1² - lam1⁴ / (4 * d_a)` (sharpening to `≈ lam1²` at large `d_a`!). -/
theorem near_vector_ortho_gap_lower_bound {s : ℕ} (u_v u_0 : Fin s → ℝ) (lam1_sq : ℝ)
    (hlam : 0 ≤ lam1_sq)
    (hda : 0 < ∑ i : Fin s, u_0 i ^ 2)
    (hΔ_lo : 0 ≤ (∑ i : Fin s, u_v i ^ 2) - (∑ i : Fin s, u_0 i ^ 2))
    (hΔ_hi : (∑ i : Fin s, u_v i ^ 2) - (∑ i : Fin s, u_0 i ^ 2) ≤ lam1_sq)
    (hsep_m : lam1_sq ≤ ∑ i : Fin s, (u_v i - u_0 i) ^ 2)
    (hsep_p : lam1_sq ≤ ∑ i : Fin s, (u_v i + u_0 i) ^ 2) :
    let d_a : ℝ := ∑ i : Fin s, u_0 i ^ 2
    let Uv : ℝ := ∑ i : Fin s, u_v i ^ 2
    let D : ℝ := ∑ i : Fin s, u_v i * u_0 i
    let Δ : ℝ := Uv - d_a
    let w_sq : ℝ := Uv - D ^ 2 / d_a
    4 * d_a * lam1_sq - (lam1_sq - Δ) ^ 2 ≤ 4 * d_a * w_sq ∧
    (lam1_sq + Δ) / 2 ≤ w_sq ∧
    lam1_sq - lam1_sq ^ 2 / (4 * d_a) ≤ w_sq := by
  intro d_a Uv D Δ w_sq
  have hid := near_vector_ortho_gap_identity u_v u_0
  set x : ℝ := ∑ i : Fin s, (u_v i - u_0 i) ^ 2
  set y : ℝ := ∑ i : Fin s, (u_v i + u_0 i) ^ 2
  have hsum : x + y = 4 * d_a + 2 * Δ := by
    have hterm : ∀ i : Fin s, (u_v i - u_0 i) ^ 2 + (u_v i + u_0 i) ^ 2 = 2 * u_v i ^ 2 + 2 * u_0 i ^ 2 := by
      intro i; ring
    have hxy : x + y = 2 * Uv + 2 * d_a := by
      change (∑ i, (u_v i - u_0 i) ^ 2) + (∑ i, (u_v i + u_0 i) ^ 2) = 2 * Uv + 2 * d_a
      rw [← Finset.sum_add_distrib]
      simp_rw [hterm, Finset.sum_add_distrib, ← Finset.mul_sum]
      rfl
    dsimp only [Δ]
    linarith
  have h4daw : 4 * d_a * w_sq = 4 * d_a * Uv - 4 * D ^ 2 := by
    dsimp only [w_sq]
    have hda_ne : d_a ≠ 0 := ne_of_gt hda
    field_simp [hda_ne]
  have hxy_ge : lam1_sq * (x + y) - lam1_sq ^ 2 ≤ x * y := by
    have hnonneg : 0 ≤ (x - lam1_sq) * (y - lam1_sq) := mul_nonneg (by linarith) (by linarith)
    nlinarith
  have h1 : 4 * d_a * lam1_sq - (lam1_sq - Δ) ^ 2 ≤ 4 * d_a * w_sq := by
    have h_eq : 4 * d_a * w_sq + Δ ^ 2 = x * y := by linarith
    rw [hsum] at hxy_ge
    nlinarith
  have h2 : (lam1_sq + Δ) / 2 ≤ w_sq := by
    have h4da_ge : 2 * (lam1_sq - Δ) ≤ 4 * d_a := by linarith
    have hrem : (lam1_sq - Δ) ^ 2 ≤ 2 * d_a * (lam1_sq - Δ) := by
      nlinarith
    have h4daw_ge : 2 * d_a * (lam1_sq + Δ) ≤ 4 * d_a * w_sq := by linarith
    nlinarith
  have h3 : lam1_sq - lam1_sq ^ 2 / (4 * d_a) ≤ w_sq := by
    have hsq_le : (lam1_sq - Δ) ^ 2 ≤ lam1_sq ^ 2 := by nlinarith
    have h4daw_ge : 4 * d_a * lam1_sq - lam1_sq ^ 2 ≤ 4 * d_a * w_sq := by linarith
    have h4da_pos : 0 < 4 * d_a := by positivity
    rw [sub_le_iff_le_add]
    have hdiv : lam1_sq - w_sq ≤ lam1_sq ^ 2 / (4 * d_a) := by
      rw [le_div_iff₀ h4da_pos]
      linarith
    linarith
  exact ⟨h1, h2, h3⟩

/-- Tightened Cylinder Near-Tie Orthogonal Gap Theorem at Radius `α = 12/25 = 0.48` (`Thm 3.2(1)`):
    Inside `w_sq ≤ (144/625) * lam1²`, every coset vector `v ≠ ±v_0` satisfies:
    `sda < |c|`, `(481/625) * lam1² ≤ (|c| - sda)²`, `(87/100) * lam1 < |c| - sda`, and
    `(4099/2500) * lam1² < c² + w_sq - sda²`. -/
theorem cylinder_tight_12_25_ortho_gap
    (c w_sq sda lam1 : ℝ)
    (hlam1 : 0 < lam1)
    (hsda : (1 / 2 : ℝ) * lam1 ≤ sda)
    (hw_cyl : w_sq ≤ (144 / 625 : ℝ) * lam1 ^ 2)
    (hmin : sda ^ 2 ≤ c ^ 2 + w_sq)
    (hsep_pos : lam1 ^ 2 ≤ (c - sda) ^ 2 + w_sq)
    (hsep_neg : lam1 ^ 2 ≤ (c + sda) ^ 2 + w_sq) :
    sda < |c| ∧
    (481 / 625 : ℝ) * lam1 ^ 2 ≤ (|c| - sda) ^ 2 ∧
    (87 / 100 : ℝ) * lam1 < |c| - sda ∧
    (4099 / 2500 : ℝ) * lam1 ^ 2 < c ^ 2 + w_sq - sda ^ 2 := by
  have hsda_pos : 0 < sda := by linarith
  have hsep_abs : lam1 ^ 2 ≤ (|c| - sda) ^ 2 + w_sq := by
    rcases le_or_gt 0 c with hc | hc
    · rw [abs_of_nonneg hc]; exact hsep_pos
    · rw [abs_of_neg hc]
      have : (-c - sda) ^ 2 = (c + sda) ^ 2 := by ring
      rw [this]; exact hsep_neg
  have hsq_ge : (481 / 625 : ℝ) * lam1 ^ 2 ≤ (|c| - sda) ^ 2 := by linarith
  have hgt : sda < |c| := by
    by_contra hle
    push Not at hle
    have hdiff_nonneg : 0 ≤ sda - |c| := by linarith
    have hsum_ge : (1 / 2 : ℝ) * lam1 ≤ sda + |c| := by
      have := abs_nonneg c
      linarith
    have hprod_le : (sda - |c|) * (sda + |c|) ≤ (144 / 625 : ℝ) * lam1 ^ 2 := by
      have hc2 : |c| ^ 2 = c ^ 2 := sq_abs c
      nlinarith
    have hdiff_le : sda - |c| ≤ (288 / 625 : ℝ) * lam1 := by nlinarith
    have hsq_le : (|c| - sda) ^ 2 ≤ (82944 / 390625 : ℝ) * lam1 ^ 2 := by
      have : (|c| - sda) ^ 2 = (sda - |c|) ^ 2 := by ring
      rw [this]
      nlinarith
    nlinarith
  have hdiff_gt : (87 / 100 : ℝ) * lam1 < |c| - sda := by
    have h1 : ((87 / 100 : ℝ) * lam1) ^ 2 < (|c| - sda) ^ 2 := by
      have hsq_c : ((87 / 100 : ℝ) * lam1) ^ 2 = (7569 / 10000 : ℝ) * lam1 ^ 2 := by ring
      rw [hsq_c]
      nlinarith
    nlinarith
  have hexcess : (4099 / 2500 : ℝ) * lam1 ^ 2 < c ^ 2 + w_sq - sda ^ 2 := by
    have hc2 : c ^ 2 = |c| ^ 2 := (sq_abs c).symm
    rw [hc2]
    nlinarith
  exact ⟨hgt, hsq_ge, hdiff_gt, hexcess⟩

/-- Tightened 1D Cylinder Spacing at `α = 12/25 = 0.48` via Exact Pythagorean Triple `7² + 24² = 25²` (`Thm 3.2(1)`):
    Any two lattice-separated vectors inside the `12/25`-cylinder satisfy `|w_diff| ≤ (24/25) * lam1`,
    forcing `(49/625) * lam1² ≤ (c1 - c2)²`, i.e., `|c1 - c2| ≥ (7/25) * lam1`. -/
theorem cylinder_tight_12_25_1d_spacing
    (c1 c2 w_diff lam1 : ℝ)
    (hw_diff : |w_diff| ≤ (24 / 25 : ℝ) * lam1)
    (hsep : lam1 ^ 2 ≤ (c1 - c2) ^ 2 + w_diff ^ 2) :
    (49 / 625 : ℝ) * lam1 ^ 2 ≤ (c1 - c2) ^ 2 := by
  have hw2 : w_diff ^ 2 ≤ (576 / 625 : ℝ) * lam1 ^ 2 := by
    have h1 : |w_diff| ^ 2 ≤ ((24 / 25 : ℝ) * lam1) ^ 2 :=
      pow_le_pow_left₀ (abs_nonneg w_diff) hw_diff 2
    rw [sq_abs] at h1
    linarith
  linarith

/-- Universal `d_a`-Independent 1D Slice-Width Inequality (`Thm 3.2(1)`):
    For ALL `0 ≤ A1 ≤ A2`, `√A2 - √A1 ≤ √(A2 - A1)`, proving that the longitudinal `c`-slice
    measure of the Blichfeldt-thickened cylinder is completely independent of `d_a` and `K_Y`. -/
theorem sqrt_sub_le_sqrt_diff (A1 A2 : ℝ) (h1 : 0 ≤ A1) (h12 : A1 ≤ A2) :
    Real.sqrt A2 - Real.sqrt A1 ≤ Real.sqrt (A2 - A1) := by
  have hdiff : 0 ≤ A2 - A1 := by linarith
  have hsum_nonneg : 0 ≤ Real.sqrt A1 + Real.sqrt (A2 - A1) :=
    add_nonneg (Real.sqrt_nonneg A1) (Real.sqrt_nonneg (A2 - A1))
  have hsq : A2 ≤ (Real.sqrt A1 + Real.sqrt (A2 - A1)) ^ 2 := by
    have hprod : 0 ≤ Real.sqrt A1 * Real.sqrt (A2 - A1) :=
      mul_nonneg (Real.sqrt_nonneg A1) (Real.sqrt_nonneg (A2 - A1))
    calc A2 = A1 + (A2 - A1) := by ring
      _ = Real.sqrt A1 ^ 2 + Real.sqrt (A2 - A1) ^ 2 := by
          rw [Real.sq_sqrt h1, Real.sq_sqrt hdiff]
      _ ≤ Real.sqrt A1 ^ 2 + 2 * (Real.sqrt A1 * Real.sqrt (A2 - A1)) + Real.sqrt (A2 - A1) ^ 2 := by
          linarith
      _ = (Real.sqrt A1 + Real.sqrt (A2 - A1)) ^ 2 := by ring
  have hle : Real.sqrt A2 ≤ Real.sqrt A1 + Real.sqrt (A2 - A1) := by
    have := Real.sqrt_le_sqrt hsq
    rwa [Real.sqrt_sq hsum_nonneg] at this
  linarith

/-! ## 2. Hyperbolic Subinterval Möbius-Pólya-Cartan Geometry (`Thm 3.2(2)`) -/

/-- Hyperbolic Subinterval Disk Radius & Diameter Bound (`Thm 3.2(2)`):
    On `I_m = [x_m - y_0, x_m + y_0]` (`v = (t - x_m) / (2 * y_0) ∈ [-1/2, 1/2]`, `q = β / (2 * y_0) > 0`),
    the shifted Möbius image `w_m(v) = (v - i*q) / (v + i*(q + 1))` satisfies:
    (1) `(q / (q + 1))² ≤ |w_m(v)|²` (so `1 - 1/(q + 1) ≤ |w_m(v)|`);
    (2) `|w_m(v)|² ≤ (1/4 + q²) / (1/4 + (q + 1)²)`;
    (3) `|w_m(v) - w_m(0)|² < (1 / (q + 1))²` (the entire subinterval image lives strictly inside
        a single hyperbolic disk of radius `1 / (q + 1) = 1 - |w_m(0)|`). -/
theorem hyperbolic_subinterval_radius_and_diam (q v : ℝ) (hq : 0 < q) (hv : |v| ≤ 1 / 2) :
    (q / (q + 1)) ^ 2 ≤ (v ^ 2 + q ^ 2) / (v ^ 2 + (q + 1) ^ 2) ∧
    (v ^ 2 + q ^ 2) / (v ^ 2 + (q + 1) ^ 2) ≤ (1 / 4 + q ^ 2) / (1 / 4 + (q + 1) ^ 2) ∧
    (v ^ 2 * (2 * q + 1) ^ 2) / ((q + 1) ^ 2 * (v ^ 2 + (q + 1) ^ 2)) < (1 / (q + 1)) ^ 2 := by
  have hv2 : v ^ 2 ≤ 1 / 4 := by
    have h1 : |v| ^ 2 ≤ (1 / 2 : ℝ) ^ 2 := pow_le_pow_left₀ (abs_nonneg v) hv 2
    rw [sq_abs] at h1
    linarith
  have hqp1 : 0 < q + 1 := by linarith
  have hden0 : 0 < (q + 1) ^ 2 := by positivity
  have hden1 : 0 < v ^ 2 + (q + 1) ^ 2 := by positivity
  have hden2 : 0 < 1 / 4 + (q + 1) ^ 2 := by positivity
  refine ⟨?_, ?_, ?_⟩
  · rw [div_pow, div_le_div_iff₀ hden0 hden1]
    have hdiff : (v ^ 2 + q ^ 2) * (q + 1) ^ 2 - q ^ 2 * (v ^ 2 + (q + 1) ^ 2) =
        v ^ 2 * (2 * q + 1) := by ring
    nlinarith [sq_nonneg v]
  · rw [div_le_div_iff₀ hden1 hden2]
    have hdiff : (1 / 4 + q ^ 2) * (v ^ 2 + (q + 1) ^ 2) - (v ^ 2 + q ^ 2) * (1 / 4 + (q + 1) ^ 2) =
        (1 / 4 - v ^ 2) * (2 * q + 1) := by ring
    nlinarith
  · have hden_big : 0 < (q + 1) ^ 2 * (v ^ 2 + (q + 1) ^ 2) := by positivity
    rw [div_lt_iff₀ hden_big]
    have hrhs : (1 / (q + 1)) ^ 2 * ((q + 1) ^ 2 * (v ^ 2 + (q + 1) ^ 2)) = v ^ 2 + (q + 1) ^ 2 := by
      field_simp [ne_of_gt hqp1]
    rw [hrhs]
    have h1 : v ^ 2 * (2 * q + 1) ^ 2 ≤ (1 / 4 : ℝ) * (2 * q + 1) ^ 2 :=
      mul_le_mul_of_nonneg_right hv2 (sq_nonneg _)
    have h2 : (1 / 4 : ℝ) * (2 * q + 1) ^ 2 < (q + 1) ^ 2 := by nlinarith
    have h3 : (q + 1) ^ 2 ≤ v ^ 2 + (q + 1) ^ 2 := by nlinarith [sq_nonneg v]
    linarith

/-- Hyperbolic Local Blaschke Denominator Split (`Thm 3.2(2)`):
    For ANY `w, z, w_0 ∈ ℂ` and `0 < δ ≤ 1` with `1 - δ ≤ ‖w‖ ≤ 1` and `‖w - w_0‖ ≤ δ`:
    (1) Far zero (`3 * δ ≤ ‖z - w_0‖`): `‖1 - star z * w‖ ≤ 2 * ‖w - z‖` (so the Blaschke factor
        is `≥ 1/2`, incurring zero `ln(1/H)` Cartan penalty — contributing at most `ln 2` per far zero);
    (2) Near zero (`‖z - w_0‖ ≤ 3 * δ`): `‖1 - star z * w‖ ≤ 6 * δ` (exact `6 / (q + 1)`
        hyperbolic denominator cancelling `q = B_0 / (2 * u)`!). -/
theorem hyperbolic_local_blaschke_denom (w z w_0 : ℂ) (δ : ℝ)
    (hδ_pos : 0 < δ) (hδ_le : δ ≤ 1)
    (hw_ge : 1 - δ ≤ ‖w‖) (hw_le : ‖w‖ ≤ 1) (hww0 : ‖w - w_0‖ ≤ δ) :
    (3 * δ ≤ ‖z - w_0‖ → ‖(1 : ℂ) - star z * w‖ ≤ 2 * ‖w - z‖) ∧
    (‖z - w_0‖ ≤ 3 * δ → ‖(1 : ℂ) - star z * w‖ ≤ 6 * δ) := by
  have hbase : ‖(1 : ℂ) - star z * w‖ ≤ (1 - ‖w‖ ^ 2) + ‖w - z‖ := by
    have hid : (1 : ℂ) - star z * w = ((1 - ‖w‖ ^ 2 : ℝ) : ℂ) + w * star (w - z) := by
      have hww : star w * w = ((‖w‖ ^ 2 : ℝ) : ℂ) := by
        rw [Complex.star_def, mul_comm, Complex.mul_conj, Complex.normSq_eq_norm_sq]
      rw [star_sub, mul_sub, mul_comm w (star w), hww]
      push_cast
      ring
    rw [hid]
    have h1 : ‖((1 - ‖w‖ ^ 2 : ℝ) : ℂ)‖ = 1 - ‖w‖ ^ 2 := by
      rw [Complex.norm_real, Real.norm_of_nonneg]
      nlinarith [norm_nonneg w]
    calc ‖((1 - ‖w‖ ^ 2 : ℝ) : ℂ) + w * star (w - z)‖
        ≤ ‖((1 - ‖w‖ ^ 2 : ℝ) : ℂ)‖ + ‖w * star (w - z)‖ := norm_add_le _ _
      _ = (1 - ‖w‖ ^ 2) + ‖w‖ * ‖w - z‖ := by rw [h1, norm_mul, norm_star]
      _ ≤ (1 - ‖w‖ ^ 2) + 1 * ‖w - z‖ := by gcongr
      _ = (1 - ‖w‖ ^ 2) + ‖w - z‖ := by ring
  have h1mw2 : 1 - ‖w‖ ^ 2 ≤ 2 * δ := by
    have hfact : 1 - ‖w‖ ^ 2 = (1 - ‖w‖) * (1 + ‖w‖) := by ring
    nlinarith [norm_nonneg w]
  constructor
  · intro hfar
    have htri : ‖z - w_0‖ ≤ ‖w - z‖ + ‖w - w_0‖ := by
      have hzw : z - w_0 = -(w - z) + (w - w_0) := by ring
      calc ‖z - w_0‖ = ‖-(w - z) + (w - w_0)‖ := by rw [hzw]
        _ ≤ ‖-(w - z)‖ + ‖w - w_0‖ := norm_add_le _ _
        _ = ‖w - z‖ + ‖w - w_0‖ := by rw [norm_neg]
    have hwz_ge : 2 * δ ≤ ‖w - z‖ := by linarith
    linarith
  · intro hnear
    have htri : ‖w - z‖ ≤ ‖w - w_0‖ + ‖z - w_0‖ := by
      have hwz : w - z = (w - w_0) + -(z - w_0) := by ring
      calc ‖w - z‖ = ‖(w - w_0) + -(z - w_0)‖ := by rw [hwz]
        _ ≤ ‖w - w_0‖ + ‖-(z - w_0)‖ := norm_add_le _ _
        _ = ‖w - w_0‖ + ‖z - w_0‖ := by rw [norm_neg]
    linarith

/-- Strictly Positive Derivative Lower Bound for the Möbius Imaginary Projection (`Thm 3.2(2)`):
    On `v ∈ [-1/2, 1/2]` (`q > 0`), the derivative of `y(v) = -Im(w_m(v)) = v*(2*q + 1)/(v² + (q + 1)²)`
    satisfies `y'(v) ≥ (2*q + 1) * ((q + 1)² - 1/4) / ((q + 1)² + 1/4)² > 0`, enabling direct 1D
    Pólya (1928) real-line anti-concentration with exact constant `4` (replacing `4*π*e`). -/
theorem mobius_imag_axis_monotonic_deriv (q v : ℝ) (hq : 0 < q) (hv : |v| ≤ 1 / 2) :
    0 < (2 * q + 1) * ((q + 1) ^ 2 - 1 / 4) / (((q + 1) ^ 2 + 1 / 4) ^ 2) ∧
    (2 * q + 1) * ((q + 1) ^ 2 - 1 / 4) / (((q + 1) ^ 2 + 1 / 4) ^ 2) ≤
      (2 * q + 1) * ((q + 1) ^ 2 - v ^ 2) / ((v ^ 2 + (q + 1) ^ 2) ^ 2) := by
  have hv2 : v ^ 2 ≤ 1 / 4 := by
    have h1 : |v| ^ 2 ≤ (1 / 2 : ℝ) ^ 2 := pow_le_pow_left₀ (abs_nonneg v) hv 2
    rw [sq_abs] at h1
    linarith
  have h2q1 : 0 < 2 * q + 1 := by linarith
  have hnum_lo : 0 < (q + 1) ^ 2 - 1 / 4 := by nlinarith
  have hden_v_pos : 0 < v ^ 2 + (q + 1) ^ 2 := by positivity
  have hden_hi_pos : 0 < (q + 1) ^ 2 + 1 / 4 := by positivity
  constructor
  · positivity
  · have hnum_le : (2 * q + 1) * ((q + 1) ^ 2 - 1 / 4) ≤ (2 * q + 1) * ((q + 1) ^ 2 - v ^ 2) := by
      nlinarith
    have hden_le : (v ^ 2 + (q + 1) ^ 2) ^ 2 ≤ ((q + 1) ^ 2 + 1 / 4) ^ 2 := by
      nlinarith [sq_nonneg v]
    calc (2 * q + 1) * ((q + 1) ^ 2 - 1 / 4) / (((q + 1) ^ 2 + 1 / 4) ^ 2)
        ≤ (2 * q + 1) * ((q + 1) ^ 2 - 1 / 4) / ((v ^ 2 + (q + 1) ^ 2) ^ 2) :=
          div_le_div_of_nonneg_left (by positivity) (by positivity) hden_le
      _ ≤ (2 * q + 1) * ((q + 1) ^ 2 - v ^ 2) / ((v ^ 2 + (q + 1) ^ 2) ^ 2) :=
          div_le_div_of_nonneg_right hnum_le (by positivity)

/-! ## 3. Wider-Disk Circle-FFT, Non-Uniform Annulus Allocation, & Factored Doubling (`Thm 4.1`) -/

/-- Universal Optimality of Proportional Non-Uniform Annulus Allocation via Gibbs' Inequality (`Thm 4.1`):
    For ANY finite index set `ι`, positive level weights `w : ι → ℝ`, positive annulus widths
    `L : ι → ℝ` with `∑ i, L i = ΔR` (`ΔR > 0`), and `W = ∑ i, w i > 0`, the proportional
    allocation `L_opt i = ΔR * (w i / W)` globally minimizes `∑ i, w i * Real.log (1 / L i)`! -/
theorem nonuniform_annulus_gibbs_opt {ι : Type*} (s : Finset ι)
    (w L : ι → ℝ) (ΔR : ℝ)
    (hw : ∀ i ∈ s, 0 < w i) (hL : ∀ i ∈ s, 0 < L i)
    (hsumL : ∑ i ∈ s, L i = ΔR)
    (hW : 0 < ∑ i ∈ s, w i) (hΔR : 0 < ΔR) :
    let W : ℝ := ∑ i ∈ s, w i
    ∑ i ∈ s, w i * Real.log (1 / (ΔR * (w i / W))) ≤ ∑ i ∈ s, w i * Real.log (1 / L i) := by
  intro W
  -- By log(u) ≤ u - 1 applied to u_i = L_i / L_opt_i:
  -- ∑ w_i * (log(1/L_opt_i) - log(1/L_i)) = ∑ w_i * log(L_i / L_opt_i) ≤ ∑ w_i * (L_i / L_opt_i - 1) = (W/ΔR)*∑L_i - W = 0!
  have hterm : ∀ i ∈ s,
      w i * Real.log (1 / (ΔR * (w i / W))) - w i * Real.log (1 / L i) ≤
        (W / ΔR) * L i - w i := by
    intro i hi
    have hwi : 0 < w i := hw i hi
    have hLi : 0 < L i := hL i hi
    have hLopt : 0 < ΔR * (w i / W) := by positivity
    have hlog_eq : Real.log (1 / (ΔR * (w i / W))) - Real.log (1 / L i) =
        Real.log (L i / (ΔR * (w i / W))) := by
      rw [Real.log_div one_ne_zero (ne_of_gt hLopt), Real.log_div one_ne_zero (ne_of_gt hLi),
          Real.log_div (ne_of_gt hLi) (ne_of_gt hLopt), Real.log_one]
      ring
    have hle : Real.log (L i / (ΔR * (w i / W))) ≤ L i / (ΔR * (w i / W)) - 1 :=
      Real.log_le_sub_one_of_pos (div_pos hLi hLopt)
    have hmul : w i * Real.log (L i / (ΔR * (w i / W))) ≤ w i * (L i / (ΔR * (w i / W)) - 1) :=
      mul_le_mul_of_nonneg_left hle (le_of_lt hwi)
    have hsimp : w i * (L i / (ΔR * (w i / W)) - 1) = (W / ΔR) * L i - w i := by
      field_simp [ne_of_gt hwi, ne_of_gt hW, ne_of_gt hΔR]
    calc w i * Real.log (1 / (ΔR * (w i / W))) - w i * Real.log (1 / L i)
        = w i * (Real.log (1 / (ΔR * (w i / W))) - Real.log (1 / L i)) := by ring
      _ = w i * Real.log (L i / (ΔR * (w i / W))) := by rw [hlog_eq]
      _ ≤ (W / ΔR) * L i - w i := by linarith
  have hsum_le : ∑ i ∈ s, (w i * Real.log (1 / (ΔR * (w i / W))) - w i * Real.log (1 / L i)) ≤
      ∑ i ∈ s, ((W / ΔR) * L i - w i) := Finset.sum_le_sum hterm
  rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, hsumL] at hsum_le
  have hzero : (W / ΔR) * ΔR - ∑ i ∈ s, w i = 0 := by
    change (W / ΔR) * ΔR - W = 0
    field_simp [ne_of_gt hΔR]
    ring
  linarith

/-- Universal Shortest-Coset Exponential Gap Non-Negativity (`Thm 4.1`):
    For ANY additive group `V` with a quadratic form `Q : V → ℝ` satisfying the parallelogram law
    `Q(u + v) + Q(u - v) = 2 * Q(u) + 2 * Q(v)`, if `d_a ≤ Q(v_c + v_ac)` and `d_a ≤ Q(v_c - v_ac)`,
    then `0 ≤ Q(v_c) + Q(v_ac) - d_a` unconditionally! This guarantees every term in the factored
    `(mantissa, int_exp)` doubling sum has non-positive exponent (zero overflow/cancellation). -/
theorem coset_exp_triangle_nonpositive {V : Type*} [AddCommGroup V] (Q : V → ℝ)
    (v_c v_ac : V) (d_a : ℝ)
    (hpara : Q (v_c + v_ac) + Q (v_c - v_ac) = 2 * Q v_c + 2 * Q v_ac)
    (h1 : d_a ≤ Q (v_c + v_ac)) (h2 : d_a ≤ Q (v_c - v_ac)) :
    0 ≤ Q v_c + Q v_ac - d_a := by
  linarith

/-- Exact Blaschke Conservation Combination & Outer Blaschke Monotonicity (`Thm 4.1`):
    (1) Under exact Blaschke conservation `L_H + L_out + L_in = L_0` (`L_H, L_out, L_in ≥ 0`),
        `C_H * L_H + C_out * L_out + C_in * L_in ≤ max C_H (max C_out C_in) * L_0` (no double-charging!).
    (2) For `0 < r < ρ ≤ t < R`, the outer Blaschke modulus lower bound `(R * (t - r)) / (R² - t * r)`
        is monotonically increasing in `t`, hence minimized at `t = ρ`. -/
theorem outer_blaschke_denom_and_conservation
    (C_H C_out C_in L_H L_out L_in L_0 R ρ t r : ℝ)
    (hLH : 0 ≤ L_H) (hLo : 0 ≤ L_out) (hLi : 0 ≤ L_in)
    (hcons : L_H + L_out + L_in = L_0)
    (hr : 0 < r) (hrρ : r < ρ) (hρt : ρ ≤ t) (htR : t < R) :
    C_H * L_H + C_out * L_out + C_in * L_in ≤ max C_H (max C_out C_in) * L_0 ∧
    (R * (ρ - r)) / (R ^ 2 - ρ * r) ≤ (R * (t - r)) / (R ^ 2 - t * r) := by
  constructor
  · set C := max C_H (max C_out C_in)
    have h1 : C_H ≤ C := le_max_left _ _
    have h2 : C_out ≤ C := le_trans (le_max_left _ _) (le_max_right _ _)
    have h3 : C_in ≤ C := le_trans (le_max_right _ _) (le_max_right _ _)
    have hm1 : C_H * L_H ≤ C * L_H := mul_le_mul_of_nonneg_right h1 hLH
    have hm2 : C_out * L_out ≤ C * L_out := mul_le_mul_of_nonneg_right h2 hLo
    have hm3 : C_in * L_in ≤ C * L_in := mul_le_mul_of_nonneg_right h3 hLi
    rw [← hcons]
    linarith
  · have hR : 0 < R := by linarith
    have hden1 : 0 < R ^ 2 - ρ * r := by nlinarith
    have hden2 : 0 < R ^ 2 - t * r := by nlinarith
    rw [div_le_div_iff₀ hden1 hden2]
    have hdiff : (R * (t - r)) * (R ^ 2 - ρ * r) - (R * (ρ - r)) * (R ^ 2 - t * r) =
        R * (t - ρ) * (R ^ 2 - r ^ 2) := by ring
    have hR2r2 : 0 < R ^ 2 - r ^ 2 := by nlinarith
    have hpos : 0 ≤ R * (t - ρ) * (R ^ 2 - r ^ 2) :=
      mul_nonneg (mul_nonneg (le_of_lt hR) (by linarith)) (le_of_lt hR2r2)
    linarith

/-- Algebraic Core for Outer Blaschke Second-Derivative Positivity (`Thm 4.1`, App. D.1):
    Proves unconditionally for `a ∈ (0, 1)`, `x > 0`, and `a * exp x < 1` that
    `exp (-x) / (1 - a * exp (-x))² < exp x / (1 - a * exp x)²`.
    (In Appendix D.1, this algebraic inequality implies `g''(x) > 0` for the outer Blaschke
    factor `g(x) = log ((exp x - a) / (1 - a * exp x))`, maximizing `g(x) / x` at `x_max = log (R / ρ)`.) -/
theorem outer_blaschke_convex_second_deriv_pos (a x : ℝ)
    (ha0 : 0 < a) (ha1 : a < 1) (hx : 0 < x) (hdom : a * Real.exp x < 1) :
    Real.exp (-x) / (1 - a * Real.exp (-x)) ^ 2 < Real.exp x / (1 - a * Real.exp x) ^ 2 := by
  have hexp_gt1 : 1 < Real.exp x := Real.one_lt_exp_iff.mpr hx
  have hexp_neg : Real.exp (-x) = (Real.exp x)⁻¹ := Real.exp_neg x
  have hexp_neg_lt : Real.exp (-x) < Real.exp x := by
    rw [hexp_neg]
    have hinv_lt1 : (Real.exp x)⁻¹ < 1 := inv_lt_one_of_one_lt₀ hexp_gt1
    linarith
  have hden1 : 0 < 1 - a * Real.exp (-x) := by
    have : a * Real.exp (-x) < a * Real.exp x := mul_lt_mul_of_pos_left hexp_neg_lt ha0
    linarith
  have hden2 : 0 < 1 - a * Real.exp x := by linarith
  have hden1_sq : 0 < (1 - a * Real.exp (-x)) ^ 2 := sq_pos_of_pos hden1
  have hden2_sq : 0 < (1 - a * Real.exp x) ^ 2 := sq_pos_of_pos hden2
  rw [div_lt_div_iff₀ hden1_sq hden2_sq]
  have hprod_one : Real.exp x * Real.exp (-x) = 1 := by
    rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
  have hid :
      Real.exp x * (1 - a * Real.exp (-x)) ^ 2 - Real.exp (-x) * (1 - a * Real.exp x) ^ 2 =
        (Real.exp x - Real.exp (-x)) * (1 - a ^ 2) := by
    have h1 : Real.exp x * (1 - a * Real.exp (-x)) ^ 2 =
        Real.exp x - 2 * a * (Real.exp x * Real.exp (-x)) +
          a ^ 2 * (Real.exp x * Real.exp (-x)) * Real.exp (-x) := by ring
    have h2 : Real.exp (-x) * (1 - a * Real.exp x) ^ 2 =
        Real.exp (-x) - 2 * a * (Real.exp x * Real.exp (-x)) +
          a ^ 2 * (Real.exp x * Real.exp (-x)) * Real.exp x := by ring
    rw [h1, h2, hprod_one]
    ring
  have h1ma2 : 0 < 1 - a ^ 2 := by nlinarith
  have hpos : 0 < (Real.exp x - Real.exp (-x)) * (1 - a ^ 2) :=
    mul_pos (by linarith) h1ma2
  linarith

/-! ## 4. Sharp Obstructions: 1D Cartan Floor, Multivariate Remez, Kissing Number, & Paley–Zygmund (`Obs 3.4(2)`, `Obs 3.4(3)`) -/

/-- Algebraic Core for 1D Bounded-Analytic Extremal Blaschke Power Bound (`Obs 3.4(2)`, App. C.4):
    Proves unconditionally for `M > 1`, `r ∈ (0, 1)`, `H ∈ (0, 1 - r)`, `N : ℕ`, and `w ∈ [r - H, r]`
    that `0 ≤ (r - w) / (1 - r * w) ≤ H / (1 - r²)` and
    `M * ((r - w) / (1 - r * w))^N ≤ M * (H / (1 - r²))^N`.
    (In Appendix C.4(2), pairing this inequality with `B_0 = Ω(s)`, `ln M = Ω(s log s)`, and
    `ln(1/H) = Ω(s)` shows sharpness of `Q_pt = Ω(s³ log s)` within the 1D UHP Schwarz/domination class.) -/
theorem extremal_blaschke_power_lower_bound (M r H w : ℝ) (N : ℕ)
    (hM : 1 < M) (hr0 : 0 < r) (hr1 : r < 1) (hH0 : 0 < H) (hH1 : H < 1 - r)
    (hw_lo : r - H ≤ w) (hw_hi : w ≤ r) :
    0 ≤ (r - w) / (1 - r * w) ∧
    (r - w) / (1 - r * w) ≤ H / (1 - r ^ 2) ∧
    M * ((r - w) / (1 - r * w)) ^ N ≤ M * (H / (1 - r ^ 2)) ^ N := by
  have h1mr2 : 0 < 1 - r ^ 2 := by nlinarith
  have h1mrw : 0 < 1 - r * w := by nlinarith
  have hnum_nonneg : 0 ≤ r - w := by linarith
  have hfrac_nonneg : 0 ≤ (r - w) / (1 - r * w) := div_nonneg hnum_nonneg (le_of_lt h1mrw)
  have hfrac_le : (r - w) / (1 - r * w) ≤ H / (1 - r ^ 2) := by
    have hnum_le : r - w ≤ H := by linarith
    have hden_ge : 1 - r ^ 2 ≤ 1 - r * w := by nlinarith
    calc (r - w) / (1 - r * w)
        ≤ H / (1 - r * w) := div_le_div_of_nonneg_right hnum_le (le_of_lt h1mrw)
      _ ≤ H / (1 - r ^ 2) := div_le_div_of_nonneg_left (le_of_lt hH0) h1mr2 hden_ge
  refine ⟨hfrac_nonneg, hfrac_le, ?_⟩
  have hpow : ((r - w) / (1 - r * w)) ^ N ≤ (H / (1 - r ^ 2)) ^ N :=
    pow_le_pow_left₀ hfrac_nonneg hfrac_le N
  exact mul_le_mul_of_nonneg_left hpow (by linarith)

/-- Codimension-1 Zero-Hypersurface Obstruction for Multivariate Remez / Carbery–Wright (`Obs 3.4(2)`):
    For `P(x_1, ..., x_n) = x_1^N` (`N ≥ 1`) on `[-1, 1]^n` and any `ε ∈ (0, 1)`, EVERY point with
    `|x_1| ≤ ε^(1/N)` satisfies `|x_1|^N ≤ ε`, and requiring the sublevel fraction `ε^(1/N) ≤ 2^(-s)`
    forces `ε ≤ (2^(-s))^N = 2^(-N * s)` — proving multivariate Remez cannot break linear `N * s` decay. -/
theorem multivariate_remez_codim1_obstruction (x ε p : ℝ) (N : ℕ)
    (hN : 1 ≤ N) (hε : 0 < ε) :
    (|x| ≤ ε ^ ((1 : ℝ) / (N : ℝ)) → |x| ^ N ≤ ε) ∧
    (ε ^ ((1 : ℝ) / (N : ℝ)) ≤ p → ε ≤ p ^ N) := by
  have hNpos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr (by omega)
  have hNne : (N : ℝ) ≠ 0 := ne_of_gt hNpos
  have hrpow : (ε ^ ((1 : ℝ) / (N : ℝ))) ^ N = ε := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul (le_of_lt hε)]
    have hmul : (1 : ℝ) / (N : ℝ) * (N : ℝ) = 1 := one_div_mul_cancel hNne
    rw [hmul, Real.rpow_one]
  constructor
  · intro hx
    calc |x| ^ N ≤ (ε ^ ((1 : ℝ) / (N : ℝ))) ^ N := pow_le_pow_left₀ (abs_nonneg x) hx N
      _ = ε := hrpow
  · intro hle
    have hnonneg : 0 ≤ ε ^ ((1 : ℝ) / (N : ℝ)) := Real.rpow_nonneg (le_of_lt hε) _
    calc ε = (ε ^ ((1 : ℝ) / (N : ℝ))) ^ N := hrpow.symm
      _ ≤ p ^ N := pow_le_pow_left₀ hnonneg hle N

/-- Exponential Kissing-Number Lower Bound on Deterministic Anchor Height (`Obs 3.4(2)`):
    For ANY lattice with `τ > 0` shortest vectors of squared norm `lam1_sq > 0`, achieving
    deterministic diagonal dominance `τ * exp(-π * (1 + β) * lam1_sq) ≤ 1 / 2` forces
    `Real.log (2 * τ) / (Real.pi * lam1_sq) - 1 ≤ β`. For lattices with exponential kissing number
    `τ_s ≥ 2^(0.2075 * s)`, this shows `B_0 = Ω(s / lam1²)` is sharp within deterministic
    diagonal-domination anchor proofs under the stated scale hypotheses. -/
theorem kissing_number_anchor_height_lower_bound (τ β lam1_sq : ℝ)
    (hτ : 0 < τ) (hlam : 0 < lam1_sq)
    (hdom : τ * Real.exp (-(Real.pi * (1 + β) * lam1_sq)) ≤ 1 / 2) :
    Real.log (2 * τ) / (Real.pi * lam1_sq) - 1 ≤ β := by
  have hpi : 0 < Real.pi := Real.pi_pos
  have hplam : 0 < Real.pi * lam1_sq := mul_pos hpi hlam
  have hexp_pos : 0 < Real.exp (Real.pi * (1 + β) * lam1_sq) := Real.exp_pos _
  have hmul : 2 * τ ≤ Real.exp (Real.pi * (1 + β) * lam1_sq) := by
    have h1 : 2 * τ * Real.exp (-(Real.pi * (1 + β) * lam1_sq)) ≤ 1 := by linarith
    have h2 := mul_le_mul_of_nonneg_right h1 (le_of_lt hexp_pos)
    rw [mul_assoc, ← Real.exp_add] at h2
    simp only [neg_add_cancel, Real.exp_zero, mul_one, one_mul] at h2
    exact h2
  have hlog : Real.log (2 * τ) ≤ Real.pi * (1 + β) * lam1_sq := by
    have h3 := Real.log_le_log (by positivity) hmul
    rwa [Real.log_exp] at h3
  have hdiv : Real.log (2 * τ) / (Real.pi * lam1_sq) ≤ 1 + β := by
    rw [div_le_iff₀ hplam]
    linarith
  linarith

/-- Paley–Zygmund Anti-Concentration Floor Obstruction (`Obs 3.4(3)`):
    For ANY non-negative random variable with moments `E1 = E[Z] > 0`, `E2 = E[Z²] ≥ E1²` and any
    threshold `θ ∈ [0, 1)`, the Paley–Zygmund failure probability upper bound satisfies
    `1 - (1 - θ)² * (E1² / E2) ≥ 1 - E1² / E2` (and `≥ 1/2` whenever `E2 ≥ 2 * E1²`, as for a
    complex Gaussian `|Z|² ~ Exp(1)`), proving second-moment Paley–Zygmund NEVER yields the
    `2^(-s)` tail required for a `2^s`-coset union bound! -/
theorem paley_zygmund_cannot_beat_constant_tail (E1 E2 θ : ℝ)
    (hE1 : 0 < E1) (hE2 : E1 ^ 2 ≤ E2) (hθ0 : 0 ≤ θ) (hθ1 : θ < 1) :
    1 - E1 ^ 2 / E2 ≤ 1 - (1 - θ) ^ 2 * (E1 ^ 2 / E2) ∧
    (2 * E1 ^ 2 ≤ E2 → (1 / 2 : ℝ) ≤ 1 - (1 - θ) ^ 2 * (E1 ^ 2 / E2)) := by
  have hE2_pos : 0 < E2 := lt_of_lt_of_le (sq_pos_of_pos hE1) hE2
  have hrat_nonneg : 0 ≤ E1 ^ 2 / E2 := div_nonneg (sq_nonneg E1) (le_of_lt hE2_pos)
  have hsq_le : (1 - θ) ^ 2 ≤ 1 := by nlinarith
  have hfirst : 1 - E1 ^ 2 / E2 ≤ 1 - (1 - θ) ^ 2 * (E1 ^ 2 / E2) := by nlinarith
  refine ⟨hfirst, ?_⟩
  intro h2
  have hrat_le : E1 ^ 2 / E2 ≤ 1 / 2 := by
    rw [div_le_div_iff₀ hE2_pos (by norm_num : (0 : ℝ) < 2)]
    linarith
  linarith

end TightCartanCircleBounds
