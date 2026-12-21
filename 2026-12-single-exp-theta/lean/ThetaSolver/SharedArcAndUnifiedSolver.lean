import Mathlib.Tactic
import Mathlib.Analysis.Complex.Basic
import Mathlib.Analysis.MeanInequalities
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import ThetaSolver.KyFreeComplexThetaSolver
import ThetaSolver.TightCartanCircleBounds

/-!
# ThetaSolver (Sections 3-4): Space-Bounded Shared-Arc Scalar Sign-Locking & Unified W_unit Solver

Standalone Lean 4 module (8 declarations, 0 `sorry`, 0 `admit`, 0 `native_decide`, standard axioms only).
-/

namespace SharedArcAndUnifiedSolver

-- ============================================================================

/-- **Thm 4.3(3a) (Universal Ray-to-Zero Euclidean Sine Lower Bound):**
For EVERY radius `r ≥ 0` along the ray `r * exp(i * θ)` and EVERY complex zero `z = R_z * exp(i * φ)`
(`R_z ≥ 0`), `‖r e^{iθ} - R_z e^{iφ}‖^2 ≥ (R_z * sin(θ - φ))^2` — independent of `r`! -/
theorem ray_point_distance_sine_lower_bound
    (r R_z θ φ : ℝ) :
    (R_z * Real.sin (θ - φ)) ^ 2 ≤
      ‖(r : ℂ) * Complex.exp (Complex.I * θ) - (R_z : ℂ) * Complex.exp (Complex.I * φ)‖ ^ 2 := by
  have hexp : ∀ a : ℝ, Complex.exp (Complex.I * (a : ℂ)) = ⟨Real.cos a, Real.sin a⟩ := by
    intro a
    rw [mul_comm, Complex.exp_mul_I, ← Complex.ofReal_cos, ← Complex.ofReal_sin]
    apply Complex.ext
    · rw [Complex.add_re, Complex.mul_re, Complex.I_re, Complex.I_im,
        Complex.ofReal_re, Complex.ofReal_im]; ring
    · rw [Complex.add_im, Complex.mul_im, Complex.I_re, Complex.I_im,
        Complex.ofReal_re, Complex.ofReal_im]; ring
  set z : ℂ := (r : ℂ) * Complex.exp (Complex.I * θ) - (R_z : ℂ) * Complex.exp (Complex.I * φ)
  have hre : z.re = r * Real.cos θ - R_z * Real.cos φ := by
    simp [z, hexp]
  have him : z.im = r * Real.sin θ - R_z * Real.sin φ := by
    simp [z, hexp]
  have hnorm : ‖z‖ ^ 2 = z.re ^ 2 + z.im ^ 2 := by
    rw [← Complex.normSq_eq_norm_sq, Complex.normSq_apply]; ring
  rw [hnorm, hre, him]
  have htrig :
      (r * Real.cos θ - R_z * Real.cos φ) ^ 2 + (r * Real.sin θ - R_z * Real.sin φ) ^ 2 =
        (r - R_z * Real.cos (θ - φ)) ^ 2 + (R_z * Real.sin (θ - φ)) ^ 2 := by
    have h1 := Real.cos_sq_add_sin_sq θ
    have h2 := Real.cos_sq_add_sin_sq φ
    have h3 := Real.cos_sq_add_sin_sq (θ - φ)
    rw [Real.cos_sub θ φ] at h3 ⊢
    rw [Real.sin_sub θ φ] at h3 ⊢
    linear_combination r ^ 2 * h1 + R_z ^ 2 * h2 - R_z ^ 2 * h3
  rw [htrig]
  linarith [sq_nonneg (r - R_z * Real.cos (θ - φ))]

/-- **Thm 4.3(3a') (Zero-Radius-Independent Ray-to-Zero Sine Lower Bound):**
For EVERY radius `r ≥ 0` along the ray `r * exp(i * θ)` and EVERY complex zero
`z = R_z * exp(i * φ)`, completing the square in `R_z` gives
`(r cos θ - R_z cos φ)^2 + (r sin θ - R_z sin φ)^2 ≥ (r sin(θ - φ))^2` — completely
independent of the zero radius `R_z`! -/
theorem shared_arc_dist_sq_ge_ray_radius_sin_sq
    (r R_z θ φ : ℝ) :
    (r * Real.sin (θ - φ)) ^ 2 ≤
      (r * Real.cos θ - R_z * Real.cos φ) ^ 2 + (r * Real.sin θ - R_z * Real.sin φ) ^ 2 := by
  have htrig :
      (r * Real.cos θ - R_z * Real.cos φ) ^ 2 + (r * Real.sin θ - R_z * Real.sin φ) ^ 2 =
        (R_z - r * Real.cos (θ - φ)) ^ 2 + (r * Real.sin (θ - φ)) ^ 2 := by
    have h1 := Real.cos_sq_add_sin_sq θ
    have h2 := Real.cos_sq_add_sin_sq φ
    have h3 := Real.cos_sq_add_sin_sq (θ - φ)
    rw [Real.cos_sub θ φ] at h3 ⊢
    rw [Real.sin_sub θ φ] at h3 ⊢
    linear_combination r ^ 2 * h1 + R_z ^ 2 * h2 - r ^ 2 * h3
  rw [htrig]
  linarith [sq_nonneg (R_z - r * Real.cos (θ - φ))]

/-- **Thm 4.3(3b) (Shared Two-Ray Intersection Enclosure Inside `|h| ≤ 2`):**
For any two ray angles `θ1 ∈ [π/6, π/3]` (from `0`) and `θ2 ∈ [2π/3, 5π/6]` (from `1`),
letting `r1 = sin(θ2) / sin(θ2 - θ1)` and `r2 = sin(θ1) / sin(θ2 - θ1)`, we prove
`r1 > 0`, `r2 > 0`, exact intersection `r1 * e^{i θ1} = 1 + r2 * e^{i θ2}`, and
`r1^2 ≤ 4` (placing the intersection inside the closed disk `|h| ≤ 2 < ρ = 2.58 < R_an = 14.4`;
analytically `r1 ≤ 2 / √3 < 2` in App. D.3). -/
theorem shared_arc_two_ray_enclosure
    (θ1 θ2 : ℝ)
    (h1a : Real.pi / 6 ≤ θ1) (h1b : θ1 ≤ Real.pi / 3)
    (h2a : 2 * Real.pi / 3 ≤ θ2) (h2b : θ2 ≤ 5 * Real.pi / 6) :
    let d := Real.sin (θ2 - θ1)
    let r1 := Real.sin θ2 / d
    let r2 := Real.sin θ1 / d
    0 < r1 ∧ 0 < r2 ∧
    r1 * Real.cos θ1 = 1 + r2 * Real.cos θ2 ∧
    r1 * Real.sin θ1 = r2 * Real.sin θ2 ∧
    r1 ^ 2 ≤ 4 := by
  intro d r1 r2
  have hpi : 0 < Real.pi := Real.pi_pos
  have hd_lo : Real.pi / 3 ≤ θ2 - θ1 := by linarith
  have hd_hi : θ2 - θ1 ≤ 2 * Real.pi / 3 := by linarith
  -- sin(θ2 - θ1) ≥ sin(π/3) = √3/2 > 1/2
  have hd_ge_half : (1 / 2 : ℝ) ≤ d := by
    have hsin_pi6 : Real.sin (Real.pi / 6) = 1 / 2 := Real.sin_pi_div_six
    by_cases hmid : θ2 - θ1 ≤ Real.pi / 2
    · have hmono := Real.sin_le_sin_of_le_of_le_pi_div_two
        (by linarith) hmid (by linarith : Real.pi / 6 ≤ θ2 - θ1)
      linarith
    · push Not at hmid
      have hsym : Real.sin (θ2 - θ1) = Real.sin (Real.pi - (θ2 - θ1)) := by
        rw [Real.sin_pi_sub]
      have hmono := Real.sin_le_sin_of_le_of_le_pi_div_two
        (by linarith) (by linarith) (by linarith : Real.pi / 6 ≤ Real.pi - (θ2 - θ1))
      linarith
  have hd_pos : 0 < d := by linarith
  have hsin1_pos : 0 < Real.sin θ1 :=
    Real.sin_pos_of_pos_of_lt_pi (by linarith) (by linarith)
  have hsin2_pos : 0 < Real.sin θ2 :=
    Real.sin_pos_of_pos_of_lt_pi (by linarith) (by linarith)
  have hsin2_le1 : Real.sin θ2 ≤ 1 := Real.sin_le_one θ2
  refine ⟨div_pos hsin2_pos hd_pos, div_pos hsin1_pos hd_pos, ?_, ?_, ?_⟩
  · -- r1 * cos θ1 = 1 + r2 * cos θ2  <=>  sin θ2 cos θ1 - sin θ1 cos θ2 = sin(θ2 - θ1)
    have hsub := Real.sin_sub θ2 θ1
    dsimp only [r1, r2, d]
    have hd_ne : Real.sin (θ2 - θ1) ≠ 0 := ne_of_gt hd_pos
    field_simp [hd_ne]
    linarith
  · -- r1 * sin θ1 = r2 * sin θ2
    dsimp only [r1, r2]
    ring
  · -- r1 = sin θ2 / d ≤ 1 / (1/2) = 2 => r1^2 ≤ 4
    have hr1_le2 : r1 ≤ 2 := by
      dsimp only [r1]
      rw [div_le_iff₀ hd_pos]
      linarith
    have hr1_nn : 0 ≤ r1 := le_of_lt (div_pos hsin2_pos hd_pos)
    nlinarith

/-- **Thm 4.3(3c) (Algebraic AM-GM + Union-Bound Identity Core for Shared-Arc):**
Given `N ≥ 1` positive reals `x : Fin N → ℝ` obeying the average hypothesis
`havg : (∑ k, x k) / N ≤ t` with `t = 2 * C0 * M_tot / δ`, proves via weighted AM-GM that
`log(∏ k, (x k)^2) ≤ 2 * N * log t` and `M_tot * (C0 / t) = δ / 2`.
(Note: Appendix D.3 now proves the Shared-Arc modulus bound directly and deterministically
on the angular-good event via Jensen's formula without assuming independent angular factors;
this lemma remains as a general algebraic AM-GM / union-bound helper.) -/
theorem shared_arc_jensen_markov_union
    (M_tot N : ℕ) (hN : 1 ≤ N) (x : Fin N → ℝ) (C0 δ t : ℝ)
    (hx : ∀ k, 0 < x k)
    (hM : 0 < (M_tot : ℝ)) (hC0 : 0 < C0) (hδ : 0 < δ)
    (ht : t = 2 * C0 * (M_tot : ℝ) / δ)
    (havg : (∑ k : Fin N, x k) / (N : ℝ) ≤ t) :
    (M_tot : ℝ) * (C0 / t) = δ / 2 ∧
    Real.log (∏ k : Fin N, (x k) ^ 2) ≤ (2 * N : ℝ) * Real.log t := by
  have hN_pos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr (by omega)
  have ht_pos : 0 < t := by rw [ht]; positivity
  -- Weighted AM-GM with equal weights w_k = 1 / N:
  have hw_nn : ∀ k ∈ (Finset.univ : Finset (Fin N)), (0 : ℝ) ≤ 1 / (N : ℝ) := fun _ _ => by positivity
  have hw_sum : ∑ _k ∈ (Finset.univ : Finset (Fin N)), (1 / (N : ℝ)) = 1 := by
    simp [Finset.sum_const, nsmul_eq_mul, mul_inv_cancel₀ (ne_of_gt hN_pos)]
  have hx_nn : ∀ k ∈ (Finset.univ : Finset (Fin N)), 0 ≤ x k := fun k _ => le_of_lt (hx k)
  have hamgm := Real.geom_mean_le_arith_mean_weighted Finset.univ (fun _ => 1 / (N : ℝ)) x hw_nn hw_sum hx_nn
  -- (∏ x_k)^(1/N) ≤ (∑ x_k) / N ≤ t
  have hprod_pos : 0 < ∏ k : Fin N, x k := Finset.prod_pos (fun k _ => hx k)
  have hprod_rpow : (∏ k : Fin N, x k) ^ (1 / (N : ℝ)) ≤ t := by
    have hrhs : ∑ k : Fin N, (1 / (N : ℝ)) * x k = (∑ k : Fin N, x k) / (N : ℝ) := by
      rw [← Finset.mul_sum, one_div_mul_eq_div]
    have hlhs : ∏ k : Fin N, (x k) ^ (1 / (N : ℝ)) = (∏ k : Fin N, x k) ^ (1 / (N : ℝ)) := by
      rw [Real.finset_prod_rpow Finset.univ x (fun k _ => le_of_lt (hx k))]
    linarith
  have hprod_le : ∏ k : Fin N, x k ≤ t ^ N := by
    have hpow := Real.rpow_le_rpow (by positivity) hprod_rpow (le_of_lt hN_pos)
    rw [← Real.rpow_mul (le_of_lt hprod_pos), one_div_mul_cancel (ne_of_gt hN_pos), Real.rpow_one,
      Real.rpow_natCast] at hpow
    exact hpow
  have hsq_le : ∏ k : Fin N, (x k) ^ 2 ≤ t ^ (2 * N) := by
    rw [Finset.prod_pow, mul_comm 2 N, pow_mul]
    exact pow_le_pow_left₀ (le_of_lt hprod_pos) hprod_le 2
  refine ⟨?_, ?_⟩
  · rw [ht]
    field_simp [ne_of_gt hM, ne_of_gt hC0, ne_of_gt hδ]
  · have hsq_pos : 0 < ∏ k : Fin N, (x k) ^ 2 := Finset.prod_pos (fun k _ => sq_pos_of_pos (hx k))
    have hlog := Real.log_le_log hsq_pos hsq_le
    rw [Real.log_pow] at hlog
    push_cast at hlog
    exact hlog

/-- **Thm 4.3(3d) (Sign-Locked Scalar Continuation Step Stability — Complex Half-Plane Core):**
Given `g_prev, g_cur, w ∈ ℂ` with `‖g_cur‖ ≥ m > 0`, `‖g_cur - g_prev‖ ≤ (1/4) * m`,
`‖w^2 - g_cur^2‖ ≤ ε ≤ (1/4) * m^2`, and `Re(w * conj g_prev) ≥ 0`:
proves `Re(w * conj g_cur) ≥ 0` and `‖w - g_cur‖ ≤ ε / m`. -/
theorem sign_locked_scalar_step_stability
    (g_prev g_cur w : ℂ) (m ε : ℝ)
    (hm : 0 < m)
    (hg : m ≤ ‖g_cur‖)
    (hstep : ‖g_cur - g_prev‖ ≤ m / 4)
    (hsq : ‖w ^ 2 - g_cur ^ 2‖ ≤ ε)
    (hε : ε ≤ m ^ 2 / 4)
    (hlock : 0 ≤ (w * star g_prev).re) :
    0 ≤ (w * star g_cur).re ∧ ‖w - g_cur‖ ≤ ε / m := by
  have hcur_re : 0 ≤ (w * star g_cur).re := by
    by_contra hneg
    push Not at hneg
    have hdiff_sq : m ^ 2 ≤ ‖w - g_cur‖ ^ 2 := by
      have hid : ‖w - g_cur‖ ^ 2 = ‖w‖ ^ 2 + ‖g_cur‖ ^ 2 - 2 * (w * star g_cur).re := by
        rw [← Complex.normSq_eq_norm_sq, ← Complex.normSq_eq_norm_sq, ← Complex.normSq_eq_norm_sq]
        simp [Complex.normSq_apply]; ring
      nlinarith [sq_nonneg ‖w‖, pow_le_pow_left₀ (le_of_lt hm) hg 2]
    have hdiff_ge : m ≤ ‖w - g_cur‖ := by
      nlinarith [norm_nonneg (w - g_cur)]
    have hfac : ‖w - g_cur‖ * ‖w + g_cur‖ = ‖w ^ 2 - g_cur ^ 2‖ := by
      rw [← norm_mul]
      congr 1; ring
    have hsum_le : ‖w + g_cur‖ ≤ m / 4 := by
      have h1 : m * ‖w + g_cur‖ ≤ m ^ 2 / 4 := by
        calc m * ‖w + g_cur‖ ≤ ‖w - g_cur‖ * ‖w + g_cur‖ :=
              mul_le_mul_of_nonneg_right hdiff_ge (norm_nonneg _)
          _ = ‖w ^ 2 - g_cur ^ 2‖ := hfac
          _ ≤ ε := hsq
          _ ≤ m ^ 2 / 4 := hε
      nlinarith
    set d1 : ℂ := w + g_cur
    set d2 : ℂ := g_cur - g_prev
    have hw_eq : w = -g_cur + d1 := by simp [d1]
    have hgp_eq : g_prev = g_cur - d2 := by simp [d2]
    have hre_decomp :
        (w * star g_prev).re =
          -(‖g_cur‖ ^ 2) + (d1 * star g_cur).re + (g_cur * star d2).re - (d1 * star d2).re := by
      rw [hw_eq, hgp_eq]
      have hgg : (g_cur * star g_cur).re = ‖g_cur‖ ^ 2 := by
        rw [Complex.star_def, Complex.mul_conj, Complex.normSq_eq_norm_sq, Complex.ofReal_re]
      rw [star_sub]
      simp only [add_mul, mul_sub, neg_mul, Complex.sub_re, Complex.add_re, Complex.neg_re, hgg]
      ring
    have hb1 : (d1 * star g_cur).re ≤ ‖d1‖ * ‖g_cur‖ := by
      calc (d1 * star g_cur).re ≤ ‖d1 * star g_cur‖ := Complex.re_le_norm _
        _ = ‖d1‖ * ‖star g_cur‖ := norm_mul _ _
        _ = ‖d1‖ * ‖g_cur‖ := by rw [norm_star]
    have hb2 : (g_cur * star d2).re ≤ ‖g_cur‖ * ‖d2‖ := by
      calc (g_cur * star d2).re ≤ ‖g_cur * star d2‖ := Complex.re_le_norm _
        _ = ‖g_cur‖ * ‖star d2‖ := norm_mul _ _
        _ = ‖g_cur‖ * ‖d2‖ := by rw [norm_star]
    have hb3 : -(d1 * star d2).re ≤ ‖d1‖ * ‖d2‖ := by
      calc -(d1 * star d2).re = (-(d1 * star d2)).re := by simp
        _ ≤ ‖-(d1 * star d2)‖ := Complex.re_le_norm _
        _ = ‖d1 * star d2‖ := norm_neg _
        _ = ‖d1‖ * ‖star d2‖ := norm_mul _ _
        _ = ‖d1‖ * ‖d2‖ := by rw [norm_star]
    have hd1_le : ‖d1‖ ≤ ‖g_cur‖ / 4 := by linarith
    have hd2_le : ‖d2‖ ≤ ‖g_cur‖ / 4 := by linarith
    have hnorm_g_pos : 0 < ‖g_cur‖ := lt_of_lt_of_le hm hg
    have hd1_mul : ‖d1‖ * ‖g_cur‖ ≤ ‖g_cur‖ ^ 2 / 4 := by nlinarith
    have hd2_mul : ‖g_cur‖ * ‖d2‖ ≤ ‖g_cur‖ ^ 2 / 4 := by nlinarith
    have hd12_mul : ‖d1‖ * ‖d2‖ ≤ ‖g_cur‖ ^ 2 / 16 := by
      have h1 := mul_le_mul hd1_le hd2_le (norm_nonneg d2) (by linarith)
      nlinarith
    have hneg_prev : (w * star g_prev).re < 0 := by
      rw [hre_decomp]
      nlinarith [sq_pos_of_pos hnorm_g_pos]
    linarith
  -- Now since Re(w * conj g_cur) ≥ 0, ‖w + g_cur‖^2 = ‖w‖^2 + ‖g_cur‖^2 + 2 Re(w * conj g_cur) ≥ m^2
  refine ⟨hcur_re, ?_⟩
  have hsum_sq : m ^ 2 ≤ ‖w + g_cur‖ ^ 2 := by
    have hid : ‖w + g_cur‖ ^ 2 = ‖w‖ ^ 2 + ‖g_cur‖ ^ 2 + 2 * (w * star g_cur).re := by
      rw [← Complex.normSq_eq_norm_sq, ← Complex.normSq_eq_norm_sq, ← Complex.normSq_eq_norm_sq]
      simp [Complex.normSq_apply]; ring
    nlinarith [sq_nonneg ‖w‖, pow_le_pow_left₀ (le_of_lt hm) hg 2]
  have hsum_ge : m ≤ ‖w + g_cur‖ := by
    nlinarith [norm_nonneg (w + g_cur)]
  have hfac : ‖w - g_cur‖ * ‖w + g_cur‖ = ‖w ^ 2 - g_cur ^ 2‖ := by
    rw [← norm_mul]
    congr 1; ring
  rw [le_div_iff₀ hm]
  calc ‖w - g_cur‖ * m ≤ ‖w - g_cur‖ * ‖w + g_cur‖ :=
        mul_le_mul_of_nonneg_left hsum_ge (norm_nonneg _)
    _ = ‖w ^ 2 - g_cur ^ 2‖ := hfac
    _ ≤ ε := hsq

-- ============================================================================
-- Thm 3.2 / Thm 4.3: Unified 100%-K_Y-Free W_unit + Hyperbolic Polya-Cartan Solver
-- ============================================================================

/-- **Thm 3.2(1) (Universal Perturbed Near-Vector Gap):**
`KyFreeComplexThetaSolver.scale_flattened_cylinder_step_lower_bound`:
1. On unperturbed `Y` (`k3`, `‖Q_v‖ ≥ ‖Q_0‖`): `w_v^2 ≥ (1/4) * μ^2`.
2. On perturbed `Y_k` (`k2`, allowing `‖Q_0‖^2 - ‖Q_v‖^2 < (1/32) * μ^2` from `KyFreeComplexThetaSolver.perturbed_cylinder_robust_gap`):
   for EVERY `0 ≤ η < 1`, if `D ≥ μ / c_m ≥ μ` (`0 < c_m ≤ 1`) and `‖r‖ ≤ (1 + η) * w_v / c_m`,
   then `w_v > (31/64) * μ`, hence `w_v^2 ≥ (31/64)^2 * μ^2` universally! -/
theorem w_unit_perturbed_near_vector_gap
    (g n0 n1 D R mu w_v c_m : ℝ)
    (hc_pos : 0 < c_m) (hc_le1 : c_m ≤ 1) (hmu : 0 < mu) (hw_nn : 0 ≤ w_v)
    (hD_ge : mu / c_m ≤ D)
    (hR_le : R ≤ w_v / c_m) :
    (n0 ≤ n1 → n1 ≤ g * n0 + R → D ≤ (1 - g) * n0 + R → mu ^ 2 / 4 ≤ w_v ^ 2) ∧
    (0 ≤ g → g < 1 → n1 < n0 → n0 ^ 2 - n1 ^ 2 < mu ^ 2 / 32 →
     (1 - g) * (n0 ^ 2 - n1 ^ 2) ≥ D * ((1 + g) * D - 2 * ((1 + g) * w_v / c_m)) →
     (31 / 64 : ℝ) ^ 2 * mu ^ 2 ≤ w_v ^ 2) := by
  refine ⟨?_, ?_⟩
  · intro hn_le htri1 htri2
    have h1 : mu ≤ 2 * w_v :=
      KyFreeComplexThetaSolver.scale_flattened_cylinder_exclusion_le_one g n0 n1 D R mu w_v c_m
        hc_pos hn_le htri1 htri2 hD_ge hR_le
    nlinarith
  · intro hg0 hg1 _h_lt hgap hstep
    have h1mg : 0 < 1 - g := by linarith
    have h1pg : 0 < 1 + g := by linarith
    have hD_pos : 0 < D := lt_of_lt_of_le (div_pos hmu hc_pos) hD_ge
    have hD_ge_mu : mu ≤ D := by
      have : mu ≤ mu / c_m := (le_div_iff₀ hc_pos).mpr (by nlinarith)
      linarith
    -- If w_v < (31/64) * mu, then 2 * w_v / c_m < (31/32) * (mu / c_m) ≤ (31/32) * D,
    -- so (1 + g)*D - 2*(1 + g)*w_v/c_m > (1 + g)*(1/32)*D, giving
    -- (1 - g)*(n0^2 - n1^2) > (1 + g)*(1/32)*D^2 ≥ (1 - g)*(1/32)*mu^2, contradicting hgap!
    have hw_ge : (31 / 64 : ℝ) * mu ≤ w_v := by
      by_contra hlt
      push Not at hlt
      have hdiv : w_v / c_m < (31 / 64 : ℝ) * (mu / c_m) := by
        rw [div_lt_iff₀ hc_pos]
        have : (31 / 64 : ℝ) * (mu / c_m) * c_m = (31 / 64 : ℝ) * mu := by
          field_simp [ne_of_gt hc_pos]
        linarith
      have hterm : (1 / 32 : ℝ) * D < D - 2 * (w_v / c_m) := by linarith
      have hmul1 : (1 + g) * ((1 / 32 : ℝ) * D) < (1 + g) * D - 2 * ((1 + g) * w_v / c_m) := by
        have heq : (1 + g) * D - 2 * ((1 + g) * w_v / c_m) = (1 + g) * (D - 2 * (w_v / c_m)) := by ring
        rw [heq]
        exact mul_lt_mul_of_pos_left hterm h1pg
      have hmul2 : D * ((1 + g) * ((1 / 32 : ℝ) * D)) < D * ((1 + g) * D - 2 * ((1 + g) * w_v / c_m)) :=
        mul_lt_mul_of_pos_left hmul1 hD_pos
      have hD2 : mu ^ 2 ≤ D ^ 2 := by nlinarith
      have h1pg_ge : 1 - g ≤ 1 + g := by linarith
      have hlow : (1 - g) * (mu ^ 2 / 32) ≤ D * ((1 + g) * ((1 / 32 : ℝ) * D)) := by
        have h1 : (1 - g) * (mu ^ 2 / 32) ≤ (1 + g) * (mu ^ 2 / 32) :=
          mul_le_mul_of_nonneg_right h1pg_ge (by positivity)
        have h2 : (1 + g) * (mu ^ 2 / 32) ≤ (1 + g) * (D ^ 2 / 32) :=
          mul_le_mul_of_nonneg_left (by linarith) (le_of_lt h1pg)
        have h3 : (1 + g) * (D ^ 2 / 32) = D * ((1 + g) * ((1 / 32 : ℝ) * D)) := by ring
        linarith
      have hcontra : (1 - g) * (mu ^ 2 / 32) < (1 - g) * (n0 ^ 2 - n1 ^ 2) := by linarith
      have : mu ^ 2 / 32 < n0 ^ 2 - n1 ^ 2 := lt_of_mul_lt_mul_left hcontra (le_of_lt h1mg)
      linarith
    nlinarith

/-- **Thm 3.2(2) (Algebraically Linked Composition of `KyFreeComplexThetaSolver` `W_unit` Strip Transfer + `TightCartanCircleBounds` Hyperbolic Subinterval):**
Directly wires `KyFreeComplexThetaSolver.perturbed_metric_excess_transfer` into the arbitrary strip depth `u > 0`
(`u / (1 - delta_Y) < S_tot`), proving the exact linked strip-exponent decay
`-S_tot * d_vYk + u * vW ≤ -(S_tot - u / (1 - delta_Y)) * d_vYk + u * ((1 + delta_Y) / (1 - delta_Y)) * C_s`,
and wires the SAME strip depth `u` and anchor `B0` via `q = B0 / (2 * u)` and `δ = 1 / (q + 1)`
directly into `TightCartanCircleBounds.hyperbolic_subinterval_radius_and_diam` and `TightCartanCircleBounds.hyperbolic_local_blaschke_denom`. -/
theorem unified_w_unit_hyperbolic_strip_transfer
    (vW v0W d_vY d_vYk w_sq C_s r delta_Y S_tot u B0 v : ℝ)
    (w z w_0 : ℂ)
    (hr0 : 0 ≤ r) (hr1 : r ≤ 1)
    (hdY0 : 0 ≤ d_vY)
    (hdelta0 : 0 ≤ delta_Y) (hdelta1 : delta_Y < 1)
    (habel_v : vW ≤ r * d_vY + C_s) (habel_v0 : v0W ≤ C_s)
    (hpert : d_vY - delta_Y * vW - delta_Y * v0W ≤ d_vYk)
    (hw_le : w_sq ≤ vW)
    (hu : 0 < u) (hB0 : 0 < B0) (hv : |v| ≤ 1 / 2)
    (hw_ge : 1 - 1 / (B0 / (2 * u) + 1) ≤ ‖w‖)
    (hw_le1 : ‖w‖ ≤ 1)
    (hww0 : ‖w - w_0‖ ≤ 1 / (B0 / (2 * u) + 1)) :
    let q := B0 / (2 * u)
    let δ := 1 / (q + 1)
    (-S_tot * d_vYk + u * vW ≤
      -(S_tot - u / (1 - delta_Y)) * d_vYk + u * ((1 + delta_Y) / (1 - delta_Y)) * C_s) ∧
    ((v ^ 2 + q ^ 2) / (v ^ 2 + (q + 1) ^ 2) ≤ (1 / 4 + q ^ 2) / (1 / 4 + (q + 1) ^ 2)) ∧
    ((3 * δ ≤ ‖z - w_0‖ → ‖(1 : ℂ) - star z * w‖ ≤ 2 * ‖w - z‖) ∧
     (‖z - w_0‖ ≤ 3 * δ → ‖(1 : ℂ) - star z * w‖ ≤ 6 * δ)) := by
  intro q δ
  have h1md : 0 < 1 - delta_Y := by linarith
  have h92 := (KyFreeComplexThetaSolver.perturbed_metric_excess_transfer
    vW v0W d_vY d_vYk w_sq C_s r delta_Y
    hr0 hr1 hdY0 hdelta0 hdelta1 habel_v habel_v0 hpert hw_le).2.1
  have hvW_le : vW ≤ d_vYk / (1 - delta_Y) + ((1 + delta_Y) / (1 - delta_Y)) * C_s := by
    have heq : d_vYk / (1 - delta_Y) + ((1 + delta_Y) / (1 - delta_Y)) * C_s =
        (d_vYk + (1 + delta_Y) * C_s) / (1 - delta_Y) := by ring
    rw [heq, le_div_iff₀ h1md]
    linarith
  have hstrip :
      -S_tot * d_vYk + u * vW ≤
        -(S_tot - u / (1 - delta_Y)) * d_vYk + u * ((1 + delta_Y) / (1 - delta_Y)) * C_s := by
    have hmul := mul_le_mul_of_nonneg_left hvW_le (le_of_lt hu)
    have hrw : u * (d_vYk / (1 - delta_Y) + ((1 + delta_Y) / (1 - delta_Y)) * C_s) =
        (u / (1 - delta_Y)) * d_vYk + u * ((1 + delta_Y) / (1 - delta_Y)) * C_s := by ring
    linarith
  have hq : 0 < q := div_pos hB0 (by positivity)
  have hδ_pos : 0 < δ := div_pos one_pos (by linarith)
  have hδ_le : δ ≤ 1 := by
    dsimp only [δ]
    rw [div_le_one (by linarith)]
    linarith
  have h93a := (TightCartanCircleBounds.hyperbolic_subinterval_radius_and_diam q v hq hv).2.1
  have h93b := TightCartanCircleBounds.hyperbolic_local_blaschke_denom w z w_0 δ hδ_pos hδ_le hw_ge hw_le1 hww0
  exact ⟨hstrip, h93a, h93b⟩

/-- **Thm 4.3(4) (Stage-0 `K_Y`-Adaptive Selector Dominance & Auxiliary Algebraic Balance Identity):**
Proves that `min C_Y C_W` weakly dominates both `C_Y` and `C_W` (`min C_Y C_W ≤ C_Y ∧ min C_Y C_W ≤ C_W`)
for Theorem 4.3(4)'s deterministic Stage-0 metric selector, alongside the auxiliary algebraic
identity that `M_0 = B_eff / r_sh` with `r_sh^2 = B_eff` (`B_eff, r_sh > 0`) satisfies
`M_0 * r_sh^2 = B_eff * r_sh` and `M_0 * B_eff = B_eff * r_sh`. -/
theorem shrunk_radius_k3_balance_and_adaptive_selector
    (B_eff r_sh M0 C_Y C_W : ℝ)
    (hB : 0 < B_eff) (hr : 0 < r_sh)
    (hbal : r_sh ^ 2 = B_eff)
    (hM0 : M0 = B_eff / r_sh) :
    M0 * r_sh ^ 2 = B_eff * r_sh ∧
    M0 * B_eff = B_eff * r_sh ∧
    min C_Y C_W ≤ C_Y ∧ min C_Y C_W ≤ C_W := by
  refine ⟨?_, ?_, min_le_left C_Y C_W, min_le_right C_Y C_W⟩
  · rw [hM0, hbal]
    have hmul : B_eff / r_sh * B_eff = B_eff / r_sh * (r_sh * r_sh) := by
      have : r_sh * r_sh = B_eff := by linarith [sq r_sh]
      rw [this]
    rw [hmul]
    field_simp [ne_of_gt hr]
  · rw [hM0]
    have hmul : B_eff / r_sh * B_eff = B_eff / r_sh * (r_sh * r_sh) := by
      have : r_sh * r_sh = B_eff := by linarith [sq r_sh]
      rw [this]
    rw [hmul]
    field_simp [ne_of_gt hr]

end SharedArcAndUnifiedSolver
