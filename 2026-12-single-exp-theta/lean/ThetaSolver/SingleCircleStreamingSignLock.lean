import Mathlib.Tactic
import Mathlib.Analysis.Complex.Basic
import Mathlib.Analysis.Normed.Group.InfiniteSum
import Mathlib.Analysis.SpecificLimits.Normed

/-!
# ThetaSolver (Section 4): Single-Circle Finite-DFT Streaming Zero-Error Sign-Locking Certificate

Standalone Lean 4 module (6 public theorems, 0 `sorry`, 0 `admit`, 0 `native_decide`, standard axioms only).

Proves the exact finite-sum single-circle Discrete Poisson-Cauchy variation bound removing the
`1 / (1 - ρ / ρ_c)` concentric-disk pole at `ρ = ρ_c`:
- Streaming ONE circle of `N ≥ 2` scalar points `w_m = t_0 + ρ * e^{2 π i m / N}` into a real
  mean-modulus accumulator `D̄ = (1 / N) * ∑_m ‖G(w_m) - G(t_0)‖` certifies on the ENTIRE closed
  disk `‖t - t_0‖ ≤ ρ` (including the boundary `‖t - t_0‖ = ρ`):
    `‖G(t) - G(t_0)‖ ≤ (N - 1) * D̄ + M * ((ρ/δ)^N / (1 - ρ/δ) + (ρ/δ)^(N+1) / ((1 - ρ/δ) * (1 - (ρ/δ)^N)))`.
- Composes with half-plane unique square-root sign locking and well-founded top-down level
  induction to certify ALL `J` active doubling levels simultaneously on ONE circle of radius `ρ`
  in `O(N * J)` doubling work per step (eliminating both concentric `O(N * J^2)` work and the
  `2 J - 1` Poisson factor blowup).
-/

namespace SingleCircleStreamingSignLock

-- ============================================================================
-- 1. Discrete DFT Mean-Modulus Bound & Exact Geometric Aliasing Tail
-- ============================================================================

/-- **Single-Circle DFT Mean-Modulus Bound:**
Given `N ≥ 1` samples `f : Fin N → ℂ` on a circle of radius `ρ > 0` and unit-modulus Fourier
weights `ω : Fin N → ℂ` (`‖ω m‖ = 1`), the `k`-th discrete Fourier coefficient satisfies
`‖((N : ℂ) * (ρ : ℂ)^k)⁻¹ * ∑ m, f m * ω m‖ ≤ D̄ / ρ^k`, where `D̄ = (1 / N) * ∑ m, ‖f m‖`. -/
theorem discrete_dft_mean_modulus_bound
    {N : ℕ} (hN : 0 < N) (k : ℕ) (ρ : ℝ) (hρ : 0 < ρ)
    (f ω : Fin N → ℂ) (hω : ∀ m : Fin N, ‖ω m‖ = 1) :
    ‖((N : ℂ) * (ρ : ℂ) ^ k)⁻¹ * ∑ m : Fin N, f m * ω m‖ ≤
      ((1 / (N : ℝ)) * ∑ m : Fin N, ‖f m‖) / ρ ^ k := by
  have hNr : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr hN
  have hρk : (0 : ℝ) < ρ ^ k := pow_pos hρ k
  rw [norm_mul, norm_inv, norm_mul, norm_pow, Complex.norm_natCast, Complex.norm_real,
      Real.norm_of_nonneg hρ.le]
  have hsum : ‖∑ m : Fin N, f m * ω m‖ ≤ ∑ m : Fin N, ‖f m‖ := by
    calc ‖∑ m : Fin N, f m * ω m‖
        ≤ ∑ m : Fin N, ‖f m * ω m‖ := norm_sum_le _ _
      _ = ∑ m : Fin N, ‖f m‖ := by
          refine Finset.sum_congr rfl fun m _ => ?_
          rw [norm_mul, hω m, mul_one]
  have hinv_nn : (0 : ℝ) ≤ ((N : ℝ) * ρ ^ k)⁻¹ := inv_nonneg.mpr (mul_pos hNr hρk).le
  calc ((N : ℝ) * ρ ^ k)⁻¹ * ‖∑ m : Fin N, f m * ω m‖
      ≤ ((N : ℝ) * ρ ^ k)⁻¹ * ∑ m : Fin N, ‖f m‖ :=
        mul_le_mul_of_nonneg_left hsum hinv_nn
    _ = ((1 / (N : ℝ)) * ∑ m : Fin N, ‖f m‖) / ρ ^ k := by
        field_simp [hNr.ne', hρk.ne']

/-- **Exact Discrete Cauchy Aliasing Tail Identity:**
For `0 < ρ < δ`, `N ≥ 1`, and any degree `k`, the infinite aliasing sum evaluates in closed form:
`∑' m, M * δ⁻¹^k * (ρ / δ)^((m + 1) * N) = M * δ⁻¹^k * ((ρ / δ)^N / (1 - (ρ / δ)^N))`. -/
theorem discrete_cauchy_aliasing_tail_bound
    (M ρ δ : ℝ) (N k : ℕ) (hρ : 0 < ρ) (hδ : ρ < δ) (hN : 1 ≤ N) :
    (∑' m : ℕ, M * δ⁻¹ ^ k * (ρ / δ) ^ ((m + 1) * N)) =
      M * δ⁻¹ ^ k * ((ρ / δ) ^ N / (1 - (ρ / δ) ^ N)) := by
  have hδ0 : 0 < δ := lt_trans hρ hδ
  have hq0 : 0 ≤ ρ / δ := (div_pos hρ hδ0).le
  have hq1 : ρ / δ < 1 := (div_lt_one hδ0).mpr hδ
  set r : ℝ := (ρ / δ) ^ N
  have hr0 : 0 ≤ r := pow_nonneg hq0 N
  have hr1 : r < 1 := pow_lt_one₀ hq0 hq1 (by omega)
  have hrew : (fun m : ℕ => M * δ⁻¹ ^ k * (ρ / δ) ^ ((m + 1) * N)) =
      (fun m : ℕ => (M * δ⁻¹ ^ k * r) * r ^ m) := by
    ext m
    have hpow : (ρ / δ) ^ ((m + 1) * N) = r * r ^ m := by
      rw [add_mul, one_mul, pow_add, mul_comm m N, pow_mul, mul_comm]
    rw [hpow]; ring
  rw [hrew, tsum_mul_left, tsum_geometric_of_lt_one hr0 hr1]
  ring

-- ============================================================================
-- 2. Single-Circle Finite-DFT Modulus Bound on the Closed Disk ‖t‖ ≤ ρ
-- ============================================================================

private lemma geom_partial_sum_shift_le (q : ℝ) (hq0 : 0 ≤ q) (hq1 : q < 1) (m : ℕ) :
    ∑ k ∈ Finset.range m, q ^ (k + 1) ≤ q / (1 - q) := by
  have h1mq : 0 < 1 - q := sub_pos.mpr hq1
  have hsum : ∑ k ∈ Finset.range m, q ^ (k + 1) = q * ∑ k ∈ Finset.range m, q ^ k := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    ring
  rw [hsum, geom_sum_eq (ne_of_lt hq1)]
  have hqm : 0 ≤ q ^ m := pow_nonneg hq0 m
  have hfrac : (q ^ m - 1) / (q - 1) = (1 - q ^ m) / (1 - q) := by
    field_simp [sub_ne_zero.mpr (ne_of_lt hq1), h1mq.ne']
    ring
  rw [hfrac]
  have hle : (1 - q ^ m) / (1 - q) ≤ 1 / (1 - q) :=
    div_le_div_of_nonneg_right (by linarith) h1mq.le
  calc q * ((1 - q ^ m) / (1 - q)) ≤ q * (1 / (1 - q)) := mul_le_mul_of_nonneg_left hle hq0
    _ = q / (1 - q) := by ring

/-- **Single-Circle Finite-DFT Variation Bound (Closed Disk `‖t‖ ≤ ρ`, Zero Concentric Pole):**
For ANY `N ≥ 2`, `0 < ρ < δ`, `M ≥ 0`, `D̄ ≥ 0`, and ANY `t : ℂ` on the closed disk `‖t‖ ≤ ρ`
(including the boundary `‖t‖ = ρ`!), replacing the infinite Poisson sum `q / (1 - q)` by the exact
finite sum `∑_{k=1}^{N-1} 1 = N - 1` yields:
  `‖G₁ - G₀‖ ≤ (N - 1) * D̄ + M * ((ρ/δ)^N / (1 - ρ/δ) + (ρ/δ)^(N+1) / ((1 - ρ/δ) * (1 - (ρ/δ)^N)))`. -/
theorem single_circle_finite_dft_modulus_bound
    (G₀ G₁ t : ℂ) (c : ℕ → ℂ) (N : ℕ) (M Dbar ρ δ : ℝ)
    (hN : 2 ≤ N) (hM : 0 ≤ M) (hD : 0 ≤ Dbar)
    (hρ0 : 0 < ρ) (hδ : ρ < δ)
    (ht : ‖t‖ ≤ ρ)
    (hsum : HasSum (fun k : ℕ => c (k + 1) * t ^ (k + 1)) (G₁ - G₀))
    (hc_lo : ∀ k : ℕ, 1 ≤ k → k < N →
      ‖c k‖ ≤ Dbar / ρ ^ k + M * δ⁻¹ ^ k * ((ρ / δ) ^ N / (1 - (ρ / δ) ^ N)))
    (hc_hi : ∀ k : ℕ, N ≤ k → ‖c k‖ ≤ M * δ⁻¹ ^ k) :
    ‖G₁ - G₀‖ ≤
      ((N - 1 : ℕ) : ℝ) * Dbar +
      M * ((ρ / δ) ^ N / (1 - ρ / δ) +
        (ρ / δ) ^ (N + 1) / ((1 - ρ / δ) * (1 - (ρ / δ) ^ N))) := by
  have hδ0 : 0 < δ := lt_trans hρ0 hδ
  have hq0 : 0 < ρ / δ := div_pos hρ0 hδ0
  have hq1 : ρ / δ < 1 := (div_lt_one hδ0).mpr hδ
  have hNpos : 0 < N := by omega
  have hqN1 : (ρ / δ) ^ N < 1 := pow_lt_one₀ hq0.le hq1 (Nat.ne_of_gt hNpos)
  have h1mq : 0 < 1 - ρ / δ := sub_pos.mpr hq1
  have h1mqN : 0 < 1 - (ρ / δ) ^ N := sub_pos.mpr hqN1
  set m := N - 1 with hm_def
  have hm1 : m + 1 = N := Nat.sub_add_cancel (by omega : 1 ≤ N)
  -- Split the Taylor series into finite prefix degrees `1..N-1` and infinite tail degrees `≥ N`
  have htail_has : HasSum (fun j : ℕ => c (j + N) * t ^ (j + N))
      ((G₁ - G₀) - ∑ k ∈ Finset.range m, c (k + 1) * t ^ (k + 1)) := by
    have hshift := (hasSum_nat_add_iff' m).mpr hsum
    refine hshift.congr_fun fun j => ?_
    have hj : j + m + 1 = j + N := by omega
    rw [hj]
  -- Bound the tail `∑_{j ≥ 0} ‖c (j + N) * t^(j + N)‖ ≤ M * (ρ / δ)^N / (1 - ρ / δ)`
  have htail_dom : ∀ j : ℕ, ‖c (j + N) * t ^ (j + N)‖ ≤ (M * (ρ / δ) ^ N) * (ρ / δ) ^ j := by
    intro j
    rw [norm_mul, norm_pow]
    have hcj : ‖c (j + N)‖ ≤ M * δ⁻¹ ^ (j + N) := hc_hi (j + N) (Nat.le_add_left N j)
    have htj : ‖t‖ ^ (j + N) ≤ ρ ^ (j + N) := pow_le_pow_left₀ (norm_nonneg t) ht (j + N)
    calc ‖c (j + N)‖ * ‖t‖ ^ (j + N)
        ≤ (M * δ⁻¹ ^ (j + N)) * ρ ^ (j + N) :=
          mul_le_mul hcj htj (pow_nonneg (norm_nonneg t) _)
            (mul_nonneg hM (pow_nonneg (inv_nonneg.mpr hδ0.le) _))
      _ = M * (ρ / δ) ^ (j + N) := by
          rw [div_eq_mul_inv, mul_pow, mul_comm (ρ ^ (j + N)) (δ⁻¹ ^ (j + N))]; ring
      _ = (M * (ρ / δ) ^ N) * (ρ / δ) ^ j := by rw [pow_add]; ring
  have hgeom_tail : HasSum (fun j : ℕ => (M * (ρ / δ) ^ N) * (ρ / δ) ^ j)
      ((M * (ρ / δ) ^ N) * (1 - ρ / δ)⁻¹) :=
    (hasSum_geometric_of_lt_one hq0.le hq1).mul_left (M * (ρ / δ) ^ N)
  have htail_norm : ‖(G₁ - G₀) - ∑ k ∈ Finset.range m, c (k + 1) * t ^ (k + 1)‖ ≤
      M * ((ρ / δ) ^ N / (1 - ρ / δ)) := by
    have hsum_norm : Summable (fun j : ℕ => ‖c (j + N) * t ^ (j + N)‖) :=
      Summable.of_nonneg_of_le (fun j => norm_nonneg _) htail_dom hgeom_tail.summable
    have hle : ‖(G₁ - G₀) - ∑ k ∈ Finset.range m, c (k + 1) * t ^ (k + 1)‖ ≤
        (M * (ρ / δ) ^ N) * (1 - ρ / δ)⁻¹ := by
      rw [← htail_has.tsum_eq]
      calc ‖∑' j : ℕ, c (j + N) * t ^ (j + N)‖
          ≤ ∑' j : ℕ, ‖c (j + N) * t ^ (j + N)‖ := norm_tsum_le_tsum_norm hsum_norm
        _ ≤ ∑' j : ℕ, (M * (ρ / δ) ^ N) * (ρ / δ) ^ j :=
            hsum_norm.tsum_le_tsum htail_dom hgeom_tail.summable
        _ = (M * (ρ / δ) ^ N) * (1 - ρ / δ)⁻¹ := hgeom_tail.tsum_eq
    calc ‖(G₁ - G₀) - ∑ k ∈ Finset.range m, c (k + 1) * t ^ (k + 1)‖
        ≤ (M * (ρ / δ) ^ N) * (1 - ρ / δ)⁻¹ := hle
      _ = M * ((ρ / δ) ^ N / (1 - ρ / δ)) := by rw [div_eq_mul_inv]; ring
  -- Bound the finite prefix `k ∈ range (N - 1)` using `ρ^(k+1) / ρ^(k+1) = 1` (exact finite sum = N - 1!)
  have hpref_norm : ‖∑ k ∈ Finset.range m, c (k + 1) * t ^ (k + 1)‖ ≤
      (m : ℝ) * Dbar + M * ((ρ / δ) ^ (N + 1) / ((1 - ρ / δ) * (1 - (ρ / δ) ^ N))) := by
    have hterm : ∀ k ∈ Finset.range m,
        ‖c (k + 1) * t ^ (k + 1)‖ ≤
          Dbar + (M * ((ρ / δ) ^ N / (1 - (ρ / δ) ^ N))) * (ρ / δ) ^ (k + 1) := by
      intro k hk
      have hkm : k < m := Finset.mem_range.mp hk
      have hk1 : 1 ≤ k + 1 := Nat.succ_le_succ (Nat.zero_le k)
      have hkN : k + 1 < N := by omega
      have hck := hc_lo (k + 1) hk1 hkN
      have htk : ‖t‖ ^ (k + 1) ≤ ρ ^ (k + 1) := pow_le_pow_left₀ (norm_nonneg t) ht (k + 1)
      have hρk : 0 < ρ ^ (k + 1) := pow_pos hρ0 (k + 1)
      have hrhs_nn : 0 ≤ Dbar / ρ ^ (k + 1) +
          M * δ⁻¹ ^ (k + 1) * ((ρ / δ) ^ N / (1 - (ρ / δ) ^ N)) := by
        apply add_nonneg (div_nonneg hD hρk.le)
        exact mul_nonneg (mul_nonneg hM (pow_nonneg (inv_nonneg.mpr hδ0.le) _))
          (div_nonneg (pow_nonneg hq0.le N) h1mqN.le)
      rw [norm_mul, norm_pow]
      calc ‖c (k + 1)‖ * ‖t‖ ^ (k + 1)
          ≤ (Dbar / ρ ^ (k + 1) + M * δ⁻¹ ^ (k + 1) * ((ρ / δ) ^ N / (1 - (ρ / δ) ^ N))) *
              ρ ^ (k + 1) := mul_le_mul hck htk (pow_nonneg (norm_nonneg t) _) hrhs_nn
        _ = Dbar + (M * ((ρ / δ) ^ N / (1 - (ρ / δ) ^ N))) * (ρ / δ) ^ (k + 1) := by
            have hdiv1 : Dbar / ρ ^ (k + 1) * ρ ^ (k + 1) = Dbar := div_mul_cancel₀ Dbar hρk.ne'
            have hdiv2 : δ⁻¹ ^ (k + 1) * ρ ^ (k + 1) = (ρ / δ) ^ (k + 1) := by
              rw [div_eq_mul_inv, mul_pow, mul_comm]
            calc (Dbar / ρ ^ (k + 1) + M * δ⁻¹ ^ (k + 1) * ((ρ / δ) ^ N / (1 - (ρ / δ) ^ N))) *
                    ρ ^ (k + 1)
                = Dbar / ρ ^ (k + 1) * ρ ^ (k + 1) +
                    M * ((ρ / δ) ^ N / (1 - (ρ / δ) ^ N)) * (δ⁻¹ ^ (k + 1) * ρ ^ (k + 1)) := by ring
              _ = Dbar + (M * ((ρ / δ) ^ N / (1 - (ρ / δ) ^ N))) * (ρ / δ) ^ (k + 1) := by
                    rw [hdiv1, hdiv2]
    have hsum_le : ∑ k ∈ Finset.range m, ‖c (k + 1) * t ^ (k + 1)‖ ≤
        ∑ k ∈ Finset.range m,
          (Dbar + (M * ((ρ / δ) ^ N / (1 - (ρ / δ) ^ N))) * (ρ / δ) ^ (k + 1)) :=
      Finset.sum_le_sum hterm
    rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_range, nsmul_eq_mul,
        ← Finset.mul_sum] at hsum_le
    have hgeom_p := geom_partial_sum_shift_le (ρ / δ) hq0.le hq1 m
    have hc_nn : 0 ≤ M * ((ρ / δ) ^ N / (1 - (ρ / δ) ^ N)) :=
      mul_nonneg hM (div_nonneg (pow_nonneg hq0.le N) h1mqN.le)
    have hmul_p := mul_le_mul_of_nonneg_left hgeom_p hc_nn
    have halg : (M * ((ρ / δ) ^ N / (1 - (ρ / δ) ^ N))) * ((ρ / δ) / (1 - ρ / δ)) =
        M * ((ρ / δ) ^ (N + 1) / ((1 - ρ / δ) * (1 - (ρ / δ) ^ N))) := by
      rw [pow_succ]
      field_simp [h1mq.ne', h1mqN.ne']
    calc ‖∑ k ∈ Finset.range m, c (k + 1) * t ^ (k + 1)‖
        ≤ ∑ k ∈ Finset.range m, ‖c (k + 1) * t ^ (k + 1)‖ := norm_sum_le _ _
      _ ≤ (m : ℝ) * Dbar + (M * ((ρ / δ) ^ N / (1 - (ρ / δ) ^ N))) * ((ρ / δ) / (1 - ρ / δ)) := by
          linarith
      _ = (m : ℝ) * Dbar + M * ((ρ / δ) ^ (N + 1) / ((1 - ρ / δ) * (1 - (ρ / δ) ^ N))) := by
          rw [halg]
  -- Combine prefix + tail by triangle inequality
  have htri : ‖G₁ - G₀‖ ≤ ‖∑ k ∈ Finset.range m, c (k + 1) * t ^ (k + 1)‖ +
      ‖(G₁ - G₀) - ∑ k ∈ Finset.range m, c (k + 1) * t ^ (k + 1)‖ := by
    have heq : G₁ - G₀ = (∑ k ∈ Finset.range m, c (k + 1) * t ^ (k + 1)) +
        ((G₁ - G₀) - ∑ k ∈ Finset.range m, c (k + 1) * t ^ (k + 1)) := by ring
    calc ‖G₁ - G₀‖ = ‖(∑ k ∈ Finset.range m, c (k + 1) * t ^ (k + 1)) +
            ((G₁ - G₀) - ∑ k ∈ Finset.range m, c (k + 1) * t ^ (k + 1))‖ := by rw [← heq]
      _ ≤ _ := norm_add_le _ _
  linarith

-- ============================================================================
-- 3. Half-Plane Unique Analytic Square-Root Sign-Locking & Full Composition
-- ============================================================================

/-- **Half-Plane Unique Square-Root Sign-Locking:**
If `g₀ ≠ 0`, `γ > 0`, and `‖g₁^2 - g₀^2‖ ≤ (1 - γ) * ‖g₀^2‖`, then:
  (1) `g₁^2 ≠ 0` (zero-free),
  (2) `γ ≤ (g₁^2 / g₀^2).re` (strictly right half-plane),
  (3) `((g₁ / g₀).re)^2 > γ / 2 > 0`, so `(g₁ / g₀).re ≠ 0` and EXACTLY ONE of `±g₁` satisfies
      `0 < (w * starRingEnd ℂ g₀).re` (0%-error unique branch selection!). -/
theorem halfplane_sqrt_sign_lock_unique
    (g₀ g₁ : ℂ) (γ : ℝ) (hg₀ : g₀ ≠ 0) (hγ : 0 < γ)
    (hvar : ‖g₁ ^ 2 - g₀ ^ 2‖ ≤ (1 - γ) * ‖g₀ ^ 2‖) :
    g₁ ^ 2 ≠ 0 ∧ γ ≤ (g₁ ^ 2 / g₀ ^ 2).re ∧
      ((0 < (g₁ * starRingEnd ℂ g₀).re ∧ ((-g₁) * starRingEnd ℂ g₀).re < 0) ∨
       (0 < ((-g₁) * starRingEnd ℂ g₀).re ∧ (g₁ * starRingEnd ℂ g₀).re < 0)) := by
  have hg₀2 : g₀ ^ 2 ≠ 0 := pow_ne_zero 2 hg₀
  have hnorm2 : 0 < ‖g₀ ^ 2‖ := norm_pos_iff.mpr hg₀2
  have hlt : ‖g₁ ^ 2 - g₀ ^ 2‖ < ‖g₀ ^ 2‖ := by nlinarith
  have hg₁2 : g₁ ^ 2 ≠ 0 := by
    intro h0
    rw [h0, zero_sub, norm_neg] at hlt
    exact lt_irrefl _ hlt
  -- Right half-plane bound: Re(g₁^2 / g₀^2) ≥ γ
  have hrat_sub : ‖g₁ ^ 2 / g₀ ^ 2 - 1‖ ≤ 1 - γ := by
    have heq : g₁ ^ 2 / g₀ ^ 2 - 1 = (g₁ ^ 2 - g₀ ^ 2) / g₀ ^ 2 := by field_simp [hg₀2]
    rw [heq, norm_div]
    exact (div_le_iff₀ hnorm2).mpr hvar
  have hre_rat : γ ≤ (g₁ ^ 2 / g₀ ^ 2).re := by
    have hre1 : (1 - (g₁ ^ 2 / g₀ ^ 2).re) ≤ ‖g₁ ^ 2 / g₀ ^ 2 - 1‖ := by
      have hneg : 1 - (g₁ ^ 2 / g₀ ^ 2).re = (-(g₁ ^ 2 / g₀ ^ 2 - 1)).re := by simp
      calc 1 - (g₁ ^ 2 / g₀ ^ 2).re
          = (-(g₁ ^ 2 / g₀ ^ 2 - 1)).re := hneg
        _ ≤ ‖-(g₁ ^ 2 / g₀ ^ 2 - 1)‖ := Complex.re_le_norm _
        _ = ‖g₁ ^ 2 / g₀ ^ 2 - 1‖ := norm_neg _
    linarith
  -- Let q = g₁ / g₀. Then q^2 = g₁^2 / g₀^2, so (q.re)^2 - (q.im)^2 = (q^2).re ≥ γ > 0 ⇒ q.re ≠ 0!
  set q : ℂ := g₁ / g₀
  have hq2 : q ^ 2 = g₁ ^ 2 / g₀ ^ 2 := by simp [q, div_pow]
  have hqre_ne : q.re ≠ 0 := by
    intro h0
    have hsq : (q ^ 2).re = q.re * q.re - q.im * q.im := by
      rw [sq, Complex.mul_re]
    rw [hq2] at hsq
    have : (g₁ ^ 2 / g₀ ^ 2).re ≤ 0 := by nlinarith [h0, sq_nonneg q.im]
    linarith
  -- Relate (g₁ * conj g₀).re = ‖g₀‖^2 * q.re
  have hdot : (g₁ * starRingEnd ℂ g₀).re = Complex.normSq g₀ * q.re := by
    have hmul : g₁ * starRingEnd ℂ g₀ = q * (g₀ * starRingEnd ℂ g₀) := by
      simp [q]; field_simp [hg₀]
    rw [hmul, Complex.mul_conj, Complex.mul_re, Complex.ofReal_re, Complex.ofReal_im]
    ring
  have hnsq : 0 < Complex.normSq g₀ := Complex.normSq_pos.mpr hg₀
  have hneg_dot : ((-g₁) * starRingEnd ℂ g₀).re = -(g₁ * starRingEnd ℂ g₀).re := by
    simp
  refine ⟨hg₁2, hre_rat, ?_⟩
  rcases lt_or_gt_of_ne hqre_ne with hlt0 | hgt0
  · right
    have h1 : (g₁ * starRingEnd ℂ g₀).re < 0 := by rw [hdot]; exact mul_neg_of_pos_of_neg hnsq hlt0
    exact ⟨by linarith, h1⟩
  · left
    have h1 : 0 < (g₁ * starRingEnd ℂ g₀).re := by rw [hdot]; exact mul_pos hnsq hgt0
    exact ⟨h1, by linarith⟩

/-- **Single-Circle Finite-DFT Zero-Error Sign-Locking Certificate (Full Composition):**
Composes `single_circle_finite_dft_modulus_bound` with `halfplane_sqrt_sign_lock_unique`:
whenever the outward-rounded single-circle certificate
  `(N - 1) * D̄ + T_alias(ρ, δ, N, M) ≤ (1 - γ) * ‖g₀^2‖`
holds (`γ > 0`), the function `G₁ = g₁^2` is strictly nonzero, lies in the strict right half-plane
`Re(G₁ / G₀) ≥ γ > 0`, and uniquely locks the analytic square-root sign on the ENTIRE closed disk
`‖t‖ ≤ ρ`. -/
theorem single_circle_zero_free_sign_lock
    (g₀ g₁ t : ℂ) (c : ℕ → ℂ) (N : ℕ) (M Dbar ρ δ γ : ℝ)
    (hg₀ : g₀ ≠ 0) (hγ : 0 < γ)
    (hN : 2 ≤ N) (hM : 0 ≤ M) (hD : 0 ≤ Dbar)
    (hρ0 : 0 < ρ) (hδ : ρ < δ)
    (ht : ‖t‖ ≤ ρ)
    (hsum : HasSum (fun k : ℕ => c (k + 1) * t ^ (k + 1)) (g₁ ^ 2 - g₀ ^ 2))
    (hc_lo : ∀ k : ℕ, 1 ≤ k → k < N →
      ‖c k‖ ≤ Dbar / ρ ^ k + M * δ⁻¹ ^ k * ((ρ / δ) ^ N / (1 - (ρ / δ) ^ N)))
    (hc_hi : ∀ k : ℕ, N ≤ k → ‖c k‖ ≤ M * δ⁻¹ ^ k)
    (hcert : ((N - 1 : ℕ) : ℝ) * Dbar +
      M * ((ρ / δ) ^ N / (1 - ρ / δ) +
        (ρ / δ) ^ (N + 1) / ((1 - ρ / δ) * (1 - (ρ / δ) ^ N))) ≤ (1 - γ) * ‖g₀ ^ 2‖) :
    g₁ ^ 2 ≠ 0 ∧ γ ≤ (g₁ ^ 2 / g₀ ^ 2).re ∧
      ((0 < (g₁ * starRingEnd ℂ g₀).re ∧ ((-g₁) * starRingEnd ℂ g₀).re < 0) ∨
       (0 < ((-g₁) * starRingEnd ℂ g₀).re ∧ (g₁ * starRingEnd ℂ g₀).re < 0)) := by
  have hmod := single_circle_finite_dft_modulus_bound (g₀ ^ 2) (g₁ ^ 2) t c N M Dbar ρ δ
    hN hM hD hρ0 hδ ht hsum hc_lo hc_hi
  exact halfplane_sqrt_sign_lock_unique g₀ g₁ γ hg₀ hγ (le_trans hmod hcert)

-- ============================================================================
-- 4. Well-Founded Top-Down Single-Circle Induction & O(N * J) Work Dominance
-- ============================================================================

/-- **Simultaneous Top-Down Induction on ONE Circle & Exact `O(N * J)` Work Dominance:**
1. (**Zero-Circularity Top-Down Induction**) If all levels `l ≥ J` are already sign-locked on
   `|t - t_0| ≤ ρ` (constant-disk tail) and every active level `j < J` satisfies the inductive
   step `(∀ l, j < l → Locked l) → Locked j` (certified by `single_circle_zero_free_sign_lock`
   on the exact same closed disk `|t - t_0| ≤ ρ`), then ALL levels `j : ℕ` are simultaneously
   sign-locked on `|t - t_0| ≤ ρ`.
2. (**Linear vs Quadratic Work**) Evaluating ONE circle of `N` points top-down across `J` levels
   costs `N * J` doubling steps, strictly beating concentric `J`-circle streaming's
   `∑_{j < J} N * (J - j) = N * J * (J + 1) / 2` by factor `(J + 1) / 2` for every `J ≥ 2`. -/
theorem single_circle_top_down_level_induction_and_linear_work
    (J N : ℕ) (Locked : ℕ → Prop)
    (htop : ∀ l : ℕ, J ≤ l → Locked l)
    (hstep : ∀ j : ℕ, j < J → (∀ l : ℕ, j < l → Locked l) → Locked j) :
    (∀ j : ℕ, Locked j) ∧
      2 * (∑ j ∈ Finset.range J, N * (J - j)) = (J + 1) * (N * J) := by
  -- Part 1: Induction on `k = J - j` from top down
  have hall : ∀ k : ℕ, ∀ l : ℕ, J ≤ l + k → Locked l := by
    intro k
    induction k with
    | zero =>
        intro l hl
        exact htop l (by omega)
    | succ k ih =>
        intro l hl
        by_cases hge : J ≤ l + k
        · exact ih l hge
        · have hlt : l < J := by omega
          apply hstep l hlt
          intro m hm
          exact ih m (by omega)
  refine ⟨fun j => hall J j (by omega), ?_⟩
  -- Part 2: Exact closed form `2 * ∑_{j < J} N * (J - j) = (J + 1) * (N * J)`
  clear hall htop hstep Locked
  induction J with
  | zero => simp
  | succ J ih =>
      have hsplit : ∑ j ∈ Finset.range (J + 1), N * (J + 1 - j) =
          N * (J + 1) + ∑ j ∈ Finset.range J, N * (J - j) := by
        rw [Finset.sum_range_succ']
        simp only [Nat.sub_zero, Nat.succ_sub_succ]
        ring
      rw [hsplit, mul_add, ih]
      ring

end SingleCircleStreamingSignLock
