import Mathlib.Tactic
import Mathlib.Analysis.Complex.Basic
import Mathlib.Analysis.Normed.Group.InfiniteSum
import Mathlib.Analysis.SpecificLimits.Normed
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic

/-!
# ThetaSolver (Section 3): Single-Circle Finite-DFT Streaming Zero-Error Sign-Locking Certificate

Standalone Lean 4 module (14 public theorems, 0 `sorry`, 0 `admit`, 0 `native_decide`, standard axioms only).

Proves the algebraic/summable finite-DFT and aliasing variation bound removing the
`1 / (1 - ρ / ρ_c)` concentric-disk pole at `ρ = ρ_c` (given analytic Cauchy-series and
sample-derived coefficient-bound hypotheses `hc_lo`/`hc_hi`, which are verified in App. C.2
and computed in outward-rounded Arb ball arithmetic by `c_solver/src/stage1_stream_pc.c`):
- Streaming ONE circle of `N ≥ 2` scalar points `w_m = t_0 + ρ * e^{2 π i m / N}` into a real
  mean-modulus accumulator `D̄ = (1 / N) * ∑_m ‖G(w_m) - G(t_0)‖` certifies on the ENTIRE closed
  disk `‖t - t_0‖ ≤ ρ` (including the boundary `‖t - t_0‖ = ρ`):
    `‖G(t) - G(t_0)‖ ≤ (N - 1) * D̄ + M * ((ρ/δ)^N / (1 - ρ/δ) + (ρ/δ)^(N+1) / ((1 - ρ/δ) * (1 - (ρ/δ)^N)))`.
- The unshrunk Parseval bound covers every reused square root on the sampling circle.
  The two shrink bounds apply to terminal squares. The continuous-root lemma identifies
  the branch along a path in the certified disk. The abstract top-down lemma assumes
  the downward step, whose application to the duplication is proved in App. C.2.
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
-- 3b. Parseval L² α-Shrink Single-Circle Variation Bound (N-Free Factor 1!)
-- ============================================================================

private lemma geom_sq_partial_sum_le_one (α : ℝ) (hα2 : α ^ 2 ≤ 1 / 2) (m : ℕ) :
    ∑ k ∈ Finset.range m, (α ^ 2) ^ (k + 1) ≤ 1 := by
  have hlt1 : α ^ 2 < 1 := by linarith
  have hle := geom_partial_sum_shift_le (α ^ 2) (sq_nonneg α) hlt1 m
  have h1m : 0 < 1 - α ^ 2 := by linarith
  have hrat : α ^ 2 / (1 - α ^ 2) ≤ 1 := (div_le_one h1m).mpr (by linarith)
  exact le_trans hle hrat

/-- **Discrete DFT Parseval Identity (Exact `L²` Energy Conservation):**
For any `N ≥ 1`, samples `f : Fin N → ℂ`, and primitive `N`-th root of unity `ζ` (`ζ^N = 1`,
`∀ d ∈ (0, N), ζ^d ≠ 1`, `‖ζ‖ = 1`), the `N`-point DFT coefficients
`fhat k = (1 / N) * ∑ m, f m * (ζ ^ (k * m))` satisfy
`∑ k : Fin N, ‖fhat k‖ ^ 2 = (1 / N) * ∑ m : Fin N, ‖f m‖ ^ 2`. -/
theorem discrete_dft_parseval_identity
    {N : ℕ} (hN : 0 < N) (f : Fin N → ℂ) (ζ : ℂ)
    (hζ_pow : ζ ^ N = 1) (hζ_prim : ∀ d : ℕ, 0 < d → d < N → ζ ^ d ≠ 1)
    (hζ_norm : ‖ζ‖ = 1) :
    ∑ k : Fin N, ‖((N : ℂ)⁻¹ * ∑ m : Fin N, f m * ζ ^ (k.val * m.val))‖ ^ 2 =
      (1 / (N : ℝ)) * ∑ m : Fin N, ‖f m‖ ^ 2 := by
  have hNr : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr hN
  have hNc : (N : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr hN.ne'
  have hζ_conj : starRingEnd ℂ ζ * ζ = 1 := by
    have h1 : Complex.normSq ζ = 1 := by
      rw [Complex.normSq_eq_norm_sq, hζ_norm, one_pow]
    have h2 : ζ * starRingEnd ℂ ζ = 1 := by
      rw [Complex.mul_conj, h1]; simp
    simpa [mul_comm] using h2
  have hζ_inv : starRingEnd ℂ ζ = ζ⁻¹ := by
    have hζ0 : ζ ≠ 0 := by
      intro h0; rw [h0, norm_zero] at hζ_norm; norm_num at hζ_norm
    exact eq_inv_of_mul_eq_one_left hζ_conj
  have hortho : ∀ m₁ m₂ : Fin N,
      ∑ k : Fin N, ζ ^ (k.val * m₁.val) * starRingEnd ℂ (ζ ^ (k.val * m₂.val)) =
        if m₁ = m₂ then (N : ℂ) else 0 := by
    intro m₁ m₂
    have hterm : ∀ k : Fin N,
        ζ ^ (k.val * m₁.val) * starRingEnd ℂ (ζ ^ (k.val * m₂.val)) =
          (ζ ^ ((m₁.val + N - m₂.val) % N)) ^ k.val := by
      intro k
      rw [map_pow, hζ_inv]
      have hζ0 : ζ ≠ 0 := by
        intro h0; rw [h0, norm_zero] at hζ_norm; norm_num at hζ_norm
      have hmod : ∀ n : ℕ, ζ ^ (n % N) = ζ ^ n := by
        intro n
        conv_rhs => rw [← Nat.div_add_mod n N]
        rw [pow_add, pow_mul, hζ_pow, one_pow, one_mul]
      rw [← pow_mul, mul_comm ((m₁.val + N - m₂.val) % N) k.val,
          show ζ ^ (k.val * ((m₁.val + N - m₂.val) % N)) =
               (ζ ^ ((m₁.val + N - m₂.val) % N)) ^ k.val by rw [← pow_mul, mul_comm],
          hmod, ← pow_mul]
      have hge : m₂.val ≤ m₁.val + N := by omega
      have hmul_eq : k.val * (m₁.val + N - m₂.val) + k.val * m₂.val =
          k.val * m₁.val + k.val * N := by
        have := Nat.sub_add_cancel hge
        nlinarith
      apply mul_right_cancel₀ (pow_ne_zero (k.val * m₂.val) hζ0)
      rw [mul_assoc, inv_pow, inv_mul_cancel₀ (pow_ne_zero (k.val * m₂.val) hζ0), mul_one,
          ← pow_add, mul_comm (m₁.val + N - m₂.val) k.val, hmul_eq, pow_add, pow_mul,
          mul_comm k.val N, pow_mul, hζ_pow, one_pow, mul_one]
    simp_rw [hterm]
    split_ifs with heq
    · subst heq
      simp
    · set d := (m₁.val + N - m₂.val) % N with hd_def
      have hd_pos : 0 < d := by
        have hne : m₁.val ≠ m₂.val := fun h => heq (Fin.ext h)
        by_contra h0
        have hdz : d = 0 := Nat.eq_zero_of_le_zero (Nat.not_lt.mp h0)
        have hdvd : N ∣ m₁.val + N - m₂.val := Nat.dvd_of_mod_eq_zero hdz
        obtain ⟨q, hq⟩ := hdvd
        have hlt1 := m₁.isLt
        have hlt2 := m₂.isLt
        have hpos : 0 < m₁.val + N - m₂.val := by omega
        have hlt2N : m₁.val + N - m₂.val < 2 * N := by omega
        have hq_eq : q = 1 := by nlinarith
        rw [hq_eq, mul_one] at hq
        omega
      have hd_lt : d < N := Nat.mod_lt _ hN
      have hne1 : ζ ^ d ≠ 1 := hζ_prim d hd_pos hd_lt
      rw [Fin.sum_univ_eq_sum_range (fun k => (ζ ^ d) ^ k) N, geom_sum_eq hne1]
      rw [← pow_mul, mul_comm d N, pow_mul, hζ_pow, one_pow, sub_self, zero_div]
  -- Expand ‖fhat k‖^2 = (1 / N^2) * ∑ m₁, ∑ m₂, f m₁ * conj(f m₂) * ζ^{k m₁} * conj(ζ^{k m₂})
  have hcast : (((∑ k : Fin N, ‖((N : ℂ)⁻¹ * ∑ m : Fin N, f m * ζ ^ (k.val * m.val))‖ ^ 2) : ℝ) : ℂ) =
      (((1 / (N : ℝ)) * ∑ m : Fin N, ‖f m‖ ^ 2 : ℝ) : ℂ) := by
    push_cast
    have hnorm_eq : ∀ z : ℂ, ((‖z‖ : ℂ) ^ 2) = z * starRingEnd ℂ z := by
      intro z
      rw [Complex.mul_conj, Complex.normSq_eq_norm_sq, Complex.ofReal_pow]
    simp_rw [hnorm_eq, map_mul, map_inv₀, map_natCast, map_sum, map_mul]
    have hpull : ∀ k : Fin N,
        (N : ℂ)⁻¹ * (∑ m : Fin N, f m * ζ ^ (k.val * m.val)) *
          ((N : ℂ)⁻¹ * ∑ m : Fin N, starRingEnd ℂ (f m) * starRingEnd ℂ (ζ ^ (k.val * m.val))) =
        (N : ℂ)⁻¹ * (N : ℂ)⁻¹ *
          ∑ m₁ : Fin N, ∑ m₂ : Fin N,
            (f m₁ * starRingEnd ℂ (f m₂)) *
              (ζ ^ (k.val * m₁.val) * starRingEnd ℂ (ζ ^ (k.val * m₂.val))) := by
      intro k
      rw [mul_mul_mul_comm, Finset.sum_mul_sum]
      have hring : ∀ m₁ m₂ : Fin N,
          f m₁ * ζ ^ (k.val * m₁.val) * (starRingEnd ℂ (f m₂) * starRingEnd ℂ (ζ ^ (k.val * m₂.val))) =
          f m₁ * starRingEnd ℂ (f m₂) * (ζ ^ (k.val * m₁.val) * starRingEnd ℂ (ζ ^ (k.val * m₂.val))) := by
        intro m₁ m₂; ring
      simp_rw [hring]
    simp_rw [hpull, ← Finset.mul_sum]
    rw [Finset.sum_comm]
    have hswap :
        ∑ m₁ : Fin N, ∑ k : Fin N, ∑ m₂ : Fin N,
          f m₁ * starRingEnd ℂ (f m₂) * (ζ ^ (k.val * m₁.val) * starRingEnd ℂ (ζ ^ (k.val * m₂.val))) =
        ∑ m₁ : Fin N, ∑ m₂ : Fin N,
          f m₁ * starRingEnd ℂ (f m₂) *
            ∑ k : Fin N, (ζ ^ (k.val * m₁.val) * starRingEnd ℂ (ζ ^ (k.val * m₂.val))) := by
      refine Finset.sum_congr rfl fun m₁ _ => ?_
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun m₂ _ => ?_
      rw [← Finset.mul_sum]
    rw [hswap]
    simp_rw [hortho]
    have hdiag :
        ∑ m₁ : Fin N, ∑ m₂ : Fin N, f m₁ * starRingEnd ℂ (f m₂) * (if m₁ = m₂ then (N : ℂ) else 0) =
        (N : ℂ) * ∑ m : Fin N, f m * starRingEnd ℂ (f m) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun m₁ _ => ?_
      simp [mul_comm]
    rw [hdiag]
    field_simp [hNc]
  exact Complex.ofReal_injective hcast

private theorem variation_of_prefix_bound
    (G₀ G₁ t : ℂ) (c fhat : ℕ → ℂ) (N : ℕ) (M D_rms r ρ δ : ℝ)
    (hN : 2 ≤ N) (hM : 0 ≤ M)
    (hr0 : 0 < r) (hα : r ≤ ρ) (hδ : ρ < δ)
    (ht : ‖t‖ ≤ r)
    (hsum : HasSum (fun k : ℕ => c (k + 1) * t ^ (k + 1)) (G₁ - G₀))
    (hc_lo : ∀ k : ℕ, 1 ≤ k → k < N →
      ‖c k‖ ≤ ‖fhat k‖ / ρ ^ k + M * δ⁻¹ ^ k * ((ρ / δ) ^ N / (1 - (ρ / δ) ^ N)))
    (hcs_lin : ∑ k ∈ Finset.range (N - 1), ‖fhat (k + 1)‖ * (r / ρ) ^ (k + 1) ≤ D_rms)
    (hc_hi : ∀ k : ℕ, N ≤ k → ‖c k‖ ≤ M * δ⁻¹ ^ k) :
    ‖G₁ - G₀‖ ≤
      D_rms +
      M * ((r / δ) ^ N / (1 - r / δ) +
        (r / δ) * (ρ / δ) ^ N / ((1 - r / δ) * (1 - (ρ / δ) ^ N))) := by
  have hρ0 : 0 < ρ := by linarith
  have hδ0 : 0 < δ := lt_trans hρ0 hδ
  have hrltδ : r < δ := lt_of_le_of_lt hα hδ
  have hp0 : 0 < r / δ := div_pos hr0 hδ0
  have hp1 : r / δ < 1 := (div_lt_one hδ0).mpr hrltδ
  have hq0 : 0 < ρ / δ := div_pos hρ0 hδ0
  have hq1 : ρ / δ < 1 := (div_lt_one hδ0).mpr hδ
  have hNpos : 0 < N := by omega
  have hqN1 : (ρ / δ) ^ N < 1 := pow_lt_one₀ hq0.le hq1 (Nat.ne_of_gt hNpos)
  have h1mp : 0 < 1 - r / δ := sub_pos.mpr hp1
  have h1mqN : 0 < 1 - (ρ / δ) ^ N := sub_pos.mpr hqN1
  set m := N - 1 with hm_def
  -- 1. Tail degrees ≥ N bounded by M * (r / δ)^N / (1 - r / δ)
  have htail_has : HasSum (fun j : ℕ => c (j + N) * t ^ (j + N))
      ((G₁ - G₀) - ∑ k ∈ Finset.range m, c (k + 1) * t ^ (k + 1)) := by
    have hshift := (hasSum_nat_add_iff' m).mpr hsum
    refine hshift.congr_fun fun j => ?_
    have hj : j + m + 1 = j + N := by omega
    rw [hj]
  have htail_dom : ∀ j : ℕ, ‖c (j + N) * t ^ (j + N)‖ ≤ (M * (r / δ) ^ N) * (r / δ) ^ j := by
    intro j
    rw [norm_mul, norm_pow]
    have hcj : ‖c (j + N)‖ ≤ M * δ⁻¹ ^ (j + N) := hc_hi (j + N) (Nat.le_add_left N j)
    have htj : ‖t‖ ^ (j + N) ≤ r ^ (j + N) := pow_le_pow_left₀ (norm_nonneg t) ht (j + N)
    calc ‖c (j + N)‖ * ‖t‖ ^ (j + N)
        ≤ (M * δ⁻¹ ^ (j + N)) * r ^ (j + N) :=
          mul_le_mul hcj htj (pow_nonneg (norm_nonneg t) _)
            (mul_nonneg hM (pow_nonneg (inv_nonneg.mpr hδ0.le) _))
      _ = M * (r / δ) ^ (j + N) := by
          rw [div_eq_mul_inv, mul_pow, mul_comm (r ^ (j + N)) (δ⁻¹ ^ (j + N))]; ring
      _ = (M * (r / δ) ^ N) * (r / δ) ^ j := by rw [pow_add]; ring
  have hgeom_tail : HasSum (fun j : ℕ => (M * (r / δ) ^ N) * (r / δ) ^ j)
      ((M * (r / δ) ^ N) * (1 - r / δ)⁻¹) :=
    (hasSum_geometric_of_lt_one hp0.le hp1).mul_left (M * (r / δ) ^ N)
  have htail_norm : ‖(G₁ - G₀) - ∑ k ∈ Finset.range m, c (k + 1) * t ^ (k + 1)‖ ≤
      M * ((r / δ) ^ N / (1 - r / δ)) := by
    have hsum_norm : Summable (fun j : ℕ => ‖c (j + N) * t ^ (j + N)‖) :=
      Summable.of_nonneg_of_le (fun j => norm_nonneg _) htail_dom hgeom_tail.summable
    have hle : ‖(G₁ - G₀) - ∑ k ∈ Finset.range m, c (k + 1) * t ^ (k + 1)‖ ≤
        (M * (r / δ) ^ N) * (1 - r / δ)⁻¹ := by
      rw [← htail_has.tsum_eq]
      calc ‖∑' j : ℕ, c (j + N) * t ^ (j + N)‖
          ≤ ∑' j : ℕ, ‖c (j + N) * t ^ (j + N)‖ := norm_tsum_le_tsum_norm hsum_norm
        _ ≤ ∑' j : ℕ, (M * (r / δ) ^ N) * (r / δ) ^ j :=
            hsum_norm.tsum_le_tsum htail_dom hgeom_tail.summable
        _ = (M * (r / δ) ^ N) * (1 - r / δ)⁻¹ := hgeom_tail.tsum_eq
    calc ‖(G₁ - G₀) - ∑ k ∈ Finset.range m, c (k + 1) * t ^ (k + 1)‖
        ≤ (M * (r / δ) ^ N) * (1 - r / δ)⁻¹ := hle
      _ = M * ((r / δ) ^ N / (1 - r / δ)) := by rw [div_eq_mul_inv]; ring
  have hpref_norm : ‖∑ k ∈ Finset.range m, c (k + 1) * t ^ (k + 1)‖ ≤
      D_rms + M * ((r / δ) * (ρ / δ) ^ N / ((1 - r / δ) * (1 - (ρ / δ) ^ N))) := by
    have hterm : ∀ k ∈ Finset.range m,
        ‖c (k + 1) * t ^ (k + 1)‖ ≤
          ‖fhat (k + 1)‖ * (r / ρ) ^ (k + 1) +
            (M * ((ρ / δ) ^ N / (1 - (ρ / δ) ^ N))) * (r / δ) ^ (k + 1) := by
      intro k hk
      have hkm : k < m := Finset.mem_range.mp hk
      have hk1 : 1 ≤ k + 1 := Nat.succ_le_succ (Nat.zero_le k)
      have hkN : k + 1 < N := by omega
      have hck := hc_lo (k + 1) hk1 hkN
      have htk : ‖t‖ ^ (k + 1) ≤ r ^ (k + 1) := pow_le_pow_left₀ (norm_nonneg t) ht (k + 1)
      have hρk : 0 < ρ ^ (k + 1) := pow_pos hρ0 (k + 1)
      have hrhs_nn : 0 ≤ ‖fhat (k + 1)‖ / ρ ^ (k + 1) +
          M * δ⁻¹ ^ (k + 1) * ((ρ / δ) ^ N / (1 - (ρ / δ) ^ N)) := by
        apply add_nonneg (div_nonneg (norm_nonneg _) hρk.le)
        exact mul_nonneg (mul_nonneg hM (pow_nonneg (inv_nonneg.mpr hδ0.le) _))
          (div_nonneg (pow_nonneg hq0.le N) h1mqN.le)
      rw [norm_mul, norm_pow]
      calc ‖c (k + 1)‖ * ‖t‖ ^ (k + 1)
          ≤ (‖fhat (k + 1)‖ / ρ ^ (k + 1) +
              M * δ⁻¹ ^ (k + 1) * ((ρ / δ) ^ N / (1 - (ρ / δ) ^ N))) * r ^ (k + 1) :=
            mul_le_mul hck htk (pow_nonneg (norm_nonneg t) _) hrhs_nn
        _ = ‖fhat (k + 1)‖ * (r / ρ) ^ (k + 1) +
              (M * ((ρ / δ) ^ N / (1 - (ρ / δ) ^ N))) * (r / δ) ^ (k + 1) := by
            have hd1 : ‖fhat (k + 1)‖ / ρ ^ (k + 1) * r ^ (k + 1) =
                ‖fhat (k + 1)‖ * (r / ρ) ^ (k + 1) := by
              rw [div_pow]; ring
            have hd2 : δ⁻¹ ^ (k + 1) * r ^ (k + 1) = (r / δ) ^ (k + 1) := by
              rw [div_eq_mul_inv, mul_pow, mul_comm]
            calc (‖fhat (k + 1)‖ / ρ ^ (k + 1) +
                    M * δ⁻¹ ^ (k + 1) * ((ρ / δ) ^ N / (1 - (ρ / δ) ^ N))) * r ^ (k + 1)
                = ‖fhat (k + 1)‖ / ρ ^ (k + 1) * r ^ (k + 1) +
                    M * ((ρ / δ) ^ N / (1 - (ρ / δ) ^ N)) * (δ⁻¹ ^ (k + 1) * r ^ (k + 1)) := by ring
              _ = ‖fhat (k + 1)‖ * (r / ρ) ^ (k + 1) +
                    (M * ((ρ / δ) ^ N / (1 - (ρ / δ) ^ N))) * (r / δ) ^ (k + 1) := by rw [hd1, hd2]
    have hsum_le : ∑ k ∈ Finset.range m, ‖c (k + 1) * t ^ (k + 1)‖ ≤
        ∑ k ∈ Finset.range m,
          (‖fhat (k + 1)‖ * (r / ρ) ^ (k + 1) +
            (M * ((ρ / δ) ^ N / (1 - (ρ / δ) ^ N))) * (r / δ) ^ (k + 1)) :=
      Finset.sum_le_sum hterm
    rw [Finset.sum_add_distrib, ← Finset.mul_sum] at hsum_le
    have hgeom_p := geom_partial_sum_shift_le (r / δ) hp0.le hp1 m
    have hc_nn : 0 ≤ M * ((ρ / δ) ^ N / (1 - (ρ / δ) ^ N)) :=
      mul_nonneg hM (div_nonneg (pow_nonneg hq0.le N) h1mqN.le)
    have hmul_p := mul_le_mul_of_nonneg_left hgeom_p hc_nn
    have halg : (M * ((ρ / δ) ^ N / (1 - (ρ / δ) ^ N))) * ((r / δ) / (1 - r / δ)) =
        M * ((r / δ) * (ρ / δ) ^ N / ((1 - r / δ) * (1 - (ρ / δ) ^ N))) := by
      field_simp [h1mp.ne', h1mqN.ne']
    calc ‖∑ k ∈ Finset.range m, c (k + 1) * t ^ (k + 1)‖
        ≤ ∑ k ∈ Finset.range m, ‖c (k + 1) * t ^ (k + 1)‖ := norm_sum_le _ _
      _ ≤ D_rms + (M * ((ρ / δ) ^ N / (1 - (ρ / δ) ^ N))) * ((r / δ) / (1 - r / δ)) := by linarith
      _ = D_rms + M * ((r / δ) * (ρ / δ) ^ N / ((1 - r / δ) * (1 - (ρ / δ) ^ N))) := by rw [halg]
  have htri : ‖G₁ - G₀‖ ≤ ‖∑ k ∈ Finset.range m, c (k + 1) * t ^ (k + 1)‖ +
      ‖(G₁ - G₀) - ∑ k ∈ Finset.range m, c (k + 1) * t ^ (k + 1)‖ := by
    have heq : G₁ - G₀ = (∑ k ∈ Finset.range m, c (k + 1) * t ^ (k + 1)) +
        ((G₁ - G₀) - ∑ k ∈ Finset.range m, c (k + 1) * t ^ (k + 1)) := by ring
    calc ‖G₁ - G₀‖ = ‖(∑ k ∈ Finset.range m, c (k + 1) * t ^ (k + 1)) +
            ((G₁ - G₀) - ∑ k ∈ Finset.range m, c (k + 1) * t ^ (k + 1))‖ := by rw [← heq]
      _ ≤ _ := norm_add_le _ _
  linarith

/-- **Parseval `L²` `α`-Shrink Single-Circle Variation Bound (`N`-Free Factor `1`!):**
For ANY `N ≥ 2`, step radius `0 < r`, sampling radius `ρ` with `r / ρ ≤ 7 / 10` (so
`(r / ρ)² ≤ 49 / 100 ≤ 1 / 2`, giving Cauchy–Schwarz geometric factor `≤ 1` independent of `N`),
analyticity radius `ρ < δ`, majorant `M ≥ 0`, `L²` RMS sample variation `D_rms ≥ 0`
(`∑_{k=1}^{N-1} ‖fhat k‖² ≤ D_rms²`), and ANY `t : ℂ` on the closed step disk `‖t‖ ≤ r`:
  `‖G₁ - G₀‖ ≤ D_rms + M * ((r/δ)^N / (1 - r/δ) + (r/δ) * (ρ/δ)^N / ((1 - r/δ) * (1 - (ρ/δ)^N)))`. -/
theorem single_circle_parseval_shrink_bound
    (G₀ G₁ t : ℂ) (c fhat : ℕ → ℂ) (N : ℕ) (M D_rms r ρ δ : ℝ)
    (hN : 2 ≤ N) (hM : 0 ≤ M) (hD : 0 ≤ D_rms)
    (hr0 : 0 < r) (hα : 10 * r ≤ 7 * ρ) (hδ : ρ < δ)
    (ht : ‖t‖ ≤ r)
    (hsum : HasSum (fun k : ℕ => c (k + 1) * t ^ (k + 1)) (G₁ - G₀))
    (hc_lo : ∀ k : ℕ, 1 ≤ k → k < N →
      ‖c k‖ ≤ ‖fhat k‖ / ρ ^ k + M * δ⁻¹ ^ k * ((ρ / δ) ^ N / (1 - (ρ / δ) ^ N)))
    (hparseval : ∑ k ∈ Finset.range (N - 1), ‖fhat (k + 1)‖ ^ 2 ≤ D_rms ^ 2)
    (hc_hi : ∀ k : ℕ, N ≤ k → ‖c k‖ ≤ M * δ⁻¹ ^ k) :
    ‖G₁ - G₀‖ ≤
      D_rms +
      M * ((r / δ) ^ N / (1 - r / δ) +
        (r / δ) * (ρ / δ) ^ N / ((1 - r / δ) * (1 - (ρ / δ) ^ N))) := by
  have hρ0 : 0 < ρ := by linarith
  have hα0 : 0 < r / ρ := div_pos hr0 hρ0
  have hα_le : r / ρ ≤ 7 / 10 := (div_le_iff₀ hρ0).mpr (by linarith)
  have hα_sq : (r / ρ) ^ 2 ≤ 1 / 2 := by nlinarith
  set m := N - 1
  -- 2. Finite prefix degrees 1..N-1: Cauchy-Schwarz on ∑ ‖fhat(k+1)‖ * (r/ρ)^(k+1) ≤ D_rms
  have hcs_sq : (∑ k ∈ Finset.range m, ‖fhat (k + 1)‖ * (r / ρ) ^ (k + 1)) ^ 2 ≤ D_rms ^ 2 := by
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.range m)
      (fun k => ‖fhat (k + 1)‖) (fun k => (r / ρ) ^ (k + 1))
    have hgeom1 : ∑ k ∈ Finset.range m, ((r / ρ) ^ (k + 1)) ^ 2 ≤ 1 := by
      have hrw : ∀ k : ℕ, ((r / ρ) ^ (k + 1)) ^ 2 = ((r / ρ) ^ 2) ^ (k + 1) := by
        intro k; rw [← pow_mul, ← pow_mul, mul_comm]
      simp_rw [hrw]
      exact geom_sq_partial_sum_le_one (r / ρ) hα_sq m
    have hnn1 : 0 ≤ ∑ k ∈ Finset.range m, ‖fhat (k + 1)‖ ^ 2 :=
      Finset.sum_nonneg fun _ _ => sq_nonneg _
    have hnn2 : 0 ≤ ∑ k ∈ Finset.range m, ((r / ρ) ^ (k + 1)) ^ 2 :=
      Finset.sum_nonneg fun _ _ => sq_nonneg _
    calc (∑ k ∈ Finset.range m, ‖fhat (k + 1)‖ * (r / ρ) ^ (k + 1)) ^ 2
        ≤ (∑ k ∈ Finset.range m, ‖fhat (k + 1)‖ ^ 2) *
            (∑ k ∈ Finset.range m, ((r / ρ) ^ (k + 1)) ^ 2) := hcs
      _ ≤ D_rms ^ 2 * 1 := mul_le_mul hparseval hgeom1 hnn2 (sq_nonneg D_rms)
      _ = D_rms ^ 2 := mul_one _
  have hcs_lin : ∑ k ∈ Finset.range m, ‖fhat (k + 1)‖ * (r / ρ) ^ (k + 1) ≤ D_rms := by
    have hnn : 0 ≤ ∑ k ∈ Finset.range m, ‖fhat (k + 1)‖ * (r / ρ) ^ (k + 1) :=
      Finset.sum_nonneg fun k _ => mul_nonneg (norm_nonneg _) (pow_nonneg hα0.le _)
    nlinarith [sq_nonneg (D_rms - ∑ k ∈ Finset.range m, ‖fhat (k + 1)‖ * (r / ρ) ^ (k + 1))]
  exact variation_of_prefix_bound G₀ G₁ t c fhat N M D_rms r ρ δ hN hM hr0
    (by linarith) hδ ht hsum hc_lo hcs_lin hc_hi

private lemma sum_norm_le_sqrt_count (v : ℕ → ℂ) (m : ℕ) (D : ℝ)
    (hD : 0 ≤ D) (he : ∑ k ∈ Finset.range m, ‖v k‖ ^ 2 ≤ D ^ 2) :
    ∑ k ∈ Finset.range m, ‖v k‖ ≤ Real.sqrt (m : ℝ) * D := by
  have h := Finset.sum_mul_sq_le_sq_mul_sq (Finset.range m) (fun _ => (1 : ℝ)) (fun k => ‖v k‖)
  simp only [one_mul, one_pow, Finset.sum_const, Finset.card_range, nsmul_eq_mul, mul_one] at h
  have hs : (∑ k ∈ Finset.range m, ‖v k‖) ^ 2 ≤ (Real.sqrt (m : ℝ) * D) ^ 2 := by
    rw [mul_pow, Real.sq_sqrt (by positivity : 0 ≤ (m : ℝ))]
    exact h.trans (mul_le_mul_of_nonneg_left he (by positivity))
  exact le_of_sq_le_sq hs (by positivity)

/-- Variation on the **sampling disk**, including its boundary. The first
bound uses all N-1 nonconstant modes. The second isolates mode one. -/
theorem single_circle_parseval_outer_bound
    (G₀ G₁ t : ℂ) (c fhat : ℕ → ℂ) (N : ℕ) (M D_rms R₂ ρ δ : ℝ)
    (hN : 2 ≤ N) (hM : 0 ≤ M) (hD : 0 ≤ D_rms)
    (hρ : 0 < ρ) (hR : 0 ≤ R₂) (he : D_rms ^ 2 - ‖fhat 1‖ ^ 2 ≤ R₂ ^ 2) (hδ : ρ < δ)
    (ht : ‖t‖ ≤ ρ)
    (hsum : HasSum (fun k : ℕ => c (k + 1) * t ^ (k + 1)) (G₁ - G₀))
    (hc_lo : ∀ k : ℕ, 1 ≤ k → k < N →
      ‖c k‖ ≤ ‖fhat k‖ / ρ ^ k + M * δ⁻¹ ^ k * ((ρ / δ) ^ N / (1 - (ρ / δ) ^ N)))
    (hparseval : ∑ k ∈ Finset.range (N - 1), ‖fhat (k + 1)‖ ^ 2 ≤ D_rms ^ 2)
    (hc_hi : ∀ k : ℕ, N ≤ k → ‖c k‖ ≤ M * δ⁻¹ ^ k) :
    ‖G₁ - G₀‖ ≤
      min (Real.sqrt ((N - 1 : ℕ) : ℝ) * D_rms)
          (‖fhat 1‖ + Real.sqrt ((N - 2 : ℕ) : ℝ) * R₂) +
      M * ((ρ / δ) ^ N / (1 - ρ / δ) +
        (ρ / δ) * (ρ / δ) ^ N / ((1 - ρ / δ) * (1 - (ρ / δ) ^ N))) := by
  apply variation_of_prefix_bound G₀ G₁ t c fhat N M _ ρ ρ δ hN hM hρ le_rfl hδ ht hsum hc_lo _ hc_hi
  simp only [div_self hρ.ne', one_pow, mul_one]
  refine le_min (sum_norm_le_sqrt_count (fun k => fhat (k + 1)) _ _ hD hparseval) ?_
  have hsplit : N - 1 = N - 2 + 1 := by omega
  rw [hsplit, Finset.sum_range_succ'] at hparseval ⊢
  simp only [Nat.zero_add] at hparseval ⊢
  rw [add_comm]
  apply add_le_add_right
  exact sum_norm_le_sqrt_count (fun k => fhat (k + 1 + 1)) _ _ hR (by linarith)

/-- A continuous root along a radius must keep the sign of its center.
The square variation hypothesis must hold all the way to the endpoint. -/
theorem continuous_root_sign_lock (g : ℝ → ℂ) (γ : ℝ)
    (hc : ContinuousOn g (Set.Icc 0 1)) (h0 : g 0 ≠ 0) (hγ : 0 < γ)
    (hv : ∀ t ∈ Set.Icc (0 : ℝ) 1, ‖g t ^ 2 - g 0 ^ 2‖ ≤ (1 - γ) * ‖g 0 ^ 2‖) :
    0 < (g 1 * starRingEnd ℂ (g 0)).re := by
  let d := fun t => (g t * starRingEnd ℂ (g 0)).re
  have hd : ContinuousOn d (Set.Icc 0 1) :=
    Complex.continuous_re.comp_continuousOn (hc.mul continuousOn_const)
  have hd0 : 0 ≤ d 0 := by
    simp [d]
    exact add_nonneg (mul_self_nonneg _) (mul_self_nonneg _)
  by_contra! h
  obtain ⟨t, ht, he⟩ := intermediate_value_Icc' (zero_le_one : (0 : ℝ) ≤ 1) hd
    (show (0 : ℝ) ∈ Set.Icc (d 1) (d 0) from ⟨h, hd0⟩)
  rcases (halfplane_sqrt_sign_lock_unique (g 0) (g t) γ h0 hγ (hv t ht)).2.2 with hp | hn
  · exact hp.1.ne he.symm
  · exact hn.2.ne he

/-- **Parseval `L²` `α`-Shrink Zero-Error Sign-Locking Certificate (Full Composition):**
Composes `single_circle_parseval_shrink_bound` with `halfplane_sqrt_sign_lock_unique`. -/
theorem single_circle_parseval_zero_free_sign_lock
    (g₀ g₁ t : ℂ) (c fhat : ℕ → ℂ) (N : ℕ) (M D_rms r ρ δ γ : ℝ)
    (hg₀ : g₀ ≠ 0) (hγ : 0 < γ)
    (hN : 2 ≤ N) (hM : 0 ≤ M) (hD : 0 ≤ D_rms)
    (hr0 : 0 < r) (hα : 10 * r ≤ 7 * ρ) (hδ : ρ < δ)
    (ht : ‖t‖ ≤ r)
    (hsum : HasSum (fun k : ℕ => c (k + 1) * t ^ (k + 1)) (g₁ ^ 2 - g₀ ^ 2))
    (hc_lo : ∀ k : ℕ, 1 ≤ k → k < N →
      ‖c k‖ ≤ ‖fhat k‖ / ρ ^ k + M * δ⁻¹ ^ k * ((ρ / δ) ^ N / (1 - (ρ / δ) ^ N)))
    (hparseval : ∑ k ∈ Finset.range (N - 1), ‖fhat (k + 1)‖ ^ 2 ≤ D_rms ^ 2)
    (hc_hi : ∀ k : ℕ, N ≤ k → ‖c k‖ ≤ M * δ⁻¹ ^ k)
    (hcert : D_rms +
      M * ((r / δ) ^ N / (1 - r / δ) +
        (r / δ) * (ρ / δ) ^ N / ((1 - r / δ) * (1 - (ρ / δ) ^ N))) ≤ (1 - γ) * ‖g₀ ^ 2‖) :
    g₁ ^ 2 ≠ 0 ∧ γ ≤ (g₁ ^ 2 / g₀ ^ 2).re ∧
      ((0 < (g₁ * starRingEnd ℂ g₀).re ∧ ((-g₁) * starRingEnd ℂ g₀).re < 0) ∨
       (0 < ((-g₁) * starRingEnd ℂ g₀).re ∧ (g₁ * starRingEnd ℂ g₀).re < 0)) := by
  have hmod := single_circle_parseval_shrink_bound (g₀ ^ 2) (g₁ ^ 2) t c fhat N M D_rms r ρ δ
    hN hM hD hr0 hα hδ ht hsum hc_lo hparseval hc_hi
  exact halfplane_sqrt_sign_lock_unique g₀ g₁ γ hg₀ hγ (le_trans hmod hcert)

-- ============================================================================
-- 3c. Exact Real-Axis X = 0 Sharp Majorant & Parseval k = 1 Mode Extraction
-- ============================================================================

/-- **Exact Real-Axis `X = 0` Sharp Majorant (Triangle Inequality):**
Since Stage 1 holds `X` and `u` fixed while varying `t` in the right half-plane `Re(t) ≥ τ_min`,
every lattice term has unit-modulus phase `‖phase v‖ ≤ 1` and non-negative excess `Δ v ≥ 0`,
so `‖∑_v exp(-t · Δ v) · phase v‖ ≤ ∑_v exp(-τ_min · Δ v) =: g_real` and `‖g^2‖ ≤ g_real^2`. -/
theorem x_zero_majorant_triangle_bound
    {ι : Type*} (Δ : ι → ℝ) (phase : ι → ℂ) (t : ℂ) (τ_min : ℝ) (g : ℂ) (g_real : ℝ)
    (hΔ : ∀ v, 0 ≤ Δ v) (hph : ∀ v, ‖phase v‖ ≤ 1) (hre : τ_min ≤ t.re)
    (hg : HasSum (fun v => Complex.exp (-(t * (Δ v : ℂ))) * phase v) g)
    (hr : HasSum (fun v => Real.exp (-(τ_min * Δ v))) g_real) :
    ‖g‖ ≤ g_real ∧ ‖g ^ 2‖ ≤ g_real ^ 2 := by
  have hdom : ∀ v, ‖Complex.exp (-(t * (Δ v : ℂ))) * phase v‖ ≤ Real.exp (-(τ_min * Δ v)) := by
    intro v
    rw [norm_mul, Complex.norm_exp]
    have hre_eq : (-(t * (Δ v : ℂ))).re = -(t.re * Δ v) := by
      simp [Complex.mul_re]
    rw [hre_eq]
    have hexp : Real.exp (-(t.re * Δ v)) ≤ Real.exp (-(τ_min * Δ v)) := by
      apply Real.exp_le_exp.mpr
      nlinarith [hΔ v]
    calc Real.exp (-(t.re * Δ v)) * ‖phase v‖
        ≤ Real.exp (-(t.re * Δ v)) * 1 :=
          mul_le_mul_of_nonneg_left (hph v) (Real.exp_pos _).le
      _ = Real.exp (-(t.re * Δ v)) := mul_one _
      _ ≤ Real.exp (-(τ_min * Δ v)) := hexp
  have hsumm : Summable (fun v => ‖Complex.exp (-(t * (Δ v : ℂ))) * phase v‖) :=
    Summable.of_nonneg_of_le (fun _ => norm_nonneg _) hdom hr.summable
  have hg_le : ‖g‖ ≤ g_real := by
    rw [← hg.tsum_eq, ← hr.tsum_eq]
    calc ‖∑' v, Complex.exp (-(t * (Δ v : ℂ))) * phase v‖
        ≤ ∑' v, ‖Complex.exp (-(t * (Δ v : ℂ))) * phase v‖ := norm_tsum_le_tsum_norm hsumm
      _ ≤ ∑' v, Real.exp (-(τ_min * Δ v)) := hsumm.tsum_le_tsum hdom hr.summable
  refine ⟨hg_le, ?_⟩
  rw [norm_pow]
  have hnn : 0 ≤ ‖g‖ := norm_nonneg g
  nlinarith

private lemma geom_sq_tail2_le_pythag (α : ℝ) (hα0 : 0 ≤ α) (hα : α ≤ 4 / 5) (m : ℕ) :
    ∑ k ∈ Finset.range m, ((α ^ 2) ^ (k + 2)) ≤ (16 / 15 : ℝ) ^ 2 := by
  have hlt1 : α ^ 2 < 1 := by nlinarith
  have hfac : ∀ k : ℕ, (α ^ 2) ^ (k + 2) = α ^ 2 * (α ^ 2) ^ (k + 1) := by
    intro k; rw [pow_succ']
  simp_rw [hfac, ← Finset.mul_sum]
  have hsum := geom_partial_sum_shift_le (α ^ 2) (sq_nonneg α) hlt1 m
  have h1m : 0 < 1 - α ^ 2 := by nlinarith
  have hstep1 : α ^ 2 * ∑ k ∈ Finset.range m, (α ^ 2) ^ (k + 1) ≤ α ^ 2 * (α ^ 2 / (1 - α ^ 2)) :=
    mul_le_mul_of_nonneg_left hsum (sq_nonneg α)
  have hrat : α ^ 2 * (α ^ 2 / (1 - α ^ 2)) ≤ (16 / 15 : ℝ) ^ 2 := by
    have hnum : α ^ 2 * α ^ 2 ≤ (16 / 15 : ℝ) ^ 2 * (1 - α ^ 2) := by
      have ha2 : α ^ 2 ≤ 16 / 25 := by nlinarith
      nlinarith [sq_nonneg (α ^ 2)]
    rw [mul_div_assoc', div_le_iff₀ h1m]
    exact hnum
  exact le_trans hstep1 hrat

/-- **Parseval `L²` `k = 1` Linear-Mode Extraction Bound (`α = 4/5`, Exact `(3,4,5)` Triple):**
Extracting the single scalar complex DFT mode `fhat 1` eliminates the `1/α` linear inflation
completely (`1.000×` on linear terms!) and raises the shrink ratio from `7/10` to `4/5`
(`5 * r ≤ 4 * ρ`), with exact rational residual factor `α² / √(1 - α²) = (16/25) / (3/5) = 16/15`:
  `‖G₁ - G₀‖ ≤ (r / ρ) * ‖fhat 1‖ + (16 / 15) * R₂ + M * ((r/δ)^N/(1 - r/δ) + (r/δ)*(ρ/δ)^N/((1 - r/δ)*(1 - (ρ/δ)^N)))`
for every `‖t‖ ≤ r` whenever `∑_{k=1}^{N-1} ‖fhat k‖^2 ≤ D_rms^2` and `D_rms^2 - ‖fhat 1‖^2 ≤ R₂^2`. -/
theorem single_circle_parseval_k1_shrink_bound
    (G₀ G₁ t : ℂ) (c fhat : ℕ → ℂ) (N : ℕ) (M D_rms R₂ r ρ δ : ℝ)
    (hN : 2 ≤ N) (hM : 0 ≤ M) (hR2 : 0 ≤ R₂)
    (hr0 : 0 < r) (hα : 5 * r ≤ 4 * ρ) (hδ : ρ < δ)
    (ht : ‖t‖ ≤ r)
    (hsum : HasSum (fun k : ℕ => c (k + 1) * t ^ (k + 1)) (G₁ - G₀))
    (hc_lo : ∀ k : ℕ, 1 ≤ k → k < N →
      ‖c k‖ ≤ ‖fhat k‖ / ρ ^ k + M * δ⁻¹ ^ k * ((ρ / δ) ^ N / (1 - (ρ / δ) ^ N)))
    (hparseval : ∑ k ∈ Finset.range (N - 1), ‖fhat (k + 1)‖ ^ 2 ≤ D_rms ^ 2)
    (hR2_ge : D_rms ^ 2 - ‖fhat 1‖ ^ 2 ≤ R₂ ^ 2)
    (hc_hi : ∀ k : ℕ, N ≤ k → ‖c k‖ ≤ M * δ⁻¹ ^ k) :
    ‖G₁ - G₀‖ ≤ (r / ρ) * ‖fhat 1‖ + (16 / 15 : ℝ) * R₂ +
      M * ((r / δ) ^ N / (1 - r / δ) +
        (r / δ) * (ρ / δ) ^ N / ((1 - r / δ) * (1 - (ρ / δ) ^ N))) := by
  have hρ0 : 0 < ρ := by linarith
  have hδ0 : 0 < δ := lt_trans hρ0 hδ
  have hα0 : 0 < r / ρ := div_pos hr0 hρ0
  have hα_le : r / ρ ≤ 4 / 5 := by
    rw [div_le_iff₀ hρ0]; linarith
  have hq0 : 0 < ρ / δ := div_pos hρ0 hδ0
  have hq1 : ρ / δ < 1 := (div_lt_one hδ0).mpr hδ
  have hp0 : 0 < r / δ := div_pos hr0 hδ0
  have hp1 : r / δ < 1 := (div_lt_one hδ0).mpr (by linarith)
  have h1mp : 0 < 1 - r / δ := by linarith
  have hqN1 : (ρ / δ) ^ N < 1 := pow_lt_one₀ hq0.le hq1 (by omega)
  have h1mqN : 0 < 1 - (ρ / δ) ^ N := by linarith
  set m := N - 1 with hm_def
  -- 1. Tail degrees ≥ N
  have htail_has : HasSum (fun j : ℕ => c (j + N) * t ^ (j + N))
      ((G₁ - G₀) - ∑ k ∈ Finset.range m, c (k + 1) * t ^ (k + 1)) := by
    have hshift := (hasSum_nat_add_iff' m).mpr hsum
    refine hshift.congr_fun fun j => ?_
    have hj : j + m + 1 = j + N := by omega
    rw [hj]
  have htail_dom : ∀ j : ℕ, ‖c (j + N) * t ^ (j + N)‖ ≤ (M * (r / δ) ^ N) * (r / δ) ^ j := by
    intro j
    rw [norm_mul, norm_pow]
    have hcj : ‖c (j + N)‖ ≤ M * δ⁻¹ ^ (j + N) := hc_hi (j + N) (Nat.le_add_left N j)
    have htj : ‖t‖ ^ (j + N) ≤ r ^ (j + N) := pow_le_pow_left₀ (norm_nonneg t) ht (j + N)
    calc ‖c (j + N)‖ * ‖t‖ ^ (j + N)
        ≤ (M * δ⁻¹ ^ (j + N)) * r ^ (j + N) :=
          mul_le_mul hcj htj (pow_nonneg (norm_nonneg t) _)
            (mul_nonneg hM (pow_nonneg (inv_nonneg.mpr hδ0.le) _))
      _ = M * (r / δ) ^ (j + N) := by
          rw [div_eq_mul_inv, mul_pow, mul_comm (r ^ (j + N)) (δ⁻¹ ^ (j + N))]; ring
      _ = (M * (r / δ) ^ N) * (r / δ) ^ j := by rw [pow_add]; ring
  have hgeom_tail : HasSum (fun j : ℕ => (M * (r / δ) ^ N) * (r / δ) ^ j)
      ((M * (r / δ) ^ N) * (1 - r / δ)⁻¹) :=
    (hasSum_geometric_of_lt_one hp0.le hp1).mul_left (M * (r / δ) ^ N)
  have htail_norm : ‖(G₁ - G₀) - ∑ k ∈ Finset.range m, c (k + 1) * t ^ (k + 1)‖ ≤
      M * ((r / δ) ^ N / (1 - r / δ)) := by
    have hsum_norm : Summable (fun j : ℕ => ‖c (j + N) * t ^ (j + N)‖) :=
      Summable.of_nonneg_of_le (fun j => norm_nonneg _) htail_dom hgeom_tail.summable
    have hle : ‖(G₁ - G₀) - ∑ k ∈ Finset.range m, c (k + 1) * t ^ (k + 1)‖ ≤
        (M * (r / δ) ^ N) * (1 - r / δ)⁻¹ := by
      rw [← htail_has.tsum_eq]
      calc ‖∑' j : ℕ, c (j + N) * t ^ (j + N)‖
          ≤ ∑' j : ℕ, ‖c (j + N) * t ^ (j + N)‖ := norm_tsum_le_tsum_norm hsum_norm
        _ ≤ ∑' j : ℕ, (M * (r / δ) ^ N) * (r / δ) ^ j :=
            hsum_norm.tsum_le_tsum htail_dom hgeom_tail.summable
        _ = (M * (r / δ) ^ N) * (1 - r / δ)⁻¹ := hgeom_tail.tsum_eq
    calc ‖(G₁ - G₀) - ∑ k ∈ Finset.range m, c (k + 1) * t ^ (k + 1)‖
        ≤ (M * (r / δ) ^ N) * (1 - r / δ)⁻¹ := hle
      _ = M * ((r / δ) ^ N / (1 - r / δ)) := by rw [div_eq_mul_inv]; ring
  -- 2. Split prefix degrees 1..N-1 into k=1 (exact!) + k=2..N-1 (Cauchy-Schwarz with R₂)
  have hm_pos : 1 ≤ m := by omega
  set m2 := m - 1 with hm2_def
  have hm_eq : m = m2 + 1 := by omega
  have hsplit_fhat : ∑ k ∈ Finset.range m, ‖fhat (k + 1)‖ * (r / ρ) ^ (k + 1) =
      (r / ρ) * ‖fhat 1‖ + ∑ k ∈ Finset.range m2, ‖fhat (k + 2)‖ * (r / ρ) ^ (k + 2) := by
    rw [hm_eq, Finset.sum_range_succ']
    simp only [Nat.zero_add, pow_one, mul_comm (‖fhat 1‖) (r / ρ)]
    ring
  have hparseval_tail : ∑ k ∈ Finset.range m2, ‖fhat (k + 2)‖ ^ 2 ≤ R₂ ^ 2 := by
    have hsp : ∑ k ∈ Finset.range m, ‖fhat (k + 1)‖ ^ 2 =
        ‖fhat 1‖ ^ 2 + ∑ k ∈ Finset.range m2, ‖fhat (k + 2)‖ ^ 2 := by
      rw [hm_eq, Finset.sum_range_succ']
      simp only [Nat.zero_add]
      ring
    linarith
  have hcs_tail_sq : (∑ k ∈ Finset.range m2, ‖fhat (k + 2)‖ * (r / ρ) ^ (k + 2)) ^ 2 ≤
      ((16 / 15 : ℝ) * R₂) ^ 2 := by
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.range m2)
      (fun k => ‖fhat (k + 2)‖) (fun k => (r / ρ) ^ (k + 2))
    have hgeom2 : ∑ k ∈ Finset.range m2, ((r / ρ) ^ (k + 2)) ^ 2 ≤ (16 / 15 : ℝ) ^ 2 := by
      have hrw : ∀ k : ℕ, ((r / ρ) ^ (k + 2)) ^ 2 = ((r / ρ) ^ 2) ^ (k + 2) := by
        intro k; rw [← pow_mul, ← pow_mul, mul_comm]
      simp_rw [hrw]
      exact geom_sq_tail2_le_pythag (r / ρ) hα0.le hα_le m2
    have hnn2 : 0 ≤ ∑ k ∈ Finset.range m2, ((r / ρ) ^ (k + 2)) ^ 2 :=
      Finset.sum_nonneg fun _ _ => sq_nonneg _
    calc (∑ k ∈ Finset.range m2, ‖fhat (k + 2)‖ * (r / ρ) ^ (k + 2)) ^ 2
        ≤ (∑ k ∈ Finset.range m2, ‖fhat (k + 2)‖ ^ 2) *
            (∑ k ∈ Finset.range m2, ((r / ρ) ^ (k + 2)) ^ 2) := hcs
      _ ≤ R₂ ^ 2 * (16 / 15 : ℝ) ^ 2 := mul_le_mul hparseval_tail hgeom2 hnn2 (sq_nonneg R₂)
      _ = ((16 / 15 : ℝ) * R₂) ^ 2 := by ring
  have hcs_tail_lin : ∑ k ∈ Finset.range m2, ‖fhat (k + 2)‖ * (r / ρ) ^ (k + 2) ≤ (16 / 15 : ℝ) * R₂ := by
    have hnn : 0 ≤ ∑ k ∈ Finset.range m2, ‖fhat (k + 2)‖ * (r / ρ) ^ (k + 2) :=
      Finset.sum_nonneg fun k _ => mul_nonneg (norm_nonneg _) (pow_nonneg hα0.le _)
    have hrhs_nn : 0 ≤ (16 / 15 : ℝ) * R₂ := by linarith
    nlinarith [sq_nonneg ((16 / 15 : ℝ) * R₂ - ∑ k ∈ Finset.range m2, ‖fhat (k + 2)‖ * (r / ρ) ^ (k + 2))]
  have hpref_norm : ‖∑ k ∈ Finset.range m, c (k + 1) * t ^ (k + 1)‖ ≤
      (r / ρ) * ‖fhat 1‖ + (16 / 15 : ℝ) * R₂ +
        M * ((r / δ) * (ρ / δ) ^ N / ((1 - r / δ) * (1 - (ρ / δ) ^ N))) := by
    have hterm : ∀ k ∈ Finset.range m,
        ‖c (k + 1) * t ^ (k + 1)‖ ≤
          ‖fhat (k + 1)‖ * (r / ρ) ^ (k + 1) +
            (M * ((ρ / δ) ^ N / (1 - (ρ / δ) ^ N))) * (r / δ) ^ (k + 1) := by
      intro k hk
      have hkm : k < m := Finset.mem_range.mp hk
      have hk1 : 1 ≤ k + 1 := Nat.succ_le_succ (Nat.zero_le k)
      have hkN : k + 1 < N := by omega
      have hck := hc_lo (k + 1) hk1 hkN
      have htk : ‖t‖ ^ (k + 1) ≤ r ^ (k + 1) := pow_le_pow_left₀ (norm_nonneg t) ht (k + 1)
      have hρk : 0 < ρ ^ (k + 1) := pow_pos hρ0 (k + 1)
      have hrhs_nn : 0 ≤ ‖fhat (k + 1)‖ / ρ ^ (k + 1) +
          M * δ⁻¹ ^ (k + 1) * ((ρ / δ) ^ N / (1 - (ρ / δ) ^ N)) := by
        apply add_nonneg (div_nonneg (norm_nonneg _) hρk.le)
        exact mul_nonneg (mul_nonneg hM (pow_nonneg (inv_nonneg.mpr hδ0.le) _))
          (div_nonneg (pow_nonneg hq0.le N) h1mqN.le)
      rw [norm_mul, norm_pow]
      calc ‖c (k + 1)‖ * ‖t‖ ^ (k + 1)
          ≤ (‖fhat (k + 1)‖ / ρ ^ (k + 1) +
              M * δ⁻¹ ^ (k + 1) * ((ρ / δ) ^ N / (1 - (ρ / δ) ^ N))) * r ^ (k + 1) :=
            mul_le_mul hck htk (pow_nonneg (norm_nonneg t) _) hrhs_nn
        _ = ‖fhat (k + 1)‖ * (r / ρ) ^ (k + 1) +
              (M * ((ρ / δ) ^ N / (1 - (ρ / δ) ^ N))) * (r / δ) ^ (k + 1) := by
            have hd1 : ‖fhat (k + 1)‖ / ρ ^ (k + 1) * r ^ (k + 1) =
                ‖fhat (k + 1)‖ * (r / ρ) ^ (k + 1) := by
              rw [div_pow]; ring
            have hd2 : δ⁻¹ ^ (k + 1) * r ^ (k + 1) = (r / δ) ^ (k + 1) := by
              rw [div_eq_mul_inv, mul_pow, mul_comm]
            calc (‖fhat (k + 1)‖ / ρ ^ (k + 1) +
                    M * δ⁻¹ ^ (k + 1) * ((ρ / δ) ^ N / (1 - (ρ / δ) ^ N))) * r ^ (k + 1)
                = ‖fhat (k + 1)‖ / ρ ^ (k + 1) * r ^ (k + 1) +
                    M * ((ρ / δ) ^ N / (1 - (ρ / δ) ^ N)) * (δ⁻¹ ^ (k + 1) * r ^ (k + 1)) := by ring
              _ = ‖fhat (k + 1)‖ * (r / ρ) ^ (k + 1) +
                    (M * ((ρ / δ) ^ N / (1 - (ρ / δ) ^ N))) * (r / δ) ^ (k + 1) := by rw [hd1, hd2]
    have hsum_le : ∑ k ∈ Finset.range m, ‖c (k + 1) * t ^ (k + 1)‖ ≤
        ∑ k ∈ Finset.range m,
          (‖fhat (k + 1)‖ * (r / ρ) ^ (k + 1) +
            (M * ((ρ / δ) ^ N / (1 - (ρ / δ) ^ N))) * (r / δ) ^ (k + 1)) :=
      Finset.sum_le_sum hterm
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, hsplit_fhat] at hsum_le
    have hgeom_p := geom_partial_sum_shift_le (r / δ) hp0.le hp1 m
    have hc_nn : 0 ≤ M * ((ρ / δ) ^ N / (1 - (ρ / δ) ^ N)) :=
      mul_nonneg hM (div_nonneg (pow_nonneg hq0.le N) h1mqN.le)
    have hmul_p := mul_le_mul_of_nonneg_left hgeom_p hc_nn
    have halg : (M * ((ρ / δ) ^ N / (1 - (ρ / δ) ^ N))) * ((r / δ) / (1 - r / δ)) =
        M * ((r / δ) * (ρ / δ) ^ N / ((1 - r / δ) * (1 - (ρ / δ) ^ N))) := by
      field_simp [h1mp.ne', h1mqN.ne']
    calc ‖∑ k ∈ Finset.range m, c (k + 1) * t ^ (k + 1)‖
        ≤ ∑ k ∈ Finset.range m, ‖c (k + 1) * t ^ (k + 1)‖ := norm_sum_le _ _
      _ ≤ (r / ρ) * ‖fhat 1‖ + (16 / 15 : ℝ) * R₂ +
            (M * ((ρ / δ) ^ N / (1 - (ρ / δ) ^ N))) * ((r / δ) / (1 - r / δ)) := by linarith
      _ = (r / ρ) * ‖fhat 1‖ + (16 / 15 : ℝ) * R₂ +
            M * ((r / δ) * (ρ / δ) ^ N / ((1 - r / δ) * (1 - (ρ / δ) ^ N))) := by rw [halg]
  have htri : ‖G₁ - G₀‖ ≤ ‖∑ k ∈ Finset.range m, c (k + 1) * t ^ (k + 1)‖ +
      ‖(G₁ - G₀) - ∑ k ∈ Finset.range m, c (k + 1) * t ^ (k + 1)‖ := by
    have heq : G₁ - G₀ = (∑ k ∈ Finset.range m, c (k + 1) * t ^ (k + 1)) +
        ((G₁ - G₀) - ∑ k ∈ Finset.range m, c (k + 1) * t ^ (k + 1)) := by ring
    calc ‖G₁ - G₀‖ = ‖(∑ k ∈ Finset.range m, c (k + 1) * t ^ (k + 1)) +
            ((G₁ - G₀) - ∑ k ∈ Finset.range m, c (k + 1) * t ^ (k + 1))‖ := by rw [← heq]
      _ ≤ _ := norm_add_le _ _
  linarith

/-- **Parseval `k = 1` Linear-Mode Zero-Error Sign-Locking Certificate (Full Composition):**
Composes `single_circle_parseval_k1_shrink_bound` with `halfplane_sqrt_sign_lock_unique`. -/
theorem single_circle_parseval_k1_zero_free_sign_lock
    (g₀ g₁ t : ℂ) (c fhat : ℕ → ℂ) (N : ℕ) (M D_rms R₂ r ρ δ γ : ℝ)
    (hg₀ : g₀ ≠ 0) (hγ : 0 < γ)
    (hN : 2 ≤ N) (hM : 0 ≤ M) (hR2 : 0 ≤ R₂)
    (hr0 : 0 < r) (hα : 5 * r ≤ 4 * ρ) (hδ : ρ < δ)
    (ht : ‖t‖ ≤ r)
    (hsum : HasSum (fun k : ℕ => c (k + 1) * t ^ (k + 1)) (g₁ ^ 2 - g₀ ^ 2))
    (hc_lo : ∀ k : ℕ, 1 ≤ k → k < N →
      ‖c k‖ ≤ ‖fhat k‖ / ρ ^ k + M * δ⁻¹ ^ k * ((ρ / δ) ^ N / (1 - (ρ / δ) ^ N)))
    (hparseval : ∑ k ∈ Finset.range (N - 1), ‖fhat (k + 1)‖ ^ 2 ≤ D_rms ^ 2)
    (hR2_ge : D_rms ^ 2 - ‖fhat 1‖ ^ 2 ≤ R₂ ^ 2)
    (hc_hi : ∀ k : ℕ, N ≤ k → ‖c k‖ ≤ M * δ⁻¹ ^ k)
    (hcert : (r / ρ) * ‖fhat 1‖ + (16 / 15 : ℝ) * R₂ +
      M * ((r / δ) ^ N / (1 - r / δ) +
        (r / δ) * (ρ / δ) ^ N / ((1 - r / δ) * (1 - (ρ / δ) ^ N))) ≤ (1 - γ) * ‖g₀ ^ 2‖) :
    g₁ ^ 2 ≠ 0 ∧ γ ≤ (g₁ ^ 2 / g₀ ^ 2).re ∧
      ((0 < (g₁ * starRingEnd ℂ g₀).re ∧ ((-g₁) * starRingEnd ℂ g₀).re < 0) ∨
       (0 < ((-g₁) * starRingEnd ℂ g₀).re ∧ (g₁ * starRingEnd ℂ g₀).re < 0)) := by
  have hmod := single_circle_parseval_k1_shrink_bound (g₀ ^ 2) (g₁ ^ 2) t c fhat N M D_rms R₂ r ρ δ
    hN hM hR2 hr0 hα hδ ht hsum hc_lo hparseval hR2_ge hc_hi
  exact halfplane_sqrt_sign_lock_unique g₀ g₁ γ hg₀ hγ (le_trans hmod hcert)

-- ============================================================================
-- 4. Well-Founded Top-Down Single-Circle Induction & O(N * J) Work Dominance
-- ============================================================================

/-- **Abstract Top-Down Level-Induction Schema & Exact `O(N * J)` Work Sum Identity:**
1. (**Top-Down Induction Schema**) For any predicate `Locked : ℕ → Prop` satisfied for all
   `l ≥ J` (`htop`) and closed under downward induction `(∀ l, j < l → Locked l) → Locked j`
   (`hstep`, instantiated with `single_circle_zero_free_sign_lock` in App. C.2), deduces
   `∀ j, Locked j`.
2. (**Algebraic Work Sum Identity**) Proves `2 * ∑_{j < J} N * (J - j) = (J + 1) * (N * J)`
   (comparing concentric `J`-circle work against single-circle `N * J` work). -/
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
