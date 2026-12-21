import Mathlib.Tactic
import Mathlib.Data.Real.Sqrt
import Mathlib.Data.Complex.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Base

/-!
# ThetaSolver (Sections 4-5): Exact Homotopy-Step FWHT Switch & Dense Non-Orthogonal Siegel #Max-Cut

Standalone Lean 4 module (4 declarations, 0 `sorry`, 0 `admit`, 0 `native_decide`, standard axioms only).
-/

namespace ExactFwhtAndDenseMaxCut


/-- **Thm 4.1 (Algebraic Exponential-Factorization & Crossover Core for FWHT Switch):**
    For any binary index map `xor_fn : Fin (2^s) → Fin (2^s) → Fin (2^s)`:
    (1) factoring out `exp(π τ d_a)` rewrites the damped sum as `exp(π τ d_a)` times the
        undamped convolution sum;
    (2) `s * M_fwht < 2^s * M_dir` implies `s * 2^s * M_fwht < 2^{2s} * M_dir`.
    (Instantiation to bitwise XOR and the `O(s 2^s)` Walsh-Hadamard transform appear in Appendix D.1.) -/
theorem fwht_low_scale_crossover_bound {s : ℕ}
    (tau : ℝ) (d : Fin (2 ^ s) → ℝ) (g : Fin (2 ^ s) → ℂ)
    (xor_fn : Fin (2 ^ s) → Fin (2 ^ s) → Fin (2 ^ s))
    (a : Fin (2 ^ s)) (M_fwht M_dir : ℝ)
    (hcross : (s : ℝ) * M_fwht < (2 : ℝ) ^ s * M_dir) :
    (∑ c : Fin (2 ^ s),
        Complex.exp (-((Real.pi * tau * (d (xor_fn a c) + d c - d a) : ℝ) : ℂ)) *
          g (xor_fn a c) * g c =
      Complex.exp (((Real.pi * tau * d a : ℝ) : ℂ)) *
        ∑ c : Fin (2 ^ s),
          (Complex.exp (-((Real.pi * tau * d (xor_fn a c) : ℝ) : ℂ)) * g (xor_fn a c)) *
          (Complex.exp (-((Real.pi * tau * d c : ℝ) : ℂ)) * g c)) ∧
    ((s : ℝ) * (2 : ℝ) ^ s * M_fwht < (2 : ℝ) ^ (2 * s) * M_dir) := by
  constructor
  · rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro c _
    have hexp_eq :
        -((Real.pi * tau * (d (xor_fn a c) + d c - d a) : ℝ) : ℂ) =
        ((Real.pi * tau * d a : ℝ) : ℂ) +
        (-((Real.pi * tau * d (xor_fn a c) : ℝ) : ℂ)) +
        (-((Real.pi * tau * d c : ℝ) : ℂ)) := by
      push_cast
      ring
    rw [hexp_eq, Complex.exp_add, Complex.exp_add]
    ring
  · have h2s_pos : (0 : ℝ) < (2 : ℝ) ^ s := pow_pos (by norm_num) s
    have hpow : (2 : ℝ) ^ (2 * s) = (2 : ℝ) ^ s * (2 : ℝ) ^ s := by
      rw [two_mul, pow_add]
    rw [hpow]
    have hmul := mul_lt_mul_of_pos_left hcross h2s_pos
    linarith

/-! ## 3. Dense Non-Orthogonal Siegel #Max-Cut / Ising Embedding (`Thm 5.2(2)`) -/

/-- Gershgorin Quadratic-Form Positivity & Minkowski Dominance Core (`Thm 5.2(2)`):
    For `Y = λ I_s + η W` (`W_{ii} = 0`, `|W_{ij}| ≤ M_W`, `η ≥ 0`, `λ ≥ 2`,
    `η (s - 1) M_W ≤ λ / 4`):
    (1) `vᵀ Y v ≥ (3/4) λ ‖v‖₂²` for every `v ∈ ℝ^s` (giving `λ_min(Y) ≥ (3/4) λ ≥ 3/2 > 1`);
    (2) Every vector `v` with `‖v‖₂² ≥ 2` satisfies `vᵀ Y v > λ = Y_{kk}`.
    (Siegel fundamental-domain `F_s` membership `|det(C Ω + D)| ≥ 1` at `Ω = i Y` follows
    analytically from `Y ≥ (3/2) I_s > I_s` in Appendix E.2(2).) -/
theorem dense_siegel_minkowski_and_gershgorin {s : ℕ}
    (W : Fin s → Fin s → ℝ) (v : Fin s → ℝ) (lam eta M_W : ℝ)
    (hW_diag : ∀ i, W i i = 0)
    (hW_bd : ∀ i j, |W i j| ≤ M_W)
    (heta : 0 ≤ eta)
    (hlam : 2 ≤ lam)
    (hmargin : eta * ((s : ℝ) - 1) * M_W ≤ lam / 4) :
    let Y : Fin s → Fin s → ℝ := fun i j => (if i = j then lam else 0) + eta * W i j
    let norm2 : ℝ := ∑ i : Fin s, (v i) ^ 2
    ((3 / 4 : ℝ) * lam * norm2 ≤ ∑ i : Fin s, ∑ j : Fin s, v i * Y i j * v j) ∧
    (2 ≤ norm2 → lam < ∑ i : Fin s, ∑ j : Fin s, v i * Y i j * v j) := by
  intro Y norm2
  by_cases hs0 : s = 0
  · subst hs0
    simp [norm2]
  have hMW_nn : 0 ≤ M_W := by
    have i0 : Fin s := ⟨0, Nat.pos_of_ne_zero hs0⟩
    exact le_trans (abs_nonneg (W i0 i0)) (hW_bd i0 i0)
  -- Expand v^T Y v = lam * norm2 + eta * ∑_{i ≠ j} W_{ij} v_i v_j
  have hexp : ∑ i : Fin s, ∑ j : Fin s, v i * Y i j * v j =
      lam * norm2 + eta * ∑ i : Fin s, ∑ j ∈ Finset.univ.erase i, W i j * v i * v j := by
    have hterm : ∀ i j : Fin s,
        v i * Y i j * v j = (if i = j then lam * (v i) ^ 2 else 0) + eta * (W i j * v i * v j) := by
      intro i j
      dsimp only [Y]
      by_cases hij : i = j
      · subst hij; simp; ring
      · simp [hij]; ring
    simp_rw [hterm, Finset.sum_add_distrib]
    have hdiag : ∑ i : Fin s, ∑ j : Fin s, (if i = j then lam * (v i) ^ 2 else 0) = lam * norm2 := by
      simp [norm2, Finset.mul_sum]
    have hoff : ∑ i : Fin s, ∑ j : Fin s, eta * (W i j * v i * v j) =
        eta * ∑ i : Fin s, ∑ j ∈ Finset.univ.erase i, W i j * v i * v j := by
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro i _
      rw [← Finset.mul_sum]
      congr 1
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i)]
      simp [hW_diag i]
    rw [hdiag, hoff]
  -- Bound |∑_{i ≠ j} W_{ij} v_i v_j| ≤ (s - 1) * M_W * norm2 via AM-GM |v_i v_j| ≤ (v_i^2 + v_j^2)/2
  have hoff_bd : |∑ i : Fin s, ∑ j ∈ Finset.univ.erase i, W i j * v i * v j| ≤
      ((s : ℝ) - 1) * M_W * norm2 := by
    have hs1 : (1 : ℝ) ≤ (s : ℝ) := by
      have : 1 ≤ s := Nat.pos_of_ne_zero hs0
      exact_mod_cast this
    have hpair : ∀ i : Fin s, ∀ j ∈ Finset.univ.erase i,
        |W i j * v i * v j| ≤ M_W * (((v i) ^ 2 + (v j) ^ 2) / 2) := by
      intro i j _
      have ham : |v i| * |v j| ≤ ((v i) ^ 2 + (v j) ^ 2) / 2 := by
        have : 0 ≤ (|v i| - |v j|) ^ 2 := sq_nonneg _
        have h1 : |v i| ^ 2 = (v i) ^ 2 := sq_abs _
        have h2 : |v j| ^ 2 = (v j) ^ 2 := sq_abs _
        nlinarith
      rw [abs_mul, abs_mul]
      have h1 : |W i j| * |v i| * |v j| = |W i j| * (|v i| * |v j|) := by ring
      rw [h1]
      have hstep1 : |W i j| * (|v i| * |v j|) ≤ M_W * (|v i| * |v j|) :=
        mul_le_mul_of_nonneg_right (hW_bd i j) (mul_nonneg (abs_nonneg _) (abs_nonneg _))
      have hstep2 : M_W * (|v i| * |v j|) ≤ M_W * (((v i) ^ 2 + (v j) ^ 2) / 2) :=
        mul_le_mul_of_nonneg_left ham hMW_nn
      linarith
    have hcard : ∀ i : Fin s, ((Finset.univ.erase i).card : ℝ) = (s : ℝ) - 1 := by
      intro i
      rw [Finset.card_erase_of_mem (Finset.mem_univ i), Finset.card_univ, Fintype.card_fin]
      have hs_ge1 : 1 ≤ s := Nat.pos_of_ne_zero hs0
      rw [Nat.cast_sub hs_ge1, Nat.cast_one]
    have hsum_sym : ∑ i : Fin s, ∑ j ∈ Finset.univ.erase i, (((v i) ^ 2 + (v j) ^ 2) / 2) =
        ((s : ℝ) - 1) * norm2 := by
      have hbreak : ∀ i : Fin s,
          ∑ j ∈ Finset.univ.erase i, (((v i) ^ 2 + (v j) ^ 2) / 2) =
          ((s : ℝ) - 1) / 2 * (v i) ^ 2 + (norm2 - (v i) ^ 2) / 2 := by
        intro i
        have h1 : ∀ j : Fin s, ((v i) ^ 2 + (v j) ^ 2) / 2 = (v i) ^ 2 / 2 + (v j) ^ 2 / 2 := by
          intro j; ring
        simp_rw [h1, Finset.sum_add_distrib]
        have ha : ∑ _j ∈ Finset.univ.erase i, (v i) ^ 2 / 2 = ((s : ℝ) - 1) / 2 * (v i) ^ 2 := by
          rw [Finset.sum_const, nsmul_eq_mul, hcard i]; ring
        have hb : ∑ j ∈ Finset.univ.erase i, (v j) ^ 2 / 2 = (norm2 - (v i) ^ 2) / 2 := by
          rw [← Finset.sum_div]
          have he := Finset.add_sum_erase Finset.univ (fun j : Fin s => (v j) ^ 2) (Finset.mem_univ i)
          dsimp only [norm2]
          linarith
        rw [ha, hb]
      simp_rw [hbreak, Finset.sum_add_distrib, ← Finset.mul_sum]
      have hconst : ∑ i : Fin s, (norm2 - (v i) ^ 2) / 2 = ((s : ℝ) - 1) / 2 * norm2 := by
        have hrew : ∀ i : Fin s, (norm2 - (v i) ^ 2) / 2 = norm2 / 2 - (v i) ^ 2 / 2 := by
          intro i; ring
        simp_rw [hrew, Finset.sum_sub_distrib]
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, ← Finset.sum_div]
        dsimp only [norm2]
        ring
      rw [hconst]
      dsimp only [norm2]
      ring
    calc |∑ i : Fin s, ∑ j ∈ Finset.univ.erase i, W i j * v i * v j|
        ≤ ∑ i : Fin s, |∑ j ∈ Finset.univ.erase i, W i j * v i * v j| :=
          Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ i : Fin s, ∑ j ∈ Finset.univ.erase i, |W i j * v i * v j| :=
          Finset.sum_le_sum (fun i _ => Finset.abs_sum_le_sum_abs _ _)
      _ ≤ ∑ i : Fin s, ∑ j ∈ Finset.univ.erase i, M_W * (((v i) ^ 2 + (v j) ^ 2) / 2) :=
          Finset.sum_le_sum (fun i _ => Finset.sum_le_sum (fun j hj => hpair i j hj))
      _ = M_W * ∑ i : Fin s, ∑ j ∈ Finset.univ.erase i, (((v i) ^ 2 + (v j) ^ 2) / 2) := by
          simp_rw [← Finset.mul_sum]
      _ = M_W * (((s : ℝ) - 1) * norm2) := by rw [hsum_sym]
      _ = ((s : ℝ) - 1) * M_W * norm2 := by ring
  have hnorm_nn : 0 ≤ norm2 := Finset.sum_nonneg (fun i _ => sq_nonneg (v i))
  have hoff_lb : -((lam / 4) * norm2) ≤ eta * ∑ i : Fin s, ∑ j ∈ Finset.univ.erase i, W i j * v i * v j := by
    have h1 := (abs_le.mp hoff_bd).1
    have h2 : -(eta * (((s : ℝ) - 1) * M_W * norm2)) ≤
        eta * ∑ i : Fin s, ∑ j ∈ Finset.univ.erase i, W i j * v i * v j := by
      have := mul_le_mul_of_nonneg_left h1 heta
      linarith
    have h3 : eta * (((s : ℝ) - 1) * M_W * norm2) ≤ (lam / 4) * norm2 := by
      have := mul_le_mul_of_nonneg_right hmargin hnorm_nn
      linarith
    linarith
  have hmain : (3 / 4 : ℝ) * lam * norm2 ≤ ∑ i : Fin s, ∑ j : Fin s, v i * Y i j * v j := by
    rw [hexp]; linarith
  refine ⟨hmain, fun h2 => ?_⟩
  nlinarith

/-- Exact Dense Non-Orthogonal Siegel Ising Embedding & Out-of-Hypercube Gap (`Thm 5.2(2)`):
    On `Y = λ I_s + β₀ W` (`W_{ii} = 0`, `|W_{ij}| ≤ M_W`, `λ ≥ (s² + 4 s) M_W β₀ + 2`):
    (1) For every hypercube vector `v = (1/2) σ` (`σ ∈ {-1, +1}^s`),
        `vᵀ Y v - (λ s / 4) = (β₀ / 4) σᵀ W σ`;
    (2) Every out-of-hypercube vector `v_out` with `‖v_out‖₂² ≥ s/4 + 2` exceeds the maximum
        possible hypercube value `(λ s / 4) + (β₀ / 4) s² M_W` by strictly more than `λ`. -/
theorem dense_siegel_nonorthog_ising_exact {s : ℕ}
    (W : Fin s → Fin s → ℝ) (sigma : Fin s → ℝ) (v_out : Fin s → ℝ)
    (lam beta0 M_W : ℝ)
    (hW_bd : ∀ i j, |W i j| ≤ M_W)
    (hbeta0 : 0 ≤ beta0) (hMW : 0 ≤ M_W)
    (hlam_ge : ((s : ℝ) ^ 2 + 4 * (s : ℝ)) * M_W * beta0 + 2 ≤ lam)
    (hsig_pm : ∀ i : Fin s, sigma i ^ 2 = 1)
    (hout_norm : (s : ℝ) / 4 + 2 ≤ ∑ i : Fin s, (v_out i) ^ 2) :
    let Y : Fin s → Fin s → ℝ := fun i j => (if i = j then lam else 0) + beta0 * W i j
    let v_hc : Fin s → ℝ := fun i => sigma i / 2
    ((∑ i : Fin s, ∑ j : Fin s, v_hc i * Y i j * v_hc j) - lam * (s : ℝ) / 4 =
      (beta0 / 4) * ∑ i : Fin s, ∑ j : Fin s, sigma i * W i j * sigma j) ∧
    (lam * (s : ℝ) / 4 + (beta0 / 4) * (s : ℝ) ^ 2 * M_W + lam <
      ∑ i : Fin s, ∑ j : Fin s, v_out i * Y i j * v_out j) := by
  intro Y v_hc
  constructor
  · have hterm : ∀ i j : Fin s,
        v_hc i * Y i j * v_hc j =
        (if i = j then lam / 4 else 0) + (beta0 / 4) * (sigma i * W i j * sigma j) := by
      intro i j
      dsimp only [Y, v_hc]
      by_cases hij : i = j
      · subst hij
        simp only [↓reduceIte]
        have hsq := hsig_pm i
        have h1 : sigma i / 2 * (lam + beta0 * W i i) * (sigma i / 2) =
            (sigma i ^ 2) * lam / 4 + (beta0 / 4) * (sigma i * W i i * sigma i) := by ring
        rw [h1, hsq]
        ring
      · simp only [hij, ↓reduceIte]
        ring
    simp_rw [hterm, Finset.sum_add_distrib]
    have hd : ∑ i : Fin s, ∑ j : Fin s, (if i = j then lam / 4 else 0) = lam * (s : ℝ) / 4 := by
      simp; ring
    have hw : ∑ i : Fin s, ∑ j : Fin s, (beta0 / 4) * (sigma i * W i j * sigma j) =
        (beta0 / 4) * ∑ i : Fin s, ∑ j : Fin s, sigma i * W i j * sigma j := by
      simp_rw [← Finset.mul_sum]
    rw [hd, hw]
    ring
  · have hs_nn : (0 : ℝ) ≤ (s : ℝ) := Nat.cast_nonneg s
    have hexp_out : ∑ i : Fin s, ∑ j : Fin s, v_out i * Y i j * v_out j =
        lam * (∑ i : Fin s, (v_out i) ^ 2) +
          beta0 * ∑ i : Fin s, ∑ j : Fin s, W i j * v_out i * v_out j := by
      have hterm : ∀ i j : Fin s,
          v_out i * Y i j * v_out j =
          (if i = j then lam * (v_out i) ^ 2 else 0) + beta0 * (W i j * v_out i * v_out j) := by
        intro i j; dsimp only [Y]; by_cases hij : i = j
        · subst hij; simp; ring
        · simp [hij]; ring
      simp_rw [hterm, Finset.sum_add_distrib]
      have hd : ∑ i : Fin s, ∑ j : Fin s, (if i = j then lam * (v_out i) ^ 2 else 0) =
          lam * ∑ i : Fin s, (v_out i) ^ 2 := by simp [Finset.mul_sum]
      have hw : ∑ i : Fin s, ∑ j : Fin s, beta0 * (W i j * v_out i * v_out j) =
          beta0 * ∑ i : Fin s, ∑ j : Fin s, W i j * v_out i * v_out j := by
        simp_rw [← Finset.mul_sum]
      rw [hd, hw]
    have hnorm_out_nn : 0 ≤ ∑ i : Fin s, (v_out i) ^ 2 := Finset.sum_nonneg (fun i _ => sq_nonneg _)
    have hquad_bd : |∑ i : Fin s, ∑ j : Fin s, W i j * v_out i * v_out j| ≤
        (s : ℝ) * M_W * ∑ i : Fin s, (v_out i) ^ 2 := by
      have hpair : ∀ i j : Fin s,
          |W i j * v_out i * v_out j| ≤ M_W * (((v_out i) ^ 2 + (v_out j) ^ 2) / 2) := by
        intro i j
        have ham : |v_out i| * |v_out j| ≤ ((v_out i) ^ 2 + (v_out j) ^ 2) / 2 := by
          have : 0 ≤ (|v_out i| - |v_out j|) ^ 2 := sq_nonneg _
          nlinarith [sq_abs (v_out i), sq_abs (v_out j)]
        rw [abs_mul, abs_mul]
        have h1 : |W i j| * |v_out i| * |v_out j| = |W i j| * (|v_out i| * |v_out j|) := by ring
        rw [h1]
        have hs1 : |W i j| * (|v_out i| * |v_out j|) ≤ M_W * (|v_out i| * |v_out j|) :=
          mul_le_mul_of_nonneg_right (hW_bd i j) (mul_nonneg (abs_nonneg (v_out i)) (abs_nonneg (v_out j)))
        have hs2 : M_W * (|v_out i| * |v_out j|) ≤ M_W * (((v_out i) ^ 2 + (v_out j) ^ 2) / 2) :=
          mul_le_mul_of_nonneg_left ham hMW
        linarith
      have hsym : ∑ i : Fin s, ∑ j : Fin s, (((v_out i) ^ 2 + (v_out j) ^ 2) / 2) =
          (s : ℝ) * ∑ i : Fin s, (v_out i) ^ 2 := by
        have hrew : ∀ i j : Fin s, ((v_out i) ^ 2 + (v_out j) ^ 2) / 2 =
            (v_out i) ^ 2 / 2 + (v_out j) ^ 2 / 2 := by intro i j; ring
        simp_rw [hrew, Finset.sum_add_distrib]
        have h1 : ∑ i : Fin s, ∑ _j : Fin s, (v_out i) ^ 2 / 2 =
            (s : ℝ) / 2 * ∑ i : Fin s, (v_out i) ^ 2 := by
          simp [Finset.sum_const, nsmul_eq_mul, ← Finset.mul_sum, ← Finset.sum_div]; ring
        have h2 : ∑ _i : Fin s, ∑ j : Fin s, (v_out j) ^ 2 / 2 =
            (s : ℝ) / 2 * ∑ j : Fin s, (v_out j) ^ 2 := by
          simp [Finset.sum_const, nsmul_eq_mul, ← Finset.sum_div]; ring
        rw [h1, h2]; ring
      calc |∑ i : Fin s, ∑ j : Fin s, W i j * v_out i * v_out j|
          ≤ ∑ i : Fin s, |∑ j : Fin s, W i j * v_out i * v_out j| := Finset.abs_sum_le_sum_abs _ _
        _ ≤ ∑ i : Fin s, ∑ j : Fin s, |W i j * v_out i * v_out j| :=
            Finset.sum_le_sum (fun i _ => Finset.abs_sum_le_sum_abs _ _)
        _ ≤ ∑ i : Fin s, ∑ j : Fin s, M_W * (((v_out i) ^ 2 + (v_out j) ^ 2) / 2) :=
            Finset.sum_le_sum (fun i _ => Finset.sum_le_sum (fun j _ => hpair i j))
        _ = M_W * ∑ i : Fin s, ∑ j : Fin s, (((v_out i) ^ 2 + (v_out j) ^ 2) / 2) := by
            simp_rw [← Finset.mul_sum]
        _ = (s : ℝ) * M_W * ∑ i : Fin s, (v_out i) ^ 2 := by rw [hsym]; ring
    have hMB_nn : 0 ≤ M_W * beta0 := mul_nonneg hMW hbeta0
    have hs2MB_nn : 0 ≤ (s : ℝ) ^ 2 * (M_W * beta0) := mul_nonneg (sq_nonneg _) hMB_nn
    have hsMB_nn : 0 ≤ (s : ℝ) * (M_W * beta0) := mul_nonneg hs_nn hMB_nn
    have hlow_coeff : 0 < lam - beta0 * (s : ℝ) * M_W := by linarith
    have hlb_quad : (lam - beta0 * (s : ℝ) * M_W) * ∑ i : Fin s, (v_out i) ^ 2 ≤
        ∑ i : Fin s, ∑ j : Fin s, v_out i * Y i j * v_out j := by
      have h1 := (abs_le.mp hquad_bd).1
      have h2 := mul_le_mul_of_nonneg_left h1 hbeta0
      rw [hexp_out]
      nlinarith
    have hlb_norm : (lam - beta0 * (s : ℝ) * M_W) * ((s : ℝ) / 4 + 2) ≤
        (lam - beta0 * (s : ℝ) * M_W) * ∑ i : Fin s, (v_out i) ^ 2 :=
      mul_le_mul_of_nonneg_left hout_norm (le_of_lt hlow_coeff)
    have hfinal : lam * (s : ℝ) / 4 + (beta0 / 4) * (s : ℝ) ^ 2 * M_W + lam <
        (lam - beta0 * (s : ℝ) * M_W) * ((s : ℝ) / 4 + 2) := by
      have hexp_rhs : (lam - beta0 * (s : ℝ) * M_W) * ((s : ℝ) / 4 + 2) -
          (lam * (s : ℝ) / 4 + (beta0 / 4) * (s : ℝ) ^ 2 * M_W + lam) =
          lam - ((1 / 2 : ℝ) * (s : ℝ) ^ 2 + 2 * (s : ℝ)) * (M_W * beta0) := by ring
      linarith
    linarith

/-- **Thm 5.2(2) (Tail-Isolation Interval Bound for Boltzmann Count Recovery):**
    Given `0 ≤ Z_exc ≤ (2^s - 1) / 2^{s+4}` and `0 ≤ Z_out < 1/16`, proves `Z_exc < 1/16`
    and hence `C_min ≤ C_min + Z_exc + Z_out < C_min + 1/8`.
    (The analytic theta-series decomposition `θ_1(0, i Y')` and integer floor/rounding step
    recovering `(E_min, C_min)` from this `< 1/8` margin are proved in Appendix E.2.) -/
theorem ising_boltzmann_gap_recovery (s : ℕ) (C_min Z_exc Z_out : ℝ)
    (hZ_nn : 0 ≤ Z_exc)
    (hZ_le : Z_exc ≤ ((2 : ℝ) ^ s - 1) * ((2 : ℝ) ^ (s + 4))⁻¹)
    (hOut_nn : 0 ≤ Z_out)
    (hOut_lt : Z_out < (1 / 16 : ℝ)) :
    C_min ≤ C_min + Z_exc + Z_out ∧ C_min + Z_exc + Z_out < C_min + (1 / 8 : ℝ) := by
  have h2s_pos : (0 : ℝ) < (2 : ℝ) ^ s := pow_pos (by norm_num) s
  have h2s4 : (2 : ℝ) ^ (s + 4) = 16 * (2 : ℝ) ^ s := by
    rw [pow_add]; norm_num; ring
  have hlt : Z_exc < (1 / 16 : ℝ) := by
    have hstep : ((2 : ℝ) ^ s - 1) * ((2 : ℝ) ^ (s + 4))⁻¹ < (1 / 16 : ℝ) := by
      rw [h2s4, mul_inv, ← mul_assoc]
      have hdiv : ((2 : ℝ) ^ s - 1) * ((2 : ℝ) ^ s)⁻¹ < 1 := by
        rw [sub_mul, mul_inv_cancel₀ (ne_of_gt h2s_pos), one_mul]
        have : 0 < ((2 : ℝ) ^ s)⁻¹ := inv_pos.mpr h2s_pos
        linarith
      have h16 : (0 : ℝ) < (16 : ℝ)⁻¹ := by norm_num
      have hm := mul_lt_mul_of_pos_left hdiv h16
      linarith
    linarith
  exact ⟨by linarith, by linarith⟩

end ExactFwhtAndDenseMaxCut
