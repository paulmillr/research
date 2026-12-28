import Mathlib.Tactic
import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Rat.Cast.Defs
import Mathlib.Analysis.Complex.Basic
import ThetaSolver.SingleCircleStreamingSignLock
import ThetaSolver.CertKernel

/-!
# ThetaSolver (Tier 3A): Lean 4 Kernel-Verified Proof-Carrying Certificate Checker

Standalone Lean 4 module (0 `sorry`, 0 `admit`, 0 `native_decide`, standard axioms only).

Mechanizes exact rational & combinatorial soundness checkers for `libthetasolver-cert-v1`
proof-carrying certificates exported by `c_solver` (`theta_cli --emit-cert`):
1. **Stage-0 Unimodularity, Congruence & Exact `LDLᵀ` Positive Definiteness:**
   Computable exact checkers over `ℤ`/`ℚ` with proved soundness theorems establishing
   `U * U⁻¹ = I`, `A_red = Uᵀ A U`, exact symmetry, and strict positive definiteness
   `∀ v : Fin s → ℝ, v ≠ 0 → 0 < vᵀ Y v` over `ℝ`.
2. **Exact Voronoi Minimality & Gap Certification:**
   Computable exact checker over `ℚ`/`ℤ` proving for every `u ∈ VR(Y_k)` that
   `‖v + u - t‖_{Y_k}² ≥ ‖v - t‖_{Y_k}² = d` and, for every non-antipodal `u ∈ VR(Y_k)`,
   `‖v + u - t‖_{Y_k}² ≥ d + g` (`g > 0`) over `ℝ`.
3. **Exact Rational Stage-1 Streaming-PC Disk Chain & Conditional Sign-Lock Propagation:**
   Computable exact checker verifying disk-chain connectivity from `t_start` to `1`,
   strict right-half-plane containment (`‖t - t_cur‖ < δ → 0 < t.re`), closed-disk step
   containment (`‖t_nxt - t_cur‖ ≤ ρ`), and inductive sign-lock propagation *conditional*
   on a valid per-disk propagation hypothesis `hstep` (e.g., via
   `SingleCircleStreamingSignLock.single_circle_zero_free_sign_lock` with rigorous
   outward-rounded complex-ball sample/tail enclosures verified in `verify_cert.py` or Arb).
4. **Exact Rational Lagrange Partition-of-Unity Certification:**
   Standalone algebraic checker for distinct rational nodes and exact weights `∑ w_k = 1`
   (the `cert_to_lean.py` exporter currently certifies `M = 1` certificates only — direct
   or Algorithm A.2 `--aux-shift` — rejecting `M > 1` certificates rather than dropping nodes).
5. **Live Kernel-Checked `libthetasolver` Witness (`F_2`, `s = 2`, `B = 64`):**
   Direct kernel verification (`by decide`, zero `native_decide`) of a real `M = 1`
   certificate exported by `theta_cli --s 2 --B 64 --direct --emit-cert` (conditional on
   `VR(Y) ⊆ vr` and per-disk complex-ball DFT bounds; Stage-2 output enclosures are
   verified independently in `verify_cert.py`).
-/

namespace CertChecker

open Matrix CertKernel

-- ============================================================================
-- 1. Quadratic Forms & Exact Stage-0 Algebra / Rational LDLᵀ SPD Soundness
-- ============================================================================

/-- Exact rational bilinear form `uᵀ M v`. -/
def bilFormQ {s : ℕ} (M : Matrix (Fin s) (Fin s) ℚ) (u v : Fin s → ℚ) : ℚ :=
  ∑ i : Fin s, ∑ j : Fin s, u i * M i j * v j

/-- Exact rational quadratic form `vᵀ M v`. -/
def quadFormQ {s : ℕ} (M : Matrix (Fin s) (Fin s) ℚ) (v : Fin s → ℚ) : ℚ :=
  bilFormQ M v v

/-- Real bilinear form `uᵀ M v`. -/
def bilFormR {s : ℕ} (M : Matrix (Fin s) (Fin s) ℝ) (u v : Fin s → ℝ) : ℝ :=
  ∑ i : Fin s, ∑ j : Fin s, u i * M i j * v j

/-- Real quadratic form `vᵀ M v`. -/
def quadFormR {s : ℕ} (M : Matrix (Fin s) (Fin s) ℝ) (v : Fin s → ℝ) : ℝ :=
  bilFormR M v v

/-- Cast a rational matrix to a real matrix entrywise. -/
def matQToR {s : ℕ} (M : Matrix (Fin s) (Fin s) ℚ) : Matrix (Fin s) (Fin s) ℝ :=
  M.map (Rat.cast : ℚ → ℝ)

/-- Cast a rational vector to a real vector entrywise. -/
def vecQToR {s : ℕ} (v : Fin s → ℚ) : Fin s → ℝ :=
  fun i => (v i : ℝ)

lemma bilFormQ_cast {s : ℕ} (M : Matrix (Fin s) (Fin s) ℚ) (u v : Fin s → ℚ) :
    ((bilFormQ M u v : ℚ) : ℝ) = bilFormR (matQToR M) (vecQToR u) (vecQToR v) := by
  simp only [bilFormQ, bilFormR, matQToR, vecQToR, Matrix.map_apply, Rat.cast_sum, Rat.cast_mul]

lemma quadFormQ_cast {s : ℕ} (M : Matrix (Fin s) (Fin s) ℚ) (v : Fin s → ℚ) :
    ((quadFormQ M v : ℚ) : ℝ) = quadFormR (matQToR M) (vecQToR v) :=
  bilFormQ_cast M v v

/-- Computable exact unimodularity checker `U * U_inv = I ∧ U_inv * U = I` over `ℤ`. -/
def checkUnimodular {s : ℕ} (U Uinv : Matrix (Fin s) (Fin s) ℤ) : Bool :=
  decide (U * Uinv = 1 ∧ Uinv * U = 1)

theorem checkUnimodular_sound {s : ℕ} (U Uinv : Matrix (Fin s) (Fin s) ℤ)
    (h : checkUnimodular U Uinv = true) :
    U * Uinv = 1 ∧ Uinv * U = 1 :=
  of_decide_eq_true h

/-- Computable exact congruence checker `A_red = Uᵀ * A * U` over `ℚ`. -/
def checkCongruence {s : ℕ} (U : Matrix (Fin s) (Fin s) ℤ)
    (A Ared : Matrix (Fin s) (Fin s) ℚ) : Bool :=
  let Uq : Matrix (Fin s) (Fin s) ℚ := U.map (Int.cast : ℤ → ℚ)
  decide (Ared = Uqᵀ * A * Uq)

theorem checkCongruence_sound {s : ℕ} (U : Matrix (Fin s) (Fin s) ℤ)
    (A Ared : Matrix (Fin s) (Fin s) ℚ)
    (h : checkCongruence U A Ared = true) :
    Ared = (U.map (Int.cast : ℤ → ℚ))ᵀ * A * (U.map (Int.cast : ℤ → ℚ)) :=
  of_decide_eq_true h

/-- Computable exact rational `LDLᵀ` SPD certificate checker:
    checks that `L` is unit lower-triangular (`L i i = 1`, `L i j = 0` for `i < j`),
    every pivot `D i > 0`, and `Y = L * diagonal D * Lᵀ`. -/
def checkLDLT {s : ℕ} (Y L : Matrix (Fin s) (Fin s) ℚ) (D : Fin s → ℚ) : Bool :=
  (List.finRange s).all (fun i => decide (L i i = 1) && decide (0 < D i)) &&
  (List.finRange s).all (fun i =>
    (List.finRange s).all (fun j =>
      (!decide (i.val < j.val) || decide (L i j = 0)) &&
      decide (Y i j = ∑ k : Fin s, L i k * D k * L j k)))

/-- Helper: unit upper-triangular transpose `Lᵀ` has trivial kernel over `ℝ`. -/
private lemma unit_lower_transpose_ker_trivial {s : ℕ}
    (L : Matrix (Fin s) (Fin s) ℝ)
    (hdiag : ∀ i : Fin s, L i i = 1)
    (hupper : ∀ i j : Fin s, i < j → L i j = 0)
    (v : Fin s → ℝ)
    (hker : ∀ k : Fin s, ∑ i : Fin s, L i k * v i = 0) :
    ∀ i : Fin s, v i = 0 := by
  -- Strong downward induction on `m = s - 1 - i.val`
  suffices h : ∀ (d : ℕ) (i : Fin s), s - 1 - i.val = d → v i = 0 by
    intro i; exact h (s - 1 - i.val) i rfl
  intro d
  induction d using Nat.strong_induction_on with
  | ind d ih =>
    intro k hk
    have hsum := hker k
    have hsplit : ∑ i : Fin s, L i k * v i = L k k * v k +
        ∑ i ∈ Finset.univ.erase k, L i k * v i := by
      rw [← Finset.add_sum_erase _ (fun i => L i k * v i) (Finset.mem_univ k)]
    have hrest : ∑ i ∈ Finset.univ.erase k, L i k * v i = 0 := by
      apply Finset.sum_eq_zero
      intro i hi
      have hne : i ≠ k := Finset.ne_of_mem_erase hi
      rcases lt_or_gt_of_ne hne with hlt | hgt
      · rw [hupper i k hlt, zero_mul]
      · have hvi : v i = 0 := by
          apply ih (s - 1 - i.val) (by omega) i rfl
        rw [hvi, mul_zero]
    rw [hsplit, hdiag k, one_mul, hrest, add_zero] at hsum
    exact hsum

/-- **Exact Rational `LDLᵀ` SPD Soundness Theorem:**
    If `checkLDLT Y L D = true`, then `Y` is symmetric and strictly positive definite over `ℝ`:
    for every nonzero `v : Fin s → ℝ`, `0 < quadFormR (matQToR Y) v`. -/
theorem checkLDLT_spd_sound {s : ℕ} (Y L : Matrix (Fin s) (Fin s) ℚ) (D : Fin s → ℚ)
    (h : checkLDLT Y L D = true) :
    Y.IsSymm ∧ ∀ v : Fin s → ℝ, v ≠ 0 → 0 < quadFormR (matQToR Y) v := by
  dsimp only [checkLDLT] at h
  simp only [Bool.and_eq_true, List.all_eq_true, List.mem_finRange, true_implies,
             Bool.or_eq_true, Bool.not_eq_true', decide_eq_true_eq, decide_eq_false_iff_not] at h
  obtain ⟨h1, h2⟩ := h
  have hdiag : ∀ i : Fin s, L i i = 1 := fun i => (h1 i).1
  have hDpos : ∀ i : Fin s, 0 < D i := fun i => (h1 i).2
  have hupper : ∀ i j : Fin s, i < j → L i j = 0 := by
    intro i j hij
    rcases (h2 i j).1 with hnot | heq
    · exact absurd hij hnot
    · exact heq
  have hYentryQ : ∀ i j : Fin s, Y i j = ∑ k : Fin s, L i k * D k * L j k :=
    fun i j => (h2 i j).2
  constructor
  · -- Symmetry: `Y j i = Y i j` directly from `∑ k, L j k * D k * L i k = ∑ k, L i k * D k * L j k`
    ext i j
    rw [Matrix.transpose_apply, hYentryQ j i, hYentryQ i j]
    refine Finset.sum_congr rfl fun k _ => ?_
    ring
  · intro v hv
    set LR : Matrix (Fin s) (Fin s) ℝ := matQToR L
    set DR : Fin s → ℝ := vecQToR D
    -- Express `quadFormR (matQToR Y) v = ∑ k, DR k * (∑ i, LR i k * v i)^2`
    have hYentry : ∀ i j : Fin s,
        matQToR Y i j = ∑ k : Fin s, LR i k * DR k * LR j k := by
      intro i j
      have hq : Y i j = ∑ k : Fin s, L i k * D k * L j k := hYentryQ i j
      simp only [matQToR, LR, DR, vecQToR, Matrix.map_apply, hq, Rat.cast_sum, Rat.cast_mul]
    have hquad : quadFormR (matQToR Y) v =
        ∑ k : Fin s, DR k * (∑ i : Fin s, LR i k * v i) ^ 2 := by
      unfold quadFormR bilFormR
      calc ∑ i : Fin s, ∑ j : Fin s, v i * matQToR Y i j * v j
          = ∑ i : Fin s, ∑ j : Fin s, ∑ k : Fin s,
              DR k * (LR i k * v i) * (LR j k * v j) := by
            refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
            rw [hYentry i j, Finset.mul_sum, Finset.sum_mul]
            refine Finset.sum_congr rfl fun k _ => ?_
            ring
        _ = ∑ i : Fin s, ∑ k : Fin s, ∑ j : Fin s,
              DR k * (LR i k * v i) * (LR j k * v j) :=
            Finset.sum_congr rfl fun _ _ => Finset.sum_comm
        _ = ∑ k : Fin s, ∑ i : Fin s, ∑ j : Fin s,
              DR k * (LR i k * v i) * (LR j k * v j) :=
            Finset.sum_comm
        _ = ∑ k : Fin s, DR k * (∑ i : Fin s, LR i k * v i) ^ 2 := by
            refine Finset.sum_congr rfl fun k _ => ?_
            rw [sq, Finset.sum_mul_sum, Finset.mul_sum]
            refine Finset.sum_congr rfl fun i _ => ?_
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun j _ => ?_
            ring
    -- Every term is ≥ 0, and at least one term is > 0 because `Lᵀ v ≠ 0`
    rw [hquad]
    have hnonneg : ∀ k ∈ (Finset.univ : Finset (Fin s)),
        0 ≤ DR k * (∑ i : Fin s, LR i k * v i) ^ 2 := by
      intro k _
      have hDk : (0 : ℝ) < DR k := by dsimp only [DR, vecQToR]; exact_mod_cast hDpos k
      exact mul_nonneg hDk.le (sq_nonneg _)
    have hex : ∃ k ∈ (Finset.univ : Finset (Fin s)),
        0 < DR k * (∑ i : Fin s, LR i k * v i) ^ 2 := by
      by_contra hall
      push Not at hall
      have hker : ∀ k : Fin s, ∑ i : Fin s, LR i k * v i = 0 := by
        intro k
        have hle := hall k (Finset.mem_univ k)
        have hDk : (0 : ℝ) < DR k := by dsimp only [DR, vecQToR]; exact_mod_cast hDpos k
        have hsq : (∑ i : Fin s, LR i k * v i) ^ 2 ≤ 0 := by nlinarith
        have hsq0 : (∑ i : Fin s, LR i k * v i) ^ 2 = 0 := le_antisymm hsq (sq_nonneg _)
        exact sq_eq_zero_iff.mp hsq0
      have hLRdiag : ∀ i : Fin s, LR i i = 1 := by
        intro i; simp only [LR, matQToR, Matrix.map_apply, hdiag i, Rat.cast_one]
      have hLRupper : ∀ i j : Fin s, i < j → LR i j = 0 := by
        intro i j hij; simp only [LR, matQToR, Matrix.map_apply, hupper i j hij, Rat.cast_zero]
      have hv0 : v = 0 := funext (unit_lower_transpose_ker_trivial LR hLRdiag hLRupper v hker)
      exact hv hv0
    exact Finset.sum_pos' hnonneg hex

-- ============================================================================
-- 2. Exact Voronoi Minimality & Gap Soundness over ℝ
-- ============================================================================

/-- Convert a doubled integer vector `v_dbl` to the half-integer rational vector `v_dbl / 2`. -/
def halfIntVec {s : ℕ} (v_dbl : Fin s → ℤ) : Fin s → ℚ :=
  fun i => (v_dbl i : ℚ) / 2

/-- Cast an integer vector to `ℚ`. -/
def intVecQ {s : ℕ} (u : Fin s → ℤ) : Fin s → ℚ :=
  fun i => (u i : ℚ)

/-- Cast an integer vector to `ℝ`. -/
def intVecR {s : ℕ} (u : Fin s → ℤ) : Fin s → ℝ :=
  fun i => (u i : ℝ)

/-- Quadratic expansion identity for symmetric real matrices:
    `(w + u)ᵀ Y (w + u) = wᵀ Y w + uᵀ Y u + 2 wᵀ Y u`. -/
lemma quadFormR_add_symm {s : ℕ} (Y : Matrix (Fin s) (Fin s) ℝ) (hY : Y.IsSymm)
    (w u : Fin s → ℝ) :
    quadFormR Y (w + u) = quadFormR Y w + quadFormR Y u + 2 * bilFormR Y w u := by
  have hsym : bilFormR Y u w = bilFormR Y w u := by
    unfold bilFormR
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    have hij : Y j i = Y i j := congrFun (congrFun hY i) j
    rw [hij]; ring
  have hexp : quadFormR Y (w + u) =
      quadFormR Y w + quadFormR Y u + bilFormR Y w u + bilFormR Y u w := by
    unfold quadFormR bilFormR
    simp only [Pi.add_apply]
    have hinner : ∀ i j : Fin s,
        (w i + u i) * Y i j * (w j + u j) =
        w i * Y i j * w j + u i * Y i j * u j + w i * Y i j * u j + u i * Y i j * w j := by
      intro i j; ring
    simp_rw [hinner, Finset.sum_add_distrib]
  linarith

/-- Computable exact pairwise Voronoi inequality, coset-parity & gap checker for one coset
    `a_idx` against a supplied non-empty candidate list `vr : List (Fin s → ℤ)`:
    checks `vr ≠ []`, exact coset parity `∀ i, v_dbl i % 2 = ((a_idx / 2^i) % 2 : ℤ)`
    (so `(1/2) v_dbl ∈ ℤ^s + a/2`), `g > 0`, `(v - t)ᵀ Y (v - t) = d`, and for every `u ∈ vr`:
    - `uᵀ Y u + 2 (v - t)ᵀ Y u ≥ 0` (pairwise minimality over `vr`),
    - `uᵀ Y u + 2 (v - t)ᵀ Y u ≥ g` for every non-antipodal `u ∈ vr`.
    (Completeness `vr = VR(Y)` is verified separately by exact MV13/enumeration in Tiers 1–2.) -/
def checkVoronoiCoset {s : ℕ} (Y : Matrix (Fin s) (Fin s) ℚ)
    (vr : List (Fin s → ℤ)) (a_idx : ℕ) (v_dbl : Fin s → ℤ) (t : Fin s → ℚ)
    (d g : ℚ) (checkAnti : Bool) : Bool :=
  let w : Fin s → ℚ := fun i => halfIntVec v_dbl i - t i
  !vr.isEmpty &&
  (List.finRange s).all (fun i => decide (v_dbl i % 2 = (((a_idx / 2 ^ i.val) % 2 : ℕ) : ℤ))) &&
  decide (0 < g) &&
  decide (quadFormQ Y w = d) &&
  vr.all fun u =>
    let uq := intVecQ u
    let ex := quadFormQ Y uq + 2 * bilFormQ Y w uq
    let isAnti := checkAnti && decide (∀ i : Fin s, v_dbl i + u i = 0)
    decide (0 ≤ ex) && (isAnti || decide (g ≤ ex))

/-- **Pairwise Voronoi Inequality, Coset-Parity & Gap Soundness Theorem (over supplied `vr`):**
    If `Y` is symmetric and `checkVoronoiCoset Y vr a_idx v_dbl t d g checkAnti = true`, then
    for `w = (1/2) v_dbl - t` over `ℝ`:
    1. `vr ≠ []` and `∀ i, v_dbl i % 2 = ((a_idx / 2^i) % 2 : ℤ)` (exact coset membership);
    2. `wᵀ Y w = d` and `0 < g`;
    3. `∀ u ∈ vr, wᵀ Y w ≤ (w + u)ᵀ Y (w + u)` (pairwise minimality against every `u ∈ vr`);
    4. `∀ u ∈ vr`, if `u` is not the antipodal tie (`¬(checkAnti = true ∧ v_dbl + u = 0)`),
       then `d + g ≤ (w + u)ᵀ Y (w + u)` (pairwise gap against every non-antipodal `u ∈ vr`).
    (Global minimality over `ℤ^s` follows once `vr = VR(Y)` is established externally.) -/
theorem checkVoronoiCoset_sound {s : ℕ} (Y : Matrix (Fin s) (Fin s) ℚ)
    (hY : Y.IsSymm)
    (vr : List (Fin s → ℤ)) (a_idx : ℕ) (v_dbl : Fin s → ℤ) (t : Fin s → ℚ)
    (d g : ℚ) (checkAnti : Bool)
    (h : checkVoronoiCoset Y vr a_idx v_dbl t d g checkAnti = true) :
    let wQ : Fin s → ℚ := fun i => halfIntVec v_dbl i - t i
    let wR : Fin s → ℝ := vecQToR wQ
    let YR : Matrix (Fin s) (Fin s) ℝ := matQToR Y
    vr ≠ [] ∧
    (∀ i : Fin s, v_dbl i % 2 = (((a_idx / 2 ^ i.val) % 2 : ℕ) : ℤ)) ∧
    (quadFormR YR wR = (d : ℝ)) ∧
    ((0 : ℝ) < (g : ℝ)) ∧
    (∀ u ∈ vr, quadFormR YR wR ≤ quadFormR YR (wR + intVecR u)) ∧
    (∀ u ∈ vr, ¬(checkAnti = true ∧ ∀ i : Fin s, v_dbl i + u i = 0) →
      (d : ℝ) + (g : ℝ) ≤ quadFormR YR (wR + intVecR u)) := by
  dsimp only [checkVoronoiCoset] at h
  simp only [Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff,
             List.all_eq_true, List.mem_finRange, true_implies, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨hvr_ne, hpar⟩, hgpos⟩, hd⟩, hall⟩ := h
  set wQ : Fin s → ℚ := fun i => halfIntVec v_dbl i - t i
  set wR : Fin s → ℝ := vecQToR wQ
  set YR : Matrix (Fin s) (Fin s) ℝ := matQToR Y
  have hYR_symm : YR.IsSymm := by
    ext i j
    simp only [YR, matQToR, Matrix.transpose_apply, Matrix.map_apply]
    have hij : Y j i = Y i j := congrFun (congrFun hY i) j
    rw [hij]
  have hdR : quadFormR YR wR = (d : ℝ) := by
    rw [← quadFormQ_cast, hd]
  have hgR : (0 : ℝ) < (g : ℝ) := by exact_mod_cast hgpos
  have hint_eq : ∀ u : Fin s → ℤ, vecQToR (intVecQ u) = intVecR u := by
    intro u; ext i; simp [vecQToR, intVecQ, intVecR]
  refine ⟨hvr_ne, hpar, hdR, hgR, ?_, ?_⟩
  · intro u hu
    have ⟨hnn, _⟩ := hall u hu
    have hexR : (0 : ℝ) ≤ quadFormR YR (intVecR u) + 2 * bilFormR YR wR (intVecR u) := by
      have hcast : (0 : ℝ) ≤ ((quadFormQ Y (intVecQ u) + 2 * bilFormQ Y wQ (intVecQ u) : ℚ) : ℝ) := by
        exact_mod_cast hnn
      rw [Rat.cast_add, Rat.cast_mul, Rat.cast_ofNat, quadFormQ_cast, bilFormQ_cast, hint_eq] at hcast
      exact hcast
    rw [quadFormR_add_symm YR hYR_symm wR (intVecR u)]
    linarith
  · intro u hu hnotanti
    have ⟨_, hgap_or⟩ := hall u hu
    have hgapQ : g ≤ quadFormQ Y (intVecQ u) + 2 * bilFormQ Y wQ (intVecQ u) := by
      rw [Bool.or_eq_true] at hgap_or
      rcases hgap_or with hanti | hge
      · exfalso
        rw [Bool.and_eq_true, decide_eq_true_eq] at hanti
        exact hnotanti hanti
      · exact of_decide_eq_true hge
    have hexR : (g : ℝ) ≤ quadFormR YR (intVecR u) + 2 * bilFormR YR wR (intVecR u) := by
      have hcast : (g : ℝ) ≤ ((quadFormQ Y (intVecQ u) + 2 * bilFormQ Y wQ (intVecQ u) : ℚ) : ℝ) := by
        exact_mod_cast hgapQ
      rw [Rat.cast_add, Rat.cast_mul, Rat.cast_ofNat, quadFormQ_cast, bilFormQ_cast, hint_eq] at hcast
      exact hcast
    rw [quadFormR_add_symm YR hYR_symm wR (intVecR u), hdR]
    linarith

-- ============================================================================
-- 3. Exact Rational Stage-1 Streaming-PC Disk Chain & Sign-Lock Composition
-- ============================================================================

/-- One exact dyadic-rational disk step in a `libthetasolver-cert-v1` Stage-1 trace. -/
structure DiskStep where
  t_cur_re : ℚ
  t_cur_im : ℚ
  t_nxt_re : ℚ
  t_nxt_im : ℚ
  rho : ℚ
  rho_samp : ℚ
  delta : ℚ
  N_use : ℕ
  is_tail : Bool
  deriving DecidableEq, Repr

/-- Complex center `t_cur` of a `DiskStep`. -/
def DiskStep.tCurC (st : DiskStep) : ℂ := ⟨(st.t_cur_re : ℝ), (st.t_cur_im : ℝ)⟩

/-- Complex target `t_nxt` of a `DiskStep`. -/
def DiskStep.tNxtC (st : DiskStep) : ℂ := ⟨(st.t_nxt_re : ℝ), (st.t_nxt_im : ℝ)⟩

/-- Computable exact geometric validity check for a single Stage-1 disk step:
    - `0 < ρ ≤ ρ_samp < δ` (both step and sampling circles strictly inside the analyticity disk),
    - `0 < Re(t_cur) - δ` (entire `δ`-disk strictly in the open right half-plane `Re(t) > 0`),
    - `(Re(t_nxt) - Re(t_cur))² + (Im(t_nxt) - Im(t_cur))² ≤ ρ²` (exact closed-disk step containment),
    - `2 ≤ N_use` whenever the step uses single-circle DFT streaming (`is_tail = false`). -/
def checkDiskStep (st : DiskStep) : Bool :=
  decide (0 < st.rho) &&
  decide (st.rho ≤ st.rho_samp) &&
  decide (st.rho_samp < st.delta) &&
  decide (0 < st.t_cur_re - st.delta) &&
  decide ((st.t_nxt_re - st.t_cur_re) ^ 2 + (st.t_nxt_im - st.t_cur_im) ^ 2 ≤ st.rho ^ 2) &&
  (st.is_tail || decide (2 ≤ st.N_use))

/-- Computable exact connectivity check along a list of consecutive disk steps. -/
def checkDiskLinks : (ℚ × ℚ) → List DiskStep → Bool
  | cur, [] => decide (cur = (1, 0))
  | cur, st :: rest =>
      decide ((st.t_cur_re, st.t_cur_im) = cur) &&
      checkDiskStep st &&
      checkDiskLinks (st.t_nxt_re, st.t_nxt_im) rest

/-- Computable exact Stage-1 disk-chain checker from `t_start` to `(1, 0)`.
    Allows `steps = []` iff `t_start = (1, 0)` (enforced by `checkDiskLinks`), covering
    certified seeds that already start at the target `τ = 1`. -/
def checkDiskChain (t_start : ℚ × ℚ) (steps : List DiskStep) : Bool :=
  decide (0 < t_start.1 ∧ t_start.2 = 0) &&
  checkDiskLinks t_start steps

/-- **Single-Step Geometric Soundness Theorem:**
    Every step passing `checkDiskStep` satisfies all complex/real geometric preconditions of
    `SingleCircleStreamingSignLock` (`0 < ρ ≤ ρ_samp < δ`, entire `δ`-disk in `Re(t) > 0`,
    and `‖t_nxt - t_cur‖ ≤ ρ`). -/
theorem checkDiskStep_sound (st : DiskStep) (h : checkDiskStep st = true) :
    ((0 : ℝ) < (st.rho : ℝ)) ∧
    ((st.rho : ℝ) ≤ (st.rho_samp : ℝ)) ∧
    ((st.rho_samp : ℝ) < (st.delta : ℝ)) ∧
    (∀ t : ℂ, ‖t - st.tCurC‖ < (st.delta : ℝ) → 0 < t.re) ∧
    (‖st.tNxtC - st.tCurC‖ ≤ (st.rho : ℝ)) ∧
    (st.is_tail = false → 2 ≤ st.N_use) := by
  dsimp only [checkDiskStep] at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨⟨hrho, hrsamp⟩, hdel⟩, hrhp⟩, hcont⟩, hN⟩ := h
  have hrhoR : (0 : ℝ) < (st.rho : ℝ) := by exact_mod_cast hrho
  have hrsampR : (st.rho : ℝ) ≤ (st.rho_samp : ℝ) := by exact_mod_cast hrsamp
  have hdelR : (st.rho_samp : ℝ) < (st.delta : ℝ) := by exact_mod_cast hdel
  have hrhpR : (0 : ℝ) < (st.t_cur_re : ℝ) - (st.delta : ℝ) := by exact_mod_cast hrhp
  refine ⟨hrhoR, hrsampR, hdelR, ?_, ?_, ?_⟩
  · -- Entire `δ`-disk lies in `Re(t) > 0`
    intro t ht
    have hre_le : |(st.tCurC - t).re| ≤ ‖st.tCurC - t‖ := Complex.abs_re_le_norm _
    have hnorm_sym : ‖st.tCurC - t‖ = ‖t - st.tCurC‖ := norm_sub_rev _ _
    have hre_sub : (st.tCurC - t).re = (st.t_cur_re : ℝ) - t.re := by simp [DiskStep.tCurC]
    have hlt : (st.t_cur_re : ℝ) - t.re < (st.delta : ℝ) := by
      have h1 : (st.t_cur_re : ℝ) - t.re ≤ |(st.tCurC - t).re| := by
        rw [hre_sub]; exact le_abs_self _
      linarith
    linarith
  · -- Closed-disk containment `‖t_nxt - t_cur‖ ≤ ρ`
    have hsqQ : ((st.t_nxt_re - st.t_cur_re) ^ 2 + (st.t_nxt_im - st.t_cur_im) ^ 2 : ℝ) ≤
        ((st.rho : ℝ)) ^ 2 := by exact_mod_cast hcont
    have hnsq : ‖st.tNxtC - st.tCurC‖ ^ 2 =
        ((st.t_nxt_re : ℝ) - (st.t_cur_re : ℝ)) ^ 2 +
        ((st.t_nxt_im : ℝ) - (st.t_cur_im : ℝ)) ^ 2 := by
      rw [Complex.sq_norm, Complex.normSq_apply]
      simp [DiskStep.tNxtC, DiskStep.tCurC, sq]
    have hle_sq : ‖st.tNxtC - st.tCurC‖ ^ 2 ≤ (st.rho : ℝ) ^ 2 := by
      rw [hnsq]; exact hsqQ
    nlinarith [norm_nonneg (st.tNxtC - st.tCurC)]
  · intro hnt
    rw [hnt, Bool.false_or, decide_eq_true_eq] at hN
    exact hN

private lemma checkDiskLinks_propagate
    (Locked : ℂ → Prop)
    (cur : ℚ × ℚ) (steps : List DiskStep)
    (hlinks : checkDiskLinks cur steps = true)
    (hcur : Locked ⟨(cur.1 : ℝ), (cur.2 : ℝ)⟩)
    (hprop : ∀ st ∈ steps, checkDiskStep st = true → Locked st.tCurC → Locked st.tNxtC) :
    Locked (1 : ℂ) := by
  induction steps generalizing cur with
  | nil =>
      dsimp only [checkDiskLinks] at hlinks
      have h1 : cur = (1, 0) := of_decide_eq_true hlinks
      subst h1
      have hcomplex : (⟨((1 : ℚ) : ℝ), ((0 : ℚ) : ℝ)⟩ : ℂ) = (1 : ℂ) := by
        apply Complex.ext <;> simp
      rwa [hcomplex] at hcur
  | cons st rest ih =>
      dsimp only [checkDiskLinks] at hlinks
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hlinks
      obtain ⟨⟨heq, hst⟩, hrest⟩ := hlinks
      have hst_cur : Locked st.tCurC := by
        have hce : st.tCurC = ⟨(cur.1 : ℝ), (cur.2 : ℝ)⟩ := by
          have h1 : st.t_cur_re = cur.1 := congrArg Prod.fst heq
          have h2 : st.t_cur_im = cur.2 := congrArg Prod.snd heq
          simp [DiskStep.tCurC, h1, h2]
        rw [hce]; exact hcur
      have hst_nxt : Locked st.tNxtC := hprop st (List.mem_cons_self ..) hst hst_cur
      exact ih (st.t_nxt_re, st.t_nxt_im) hrest hst_nxt
        (fun s hs => hprop s (List.mem_cons_of_mem st hs))

/-- **Inductive Stage-1 Disk-Chain Sign-Lock Propagation Theorem:**
    If `checkDiskChain t_start steps = true`, the initial seed `t_start` is sign-locked, and
    every step `st ∈ steps` propagates sign-locking across its closed disk `‖t - t_cur‖ ≤ ρ`
    (e.g., via `SingleCircleStreamingSignLock.single_circle_zero_free_sign_lock` for DFT steps
    or seed-tail dominance for tail steps), then the final target `t = 1` is sign-locked. -/
theorem disk_chain_sign_lock_propagation
    (t_start : ℚ × ℚ) (steps : List DiskStep)
    (Locked : ℂ → Prop)
    (hchain : checkDiskChain t_start steps = true)
    (hseed : Locked ⟨(t_start.1 : ℝ), (t_start.2 : ℝ)⟩)
    (hstep : ∀ st ∈ steps,
      ((0 : ℝ) < (st.rho : ℝ)) →
      ((st.rho : ℝ) ≤ (st.rho_samp : ℝ)) →
      ((st.rho_samp : ℝ) < (st.delta : ℝ)) →
      (∀ t : ℂ, ‖t - st.tCurC‖ < (st.delta : ℝ) → 0 < t.re) →
      (‖st.tNxtC - st.tCurC‖ ≤ (st.rho : ℝ)) →
      (st.is_tail = false → 2 ≤ st.N_use) →
      Locked st.tCurC → Locked st.tNxtC) :
    Locked (1 : ℂ) := by
  dsimp only [checkDiskChain] at hchain
  simp only [Bool.and_eq_true] at hchain
  obtain ⟨_, hlinks⟩ := hchain
  exact checkDiskLinks_propagate Locked t_start steps hlinks hseed fun st hmem hst => by
    obtain ⟨h1, h2, h3, h4, h5, h6⟩ := checkDiskStep_sound st hst
    exact hstep st hmem h1 h2 h3 h4 h5 h6

-- ============================================================================
-- 4. Exact Rational Lagrange / Chebyshev Barycentric Weight Soundness
-- ============================================================================

/-- Exact rational Lagrange weight `ℓ_k(0) = ∏_{j ≠ k} (-ζ_j) / (ζ_k - ζ_j)`. -/
def lagrangeWeightAtZero {M : ℕ} (zetas : Fin M → ℚ) (k : Fin M) : ℚ :=
  ∏ j ∈ Finset.univ.erase k, (-zetas j) / (zetas k - zetas j)

/-- Computable exact checker for pairwise distinct rational interpolation nodes
    and exact partition of unity `∑_k ℓ_k(0) = 1`. -/
def checkLagrangeNodes {M : ℕ} (zetas : Fin M → ℚ) : Bool :=
  decide (
    (∀ i j : Fin M, i ≠ j → zetas i ≠ zetas j) ∧
    (∑ k : Fin M, lagrangeWeightAtZero zetas k = 1)
  )

theorem checkLagrangeNodes_sound {M : ℕ} (zetas : Fin M → ℚ)
    (h : checkLagrangeNodes zetas = true) :
    (∀ i j : Fin M, i ≠ j → zetas i ≠ zetas j) ∧
    (∑ k : Fin M, (lagrangeWeightAtZero zetas k : ℝ) = 1) := by
  obtain ⟨hdist, hsum⟩ := of_decide_eq_true h
  refine ⟨hdist, ?_⟩
  have hcast : ((∑ k : Fin M, lagrangeWeightAtZero zetas k : ℚ) : ℝ) = (1 : ℝ) := by
    rw [hsum]; norm_num
  simpa only [Rat.cast_sum] using hcast

-- ============================================================================
-- 5. Live Kernel-Checked `libthetasolver-cert-v1` Witness (`s = 2`, `B = 64`)
--    (Unimodularly equivalent via `diag(1, -1)` to `F_2` with `Y_{0,1} = +1/7`)
-- ============================================================================

/-- Live `s = 2` imaginary part `Y = [[5/4, -1/7], [-1/7, 13/8]]`. -/
private def f2_Y : Matrix (Fin 2) (Fin 2) ℚ := !![5/4, -1/7; -1/7, 13/8]

/-- Live `F_2` exact `LDLᵀ` unit lower-triangular factor `L`. -/
private def f2_L : Matrix (Fin 2) (Fin 2) ℚ := !![1, 0; -4/35, 1]

/-- Live `F_2` exact `LDLᵀ` positive diagonal `D = [5/4, 3153/1960]`. -/
private def f2_D : Fin 2 → ℚ := ![5/4, 3153/1960]

/-- Live `F_2` Voronoi-relevant integer vectors `VR(Y)` exported by MV13. -/
private def f2_vr : List (Fin 2 → ℤ) :=
  [![1, 0], ![-1, 0], ![0, 1], ![0, -1], ![1, 1], ![-1, -1]]

/-- Live `F_2` doubled coset minimizers `2 v_0(a)` for `a ∈ {0, 1, 2, 3}`. -/
private def f2_v0_dbl : Fin 4 → (Fin 2 → ℤ) :=
  ![![0, 0], ![-1, 0], ![0, -1], ![-1, -1]]

/-- Live `F_2` exact minimal distances `d_0(a)`. -/
private def f2_d0 : Fin 4 → ℚ := ![0, 5/16, 13/32, 145/224]

/-- Live `F_2` exact per-coset Voronoi gaps `gap_0(a)`. -/
private def f2_gap0 : Fin 4 → ℚ := ![5/4, 83/56, 31/28, 1/7]

/-- Live `F_2` exact 10-step dyadic-rational Stage-1 Streaming-PC disk chain
    exported verbatim by `theta_cli --s 2 --B 64 --direct --emit-cert`. -/
private def f2_s1_steps : List DiskStep := [
  ⟨16, 0, 108806966997271187/9007199254740992, 0,
   4, 4, 5854679515581645/562949953421312, 0, true⟩,
  ⟨108806966997271187/9007199254740992, 0, 157900670506439929/18014398509481984, 0,
   952060961226123/281474976710656, 952060961226123/281474976710656,
   2312148048692013/281474976710656, 0, true⟩,
  ⟨157900670506439929/18014398509481984, 0, 28643181629868211/4503599627370496, 0,
   5526523467725397/2251799813685248, 5526523467725397/2251799813685248,
   419423656032731/70368744177664, 6, false⟩,
  ⟨28643181629868211/4503599627370496, 0, 41566985181264737/9007199254740992, 0,
   8020090856363099/4503599627370496, 8020090856363099/4503599627370496,
   1217335219269399/281474976710656, 6, false⟩,
  ⟨41566985181264737/9007199254740992, 0, 7540251111881423/2251799813685248, 0,
   727422240672133/562949953421312, 727422240672133/562949953421312,
   3533193740407503/1125899906842624, 6, false⟩,
  ⟨7540251111881423/2251799813685248, 0, 21884824827124637/9007199254740992, 0,
   8445081245307195/9007199254740992, 8445081245307195/9007199254740992,
   640921344509921/281474976710656, 6, false⟩,
  ⟨21884824827124637/9007199254740992, 0, 8230241237505271/4503599627370496, 0,
   1383760804110739/2251799813685248, 1383760804110739/2251799813685248,
   7195556181375843/4503599627370496, 6, false⟩,
  ⟨8230241237505271/4503599627370496, 0, 12325557185101187/9007199254740992, 0,
   8438623040631333/18014398509481984, 8438623040631333/18014398509481984,
   5485104976410367/4503599627370496, 6, false⟩,
  ⟨12325557185101187/9007199254740992, 0, 660881704683557/562949953421312, 0,
   7148775143527665/36028797018963968, 7148775143527665/36028797018963968,
   2773250366647767/4503599627370496, 6, false⟩,
  ⟨660881704683557/562949953421312, 0, 1, 0,
   411313355301429/2251799813685248, 411313355301429/2251799813685248,
   4758348273721611/9007199254740992, 6, false⟩
]

/-- **Kernel-Verified Live Certificate Theorem (`F_2`, `s = 2`, `B = 64`):**
    Proves directly inside Lean 4's kernel (`0 sorry`, `0 native_decide`, standard axioms only)
    that the live `theta_cli --emit-cert` witness satisfies:
    1. `f2_Y` is symmetric and strictly positive definite over `ℝ` (via `checkLDLT_spd_sound`);
    2. All 4 coset minimizers & gaps satisfy exact quadratic evaluation and pairwise Voronoi
       inequalities over `ℝ` against the supplied `f2_vr` list (completeness `f2_vr = VR(f2_Y)`
       is verified externally in Tiers 1–2);
    3. All 10 dyadic-rational Stage-1 Streaming-PC disks pass geometric chain connectivity
       `checkDiskChain (16, 0) f2_s1_steps = true` (`(16, 0) → (1, 0)` inside `Re(t) > 0` with
       `‖t_nxt - t_cur‖ ≤ ρ`; analytic per-step DFT modulus checks are verified in Tiers 1–2). -/
theorem f2_live_cert_kernel_verified :
    (f2_Y.IsSymm ∧ ∀ v : Fin 2 → ℝ, v ≠ 0 → 0 < quadFormR (matQToR f2_Y) v) ∧
    (∀ a : Fin 4,
      let wR : Fin 2 → ℝ := vecQToR (fun i => halfIntVec (f2_v0_dbl a) i - 0)
      let YR : Matrix (Fin 2) (Fin 2) ℝ := matQToR f2_Y
      f2_vr ≠ [] ∧
      (∀ i : Fin 2, f2_v0_dbl a i % 2 = (((a.val / 2 ^ i.val) % 2 : ℕ) : ℤ)) ∧
      quadFormR YR wR = (f2_d0 a : ℝ) ∧
      (0 : ℝ) < (f2_gap0 a : ℝ) ∧
      (∀ u ∈ f2_vr, quadFormR YR wR ≤ quadFormR YR (wR + intVecR u)) ∧
      (∀ u ∈ f2_vr, ¬((a.val != 0) = true ∧ ∀ i : Fin 2, f2_v0_dbl a i + u i = 0) →
        (f2_d0 a : ℝ) + (f2_gap0 a : ℝ) ≤ quadFormR YR (wR + intVecR u))) ∧
    checkDiskChain (16, 0) f2_s1_steps = true := by
  have hspd : checkLDLT f2_Y f2_L f2_D = true := by
    simp only [checkLDLT, Bool.and_eq_true, List.all_eq_true, List.mem_finRange, true_implies,
               Bool.or_eq_true, Bool.not_eq_true', decide_eq_true_eq, decide_eq_false_iff_not,
               Fin.forall_fin_two, Fin.sum_univ_two, f2_Y, f2_L, f2_D,
               Matrix.of_apply, Matrix.cons_val', Matrix.cons_val_zero,
               Matrix.cons_val_one, Matrix.cons_val_fin_one]
    norm_num
  have hY := checkLDLT_spd_sound f2_Y f2_L f2_D hspd
  refine ⟨hY, ?_, ?_⟩
  · intro a
    fin_cases a <;>
    · refine checkVoronoiCoset_sound f2_Y hY.1 f2_vr _ _ 0 _ _ _ ?_
      simp only [checkVoronoiCoset, Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true',
                 List.isEmpty_cons, List.all_eq_true, List.mem_finRange, true_implies,
                 decide_eq_true_eq, List.mem_cons, List.not_mem_nil, or_false,
                 forall_eq_or_imp, forall_eq, Fin.forall_fin_two, Fin.sum_univ_two,
                 quadFormQ, bilFormQ, halfIntVec, intVecQ, f2_Y, f2_vr, f2_v0_dbl, f2_d0, f2_gap0,
                 Matrix.of_apply, Matrix.cons_val', Matrix.cons_val_zero, Matrix.cons_val_one,
                 Matrix.cons_val_fin_one, Pi.zero_apply]
      norm_num
  · simp only [checkDiskChain, checkDiskLinks, checkDiskStep, f2_s1_steps,
               Bool.and_eq_true, Bool.true_or, Bool.false_or, decide_eq_true_eq]
    norm_num

-- Negative controls: forged zero vector on odd coset a = 1, empty `vr`, and `delta <= rho_samp` are rejected
example : checkVoronoiCoset f2_Y f2_vr 1 ![0, 0] 0 0 1 false = false := by decide
example : checkDiskStepZ ⟨280, 0, 210, 0, 70, 100, 77, 70, 8, false⟩ = false := by rfl
example : checkVoronoiCoset f2_Y [] 0 ![0, 0] 0 0 1 false = false := by decide

-- ============================================================================
-- 6. Scalable `rfl` Kernel Checkers (Flat Stage-0, Dyadic Stage-1, &
--    Kronecker + SWAR-in-GMP-Nat Voronoi Verification for High Genus s >= 8)
-- ============================================================================

-- ----------------------------------------------------------------------------
-- 6.1 Structural `Nat` Loop Lemmas & Flat `List ℤ` Stage-0 Soundness
-- ----------------------------------------------------------------------------

lemma allRange_eq_true (n : ℕ) (p : ℕ → Bool) :
    allRange n p = true ↔ ∀ i < n, p i = true := by
  induction n with
  | zero => simp [allRange]
  | succ n ih =>
    simp only [allRange, Bool.and_eq_true, ih]
    constructor
    · intro ⟨h2, h1⟩ i hi
      rcases Nat.lt_succ_iff_lt_or_eq.mp hi with hlt | rfl
      · exact h1 i hlt
      · exact h2
    · intro h
      exact ⟨h n (Nat.lt_succ_self n), fun i hi => h i (Nat.lt_succ_of_lt hi)⟩

lemma sumRangeInt_eq_finset (n : ℕ) (f : ℕ → ℤ) :
    sumRangeInt n f = ∑ k ∈ Finset.range n, f k := by
  induction n with
  | zero => simp [sumRangeInt]
  | succ n ih => simp [sumRangeInt, Finset.sum_range_succ, ih]

lemma sumRangeInt_eq_fin (n : ℕ) (f : ℕ → ℤ) :
    sumRangeInt n f = ∑ k : Fin n, f k.val := by
  rw [sumRangeInt_eq_finset, Fin.sum_univ_eq_sum_range]

lemma sumRangeNat_eq_finset (n : ℕ) (f : ℕ → ℕ) :
    sumRangeNat n f = ∑ k ∈ Finset.range n, f k := by
  induction n with
  | zero => simp [sumRangeNat]
  | succ n ih => simp [sumRangeNat, Finset.sum_range_succ, ih]

lemma maxRangeNat_ge (n : ℕ) (f : ℕ → ℕ) :
    ∀ i < n, f i ≤ maxRangeNat n f := by
  induction n with
  | zero => intro i hi; omega
  | succ n ih =>
    intro i hi
    simp only [maxRangeNat]
    rcases Nat.lt_succ_iff_lt_or_eq.mp hi with hlt | rfl
    · exact le_trans (ih i hlt) (le_max_left _ _)
    · exact le_max_right _ _

/-- Flat row-major `s × s` integer matrix from `List ℤ`. -/
def flatMatZ (s : ℕ) (M : List ℤ) : Matrix (Fin s) (Fin s) ℤ :=
  Matrix.of fun i j => M.getD (i.val * s + j.val) 0

/-- Flat row-major `s × s` rational matrix `(1 / D_Y) * M`. -/
def flatMatQ (s D_Y : ℕ) (M : List ℤ) : Matrix (Fin s) (Fin s) ℚ :=
  Matrix.of fun i j => (M.getD (i.val * s + j.val) 0 : ℚ) / (D_Y : ℚ)

/-- Flat row-major `s × s` real matrix `(1 / D_Y) * M`. -/
def flatMatR (s D_Y : ℕ) (M : List ℤ) : Matrix (Fin s) (Fin s) ℝ :=
  matQToR (flatMatQ s D_Y M)

theorem checkUnimodularFlat_sound (s : ℕ) (U Uinv : List ℤ)
    (h : checkUnimodularFlat s U Uinv = true) :
    flatMatZ s U * flatMatZ s Uinv = 1 ∧ flatMatZ s Uinv * flatMatZ s U = 1 := by
  dsimp only [checkUnimodularFlat] at h
  simp only [Bool.and_eq_true, allRange_eq_true, beq_iff_eq] at h
  obtain ⟨_, hall⟩ := h
  constructor <;> (
    ext i j
    have hij := hall i.val i.isLt j.val j.isLt
    simp only [Matrix.mul_apply, Matrix.one_apply, flatMatZ, Matrix.of_apply]
    have hfin : (if i = j then (1 : ℤ) else 0) = if i.val = j.val then 1 else 0 := by
      by_cases he : i = j
      · subst he; simp
      · have hne : i.val ≠ j.val := fun hv => he (Fin.ext hv)
        simp [he, hne]
    rw [hfin]
    first
    | (have h1 := hij.1; rw [sumRangeInt_eq_fin] at h1; exact h1)
    | (have h2 := hij.2; rw [sumRangeInt_eq_fin] at h2; exact h2))

/-- Helper: any lower-triangular real matrix with nonzero diagonal has trivial transpose kernel. -/
private lemma lower_transpose_ker_trivial {s : ℕ}
    (L : Matrix (Fin s) (Fin s) ℝ)
    (hdiag : ∀ i : Fin s, L i i ≠ 0)
    (hupper : ∀ i j : Fin s, i < j → L i j = 0)
    (v : Fin s → ℝ)
    (hker : ∀ k : Fin s, ∑ i : Fin s, L i k * v i = 0) :
    ∀ i : Fin s, v i = 0 := by
  suffices h : ∀ (d : ℕ) (i : Fin s), s - 1 - i.val = d → v i = 0 by
    intro i; exact h (s - 1 - i.val) i rfl
  intro d
  induction d using Nat.strong_induction_on with
  | ind d ih =>
    intro k hk
    have hsum := hker k
    have hsplit : ∑ i : Fin s, L i k * v i = L k k * v k +
        ∑ i ∈ Finset.univ.erase k, L i k * v i := by
      rw [← Finset.add_sum_erase _ (fun i => L i k * v i) (Finset.mem_univ k)]
    have hrest : ∑ i ∈ Finset.univ.erase k, L i k * v i = 0 := by
      apply Finset.sum_eq_zero
      intro i hi
      have hne : i ≠ k := Finset.ne_of_mem_erase hi
      rcases lt_or_gt_of_ne hne with hlt | hgt
      · rw [hupper i k hlt, zero_mul]
      · have hvi : v i = 0 := ih (s - 1 - i.val) (by omega) i rfl
        rw [hvi, mul_zero]
    rw [hsplit, hrest, add_zero] at hsum
    exact (mul_eq_zero.mp hsum).resolve_left (hdiag k)

theorem checkLDLTInt_spd_sound (s D_Y : ℕ) (Y_Z L_Z : List ℤ) (P_num : List ℕ) (P_den : ℕ)
    (h : checkLDLTInt s D_Y Y_Z L_Z P_num P_den = true) :
    (flatMatQ s D_Y Y_Z).IsSymm ∧
    ∀ v : Fin s → ℝ, v ≠ 0 → 0 < quadFormR (flatMatR s D_Y Y_Z) v := by
  dsimp only [checkLDLTInt] at h
  simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true',
             allRange_eq_true, decide_eq_true_eq, decide_eq_false_iff_not, beq_iff_eq] at h
  obtain ⟨⟨⟨⟨⟨⟨hDY, hPden⟩, _⟩, _⟩, _⟩, hdiagP⟩, hentry⟩ := h
  have hDYR : (0 : ℝ) < (D_Y : ℝ) := by exact_mod_cast hDY
  have hPdenR : (0 : ℝ) < (P_den : ℝ) := by exact_mod_cast hPden
  have hDYQ : (D_Y : ℚ) ≠ 0 := by exact_mod_cast hDY.ne'
  have hPdenQ : (P_den : ℚ) ≠ 0 := by exact_mod_cast hPden.ne'
  have hYmul : ∀ i j : Fin s,
      (P_den : ℤ) * Y_Z.getD (i.val * s + j.val) 0 =
      ∑ k : Fin s, L_Z.getD (i.val * s + k.val) 0 * (P_num.getD k.val 0 : ℤ) *
        L_Z.getD (j.val * s + k.val) 0 := by
    intro i j
    have he := (hentry i.val i.isLt j.val j.isLt).2
    rw [sumRangeInt_eq_fin] at he
    exact he
  constructor
  · ext i j
    simp only [Matrix.transpose_apply, flatMatQ, Matrix.of_apply]
    have hji := hYmul j i
    have hij := hYmul i j
    have heqZ : (P_den : ℤ) * Y_Z.getD (j.val * s + i.val) 0 =
        (P_den : ℤ) * Y_Z.getD (i.val * s + j.val) 0 := by
      rw [hji, hij]
      refine Finset.sum_congr rfl fun k _ => ?_
      ring
    have hZ : Y_Z.getD (j.val * s + i.val) 0 = Y_Z.getD (i.val * s + j.val) 0 :=
      mul_left_cancel₀ (by exact_mod_cast hPden.ne') heqZ
    rw [hZ]
  · intro v hv
    set LR : Matrix (Fin s) (Fin s) ℝ := Matrix.of fun i j => (L_Z.getD (i.val * s + j.val) 0 : ℝ)
    set DR : Fin s → ℝ := fun k => (P_num.getD k.val 0 : ℝ) / ((D_Y : ℝ) * (P_den : ℝ))
    have hYentry : ∀ i j : Fin s,
        flatMatR s D_Y Y_Z i j = ∑ k : Fin s, LR i k * DR k * LR j k := by
      intro i j
      have hcast : ((P_den : ℝ) * (Y_Z.getD (i.val * s + j.val) 0 : ℝ)) =
          ∑ k : Fin s, LR i k * (P_num.getD k.val 0 : ℝ) * LR j k := by
        have h1 := congrArg (Int.cast : ℤ → ℝ) (hYmul i j)
        simpa [LR, Matrix.of_apply] using h1
      have hdiv : flatMatR s D_Y Y_Z i j =
          ((P_den : ℝ) * (Y_Z.getD (i.val * s + j.val) 0 : ℝ)) / ((D_Y : ℝ) * (P_den : ℝ)) := by
        simp only [flatMatR, matQToR, flatMatQ, Matrix.map_apply, Matrix.of_apply,
                   Rat.cast_div, Rat.cast_intCast, Rat.cast_natCast]
        field_simp [hDYR.ne', hPdenR.ne']
      rw [hdiv, hcast, Finset.sum_div]
      refine Finset.sum_congr rfl fun k _ => ?_
      dsimp only [DR]; ring
    have hquad : quadFormR (flatMatR s D_Y Y_Z) v =
        ∑ k : Fin s, DR k * (∑ i : Fin s, LR i k * v i) ^ 2 := by
      unfold quadFormR bilFormR
      calc ∑ i : Fin s, ∑ j : Fin s, v i * flatMatR s D_Y Y_Z i j * v j
          = ∑ i : Fin s, ∑ j : Fin s, ∑ k : Fin s,
              DR k * (LR i k * v i) * (LR j k * v j) := by
            refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
            rw [hYentry i j, Finset.mul_sum, Finset.sum_mul]
            refine Finset.sum_congr rfl fun k _ => ?_; ring
        _ = ∑ i : Fin s, ∑ k : Fin s, ∑ j : Fin s,
              DR k * (LR i k * v i) * (LR j k * v j) :=
            Finset.sum_congr rfl fun _ _ => Finset.sum_comm
        _ = ∑ k : Fin s, ∑ i : Fin s, ∑ j : Fin s,
              DR k * (LR i k * v i) * (LR j k * v j) :=
            Finset.sum_comm
        _ = ∑ k : Fin s, DR k * (∑ i : Fin s, LR i k * v i) ^ 2 := by
            refine Finset.sum_congr rfl fun k _ => ?_
            rw [sq, Finset.sum_mul_sum, Finset.mul_sum]
            refine Finset.sum_congr rfl fun i _ => ?_
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun j _ => ?_; ring
    rw [hquad]
    have hDpos : ∀ k : Fin s, (0 : ℝ) < DR k := by
      intro k
      have hk : (0 : ℝ) < (P_num.getD k.val 0 : ℝ) := by
        exact_mod_cast (hdiagP k.val k.isLt).2
      exact div_pos hk (mul_pos hDYR hPdenR)
    have hnonneg : ∀ k ∈ (Finset.univ : Finset (Fin s)),
        0 ≤ DR k * (∑ i : Fin s, LR i k * v i) ^ 2 :=
      fun k _ => mul_nonneg (hDpos k).le (sq_nonneg _)
    have hex : ∃ k ∈ (Finset.univ : Finset (Fin s)),
        0 < DR k * (∑ i : Fin s, LR i k * v i) ^ 2 := by
      by_contra hall
      push Not at hall
      have hker : ∀ k : Fin s, ∑ i : Fin s, LR i k * v i = 0 := by
        intro k
        have hle := hall k (Finset.mem_univ k)
        have hDk := hDpos k
        have hsq : (∑ i : Fin s, LR i k * v i) ^ 2 ≤ 0 := by nlinarith
        exact sq_eq_zero_iff.mp (le_antisymm hsq (sq_nonneg _))
      have hLRdiag : ∀ i : Fin s, LR i i ≠ 0 := by
        intro i
        have hi : (0 : ℝ) < (L_Z.getD (i.val * s + i.val) 0 : ℝ) := by
          exact_mod_cast (hdiagP i.val i.isLt).1
        simpa [LR, Matrix.of_apply] using hi.ne'
      have hLRupper : ∀ i j : Fin s, i < j → LR i j = 0 := by
        intro i j hij
        rcases (hentry i.val i.isLt j.val j.isLt).1 with hnot | heq
        · exact absurd hij hnot
        · dsimp only [LR, Matrix.of_apply]; rw [heq]; simp
      exact hv (funext (lower_transpose_ker_trivial LR hLRdiag hLRupper v hker))
    exact Finset.sum_pos' hnonneg hex

-- ----------------------------------------------------------------------------
-- 6.2 Cleared-Denominator Integer Stage-1 Disk Chain Soundness
-- ----------------------------------------------------------------------------

def _root_.CertKernel.DiskStepZ.toDiskStep (st : DiskStepZ) : DiskStep :=
  ⟨(st.cur_re : ℚ) / st.den, (st.cur_im : ℚ) / st.den,
   (st.nxt_re : ℚ) / st.den, (st.nxt_im : ℚ) / st.den,
   (st.rho : ℚ) / st.den, (st.rho_samp : ℚ) / st.den, (st.delta : ℚ) / st.den,
   st.N_use, st.is_tail⟩

lemma checkDiskStepZ_sound (st : DiskStepZ) (h : checkDiskStepZ st = true) :
    checkDiskStep st.toDiskStep = true := by
  dsimp only [checkDiskStepZ] at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨⟨⟨hden, hrho⟩, hrsamp⟩, hdel⟩, hrhp⟩, hcont⟩, hN⟩ := h
  have hdenQ : (0 : ℚ) < (st.den : ℚ) := by exact_mod_cast hden
  have hden2 : (0 : ℚ) < (st.den : ℚ) ^ 2 := sq_pos_of_pos hdenQ
  dsimp only [checkDiskStep, _root_.CertKernel.DiskStepZ.toDiskStep]
  simp only [Bool.and_eq_true, decide_eq_true_eq]
  refine ⟨⟨⟨⟨⟨div_pos (by exact_mod_cast hrho) hdenQ,
               div_le_div_of_nonneg_right (by exact_mod_cast hrsamp) hdenQ.le⟩,
              div_lt_div_of_pos_right (by exact_mod_cast hdel) hdenQ⟩, ?_⟩, ?_⟩, hN⟩
  · rw [← sub_div]; exact div_pos (by exact_mod_cast hrhp) hdenQ
  · have hq : ((st.nxt_re - st.cur_re : ℚ) ^ 2 + (st.nxt_im - st.cur_im : ℚ) ^ 2) ≤
        (st.rho : ℚ) ^ 2 := by
      have hc : (((st.nxt_re - st.cur_re) * (st.nxt_re - st.cur_re) +
                  (st.nxt_im - st.cur_im) * (st.nxt_im - st.cur_im) : ℤ) : ℚ) ≤
                ((st.rho * st.rho : ℤ) : ℚ) := by exact_mod_cast hcont
      simpa only [sq, Int.cast_add, Int.cast_mul, Int.cast_sub] using hc
    have hlhs : ((st.nxt_re : ℚ) / st.den - (st.cur_re : ℚ) / st.den) ^ 2 +
        ((st.nxt_im : ℚ) / st.den - (st.cur_im : ℚ) / st.den) ^ 2 =
        ((st.nxt_re - st.cur_re : ℚ) ^ 2 + (st.nxt_im - st.cur_im : ℚ) ^ 2) / (st.den : ℚ) ^ 2 := by
      field_simp [hdenQ.ne']
    have hrhs : ((st.rho : ℚ) / st.den) ^ 2 = (st.rho : ℚ) ^ 2 / (st.den : ℚ) ^ 2 := by
      rw [div_pow]
    rw [hlhs, hrhs]
    exact div_le_div_of_nonneg_right hq hden2.le

lemma checkDiskLinksZ_sound (cur_re cur_im : ℤ) (cur_den : ℕ) (steps : List DiskStepZ)
    (h : checkDiskLinksZ cur_re cur_im cur_den steps = true) :
    checkDiskLinks ((cur_re : ℚ) / cur_den, (cur_im : ℚ) / cur_den)
      (steps.map DiskStepZ.toDiskStep) = true := by
  induction steps generalizing cur_re cur_im cur_den with
  | nil =>
      dsimp only [checkDiskLinksZ] at h
      simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h
      obtain ⟨⟨hden, hre⟩, him⟩ := h
      have hdenQ : (cur_den : ℚ) ≠ 0 := by exact_mod_cast hden.ne'
      simp only [List.map_nil, checkDiskLinks, decide_eq_true_eq, Prod.mk.injEq]
      exact ⟨by rw [hre, Int.cast_natCast, div_self hdenQ], by rw [him]; simp⟩
  | cons st rest ih =>
      dsimp only [checkDiskLinksZ] at h
      simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h
      obtain ⟨⟨⟨⟨⟨hcden, hsden⟩, hre⟩, him⟩, hst⟩, hrest⟩ := h
      have hcQ : (cur_den : ℚ) ≠ 0 := by exact_mod_cast hcden.ne'
      have hsQ : (st.den : ℚ) ≠ 0 := by exact_mod_cast hsden.ne'
      have hreQ : (st.cur_re : ℚ) / st.den = (cur_re : ℚ) / cur_den := by
        rw [div_eq_div_iff hsQ hcQ]
        have := congrArg (Int.cast : ℤ → ℚ) hre
        simpa using this.symm
      have himQ : (st.cur_im : ℚ) / st.den = (cur_im : ℚ) / cur_den := by
        rw [div_eq_div_iff hsQ hcQ]
        have := congrArg (Int.cast : ℤ → ℚ) him
        simpa using this.symm
      simp only [List.map_cons, checkDiskLinks, Bool.and_eq_true, decide_eq_true_eq,
                 DiskStepZ.toDiskStep, Prod.mk.injEq]
      exact ⟨⟨⟨hreQ, himQ⟩, checkDiskStepZ_sound st hst⟩,
             ih st.nxt_re st.nxt_im st.den hrest⟩

/-- **Integer Disk-Chain Soundness:** lifts fast `rfl` integer disk-chain checks directly to
    `checkDiskChain`, composing with `disk_chain_sign_lock_propagation`. -/
theorem checkDiskChainZ_sound (start_re start_im : ℤ) (start_den : ℕ) (steps : List DiskStepZ)
    (h : checkDiskChainZ start_re start_im start_den steps = true) :
    checkDiskChain ((start_re : ℚ) / start_den, (start_im : ℚ) / start_den)
      (steps.map DiskStepZ.toDiskStep) = true := by
  dsimp only [checkDiskChainZ] at h
  simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h
  obtain ⟨⟨⟨hden, hre⟩, him⟩, hlinks⟩ := h
  have hdenQ : (0 : ℚ) < (start_den : ℚ) := by exact_mod_cast hden
  dsimp only [checkDiskChain]
  simp only [Bool.and_eq_true, decide_eq_true_eq]
  refine ⟨⟨div_pos (by exact_mod_cast hre) hdenQ, by rw [him]; simp⟩,
          checkDiskLinksZ_sound start_re start_im start_den steps hlinks⟩

-- ----------------------------------------------------------------------------
-- 6.3 Radix, `packTree`, Kronecker Multiplication & SWAR Inequality Core
-- ----------------------------------------------------------------------------

/-- Pairwise bottom-up reduction for `O(M log M)` structural binary-tree packing. -/
def pairUp (step : ℕ) : List ℕ → List ℕ
  | [] => []
  | [x] => [x]
  | x :: y :: rest => (x + (y <<< step)) :: pairUp step rest

def packTreeGo : ℕ → ℕ → List ℕ → ℕ
  | 0, _, xs => xs.headD 0
  | fuel + 1, step, xs =>
    match xs with
    | [] => 0
    | [x] => x
    | _ => packTreeGo fuel (2 * step) (pairUp step xs)

/-- Structural binary-tree packer computing `∑_{m < xs.length} xs[m] * 2^(m * step)`. -/
def packTree (step : ℕ) (xs : List ℕ) : ℕ :=
  packTreeGo 20 step xs

private lemma getD_of_lt {α : Type*} (l : List α) (i : ℕ) (d : α) (h : i < l.length) :
    l.getD i d = l[i] := by
  simp [List.getD, h]

private lemma getD_map_range {α : Type*} (n : ℕ) (f : ℕ → α) (d : α) (i : ℕ) (hi : i < n) :
    ((List.range n).map f).getD i d = f i := by
  rw [getD_of_lt _ _ _ (by simp [hi]), List.getElem_map, List.getElem_range]

private lemma list_getD_eq_zero_of_ge {xs : List ℕ} {i : ℕ} (h : xs.length ≤ i) :
    xs.getD i 0 = 0 := by
  simp [List.getD, List.getElem?_eq_none h]

private lemma pairUp_length (step : ℕ) (xs : List ℕ) :
    (pairUp step xs).length = (xs.length + 1) / 2 := by
  match xs with
  | [] => simp [pairUp]
  | [_] => simp [pairUp]
  | _ :: _ :: rest =>
      simp only [pairUp, List.length_cons]
      rw [pairUp_length step rest]
      omega

private lemma pairUp_sum (step : ℕ) (xs : List ℕ) :
    ∑ m ∈ Finset.range (pairUp step xs).length, (pairUp step xs).getD m 0 * 2 ^ (m * (2 * step)) =
    ∑ m ∈ Finset.range xs.length, xs.getD m 0 * 2 ^ (m * step) := by
  match xs with
  | [] => simp [pairUp]
  | [x] => simp [pairUp]
  | x :: y :: rest =>
      simp only [pairUp, List.length_cons]
      rw [Finset.sum_range_succ', Finset.sum_range_succ', Finset.sum_range_succ']
      have ih := pairUp_sum step rest
      simp only [List.getD_cons_zero, List.getD_cons_succ, zero_mul, pow_zero, mul_one,
                 Nat.shiftLeft_eq]
      have h1 : ∑ m ∈ Finset.range (pairUp step rest).length,
          (pairUp step rest).getD m 0 * 2 ^ ((m + 1) * (2 * step)) =
          (∑ m ∈ Finset.range (pairUp step rest).length,
            (pairUp step rest).getD m 0 * 2 ^ (m * (2 * step))) * 2 ^ (2 * step) := by
        rw [Finset.sum_mul]
        refine Finset.sum_congr rfl fun m _ => ?_
        rw [mul_assoc, ← pow_add, Nat.add_mul, one_mul]
      have h2 : ∑ m ∈ Finset.range rest.length,
          rest.getD m 0 * 2 ^ ((m + 1 + 1) * step) =
          (∑ m ∈ Finset.range rest.length, rest.getD m 0 * 2 ^ (m * step)) * 2 ^ (2 * step) := by
        rw [Finset.sum_mul]
        refine Finset.sum_congr rfl fun m _ => ?_
        rw [mul_assoc, ← pow_add]
        congr 2; ring
      rw [h1, h2, ih]
      ring

lemma packTreeGo_eq_sum (fuel step : ℕ) (xs : List ℕ) (hlen : xs.length ≤ 2 ^ fuel) :
    packTreeGo fuel step xs = ∑ m ∈ Finset.range xs.length, xs.getD m 0 * 2 ^ (m * step) := by
  induction fuel generalizing step xs with
  | zero =>
      cases xs with
      | nil => simp [packTreeGo]
      | cons x rest =>
          cases rest with
          | nil => simp [packTreeGo]
          | cons _ _ => simp at hlen
  | succ fuel ih =>
      cases xs with
      | nil => simp [packTreeGo]
      | cons x rest =>
          cases rest with
          | nil => simp [packTreeGo]
          | cons y tl =>
              simp only [packTreeGo]
              have hpl : (pairUp step (x :: y :: tl)).length ≤ 2 ^ fuel := by
                rw [pairUp_length]
                have h2 : 2 ^ (fuel + 1) = 2 * 2 ^ fuel := by rw [pow_succ]; ring
                omega
              rw [ih (2 * step) (pairUp step (x :: y :: tl)) hpl, pairUp_sum]

lemma repOnesGo_eq_sum (fuel step M : ℕ) (hM : M < 2 ^ fuel) :
    repOnesGo fuel step M = ∑ m ∈ Finset.range M, 2 ^ (m * step) := by
  induction fuel generalizing M with
  | zero =>
      have h0 : M = 0 := by simp at hM; omega
      subst h0; simp [repOnesGo]
  | succ fuel ih =>
      rw [repOnesGo]
      by_cases h0 : M = 0
      · subst h0; simp
      · simp only [beq_iff_eq, h0, ↓reduceIte]
        set half := M / 2
        have hhalf_lt : half < 2 ^ fuel := by
          have : 2 ^ (fuel + 1) = 2 * 2 ^ fuel := by rw [pow_succ]; ring
          omega
        rw [ih half hhalf_lt]
        have hboth : Nat.add (∑ m ∈ Finset.range half, 2 ^ (m * step))
            (Nat.shiftLeft (∑ m ∈ Finset.range half, 2 ^ (m * step)) (Nat.mul half step)) =
            ∑ m ∈ Finset.range (2 * half), 2 ^ (m * step) := by
          change (∑ m ∈ Finset.range half, 2 ^ (m * step)) +
            ((∑ m ∈ Finset.range half, 2 ^ (m * step)) <<< (half * step)) = _
          rw [Nat.shiftLeft_eq]
          have hsplit : 2 * half = half + half := by omega
          rw [hsplit, Finset.sum_range_add, Finset.sum_mul]
          congr 1
          refine Finset.sum_congr rfl fun m _ => ?_
          rw [← pow_add, add_comm, ← Nat.add_mul]
        by_cases hev : M % 2 = 0
        · simp only [hev, ↓reduceIte]
          have h2h : 2 * half = M := by omega
          rw [hboth, h2h]
        · simp only [hev, ↓reduceIte]
          have h2h : 2 * half + 1 = M := by omega
          rw [hboth, ← h2h]
          change 1 + ((∑ m ∈ Finset.range (2 * half), 2 ^ (m * step)) <<< step) = _
          rw [Nat.shiftLeft_eq, Finset.sum_range_succ', zero_mul, pow_zero, add_comm, Finset.sum_mul]
          congr 1
          refine Finset.sum_congr rfl fun m _ => ?_
          rw [← pow_add, Nat.add_mul, one_mul]

lemma repOnes_eq_sum (step M : ℕ) (hM : M ≤ 2 ^ 20) :
    repOnes step M = ∑ m ∈ Finset.range M, 2 ^ (m * step) :=
  repOnesGo_eq_sum 21 step M (by omega)

/-- Radix upper bound: `∑_{m < M} f m * 2^(m * step) < 2^(M * step)` when `∀ m < M, f m < 2^step`. -/
lemma sum_pow2_lt (M step : ℕ) (f : ℕ → ℕ) (hf : ∀ m < M, f m < 2 ^ step) :
    ∑ m ∈ Finset.range M, f m * 2 ^ (m * step) < 2 ^ (M * step) := by
  induction M with
  | zero => simp
  | succ M ih =>
      rw [Finset.sum_range_succ]
      have h1 := ih (fun m hm => hf m (Nat.lt_succ_of_lt hm))
      have h2 := hf M (Nat.lt_succ_self M)
      have h3 : (M + 1) * step = M * step + step := by ring
      rw [h3, pow_add]
      have h4 : f M * 2 ^ (M * step) + 2 ^ (M * step) ≤ 2 ^ step * 2 ^ (M * step) := by
        have : f M + 1 ≤ 2 ^ step := h2
        calc f M * 2 ^ (M * step) + 2 ^ (M * step)
            = (f M + 1) * 2 ^ (M * step) := by ring
          _ ≤ 2 ^ step * 2 ^ (M * step) := Nat.mul_le_mul_right _ this
      linarith

/-- Fundamental bit-slice extraction lemma for non-overlapping radix-`2^step` sums. -/
lemma testBit_sum_pow2 (M step : ℕ) (hstep : 0 < step) (f : ℕ → ℕ)
    (hf : ∀ m < M, f m < 2 ^ step) (k : ℕ) :
    (∑ m ∈ Finset.range M, f m * 2 ^ (m * step)).testBit k =
      if k / step < M then (f (k / step)).testBit (k % step) else false := by
  induction M generalizing k with
  | zero => simp
  | succ M ih =>
      rw [Finset.sum_range_succ]
      have hlo : ∑ m ∈ Finset.range M, f m * 2 ^ (m * step) < 2 ^ (M * step) :=
        sum_pow2_lt M step f (fun m hm => hf m (Nat.lt_succ_of_lt hm))
      have hlo_div : (∑ m ∈ Finset.range M, f m * 2 ^ (m * step)) / 2 ^ (M * step) = 0 :=
        Nat.div_eq_of_lt hlo
      -- Split depending on whether `k < M * step` or `M * step ≤ k`
      by_cases hk : k < M * step
      · have hq : k / step < M := (Nat.div_lt_iff_lt_mul hstep).mpr hk
        have hq' : k / step < M + 1 := Nat.lt_succ_of_lt hq
        have hadd : (∑ m ∈ Finset.range M, f m * 2 ^ (m * step) + f M * 2 ^ (M * step)).testBit k =
            (∑ m ∈ Finset.range M, f m * 2 ^ (m * step)).testBit k := by
          have hpow : f M * 2 ^ (M * step) = (f M * 2 ^ (M * step - k)) * 2 ^ k := by
            have : 2 ^ (M * step) = 2 ^ (M * step - k) * 2 ^ k := by
              rw [← pow_add, Nat.sub_add_cancel hk.le]
            rw [this]; ring
          rw [Nat.testBit, Nat.testBit, Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow,
              hpow, Nat.add_mul_div_right _ _ (by positivity)]
          have hpos : 0 < M * step - k := by omega
          have heven : 2 ∣ f M * 2 ^ (M * step - k) := by
            obtain ⟨d, hd⟩ := Nat.exists_eq_succ_of_ne_zero hpos.ne'
            rw [hd, pow_succ]; exact ⟨f M * 2 ^ d, by ring⟩
          rw [Nat.one_and_eq_mod_two, Nat.one_and_eq_mod_two, Nat.add_mod,
              Nat.mod_eq_zero_of_dvd heven, add_zero, Nat.mod_mod]
        rw [hadd, ih (fun m hm => hf m (Nat.lt_succ_of_lt hm)) k]
        simp [hq, hq']
      · push Not at hk
        have hge : M ≤ k / step := (Nat.le_div_iff_mul_le hstep).mpr hk
        have hdiv : (∑ m ∈ Finset.range M, f m * 2 ^ (m * step) + f M * 2 ^ (M * step)) / 2 ^ k =
            f M / 2 ^ (k - M * step) := by
          have hpow : 2 ^ k = 2 ^ (M * step) * 2 ^ (k - M * step) := by
            rw [← pow_add, Nat.add_sub_of_le hk]
          rw [hpow, ← Nat.div_div_eq_div_mul, Nat.add_mul_div_right _ _ (by positivity),
              hlo_div, zero_add]
        have htb : (∑ m ∈ Finset.range M, f m * 2 ^ (m * step) + f M * 2 ^ (M * step)).testBit k =
            (f M).testBit (k - M * step) := by
          rw [Nat.testBit, Nat.testBit, Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow, hdiv]
        rw [htb]
        by_cases hlt : k / step < M + 1
        · have heq : k / step = M := by omega
          have hrem : k - M * step = k % step := by
            have hdm := Nat.div_add_mod k step
            rw [heq, mul_comm step M] at hdm; omega
          simp [heq, hrem]
        · simp only [hlt, ↓reduceIte]
          have hge1 : M + 1 ≤ k / step := by omega
          have hbig : step ≤ k - M * step := by
            have h1 := Nat.mul_le_mul_right step hge1
            have h2 := Nat.div_mul_le_self k step
            have h3 : (M + 1) * step = M * step + step := by ring
            omega
          exact Nat.testBit_lt_two_pow (lt_of_lt_of_le (hf M (Nat.lt_succ_self M))
            (Nat.pow_le_pow_right (by omega) hbig))

/-- Exact lane extraction from a non-overlapping radix-`2^step` sum. -/
lemma div_mod_sum_pow2 (M step : ℕ) (hstep : 0 < step) (f : ℕ → ℕ)
    (hf : ∀ m < M, f m < 2 ^ step) (m : ℕ) (hm : m < M) :
    (∑ r ∈ Finset.range M, f r * 2 ^ (r * step)) / 2 ^ (m * step) % 2 ^ step = f m := by
  apply Nat.eq_of_testBit_eq
  intro b
  rw [Nat.testBit_mod_two_pow, Nat.testBit_div_two_pow]
  by_cases hb : b < step
  · simp only [hb, decide_true, Bool.true_and]
    rw [add_comm b (m * step), testBit_sum_pow2 M step hstep f hf (m * step + b)]
    have hq : (m * step + b) / step = m := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ hstep, Nat.div_eq_of_lt hb, zero_add]
    have hr : (m * step + b) % step = b := by
      rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hb]
    simp [hq, hr, hm]
  · simp only [hb, decide_false, Bool.false_and]
    symm
    exact Nat.testBit_lt_two_pow (lt_of_lt_of_le (hf m hm)
      (Nat.pow_le_pow_right (by omega) (by omega)))

/-- **Kronecker Single-Block Convolution Identity:**
    For `s ≥ 1`, `W ≥ 1`, `u_i ≤ U_max`, `y_j ≤ Y_max`, and `s * U_max * Y_max < 2^W`,
    the product `(∑ i < s, u_i 2^(i*W)) * (∑ j < s, y_{s-1-j} 2^(j*W))` is strictly `< 2^((2s-1)*W)`
    and its `(s-1)`-th radix-`2^W` lane equals `∑_{i < s} u_i * y_i`. -/
lemma kron_block_conv (s W U_max Y_max : ℕ) (hs : 1 ≤ s) (hW : 1 ≤ W)
    (u y : ℕ → ℕ)
    (hu : ∀ i < s, u i ≤ U_max) (hy : ∀ j < s, y j ≤ Y_max)
    (hnoov : s * U_max * Y_max < 2 ^ W) :
    let P := (∑ i ∈ Finset.range s, u i * 2 ^ (i * W)) *
             (∑ j ∈ Finset.range s, y (s - 1 - j) * 2 ^ (j * W))
    P < 2 ^ ((2 * s - 1) * W) ∧
    (P / 2 ^ ((s - 1) * W)) % 2 ^ W = ∑ i ∈ Finset.range s, u i * y i := by
  intro P
  set c : ℕ → ℕ := fun r =>
    ∑ i ∈ Finset.range s, if i ≤ r ∧ r - i < s then u i * y (s - 1 - (r - i)) else 0
  have hP_eq : P = ∑ r ∈ Finset.range (2 * s - 1), c r * 2 ^ (r * W) := by
    dsimp only [P, c]
    rw [Finset.sum_mul]
    simp_rw [Finset.mul_sum]
    calc ∑ i ∈ Finset.range s, ∑ j ∈ Finset.range s,
            u i * 2 ^ (i * W) * (y (s - 1 - j) * 2 ^ (j * W))
        = ∑ i ∈ Finset.range s, ∑ j ∈ Finset.range s,
            (u i * y (s - 1 - j)) * 2 ^ ((i + j) * W) := by
          refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
          rw [Nat.add_mul, pow_add]; ring
      _ = ∑ i ∈ Finset.range s, ∑ r ∈ Finset.range (2 * s - 1),
            (if i ≤ r ∧ r - i < s then u i * y (s - 1 - (r - i)) else 0) * 2 ^ (r * W) := by
          refine Finset.sum_congr rfl fun i hi => ?_
          rw [Finset.mem_range] at hi
          symm
          simp_rw [ite_mul, zero_mul]
          rw [Finset.sum_ite, Finset.sum_const_zero, add_zero]
          refine Finset.sum_bij (fun r hr => r - i) ?_ ?_ ?_ ?_
          · intro r hr
            simp only [Finset.mem_filter, Finset.mem_range] at hr
            exact Finset.mem_range.mpr hr.2.2
          · intro r1 hr1 r2 hr2 heq
            simp only [Finset.mem_filter, Finset.mem_range] at hr1 hr2
            omega
          · intro j hj
            rw [Finset.mem_range] at hj
            refine ⟨i + j, ?_, by omega⟩
            simp only [Finset.mem_filter, Finset.mem_range]
            omega
          · intro r hr
            simp only [Finset.mem_filter, Finset.mem_range] at hr
            have : i + (r - i) = r := by omega
            rw [this]
      _ = ∑ r ∈ Finset.range (2 * s - 1),
            (∑ i ∈ Finset.range s,
              if i ≤ r ∧ r - i < s then u i * y (s - 1 - (r - i)) else 0) * 2 ^ (r * W) := by
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun r _ => ?_
          rw [Finset.sum_mul]
  have hc_lt : ∀ r < 2 * s - 1, c r < 2 ^ W := by
    intro r _
    have hle : c r ≤ ∑ _i ∈ Finset.range s, U_max * Y_max := by
      refine Finset.sum_le_sum fun i hi => ?_
      rw [Finset.mem_range] at hi
      split_ifs with hcond
      · exact Nat.mul_le_mul (hu i hi) (hy (s - 1 - (r - i)) (by omega))
      · exact Nat.zero_le _
    rw [Finset.sum_const, Finset.card_range, smul_eq_mul, ← mul_assoc] at hle
    exact lt_of_le_of_lt hle hnoov
  have hmid : c (s - 1) = ∑ i ∈ Finset.range s, u i * y i := by
    refine Finset.sum_congr rfl fun i hi => ?_
    rw [Finset.mem_range] at hi
    have h1 : i ≤ s - 1 ∧ (s - 1) - i < s := by omega
    simp [h1, show s - 1 - (s - 1 - i) = i by omega]
  rw [hP_eq]
  refine ⟨sum_pow2_lt (2 * s - 1) W c hc_lt, ?_⟩
  rw [div_mod_sum_pow2 (2 * s - 1) W (by omega) c hc_lt (s - 1) (by omega), hmid]

/-- **Kronecker Multi-Block Dot-Product Extraction (`Nat.mul` + `Nat.land`):**
    Multiplying `U_pack` (`M` packed `s`-vectors) by reversed `Y_rev` computes all `M` exact
    dot products simultaneously at lane `s - 1` of each block, and masking with `slotMask`
    isolates them cleanly into `∑_{m < M} (∑_{i < s} u m i * y i) * 2^(m * step + midOff)`. -/
theorem kronMul_mask_eq (s W M U_max Y_max : ℕ) (hs : 1 ≤ s) (hW : 1 ≤ W)
    (u : ℕ → ℕ → ℕ) (y : ℕ → ℕ)
    (hu : ∀ m < M, ∀ i < s, u m i ≤ U_max) (hy : ∀ j < s, y j ≤ Y_max)
    (hnoov : s * U_max * Y_max < 2 ^ W) :
    let step := (2 * s - 1) * W
    let midOff := (s - 1) * W
    let U_pack := ∑ m ∈ Finset.range M,
      (∑ i ∈ Finset.range s, u m i * 2 ^ (i * W)) * 2 ^ (m * step)
    let Y_rev := ∑ j ∈ Finset.range s, y (s - 1 - j) * 2 ^ (j * W)
    let slotMask := (∑ m ∈ Finset.range M, 2 ^ (m * step)) * 2 ^ midOff * (2 ^ W - 1)
    ((U_pack * Y_rev) &&& slotMask) =
      ∑ m ∈ Finset.range M,
        ((∑ i ∈ Finset.range s, u m i * y i) * 2 ^ midOff) * 2 ^ (m * step) := by
  intro step midOff U_pack Y_rev slotMask
  have hstep_pos : 0 < step := by
    have : 1 ≤ 2 * s - 1 := by omega
    exact Nat.mul_pos this hW
  set blk : ℕ → ℕ := fun m =>
    (∑ i ∈ Finset.range s, u m i * 2 ^ (i * W)) * Y_rev
  have hprod : U_pack * Y_rev = ∑ m ∈ Finset.range M, blk m * 2 ^ (m * step) := by
    dsimp only [U_pack, blk]
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun m _ => ?_; ring
  have hblk_lt : ∀ m < M, blk m < 2 ^ step := fun m hm =>
    (kron_block_conv s W U_max Y_max hs hW (u m) y (hu m hm) hy hnoov).1
  have hblk_mid : ∀ m < M, (blk m / 2 ^ midOff) % 2 ^ W = ∑ i ∈ Finset.range s, u m i * y i :=
    fun m hm => (kron_block_conv s W U_max Y_max hs hW (u m) y (hu m hm) hy hnoov).2
  have hdot_lt : ∀ m < M, (∑ i ∈ Finset.range s, u m i * y i) < 2 ^ W := by
    intro m hm
    rw [← hblk_mid m hm]
    exact Nat.mod_lt _ (by positivity)
  have hmask_eq : slotMask = ∑ m ∈ Finset.range M, ((2 ^ W - 1) * 2 ^ midOff) * 2 ^ (m * step) := by
    dsimp only [slotMask]
    rw [Finset.sum_mul, Finset.sum_mul]
    refine Finset.sum_congr rfl fun m _ => ?_; ring
  have hmidW : midOff + W ≤ step := by
    dsimp only [midOff, step]
    have : (s - 1) + 1 ≤ 2 * s - 1 := by omega
    calc (s - 1) * W + W = ((s - 1) + 1) * W := by ring
      _ ≤ (2 * s - 1) * W := Nat.mul_le_mul_right W this
  have hmask_lt : ∀ m < M, (2 ^ W - 1) * 2 ^ midOff < 2 ^ step := by
    intro m _
    calc (2 ^ W - 1) * 2 ^ midOff < 2 ^ W * 2 ^ midOff :=
          Nat.mul_lt_mul_of_pos_right (Nat.sub_lt (by positivity) (by omega)) (by positivity)
      _ = 2 ^ (midOff + W) := by rw [pow_add, mul_comm]
      _ ≤ 2 ^ step := Nat.pow_le_pow_right (by omega) hmidW
  have hrhs_lt : ∀ m < M, (∑ i ∈ Finset.range s, u m i * y i) * 2 ^ midOff < 2 ^ step := by
    intro m hm
    calc (∑ i ∈ Finset.range s, u m i * y i) * 2 ^ midOff < 2 ^ W * 2 ^ midOff :=
          Nat.mul_lt_mul_of_pos_right (hdot_lt m hm) (by positivity)
      _ = 2 ^ (midOff + W) := by rw [pow_add, mul_comm]
      _ ≤ 2 ^ step := Nat.pow_le_pow_right (by omega) hmidW
  apply Nat.eq_of_testBit_eq
  intro k
  rw [Nat.testBit_and, hprod, hmask_eq,
      testBit_sum_pow2 M step hstep_pos blk hblk_lt k,
      testBit_sum_pow2 M step hstep_pos _ hmask_lt k,
      testBit_sum_pow2 M step hstep_pos _ hrhs_lt k]
  by_cases hm : k / step < M
  · simp only [hm, ↓reduceIte]
    set m := k / step
    set b := k % step
    -- Test bit `b` of `((2^W - 1) * 2^midOff)`
    have hmask_bit : ((2 ^ W - 1) * 2 ^ midOff).testBit b =
        (decide (midOff ≤ b) && decide (b - midOff < W)) := by
      rw [mul_comm, Nat.testBit_two_pow_mul]
      by_cases h1 : midOff ≤ b
      · simp only [h1, decide_true, Bool.true_and]
        rw [Nat.testBit_two_pow_sub_one]
      · simp only [h1, decide_false, Bool.false_and]
    have hrhs_bit : ((∑ i ∈ Finset.range s, u m i * y i) * 2 ^ midOff).testBit b =
        (decide (midOff ≤ b) && (∑ i ∈ Finset.range s, u m i * y i).testBit (b - midOff)) := by
      rw [mul_comm, Nat.testBit_two_pow_mul]
    rw [hmask_bit, hrhs_bit]
    by_cases h1 : midOff ≤ b
    · by_cases h2 : b - midOff < W
      · simp only [h1, h2, decide_true, Bool.true_and, Bool.and_true]
        rw [← hblk_mid m hm, Nat.testBit_mod_two_pow, Nat.testBit_div_two_pow,
            Nat.sub_add_cancel h1]
        simp [h2]
      · simp only [h1, h2, decide_true, decide_false, Bool.true_and, Bool.and_false]
        symm
        exact Nat.testBit_lt_two_pow (lt_of_lt_of_le (hdot_lt m hm)
          (Nat.pow_le_pow_right (by omega) (by omega)))
    · simp only [h1, decide_false, Bool.false_and, Bool.and_false]
  · simp [hm]

/-- **SWAR Simultaneous Lane-Wise Inequality Soundness:**
    In a single `Nat.sub` + `Nat.land` + `Nat.beq`, checking that every lane's guard bit `W - 1`
    survives `((H + A_m) - B_m)` proves `∀ m < M, B m ≤ A m` with zero inter-lane borrow/carry. -/
theorem swar_le_sound (M step midOff W : ℕ) (hW : 2 ≤ W) (hmidW : midOff + W ≤ step)
    (A B : ℕ → ℕ)
    (hA : ∀ m < M, A m < 2 ^ (W - 1)) (hB : ∀ m < M, B m < 2 ^ (W - 1))
    (hcheck :
      let H := 2 ^ (W - 1)
      let hiMask := ∑ m ∈ Finset.range M, (H * 2 ^ midOff) * 2 ^ (m * step)
      let X := ∑ m ∈ Finset.range M, ((H + A m) * 2 ^ midOff) * 2 ^ (m * step)
      let Y := ∑ m ∈ Finset.range M, (B m * 2 ^ midOff) * 2 ^ (m * step)
      ((X - Y) &&& hiMask) = hiMask) :
    ∀ m < M, B m ≤ A m := by
  intro m hm
  set H := 2 ^ (W - 1)
  have hstep_pos : 0 < step := by omega
  have h2H : 2 * H = 2 ^ W := by
    dsimp only [H]
    have : W = (W - 1) + 1 := by omega
    conv_rhs => rw [this, pow_succ]
    ring
  set C : ℕ → ℕ := fun r => H + A r - B r
  have hsub :
      (∑ r ∈ Finset.range M, ((H + A r) * 2 ^ midOff) * 2 ^ (r * step)) -
      (∑ r ∈ Finset.range M, (B r * 2 ^ midOff) * 2 ^ (r * step)) =
      ∑ r ∈ Finset.range M, (C r * 2 ^ midOff) * 2 ^ (r * step) := by
    apply Nat.sub_eq_of_eq_add
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun r hr => ?_
    rw [Finset.mem_range] at hr
    have hBr : B r ≤ H + A r := by have := hB r hr; omega
    dsimp only [C]
    have : (H + A r - B r) + B r = H + A r := Nat.sub_add_cancel hBr
    calc ((H + A r) * 2 ^ midOff) * 2 ^ (r * step)
        = (((H + A r - B r) + B r) * 2 ^ midOff) * 2 ^ (r * step) := by rw [this]
      _ = (H + A r - B r) * 2 ^ midOff * 2 ^ (r * step) +
          B r * 2 ^ midOff * 2 ^ (r * step) := by ring
  have hC_lt : ∀ r < M, C r < 2 ^ W := by
    intro r hr
    have hAr := hA r hr
    dsimp only [C]
    omega
  have hC_blk : ∀ r < M, C r * 2 ^ midOff < 2 ^ step := by
    intro r hr
    calc C r * 2 ^ midOff < 2 ^ W * 2 ^ midOff := Nat.mul_lt_mul_of_pos_right (hC_lt r hr) (by positivity)
      _ = 2 ^ (midOff + W) := by rw [pow_add, mul_comm]
      _ ≤ 2 ^ step := Nat.pow_le_pow_right (by omega) hmidW
  have hH_blk : ∀ r < M, H * 2 ^ midOff < 2 ^ step := by
    intro r _
    have hHpos : 0 < H := by positivity
    have hHlt : H < 2 ^ W := by omega
    calc H * 2 ^ midOff < 2 ^ W * 2 ^ midOff := Nat.mul_lt_mul_of_pos_right hHlt (by positivity)
      _ = 2 ^ (midOff + W) := by rw [pow_add, mul_comm]
      _ ≤ 2 ^ step := Nat.pow_le_pow_right (by omega) hmidW
  -- Test bit `k = m * step + midOff + (W - 1)` on both sides of `hcheck`
  dsimp only at hcheck
  rw [hsub] at hcheck
  set k := m * step + (midOff + (W - 1))
  have hk_lt_step : midOff + (W - 1) < step := by omega
  have hq : k / step = m := by
    dsimp only [k]
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hstep_pos, Nat.div_eq_of_lt hk_lt_step, zero_add]
  have hr : k % step = midOff + (W - 1) := by
    dsimp only [k]
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hk_lt_step]
  have hbit := congrArg (fun n => n.testBit k) hcheck
  rw [Nat.testBit_and,
      testBit_sum_pow2 M step hstep_pos (fun r => C r * 2 ^ midOff) hC_blk k,
      testBit_sum_pow2 M step hstep_pos (fun _ => H * 2 ^ midOff) hH_blk k,
      hq, hr] at hbit
  simp only [hm, ↓reduceIte] at hbit
  have hH_bit : (H * 2 ^ midOff).testBit (midOff + (W - 1)) = true := by
    rw [mul_comm, Nat.testBit_two_pow_mul]
    simp [H]
  have hC_bit : (C m * 2 ^ midOff).testBit (midOff + (W - 1)) = (C m).testBit (W - 1) := by
    rw [mul_comm, Nat.testBit_two_pow_mul]
    simp
  rw [hH_bit, hC_bit, Bool.and_true] at hbit
  -- `(C m).testBit (W - 1) = true` with `C m < 2^W` implies `H ≤ C m`
  have hH_le_C : H ≤ C m := by
    by_contra hlt
    push Not at hlt
    have hf := Nat.testBit_lt_two_pow hlt
    rw [hbit] at hf
    exact Bool.noConfusion hf
  dsimp only [C] at hH_le_C
  have hBm := hB m hm
  omega

-- ----------------------------------------------------------------------------
-- 6.4 Zero-Mathlib `CertKernel` Tree-SWAR Soundness Proof (`VRQTree` / `CWTree`)
-- ----------------------------------------------------------------------------

private lemma nat_beq_true (a b : ℕ) : Nat.beq a b = true ↔ a = b := by
  simp [Nat.beq_eq]
private lemma nat_ble_true (a b : ℕ) : Nat.ble a b = true ↔ a ≤ b := by
  simp [Nat.ble_eq]
private lemma nat_shl_eq_mul (a b : ℕ) : Nat.shiftLeft a b = a * 2 ^ b := Nat.shiftLeft_eq a b
private lemma nat_shr_eq_div (a b : ℕ) : Nat.shiftRight a b = a / 2 ^ b := Nat.shiftRight_eq_div_pow a b

/-- Unpack a bit-packed `Nat` into `Fin s → ℤ`. -/
def unpackVecZ (s b_bits C_off word : ℕ) : Fin s → ℤ :=
  fun i => unpackCoord b_bits C_off word i.val

lemma unpackShift_lt (b_bits word i : ℕ) : unpackShift b_bits word i < 2 ^ b_bits := by
  unfold unpackShift
  change ((word >>> (i * b_bits)) &&& ((1 <<< b_bits) - 1)) < 2 ^ b_bits
  rw [Nat.shiftLeft_eq, one_mul, Nat.and_two_pow_sub_one_eq_mod]
  exact Nat.mod_lt _ (by positivity)

lemma packVecLoop_eq_sum (W : ℕ) (f : ℕ → ℕ) (n : ℕ) :
    packVecLoop W f n = ∑ i ∈ Finset.range n, f i * 2 ^ (i * W) := by
  induction n with
  | zero => simp [packVecLoop]
  | succ n ih =>
    simp only [packVecLoop, Nat.add_eq, Nat.mul_eq, nat_shl_eq_mul, Finset.sum_range_succ, ih]

lemma packYMatGo_eq_sum (s W_y step_y : ℕ) (Y_sh : List ℕ) (n : ℕ) :
    packYMatGo s W_y step_y Y_sh n =
    ∑ i ∈ Finset.range n,
      (∑ j ∈ Finset.range s, Y_sh.getD (i * s + j) 0 * 2 ^ (j * W_y)) * 2 ^ (i * step_y) := by
  induction n with
  | zero => simp [packYMatGo]
  | succ n ih =>
    simp only [packYMatGo, Nat.add_eq, Nat.mul_eq, nat_shl_eq_mul, Finset.sum_range_succ, ih,
               packVecLoop_eq_sum]

lemma packYMat_eq_sum (s W_y : ℕ) (Y_sh : List ℕ) :
    packYMat s W_y Y_sh =
    ∑ i ∈ Finset.range s,
      (∑ j ∈ Finset.range s, Y_sh.getD (i * s + j) 0 * 2 ^ (j * W_y)) *
        2 ^ (i * ((2 * s - 1) * W_y)) :=
  packYMatGo_eq_sum s W_y ((2 * s - 1) * W_y) Y_sh s

private lemma foldl_max_ge (xs : List ℕ) (init : ℕ) :
    init ≤ xs.foldl max init ∧ ∀ x ∈ xs, x ≤ xs.foldl max init := by
  induction xs generalizing init with
  | nil => simp
  | cons hd rest ih =>
    simp only [List.foldl_cons, List.mem_cons]
    have ⟨h1, h2⟩ := ih (max init hd)
    refine ⟨le_trans (le_max_left init hd) h1, ?_⟩
    rintro x (rfl | hx)
    · exact le_trans (le_max_right init x) h1
    · exact h2 x hx

private lemma list_getD_append_left {α : Type*} (l1 l2 : List α) (d : α) (m : ℕ)
    (hm : m < l1.length) : (l1 ++ l2).getD m d = l1.getD m d := by
  simp [List.getD, List.getElem?_append_left hm]

private lemma list_getD_append_right {α : Type*} (l1 l2 : List α) (d : α) (m : ℕ)
    (hm : l1.length ≤ m) : (l1 ++ l2).getD m d = l2.getD (m - l1.length) d := by
  simp [List.getD, List.getElem?_append_right hm]

lemma vrq_toList_length (t : VRQTree) : t.toList.length = t.size := by
  induction t with
  | L w q => simp [VRQTree.toList, VRQTree.size]
  | N n l r ihl ihr => simp [VRQTree.toList, VRQTree.size, ihl, ihr]

lemma vrq_toList_ne_nil (t : VRQTree) : t.toList ≠ [] := by
  induction t with
  | L w q => simp [VRQTree.toList]
  | N n l r ihl _ => simp [VRQTree.toList, ihl]

lemma vrq_get?_eq_getD (t : VRQTree) (hws : t.wellSized = true) (m : ℕ) (hm : m < t.size) :
    t.get? m = some (t.toList.getD m (0, 0)) := by
  induction t generalizing m with
  | L w q =>
    simp only [VRQTree.size] at hm
    have hm0 : m = 0 := by omega
    subst hm0
    simp [VRQTree.get?, VRQTree.toList]
  | N n l r ihl ihr =>
    simp only [VRQTree.wellSized, Bool.and_eq_true, beq_iff_eq] at hws
    obtain ⟨⟨hn, hlws⟩, hrws⟩ := hws
    simp only [VRQTree.size] at hm
    simp only [VRQTree.get?, VRQTree.toList]
    by_cases hlt : m < n
    · have hml : m < l.size := by omega
      simp only [hlt, ↓reduceIte]
      rw [ihl hlws m hml, list_getD_append_left _ _ _ _ (by rw [vrq_toList_length]; exact hml)]
    · have hge : l.size ≤ m := by omega
      have hmr : m - n < r.size := by omega
      simp only [hlt, ↓reduceIte]
      rw [ihr hrws (m - n) hmr, list_getD_append_right _ _ _ _ (by rw [vrq_toList_length]; exact hge),
          vrq_toList_length, hn]

lemma packUFromTree_eq_sum (s b_u W : ℕ) (t : VRQTree) (hws : t.wellSized = true) :
    packUFromTree s b_u W t =
    ∑ m ∈ Finset.range t.size,
      packVecLoop W (fun i => unpackShift b_u (t.toList.getD m (0, 0)).1 i) s *
        2 ^ (m * ((2 * s - 1) * W)) := by
  induction t with
  | L w q => simp [packUFromTree, VRQTree.size, VRQTree.toList]
  | N n l r ihl ihr =>
    simp only [VRQTree.wellSized, Bool.and_eq_true, beq_iff_eq] at hws
    obtain ⟨⟨hn, hlws⟩, hrws⟩ := hws
    simp only [packUFromTree, VRQTree.size, VRQTree.toList, Nat.add_eq, Nat.mul_eq, Nat.sub_eq,
               nat_shl_eq_mul]
    rw [ihl hlws, ihr hrws, Finset.sum_range_add, Finset.sum_mul]
    congr 1
    · refine Finset.sum_congr rfl fun m hm => ?_
      rw [Finset.mem_range] at hm
      rw [list_getD_append_left _ _ _ _ (by rw [vrq_toList_length]; exact hm)]
    · refine Finset.sum_congr rfl fun m _ => ?_
      rw [list_getD_append_right _ _ _ _ (by rw [vrq_toList_length]; omega),
          vrq_toList_length, Nat.add_sub_cancel_left, hn, mul_assoc, ← pow_add]
      congr 2; ring

lemma packUBaseFromTree_eq_sum (s b_u W C_y_global : ℕ) (t : VRQTree) (hws : t.wellSized = true) :
    packUBaseFromTree s b_u W C_y_global t =
    ∑ m ∈ Finset.range t.size,
      ((t.toList.getD m (0, 0)).2 +
        C_y_global * sumRangeNat s (fun i => unpackShift b_u (t.toList.getD m (0, 0)).1 i)) *
        2 ^ (m * ((2 * s - 1) * W)) := by
  induction t with
  | L w q => simp [packUBaseFromTree, VRQTree.size, VRQTree.toList]
  | N n l r ihl ihr =>
    simp only [VRQTree.wellSized, Bool.and_eq_true, beq_iff_eq] at hws
    obtain ⟨⟨hn, hlws⟩, hrws⟩ := hws
    simp only [packUBaseFromTree, VRQTree.size, VRQTree.toList, Nat.add_eq, Nat.mul_eq, Nat.sub_eq,
               nat_shl_eq_mul]
    rw [ihl hlws, ihr hrws, Finset.sum_range_add, Finset.sum_mul]
    congr 1
    · refine Finset.sum_congr rfl fun m hm => ?_
      rw [Finset.mem_range] at hm
      rw [list_getD_append_left _ _ _ _ (by rw [vrq_toList_length]; exact hm)]
    · refine Finset.sum_congr rfl fun m _ => ?_
      rw [list_getD_append_right _ _ _ _ (by rw [vrq_toList_length]; omega),
          vrq_toList_length, Nat.add_sub_cancel_left, hn, mul_assoc, ← pow_add]
      congr 2; ring

lemma packLBaseFromTree_eq_sum (s b_u W Q_max C_y_global : ℕ) (t : VRQTree)
    (hws : t.wellSized = true) :
    packLBaseFromTree s b_u W Q_max C_y_global t =
    ∑ m ∈ Finset.range t.size,
      ((Q_max - (t.toList.getD m (0, 0)).2) +
        C_y_global * sumRangeNat s (fun i => unpackShift b_u (t.toList.getD m (0, 0)).1 i)) *
        2 ^ (m * ((2 * s - 1) * W)) := by
  induction t with
  | L w q => simp [packLBaseFromTree, VRQTree.size, VRQTree.toList]
  | N n l r ihl ihr =>
    simp only [VRQTree.wellSized, Bool.and_eq_true, beq_iff_eq] at hws
    obtain ⟨⟨hn, hlws⟩, hrws⟩ := hws
    simp only [packLBaseFromTree, VRQTree.size, VRQTree.toList, Nat.add_eq, Nat.mul_eq, Nat.sub_eq,
               nat_shl_eq_mul]
    rw [ihl hlws, ihr hrws, Finset.sum_range_add, Finset.sum_mul]
    congr 1
    · refine Finset.sum_congr rfl fun m hm => ?_
      rw [Finset.mem_range] at hm
      rw [list_getD_append_left _ _ _ _ (by rw [vrq_toList_length]; exact hm)]
    · refine Finset.sum_congr rfl fun m _ => ?_
      rw [list_getD_append_right _ _ _ _ (by rw [vrq_toList_length]; omega),
          vrq_toList_length, Nat.add_sub_cancel_left, hn, mul_assoc, ← pow_add]
      congr 2; ring

lemma checkQTree_mem (s D_t b_u C_u C_Y W_y Q_max U_base_max L_base_max C_y_global : ℕ)
    (Y_pack : ℕ) (rowSumsY : List ℕ) (sumAllY : ℕ) (t : VRQTree)
    (h : checkQTree s D_t b_u C_u C_Y W_y Q_max U_base_max L_base_max C_y_global
      Y_pack rowSumsY sumAllY t = true)
    (m : ℕ) (hm : m < t.size) :
    checkQLeaf s D_t b_u C_u C_Y W_y Q_max U_base_max L_base_max C_y_global
      Y_pack rowSumsY sumAllY (t.toList.getD m (0, 0)).1 (t.toList.getD m (0, 0)).2 = true := by
  induction t generalizing m with
  | L w q =>
    simp only [VRQTree.size] at hm
    have hm0 : m = 0 := by omega
    subst hm0
    simpa [checkQTree, checkQTreeDeficit, checkQLeaf, VRQTree.toList] using h
  | N n l r ihl ihr =>
    simp only [checkQTree, checkQTreeDeficit, nat_beq_true, Nat.add_eq, Nat.add_eq_zero_iff] at h
    have hl' : checkQTree s D_t b_u C_u C_Y W_y Q_max U_base_max L_base_max C_y_global
        Y_pack rowSumsY sumAllY l = true := by simp [checkQTree, h.1]
    have hr' : checkQTree s D_t b_u C_u C_Y W_y Q_max U_base_max L_base_max C_y_global
        Y_pack rowSumsY sumAllY r = true := by simp [checkQTree, h.2]
    simp only [VRQTree.size] at hm
    simp only [VRQTree.toList]
    by_cases hlt : m < l.size
    · rw [list_getD_append_left _ _ _ _ (by rw [vrq_toList_length]; exact hlt)]
      exact ihl hl' m hlt
    · rw [list_getD_append_right _ _ _ _ (by rw [vrq_toList_length]; omega), vrq_toList_length]
      exact ihr hr' (m - l.size) (by omega)

lemma checkCWTreeMeta_mem (s D_t b_u C_u b_v C_v C_Y C_w_global W_y W
    Q_max U_base_max L_base_max C_y_global : ℕ)
    (Y_pack : ℕ) (rowSumsY t_off : List ℕ) (vrq : VRQTree) (m_off : ℕ)
    (checkAnti strictGap : Bool)
    (cws : CWTree)
    (h : checkCWTreeMeta s D_t b_u C_u b_v C_v C_Y C_w_global W_y W
      Q_max U_base_max L_base_max C_y_global Y_pack rowSumsY t_off vrq m_off checkAnti strictGap cws = true) :
    ∀ cw ∈ cws.toList,
      checkCosetMeta s D_t b_u C_u b_v C_v C_Y C_w_global W_y W
        Q_max U_base_max L_base_max C_y_global Y_pack rowSumsY t_off vrq m_off checkAnti strictGap cw = true := by
  induction cws with
  | L cw0 =>
    intro cw hcw
    simp only [CWTree.toList, List.mem_singleton] at hcw
    subst hcw; exact h
  | N l r ihl ihr =>
    simp only [checkCWTreeMeta, Bool.and_eq_true] at h
    intro cw hcw
    simp only [CWTree.toList, List.mem_append] at hcw
    rcases hcw with hl | hr
    · exact ihl h.1 cw hl
    · exact ihr h.2 cw hr

private lemma nat_land_eq_mask_split (a b mask : ℕ)
    (h : ((a &&& b) &&& mask) = mask) :
    (a &&& mask) = mask ∧ (b &&& mask) = mask := by
  constructor <;> (
    apply Nat.eq_of_testBit_eq; intro k
    have hk := congrArg (fun n => n.testBit k) h
    simp only [Nat.testBit_and] at hk ⊢
    cases hm : mask.testBit k <;> cases ha : a.testBit k <;> cases hb : b.testBit k <;>
      simp [hm, ha, hb] at hk ⊢)

lemma checkCWTreeSWARMask_mem (s D_t C_u b_v C_Y C_w_global W_y W Q_max C_y_global : ℕ)
    (Y_pack U_pack U_base_pack L_base_pack slotOnes slotMask hiBitMask : ℕ)
    (rowSumsY t_off : List ℕ) (m_off M_blk : ℕ) (checkAnti : Bool) (cws : CWTree)
    (h : (checkCWTreeSWARMask s D_t C_u b_v C_Y C_w_global W_y W Q_max C_y_global
      Y_pack U_pack U_base_pack L_base_pack slotOnes slotMask hiBitMask
      rowSumsY t_off m_off M_blk checkAnti cws &&& hiBitMask) = hiBitMask) :
    ∀ cw ∈ cws.toList,
      (checkCosetSWARMask s D_t C_u b_v C_Y C_w_global W_y W Q_max C_y_global
        Y_pack U_pack U_base_pack L_base_pack slotOnes slotMask hiBitMask
        rowSumsY t_off m_off M_blk checkAnti cw &&& hiBitMask) = hiBitMask := by
  induction cws with
  | L cw0 =>
    intro cw hcw
    simp only [CWTree.toList, List.mem_singleton] at hcw
    subst hcw; exact h
  | N l r ihl ihr =>
    simp only [checkCWTreeSWARMask] at h
    have ⟨hl, hr⟩ := nat_land_eq_mask_split _ _ hiBitMask h
    intro cw hcw
    simp only [CWTree.toList, List.mem_append] at hcw
    rcases hcw with hmem | hmem
    · exact ihl hl cw hmem
    · exact ihr hr cw hmem

/-- Exact Kronecker mat-vec lane extraction for `Y_pack * packVecRev s W_y x_shift` in pure `ℕ`. -/
private lemma kronY_lane_eq (s W_y Y_entry_max X_max : ℕ) (hs : 1 ≤ s) (hWy : 1 ≤ W_y)
    (Y_sh : List ℕ) (x_shift : ℕ → ℕ)
    (hYle : ∀ i < s, ∀ j < s, Y_sh.getD (i * s + j) 0 ≤ Y_entry_max)
    (hxle : ∀ j < s, x_shift j ≤ X_max)
    (hnoov : s * Y_entry_max * X_max < 2 ^ W_y)
    (i : ℕ) (hi : i < s) :
    Nat.land (Nat.shiftRight
      (Nat.mul (packYMat s W_y Y_sh) (packVecRev s W_y x_shift))
      (Nat.add (Nat.mul i (Nat.mul (Nat.sub (Nat.mul 2 s) 1) W_y)) (Nat.mul (Nat.sub s 1) W_y)))
      (Nat.sub (Nat.shiftLeft 1 W_y) 1) =
    ∑ j ∈ Finset.range s, Y_sh.getD (i * s + j) 0 * x_shift j := by
  set step_y := (2 * s - 1) * W_y
  set mid_y := (s - 1) * W_y
  set xRev := packVecRev s W_y x_shift
  have hxRev_eq : xRev = ∑ j ∈ Finset.range s, x_shift (s - 1 - j) * 2 ^ (j * W_y) := by
    simp [xRev, packVecRev, packVecLoop_eq_sum]
  have hstep_pos : 0 < step_y := Nat.mul_pos (by omega) hWy
  set blk : ℕ → ℕ := fun r =>
    (∑ j ∈ Finset.range s, Y_sh.getD (r * s + j) 0 * 2 ^ (j * W_y)) * xRev
  have hP : packYMat s W_y Y_sh * xRev = ∑ r ∈ Finset.range s, blk r * 2 ^ (r * step_y) := by
    rw [packYMat_eq_sum, Finset.sum_mul]
    refine Finset.sum_congr rfl fun r _ => ?_; dsimp only [blk]; ring
  have hblk_lt : ∀ r < s, blk r < 2 ^ step_y := by
    intro r hr; dsimp only [blk]; rw [hxRev_eq]
    exact (kron_block_conv s W_y Y_entry_max X_max hs hWy
      (fun j => Y_sh.getD (r * s + j) 0) x_shift (hYle r hr) hxle hnoov).1
  have hblk_mid : ∀ r < s, (blk r / 2 ^ mid_y) % 2 ^ W_y =
      ∑ j ∈ Finset.range s, Y_sh.getD (r * s + j) 0 * x_shift j := by
    intro r hr; dsimp only [blk]; rw [hxRev_eq]
    exact (kron_block_conv s W_y Y_entry_max X_max hs hWy
      (fun j => Y_sh.getD (r * s + j) 0) x_shift (hYle r hr) hxle hnoov).2
  change ((packYMat s W_y Y_sh * xRev) >>> (i * step_y + mid_y)) &&& ((1 <<< W_y) - 1) = _
  rw [Nat.shiftRight_eq_div_pow, Nat.shiftLeft_eq, one_mul, Nat.and_two_pow_sub_one_eq_mod,
      pow_add, ← Nat.div_div_eq_div_mul, hP]
  have hmidW : mid_y + W_y ≤ step_y := by
    dsimp only [mid_y, step_y]
    calc (s - 1) * W_y + W_y = ((s - 1) + 1) * W_y := by ring
      _ ≤ (2 * s - 1) * W_y := Nat.mul_le_mul_right W_y (by omega)
  have hmod_drop : ∀ N : ℕ, (N / 2 ^ mid_y) % 2 ^ W_y = ((N % 2 ^ step_y) / 2 ^ mid_y) % 2 ^ W_y := by
    intro N; apply Nat.eq_of_testBit_eq; intro b
    rw [Nat.testBit_mod_two_pow, Nat.testBit_mod_two_pow]
    by_cases hb : b < W_y
    · simp only [hb, decide_true, Bool.true_and]
      rw [Nat.testBit_div_two_pow, Nat.testBit_div_two_pow, Nat.testBit_mod_two_pow]
      have : b + mid_y < step_y := by omega
      simp [this]
    · simp [hb]
  rw [hmod_drop, div_mod_sum_pow2 s step_y hstep_pos blk hblk_lt i hi, hblk_mid i hi]

set_option maxHeartbeats 400000 in
/-- Pure-`Nat` quadratic form soundness for `checkQLeaf`: proves `(q : ℤ) = D_t * uᵀ Y_Z u`
    together with `q ≤ Q_max`, `uB ≤ U_base_max`, `lB ≤ L_base_max`. -/
private lemma checkQLeaf_sound
    (s D_t b_u C_u C_Y Y_entry_max W_y Q_max U_base_max L_base_max C_y_global : ℕ)
    (hs : 1 ≤ s) (hWy : 1 ≤ W_y)
    (Y_Z : List ℤ) (Y_sh rowSumsY : List ℕ) (sumAllY : ℕ)
    (hYsymZ : ∀ i < s, ∀ j < s, Y_Z.getD (i * s + j) 0 = Y_Z.getD (j * s + i) 0)
    (hYsh : ∀ i < s, ∀ j < s, (Y_sh.getD (i * s + j) 0 : ℤ) = Y_Z.getD (i * s + j) 0 + (C_Y : ℤ) ∧
      Y_sh.getD (i * s + j) 0 ≤ Y_entry_max)
    (hrowSums : ∀ i < s, rowSumsY.getD i 0 = ∑ j ∈ Finset.range s, Y_sh.getD (i * s + j) 0)
    (hsumAllY : sumAllY = ∑ i ∈ Finset.range s, rowSumsY.getD i 0)
    (hnoov : s * Y_entry_max * (2 ^ b_u) < 2 ^ W_y)
    (w q : ℕ)
    (hleaf : checkQLeaf s D_t b_u C_u C_Y W_y Q_max U_base_max L_base_max C_y_global
      (packYMat s W_y Y_sh) rowSumsY sumAllY w q = true) :
    ((q : ℤ) = (D_t : ℤ) * ∑ i ∈ Finset.range s, ∑ j ∈ Finset.range s,
        unpackCoord b_u C_u w i * Y_Z.getD (i * s + j) 0 * unpackCoord b_u C_u w j) ∧
    q ≤ Q_max ∧
    q + C_y_global * sumRangeNat s (fun i => unpackShift b_u w i) ≤ U_base_max ∧
    (Q_max - q) + C_y_global * sumRangeNat s (fun i => unpackShift b_u w i) ≤ L_base_max := by
  dsimp only [checkQLeaf, checkQLeafDeficit] at hleaf
  simp only [nat_beq_true, Nat.add_eq, Nat.sub_eq, Nat.mul_eq, Nat.add_eq_zero_iff,
             Nat.sub_eq_zero_iff_le] at hleaf
  obtain ⟨⟨h1, h2⟩, ⟨hqle, ⟨huBle, hlBle⟩⟩⟩ := hleaf
  have heqQ := le_antisymm h1 h2
  refine ⟨?_, hqle, huBle, hlBle⟩
  set xsh : ℕ → ℕ := fun i => unpackShift b_u w i
  set uZ : ℕ → ℤ := fun i => unpackCoord b_u C_u w i
  have hxle : ∀ j < s, xsh j ≤ 2 ^ b_u := fun j _ => (unpackShift_lt b_u w j).le
  have hlane : ∀ i < s,
      Nat.land (Nat.shiftRight
        (Nat.mul (packYMat s W_y Y_sh) (packVecRev s W_y xsh))
        (Nat.add (Nat.mul i (Nat.mul (Nat.sub (Nat.mul 2 s) 1) W_y)) (Nat.mul (Nat.sub s 1) W_y)))
        (Nat.sub (Nat.shiftLeft 1 W_y) 1) =
      ∑ j ∈ Finset.range s, Y_sh.getD (i * s + j) 0 * xsh j :=
    kronY_lane_eq s W_y Y_entry_max (2 ^ b_u) hs hWy Y_sh xsh
      (fun i hi j hj => (hYsh i hi j hj).2) hxle hnoov
  have hdotY : sumRangeNat s (fun i =>
      Nat.mul (xsh i) (Nat.land (Nat.shiftRight
        (Nat.mul (packYMat s W_y Y_sh) (packVecRev s W_y xsh))
        (Nat.add (Nat.mul i (Nat.mul (Nat.sub (Nat.mul 2 s) 1) W_y)) (Nat.mul (Nat.sub s 1) W_y)))
        (Nat.sub (Nat.shiftLeft 1 W_y) 1))) =
      ∑ i ∈ Finset.range s, ∑ j ∈ Finset.range s, xsh i * (Y_sh.getD (i * s + j) 0 * xsh j) := by
    rw [sumRangeNat_eq_finset]
    refine Finset.sum_congr rfl fun i hi => ?_
    rw [Finset.mem_range] at hi
    change xsh i * _ = _
    rw [hlane i hi, Finset.mul_sum]
  have hdotR : sumRangeNat s (fun i => Nat.mul (xsh i) (rowSumsY.getD i 0)) =
      ∑ i ∈ Finset.range s, ∑ j ∈ Finset.range s, xsh i * Y_sh.getD (i * s + j) 0 := by
    rw [sumRangeNat_eq_finset]
    refine Finset.sum_congr rfl fun i hi => ?_
    rw [Finset.mem_range] at hi
    change xsh i * rowSumsY.getD i 0 = _
    rw [hrowSums i hi, Finset.mul_sum]
  have hsumAll_eq : sumAllY = ∑ i ∈ Finset.range s, ∑ j ∈ Finset.range s, Y_sh.getD (i * s + j) 0 := by
    rw [hsumAllY]
    refine Finset.sum_congr rfl fun i hi => hrowSums i (Finset.mem_range.mp hi)
  have hsumU_eq : sumRangeNat s xsh = ∑ i ∈ Finset.range s, xsh i := sumRangeNat_eq_finset s xsh
  -- Lift `D_t * neg + q = D_t * pos` to `ℤ` and match `D_t * ∑_i ∑_j u_i Y_ij u_j`
  have heqZ := congrArg (Nat.cast : ℕ → ℤ) heqQ
  change ((D_t * ((2 * C_u * sumRangeNat s (fun i => Nat.mul (xsh i) (rowSumsY.getD i 0)) +
    C_Y * (sumRangeNat s xsh * sumRangeNat s xsh)) + s * s * C_Y * (C_u * C_u)) + q : ℕ) : ℤ) =
    ((D_t * ((sumRangeNat s (fun i => Nat.mul (xsh i) (Nat.land (Nat.shiftRight
      (Nat.mul (packYMat s W_y Y_sh) (packVecRev s W_y xsh))
      (Nat.add (Nat.mul i (Nat.mul (Nat.sub (Nat.mul 2 s) 1) W_y)) (Nat.mul (Nat.sub s 1) W_y)))
      (Nat.sub (Nat.shiftLeft 1 W_y) 1))) + C_u * C_u * sumAllY) +
    2 * s * C_u * C_Y * sumRangeNat s xsh) : ℕ) : ℤ) at heqZ
  rw [hdotY, hdotR, hsumAll_eq, hsumU_eq] at heqZ
  push_cast at heqZ
  -- Expand `∑_i ∑_j (xsh i - C_u) * (Y_sh[i,j] - C_Y) * (xsh j - C_u)`
  have hYsym_sh : ∀ i < s, ∀ j < s,
      (Y_sh.getD (j * s + i) 0 : ℤ) = (Y_sh.getD (i * s + j) 0 : ℤ) := by
    intro i hi j hj
    rw [(hYsh j hj i hi).1, (hYsh i hi j hj).1, hYsymZ j hj i hi]
  have hquad_exp :
      (∑ i ∈ Finset.range s, ∑ j ∈ Finset.range s,
        uZ i * Y_Z.getD (i * s + j) 0 * uZ j) +
      (2 * (C_u : ℤ) * (∑ i ∈ Finset.range s, ∑ j ∈ Finset.range s, (xsh i : ℤ) * (Y_sh.getD (i * s + j) 0 : ℤ)) +
        (C_Y : ℤ) * ((∑ i ∈ Finset.range s, (xsh i : ℤ)) * (∑ i ∈ Finset.range s, (xsh i : ℤ))) +
        (s : ℤ) * (s : ℤ) * (C_Y : ℤ) * ((C_u : ℤ) * (C_u : ℤ))) =
      (∑ i ∈ Finset.range s, ∑ j ∈ Finset.range s,
        (xsh i : ℤ) * ((Y_sh.getD (i * s + j) 0 : ℤ) * (xsh j : ℤ))) +
      ((C_u : ℤ) * (C_u : ℤ) * (∑ i ∈ Finset.range s, ∑ j ∈ Finset.range s, (Y_sh.getD (i * s + j) 0 : ℤ))) +
      (2 * (s : ℤ) * (C_u : ℤ) * (C_Y : ℤ) * (∑ i ∈ Finset.range s, (xsh i : ℤ))) := by
    have hcross_sym :
        (∑ i ∈ Finset.range s, ∑ j ∈ Finset.range s, (Y_sh.getD (i * s + j) 0 : ℤ) * (xsh j : ℤ)) =
        (∑ i ∈ Finset.range s, ∑ j ∈ Finset.range s, (xsh i : ℤ) * (Y_sh.getD (i * s + j) 0 : ℤ)) := by
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun i hi => Finset.sum_congr rfl fun j hj => ?_
      rw [hYsym_sh i (Finset.mem_range.mp hi) j (Finset.mem_range.mp hj)]; ring
    have hsumU_sq :
        (∑ i ∈ Finset.range s, (xsh i : ℤ)) * (∑ i ∈ Finset.range s, (xsh i : ℤ)) =
        ∑ i ∈ Finset.range s, ∑ j ∈ Finset.range s, (xsh i : ℤ) * (xsh j : ℤ) := by
      rw [Finset.sum_mul_sum]
    have hs_sumU :
        (s : ℤ) * (∑ i ∈ Finset.range s, (xsh i : ℤ)) =
        ∑ i ∈ Finset.range s, ∑ _j ∈ Finset.range s, (xsh i : ℤ) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
    have hs_sumU2 :
        (s : ℤ) * (∑ i ∈ Finset.range s, (xsh i : ℤ)) =
        ∑ _i ∈ Finset.range s, ∑ j ∈ Finset.range s, (xsh j : ℤ) := by
      rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
    have hs_sq :
        (s : ℤ) * (s : ℤ) * (C_Y : ℤ) * ((C_u : ℤ) * (C_u : ℤ)) =
        ∑ _i ∈ Finset.range s, ∑ _j ∈ Finset.range s, (C_Y : ℤ) * ((C_u : ℤ) * (C_u : ℤ)) := by
      simp [Finset.sum_const, Finset.card_range]; ring
    have hsplit_main :
        ∑ i ∈ Finset.range s, ∑ j ∈ Finset.range s, uZ i * Y_Z.getD (i * s + j) 0 * uZ j =
        ∑ i ∈ Finset.range s, ∑ j ∈ Finset.range s,
          ((xsh i : ℤ) - (C_u : ℤ)) * ((Y_sh.getD (i * s + j) 0 : ℤ) - (C_Y : ℤ)) *
            ((xsh j : ℤ) - (C_u : ℤ)) := by
      refine Finset.sum_congr rfl fun i hi => Finset.sum_congr rfl fun j hj => ?_
      have h1 := (hYsh i (Finset.mem_range.mp hi) j (Finset.mem_range.mp hj)).1
      dsimp only [uZ, unpackCoord, xsh]
      have hYeq : Y_Z.getD (i * s + j) 0 = (Y_sh.getD (i * s + j) 0 : ℤ) - (C_Y : ℤ) := by linarith
      rw [hYeq]
    rw [hsplit_main, hsumU_sq, hs_sq]
    have h2R : 2 * (C_u : ℤ) * (∑ i ∈ Finset.range s, ∑ j ∈ Finset.range s,
        (xsh i : ℤ) * (Y_sh.getD (i * s + j) 0 : ℤ)) =
        (C_u : ℤ) * (∑ i ∈ Finset.range s, ∑ j ∈ Finset.range s,
          (xsh i : ℤ) * (Y_sh.getD (i * s + j) 0 : ℤ)) +
        (C_u : ℤ) * (∑ i ∈ Finset.range s, ∑ j ∈ Finset.range s,
          (Y_sh.getD (i * s + j) 0 : ℤ) * (xsh j : ℤ)) := by
      rw [hcross_sym]; ring
    have h2s : 2 * (s : ℤ) * (C_u : ℤ) * (C_Y : ℤ) * (∑ i ∈ Finset.range s, (xsh i : ℤ)) =
        (C_u : ℤ) * (C_Y : ℤ) * (∑ i ∈ Finset.range s, ∑ _j ∈ Finset.range s, (xsh i : ℤ)) +
        (C_u : ℤ) * (C_Y : ℤ) * (∑ _i ∈ Finset.range s, ∑ j ∈ Finset.range s, (xsh j : ℤ)) := by
      rw [← hs_sumU, ← hs_sumU2]; ring
    rw [h2R, h2s]
    simp only [Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_; ring
  nlinarith

private def antiPosAtTree (m_off M_blk : ℕ) (checkAnti : Bool)
    (anti_opt : Option (ℕ × Bool)) (m : ℕ) : Bool :=
  match checkAnti, anti_opt with
  | true, some (ma, true) => decide (m_off ≤ ma) && decide (ma < m_off + M_blk) && (ma - m_off == m)
  | _, _ => false

private def antiNegAtTree (m_off M_blk : ℕ) (checkAnti : Bool)
    (anti_opt : Option (ℕ × Bool)) (m : ℕ) : Bool :=
  match checkAnti, anti_opt with
  | true, some (ma, false) => decide (m_off ≤ ma) && decide (ma < m_off + M_blk) && (ma - m_off == m)
  | _, _ => false

set_option maxHeartbeats 800000 in
/-- **Master Zero-Mathlib Tree-SWAR Voronoi Soundness Theorem:**
    Composes `CertKernel.checkSlotHeader`, `CertKernel.checkCWTreeMeta`, and
    `CertKernel.checkCWTreeSWARMask` (verified in parallel zero-Mathlib shards via `rfl`)
    to prove exact coset parity, exact `wᵀ Y w = d`, `g > 0`, Voronoi minimality, AND
    strict non-antipodal gap over `ℝ` for every coset in `cws.toList` and every `±u_m`
    in VR block `vrq.toList` (starting at global VR index `m_off`). -/
theorem checkCWTreeSWAR_sound
    (s D_Y D_t b_u C_u b_v C_v C_Y Y_entry_max C_w_global W_y W
      Q_max U_base_max L_base_max C_y_global : ℕ)
    (Y_Z t_Z : List ℤ) (Y_sh rowSumsY t_off : List ℕ) (sumAllY : ℕ)
    (Y_pack U_pack U_base_pack L_base_pack slotOnes slotMask hiBitMask : ℕ)
    (vrq : VRQTree) (m_off : ℕ) (checkAnti strictGap : Bool) (cws : CWTree)
    (hYsym : (flatMatQ s D_Y Y_Z).IsSymm)
    (hUpack : U_pack = packUFromTree s b_u W vrq)
    (hUBpack : U_base_pack = Nat.shiftLeft (packUBaseFromTree s b_u W C_y_global vrq)
      (Nat.mul (Nat.sub s 1) W))
    (hLBpack : L_base_pack = Nat.shiftLeft (packLBaseFromTree s b_u W Q_max C_y_global vrq)
      (Nat.mul (Nat.sub s 1) W))
    (hOnes : slotOnes = Nat.shiftLeft (repOnes (Nat.mul (Nat.sub (Nat.mul 2 s) 1) W) vrq.size)
      (Nat.mul (Nat.sub s 1) W))
    (hMask : slotMask = Nat.mul slotOnes (Nat.sub (Nat.shiftLeft 1 W) 1))
    (hHiMask : hiBitMask = Nat.shiftLeft slotOnes (Nat.sub W 1))
    (hHead : checkSlotHeader s D_Y D_t b_u C_u b_v C_v C_Y Y_entry_max C_w_global W_y W
      Q_max U_base_max L_base_max C_y_global Y_Z t_Z Y_sh rowSumsY t_off sumAllY Y_pack vrq = true)
    (hMeta : checkCWTreeMeta s D_t b_u C_u b_v C_v C_Y C_w_global W_y W
      Q_max U_base_max L_base_max C_y_global Y_pack rowSumsY t_off vrq m_off checkAnti strictGap cws = true)
    (hSWAR : Nat.beq (checkCWTreeSWARMask s D_t C_u b_v C_Y C_w_global W_y W Q_max C_y_global
      Y_pack U_pack U_base_pack L_base_pack slotOnes slotMask hiBitMask
      rowSumsY t_off m_off vrq.size checkAnti cws) hiBitMask = true) :
    vrq.toList ≠ [] ∧
    ∀ cw ∈ cws.toList,
      let v_dbl : Fin s → ℤ := unpackVecZ s b_v C_v cw.v_packed
      let tQ : Fin s → ℚ := fun i => (t_Z.getD i.val 0 : ℚ) / (D_t : ℚ)
      let wR : Fin s → ℝ := vecQToR (fun i => halfIntVec v_dbl i - tQ i)
      let YR : Matrix (Fin s) (Fin s) ℝ := flatMatR s D_Y Y_Z
      let dR : ℝ := (cw.d_num : ℝ) / (4 * (D_t : ℝ) ^ 2 * (D_Y : ℝ))
      let gR : ℝ := (cw.g_num : ℝ) / ((D_t : ℝ) * (D_Y : ℝ))
      (∀ i : Fin s, v_dbl i % 2 = (((cw.a_idx / 2 ^ i.val) % 2 : ℕ) : ℤ)) ∧
      (quadFormR YR wR = dR) ∧
      (strictGap = true → (0 : ℝ) < gR) ∧
      (∀ m < vrq.toList.length,
        let u : Fin s → ℤ := unpackVecZ s b_u C_u (vrq.toList.getD m (0, 0)).1
        quadFormR YR wR ≤ quadFormR YR (wR + intVecR u) ∧
        quadFormR YR wR ≤ quadFormR YR (wR + intVecR (-u)) ∧
        (¬(checkAnti = true ∧ ∀ i : Fin s, v_dbl i + u i = 0) →
          dR + gR ≤ quadFormR YR (wR + intVecR u)) ∧
        (¬(checkAnti = true ∧ ∀ i : Fin s, v_dbl i - u i = 0) →
          dR + gR ≤ quadFormR YR (wR + intVecR (-u)))) := by
  refine ⟨vrq_toList_ne_nil vrq, ?_⟩
  -- 1. Unpack `checkSlotHeader = checkSlotMeta && checkQTree`
  dsimp only [checkSlotHeader, checkSlotMeta] at hHead
  simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, nat_beq_true,
             nat_ble_true, allRange_eq_true] at hHead
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hs, _⟩, hDY⟩, hDt⟩, hbu⟩, hbv⟩, hWy⟩, hW⟩,
    hMpos⟩, hMle⟩, _⟩, _⟩, _⟩, _⟩, htoff_len⟩, hWy_u⟩, hWy_w⟩,
    hYsh_all⟩, hrowSums_all⟩, hsumAllY_eq⟩, htoff_all⟩, hYpack_eq⟩, hws⟩, hQtree⟩ := hHead
  have hMle20 : vrq.size ≤ 2 ^ 20 := by simpa [nat_shl_eq_mul, Nat.shiftLeft_eq] using hMle
  have hWy_u' : s * Y_entry_max * 2 ^ b_u < 2 ^ W_y := by
    simpa [Nat.mul_eq, nat_shl_eq_mul, Nat.shiftLeft_eq] using hWy_u
  have hWy_w' : s * Y_entry_max * (D_t * 2 ^ b_v + t_off.foldl max 0) < 2 ^ W_y := by
    simpa [Nat.add_eq, Nat.mul_eq, nat_shl_eq_mul, Nat.shiftLeft_eq] using hWy_w
  have hDYR : (0 : ℝ) < (D_Y : ℝ) := by exact_mod_cast hDY
  have hDtR : (0 : ℝ) < (D_t : ℝ) := by exact_mod_cast hDt
  have hDYQ : (D_Y : ℚ) ≠ 0 := by exact_mod_cast hDY.ne'
  have hYsymZ : ∀ i < s, ∀ j < s, Y_Z.getD (i * s + j) 0 = Y_Z.getD (j * s + i) 0 := by
    intro i hi j hj
    have hij := congrFun (congrFun hYsym ⟨j, hj⟩) ⟨i, hi⟩
    simp only [Matrix.transpose_apply, flatMatQ, Matrix.of_apply] at hij
    exact_mod_cast (div_left_inj₀ hDYQ).mp hij
  have hYR_sym : (flatMatR s D_Y Y_Z).IsSymm := by
    ext i j
    simp only [Matrix.transpose_apply, flatMatR, matQToR, Matrix.map_apply]
    have hij := congrFun (congrFun hYsym i) j
    simp only [Matrix.transpose_apply] at hij
    rw [hij]
  have hrowSums : ∀ i < s, rowSumsY.getD i 0 = ∑ j ∈ Finset.range s, Y_sh.getD (i * s + j) 0 := by
    intro i hi; rw [hrowSums_all i hi, sumRangeNat_eq_finset]
  have hsumAllY : sumAllY = ∑ i ∈ Finset.range s, rowSumsY.getD i 0 := by
    rw [hsumAllY_eq, sumRangeNat_eq_finset]
  -- Unpack `checkCWTreeSWARMask` & `checkCWTreeMeta`
  rw [nat_beq_true] at hSWAR
  have hSWAR_and : (checkCWTreeSWARMask s D_t C_u b_v C_Y C_w_global W_y W Q_max C_y_global
      Y_pack U_pack U_base_pack L_base_pack slotOnes slotMask hiBitMask
      rowSumsY t_off m_off vrq.size checkAnti cws &&& hiBitMask) = hiBitMask := by
    rw [hSWAR, Nat.and_self]
  have hSWAR_all := checkCWTreeSWARMask_mem s D_t C_u b_v C_Y C_w_global W_y W Q_max C_y_global
    Y_pack U_pack U_base_pack L_base_pack slotOnes slotMask hiBitMask
    rowSumsY t_off m_off vrq.size checkAnti cws hSWAR_and
  have hMeta_all := checkCWTreeMeta_mem s D_t b_u C_u b_v C_v C_Y C_w_global W_y W
    Q_max U_base_max L_base_max C_y_global Y_pack rowSumsY t_off vrq m_off checkAnti strictGap cws hMeta
  -- 2. Establish per-coset soundness for any `cw ∈ cws.toList`
  intro cw hcw
  have hcm := hMeta_all cw hcw
  have hcs := hSWAR_all cw hcw
  dsimp only [checkCosetMeta] at hcm
  simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', decide_eq_true_eq,
             nat_beq_true, nat_ble_true, allRange_eq_true] at hcm
  obtain ⟨⟨⟨⟨⟨⟨hgpos, hgleQ⟩, hpar_nat⟩, hYsh_ok⟩, hd_ok⟩, ⟨⟨hNoOvD, hNoOvU⟩, hNoOvL⟩⟩, hAnti_ok⟩ := hcm
  set M := vrq.size
  set step := (2 * s - 1) * W
  set midOff := (s - 1) * W
  set H := 2 ^ (W - 1)
  set v_dbl : Fin s → ℤ := unpackVecZ s b_v C_v cw.v_packed
  set tQ : Fin s → ℚ := fun i => (t_Z.getD i.val 0 : ℚ) / (D_t : ℚ)
  set wR : Fin s → ℝ := vecQToR (fun i => halfIntVec v_dbl i - tQ i)
  set YR : Matrix (Fin s) (Fin s) ℝ := flatMatR s D_Y Y_Z
  set dR : ℝ := (cw.d_num : ℝ) / (4 * (D_t : ℝ) ^ 2 * (D_Y : ℝ))
  set gR : ℝ := (cw.g_num : ℝ) / ((D_t : ℝ) * (D_Y : ℝ))
  -- 2a. Exact coset parity over `ℤ` from pure-`Nat` parity `(v_sh + C_v) % 2 = (a_idx >>> i) % 2`
  have hpar_Z : ∀ i : Fin s, v_dbl i % 2 = (((cw.a_idx / 2 ^ i.val) % 2 : ℕ) : ℤ) := by
    intro i
    have hp := hpar_nat i.val i.isLt
    change (unpackShift b_v cw.v_packed i.val + C_v) % 2 = (cw.a_idx >>> i.val) % 2 at hp
    rw [Nat.shiftRight_eq_div_pow] at hp
    dsimp only [v_dbl, unpackVecZ, unpackCoord]
    omega
  -- 2b. Shifted `wSh[i] = W_a[i] + C_w_global` and Kronecker `y_a = Y_Z * W_a`
  set wZ : ℕ → ℤ := fun i => (D_t : ℤ) * unpackCoord b_v C_v cw.v_packed i - 2 * t_Z.getD i 0
  set wSh : ℕ → ℕ := fun i => Nat.add (Nat.mul D_t (unpackShift b_v cw.v_packed i)) (t_off.getD i 0)
  have hwSh_rel : ∀ i < s, (wSh i : ℤ) = wZ i + (C_w_global : ℤ) ∧
      wSh i ≤ D_t * 2 ^ b_v + t_off.foldl max 0 := by
    intro i hi
    have ht := htoff_all i hi
    have hlt_v := unpackShift_lt b_v cw.v_packed i
    have ht_le : t_off.getD i 0 ≤ t_off.foldl max 0 := by
      have hi_len : i < t_off.length := by omega
      rw [getD_of_lt t_off i 0 hi_len]
      exact (foldl_max_ge t_off 0).2 _ (List.getElem_mem hi_len)
    constructor
    · dsimp only [wSh, wZ, unpackCoord]
      change ((D_t * unpackShift b_v cw.v_packed i + t_off.getD i 0 : ℕ) : ℤ) = _
      simp only [Nat.mul_eq] at ht
      push_cast at ht ⊢; linarith
    · change D_t * unpackShift b_v cw.v_packed i + t_off.getD i 0 ≤ _
      have h1 : D_t * unpackShift b_v cw.v_packed i ≤ D_t * 2 ^ b_v :=
        Nat.mul_le_mul_left D_t hlt_v.le
      omega
  set y_a : ℕ → ℤ := fun i => ∑ j ∈ Finset.range s, Y_Z.getD (i * s + j) 0 * wZ j
  set ySh : ℕ → ℕ := fun i =>
    let step_y := Nat.mul (Nat.sub (Nat.mul 2 s) 1) W_y
    let mid_y := Nat.mul (Nat.sub s 1) W_y
    let mask_y := Nat.sub (Nat.shiftLeft 1 W_y) 1
    let P_y := Nat.mul Y_pack (packVecRev s W_y wSh)
    let lane := Nat.land (Nat.shiftRight P_y (Nat.add (Nat.mul i step_y) mid_y)) mask_y
    Nat.sub
      (Nat.add lane (Nat.add (Nat.mul (Nat.mul s C_Y) C_w_global) C_y_global))
      (Nat.add (Nat.mul C_Y (sumRangeNat s wSh)) (Nat.mul C_w_global (rowSumsY.getD i 0)))
  have hySh_rel : ∀ i < s, (ySh i : ℤ) = y_a i + (C_y_global : ℤ) := by
    intro i hi
    have hlane := kronY_lane_eq s W_y Y_entry_max (D_t * 2 ^ b_v + t_off.foldl max 0) hs hWy
      Y_sh wSh (fun r hr j hj => (hYsh_all r hr j hj).2) (fun j hj => (hwSh_rel j hj).2) hWy_w' i hi
    have hsub_le := hYsh_ok i hi
    dsimp only [ySh]
    rw [hYpack_eq] at hsub_le ⊢
    change ((_ - _ : ℕ) : ℤ) = _
    rw [Nat.cast_sub hsub_le, hlane]
    simp only [Nat.add_eq, Nat.mul_eq]
    rw [sumRangeNat_eq_finset, hrowSums i hi]
    push_cast
    -- Algebraic identity: `∑ (Y_ij + C_Y)(w_j + C_w) + s C_Y C_w + C_y - C_Y ∑ w̄_j - C_w ∑ Ȳ_ij = ∑ Y_ij w_j + C_y`
    have h1 : (∑ j ∈ Finset.range s, (Y_sh.getD (i * s + j) 0 : ℤ) * (wSh j : ℤ)) =
        ∑ j ∈ Finset.range s, (Y_Z.getD (i * s + j) 0 + (C_Y : ℤ)) * (wZ j + (C_w_global : ℤ)) := by
      refine Finset.sum_congr rfl fun j hj => ?_
      rw [(hYsh_all i hi j (Finset.mem_range.mp hj)).1, (hwSh_rel j (Finset.mem_range.mp hj)).1]
    have h2 : (∑ j ∈ Finset.range s, (wSh j : ℤ)) =
        ∑ j ∈ Finset.range s, (wZ j + (C_w_global : ℤ)) :=
      Finset.sum_congr rfl fun j hj => (hwSh_rel j (Finset.mem_range.mp hj)).1
    have h3 : (∑ j ∈ Finset.range s, (Y_sh.getD (i * s + j) 0 : ℤ)) =
        ∑ j ∈ Finset.range s, (Y_Z.getD (i * s + j) 0 + (C_Y : ℤ)) :=
      Finset.sum_congr rfl fun j hj => (hYsh_all i hi j (Finset.mem_range.mp hj)).1
    have hconst : (s : ℤ) * (C_Y : ℤ) * (C_w_global : ℤ) =
        ∑ _j ∈ Finset.range s, (C_Y : ℤ) * (C_w_global : ℤ) := by
      rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]; ring
    rw [h1, h2, h3, hconst]
    dsimp only [y_a]
    rw [Finset.mul_sum, Finset.mul_sum]
    have hsum_id :
        (∑ j ∈ Finset.range s, (Y_Z.getD (i * s + j) 0 + (C_Y : ℤ)) * (wZ j + (C_w_global : ℤ))) +
          (∑ _j ∈ Finset.range s, (C_Y : ℤ) * (C_w_global : ℤ)) -
          (∑ j ∈ Finset.range s, (C_Y : ℤ) * (wZ j + (C_w_global : ℤ))) -
          (∑ j ∈ Finset.range s, (C_w_global : ℤ) * (Y_Z.getD (i * s + j) 0 + (C_Y : ℤ))) =
        ∑ j ∈ Finset.range s, Y_Z.getD (i * s + j) 0 * wZ j := by
      rw [← Finset.sum_add_distrib, ← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun j _ => ?_; ring
    linarith [hsum_id]
  -- 2c. Exact `quadFormR YR wR = dR` from pure-`Nat` `hd_ok`
  have hwR_eq : ∀ i : Fin s, wR i = (wZ i.val : ℝ) / (2 * (D_t : ℝ)) := by
    intro i
    simp only [wR, vecQToR, halfIntVec, v_dbl, unpackVecZ, tQ, wZ,
               Rat.cast_sub, Rat.cast_div, Rat.cast_intCast, Rat.cast_natCast, Rat.cast_ofNat]
    push_cast; field_simp [hDtR.ne']
  have hd_eqZ : ∑ i ∈ Finset.range s, wZ i * y_a i = (cw.d_num : ℤ) := by
    have hdZ := congrArg (Nat.cast : ℕ → ℤ) hd_ok
    change ((cw.d_num + (C_y_global * sumRangeNat s wSh + C_w_global * sumRangeNat s ySh) : ℕ) : ℤ) =
      ((sumRangeNat s (fun i => Nat.mul (wSh i) (ySh i)) + s * C_w_global * C_y_global : ℕ) : ℤ) at hdZ
    have hdot_nat : sumRangeNat s (fun i => Nat.mul (wSh i) (ySh i)) =
        ∑ i ∈ Finset.range s, wSh i * ySh i := by
      rw [sumRangeNat_eq_finset]; rfl
    rw [hdot_nat, sumRangeNat_eq_finset, sumRangeNat_eq_finset] at hdZ
    push_cast at hdZ
    have hdot : (∑ i ∈ Finset.range s, (wSh i : ℤ) * (ySh i : ℤ)) =
        ∑ i ∈ Finset.range s, (wZ i + (C_w_global : ℤ)) * (y_a i + (C_y_global : ℤ)) :=
      Finset.sum_congr rfl fun i hi => by
        rw [(hwSh_rel i (Finset.mem_range.mp hi)).1, hySh_rel i (Finset.mem_range.mp hi)]
    have hsw : (∑ i ∈ Finset.range s, (wSh i : ℤ)) =
        ∑ i ∈ Finset.range s, (wZ i + (C_w_global : ℤ)) :=
      Finset.sum_congr rfl fun i hi => (hwSh_rel i (Finset.mem_range.mp hi)).1
    have hsy : (∑ i ∈ Finset.range s, (ySh i : ℤ)) =
        ∑ i ∈ Finset.range s, (y_a i + (C_y_global : ℤ)) :=
      Finset.sum_congr rfl fun i hi => hySh_rel i (Finset.mem_range.mp hi)
    have hsc : (s : ℤ) * (C_w_global : ℤ) * (C_y_global : ℤ) =
        ∑ _i ∈ Finset.range s, (C_w_global : ℤ) * (C_y_global : ℤ) := by
      rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]; ring
    rw [hdot, hsw, hsy, hsc] at hdZ
    have hcomb : (∑ i ∈ Finset.range s, (wZ i + (C_w_global : ℤ)) * (y_a i + (C_y_global : ℤ))) +
        (∑ _i ∈ Finset.range s, (C_w_global : ℤ) * (C_y_global : ℤ)) =
        (∑ i ∈ Finset.range s, wZ i * y_a i) +
        (C_y_global : ℤ) * (∑ i ∈ Finset.range s, (wZ i + (C_w_global : ℤ))) +
        (C_w_global : ℤ) * (∑ i ∈ Finset.range s, (y_a i + (C_y_global : ℤ))) := by
      simp only [Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_; ring
    linarith
  have hdR_eq : quadFormR YR wR = dR := by
    unfold quadFormR bilFormR
    simp_rw [hwR_eq, YR, flatMatR, matQToR, flatMatQ, Matrix.map_apply, Matrix.of_apply,
             Rat.cast_div, Rat.cast_intCast, Rat.cast_natCast]
    have hsumR : ∑ i : Fin s, ∑ j : Fin s,
        (wZ i.val : ℝ) / (2 * (D_t : ℝ)) * ((Y_Z.getD (i.val * s + j.val) 0 : ℝ) / (D_Y : ℝ)) *
          ((wZ j.val : ℝ) / (2 * (D_t : ℝ))) =
        ((∑ i ∈ Finset.range s, wZ i * y_a i : ℤ) : ℝ) / (4 * (D_t : ℝ) ^ 2 * (D_Y : ℝ)) := by
      rw [Int.cast_sum, Finset.sum_div, ← Fin.sum_univ_eq_sum_range]
      refine Finset.sum_congr rfl fun i _ => ?_
      dsimp only [y_a]
      rw [Int.cast_mul, Int.cast_sum, Finset.mul_sum, Finset.sum_div, ← Fin.sum_univ_eq_sum_range]
      refine Finset.sum_congr rfl fun j _ => ?_
      push_cast; field_simp [hDtR.ne', hDYR.ne']; ring
    rw [hsumR, hd_eqZ]; simp [dR]
  have hgR_pos : strictGap = true → (0 : ℝ) < gR := by
    intro hsg
    rcases hgpos with hf | hpos
    · rw [hsg] at hf; exact absurd hf (by decide)
    · exact div_pos (by exact_mod_cast hpos) (mul_pos hDtR hDYR)
  refine ⟨hpar_Z, hdR_eq, hgR_pos, ?_⟩
  -- 2d. Decode `hcs` via `kronMul_mask_eq` + `swar_le_sound`
  dsimp only [checkCosetSWARMask] at hcs
  have hcs_split := nat_land_eq_mask_split _ _ hiBitMask (by simpa [Nat.and_assoc, Nat.and_self] using hcs)
  have hHiMaskEq := hcs_split.1
  have hLoMaskEq := hcs_split.2
  -- Leaf properties from `checkQTree`
  have hLeafAll : ∀ m < M,
      let w := (vrq.toList.getD m (0, 0)).1
      let q := (vrq.toList.getD m (0, 0)).2
      ((q : ℤ) = (D_t : ℤ) * ∑ i ∈ Finset.range s, ∑ j ∈ Finset.range s,
          unpackCoord b_u C_u w i * Y_Z.getD (i * s + j) 0 * unpackCoord b_u C_u w j) ∧
      q ≤ Q_max ∧
      q + C_y_global * sumRangeNat s (fun i => unpackShift b_u w i) ≤ U_base_max ∧
      (Q_max - q) + C_y_global * sumRangeNat s (fun i => unpackShift b_u w i) ≤ L_base_max := by
    intro m hm
    have hlm := checkQTree_mem s D_t b_u C_u C_Y W_y Q_max U_base_max L_base_max C_y_global
      Y_pack rowSumsY sumAllY vrq hQtree m hm
    rw [hYpack_eq] at hlm
    exact checkQLeaf_sound s D_t b_u C_u C_Y Y_entry_max W_y Q_max U_base_max L_base_max C_y_global
      hs hWy Y_Z Y_sh rowSumsY sumAllY hYsymZ hYsh_all hrowSums hsumAllY hWy_u' _ _ hlm
  set uSh : ℕ → ℕ → ℕ := fun m i => unpackShift b_u (vrq.toList.getD m (0, 0)).1 i
  set uZ : ℕ → ℕ → ℤ := fun m i => unpackCoord b_u C_u (vrq.toList.getD m (0, 0)).1 i
  set qNat : ℕ → ℕ := fun m => (vrq.toList.getD m (0, 0)).2
  set sumU : ℕ → ℕ := fun m => sumRangeNat s (uSh m)
  set sumY : ℕ := sumRangeNat s ySh
  set Y_a_max : ℕ := maxRangeNat s ySh
  set c_D : ℕ := Q_max + s * C_u * C_y_global
  set c_hi : ℕ := (Q_max - cw.g_num) + C_u * sumY
  set c_lo : ℕ := C_u * sumY + cw.g_num
  have hNoOvD' : s * 2 ^ b_u * Y_a_max + c_D < H := by
    simpa [Nat.add_eq, Nat.mul_eq, Nat.sub_eq, nat_shl_eq_mul, Nat.shiftLeft_eq, H, c_D, Y_a_max] using hNoOvD
  have hNoOvU' : U_base_max + c_hi + cw.g_num < H := by
    simpa [Nat.add_eq, Nat.mul_eq, Nat.sub_eq, nat_shl_eq_mul, Nat.shiftLeft_eq, H, c_hi, sumY] using hNoOvU
  have hNoOvL' : L_base_max + c_lo < H := by
    simpa [Nat.add_eq, Nat.mul_eq, Nat.sub_eq, nat_shl_eq_mul, Nat.shiftLeft_eq, H, c_lo, sumY] using hNoOvL
  have hH_lt_2W : H < 2 ^ W := by
    dsimp only [H]; exact Nat.pow_lt_pow_right (by omega) (by omega)
  have hnoov_kron : s * 2 ^ b_u * Y_a_max < 2 ^ W := lt_trans (by omega) hH_lt_2W
  have hmidW : midOff + W ≤ step := by
    dsimp only [midOff, step]
    calc (s - 1) * W + W = ((s - 1) + 1) * W := by ring
      _ ≤ (2 * s - 1) * W := Nat.mul_le_mul_right W (by omega)
  -- Express `U_pack`, `U_base_pack`, `L_base_pack`, `slotOnes`, `slotMask`, `hiBitMask` as `Finset.range M` sums
  have hUpack_sum : U_pack = ∑ m ∈ Finset.range M,
      (∑ i ∈ Finset.range s, uSh m i * 2 ^ (i * W)) * 2 ^ (m * step) := by
    rw [hUpack, packUFromTree_eq_sum s b_u W vrq hws]
    refine Finset.sum_congr rfl fun m _ => ?_
    rw [packVecLoop_eq_sum]
  have hOnes_sum : slotOnes = ∑ m ∈ Finset.range M, 2 ^ midOff * 2 ^ (m * step) := by
    rw [hOnes, nat_shl_eq_mul]
    have hstep_eq : Nat.mul (Nat.sub (Nat.mul 2 s) 1) W = step := rfl
    have hmid_eq : Nat.mul (Nat.sub s 1) W = midOff := rfl
    rw [hstep_eq, hmid_eq, repOnes_eq_sum step M hMle20, Finset.sum_mul]
    refine Finset.sum_congr rfl fun m _ => ?_; ring
  have hMask_sum : slotMask = ∑ m ∈ Finset.range M, ((2 ^ W - 1) * 2 ^ midOff) * 2 ^ (m * step) := by
    rw [hMask, Nat.mul_eq, Nat.sub_eq, nat_shl_eq_mul, one_mul, hOnes_sum, Finset.sum_mul]
    refine Finset.sum_congr rfl fun m _ => ?_; ring
  have hHiMask_sum : hiBitMask = ∑ m ∈ Finset.range M, (H * 2 ^ midOff) * 2 ^ (m * step) := by
    rw [hHiMask, nat_shl_eq_mul, Nat.sub_eq, hOnes_sum, Finset.sum_mul]
    refine Finset.sum_congr rfl fun m _ => ?_; dsimp only [H]; ring
  have hUB_sum : U_base_pack = ∑ m ∈ Finset.range M,
      ((qNat m + C_y_global * sumU m) * 2 ^ midOff) * 2 ^ (m * step) := by
    rw [hUBpack, nat_shl_eq_mul]
    have hmid_eq : Nat.mul (Nat.sub s 1) W = midOff := rfl
    rw [hmid_eq, packUBaseFromTree_eq_sum s b_u W C_y_global vrq hws, Finset.sum_mul]
    refine Finset.sum_congr rfl fun m _ => ?_; dsimp only [qNat, sumU, uSh]; ring
  have hLB_sum : L_base_pack = ∑ m ∈ Finset.range M,
      (((Q_max - qNat m) + C_y_global * sumU m) * 2 ^ midOff) * 2 ^ (m * step) := by
    rw [hLBpack, nat_shl_eq_mul]
    have hmid_eq : Nat.mul (Nat.sub s 1) W = midOff := rfl
    rw [hmid_eq, packLBaseFromTree_eq_sum s b_u W Q_max C_y_global vrq hws, Finset.sum_mul]
    refine Finset.sum_congr rfl fun m _ => ?_; dsimp only [qNat, sumU, uSh]; ring
  -- Kronecker dot-product lanes `D_m m = ∑ i < s, uSh m i * ySh i`
  set D_m : ℕ → ℕ := fun m => ∑ i ∈ Finset.range s, uSh m i * ySh i
  have hDa_eq : (U_pack * packVecRev s W ySh) &&& slotMask =
      ∑ m ∈ Finset.range M, (D_m m * 2 ^ midOff) * 2 ^ (m * step) := by
    have hk := kronMul_mask_eq s W M (2 ^ b_u) Y_a_max hs (by omega) uSh ySh
      (fun m _ i _ => (unpackShift_lt b_u _ i).le)
      (fun j hj => maxRangeNat_ge s ySh j hj) hnoov_kron
    have hyrev : packVecRev s W ySh = ∑ j ∈ Finset.range s, ySh (s - 1 - j) * 2 ^ (j * W) := by
      simp [packVecRev, packVecLoop_eq_sum]
    have hMask_alt : slotMask =
        (∑ m ∈ Finset.range M, 2 ^ (m * step)) * 2 ^ midOff * (2 ^ W - 1) := by
      rw [hMask_sum, Finset.sum_mul, Finset.sum_mul]
      refine Finset.sum_congr rfl fun m _ => ?_; ring
    rw [hUpack_sum, hyrev, hMask_alt]
    simpa only [step, midOff, D_m] using hk
  have hDa'_eq : ((U_pack * packVecRev s W ySh) &&& slotMask) + c_D * slotOnes =
      ∑ m ∈ Finset.range M, ((D_m m + c_D) * 2 ^ midOff) * 2 ^ (m * step) := by
    rw [hDa_eq, hOnes_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun m _ => ?_; ring
  -- Antipodal lane predicates & indicator sum expansions (scoped to VR block `[m_off, m_off + M)`)
  set isAntiPos : ℕ → Bool := antiPosAtTree m_off M checkAnti cw.anti_opt
  set isAntiNeg : ℕ → Bool := antiNegAtTree m_off M checkAnti cw.anti_opt
  have hAntiPosEq : ∀ m < M, isAntiPos m = true → ∀ i : Fin s, v_dbl i - unpackVecZ s b_u C_u (vrq.toList.getD m (0, 0)).1 i = 0 := by
    intro m hm hpos i
    cases hca : checkAnti
    · simp [isAntiPos, antiPosAtTree, hca] at hpos
    · cases hao : cw.anti_opt with
      | none => simp [isAntiPos, antiPosAtTree, hca, hao] at hpos
      | some p =>
        rcases p with ⟨ma, bp⟩
        cases bp
        · simp [isAntiPos, antiPosAtTree, hca, hao] at hpos
        · simp only [isAntiPos, antiPosAtTree, hca, hao, Bool.and_eq_true, decide_eq_true_eq,
                     beq_iff_eq] at hpos
          obtain ⟨⟨hlo, hhi⟩, hmeq⟩ := hpos
          subst hmeq
          have hlt' : ma - m_off < vrq.size := by omega
          simp only [hca, hao, hlo, hhi, true_and, ↓reduceIte,
                     vrq_get?_eq_getD vrq hws (ma - m_off) hlt', allRange_eq_true,
                     nat_beq_true] at hAnti_ok
          have hi := hAnti_ok i.val i.isLt
          simp only [Nat.add_eq] at hi
          dsimp only [v_dbl, unpackVecZ, unpackCoord]; omega
  have hAntiNegEq : ∀ m < M, isAntiNeg m = true → ∀ i : Fin s, v_dbl i + unpackVecZ s b_u C_u (vrq.toList.getD m (0, 0)).1 i = 0 := by
    intro m hm hneg i
    cases hca : checkAnti
    · simp [isAntiNeg, antiNegAtTree, hca] at hneg
    · cases hao : cw.anti_opt with
      | none => simp [isAntiNeg, antiNegAtTree, hca, hao] at hneg
      | some p =>
        rcases p with ⟨ma, bp⟩
        cases bp
        · simp only [isAntiNeg, antiNegAtTree, hca, hao, Bool.and_eq_true, decide_eq_true_eq,
                     beq_iff_eq] at hneg
          obtain ⟨⟨hlo, hhi⟩, hmeq⟩ := hneg
          subst hmeq
          have hlt' : ma - m_off < vrq.size := by omega
          simp only [hca, hao, hlo, hhi, true_and, ↓reduceIte,
                     Bool.false_eq_true, vrq_get?_eq_getD vrq hws (ma - m_off) hlt',
                     allRange_eq_true, nat_beq_true] at hAnti_ok
          have hi := hAnti_ok i.val i.isLt
          simp only [Nat.add_eq] at hi
          dsimp only [v_dbl, unpackVecZ, unpackCoord]; omega
        · simp [isAntiNeg, antiNegAtTree, hca, hao] at hneg
  have hHiAdj_sum : antiHiAdj step midOff cw.g_num m_off M checkAnti cw.anti_opt =
      ∑ m ∈ Finset.range M, ((if isAntiPos m then cw.g_num else 0) * 2 ^ midOff) * 2 ^ (m * step) := by
    cases hca : checkAnti
    · cases cw.anti_opt with
      | none => simp [antiHiAdj, isAntiPos, antiPosAtTree, hca]
      | some p => rcases p with ⟨ma, bp⟩; cases bp <;> simp [antiHiAdj, isAntiPos, antiPosAtTree, hca]
    · cases hao : cw.anti_opt with
      | none => simp [antiHiAdj, isAntiPos, antiPosAtTree, hca, hao]
      | some p =>
        rcases p with ⟨ma, bp⟩
        cases bp
        · simp [antiHiAdj, isAntiPos, antiPosAtTree, hca, hao]
        · by_cases hin : m_off ≤ ma ∧ ma < m_off + M
          · have hma : ma - m_off < M := by omega
            simp only [antiHiAdj, isAntiPos, antiPosAtTree, hca, hao, hin.1, hin.2, decide_true,
                       Bool.true_and, ↓reduceIte, Nat.add_eq, Nat.sub_eq, Nat.mul_eq, nat_shl_eq_mul]
            rw [Finset.sum_eq_single (ma - m_off)]
            · simp [pow_add]; ring
            · intro b _ hne
              have hbeq : (ma - m_off == b) = false := beq_false_of_ne (Ne.symm hne)
              simp [hbeq]
            · intro hnm; exact absurd (Finset.mem_range.mpr hma) hnm
          · have hbf : (decide (m_off ≤ ma) && decide (ma < m_off + M)) = false := by
              rw [Bool.and_eq_false_iff]; simp only [decide_eq_false_iff_not]; tauto
            simp [antiHiAdj, isAntiPos, antiPosAtTree, hca, hao, hbf]
  have hLoAdj_sum : antiLoAdj step midOff cw.g_num m_off M checkAnti cw.anti_opt =
      ∑ m ∈ Finset.range M, ((if isAntiNeg m then cw.g_num else 0) * 2 ^ midOff) * 2 ^ (m * step) := by
    cases hca : checkAnti
    · cases cw.anti_opt with
      | none => simp [antiLoAdj, isAntiNeg, antiNegAtTree, hca]
      | some p => rcases p with ⟨ma, bp⟩; cases bp <;> simp [antiLoAdj, isAntiNeg, antiNegAtTree, hca]
    · cases hao : cw.anti_opt with
      | none => simp [antiLoAdj, isAntiNeg, antiNegAtTree, hca, hao]
      | some p =>
        rcases p with ⟨ma, bp⟩
        cases bp
        · by_cases hin : m_off ≤ ma ∧ ma < m_off + M
          · have hma : ma - m_off < M := by omega
            simp only [antiLoAdj, isAntiNeg, antiNegAtTree, hca, hao, hin.1, hin.2, decide_true,
                       Bool.true_and, ↓reduceIte, Nat.add_eq, Nat.sub_eq, Nat.mul_eq, nat_shl_eq_mul]
            rw [Finset.sum_eq_single (ma - m_off)]
            · simp [pow_add]; ring
            · intro b _ hne
              have hbeq : (ma - m_off == b) = false := beq_false_of_ne (Ne.symm hne)
              simp [hbeq]
            · intro hnm; exact absurd (Finset.mem_range.mpr hma) hnm
          · have hbf : (decide (m_off ≤ ma) && decide (ma < m_off + M)) = false := by
              rw [Bool.and_eq_false_iff]; simp only [decide_eq_false_iff_not]; tauto
            simp [antiLoAdj, isAntiNeg, antiNegAtTree, hca, hao, hbf]
        · simp [antiLoAdj, isAntiNeg, antiNegAtTree, hca, hao]
  -- Assemble per-lane SWAR bounds `U_lane` and `L_lane`
  set U_lane : ℕ → ℕ := fun m =>
    (qNat m + C_y_global * sumU m) + c_hi + (if isAntiPos m then cw.g_num else 0)
  set L_lane : ℕ → ℕ := fun m =>
    ((Q_max - qNat m) + C_y_global * sumU m) + c_lo - (if isAntiNeg m then cw.g_num else 0)
  have hUa_eq : U_base_pack + c_hi * slotOnes + antiHiAdj step midOff cw.g_num m_off M checkAnti cw.anti_opt + hiBitMask =
      ∑ m ∈ Finset.range M, ((H + U_lane m) * 2 ^ midOff) * 2 ^ (m * step) := by
    rw [hUB_sum, hOnes_sum, hHiAdj_sum, hHiMask_sum, Finset.mul_sum,
        ← Finset.sum_add_distrib, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun m _ => ?_; dsimp only [U_lane]; ring
  have hLa_eq : L_base_pack + c_lo * slotOnes - antiLoAdj step midOff cw.g_num m_off M checkAnti cw.anti_opt =
      ∑ m ∈ Finset.range M, (L_lane m * 2 ^ midOff) * 2 ^ (m * step) := by
    rw [hLB_sum, hOnes_sum, hLoAdj_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    apply Nat.sub_eq_of_eq_add
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun m _ => ?_
    dsimp only [L_lane]
    have hge : (if isAntiNeg m then cw.g_num else 0) ≤
        ((Q_max - qNat m) + C_y_global * sumU m) + c_lo := by
      dsimp only [c_lo]; split_ifs <;> omega
    have h1 := Nat.sub_add_cancel hge
    symm
    calc ((((Q_max - qNat m) + C_y_global * sumU m) + c_lo - (if isAntiNeg m then cw.g_num else 0)) * 2 ^ midOff) * 2 ^ (m * step) +
          ((if isAntiNeg m then cw.g_num else 0) * 2 ^ midOff) * 2 ^ (m * step)
        = (((((Q_max - qNat m) + C_y_global * sumU m) + c_lo - (if isAntiNeg m then cw.g_num else 0)) +
            (if isAntiNeg m then cw.g_num else 0)) * 2 ^ midOff) * 2 ^ (m * step) := by ring
      _ = (((Q_max - qNat m) + C_y_global * sumU m) + c_lo) * 2 ^ midOff * 2 ^ (m * step) := by rw [h1]
      _ = ((Q_max - qNat m + C_y_global * sumU m) * 2 ^ midOff) * 2 ^ (m * step) +
          c_lo * (2 ^ midOff * 2 ^ (m * step)) := by ring
  have hD_lt_H : ∀ m < M, D_m m + c_D < H := by
    intro m _
    have hdm : D_m m ≤ s * 2 ^ b_u * Y_a_max := by
      calc ∑ i ∈ Finset.range s, uSh m i * ySh i
          ≤ ∑ _i ∈ Finset.range s, 2 ^ b_u * Y_a_max :=
            Finset.sum_le_sum fun i hi =>
              Nat.mul_le_mul (unpackShift_lt b_u _ i).le (maxRangeNat_ge s ySh i (Finset.mem_range.mp hi))
        _ = s * 2 ^ b_u * Y_a_max := by rw [Finset.sum_const, Finset.card_range, smul_eq_mul]; ring
    omega
  have hU_lt_H : ∀ m < M, U_lane m < H := by
    intro m hm
    have h3 : qNat m + C_y_global * sumU m ≤ U_base_max := (hLeafAll m hm).2.2.1
    dsimp only [U_lane]
    have h4 : (if isAntiPos m then cw.g_num else 0) ≤ cw.g_num := by split_ifs <;> omega
    omega
  have hL_lt_H : ∀ m < M, L_lane m < H := by
    intro m hm
    have h4 : (Q_max - qNat m) + C_y_global * sumU m ≤ L_base_max := (hLeafAll m hm).2.2.2
    dsimp only [L_lane]
    omega
  -- Invoke `swar_le_sound` for BOTH upper and lower simultaneous inequalities across all `M` lanes!
  have hHiAll : ∀ m < M, D_m m + c_D ≤ U_lane m := by
    apply swar_le_sound M step midOff W hW hmidW U_lane (fun m => D_m m + c_D) hU_lt_H hD_lt_H
    dsimp only
    rw [← hHiMask_sum, ← hUa_eq, ← hDa'_eq]
    exact hHiMaskEq
  have hLoAll : ∀ m < M, L_lane m ≤ D_m m + c_D := by
    apply swar_le_sound M step midOff W hW hmidW (fun m => D_m m + c_D) L_lane hD_lt_H hL_lt_H
    dsimp only
    have hD_plus_H : (∑ m ∈ Finset.range M, ((H + (D_m m + c_D)) * 2 ^ midOff) * 2 ^ (m * step)) =
        (((U_pack * packVecRev s W ySh) &&& slotMask) + c_D * slotOnes) + hiBitMask := by
      rw [hDa'_eq, hHiMask_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun m _ => ?_; ring
    rw [← hHiMask_sum, hD_plus_H, ← hLa_eq]
    exact hLoMaskEq
  -- 3. Lift SWAR lane bounds to Voronoi minimality & non-antipodal gap over `ℝ` for every `m < M`
  intro m hm_len
  have hm : m < M := by rwa [vrq_toList_length] at hm_len
  set u : Fin s → ℤ := unpackVecZ s b_u C_u (vrq.toList.getD m (0, 0)).1
  have hLm := hLeafAll m hm
  have hqZ_eq : (qNat m : ℤ) = (D_t : ℤ) * ∑ i ∈ Finset.range s, ∑ j ∈ Finset.range s,
      uZ m i * Y_Z.getD (i * s + j) 0 * uZ m j := hLm.1
  -- Exact shifted dot-product identity: `D_m + c_D = ⟨y_a, u_m⟩ + Q_max + C_y ∑ ū + C_u ∑ ȳ`
  have hdot_id : ((D_m m + c_D : ℕ) : ℤ) =
      (∑ i ∈ Finset.range s, y_a i * uZ m i) + (Q_max : ℤ) +
      (C_y_global : ℤ) * (sumU m : ℤ) + (C_u : ℤ) * (sumY : ℤ) := by
    have hDmZ : (D_m m : ℤ) = ∑ i ∈ Finset.range s, (uZ m i + (C_u : ℤ)) * (y_a i + (C_y_global : ℤ)) := by
      dsimp only [D_m]; push_cast
      refine Finset.sum_congr rfl fun i hi => ?_
      have hu_i : (uSh m i : ℤ) = uZ m i + (C_u : ℤ) := by dsimp only [uSh, uZ, unpackCoord]; omega
      rw [hu_i, hySh_rel i (Finset.mem_range.mp hi)]
    have hsumUZ : (sumU m : ℤ) = ∑ i ∈ Finset.range s, (uZ m i + (C_u : ℤ)) := by
      dsimp only [sumU]; rw [sumRangeNat_eq_finset]; push_cast
      refine Finset.sum_congr rfl fun i _ => by dsimp only [uSh, uZ, unpackCoord]; omega
    have hsumYZ : (sumY : ℤ) = ∑ i ∈ Finset.range s, (y_a i + (C_y_global : ℤ)) := by
      dsimp only [sumY]; rw [sumRangeNat_eq_finset]; push_cast
      refine Finset.sum_congr rfl fun i hi => hySh_rel i (Finset.mem_range.mp hi)
    have hcDZ : (c_D : ℤ) = (Q_max : ℤ) + ∑ _i ∈ Finset.range s, (C_u : ℤ) * (C_y_global : ℤ) := by
      dsimp only [c_D]; rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]; push_cast; ring
    rw [Nat.cast_add, hDmZ, hcDZ, hsumUZ, hsumYZ, Finset.mul_sum, Finset.mul_sum]
    have hcombine : (∑ i ∈ Finset.range s, (uZ m i + (C_u : ℤ)) * (y_a i + (C_y_global : ℤ))) +
        (∑ _i ∈ Finset.range s, (C_u : ℤ) * (C_y_global : ℤ)) =
        (∑ i ∈ Finset.range s, y_a i * uZ m i) +
        (∑ i ∈ Finset.range s, (C_y_global : ℤ) * (uZ m i + (C_u : ℤ))) +
        (∑ i ∈ Finset.range s, (C_u : ℤ) * (y_a i + (C_y_global : ℤ))) := by
      rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_; ring
    linarith
  have hHiZ : (∑ i ∈ Finset.range s, y_a i * uZ m i) ≤
      (qNat m : ℤ) - (if isAntiPos m then 0 else (cw.g_num : ℤ)) := by
    have h1 : ((D_m m + c_D : ℕ) : ℤ) ≤ (U_lane m : ℤ) := by exact_mod_cast hHiAll m hm
    rw [hdot_id] at h1
    dsimp only [U_lane, c_hi] at h1
    have hsubQ : ((Q_max - cw.g_num : ℕ) : ℤ) = (Q_max : ℤ) - (cw.g_num : ℤ) := Nat.cast_sub hgleQ
    split_ifs at h1 ⊢ <;> push_cast at h1 <;> linarith
  have hLoZ : -((qNat m : ℤ) - (if isAntiNeg m then 0 else (cw.g_num : ℤ))) ≤
      (∑ i ∈ Finset.range s, y_a i * uZ m i) := by
    have h1 : (L_lane m : ℤ) ≤ ((D_m m + c_D : ℕ) : ℤ) := by exact_mod_cast hLoAll m hm
    rw [hdot_id] at h1
    dsimp only [L_lane, c_lo] at h1
    have hsub1 : ((Q_max - qNat m : ℕ) : ℤ) = (Q_max : ℤ) - (qNat m : ℤ) := Nat.cast_sub hLm.2.1
    split_ifs at h1 ⊢
    · have hge : cw.g_num ≤ Q_max - qNat m + C_y_global * sumU m + (C_u * sumY + cw.g_num) := by omega
      rw [Nat.cast_sub hge] at h1; push_cast at h1; linarith
    · rw [Nat.sub_zero] at h1; push_cast at h1; linarith
  -- Express `quadFormR YR (intVecR u)` and `2 * bilFormR YR wR (intVecR u)` over `ℝ`
  have hquad_u : quadFormR YR (intVecR u) = (qNat m : ℝ) / ((D_t : ℝ) * (D_Y : ℝ)) := by
    unfold quadFormR bilFormR
    simp_rw [intVecR, u, unpackVecZ, YR, flatMatR, matQToR, flatMatQ, Matrix.map_apply, Matrix.of_apply,
             Rat.cast_div, Rat.cast_intCast, Rat.cast_natCast]
    have hqR : (qNat m : ℝ) = (D_t : ℝ) * ∑ i ∈ Finset.range s, ∑ j ∈ Finset.range s,
        (uZ m i : ℝ) * (Y_Z.getD (i * s + j) 0 : ℝ) * (uZ m j : ℝ) := by
      have h1 := congrArg (Int.cast : ℤ → ℝ) hqZ_eq
      simpa using h1
    rw [hqR, Finset.mul_sum, Finset.sum_div, ← Fin.sum_univ_eq_sum_range]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.mul_sum, Finset.sum_div, ← Fin.sum_univ_eq_sum_range]
    refine Finset.sum_congr rfl fun j _ => ?_
    dsimp only [uZ]; field_simp [hDtR.ne', hDYR.ne']
  have hbil_wu : 2 * bilFormR YR wR (intVecR u) =
      ((∑ i ∈ Finset.range s, y_a i * uZ m i : ℤ) : ℝ) / ((D_t : ℝ) * (D_Y : ℝ)) := by
    unfold bilFormR
    simp_rw [hwR_eq, intVecR, u, unpackVecZ, YR, flatMatR, matQToR, flatMatQ,
             Matrix.map_apply, Matrix.of_apply, Rat.cast_div, Rat.cast_intCast, Rat.cast_natCast]
    have hya_sum : (∑ i ∈ Finset.range s, y_a i * uZ m i) =
        ∑ i ∈ Finset.range s, ∑ j ∈ Finset.range s, wZ i * Y_Z.getD (i * s + j) 0 * uZ m j := by
      calc ∑ i ∈ Finset.range s, y_a i * uZ m i
          = ∑ i ∈ Finset.range s, ∑ j ∈ Finset.range s, wZ j * Y_Z.getD (i * s + j) 0 * uZ m i := by
            refine Finset.sum_congr rfl fun i _ => ?_
            dsimp only [y_a]; rw [Finset.sum_mul]; refine Finset.sum_congr rfl fun j _ => ?_; ring
        _ = ∑ j ∈ Finset.range s, ∑ i ∈ Finset.range s, wZ j * Y_Z.getD (i * s + j) 0 * uZ m i :=
            Finset.sum_comm
        _ = ∑ i ∈ Finset.range s, ∑ j ∈ Finset.range s, wZ i * Y_Z.getD (i * s + j) 0 * uZ m j := by
            refine Finset.sum_congr rfl fun i hi => Finset.sum_congr rfl fun j hj => ?_
            rw [hYsymZ j (Finset.mem_range.mp hj) i (Finset.mem_range.mp hi)]
    rw [hya_sum, Int.cast_sum, Finset.sum_div, Finset.mul_sum, ← Fin.sum_univ_eq_sum_range]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.mul_sum, Int.cast_sum, Finset.sum_div, ← Fin.sum_univ_eq_sum_range]
    refine Finset.sum_congr rfl fun j _ => ?_
    dsimp only [uZ]; push_cast; field_simp [hDtR.ne', hDYR.ne']
  have hneg_quad : quadFormR YR (intVecR (-u)) = quadFormR YR (intVecR u) := by
    unfold quadFormR bilFormR
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    simp [intVecR]
  have hneg_bil : 2 * bilFormR YR wR (intVecR (-u)) = -(2 * bilFormR YR wR (intVecR u)) := by
    unfold bilFormR
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    simp [intVecR]
  have hden_pos : (0 : ℝ) < (D_t : ℝ) * (D_Y : ℝ) := mul_pos hDtR hDYR
  have hgZ_nn : (0 : ℤ) ≤ (cw.g_num : ℤ) := Int.natCast_nonneg _
  refine ⟨?_, ?_, ?_, ?_⟩
  · change quadFormR YR wR ≤ quadFormR YR (wR + intVecR u)
    rw [quadFormR_add_symm YR hYR_sym wR (intVecR u), hquad_u, hbil_wu, add_assoc, ← add_div]
    have hnnZ : (0 : ℤ) ≤ (qNat m : ℤ) + ∑ i ∈ Finset.range s, y_a i * uZ m i := by
      split_ifs at hLoZ <;> linarith
    have hnnR : (0 : ℝ) ≤ (qNat m : ℝ) + ((∑ i ∈ Finset.range s, y_a i * uZ m i : ℤ) : ℝ) := by
      have h1 : (0 : ℝ) ≤ (((qNat m : ℤ) + ∑ i ∈ Finset.range s, y_a i * uZ m i : ℤ) : ℝ) := by
        exact_mod_cast hnnZ
      simpa using h1
    linarith [div_nonneg hnnR hden_pos.le]
  · change quadFormR YR wR ≤ quadFormR YR (wR + intVecR (-u))
    rw [quadFormR_add_symm YR hYR_sym wR (intVecR (-u)), hneg_quad, hneg_bil, hquad_u, hbil_wu,
        add_assoc, ← sub_eq_add_neg, ← sub_div]
    have hnnZ : (0 : ℤ) ≤ (qNat m : ℤ) - ∑ i ∈ Finset.range s, y_a i * uZ m i := by
      split_ifs at hHiZ <;> linarith
    have hnnR : (0 : ℝ) ≤ (qNat m : ℝ) - ((∑ i ∈ Finset.range s, y_a i * uZ m i : ℤ) : ℝ) := by
      have h1 : (0 : ℝ) ≤ (((qNat m : ℤ) - ∑ i ∈ Finset.range s, y_a i * uZ m i : ℤ) : ℝ) := by
        exact_mod_cast hnnZ
      simpa using h1
    linarith [div_nonneg hnnR hden_pos.le]
  · intro hnotanti
    change dR + gR ≤ quadFormR YR (wR + intVecR u)
    have hnotneg : isAntiNeg m = false := by
      by_contra hne
      have ht : isAntiNeg m = true := Bool.eq_true_of_not_eq_false hne
      have hca_t : checkAnti = true := by
        cases hca' : checkAnti
        · simp [isAntiNeg, antiNegAtTree, hca'] at ht
        · rfl
      exact hnotanti ⟨hca_t, hAntiNegEq m hm ht⟩
    simp only [hnotneg, Bool.false_eq_true, ↓reduceIte] at hLoZ
    rw [quadFormR_add_symm YR hYR_sym wR (intVecR u), hdR_eq, hquad_u, hbil_wu, add_assoc, ← add_div]
    have hgeR : (cw.g_num : ℝ) ≤ (qNat m : ℝ) + ((∑ i ∈ Finset.range s, y_a i * uZ m i : ℤ) : ℝ) := by
      have hgeZ : (cw.g_num : ℤ) ≤ (qNat m : ℤ) + ∑ i ∈ Finset.range s, y_a i * uZ m i := by linarith
      exact_mod_cast hgeZ
    linarith [div_le_div_of_nonneg_right hgeR hden_pos.le]
  · intro hnotanti
    change dR + gR ≤ quadFormR YR (wR + intVecR (-u))
    have hnotpos : isAntiPos m = false := by
      by_contra hne
      have ht : isAntiPos m = true := Bool.eq_true_of_not_eq_false hne
      have hca_t : checkAnti = true := by
        cases hca' : checkAnti
        · simp [isAntiPos, antiPosAtTree, hca'] at ht
        · rfl
      exact hnotanti ⟨hca_t, hAntiPosEq m hm ht⟩
    simp only [hnotpos, Bool.false_eq_true, ↓reduceIte] at hHiZ
    rw [quadFormR_add_symm YR hYR_sym wR (intVecR (-u)), hdR_eq, hneg_quad, hneg_bil,
        hquad_u, hbil_wu, add_assoc, ← sub_eq_add_neg, ← sub_div]
    have hgeR : (cw.g_num : ℝ) ≤ (qNat m : ℝ) - ((∑ i ∈ Finset.range s, y_a i * uZ m i : ℤ) : ℝ) := by
      have hgeZ : (cw.g_num : ℤ) ≤ (qNat m : ℤ) - ∑ i ∈ Finset.range s, y_a i * uZ m i := by linarith
      exact_mod_cast hgeZ
    linarith [div_le_div_of_nonneg_right hgeR hden_pos.le]

/-- **VR-Block Decomposition Merger:** combines Voronoi soundness proofs over two
    disjoint `VRQTree` blocks `vrq_l` and `vrq_r` sharing the exact same `CWTree`
    into a unified soundness proof over `(VRQTree.N n vrq_l vrq_r)` — keeps `U_pack`
    `O(1)`-sized (`<= 2,048` VR vectors per block) at arbitrarily high genus `s >= 12`! -/
theorem vrq_merge_voronoi_sound
    {s D_Y D_t b_u C_u b_v C_v : ℕ} {Y_Z t_Z : List ℤ} {checkAnti strictGap : Bool}
    {cws : List CosetWitnessSWAR} {n : ℕ} {vrq_l vrq_r : VRQTree}
    (hl : vrq_l.toList ≠ [] ∧
      ∀ cw ∈ cws,
        let v_dbl : Fin s → ℤ := unpackVecZ s b_v C_v cw.v_packed
        let tQ : Fin s → ℚ := fun i => (t_Z.getD i.val 0 : ℚ) / (D_t : ℚ)
        let wR : Fin s → ℝ := vecQToR (fun i => halfIntVec v_dbl i - tQ i)
        let YR : Matrix (Fin s) (Fin s) ℝ := flatMatR s D_Y Y_Z
        let dR : ℝ := (cw.d_num : ℝ) / (4 * (D_t : ℝ) ^ 2 * (D_Y : ℝ))
        let gR : ℝ := (cw.g_num : ℝ) / ((D_t : ℝ) * (D_Y : ℝ))
        (∀ i : Fin s, v_dbl i % 2 = (((cw.a_idx / 2 ^ i.val) % 2 : ℕ) : ℤ)) ∧
        (quadFormR YR wR = dR) ∧
        (strictGap = true → (0 : ℝ) < gR) ∧
        (∀ m < vrq_l.toList.length,
          let u : Fin s → ℤ := unpackVecZ s b_u C_u (vrq_l.toList.getD m (0, 0)).1
          quadFormR YR wR ≤ quadFormR YR (wR + intVecR u) ∧
          quadFormR YR wR ≤ quadFormR YR (wR + intVecR (-u)) ∧
          (¬(checkAnti = true ∧ ∀ i : Fin s, v_dbl i + u i = 0) →
            dR + gR ≤ quadFormR YR (wR + intVecR u)) ∧
          (¬(checkAnti = true ∧ ∀ i : Fin s, v_dbl i - u i = 0) →
            dR + gR ≤ quadFormR YR (wR + intVecR (-u)))))
    (hr : vrq_r.toList ≠ [] ∧
      ∀ cw ∈ cws,
        let v_dbl : Fin s → ℤ := unpackVecZ s b_v C_v cw.v_packed
        let tQ : Fin s → ℚ := fun i => (t_Z.getD i.val 0 : ℚ) / (D_t : ℚ)
        let wR : Fin s → ℝ := vecQToR (fun i => halfIntVec v_dbl i - tQ i)
        let YR : Matrix (Fin s) (Fin s) ℝ := flatMatR s D_Y Y_Z
        let dR : ℝ := (cw.d_num : ℝ) / (4 * (D_t : ℝ) ^ 2 * (D_Y : ℝ))
        let gR : ℝ := (cw.g_num : ℝ) / ((D_t : ℝ) * (D_Y : ℝ))
        (∀ i : Fin s, v_dbl i % 2 = (((cw.a_idx / 2 ^ i.val) % 2 : ℕ) : ℤ)) ∧
        (quadFormR YR wR = dR) ∧
        (strictGap = true → (0 : ℝ) < gR) ∧
        (∀ m < vrq_r.toList.length,
          let u : Fin s → ℤ := unpackVecZ s b_u C_u (vrq_r.toList.getD m (0, 0)).1
          quadFormR YR wR ≤ quadFormR YR (wR + intVecR u) ∧
          quadFormR YR wR ≤ quadFormR YR (wR + intVecR (-u)) ∧
          (¬(checkAnti = true ∧ ∀ i : Fin s, v_dbl i + u i = 0) →
            dR + gR ≤ quadFormR YR (wR + intVecR u)) ∧
          (¬(checkAnti = true ∧ ∀ i : Fin s, v_dbl i - u i = 0) →
            dR + gR ≤ quadFormR YR (wR + intVecR (-u))))) :
    (VRQTree.N n vrq_l vrq_r).toList ≠ [] ∧
      ∀ cw ∈ cws,
        let v_dbl : Fin s → ℤ := unpackVecZ s b_v C_v cw.v_packed
        let tQ : Fin s → ℚ := fun i => (t_Z.getD i.val 0 : ℚ) / (D_t : ℚ)
        let wR : Fin s → ℝ := vecQToR (fun i => halfIntVec v_dbl i - tQ i)
        let YR : Matrix (Fin s) (Fin s) ℝ := flatMatR s D_Y Y_Z
        let dR : ℝ := (cw.d_num : ℝ) / (4 * (D_t : ℝ) ^ 2 * (D_Y : ℝ))
        let gR : ℝ := (cw.g_num : ℝ) / ((D_t : ℝ) * (D_Y : ℝ))
        (∀ i : Fin s, v_dbl i % 2 = (((cw.a_idx / 2 ^ i.val) % 2 : ℕ) : ℤ)) ∧
        (quadFormR YR wR = dR) ∧
        (strictGap = true → (0 : ℝ) < gR) ∧
        (∀ m < (VRQTree.N n vrq_l vrq_r).toList.length,
          let u : Fin s → ℤ := unpackVecZ s b_u C_u ((VRQTree.N n vrq_l vrq_r).toList.getD m (0, 0)).1
          quadFormR YR wR ≤ quadFormR YR (wR + intVecR u) ∧
          quadFormR YR wR ≤ quadFormR YR (wR + intVecR (-u)) ∧
          (¬(checkAnti = true ∧ ∀ i : Fin s, v_dbl i + u i = 0) →
            dR + gR ≤ quadFormR YR (wR + intVecR u)) ∧
          (¬(checkAnti = true ∧ ∀ i : Fin s, v_dbl i - u i = 0) →
            dR + gR ≤ quadFormR YR (wR + intVecR (-u)))) := by
  refine ⟨vrq_toList_ne_nil _, fun cw hcw => ?_⟩
  obtain ⟨h1, h2, h3, hml⟩ := hl.2 cw hcw
  obtain ⟨_, _, _, hmr⟩ := hr.2 cw hcw
  refine ⟨h1, h2, h3, fun m hm => ?_⟩
  simp only [VRQTree.toList, List.length_append] at hm ⊢
  by_cases hlt : m < vrq_l.toList.length
  · rw [list_getD_append_left _ _ _ _ hlt]
    exact hml m hlt
  · have hge : vrq_l.toList.length ≤ m := by omega
    rw [list_getD_append_right _ _ _ _ hge]
    exact hmr (m - vrq_l.toList.length) (by omega)

end CertChecker
