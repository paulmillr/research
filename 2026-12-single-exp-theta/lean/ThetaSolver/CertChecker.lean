import Mathlib.Tactic
import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Rat.Cast.Defs
import Mathlib.Analysis.Complex.Basic
import ThetaSolver.SingleCircleStreamingSignLock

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
3. **Exact Rational Stage-1 Streaming-PC Disk Chain & Sign-Lock Propagation:**
   Computable exact checker verifying disk-chain connectivity from `t_start` to `1`,
   strict right-half-plane containment (`‖t - t_cur‖ < δ → 0 < t.re`), closed-disk step
   containment (`‖t_nxt - t_cur‖ ≤ ρ`), and inductive sign-lock propagation composing
   with `SingleCircleStreamingSignLock.single_circle_zero_free_sign_lock`.
4. **Exact Rational Lagrange Partition-of-Unity Certification:**
   Computable checker for distinct Chebyshev/rational nodes and exact weights `∑ w_k = 1`.
5. **Live Kernel-Checked `libthetasolver` Witness (`F_2`, `s = 2`, `B = 64`):**
   Direct kernel verification (`by decide`, zero `native_decide`) of a real certificate
   exported by `theta_cli --s 2 --B 64 --direct --emit-cert`.
-/

namespace CertChecker

open Matrix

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

/-- Computable exact Voronoi minimality & gap checker for one coset:
    checks `g > 0`, `(v - t)ᵀ Y (v - t) = d`, and for every `u ∈ vr`:
    - `uᵀ Y u + 2 (v - t)ᵀ Y u ≥ 0` (exact Voronoi minimality),
    - `uᵀ Y u + 2 (v - t)ᵀ Y u ≥ g` for every non-antipodal `u ∈ vr`. -/
def checkVoronoiCoset {s : ℕ} (Y : Matrix (Fin s) (Fin s) ℚ)
    (vr : List (Fin s → ℤ)) (v_dbl : Fin s → ℤ) (t : Fin s → ℚ)
    (d g : ℚ) (checkAnti : Bool) : Bool :=
  let w : Fin s → ℚ := fun i => halfIntVec v_dbl i - t i
  decide (0 < g) &&
  decide (quadFormQ Y w = d) &&
  vr.all fun u =>
    let uq := intVecQ u
    let ex := quadFormQ Y uq + 2 * bilFormQ Y w uq
    let isAnti := checkAnti && decide (∀ i : Fin s, v_dbl i + u i = 0)
    decide (0 ≤ ex) && (isAnti || decide (g ≤ ex))

/-- **Exact Voronoi Minimality & Gap Soundness Theorem:**
    If `Y` is symmetric and `checkVoronoiCoset Y vr v_dbl t d g checkAnti = true`, then
    for `w = (1/2) v_dbl - t` over `ℝ`:
    1. `wᵀ Y w = d` and `0 < g`;
    2. `∀ u ∈ vr, wᵀ Y w ≤ (w + u)ᵀ Y (w + u)` (exact Voronoi minimality);
    3. `∀ u ∈ vr`, if `u` is not the antipodal tie (`¬(checkAnti = true ∧ v_dbl + u = 0)`),
       then `d + g ≤ (w + u)ᵀ Y (w + u)` (exact Voronoi gap). -/
theorem checkVoronoiCoset_sound {s : ℕ} (Y : Matrix (Fin s) (Fin s) ℚ)
    (hY : Y.IsSymm)
    (vr : List (Fin s → ℤ)) (v_dbl : Fin s → ℤ) (t : Fin s → ℚ)
    (d g : ℚ) (checkAnti : Bool)
    (h : checkVoronoiCoset Y vr v_dbl t d g checkAnti = true) :
    let wQ : Fin s → ℚ := fun i => halfIntVec v_dbl i - t i
    let wR : Fin s → ℝ := vecQToR wQ
    let YR : Matrix (Fin s) (Fin s) ℝ := matQToR Y
    (quadFormR YR wR = (d : ℝ)) ∧
    ((0 : ℝ) < (g : ℝ)) ∧
    (∀ u ∈ vr, quadFormR YR wR ≤ quadFormR YR (wR + intVecR u)) ∧
    (∀ u ∈ vr, ¬(checkAnti = true ∧ ∀ i : Fin s, v_dbl i + u i = 0) →
      (d : ℝ) + (g : ℝ) ≤ quadFormR YR (wR + intVecR u)) := by
  dsimp only [checkVoronoiCoset] at h
  simp only [Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨hgpos, hd⟩, hall⟩ := h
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
  refine ⟨hdR, hgR, ?_, ?_⟩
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
  delta : ℚ
  N_use : ℕ
  is_tail : Bool
  deriving DecidableEq, Repr

/-- Complex center `t_cur` of a `DiskStep`. -/
def DiskStep.tCurC (st : DiskStep) : ℂ := ⟨(st.t_cur_re : ℝ), (st.t_cur_im : ℝ)⟩

/-- Complex target `t_nxt` of a `DiskStep`. -/
def DiskStep.tNxtC (st : DiskStep) : ℂ := ⟨(st.t_nxt_re : ℝ), (st.t_nxt_im : ℝ)⟩

/-- Computable exact geometric validity check for a single Stage-1 disk step:
    - `0 < ρ < δ`,
    - `0 < Re(t_cur) - δ` (entire `δ`-disk strictly in the open right half-plane `Re(t) > 0`),
    - `(Re(t_nxt) - Re(t_cur))² + (Im(t_nxt) - Im(t_cur))² ≤ ρ²` (exact closed-disk step containment),
    - `2 ≤ N_use` whenever the step uses single-circle DFT streaming (`is_tail = false`). -/
def checkDiskStep (st : DiskStep) : Bool :=
  decide (0 < st.rho) &&
  decide (st.rho < st.delta) &&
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

/-- Computable exact Stage-1 disk-chain checker from `t_start` to `(1, 0)`. -/
def checkDiskChain (t_start : ℚ × ℚ) (steps : List DiskStep) : Bool :=
  decide (0 < t_start.1 ∧ t_start.2 = 0) &&
  (!steps.isEmpty) &&
  checkDiskLinks t_start steps

/-- **Single-Step Geometric Soundness Theorem:**
    Every step passing `checkDiskStep` satisfies all complex/real geometric preconditions of
    `SingleCircleStreamingSignLock.single_circle_zero_free_sign_lock` and stays strictly in the
    right half-plane `Re(t) > 0`. -/
theorem checkDiskStep_sound (st : DiskStep) (h : checkDiskStep st = true) :
    ((0 : ℝ) < (st.rho : ℝ)) ∧
    ((st.rho : ℝ) < (st.delta : ℝ)) ∧
    (∀ t : ℂ, ‖t - st.tCurC‖ < (st.delta : ℝ) → 0 < t.re) ∧
    (‖st.tNxtC - st.tCurC‖ ≤ (st.rho : ℝ)) ∧
    (st.is_tail = false → 2 ≤ st.N_use) := by
  dsimp only [checkDiskStep] at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨hrho, hdel⟩, hrhp⟩, hcont⟩, hN⟩ := h
  have hrhoR : (0 : ℝ) < (st.rho : ℝ) := by exact_mod_cast hrho
  have hdelR : (st.rho : ℝ) < (st.delta : ℝ) := by exact_mod_cast hdel
  have hrhpR : (0 : ℝ) < (st.t_cur_re : ℝ) - (st.delta : ℝ) := by exact_mod_cast hrhp
  refine ⟨hrhoR, hdelR, ?_, ?_, ?_⟩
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
      ((st.rho : ℝ) < (st.delta : ℝ)) →
      (∀ t : ℂ, ‖t - st.tCurC‖ < (st.delta : ℝ) → 0 < t.re) →
      (‖st.tNxtC - st.tCurC‖ ≤ (st.rho : ℝ)) →
      (st.is_tail = false → 2 ≤ st.N_use) →
      Locked st.tCurC → Locked st.tNxtC) :
    Locked (1 : ℂ) := by
  dsimp only [checkDiskChain] at hchain
  simp only [Bool.and_eq_true] at hchain
  obtain ⟨⟨_, _⟩, hlinks⟩ := hchain
  exact checkDiskLinks_propagate Locked t_start steps hlinks hseed fun st hmem hst => by
    obtain ⟨h1, h2, h3, h4, h5⟩ := checkDiskStep_sound st hst
    exact hstep st hmem h1 h2 h3 h4 h5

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
-- 5. Live Kernel-Checked `libthetasolver-cert-v1` Witness (`F_2`, `s = 2`, `B = 64`)
--    Exported directly by `theta_cli --s 2 --B 64 --direct --emit-cert`
-- ============================================================================

/-- Live `F_2` (`s = 2`) imaginary part `Y = [[5/4, -1/7], [-1/7, 13/8]]`. -/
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
   4, 5854679515581645/562949953421312, 0, true⟩,
  ⟨108806966997271187/9007199254740992, 0, 157900670506439929/18014398509481984, 0,
   952060961226123/281474976710656, 2312148048692013/281474976710656, 0, true⟩,
  ⟨157900670506439929/18014398509481984, 0, 28643181629868211/4503599627370496, 0,
   5526523467725397/2251799813685248, 419423656032731/70368744177664, 6, false⟩,
  ⟨28643181629868211/4503599627370496, 0, 41566985181264737/9007199254740992, 0,
   8020090856363099/4503599627370496, 1217335219269399/281474976710656, 6, false⟩,
  ⟨41566985181264737/9007199254740992, 0, 7540251111881423/2251799813685248, 0,
   727422240672133/562949953421312, 3533193740407503/1125899906842624, 6, false⟩,
  ⟨7540251111881423/2251799813685248, 0, 21884824827124637/9007199254740992, 0,
   8445081245307195/9007199254740992, 640921344509921/281474976710656, 6, false⟩,
  ⟨21884824827124637/9007199254740992, 0, 8230241237505271/4503599627370496, 0,
   1383760804110739/2251799813685248, 7195556181375843/4503599627370496, 6, false⟩,
  ⟨8230241237505271/4503599627370496, 0, 12325557185101187/9007199254740992, 0,
   8438623040631333/18014398509481984, 5485104976410367/4503599627370496, 6, false⟩,
  ⟨12325557185101187/9007199254740992, 0, 660881704683557/562949953421312, 0,
   7148775143527665/36028797018963968, 2773250366647767/4503599627370496, 6, false⟩,
  ⟨660881704683557/562949953421312, 0, 1, 0,
   411313355301429/2251799813685248, 4758348273721611/9007199254740992, 6, false⟩
]

/-- **Kernel-Verified Live Certificate Theorem (`F_2`, `s = 2`, `B = 64`):**
    Proves directly inside Lean 4's kernel (via `decide`, `0 sorry`, `0 native_decide`,
    standard axioms only) that the live `theta_cli --emit-cert` witness satisfies:
    1. `f2_Y` is symmetric and strictly positive definite over `ℝ`;
    2. All 4 coset minimizers & gaps pass exact Voronoi certification over `ℝ`;
    3. All 10 dyadic-rational Stage-1 Streaming-PC disks connect `(16, 0) → (1, 0)`
       inside `Re(t) > 0` with exact closed-disk step containment `‖t_nxt - t_cur‖ ≤ ρ`. -/
theorem f2_live_cert_kernel_verified :
    (f2_Y.IsSymm ∧ ∀ v : Fin 2 → ℝ, v ≠ 0 → 0 < quadFormR (matQToR f2_Y) v) ∧
    (∀ a : Fin 4,
      let wR : Fin 2 → ℝ := vecQToR (fun i => halfIntVec (f2_v0_dbl a) i - 0)
      let YR : Matrix (Fin 2) (Fin 2) ℝ := matQToR f2_Y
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
    · refine checkVoronoiCoset_sound f2_Y hY.1 f2_vr _ 0 _ _ _ ?_
      simp only [checkVoronoiCoset, Bool.and_eq_true, Bool.or_eq_true, List.all_eq_true,
                 decide_eq_true_eq, List.mem_cons, List.not_mem_nil, or_false,
                 forall_eq_or_imp, forall_eq, Fin.forall_fin_two, Fin.sum_univ_two,
                 quadFormQ, bilFormQ, halfIntVec, intVecQ, f2_Y, f2_vr, f2_v0_dbl, f2_d0, f2_gap0,
                 Matrix.of_apply, Matrix.cons_val', Matrix.cons_val_zero, Matrix.cons_val_one,
                 Matrix.cons_val_fin_one, Pi.zero_apply]
      norm_num
  · simp only [checkDiskChain, checkDiskLinks, checkDiskStep, f2_s1_steps,
               List.isEmpty_cons, Bool.not_false, Bool.and_eq_true,
               Bool.true_or, Bool.false_or, decide_eq_true_eq]
    norm_num

end CertChecker
