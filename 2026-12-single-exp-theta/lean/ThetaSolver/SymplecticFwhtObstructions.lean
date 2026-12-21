import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Matrix.Block
import Mathlib.Data.Real.Basic
import Mathlib.Tactic

/-!
# ThetaSolver (Section 1): Symplectic Isoduality & Unnormalized FWHT Conservation

Standalone Lean 4 module (0 `sorry`, 0 `admit`, 0 `native_decide`, standard axioms only).
-/

namespace SymplecticFwhtObstructions
open scoped Matrix

/-! ## Section 2: Exact Symplectic Isoduality (`Obs 1.2(1)`) & FWHT Conservation (`Obs 1.2(1)`) -/

/-- **Exact Symplectic Isoduality of Siegel symplectic Lattices (`Obs 1.2(1)`)**:
for any `s × s` symmetric invertible matrix `A` (with inverse `Ainv`) and symmetric phase matrix `C`,
the `2s × 2s` lattice basis `M = diag(A, Ainv) * [[1, 0], [-4C, 1]]` satisfies `Mᵀ * J * M = J`
and its Gram matrix `G = Mᵀ * M` obeys `G * (Jᵀ * G * J) = 1`, proving `Λ* = J Λ ≅ Λ` (`det Λ = 1`). -/
theorem symplectic_isoduality_block_matrix {n : Type*} [Fintype n] [DecidableEq n]
    {R : Type*} [CommRing R]
    (A Ainv C : Matrix n n R)
    (hA_sym : Aᵀ = A) (hAinv_sym : Ainvᵀ = Ainv) (hC_sym : Cᵀ = C)
    (hAA : A * Ainv = 1) (hAA' : Ainv * A = 1) :
    let Ghalf : Matrix (n ⊕ n) (n ⊕ n) R := Matrix.fromBlocks A 0 0 Ainv
    let F : Matrix (n ⊕ n) (n ⊕ n) R := Matrix.fromBlocks 1 0 (-(4 : R) • C) 1
    let J : Matrix (n ⊕ n) (n ⊕ n) R := Matrix.fromBlocks 0 1 (-1) 0
    let M : Matrix (n ⊕ n) (n ⊕ n) R := Ghalf * F
    Mᵀ * J * M = J ∧ (Mᵀ * M) * (Jᵀ * (Mᵀ * M) * J) = 1 := by
  dsimp only
  set Ghalf : Matrix (n ⊕ n) (n ⊕ n) R := Matrix.fromBlocks A 0 0 Ainv
  set F : Matrix (n ⊕ n) (n ⊕ n) R := Matrix.fromBlocks 1 0 (-(4 : R) • C) 1
  set J : Matrix (n ⊕ n) (n ⊕ n) R := Matrix.fromBlocks 0 1 (-1) 0
  set M : Matrix (n ⊕ n) (n ⊕ n) R := Ghalf * F
  have hM_explicit : M = Matrix.fromBlocks A 0 (Ainv * (-(4 : R) • C)) Ainv := by
    simp [M, Ghalf, F, Matrix.fromBlocks_multiply]
  have hMT_explicit : Mᵀ = Matrix.fromBlocks A ((-(4 : R) • C) * Ainv) 0 Ainv := by
    rw [hM_explicit, Matrix.fromBlocks_transpose, hA_sym, hAinv_sym,
        Matrix.transpose_mul, Matrix.transpose_smul, hC_sym, hAinv_sym]
    simp
  have hsymp : Mᵀ * J * M = J := by
    rw [hMT_explicit, hM_explicit]
    simp [J, Matrix.fromBlocks_multiply, ← Matrix.mul_assoc, hAA, hAA']
    rw [Matrix.mul_assoc, hAA', Matrix.mul_one]
    abel
  have hJT : Jᵀ = -J := by
    simp [J, Matrix.fromBlocks_transpose, Matrix.fromBlocks_neg]
  have hJ2 : J * J = -1 := by
    simp [J, Matrix.fromBlocks_multiply]
    rw [← Matrix.fromBlocks_one, Matrix.fromBlocks_neg]
    simp
  have hM_J_MT : M * J * Mᵀ = J := by
    rw [hMT_explicit, hM_explicit]
    simp [J, Matrix.fromBlocks_multiply, ← Matrix.mul_assoc, hAA, hAA']
  have hgram_inv : (Mᵀ * M) * (Jᵀ * (Mᵀ * M) * J) = 1 := by
    have hstep :
        (Mᵀ * M) * (Jᵀ * (Mᵀ * M) * J) = -(Mᵀ * (M * J * Mᵀ) * (M * J)) := by
      rw [hJT]
      simp [Matrix.mul_assoc]
    rw [hstep, hM_J_MT]
    have hstep2 : -(Mᵀ * J * (M * J)) = -((Mᵀ * J * M) * J) := by
      simp [Matrix.mul_assoc]
    rw [hstep2, hsymp, hJ2, neg_neg]
  exact ⟨hsymp, hgram_inv⟩

/-- **Unnormalized FWHT Doubling Conservation Law (`Obs 1.2(1)`)**:
starting unnormalized FWHT doubling at any scale `τ₀ > 0` requires initial precision `p₀ = τ₀ * B`
to preserve `2^{-B}` accuracy at `τ = 1`, which makes the initial truncation squared radius
`R_init(τ₀)^2 = (p₀ * ln 2) / (π * τ₀) = (B * ln 2) / π` identically invariant under `τ₀`. -/
theorem fwht_unnormalized_conservation_radius {τ₀ B : ℝ} (hτ : 0 < τ₀) :
    ((τ₀ * B) * Real.log 2) / (Real.pi * τ₀) = (B * Real.log 2) / Real.pi := by
  have hτne : τ₀ ≠ 0 := ne_of_gt hτ
  have hpine : Real.pi ≠ 0 := ne_of_gt Real.pi_pos
  field_simp [hτne, hpine]


end SymplecticFwhtObstructions
