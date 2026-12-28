/-!
# Zero-Mathlib Pure-Kernel Certificate Checker (`ThetaSolver.CertKernel`)

Pure-`Init` computable checkers for Tier-3A proof-carrying `libthetasolver-cert-v1`
certificates. Because this module imports **zero** Mathlib files, compiling or
verifying certificate shards (`CertBase`, `CertShard_*`) runs at ~45 MB baseline
RSS instead of ~3.36 GB, enabling bounded-memory parallel verification up to
genus `s = 11` (2,048 cosets × 4,094 VR vectors = 8,384,512 pairwise Voronoi
inequalities) and beyond with zero `sorry`, zero `admit`, and zero `native_decide`.

Mathematical soundness over `ℤ`, `ℚ`, and `ℝ` is proved in `ThetaSolver.CertChecker`,
which imports this module and lifts `rfl` evaluations of these functions to theorems
about `Matrix`, `quadFormR`, and `checkDiskChain`.
-/

namespace CertKernel

-- ============================================================================
-- 1. Pure-Init Primitive Loops (Zero `WellFounded.fix`, Zero `Mathlib`)
-- ============================================================================

/-- Structural bounded universal quantifier over `0, 1, ..., n - 1`. -/
def allRange : Nat → (Nat → Bool) → Bool
  | 0, _ => true
  | i + 1, p => p i && allRange i p

/-- Structural sum of `f 0 + ... + f (n - 1)` over `Int`. -/
def sumRangeInt : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | i + 1, f => sumRangeInt i f + f i

/-- Structural sum of `f 0 + ... + f (n - 1)` over `Nat` (pure GMP `Nat.add`). -/
def sumRangeNat : Nat → (Nat → Nat) → Nat
  | 0, _ => 0
  | i + 1, f => Nat.add (sumRangeNat i f) (f i)

/-- Structural maximum of `f 0, ..., f (n - 1)` over `Nat`. -/
def maxRangeNat : Nat → (Nat → Nat) → Nat
  | 0, _ => 0
  | i + 1, f => max (maxRangeNat i f) (f i)

-- ============================================================================
-- 2. Stage-0 Flat `List Int` Unimodularity & Row-Cleared Integer LDLᵀ Checkers
-- ============================================================================

/-- Computable `rfl` unimodularity checker on flat row-major `List Int` matrices:
    verifies `U * U_inv = I` and `U_inv * U = I` in `O(s³)` exact `Int` ops. -/
def checkUnimodularFlat (s : Nat) (U_flat Uinv_flat : List Int) : Bool :=
  (U_flat.length == s * s) && (Uinv_flat.length == s * s) &&
  allRange s (fun i =>
    allRange s (fun j =>
      let target : Int := if i == j then 1 else 0
      let uv := sumRangeInt s (fun k => U_flat.getD (i * s + k) 0 * Uinv_flat.getD (k * s + j) 0)
      let vu := sumRangeInt s (fun k => Uinv_flat.getD (i * s + k) 0 * U_flat.getD (k * s + j) 0)
      (uv == target) && (vu == target)))

/-- Computable `rfl` integer-cleared LDLᵀ positive-definiteness checker (zero `ℚ` arithmetic):
    verifies `D_Y > 0`, `P_den > 0`, `L_Z` lower-triangular with positive diagonal, `P_num > 0`,
    and `P_den * Y_Z[i,j] = ∑_k L_Z[i,k] * P_num[k] * L_Z[j,k]`. -/
def checkLDLTInt (s D_Y : Nat) (Y_Z L_Z : List Int) (P_num : List Nat) (P_den : Nat) : Bool :=
  (0 < D_Y) && (0 < P_den) &&
  (Y_Z.length == s * s) && (L_Z.length == s * s) && (P_num.length == s) &&
  allRange s (fun i => decide (0 < L_Z.getD (i * s + i) 0) && decide (0 < P_num.getD i 0)) &&
  allRange s fun i =>
    allRange s fun j =>
      (!(i < j) || (L_Z.getD (i * s + j) 0 == 0)) &&
      ((P_den : Int) * Y_Z.getD (i * s + j) 0 ==
        sumRangeInt s fun k =>
          L_Z.getD (i * s + k) 0 * (P_num.getD k 0 : Int) * L_Z.getD (j * s + k) 0)

-- ============================================================================
-- 3. Stage-1 Cleared-Denominator Integer Disk-Chain Checker
-- ============================================================================

/-- Cleared-denominator integer representation of a Stage-1 Streaming-PC disk step
    (all coordinates over common `den > 0`). -/
structure DiskStepZ where
  cur_re : Int
  cur_im : Int
  nxt_re : Int
  nxt_im : Int
  rho : Int
  rho_samp : Int
  delta : Int
  den : Nat
  N_use : Nat
  is_tail : Bool
  deriving DecidableEq, Repr

/-- Single cleared-denominator disk-step verification (pure `Int`, zero `ℚ`).
    Checks `0 < ρ ≤ ρ_samp < δ`, `0 < Re(t_cur) - δ`, closed step disk `‖t_nxt - t_cur‖ ≤ ρ`,
    and `N_use ≥ 2` on non-tail DFT steps. -/
def checkDiskStepZ (st : DiskStepZ) : Bool :=
  (0 < st.den) &&
  decide (0 < st.rho) &&
  decide (st.rho ≤ st.rho_samp) &&
  decide (st.rho_samp < st.delta) &&
  decide (0 < st.cur_re - st.delta) &&
  decide ((st.nxt_re - st.cur_re) * (st.nxt_re - st.cur_re) +
          (st.nxt_im - st.cur_im) * (st.nxt_im - st.cur_im) ≤ st.rho * st.rho) &&
  (st.is_tail || decide (2 ≤ st.N_use))

/-- Cross-multiplied rational link verification from `(cur_re/cur_den, cur_im/cur_den)` to `(1, 0)`. -/
def checkDiskLinksZ : Int → Int → Nat → List DiskStepZ → Bool
  | cur_re, cur_im, cur_den, [] =>
      (0 < cur_den) && (cur_re == (cur_den : Int)) && (cur_im == 0)
  | cur_re, cur_im, cur_den, st :: rest =>
      (0 < cur_den) && (0 < st.den) &&
      (cur_re * (st.den : Int) == st.cur_re * (cur_den : Int)) &&
      (cur_im * (st.den : Int) == st.cur_im * (cur_den : Int)) &&
      checkDiskStepZ st &&
      checkDiskLinksZ st.nxt_re st.nxt_im st.den rest

/-- Full cleared-denominator Stage-1 disk chain verification (`rfl`).
    Allows `steps = []` strictly when `(start_re / start_den, start_im / start_den) = (1, 0)`
    (enforced by `checkDiskLinksZ`), covering certified rank-1 / high-gap seeds that start at target `1`. -/
def checkDiskChainZ (start_re start_im : Int) (start_den : Nat) (steps : List DiskStepZ) : Bool :=
  (0 < start_den) && decide (0 < start_re) && (start_im == 0) &&
  checkDiskLinksZ start_re start_im start_den steps

-- ============================================================================
-- 4. Depth-`O(log M)` Balanced Trees & Pure-`Nat` Kronecker + SWAR Core
-- ============================================================================

/-- Balanced binary tree of `(w_packed, q_m)` pairs for `VR_half` vectors.
    Depth `⌈log₂ M⌉` (= 11 at `s = 11`) eliminates deep `List.rec` stacks and
    enables direct `O(M)` tree packing with zero `List.reverse` allocations. -/
inductive VRQTree where
  | L (w q : Nat)
  | N (leftSize : Nat) (l r : VRQTree)
  deriving DecidableEq, Repr

/-- Exact leaf count of a `VRQTree`. -/
def VRQTree.size : VRQTree → Nat
  | .L _ _ => 1
  | .N _ l r => l.size + r.size

/-- Verify that every internal `.N leftSize l r` stores `leftSize = l.size`. -/
def VRQTree.wellSized : VRQTree → Bool
  | .L _ _ => true
  | .N n l r => (n == l.size) && l.wellSized && r.wellSized

/-- `O(log M)` indexed lookup `(w_m, q_m)` in a well-sized `VRQTree`. -/
def VRQTree.get? : VRQTree → Nat → Option (Nat × Nat)
  | .L w q, 0 => some (w, q)
  | .L _ _, _ + 1 => none
  | .N n l r, idx => if idx < n then l.get? idx else r.get? (idx - n)

/-- Flatten a `VRQTree` to a list (for mathematical statements in `CertChecker`). -/
def VRQTree.toList : VRQTree → List (Nat × Nat)
  | .L w q => [(w, q)]
  | .N _ l r => l.toList ++ r.toList

/-- Compact per-coset witness for SWAR verification. -/
structure CosetWitnessSWAR where
  a_idx : Nat
  v_packed : Nat
  d_num : Nat
  g_num : Nat
  anti_opt : Option (Nat × Bool)
  deriving DecidableEq, Repr

/-- Balanced binary tree of coset witnesses (depth `≤ 8` per 128-coset shard). -/
inductive CWTree where
  | L (cw : CosetWitnessSWAR)
  | N (l r : CWTree)
  deriving DecidableEq, Repr

/-- Flatten a `CWTree` to a list (for mathematical statements in `CertChecker`). -/
def CWTree.toList : CWTree → List CosetWitnessSWAR
  | .L cw => [cw]
  | .N l r => l.toList ++ r.toList

/-- Unsigned coordinate `i` extracted from a `b_bits`-per-coordinate bit-packed `Nat`. -/
def unpackShift (b_bits word i : Nat) : Nat :=
  Nat.land (Nat.shiftRight word (Nat.mul i b_bits)) (Nat.sub (Nat.shiftLeft 1 b_bits) 1)

/-- Signed integer coordinate `i` from a bit-packed `Nat` with bias `C_off`. -/
def unpackCoord (b_bits C_off word i : Nat) : Int :=
  (unpackShift b_bits word i : Int) - (C_off : Int)

/-- Pack `n` non-negative coordinates `f 0, ..., f (n - 1)` at bit stride `W`. -/
def packVecLoop (W : Nat) (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | i + 1 => Nat.add (packVecLoop W f i) (Nat.shiftLeft (f i) (Nat.mul i W))

/-- Reversed vector packer `∑_{j < s} f (s - 1 - j) * 2^(j * W)`. -/
def packVecRev (s W : Nat) (f : Nat → Nat) : Nat :=
  packVecLoop W (fun j => f (Nat.sub (Nat.sub s 1) j)) s

/-- Structural binary-doubling `∑_{m < M} 2^(m * step)` (zero `WellFounded.fix`). -/
def repOnesGo : Nat → Nat → Nat → Nat
  | 0, _, _ => 0
  | fuel + 1, step, M =>
    if M == 0 then 0
    else
      let half := M / 2
      let r := repOnesGo fuel step half
      let both := Nat.add r (Nat.shiftLeft r (Nat.mul half step))
      if M % 2 == 0 then both else Nat.add 1 (Nat.shiftLeft both step)

def repOnes (step M : Nat) : Nat :=
  repOnesGo 21 step M

/-- Pack `n` shifted rows of `Y_sh` (row-major `List Nat`) at Kronecker stride `step_y`. -/
def packYMatGo (s W_y step_y : Nat) (Y_sh : List Nat) : Nat → Nat
  | 0 => 0
  | i + 1 =>
    let row := packVecLoop W_y (fun j => Y_sh.getD (Nat.add (Nat.mul i s) j) 0) s
    Nat.add (packYMatGo s W_y step_y Y_sh i) (Nat.shiftLeft row (Nat.mul i step_y))

/-- Pack `s` shifted rows of `Y_sh` (row-major `List Nat`) at Kronecker stride `(2s - 1) * W_y`. -/
def packYMat (s W_y : Nat) (Y_sh : List Nat) : Nat :=
  packYMatGo s W_y (Nat.mul (Nat.sub (Nat.mul 2 s) 1) W_y) Y_sh s

/-- Pack `U_pack` directly from a balanced `VRQTree` in depth `O(log M)` (pure GMP `Nat`). -/
def packUFromTree (s b_u W : Nat) : VRQTree → Nat
  | .L w _ => packVecLoop W (fun i => unpackShift b_u w i) s
  | .N n l r =>
    let step := Nat.mul (Nat.sub (Nat.mul 2 s) 1) W
    Nat.add (packUFromTree s b_u W l)
      (Nat.shiftLeft (packUFromTree s b_u W r) (Nat.mul n step))

/-- Pack `U_base_pack` (before `<<< midOff`) directly from a balanced `VRQTree`. -/
def packUBaseFromTree (s b_u W C_y_global : Nat) : VRQTree → Nat
  | .L w q =>
    Nat.add q (Nat.mul C_y_global (sumRangeNat s (fun i => unpackShift b_u w i)))
  | .N n l r =>
    let step := Nat.mul (Nat.sub (Nat.mul 2 s) 1) W
    Nat.add (packUBaseFromTree s b_u W C_y_global l)
      (Nat.shiftLeft (packUBaseFromTree s b_u W C_y_global r) (Nat.mul n step))

/-- Pack `L_base_pack` (before `<<< midOff`) directly from a balanced `VRQTree`. -/
def packLBaseFromTree (s b_u W Q_max C_y_global : Nat) : VRQTree → Nat
  | .L w q =>
    Nat.add (Nat.sub Q_max q) (Nat.mul C_y_global (sumRangeNat s (fun i => unpackShift b_u w i)))
  | .N n l r =>
    let step := Nat.mul (Nat.sub (Nat.mul 2 s) 1) W
    Nat.add (packLBaseFromTree s b_u W Q_max C_y_global l)
      (Nat.shiftLeft (packLBaseFromTree s b_u W Q_max C_y_global r) (Nat.mul n step))

/-- Pure-`Nat` single-vector deficit for `q = D_t * (uᵀ Y_Z u)` (for symmetric `Y_Z = Y_sh - C_Y`),
    plus `q ≤ Q_max`, `uBase ≤ U_base_max`, `lBase ≤ L_base_max`.
    Returns `0` iff all four conditions hold — zero `Bool.and` / `Nat.ble` inside the tree! -/
def checkQLeafDeficit (s D_t b_u C_u C_Y W_y Q_max U_base_max L_base_max C_y_global : Nat)
    (Y_pack : Nat) (rowSumsY : List Nat) (sumAllY : Nat) (w q : Nat) : Nat :=
  let step_y := Nat.mul (Nat.sub (Nat.mul 2 s) 1) W_y
  let mid_y := Nat.mul (Nat.sub s 1) W_y
  let mask_y := Nat.sub (Nat.shiftLeft 1 W_y) 1
  let xsh := fun i => unpackShift b_u w i
  let sumU := sumRangeNat s xsh
  let xRev := packVecRev s W_y xsh
  let P := Nat.mul Y_pack xRev
  let dotY := sumRangeNat s (fun i =>
    let lane := Nat.land (Nat.shiftRight P (Nat.add (Nat.mul i step_y) mid_y)) mask_y
    Nat.mul (xsh i) lane)
  let dotR := sumRangeNat s (fun i => Nat.mul (xsh i) (rowSumsY.getD i 0))
  let cu2 := Nat.mul C_u C_u
  let pos := Nat.add (Nat.add dotY (Nat.mul cu2 sumAllY))
    (Nat.mul (Nat.mul (Nat.mul (Nat.mul 2 s) C_u) C_Y) sumU)
  let neg := Nat.add (Nat.add (Nat.mul (Nat.mul 2 C_u) dotR) (Nat.mul C_Y (Nat.mul sumU sumU)))
    (Nat.mul (Nat.mul (Nat.mul s s) C_Y) cu2)
  let lhs := Nat.add (Nat.mul D_t neg) q
  let rhs := Nat.mul D_t pos
  let uB := Nat.add q (Nat.mul C_y_global sumU)
  let lB := Nat.add (Nat.sub Q_max q) (Nat.mul C_y_global sumU)
  Nat.add (Nat.add (Nat.sub lhs rhs) (Nat.sub rhs lhs))
    (Nat.add (Nat.sub q Q_max) (Nat.add (Nat.sub uB U_base_max) (Nat.sub lB L_base_max)))

/-- Pure-`Nat` single-vector check (`checkQLeafDeficit = 0`). -/
def checkQLeaf (s D_t b_u C_u C_Y W_y Q_max U_base_max L_base_max C_y_global : Nat)
    (Y_pack : Nat) (rowSumsY : List Nat) (sumAllY : Nat) (w q : Nat) : Bool :=
  Nat.beq (checkQLeafDeficit s D_t b_u C_u C_Y W_y Q_max U_base_max L_base_max C_y_global
    Y_pack rowSumsY sumAllY w q) 0

/-- Sum `checkQLeafDeficit` across an entire `VRQTree` (`0` iff every leaf passes!). -/
def checkQTreeDeficit (s D_t b_u C_u C_Y W_y Q_max U_base_max L_base_max C_y_global : Nat)
    (Y_pack : Nat) (rowSumsY : List Nat) (sumAllY : Nat) : VRQTree → Nat
  | .L w q =>
    checkQLeafDeficit s D_t b_u C_u C_Y W_y Q_max U_base_max L_base_max C_y_global
      Y_pack rowSumsY sumAllY w q
  | .N _ l r =>
    Nat.add
      (checkQTreeDeficit s D_t b_u C_u C_Y W_y Q_max U_base_max L_base_max C_y_global
        Y_pack rowSumsY sumAllY l)
      (checkQTreeDeficit s D_t b_u C_u C_Y W_y Q_max U_base_max L_base_max C_y_global
        Y_pack rowSumsY sumAllY r)

/-- Verify every leaf `(w, q)` in a `VRQTree` via ONE top-level `Nat.beq ... 0` (zero `Bool.and`!). -/
def checkQTree (s D_t b_u C_u C_Y W_y Q_max U_base_max L_base_max C_y_global : Nat)
    (Y_pack : Nat) (rowSumsY : List Nat) (sumAllY : Nat) (vrq : VRQTree) : Bool :=
  Nat.beq (checkQTreeDeficit s D_t b_u C_u C_Y W_y Q_max U_base_max L_base_max C_y_global
    Y_pack rowSumsY sumAllY vrq) 0

/-- Per-slot scalar header validator (everything except `checkQTree`, so `checkQTree` can be
    sharded across subtrees at `s >= 13`). -/
def checkSlotMeta (s D_Y D_t b_u _C_u b_v C_v C_Y Y_entry_max C_w_global W_y W : Nat)
    (Y_Z t_Z : List Int) (Y_sh rowSumsY t_off : List Nat) (sumAllY : Nat)
    (Y_pack : Nat) (vrq : VRQTree) : Bool :=
  let M := vrq.size
  let U_max := Nat.shiftLeft 1 b_u
  let W_max := Nat.add (Nat.mul D_t (Nat.shiftLeft 1 b_v))
    (t_off.foldl max 0)
  (1 ≤ s) && (s ≤ Nat.shiftLeft 1 20) && (0 < D_Y) && (0 < D_t) &&
  (1 ≤ b_u) && (1 ≤ b_v) && (1 ≤ W_y) && (2 ≤ W) &&
  (0 < M) && (M ≤ Nat.shiftLeft 1 20) &&
  (Y_Z.length == s * s) && (Y_sh.length == s * s) &&
  (rowSumsY.length == s) && (t_Z.length == s) && (t_off.length == s) &&
  (Nat.mul (Nat.mul s Y_entry_max) U_max < Nat.shiftLeft 1 W_y) &&
  (Nat.mul (Nat.mul s Y_entry_max) W_max < Nat.shiftLeft 1 W_y) &&
  allRange s (fun i =>
    allRange s (fun j =>
      let idx := i * s + j
      let ysh := Y_sh.getD idx 0
      ((ysh : Int) == Y_Z.getD idx 0 + (C_Y : Int)) &&
      Nat.ble ysh Y_entry_max)) &&
  allRange s (fun i =>
    Nat.beq (rowSumsY.getD i 0) (sumRangeNat s (fun j => Y_sh.getD (i * s + j) 0))) &&
  Nat.beq sumAllY (sumRangeNat s (fun i => rowSumsY.getD i 0)) &&
  allRange s (fun i =>
    ((t_off.getD i 0 : Int) + ((Nat.mul D_t C_v : Nat) : Int) + 2 * t_Z.getD i 0 == (C_w_global : Int))) &&
  Nat.beq Y_pack (packYMat s W_y Y_sh) &&
  vrq.wellSized

/-- Master per-slot header & `VRQTree` validator (`checkSlotMeta && checkQTree`). -/
def checkSlotHeader (s D_Y D_t b_u C_u b_v C_v C_Y Y_entry_max C_w_global W_y W
    Q_max U_base_max L_base_max C_y_global : Nat)
    (Y_Z t_Z : List Int) (Y_sh rowSumsY t_off : List Nat) (sumAllY : Nat)
    (Y_pack : Nat) (vrq : VRQTree) : Bool :=
  checkSlotMeta s D_Y D_t b_u C_u b_v C_v C_Y Y_entry_max C_w_global W_y W
    Y_Z t_Z Y_sh rowSumsY t_off sumAllY Y_pack vrq &&
  checkQTree s D_t b_u C_u C_Y W_y Q_max U_base_max L_base_max C_y_global
    Y_pack rowSumsY sumAllY vrq

/-- Per-coset pure-`Nat` scalar metadata check (parity, `g_num ≤ Q_max` with `0 < g_num` when
    `strictGap = true`, exact `y_a = Y_Z * W_a` non-underflow, exact `W_aᵀ Y_Z W_a = d_num`,
    SWAR guard-bit no-overflow bounds, and optional antipodal witness in block `[m_off, m_off + vrq.size)`). -/
def checkCosetMeta (s D_t b_u C_u b_v C_v C_Y C_w_global W_y W
    Q_max U_base_max L_base_max C_y_global : Nat)
    (Y_pack : Nat) (rowSumsY t_off : List Nat) (vrq : VRQTree) (m_off : Nat)
    (checkAnti strictGap : Bool)
    (cw : CosetWitnessSWAR) : Bool :=
  let step_y := Nat.mul (Nat.sub (Nat.mul 2 s) 1) W_y
  let mid_y := Nat.mul (Nat.sub s 1) W_y
  let mask_y := Nat.sub (Nat.shiftLeft 1 W_y) 1
  let H := Nat.shiftLeft 1 (Nat.sub W 1)
  -- 1. Gap bound (`0 < g_num` iff `strictGap`) & exact coset parity (pure Nat)
  let okPar := (!strictGap || decide (0 < cw.g_num)) && Nat.ble cw.g_num Q_max &&
    allRange s (fun i =>
      Nat.beq (Nat.mod (Nat.add (unpackShift b_v cw.v_packed i) C_v) 2)
        (Nat.mod (Nat.shiftRight cw.a_idx i) 2))
  -- 2. Shifted `W_a[i] + C_w = D_t * v_sh[i] + t_off[i]` & ONE Kronecker `Y_pack * wRev`
  let wSh := fun i => Nat.add (Nat.mul D_t (unpackShift b_v cw.v_packed i)) (t_off.getD i 0)
  let sumW := sumRangeNat s wSh
  let wRev := packVecRev s W_y wSh
  let P_y := Nat.mul Y_pack wRev
  let cShift := Nat.add (Nat.mul (Nat.mul s C_Y) C_w_global) C_y_global
  let cSub := Nat.mul C_Y sumW
  -- Verify no underflow in `ySh[i] = y_a[i] + C_y_global ≥ 0`
  let okYsh := allRange s (fun i =>
    let lane := Nat.land (Nat.shiftRight P_y (Nat.add (Nat.mul i step_y) mid_y)) mask_y
    Nat.ble (Nat.add cSub (Nat.mul C_w_global (rowSumsY.getD i 0))) (Nat.add lane cShift))
  let ySh := fun i =>
    let lane := Nat.land (Nat.shiftRight P_y (Nat.add (Nat.mul i step_y) mid_y)) mask_y
    Nat.sub (Nat.add lane cShift) (Nat.add cSub (Nat.mul C_w_global (rowSumsY.getD i 0)))
  let sumY := sumRangeNat s ySh
  let dotWY := sumRangeNat s (fun i => Nat.mul (wSh i) (ySh i))
  -- Exact `W_aᵀ Y_Z W_a = d_num` in pure Nat:
  -- `W_aᵀ y_a = (wShᵀ ySh + s C_w C_y) - (C_y sumW + C_w sumY)`
  let okD := Nat.beq
    (Nat.add cw.d_num (Nat.add (Nat.mul C_y_global sumW) (Nat.mul C_w_global sumY)))
    (Nat.add dotWY (Nat.mul (Nat.mul s C_w_global) C_y_global))
  -- 3. SWAR no-overflow bounds (`< H = 2^(W-1)`)
  let Y_a_max := maxRangeNat s ySh
  let c_D := Nat.add Q_max (Nat.mul (Nat.mul s C_u) C_y_global)
  let c_hi := Nat.add (Nat.sub Q_max cw.g_num) (Nat.mul C_u sumY)
  let c_lo := Nat.add (Nat.mul C_u sumY) cw.g_num
  let U_max := Nat.shiftLeft 1 b_u
  let okNoOv :=
    (Nat.add (Nat.mul (Nat.mul s U_max) Y_a_max) c_D < H) &&
    (Nat.add (Nat.add U_base_max c_hi) cw.g_num < H) &&
    (Nat.add L_base_max c_lo < H)
  -- 4. Optional antipodal witness `(m_anti, isPos)` when `m_anti ∈ [m_off, m_off + vrq.size)`
  let okAnti := match checkAnti, cw.anti_opt with
    | true, some (m_anti, isPos) =>
      if (m_off ≤ m_anti) && (m_anti < m_off + vrq.size) then
        match vrq.get? (m_anti - m_off) with
        | none => false
        | some (u_word, _) =>
          allRange s (fun i =>
            let ush := unpackShift b_u u_word i
            let vsh := unpackShift b_v cw.v_packed i
            if isPos then
              Nat.beq (Nat.add vsh C_u) (Nat.add ush C_v)
            else
              Nat.beq (Nat.add vsh ush) (Nat.add C_v C_u))
      else true
    | _, _ => true
  okPar && okYsh && okD && okNoOv && okAnti

/-- Verify scalar metadata across an entire `CWTree` shard. -/
def checkCWTreeMeta (s D_t b_u C_u b_v C_v C_Y C_w_global W_y W
    Q_max U_base_max L_base_max C_y_global : Nat)
    (Y_pack : Nat) (rowSumsY t_off : List Nat) (vrq : VRQTree) (m_off : Nat)
    (checkAnti strictGap : Bool) :
    CWTree → Bool
  | .L cw =>
    checkCosetMeta s D_t b_u C_u b_v C_v C_Y C_w_global W_y W
      Q_max U_base_max L_base_max C_y_global Y_pack rowSumsY t_off vrq m_off checkAnti strictGap cw
  | .N l r =>
    checkCWTreeMeta s D_t b_u C_u b_v C_v C_Y C_w_global W_y W
      Q_max U_base_max L_base_max C_y_global Y_pack rowSumsY t_off vrq m_off checkAnti strictGap l &&
    checkCWTreeMeta s D_t b_u C_u b_v C_v C_Y C_w_global W_y W
      Q_max U_base_max L_base_max C_y_global Y_pack rowSumsY t_off vrq m_off checkAnti strictGap r

/-- Antipodal lane shift helper for `okHi` (`isPos = true`) within VR block `[m_off, m_off + M_blk)`. -/
def antiHiAdj (step midOff g m_off M_blk : Nat) (checkAnti : Bool) : Option (Nat × Bool) → Nat
  | some (m, true) =>
    if checkAnti && (m_off ≤ m) && (m < m_off + M_blk) then
      Nat.shiftLeft g (Nat.add (Nat.mul (Nat.sub m m_off) step) midOff)
    else 0
  | _ => 0

/-- Antipodal lane shift helper for `okLo` (`isPos = false`) within VR block `[m_off, m_off + M_blk)`. -/
def antiLoAdj (step midOff g m_off M_blk : Nat) (checkAnti : Bool) : Option (Nat × Bool) → Nat
  | some (m, false) =>
    if checkAnti && (m_off ≤ m) && (m < m_off + M_blk) then
      Nat.shiftLeft g (Nat.add (Nat.mul (Nat.sub m m_off) step) midOff)
    else 0
  | _ => 0

/-- Single-coset SWAR guard-bit mask (`Nat`): equals `hiBitMask` iff ALL `2 * M_blk`
    pairwise Voronoi inequalities (`+u` and `-u`) in VR block `[m_off, m_off + M_blk)` hold! -/
def checkCosetSWARMask (s D_t C_u b_v C_Y C_w_global W_y W Q_max C_y_global : Nat)
    (Y_pack U_pack U_base_pack L_base_pack slotOnes slotMask hiBitMask : Nat)
    (rowSumsY t_off : List Nat) (m_off M_blk : Nat) (checkAnti : Bool)
    (cw : CosetWitnessSWAR) : Nat :=
  let step_y := Nat.mul (Nat.sub (Nat.mul 2 s) 1) W_y
  let mid_y := Nat.mul (Nat.sub s 1) W_y
  let mask_y := Nat.sub (Nat.shiftLeft 1 W_y) 1
  let step := Nat.mul (Nat.sub (Nat.mul 2 s) 1) W
  let midOff := Nat.mul (Nat.sub s 1) W
  let wSh := fun i => Nat.add (Nat.mul D_t (unpackShift b_v cw.v_packed i)) (t_off.getD i 0)
  let sumW := sumRangeNat s wSh
  let wRev := packVecRev s W_y wSh
  let P_y := Nat.mul Y_pack wRev
  let cShift := Nat.add (Nat.mul (Nat.mul s C_Y) C_w_global) C_y_global
  let cSub := Nat.mul C_Y sumW
  let ySh := fun i =>
    let lane := Nat.land (Nat.shiftRight P_y (Nat.add (Nat.mul i step_y) mid_y)) mask_y
    Nat.sub (Nat.add lane cShift) (Nat.add cSub (Nat.mul C_w_global (rowSumsY.getD i 0)))
  let sumY := sumRangeNat s ySh
  let yRev := packVecRev s W ySh
  let D_a := Nat.land (Nat.mul U_pack yRev) slotMask
  let c_D := Nat.add Q_max (Nat.mul (Nat.mul s C_u) C_y_global)
  let D_a' := Nat.add D_a (Nat.mul c_D slotOnes)
  let c_hi := Nat.add (Nat.sub Q_max cw.g_num) (Nat.mul C_u sumY)
  let c_lo := Nat.add (Nat.mul C_u sumY) cw.g_num
  let U_a := Nat.add (Nat.add (Nat.add U_base_pack (Nat.mul c_hi slotOnes))
    (antiHiAdj step midOff cw.g_num m_off M_blk checkAnti cw.anti_opt)) hiBitMask
  let L_a := Nat.sub (Nat.add L_base_pack (Nat.mul c_lo slotOnes))
    (antiLoAdj step midOff cw.g_num m_off M_blk checkAnti cw.anti_opt)
  Nat.land (Nat.land (Nat.sub U_a D_a') (Nat.sub (Nat.add D_a' hiBitMask) L_a)) hiBitMask

/-- Fold `Nat.land` over an entire `CWTree` shard: equals `hiBitMask` iff EVERY coset
    in the shard passes ALL `2 * M_blk` SWAR inequalities simultaneously! -/
def checkCWTreeSWARMask (s D_t C_u b_v C_Y C_w_global W_y W Q_max C_y_global : Nat)
    (Y_pack U_pack U_base_pack L_base_pack slotOnes slotMask hiBitMask : Nat)
    (rowSumsY t_off : List Nat) (m_off M_blk : Nat) (checkAnti : Bool) : CWTree → Nat
  | .L cw =>
    checkCosetSWARMask s D_t C_u b_v C_Y C_w_global W_y W Q_max C_y_global
      Y_pack U_pack U_base_pack L_base_pack slotOnes slotMask hiBitMask
      rowSumsY t_off m_off M_blk checkAnti cw
  | .N l r =>
    Nat.land
      (checkCWTreeSWARMask s D_t C_u b_v C_Y C_w_global W_y W Q_max C_y_global
        Y_pack U_pack U_base_pack L_base_pack slotOnes slotMask hiBitMask
        rowSumsY t_off m_off M_blk checkAnti l)
      (checkCWTreeSWARMask s D_t C_u b_v C_Y C_w_global W_y W Q_max C_y_global
        Y_pack U_pack U_base_pack L_base_pack slotOnes slotMask hiBitMask
        rowSumsY t_off m_off M_blk checkAnti r)

/-- Zero-Mathlib tree combiner for `checkQTree` (implicit parameters for `O(1)` elaboration). -/
theorem checkQTree_node {s D_t b_u C_u C_Y W_y Q_max U_base_max L_base_max C_y_global : Nat}
    {Y_pack : Nat} {rowSumsY : List Nat} {sumAllY n : Nat} {l r : VRQTree}
    (hl : checkQTree s D_t b_u C_u C_Y W_y Q_max U_base_max L_base_max C_y_global
      Y_pack rowSumsY sumAllY l = true)
    (hr : checkQTree s D_t b_u C_u C_Y W_y Q_max U_base_max L_base_max C_y_global
      Y_pack rowSumsY sumAllY r = true) :
    checkQTree s D_t b_u C_u C_Y W_y Q_max U_base_max L_base_max C_y_global
      Y_pack rowSumsY sumAllY (.N n l r) = true := by
  have h1 : checkQTreeDeficit s D_t b_u C_u C_Y W_y Q_max U_base_max L_base_max C_y_global
      Y_pack rowSumsY sumAllY l = 0 := Nat.eq_of_beq_eq_true hl
  have h2 : checkQTreeDeficit s D_t b_u C_u C_Y W_y Q_max U_base_max L_base_max C_y_global
      Y_pack rowSumsY sumAllY r = 0 := Nat.eq_of_beq_eq_true hr
  show Nat.beq (Nat.add (checkQTreeDeficit _ _ _ _ _ _ _ _ _ _ _ _ _ l)
    (checkQTreeDeficit _ _ _ _ _ _ _ _ _ _ _ _ _ r)) 0 = true
  rw [h1, h2]
  rfl

/-- Zero-Mathlib tree combiner for `checkCWTreeMeta`. -/
theorem checkCWTreeMeta_node {s D_t b_u C_u b_v C_v C_Y C_w_global W_y W
    Q_max U_base_max L_base_max C_y_global : Nat}
    {Y_pack : Nat} {rowSumsY t_off : List Nat} {vrq : VRQTree} {m_off : Nat}
    {checkAnti strictGap : Bool}
    {l r : CWTree}
    (hl : checkCWTreeMeta s D_t b_u C_u b_v C_v C_Y C_w_global W_y W
      Q_max U_base_max L_base_max C_y_global Y_pack rowSumsY t_off vrq m_off checkAnti strictGap l = true)
    (hr : checkCWTreeMeta s D_t b_u C_u b_v C_v C_Y C_w_global W_y W
      Q_max U_base_max L_base_max C_y_global Y_pack rowSumsY t_off vrq m_off checkAnti strictGap r = true) :
    checkCWTreeMeta s D_t b_u C_u b_v C_v C_Y C_w_global W_y W
      Q_max U_base_max L_base_max C_y_global Y_pack rowSumsY t_off vrq m_off checkAnti strictGap (.N l r) = true := by
  show (checkCWTreeMeta _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ l &&
    checkCWTreeMeta _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ r) = true
  rw [hl, hr]
  rfl

/-- Zero-Mathlib tree combiner for `checkCWTreeSWARMask`. -/
theorem checkCWTreeSWARMask_node {s D_t C_u b_v C_Y C_w_global W_y W Q_max C_y_global : Nat}
    {Y_pack U_pack U_base_pack L_base_pack slotOnes slotMask hiBitMask : Nat}
    {rowSumsY t_off : List Nat} {m_off M_blk : Nat} {checkAnti : Bool} {l r : CWTree}
    (hl : Nat.beq (checkCWTreeSWARMask s D_t C_u b_v C_Y C_w_global W_y W Q_max C_y_global
      Y_pack U_pack U_base_pack L_base_pack slotOnes slotMask hiBitMask
      rowSumsY t_off m_off M_blk checkAnti l) hiBitMask = true)
    (hr : Nat.beq (checkCWTreeSWARMask s D_t C_u b_v C_Y C_w_global W_y W Q_max C_y_global
      Y_pack U_pack U_base_pack L_base_pack slotOnes slotMask hiBitMask
      rowSumsY t_off m_off M_blk checkAnti r) hiBitMask = true) :
    Nat.beq (checkCWTreeSWARMask s D_t C_u b_v C_Y C_w_global W_y W Q_max C_y_global
      Y_pack U_pack U_base_pack L_base_pack slotOnes slotMask hiBitMask
      rowSumsY t_off m_off M_blk checkAnti (.N l r)) hiBitMask = true := by
  have h1 : checkCWTreeSWARMask s D_t C_u b_v C_Y C_w_global W_y W Q_max C_y_global
      Y_pack U_pack U_base_pack L_base_pack slotOnes slotMask hiBitMask
      rowSumsY t_off m_off M_blk checkAnti l = hiBitMask := Nat.eq_of_beq_eq_true hl
  have h2 : checkCWTreeSWARMask s D_t C_u b_v C_Y C_w_global W_y W Q_max C_y_global
      Y_pack U_pack U_base_pack L_base_pack slotOnes slotMask hiBitMask
      rowSumsY t_off m_off M_blk checkAnti r = hiBitMask := Nat.eq_of_beq_eq_true hr
  show Nat.beq (Nat.land (checkCWTreeSWARMask _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ l)
    (checkCWTreeSWARMask _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ r)) hiBitMask = true
  rw [h1, h2]
  change Nat.beq (hiBitMask &&& hiBitMask) hiBitMask = true
  rw [Nat.and_self]
  exact Nat.beq_refl hiBitMask

end CertKernel
