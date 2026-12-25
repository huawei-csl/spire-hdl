/- Structured-IR Lean library: what an emitted structured circuit refers to (`applyAt`, `pack`) and the seam
   lemmas that read a Bool→BitVec crossing back. Design-agnostic; design-family lemmas live in skill modules. -/
import SpireSemantics
open SpireSemantics
namespace Structured

/-- Apply the transform `f` to the sub-array starting at index `k` (elements `0..k-1` untouched). -/
def applyAt {α : Type _} : Nat → (List α → List α) → List α → List α
  | 0,     f, xs      => f xs
  | _+1,   _, []      => []
  | k+1,   f, x :: xs => x :: applyAt k f xs

theorem applyAt_id {α : Type _} (k : Nat) (xs : List α) : applyAt k id xs = xs := by
  induction k generalizing xs with
  | zero => rfl
  | succ k ih =>
    cases xs with
    | nil => rfl
    | cons x xs => simp [applyAt, ih xs]

def bit (b : Bool) : Nat := if b then 1 else 0

/-- A flat bit list, LSB first, as a number (Horner form). -/
def bitsToNat : List Bool → Nat
  | []      => 0
  | b :: bs => bit b + 2 * bitsToNat bs

/-- The Bool→BitVec crossing: a structured node consumed as a bitvector (adder operand, output port). -/
def pack (w : Nat) (bs : List Bool) : BitVec w := BitVec.ofNat w (bitsToNat bs)

/-- A flat list of `k`-bit words, element 0 lowest, as a number. -/
def wordsToNat (k : Nat) : List (BitVec k) → Nat
  | []      => 0
  | x :: xs => x.toNat + 2 ^ k * wordsToNat k xs

/-- A list of `k`-bit words consumed as one bitvector, element 0 in the low bits (as in `Concat`). -/
def packW (k w : Nat) (xs : List (BitVec k)) : BitVec w := BitVec.ofNat w (wordsToNat k xs)

/-- A `BitVec` accumulator that a step updates by `ofNat w (g acc.toNat k)` (the form word arithmetic in a step
    takes) is the exact `Nat` accumulator `g` as long as every intermediate value stays below `2 ^ w`: the `Nat`
    view of a fold that never overflows. -/
theorem foldl_ofNat_toNat {w : Nat} {ι : Type} (g : Nat → ι → Nat) :
    ∀ (ks : List ι) (a : Nat), a < 2 ^ w →
      (∀ i, i < ks.length → (ks.take (i + 1)).foldl g a < 2 ^ w) →
      (ks.foldl (fun acc k => BitVec.ofNat w (g acc.toNat k)) (BitVec.ofNat w a)).toNat = ks.foldl g a
  | [], a, ha, _ => by simp [BitVec.toNat_ofNat, Nat.mod_eq_of_lt ha]
  | k :: ks, a, ha, hb => by
    have h0 : g a k < 2 ^ w := by simpa using hb 0 (by simp)
    have e : BitVec.ofNat w (g (BitVec.ofNat w a).toNat k) = BitVec.ofNat w (g a k) := by
      simp [BitVec.toNat_ofNat, Nat.mod_eq_of_lt ha]
    simp only [List.foldl_cons, e]
    exact foldl_ofNat_toNat g ks (g a k) h0 (fun i hi => by simpa using hb (i + 1) (by simp; omega))

-- the tracer emits the totalised `headD default` / `tail` form; these make `default` concrete for `simp`
@[simp] theorem default_bool : (default : Bool) = false := rfl
@[simp] theorem default_list {α : Type _} : (default : List α) = [] := rfl


/-- A single bit crossing to a 1-bit bitvector and back. -/
theorem getLsbD_pack_one (b : Bool) : (pack 1 [b]).getLsbD 0 = b := by cases b <;> rfl

/-- The value of a packed bit list. -/
theorem toNat_pack (w : Nat) (bs : List Bool) : (pack w bs).toNat = bitsToNat bs % 2 ^ w := by
  simp [pack, BitVec.toNat_ofNat]

/-- A number below `2 ^ w` is the Horner sum of its `w` low bits. -/
theorem bitsToNat_testBit (w : Nat) : ∀ n, n < 2 ^ w → bitsToNat ((List.range w).map n.testBit) = n := by
  induction w with
  | zero => intro n h; simp at h; simp [h, bitsToNat]
  | succ w ih =>
    intro n h
    rw [List.range_succ_eq_map, List.map_cons, List.map_map]
    simp only [bitsToNat, Function.comp_def, Nat.testBit_succ, Nat.testBit_zero]
    have h2 : n < 2 ^ w * 2 := by rw [← Nat.pow_succ]; exact h
    rw [ih (n / 2) (by omega)]
    rcases Nat.mod_two_eq_zero_or_one n with h0 | h0 <;> simp [bit, h0] <;> omega

/-- A bitvector's value is the Horner sum of its bits, LSB first. -/
theorem toNat_bits {w : Nat} (a : BitVec w) : a.toNat = bitsToNat ((List.range w).map a.getLsbD) :=
  (bitsToNat_testBit w a.toNat a.isLt).symm

-- The bridge renders a bit as `(… : BitVec 1).getLsbD 0`; read Spire's 1-bit ops back as Bool.
theorem getLsbD_bitAnd1 (x y : BitVec 1) : (bitAnd 1 x y).getLsbD 0 = (x.getLsbD 0 && y.getLsbD 0) := by
  revert x y; decide
theorem getLsbD_bitXor1 (x y : BitVec 1) : (bitXor 1 x y).getLsbD 0 = xor (x.getLsbD 0) (y.getLsbD 0) := by
  revert x y; decide
theorem getLsbD_extractLsb'_one {w : Nat} (a : BitVec w) (k : Nat) :
    (a.extractLsb' k 1).getLsbD 0 = a.getLsbD k := by
  simp
theorem getLsbD_bitNot1 (x : BitVec 1) : (bitNot x).getLsbD 0 = !(x.getLsbD 0) := by
  revert x; decide
theorem getLsbD_ofNat1_one : (BitVec.ofNat 1 1).getLsbD 0 = true := rfl
theorem getLsbD_ofNat1_zero : (BitVec.ofNat 1 0).getLsbD 0 = false := rfl
end Structured
