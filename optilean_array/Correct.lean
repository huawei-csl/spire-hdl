import Bridge

open RouterArray
namespace MeshProof

abbrev model (X W : Matrices) := RouterArray.run R C X W

theorem refinement (X W : Matrices) (t : Nat) : states X W t = encode (model X W t) := by
  induction t with
  | zero => exact reset X W
  | succ t ih => rw [states, ih, advance_encode]; rfl

theorem yPort_expected (w : Model) (r : Fin 4) :
    yPort (expected w) r = w.g.yw r 3 := by
  match r with
  | 0 | 1 | 2 | 3 => rfl

theorem stored (X W : Matrices) (r c : Fin 4) (t : Nat) :
    delivered X W r c t = (model X W t).g.del r c := by
  induction t with
  | zero => rfl
  | succ t ih =>
    rw [delivered, ih, refinement, observe, yPort_expected]
    rfl

theorem done_expected (w : Model) (r c : Fin 4) :
    done (expected w) r c = (coreOut C w r c).done := by
  match r with
  | 0 | 1 | 2 | 3 =>
    match c with
    | 0 | 1 | 2 | 3 => rfl

theorem finished_iff (X W : Matrices) (r c : Fin 4) (t : Nat) :
    finished X W r c t ↔ DoneAt R C X W t r c := by
  unfold finished
  rw [refinement, observe, done_expected]
  rfl

-- The published theorem gives a prefix of delivered writes. For this core,
-- done is absorbing and there are no further writes, so the prefix is the final history.
theorem stopped (X W : Matrices) (r c t : Nat) (hd : DoneAt R C X W t r c) (u : Nat) (hu : t ≤ u) :
    DoneAt R C X W u r c ∧ (model X W u).acc r c = (model X W t).acc r c := by
  induction hu with
  | refl => exact ⟨hd, rfl⟩
  | @step u _ ih =>
    let w := model X W u
    let s := w.cs r c
    let i := coreIn w r c
    have h : (D63b6b55d79_Circuit.out s i).done = 1#1 := ih.1
    rw [V10Circuit.out_done] at h
    have hs : s.state = 4#3 := by
      split at h
      · assumption
      · contradiction
    constructor
    · change (D63b6b55d79_Circuit.out (D63b6b55d79_Circuit.next s i)
        (coreIn (model X W (u+1)) r c)).done = 1#1
      rw [V10Circuit.out_done, ite_eq_left (V10Circuit.done_state s i hs)]
    · have noWrite : (coreOut C w r c).wr_valid = 0#1 := by
        change (D63b6b55d79_Circuit.out s i).wr_valid = 0#1
        rw [V10Circuit.out_wr_valid, hs]
        simp
      change w.acc r c ++ (if (coreOut C w r c).wr_valid = 1#1 ∧ (w.st r c).full = 0#1
        then [((coreOut C w r c).wr_addr.toNat, (coreOut C w r c).wr_data)] else []) = _
      rw [noWrite, ite_eq_right (fun h => absurd h.1 (by decide)), List.append_nil]
      exact ih.2

theorem delivered_mono (X W : Matrices) (r c : Fin 4) {t u : Nat} (h : t ≤ u) :
    delivered X W r c t <+: delivered X W r c u := by
  induction h with
  | refl => exact ⟨[], by simp⟩
  | @step u _ ih =>
    rw [delivered]
    exact ih.trans ⟨_, rfl⟩

/-- Every tile in the generated Spire circuit finishes by cycle 888. Its first
    assertion of done starts a window of at most 28 cycles until every Y word is final. -/
theorem matmul (X W : Matrices) (r c : Fin 4) :
    ∃ t, t ≤ 888 ∧ finished X W r c t ∧ (∀ u, u < t → ¬ finished X W r c u) ∧
      (∀ u, t ≤ u → finished X W r c u) ∧ (∀ u, t + 28 ≤ u → result X W r c u) := by
  obtain ⟨t, bound, hd, first, words, flush, order⟩ := ArrayInstance.golden_array X W r c r.isLt c.isLt
  have stop := stopped X W r c t hd
  refine ⟨t, bound, (finished_iff ..).2 hd, fun u hu hu' => first u hu ((finished_iff ..).1 hu'),
    fun u hu => (finished_iff ..).2 (stop u hu).1, ?_⟩
  intro u hu a ha
  have lower : (model X W t).acc r c <+: delivered X W r c u := by
    apply List.IsPrefix.trans _ (delivered_mono X W r c hu)
    rw [stored]
    exact flush
  have upper : delivered X W r c u <+: (model X W t).acc r c := by
    rw [stored, ← (stop u (by omega)).2]
    exact order u
  have he := lower.eq_of_length (Nat.le_antisymm lower.length_le upper.length_le)
  rw [← he]
  exact words a ha

/-- A common deadline for all 16 independent 8×8 matrix products. -/
theorem array_bound (X W : Matrices) (r c : Fin 4) :
    finished X W r c 888 ∧ ∀ u, 916 ≤ u → result X W r c u := by
  obtain ⟨t, ht, _, _, sticky, correct⟩ := matmul X W r c
  exact ⟨sticky 888 ht, fun u hu => correct u (by omega)⟩

end MeshProof

theorem fullArray : MeshProof.Claim :=
  ⟨MeshProof.output_independent, fun X W r c => ⟨MeshProof.matmul X W r c, MeshProof.array_bound X W r c⟩⟩
