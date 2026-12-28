import LostCities.SignalPractical

/-! Mixed replacements. Randomizing the first action and follow-up
cannot create strict dominance at a seated saddle if every replacement
uses a different public signal. For the stop continuation this also
holds without any restriction on the signal. -/
noncomputable section
open scoped Classical
namespace LostCities.Finish.Signal
open Counts LastTurn Budget Redundancy

def mixed (b : Board) (s : Bool → Starts) (c : ℤ) (n : ℕ) (a : Move)
    (x : Plan) (allowed : Move → Prop) : Prop :=
  ∃ μ : MatrixGame.Mix (Move × Plan),
    (∀ q, 0 < μ.val q → legal b q.1 = true ∧ allowed q.1) ∧
    ∀ y, (duel b s c n a x y : ℝ) <
      avg μ (fun q => (duel b s c n q.1 q.2 y : ℝ))

variable (b : Board) (s : Bool → Starts) (c : ℤ) (n : ℕ) (a : Move)
  (x : Plan) (allowed : Move → Prop)

private theorem pure_lottery (z : Move) (w : Plan) (hz : legal b z = true)
    (ok : allowed z) (h : ∀ y, duel b s c n a x y + 1 ≤ duel b s c n z w y) :
    mixed b s c n a x allowed := by
  let μ : MatrixGame.Mix (Move × Plan) := ⟨Pi.single (z,w) 1,single_mem_stdSimplex ℝ _⟩
  refine ⟨μ,fun q hq => ?_,fun y => ?_⟩
  · by_cases eq : q = (z,w)
    · subst q; exact ⟨hz,ok⟩
    · simp [μ,Pi.single_eq_of_ne eq] at hq
  · have lt : duel b s c n a x y < duel b s c n z w y := h y
    have eq (f : Move × Plan → ℝ) : avg μ f = f (z,w) := by
      unfold avg
      rw [Finset.sum_eq_single (z,w)]
      · simp [μ]
      · intro q _ ne
        simp [μ,Pi.single_eq_of_ne ne]
      · simp
    rw [eq]
    exact_mod_cast lt

private theorem refute (y : Plan)
    (cap : ∀ z, legal b z = true → allowed z → ∀ w,
      duel b s c n z w y ≤ duel b s c n a x y) :
    ¬mixed b s c n a x allowed := by
  rintro ⟨μ,hμ,h⟩
  apply (h y).not_ge
  calc
    _ ≤ ∑ q, μ.val q * (duel b s c n a x y : ℝ) := by
      apply Finset.sum_le_sum
      intro q _
      rcases (μ.property.1 q).eq_or_lt with zero|pos
      · simp [← zero]
      · obtain ⟨hl,ok⟩ := hμ q pos
        exact mul_le_mul_of_nonneg_left (by dsimp only; exact_mod_cast cap _ hl ok q.2) pos.le
    _ = _ := by rw [← Finset.sum_mul,μ.property.2,one_mul]

theorem mixed_other_iff (hn : n+1 < 400) (ha : legal b a = true) (h : limit b n a)
    (v : ℤ) (hv : saddle b s c n v) :
    mixed b s c n a x (fun z => event b a ≠ event b z) ↔ dominates b s c n a x 1 := by
  constructor
  · intro lottery
    rw [classify b s c n a hn ha h x 1 (by decide) v hv]
    intro y
    by_contra! loss
    obtain ⟨u,hu⟩ := hv.2
    let r := branch (turn (n+1)) (event b a) y u
    apply refute b s c n a x _ r _ lottery
    intro z hz ne w
    obtain ⟨h₁,h₂⟩ := split_reply b s c _ a z hn ne y u
    have eq₁ : duel b s c n a x r = duel b s c n a x y := h₁ x
    have eq₂ : duel b s c n z w r = duel b s c n z w u := h₂ w
    rw [eq₁,eq₂]
    exact (hu z hz w).trans (by omega)
  · rintro ⟨z,w,hz,hw⟩
    refine pure_lottery b s c n a x _ z w hz ?_ hw
    intro e
    have q := hw stop
    rw [same_ends b s c n a z ha hz e h x w] at q
    omega


theorem fee_same (live : b.stock ≠ []) (z m : Move) (ha : legal b a = true)
    (hz : legal b z = true) (he : event b a = event b z) :
    fee b n a m = fee b n z m := by
  have eq := after_eq b n a z ha hz he
  simp only [fee,eq]
  split
  · rfl
  · rename_i h
    have h₁ : (step b 2 (turn (n+1)) a).stock ≠ [] := by simpa using h
    have h₂ : (step b 2 (turn (n+1)) z).stock ≠ [] := eq ▸ h₁
    rw [preserved b a _ live h₁ _ rfl,preserved b z _ live h₂ _ rfl]

theorem mixed_stop_iff (hn : n+1 < 400) (live : b.stock ≠ [])
    (ha : legal b a = true) (h : limit b n a) (v : ℤ) (hv : saddle b s c n v) :
    mixed b s c n a stop (fun _ => True) ↔ dominates b s c n a stop 1 := by
  constructor
  · intro lottery
    rw [test b s c n a hn ha h 1 (by decide) v hv]
    intro m
    by_contra! loss
    obtain ⟨u,hu⟩ := hv.2
    let y : Plan := fun _ => cash m
    let r := branch (turn (n+1)) (event b a) y u
    apply refute b s c n a stop _ r _ lottery
    intro z hz _ w
    have eq : duel b s c n a stop r = duel b s c n a stop y :=
      agree b s c _ a hn stop _ _ (fun i hi => by simp [r,branch,hi])
    rw [eq]
    unfold y
    rw [offer b s c n a h]
    by_cases same : event b a = event b z
    · have eq' : duel b s c n z w r = duel b s c n z w (fun _ => cash m) :=
        agree b s c _ z hn w _ _ (fun i hi => by simp [r,y,branch,hi,same])
      have hz' : limit b n z := by
        unfold limit
        rw [after_eq b n a z ha hz same]
        exact h
      rw [eq',offer b s c n z hz',fee_same b n a live z m ha hz same]
      have g := (equal_signal ha hz same).2
      unfold gain at g
      omega
    · have eq' : duel b s c n z w r = duel b s c n z w u :=
        (split_reply b s c _ a z hn same y u).2 w
      rw [eq']
      exact (hu z hz w).trans (by omega)
  · rintro ⟨z,w,hz,hw⟩
    exact pure_lottery b s c n a stop _ z w hz trivial hw

end LostCities.Finish.Signal
