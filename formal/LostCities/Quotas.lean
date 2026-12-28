import LostCities.Selection

/-! Reduce the hidden-card criterion to at most 32 color subsets. If the
eligible-card quota is identical in every color, one scalar test suffices. -/
noncomputable section
open scoped Classical
namespace LostCities.Selection

def outside (E : Card → Prop) (S : Finset Color) : Finset Card :=
  Finset.univ.filter (fun c => E c ∧ color c ∉ S)

theorem coverage_iff (E : Card → Prop) (k : ℕ) :
    Coverage E k ↔ ∀ S : Finset Color, S.card < k → 32 ≤ (outside E S).card := by
  constructor
  · intro h S hs
    by_contra! size
    have enough : 29 ≤ (outside E S)ᶜ.card := by
      rw [Finset.card_compl]
      change 29 ≤ 60 - _
      omega
    obtain ⟨A,hA,ha⟩ := Finset.exists_subset_card_eq enough
    have sub : (A.filter E).image color ⊆ S := by
      intro j hj
      obtain ⟨c,hc,rfl⟩ := Finset.mem_image.mp hj
      obtain ⟨mem,ok⟩ := Finset.mem_filter.mp hc
      exact of_not_not fun ne => Finset.mem_compl.mp (hA mem)
        (Finset.mem_filter.mpr ⟨Finset.mem_univ _,ok,ne⟩)
    exact hs.not_ge ((h A ha).trans (Finset.card_le_card sub))
  · intro h A ha
    by_contra! small
    have sub : outside E ((A.filter E).image color) ⊆ Aᶜ := by
      intro c hc
      obtain ⟨ok,ne⟩ := (Finset.mem_filter.mp hc).2
      exact Finset.mem_compl.mpr fun mem => ne
        (Finset.mem_image.mpr ⟨c,Finset.mem_filter.mpr ⟨mem,ok⟩,rfl⟩)
    have size := (h _ small).trans (Finset.card_le_card sub)
    rw [Finset.card_compl,ha] at size
    exact (by decide : ¬ 32 ≤ Fintype.card Card - 29) size

def quota (E : Card → Prop) (j : Color) : ℕ :=
  (Finset.univ.filter (fun c => E c ∧ color c = j)).card

theorem outside_size (E : Card → Prop) (S : Finset Color) :
    (outside E S).card = ∑ j ∈ Sᶜ, quota E j := by
  have map : Set.MapsTo color (outside E S : Set Card) (Sᶜ : Finset Color) := by
    intro c hc
    exact Finset.mem_compl.mpr (Finset.mem_filter.mp hc).2.2
  rw [Finset.card_eq_sum_card_fiberwise map]
  apply Finset.sum_congr rfl
  intro j hj
  unfold quota
  apply congrArg Finset.card
  ext c
  simp only [Finset.mem_filter,outside,Finset.mem_univ,true_and]
  constructor
  · exact fun h => ⟨h.1.1,h.2⟩
  · rintro ⟨ok,eq⟩
    exact ⟨⟨ok,eq.symm ▸ Finset.mem_compl.mp hj⟩,eq⟩

theorem uniform_quota {E : Card → Prop} {q : ℕ} (hq : ∀ j, quota E j = q) (k : ℕ) :
    Coverage E k ↔ k = 0 ∨ 32 ≤ (6-k)*q := by
  have size (S : Finset Color) : (outside E S).card = (5-S.card)*q := by
    rw [outside_size]
    simp [hq,Finset.card_compl,Color]
  rw [coverage_iff]
  constructor
  · intro h
    by_cases zero : k = 0
    · exact Or.inl zero
    right
    have bound : k ≤ 5 := by
      by_contra! gt
      have he := h Finset.univ (by simpa [Color] using gt)
      rw [size] at he
      simp [Color] at he
    obtain ⟨S,_,hs⟩ := Finset.exists_subset_card_eq
      (show k - 1 ≤ (Finset.univ : Finset Color).card by simp [Color];omega)
    have cap := h S (by omega)
    rw [size,hs,show 5-(k-1) = 6-k by omega] at cap
    exact cap
  · intro h S lt
    rw [size]
    rcases h with e|he
    · omega
    · exact he.trans (Nat.mul_le_mul_right q (by omega))

def threshold (m : ℕ) (c : Card) : Prop := m ≤ rank c

private theorem direct (m : ℕ) (j : Color) :
    quota (threshold m) j =
      (Finset.univ.filter (fun c => m ≤ rank c ∧ color c = j)).card := by
  apply congrArg Finset.card
  ext c
  simp [threshold]

theorem no_threshold (k : ℕ) : Coverage (fun _ => True) k ↔ k ≤ 3 := by
  have eq : (fun _ : Card => True) = threshold 0 := by funext c; simp [threshold]
  rw [eq]
  have h : ∀ j, quota (threshold 0) j = 12 := by
    simp_rw [direct]
    decide
  rw [uniform_quota h]
  omega

def perColor (m : ℕ) : ℕ := if m = 0 then 12 else min 9 (11-m)

theorem numeric_quota (m : ℕ) (j : Color) : quota (threshold m) j = perColor m := by
  rw [direct]
  by_cases valid : m < 11
  · have h : ∀ n : Fin 11, ∀ k : Color,
        (Finset.univ.filter (fun c => n.val ≤ rank c ∧ color c = k)).card = perColor n.val := by
      decide
    exact h ⟨m,valid⟩ j
  · have none (c : Card) : ¬ m ≤ rank c := by unfold rank; split <;> omega
    simp [none,perColor,show m ≠ 0 by omega,show 11-m = 0 by omega]

theorem threshold_iff (m k : ℕ) :
    Coverage (threshold m) k ↔
      k = 0 ∨ (k = 1 ∧ m ≤ 4) ∨ (k = 2 ∧ m ≤ 3) ∨ (k = 3 ∧ m = 0) := by
  rw [uniform_quota (numeric_quota m)]
  by_cases h : k < 6
  · have e : ∀ a : Fin 6, a.val = 0 ∨ 32 ≤ (6-a.val)*perColor m ↔
        a.val = 0 ∨ (a.val = 1 ∧ m ≤ 4) ∨ (a.val = 2 ∧ m ≤ 3) ∨ (a.val = 3 ∧ m = 0) := by
      intro a
      fin_cases a <;> simp [perColor] <;> split <;> omega
    exact e ⟨k,h⟩
  · rw [show 6-k = 0 by omega,zero_mul]
    omega

/-- Maximum permitted loss on the card that opens each expedition.
An opening wager scores −40. -/
def budget (loss : ℕ) (c : Card) : Prop := -(loss : ℤ) ≤ score [c]

theorem budget_iff (loss k : ℕ) :
    Coverage (budget loss) k ↔
      k = 0 ∨ (k = 1 ∧ 16 ≤ loss) ∨ (k = 2 ∧ 17 ≤ loss) ∨ (k = 3 ∧ 40 ≤ loss) := by
  have eq : budget loss = threshold (if 40 ≤ loss then 0 else max 1 (20-loss)) := by
    funext c
    apply propext
    by_cases hw : rank c = 0
    · simp [budget,threshold,score,hw]
    · simp [budget,threshold,score,hw]
      split <;> omega
  rw [eq,threshold_iff]
  split <;> omega

theorem score_floor (loss k : ℕ) (p : Bool)
    (ok : Coverage (budget loss) k) (x y : Plan)
    (hx : (if p then y else x) = plan (budget loss) k)
    (ω : Chance) (s : MatchState) (r : Round) :
    -((loss : ℤ) * k) ≤ points (roundEnd x y ω s r) p := by
  obtain ⟨eq,h⟩ := round_result _ p x y hx ω s r
  rw [← eq ok,← neg_mul]
  simp only [Counts.opened,points,Nat.cast_sum,Nat.cast_ite,Nat.cast_one,Nat.cast_zero,Finset.mul_sum]
  apply Finset.sum_le_sum
  intro j _
  have aux (l : List Card) (small : l.length ≤ 1) (good : ∀ c ∈ l, budget loss c) :
      -(loss : ℤ) * (if l = [] then 0 else 1) ≤ score l := by
    cases l with
    | nil => simp [score]
    | cons c l =>
      have he : l = [] := by simpa using small
      subst l
      simpa [budget] using good c (by simp)
  exact aux _ (h j).1 (h j).2

end LostCities.Selection
