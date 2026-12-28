import LostCities.RiskMix

/-! Opening with eight, including any preceding investments. Every final
return is determined by which of nine and ten actually reach this column.
They need not be independent, even conditional on the initial hand. -/
namespace LostCities.OpenRisk
open Budget OpenChoice Recovery

private theorem stuck {l z : List Card} {a : Card} {t : ℕ}
    (e : Extend t (a::l) z) (ten : rank a = 10) : z = a :: l := by
  cases e with
  | same => rfl
  | grow ok _ => exact (List.cons_ne_nil _ _ (ten_locked _ l ten _ ok)).elim

private theorem after_nine {l z : List Card} {a : Card} {t : ℕ}
    (e : Extend t (a::l) z) (nine : rank a = 9) :
    z.map rank = 9 :: l.map rank ∨ z.map rank = 10 :: 9 :: l.map rank := by
  cases e with
  | same => left;simp [nine]
  | @grow n l' c z ok e =>
    have high := OpenChoice.rank_le c
    simp [playable,nine] at ok
    have ten : rank c = 10 := by omega
    right;simp [stuck e ten,ten,nine]

theorem after_eight {l z : List Card} {a : Card} {t : ℕ}
    (e : Extend t (a::l) z) (eight : rank a = 8) :
    z.map rank = 8 :: l.map rank ∨ z.map rank = 9 :: 8 :: l.map rank ∨
    z.map rank = 10 :: 8 :: l.map rank ∨ z.map rank = 10 :: 9 :: 8 :: l.map rank := by
  cases e with
  | same => left;simp [eight]
  | @grow n l' c z ok e =>
    have high := OpenChoice.rank_le c
    simp [playable,eight] at ok
    by_cases ten : rank c = 10
    · exact .inr (.inr (.inl (by simp [stuck e ten,ten,eight])))
    have next := after_nine e (show rank c = 9 by omega)
    simp only [List.map_cons,eight] at next
    exact next.elim (fun h => .inr (.inl h)) (fun h => .inr (.inr (.inr h)))

/-- A terminal column attainable by extension after playing 8 on w wagers.
No condition on the cards of any other color. -/
def Eight (w : ℕ) (z : List Card) :=
  ∃ (l : List Card) (a : Card) (t : ℕ), l.map rank = List.replicate w 0 ∧
    rank a = 8 ∧ Extend t (a :: l) z

abbrev both (z : List Card) := 9 ∈ z.map rank ∧ 10 ∈ z.map rank
abbrev shortNine (z : List Card) := 9 ∈ z.map rank ∧ 10 ∉ z.map rank
abbrev neither (z : List Card) := 9 ∉ z.map rank ∧ 10 ∉ z.map rank

theorem eight_score {w : ℕ} (hw : w ≤ 3) {z : List Card} (hz : Eight w z) :
    score z = (1 + (w : ℤ)) *
      (9 * (if both z then 1 else 0) - 2 - (if shortNine z then 1 else 0)
        - 10 * (if neither z then 1 else 0)) := by
  obtain ⟨l,a,t,base,r,e⟩ := hz
  rw [← payout_eq]
  unfold both shortNine neither
  rcases after_eight e r with h|h|h|h <;> rw [h,base] <;> interval_cases w <;> decide

noncomputable section
open scoped Classical
open Redundancy
variable {Ω : Type} [Fintype Ω] (μ : MatrixGame.Mix Ω) (z : Ω → List Card)

theorem eight_mean {w : ℕ} (hw : w ≤ 3) (ok : ∀ i, 0 < μ.val i → Eight w (z i)) :
    mean μ (score ∘ z) = (1 + (w : ℝ)) *
      (9 * prob μ (both ∘ z) - 2 - prob μ (shortNine ∘ z) - 10 * prob μ (neither ∘ z)) := by
  have const : (2 : ℝ) = avg μ (fun _ => 2) := by
    rw [avg,← Finset.sum_mul,μ.property.2,one_mul]
  conv_rhs => rhs; lhs; lhs; rhs; rw [const]
  simp only [mean,prob,avg,Finset.mul_sum,← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  rcases (μ.property.1 i).eq_or_lt with e|lt
  · simp [← e]
  simp only [Function.comp_apply,eight_score hw (ok i lt)]
  push_cast
  ring_nf

theorem exact_eight {w : ℕ} (hw : w ≤ 3) (ok : ∀ i, 0 < μ.val i → Eight w (z i)) :
    0 ≤ mean μ (score ∘ z) ↔
    (2 + prob μ (shortNine ∘ z) + 10 * prob μ (neither ∘ z)) / 9 ≤ prob μ (both ∘ z) := by
  rw [eight_mean μ z hw ok,mul_nonneg_iff_of_pos_left (by positivity)]
  constructor <;> intro <;> linarith

theorem prob_nonneg (event : Ω → Prop) : 0 ≤ prob μ event := by
  apply Finset.sum_nonneg
  intro i _
  apply mul_nonneg (μ.property.1 _)
  dsimp only
  split <;> norm_num

/-- Two ninths is only necessary. Below it the expedition loses points in
expectation even if every failed continuation still places the ten. -/
theorem two_ninths {w : ℕ} (hw : w ≤ 3) (ok : ∀ i, 0 < μ.val i → Eight w (z i))
    (nonneg : 0 ≤ mean μ (score ∘ z)) : 2 / 9 ≤ prob μ (both ∘ z) := by
  have bound := (exact_eight μ z hw ok).mp nonneg
  linarith [prob_nonneg μ (shortNine ∘ z),prob_nonneg μ (neither ∘ z)]

/-- At the other extreme all missed completions can leave the bare 8.
Twelve nineteenths is enough even in that case. -/
theorem twelve_nineteenths {w : ℕ} (hw : w ≤ 3)
    (ok : ∀ i, 0 < μ.val i → Eight w (z i)) (large : 12 / 19 ≤ prob μ (both ∘ z)) :
    0 ≤ mean μ (score ∘ z) := by
  have mass : prob μ (both ∘ z) + prob μ (shortNine ∘ z) + prob μ (neither ∘ z) ≤ 1 := by
    rw [← μ.property.2]
    simp only [prob,avg,← Finset.sum_add_distrib]
    apply Finset.sum_le_sum
    intro i _
    have pos := μ.property.1 i
    by_cases h : 9 ∈ (z i).map rank <;> by_cases g : 10 ∈ (z i).map rank <;>
      simp [both,shortNine,neither,h,g,pos]
  apply (exact_eight μ z hw ok).mpr
  linarith [prob_nonneg μ (shortNine ∘ z)]

end
end LostCities.OpenRisk
