import LostCities.Profit
import LostCities.Counts

noncomputable section
open scoped Classical
namespace LostCities

theorem flip_roundEnd (x y : Plan) (ω : Chance) (s : MatchState) (r : Round) :
    roundEnd (swapPlan y) (swapPlan x) (reverseChance ω) (flipMatch s) r =
      flipBoard (roundEnd x y ω s r) := by
  simp only [roundEnd,reverseChance,flipMatch]
  erw [flip_first s.margin (ω r).2, flip_deal]
  let b := deal (ω r).1 (if s.margin = 0 then (ω r).2 else decide (s.margin < 0)) s.past
  let starts := fun p => Function.update (s.starts p) r (some (b.hand p))
  exact flip_play x y r starts 400 b

theorem earned_swap (x y : Plan) (ω : Chance) :
    earned (swapPlan y) (swapPlan x) (reverseChance ω) false = earned x y ω true := by
  have hi : initialMatch = flipMatch initialMatch := rfl
  unfold earned
  dsimp only
  conv_lhs => rw [hi,flip_next,flip_next,flip_roundEnd,flip_roundEnd,flip_roundEnd]
  rfl

private theorem pos_sum {S : Type} [Fintype S] (f : S → ℝ)
    (hn : ∀ i, 0 ≤ f i) (w : S) (hw : 0 < f w) : 0 < ∑ i, f i :=
  Finset.sum_pos' (fun i _ => hn i) ⟨w,Finset.mem_univ w,hw⟩

/-- A strategy that never earns a positive score against this particular
test plan loses to it in expectation. -/
theorem profit_wins (y : Plan) (h : ∀ ω, earned profitPlan y ω true ≤ 0) :
    0 < payoff profitPlan y := by
  apply div_pos _ (Nat.cast_pos.mpr chance_positive)
  refine pos_sum _ ?_ profitChance ?_
  · intro ω
    rw [margin_earned]
    apply Int.cast_nonneg
    exact sub_nonneg.mpr ((h ω).trans (profit_nonneg y ω))
  · rw [margin_earned]
    apply Int.cast_pos.mpr
    exact sub_pos.mpr ((h _).trans_lt (profit_pos y))

def purePlan (p : Plan) : Strategy := ⟨Pi.single p 1,single_mem_stdSimplex ℝ p⟩

theorem pure_left (x : Plan) (y : Strategy) :
    value (purePlan x) y = ∑ j, y.val j * payoff x j := by
  simp [value, MatrixGame.expected,purePlan,Pi.single_apply]

theorem pure_right (x : Strategy) (y : Plan) :
    value x (purePlan y) = ∑ i, x.val i * payoff i y := by
  simp [value, MatrixGame.expected,purePlan,Pi.single_apply]

private theorem witness {S : Type} [Fintype S] (x : MatrixGame.Mix S) (f : S → ℝ)
    (h : (∑ i, x.val i * f i) ≤ 0) : ∃ i, 0 < x.val i ∧ f i ≤ 0 := by
  by_contra! hn
  obtain ⟨i,hi⟩ : ∃ i, 0 < x.val i := by
    by_contra! he
    have h0 (i) := le_antisymm (he i) (x.property.1 i)
    have hh := x.property.2
    simp [h0] at hh
  refine (not_lt.mpr h) (Finset.sum_pos' ?_ ⟨i,Finset.mem_univ _,mul_pos hi (hn i hi)⟩)
  intro j _
  rcases (x.property.1 j).eq_or_lt with hj|hj
  · rw [← hj,zero_mul]
  · exact (mul_pos hj (hn j hj)).le

theorem column_scores {x y : Strategy} (h : IsNash x y) :
    ∃ j ω, 0 < y.val j ∧ 0 < earned profitPlan j ω true := by
  have h0 := h.1 (purePlan profitPlan)
  rw [pure_left,equilibrium_value_zero h] at h0
  obtain ⟨j,hj,hv⟩ := witness y (payoff profitPlan) h0
  by_contra! hn
  exact (not_lt.mpr hv) (profit_wins j (fun ω => hn j ω hj))

theorem row_scores {x y : Strategy} (h : IsNash x y) :
    ∃ i ω, 0 < x.val i ∧ 0 < earned i (swapPlan profitPlan) ω false := by
  have h0 := h.2 (purePlan (swapPlan profitPlan))
  rw [pure_right,equilibrium_value_zero h] at h0
  have eq (i : Plan) : payoff i (swapPlan profitPlan) = -payoff profitPlan (swapPlan i) := by
    simpa only [swapPlan_swapPlan] using payoff_swap profitPlan (swapPlan i)
  simp_rw [eq, mul_neg, Finset.sum_neg_distrib, neg_nonneg] at h0
  obtain ⟨i,hi,hv⟩ := witness x (fun i => payoff profitPlan (swapPlan i)) h0
  by_contra! hn
  apply (not_lt.mpr hv)
  apply profit_wins
  intro ω
  have e := earned_swap profitPlan (swapPlan i) ω
  rw [swapPlan_swapPlan] at e
  rw [← e]
  exact hn _ _ hi

open Counts

def totalOpens (x y : Plan) (ω : Chance) (p : Bool) : ℕ :=
  let a := nextRound x y ω initialMatch 0
  let b := nextRound x y ω a 1
  opened (roundEnd x y ω initialMatch 0) p +
    opened (roundEnd x y ω a 1) p + opened (roundEnd x y ω b 2) p

theorem zero_points (b : Board) (p : Bool) (h : opened b p = 0) : points b p = 0 := by
  unfold opened at h
  rw [Finset.sum_eq_zero_iff_of_nonneg (by intros; omega)] at h
  apply Finset.sum_eq_zero
  intro i hi
  have he := h i hi
  split at he
  · simp [*,score]
  · contradiction

theorem positive_requires_open {x y : Plan} {ω : Chance} {p : Bool}
    (h : 0 < earned x y ω p) : 0 < totalOpens x y ω p := by
  by_contra! hn
  simp only [totalOpens, Nat.le_zero, Nat.add_eq_zero_iff] at hn
  simp only [earned,zero_points _ _ hn.1.1,zero_points _ _ hn.1.2,zero_points _ _ hn.2] at h
  omega

/-- Neither seat can use a hard zero cap in all three rounds at equilibrium.
The opposing plan in this test is a deviation, not necessarily optimal. -/
theorem equilibrium_requires_open {x y : Strategy} (h : IsNash x y) :
    (∃ i ω, 0 < x.val i ∧ 0 < totalOpens i (swapPlan profitPlan) ω false) ∧
    (∃ j ω, 0 < y.val j ∧ 0 < totalOpens profitPlan j ω true) := by
  obtain ⟨i,s,hi,hs⟩ := row_scores h
  obtain ⟨j,t,hj,ht⟩ := column_scores h
  exact ⟨⟨i,s,hi,positive_requires_open hs⟩,⟨j,t,hj,positive_requires_open ht⟩⟩
end LostCities
