import LostCities.ZeroCap

/-! One-sided opening caps. Only the maximizer is restricted to at most `k`
opened expeditions per round; the minimizer is unrestricted. -/
noncomputable section
open scoped Classical
namespace LostCities
namespace OpenCap
open Counts

/-- Against every opposing plan and shuffle, the first seat ends each of the
three rounds with at most `k` opened expeditions. -/
def Capped (k : ℕ) (x : Plan) : Prop :=
  ∀ (y : Plan) (ω : Chance),
    opened (roundEnd x y ω initialMatch 0) false ≤ k ∧
    opened (roundEnd x y ω (nextRound x y ω initialMatch 0) 1) false ≤ k ∧
    opened (roundEnd x y ω
      (nextRound x y ω (nextRound x y ω initialMatch 0) 1) 2) false ≤ k

/-- Every plan in the support obeys the cap. -/
def CappedMix (k : ℕ) (x : Strategy) : Prop := ∀ i, 0 < x.val i → Capped k i

/-- Some `k`-capped mixed strategy guarantees expected margin `v`. The capped
value `V k` is the largest such `v`. -/
def Holds (k : ℕ) (v : ℝ) : Prop :=
  ∃ x : Strategy, CappedMix k x ∧ ∀ y : Strategy, v ≤ value x y

theorem Capped.mono {k l : ℕ} (h : k ≤ l) {x : Plan} (c : Capped k x) : Capped l x :=
  fun y ω => ⟨(c y ω).1.trans h, (c y ω).2.1.trans h, (c y ω).2.2.trans h⟩

theorem capped_five (x : Plan) : Capped 5 x :=
  fun _ _ => ⟨opened_le_five _ _, opened_le_five _ _, opened_le_five _ _⟩

/-- A looser cap guarantees at least as much. -/
theorem Holds.mono {k l : ℕ} (h : k ≤ l) {v : ℝ} (g : Holds k v) : Holds l v := by
  obtain ⟨x,cx,hx⟩ := g
  exact ⟨x, fun i hi => (cx i hi).mono h, hx⟩

theorem Holds.anti {k : ℕ} {v w : ℝ} (h : w ≤ v) (g : Holds k v) : Holds k w := by
  obtain ⟨x,cx,hx⟩ := g
  exact ⟨x, cx, fun y => h.trans (hx y)⟩

/-- No cap guarantees a positive expected margin. -/
theorem holds_le_zero {k : ℕ} {v : ℝ} (g : Holds k v) : v ≤ 0 := by
  obtain ⟨x,-,hx⟩ := g
  obtain ⟨a,b,hn⟩ := exists_nash
  have h1 := hx b
  have h2 := hn.1 x
  rw [equilibrium_value_zero hn] at h2
  exact h1.trans h2

/-- The cap of five is vacuous, so the capped value is exactly zero. -/
theorem five_iff (v : ℝ) : Holds 5 v ↔ v ≤ 0 := by
  refine ⟨holds_le_zero, fun h => ?_⟩
  obtain ⟨a,b,hn⟩ := exists_nash
  refine Holds.anti h ⟨a, fun i _ => capped_five i, fun y => ?_⟩
  have h2 := hn.2 y
  rwa [equilibrium_value_zero hn] at h2

/-- A single opposing strategy that beats every `k`-capped strategy rules out
a zero guarantee under that cap. -/
theorem beaten {k : ℕ} {y : Strategy}
    (h : ∀ x : Strategy, CappedMix k x → value x y < 0) : ¬ Holds k 0 :=
  fun ⟨x,cx,hx⟩ => (not_le.mpr (h x cx)) (hx y)

/-- A zero-capped plan loses in expectation to the mirrored test plan. -/
theorem zero_loses {i : Plan} (c : Capped 0 i) : payoff i (swapPlan profitPlan) < 0 := by
  have eq : payoff i (swapPlan profitPlan) = -payoff profitPlan (swapPlan i) := by
    simpa only [swapPlan_swapPlan] using payoff_swap profitPlan (swapPlan i)
  rw [eq, neg_lt_zero]
  apply profit_wins
  intro ω
  have e := earned_swap profitPlan (swapPlan i) ω
  rw [swapPlan_swapPlan] at e
  rw [← e]
  by_contra! hp
  have ho := positive_requires_open hp
  obtain ⟨h1,h2,h3⟩ := c (swapPlan profitPlan) (reverseChance ω)
  simp only [totalOpens] at ho
  omega

/-- The zero cap costs a fixed positive amount: every guarantee available to
a strategy that never opens is at most `-ε`. -/
theorem zero_gap : ∃ ε : ℝ, 0 < ε ∧ ∀ v, Holds 0 v → v ≤ -ε := by
  by_cases hne : ∃ i, Capped 0 i
  · haveI : Nonempty {i : Plan // Capped 0 i} := hne.elim fun i hi => ⟨⟨i,hi⟩⟩
    obtain ⟨⟨m,cm⟩,hmax⟩ := Finite.exists_max
      (fun i : {i : Plan // Capped 0 i} => payoff i.1 (swapPlan profitPlan))
    refine ⟨-payoff m (swapPlan profitPlan), neg_pos.mpr (zero_loses cm), ?_⟩
    rintro v ⟨x,cx,hx⟩
    have h1 := hx (purePlan (swapPlan profitPlan))
    rw [pure_right] at h1
    rw [neg_neg]
    refine h1.trans ?_
    calc ∑ i, x.val i * payoff i (swapPlan profitPlan)
        ≤ ∑ i, x.val i * payoff m (swapPlan profitPlan) := by
          apply Finset.sum_le_sum
          intro i _
          rcases (x.property.1 i).eq_or_lt with h0|h0
          · rw [← h0, zero_mul, zero_mul]
          · exact mul_le_mul_of_nonneg_left
              (hmax ⟨i, cx i h0⟩) h0.le
      _ = payoff m (swapPlan profitPlan) := by
          rw [← Finset.sum_mul, x.property.2, one_mul]
  · refine ⟨1, one_pos, ?_⟩
    rintro v ⟨x,cx,-⟩
    exfalso
    obtain ⟨i,hi⟩ : ∃ i, 0 < x.val i := by
      by_contra! he
      have h0 (i) := le_antisymm (he i) (x.property.1 i)
      have hh := x.property.2
      simp [h0] at hh
    exact hne ⟨i, cx i hi⟩

/-- In particular a strategy that never opens cannot guarantee zero. -/
theorem zero_fails : ¬ Holds 0 0 := by
  intro h
  obtain ⟨ε,hε,hv⟩ := zero_gap
  have := hv 0 h
  linarith

end OpenCap
end LostCities
