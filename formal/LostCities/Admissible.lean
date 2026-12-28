import LostCities.OptimalCounts

/-! Sharp 29-card criterion for guaranteed openings with arbitrary admissible
first cards. The opening card is the *last* in a latest-first column. -/
noncomputable section
open scoped Classical
namespace LostCities.OpeningTarget
open Counts Selection Finish

def eligible (E : Card → Prop) (b : Board) (p : Bool) : Finset Color :=
  Finset.univ.filter (fun j => ∃ c, (b.cols p j).getLast? = some c ∧ E c)

/-- At least k colors start with an eligible card. Other colors may also open. -/
def Minimum (p : Bool) (s : Strategy) (E : Card → Prop) (k : ℕ) : Prop :=
  ∀ a, 0 < s.val a → ∀ b ω r, k ≤ (eligible E (finalBoard p a b ω r) p).card

/-- Exactly k colors open, and all of these start with eligible cards. -/
def Exact (p : Bool) (s : Strategy) (E : Card → Prop) (k : ℕ) : Prop :=
  Uniform p s (· = k) ∧ Minimum p s E k

private theorem all_good {b : Board} {p : Bool} {E : Card → Prop}
    (h : ∀ j, ∀ c ∈ b.cols p j, E c) : eligible E b p = colors b p := by
  ext j
  simp only [eligible,colors,Finset.mem_filter,Finset.mem_univ,true_and]
  constructor
  · rintro ⟨c,hc,_⟩ e
    simp [e] at hc
  · intro ne
    exact ⟨_,List.getLast?_eq_some_getLast ne,h j _ (List.getLast_mem ne)⟩

private theorem in_pool {A : Finset Card} {b : Board} {p : Bool}
    (h : Isolation.Contained A (b.cols p)) (E : Card → Prop) :
    eligible E b p ⊆ (A.filter E).image color := by
  intro j hj
  obtain ⟨c,hc,he⟩ := (Finset.mem_filter.mp hj).2
  obtain ⟨ha,hj⟩ := h j c (List.mem_of_getLast? hc)
  exact Finset.mem_image.mpr ⟨c,Finset.mem_filter.mpr ⟨ha,he⟩,hj⟩

/-- The counterplan is uniform across victim plans for a given pool.
The witness shuffle may depend on both, and the blocker starts. -/
theorem pool_ceiling (p : Bool) (A : Finset Card) (hA : A.card = 29) :
    ∃ b, ∀ a, ∃ ω, ∀ E : Card → Prop,
      eligible E (finalBoard p a b ω 0) p ⊆ (A.filter E).image color := by
  have bound (y : Plan) : ∃ ω, Isolation.Contained A
      ((roundEnd (Isolation.block A) y ω initialMatch 0).cols true) := by
    obtain ⟨d,h⟩ := Isolation.restrict A y initialMatch 0 hA.ge (by omega)
      (by simp [initialMatch])
    exact ⟨fun _ => (d,false),h _ rfl⟩
  cases p with
  | true =>
    refine ⟨Isolation.block A,fun a => ?_⟩
    obtain ⟨ω,hw⟩ := bound a
    exact ⟨ω,in_pool hw⟩
  | false =>
    refine ⟨swapPlan (Isolation.block A),fun a => ?_⟩
    obtain ⟨ω,hw⟩ := bound (swapPlan a)
    have eq := flip_roundEnd (Isolation.block A) (swapPlan a) ω initialMatch 0
    rw [swapPlan_swapPlan,show flipMatch initialMatch = initialMatch from rfl] at eq
    have he : Isolation.Contained A
        ((finalBoard false a (swapPlan (Isolation.block A)) (reverseChance ω) 0).cols false) := by
      change Isolation.Contained A
        ((roundEnd a (swapPlan (Isolation.block A)) (reverseChance ω) initialMatch 0).cols false)
      rw [eq]
      exact hw
    exact ⟨reverseChance ω,in_pool he⟩

theorem necessary (p : Bool) {s : Strategy} {E : Card → Prop} {k : ℕ}
    (h : Minimum p s E k) : Coverage E k := by
  intro A hA
  obtain ⟨a,ha⟩ := some_weight s
  obtain ⟨b,hb⟩ := pool_ceiling p A hA
  obtain ⟨ω,hω⟩ := hb a
  exact (h a ha b ω 0).trans (Finset.card_le_card (hω E))

theorem sufficient (p : Bool) {E : Card → Prop} {k : ℕ} (h : Coverage E k) :
    Exact p (purePlan (plan E k)) E k := by
  have result (a : Plan) (ha : 0 < (purePlan (plan E k)).val a) (b : Plan) (ω : Chance) (r : Round) :
      count p a b ω r = k ∧ (eligible E (finalBoard p a b ω r) p).card = k := by
    have he : a = plan E k := by
      by_contra hn
      simp [purePlan,hn] at ha
    have eq : (if p then (if p then a else b) else (if p then b else a)) = plan E k := by
      cases p <;> exact he
    have z := round_result E p _ _ eq ω (prior (if p then b else a) (if p then a else b) ω r) r
    have hcount : count p a b ω r = k := z.1 h
    have valid : ∀ j, ∀ c ∈ (finalBoard p a b ω r).cols p j, E c := fun j => (z.2 j).2
    exact ⟨hcount,by rw [all_good valid,colors_card]; exact hcount⟩
  exact ⟨fun a ha b ω r => (result a ha b ω r).1,
    fun a ha b ω r => (result a ha b ω r).2.ge⟩

/-- Necessary and sufficient with arbitrary thresholds, masks or rank sets. -/
theorem exact_iff (p : Bool) (E : Card → Prop) (k : ℕ) :
    (∃ s, Exact p s E k) ↔ Coverage E k :=
  ⟨fun ⟨_,h⟩ => necessary p h.2,fun h => ⟨_,sufficient p h⟩⟩

theorem minimum_iff (p : Bool) (E : Card → Prop) (k : ℕ) :
    (∃ s, Minimum p s E k) ↔ Coverage E k :=
  ⟨fun ⟨_,h⟩ => necessary p h,fun h => ⟨_,(sufficient p h).2⟩⟩

/-- Rank zero denotes an investment card. The rank threshold applies to
the first card of every opened expedition. -/
theorem rank_guarantee (p : Bool) (m k : ℕ) :
    (∃ s, Exact p s (threshold m) k) ↔
      k = 0 ∨ (k = 1 ∧ m ≤ 4) ∨ (k = 2 ∧ m ≤ 3) ∨ (k = 3 ∧ m = 0) :=
  (exact_iff p _ _).trans (threshold_iff m k)

theorem cost_guarantee (p : Bool) (loss k : ℕ) :
    (∃ s, Exact p s (budget loss) k) ↔
      k = 0 ∨ (k = 1 ∧ 16 ≤ loss) ∨ (k = 2 ∧ 17 ≤ loss) ∨ (k = 3 ∧ 40 ≤ loss) :=
  (exact_iff p _ _).trans (budget_iff loss k)

end LostCities.OpeningTarget
