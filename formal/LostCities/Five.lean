import LostCities.Pool

noncomputable section
open scoped Classical
namespace LostCities.Denial
open Counts

/-- Give the victim access only to colors two, three and four. -/
def threeColors : Finset Card := Finset.univ.filter (fun c => 2 ≤ (color c).val)

def block : Plan := Isolation.block threeColors

def Absent (cols : Color → List Card) := ∀ k : Color, k.val < 2 → cols k = []

theorem restricted_absent {cols : Color → List Card} (h : Isolation.Contained threeColors cols) :
    Absent cols := by
  intro j hj
  by_contra hn
  obtain ⟨c,l,hc⟩ := List.exists_cons_of_ne_nil hn
  obtain ⟨mem,eq⟩ := h j c (by simp [hc])
  have low := (Finset.mem_filter.mp mem).2
  rw [eq] at low
  omega

/-- The obstruction works in any round, regardless of score or prior history. -/
theorem miss_two (y : Plan) (s : MatchState) (r : Round) :
    ∃ d : Deal, ∀ ω : Chance, ω r = (d,false) →
      Absent ((roundEnd block y ω s r).cols true) := by
  have size : threeColors.card = 36 := by decide
  obtain ⟨d,h⟩ := Isolation.restrict threeColors y s r (by omega) (by omega) (by omega)
  exact ⟨d,fun ω e => restricted_absent (h ω e)⟩

theorem miss_one (y : Plan) :
    ∃ ω : Chance, (roundEnd block y ω initialMatch 0).cols true 0 = [] := by
  obtain ⟨d,h⟩ := miss_two y initialMatch 0
  exact ⟨fun _ => (d,false),h _ rfl 0 (by decide)⟩

theorem missing_lt (b : Board) (p : Bool) (h : b.cols p 0 = []) : opened b p < 5 := by
  unfold opened
  calc
    _ < ∑ _ : Color, (1 : ℕ) := by
      apply Finset.sum_lt_sum
      · intro i _
        split <;> simp
      · exact ⟨0,Finset.mem_univ _,by simp [h]⟩
    _ = 5 := by simp [Color]

theorem column (y : Plan) :
    ∃ ω, opened (roundEnd block y ω initialMatch 0) true < 5 := by
  obtain ⟨ω,h⟩ := miss_one y
  exact ⟨ω, missing_lt _ _ h⟩

theorem row (x : Plan) :
    ∃ ω, opened (roundEnd x (swapPlan block) ω initialMatch 0) false < 5 := by
  obtain ⟨ω,h⟩ := miss_one (swapPlan x)
  have e := flip_roundEnd block (swapPlan x) ω initialMatch 0
  rw [swapPlan_swapPlan, show flipMatch initialMatch = initialMatch from rfl] at e
  refine ⟨reverseChance ω, missing_lt _ _ ?_⟩
  rw [e]
  exact h


abbrev OpeningSeed := Deal × Bool

/-- Only the first shuffle and first tie-break matter to this event. -/
def tally (p : Bool) (own opp : Plan) (d : OpeningSeed) : ℕ :=
  let x := if p then opp else own
  let y := if p then own else opp
  opened (roundEnd x y (fun _ => d) initialMatch 0) p

def counter (p : Bool) : Plan := if p then block else swapPlan block

theorem witness (p : Bool) (a : Plan) : ∃ d, tally p a (counter p) d < 5 := by
  cases p with
  | false =>
    obtain ⟨ω,h⟩ := row a
    exact ⟨ω 0,h⟩
  | true =>
    obtain ⟨ω,h⟩ := column a
    exact ⟨ω 0,h⟩

/-- Uniform deals and a fair starting coin, independent of the plan draw. -/
def missRate (p : Bool) (s : Strategy) (opp : Plan) : ℝ :=
  ∑ a, s.val a * ((∑ d : OpeningSeed, if tally p a opp d < 5 then (1 : ℝ) else 0)
    / Fintype.card OpeningSeed)

theorem at_least_one {S : Type} [Fintype S] (f : S → Prop) [DecidablePred f]
    (h : ∃ d, f d) : 1 ≤ ∑ d, if f d then (1 : ℝ) else 0 := by
  obtain ⟨d,hd⟩ := h
  have pos (i : S) (_ : i ∈ Finset.univ) : 0 ≤ if f i then (1 : ℝ) else 0 := by
    split <;> simp
  simpa only [if_pos hd] using Finset.single_le_sum pos (Finset.mem_univ d)

theorem uniform_bound (p : Bool) (s : Strategy) :
    1 / (Fintype.card OpeningSeed : ℝ) ≤ missRate p s (counter p) := by
  let c : ℝ := Fintype.card OpeningSeed
  calc
    _ = ∑ a, s.val a * (1 / c) := by rw [← Finset.sum_mul,s.property.2,one_mul]
    _ ≤ _ := by
      apply Finset.sum_le_sum
      intro a _
      apply mul_le_mul_of_nonneg_left _ (s.property.1 a)
      exact div_le_div_of_nonneg_right (at_least_one (fun d => tally p a (counter p) d < 5) (witness p a)) (Nat.cast_nonneg _)

def AlwaysFive (p : Bool) (s : Strategy) : Prop :=
  ∀ opp : Plan, missRate p s opp = 0

theorem no_always_five (p : Bool) (s : Strategy) : ¬ AlwaysFive p s := by
  have hp : 0 < (Fintype.card OpeningSeed : ℝ) := Nat.cast_pos.mpr Fintype.card_pos
  have h := (one_div_pos.mpr hp).trans_le (uniform_bound p s)
  exact fun a => h.ne' (a _)

theorem no_five_equilibrium :
    ¬ ∃ x y : Strategy, IsNash x y ∧ (AlwaysFive false x ∨ AlwaysFive true y) := by
  rintro ⟨x,y,_,h⟩
  exact h.elim (no_always_five false x) (no_always_five true y)
end LostCities.Denial
