import LostCities.Five
import LostCities.Behavior

/-! A uniform opening target must survive fully legal histories against
arbitrary opponents and shuffles. These upper bounds concern the number
of expeditions that can be opened. -/
noncomputable section
open scoped Classical
namespace LostCities.OpeningTarget
open Counts Denial Finish

def finalBoard (p : Bool) (a b : Plan) (ω : Chance) (r : Round) :=
  let x := if p then b else a
  let y := if p then a else b
  roundEnd x y ω (prior x y ω r) r

/-- Number opened by the designated seat in round r of the actual match. -/
def count (p : Bool) (self rival : Plan) (ω : Chance) (r : Round) :=
  opened (finalBoard p self rival ω r) p

theorem at_most_three {b : Board} {p : Bool} (h : Absent (b.cols p)) : opened b p ≤ 3 := by
  have le (k : Color) : (if b.cols p k = [] then 0 else 1 : ℕ) ≤
      (if k.val < 2 then 0 else 1) := by
    by_cases lt : k.val < 2
    · simp [lt,h k lt]
    · simp [lt]; split <;> decide
  calc
    _ ≤ ∑ k : Color, (if k.val < 2 then 0 else 1 : ℕ) := Finset.sum_le_sum fun k _ => le k
    _ = 3 := by simp [Color,Fin.sum_univ_succ]

private theorem current (x y : Plan) (s : MatchState) (r : Round) (ω ω' : Chance)
    (h : ω r = ω' r) : nextRound x y ω s r = nextRound x y ω' s r := by
  simp only [nextRound,h]

private theorem all_rounds (A : Finset Card) (lo : 30 ≤ A.card) (hi : A.card ≤ 52) (y : Plan) :
    ∃ ω, ∀ r, Isolation.Contained A ((finalBoard true y (Isolation.block A) ω r).cols true) := by
  let x := Isolation.block A
  have choose (s : MatchState) (r : Round) := Isolation.restrict A y s r (by omega) hi (fun _ => lo)
  obtain ⟨a,ha⟩ := choose initialMatch 0
  let s := nextRound x y (fun _ => (a,false)) initialMatch 0
  obtain ⟨b,hb⟩ := choose s 1
  let t := nextRound x y (fun _ => (b,false)) s 1
  obtain ⟨c,hc⟩ := choose t 2
  let ω : Chance := fun r => (if r = 0 then a else if r = 1 then b else c,false)
  have e1 : nextRound x y ω initialMatch 0 = s := current _ _ _ _ _ _ rfl
  have e2 : nextRound x y ω s 1 = t := current _ _ _ _ _ _ rfl
  refine ⟨ω,fun r => ?_⟩
  fin_cases r
  · exact ha ω rfl
  · change Isolation.Contained A ((roundEnd x y ω (nextRound x y ω initialMatch 0) 1).cols true)
    rw [e1]
    exact hb ω rfl
  · change Isolation.Contained A ((roundEnd x y ω
      (nextRound x y ω (nextRound x y ω initialMatch 0) 1) 2).cols true)
    rw [e1,e2]
    exact hc ω rfl

theorem mirror_final (x y : Plan) (ω : Chance) (r : Round) :
    finalBoard false (swapPlan y) (swapPlan x) (reverseChance ω) r =
    flipBoard (finalBoard true y x ω r) := by
  have eq : prior (swapPlan y) (swapPlan x) (reverseChance ω) r =
      flipMatch (prior x y ω r) := by
    have hf : initialMatch = flipMatch initialMatch := rfl
    fin_cases r
    · exact hf
    · exact flip_next x y ω initialMatch 0
    · change nextRound _ _ _ (nextRound _ _ _ initialMatch 0) 1 = _
      rw [hf,flip_next,flip_next]
      rfl
  simp only [finalBoard,Bool.false_eq_true,↓reduceIte,eq,flip_roundEnd]

def blocker (p : Bool) (A : Finset Card) : Plan :=
  if p then Isolation.block A else swapPlan (Isolation.block A)

/-- A 30-card pool works in all rounds simultaneously, even if the
starting seat depends on the running score. -/
theorem isolate_match (p : Bool) (A : Finset Card) (lo : 30 ≤ A.card) (hi : A.card ≤ 52)
    (a : Plan) : ∃ ω, ∀ r, Isolation.Contained A
      ((finalBoard p a (blocker p A) ω r).cols p) := by
  cases p
  · obtain ⟨ω,h⟩ := all_rounds A lo hi (swapPlan a)
    refine ⟨reverseChance ω,fun r => ?_⟩
    have eq := mirror_final (Isolation.block A) (swapPlan a) ω r
    rw [swapPlan_swapPlan] at eq
    change Isolation.Contained A ((finalBoard false a (swapPlan (Isolation.block A))
      (reverseChance ω) r).cols false)
    rw [eq]
    exact h r
  · exact all_rounds A lo hi a

theorem mirror_count (x y : Plan) (ω : Chance) (r : Round) :
    count false (swapPlan y) (swapPlan x) (reverseChance ω) r = count true y x ω r := by
  unfold count
  rw [mirror_final]
  rfl

/-- One fixed counterplan for the seat suffices. The triple of deals may
depend on the plan, but is fixed in advance for the whole match. -/
theorem three_ceiling (p : Bool) (a : Plan) :
    ∃ ω, ∀ r, count p a (counter p) ω r ≤ 3 := by
  have size : threeColors.card = 36 := by decide
  obtain ⟨ω,h⟩ := isolate_match p threeColors (by omega) (by omega) a
  exact ⟨ω,fun r => at_most_three (restricted_absent (h r))⟩

/-- Probability of opening at most three in each round. -/
def lowRate (p : Bool) (s : Strategy) (opp : Plan) : ℝ :=
  ∑ a, s.val a * ((∑ ω, if ∀ r, count p a opp ω r ≤ 3 then (1 : ℝ) else 0)
    / Fintype.card Chance)

theorem lowRate_bound (p : Bool) (s : Strategy) :
    1 / (Fintype.card Chance : ℝ) ≤ lowRate p s (counter p) := by
  let c : ℝ := Fintype.card Chance
  calc
    _ = ∑ a, s.val a * (1 / c) := by rw [← Finset.sum_mul,s.property.2,one_mul]
    _ ≤ _ := by
      apply Finset.sum_le_sum
      intro a _
      apply mul_le_mul_of_nonneg_left _ (s.property.1 a)
      apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
      exact at_least_one (fun w => ∀ r, count p a (counter p) w r ≤ 3) (three_ceiling p a)

end LostCities.OpeningTarget
