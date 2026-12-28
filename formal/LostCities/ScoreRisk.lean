import LostCities.Admissible
import LostCities.Budget

/-! Worst-case score consequences of controlling access to the stock.
The opposing plan is fixed before the player's pure plan is drawn. Each
pure plan may have a different witness deal. There is no assertion that
a Nash opponent plays this way, or that these events are common. -/
noncomputable section
open scoped Classical
namespace LostCities.OpeningTarget
open Counts Budget

private def rankTotal (n : ℕ) := if n ≤ 1 then 0 else if n = 2 then 2 else if n = 3 then 5 else 9

private theorem low_cards (l : List Card) (h : Ordered l) (n : ℕ) (small : n ≤ 4)
    (cap : limit l ≤ n) :
    (l.map rank).sum ≤ rankTotal n ∧ l.length ≤ bets l + (n-1) := by
  induction l generalizing n with
  | nil => simp
  | cons c l ih =>
    rw [Ordered] at h
    change rank c ≤ n at cap
    have next : limit l ≤ rank c - 1 := by
      cases l with
      | nil => simp [limit]
      | cons z zs =>
        have hp := h.1
        simp [playable] at hp
        simp only [limit]
        omega
    obtain ⟨a,b⟩ := ih h.2 (rank c - 1) (by omega) next
    by_cases hw : rank c = 0
    · rw [hw] at a b
      change (l.map rank).sum ≤ 0 at a
      have eq : bets (c::l) = bets l + 1 := by simp [bets,hw]
      simp only [List.map_cons,List.sum_cons,List.length_cons,eq]
      omega
    · have hr : 2 ≤ rank c := by
        unfold rank at hw ⊢
        split at hw
        · exact False.elim (hw rfl)
        · split <;> omega
      have eq : bets (c::l) = bets l := by simp [bets,hw]
      simp only [List.map_cons,List.sum_cons,List.length_cons,eq]
      unfold rankTotal at *
      split_ifs at * <;> omega

/-- With no numbered cards above four the best possible sum is 2+3+4.
Any length bonus would require at least five wagers, so even counting
it cannot rescue such a column. -/
theorem low_score (l : List Card) (h : Ordered l) (low : ∀ c ∈ l, rank c ≤ 4) :
    score l ≤ -(11 : ℤ) * (if l = [] then 0 else 1) := by
  have lim : limit l ≤ 4 := by
    cases l with
    | nil => decide
    | cons c t => exact low c (by simp)
  obtain ⟨a,b⟩ := low_cards l h 4 le_rfl lim
  change (l.map rank).sum ≤ 9 at a
  by_cases nil : l = []
  · simp [nil,score]
  have q : ((l.map rank).sum : ℤ) - 20 ≤ -11 := by omega
  have prod := mul_le_mul_of_nonneg_right q (show 0 ≤ 1 + (bets l : ℤ) by omega)
  have ne : l.isEmpty = false := by simp [nil]
  simp only [score,ne,Bool.false_eq_true,↓reduceIte,if_neg nil]
  change _ * (1 + (bets l : ℤ)) + _ ≤ _
  split <;> omega

theorem proper_final (p : Bool) (a b : Plan) (ω : Chance) (r : Round) :
    Proper (finalBoard p a b ω r) p := by
  unfold finalBoard roundEnd
  dsimp only
  apply proper_after
  exact fun _ => trivial

def weakPool : Finset Card := Finset.univ.filter (fun c => rank c ≤ 4)

theorem low_round (p : Bool) (a b : Plan) (ω : Chance) (r : Round)
    (h : Isolation.Contained weakPool ((finalBoard p a b ω r).cols p)) :
    points (finalBoard p a b ω r) p ≤ -(11 : ℤ) * count p a b ω r := by
  change points (finalBoard p a b ω r) p ≤ -(11 : ℤ) * opened (finalBoard p a b ω r) p
  simp only [opened,points,Nat.cast_sum,Nat.cast_ite,Nat.cast_one,Nat.cast_zero,Finset.mul_sum]
  apply Finset.sum_le_sum
  intro j _
  exact low_score _ (proper_final p a b ω r j)
    (fun c hc => (Finset.mem_filter.mp (h j c hc).1).2)

theorem all_rounds_low (p : Bool) (a : Plan) :
    ∃ ω, ∀ r, points (finalBoard p a (blocker p weakPool) ω r) p ≤
      -(11 : ℤ) * count p a (blocker p weakPool) ω r := by
  have size : weakPool.card = 30 := by decide
  obtain ⟨ω,h⟩ := isolate_match p weakPool size.ge (by omega) a
  exact ⟨ω,fun r => low_round _ _ _ _ _ (h r)⟩

def ownTotal (p : Bool) (a b : Plan) (ω : Chance) :=
  earned (if p then b else a) (if p then a else b) ω p

theorem as_sum (p : Bool) (a b : Plan) (ω : Chance) :
    ownTotal p a b ω = points (finalBoard p a b ω 0) p +
    points (finalBoard p a b ω 1) p + points (finalBoard p a b ω 2) p := rfl

/-- Every strategy committing to a uniform floor k has a positive-mass
outcome scoring at most −33k over the match, even if it continues to play
more cards on every expedition. The bound applies to the player's own points. -/
theorem floor_exposure (p : Bool) (s : Strategy) (k : ℕ)
    (floor : Uniform p s (fun n => k ≤ n)) :
    ∃ a ω, 0 < s.val a ∧ ownTotal p a (blocker p weakPool) ω ≤ -(33 : ℤ) * k := by
  obtain ⟨a,ha⟩ := some_weight s
  obtain ⟨ω,h⟩ := all_rounds_low p a
  refine ⟨a,ω,ha,?_⟩
  rw [as_sum]
  have hi (r) : points (finalBoard p a (blocker p weakPool) ω r) p ≤ -(11 : ℤ) * k := by
    have := floor a ha (blocker p weakPool) ω r
    have := h r
    omega
  have h0 := hi 0
  have h1 := hi 1
  have h2 := hi 2
  omega

def OwnGuarantee (p : Bool) (s : Strategy) (v : ℤ) :=
  ∀ a, 0 < s.val a → ∀ b ω, v ≤ ownTotal p a b ω

/-- Worst-case across both deal and opponent. This is a different objective
from maximizing expected score difference under uniform shuffles. -/
theorem best_own_guarantee (p : Bool) (v : ℤ) :
    (∃ s, OwnGuarantee p s v) ↔ v ≤ 0 := by
  constructor
  · rintro ⟨s,h⟩
    obtain ⟨a,ω,ha,low⟩ := floor_exposure p s 0 (fun _ _ _ _ _ => Nat.zero_le _)
    simpa using (h a ha (blocker p weakPool) ω).trans low
  · intro le
    refine ⟨purePlan (Collector.plan 0),fun a ha b ω => ?_⟩
    have hz (r) : points (finalBoard p a b ω r) p = 0 :=
      zero_points _ _ (collector_exact p (k := 0) (by decide) a ha b ω r)
    rw [as_sum,hz,hz,hz]
    simpa using le

/-- Only two colors have numbers, but all investment cards remain available. -/
def wagerPool : Finset Card := Finset.univ.filter (fun c => (color c).val < 2 ∨ rank c = 0)

private theorem wager_score (l : List Card) (live : l ≠ []) (h : ∀ c ∈ l, rank c = 0) :
    score l ≤ -40 := by
  have eq : (l.map rank).sum = 0 := by
    apply List.sum_eq_zero
    intro z hz
    obtain ⟨c,hc,rfl⟩ := List.mem_map.mp hz
    exact h c hc
  have bets : l.filter (fun c => rank c == 0) = l := by
    apply List.filter_eq_self.mpr
    intro c hc
    simp [h c hc]
  have lt := List.length_pos_iff.mpr live
  have he : l.isEmpty = false := by simp [live]
  simp only [score,he,Bool.false_eq_true,↓reduceIte,bets,eq]
  split <;> omega

private theorem wager_round {b : Board} {p : Bool}
    (h : Isolation.Contained wagerPool (b.cols p)) (many : 3 ≤ opened b p) :
    ∃ j : Color, b.cols p j ≠ [] ∧ (∀ c ∈ b.cols p j, rank c = 0) ∧ score (b.cols p j) ≤ -40 := by
  have active : ∃ j : Color, 2 ≤ j.val ∧ b.cols p j ≠ [] := by
    by_contra! hn
    have sub : Selection.colors b p ⊆ ({0,1} : Finset Color) := by
      intro j hj
      have low : j.val < 2 := by
        by_contra! hi
        exact (Finset.mem_filter.mp hj).2 (hn j hi)
      exact (by decide : ∀ z : Color, z.val < 2 → z ∈ ({0,1} : Finset Color)) j low
    have le := Finset.card_le_card sub
    rw [Selection.colors_card,show ({0,1} : Finset Color).card = 2 by decide] at le
    omega
  obtain ⟨j,hj,live⟩ := active
  have bets (c) (hc : c ∈ b.cols p j) : rank c = 0 := by
    obtain ⟨mem,col⟩ := h j c hc
    have low := (Finset.mem_filter.mp mem).2
    rw [col] at low
    omega
  exact ⟨j,live,bets,wager_score _ live bets⟩

/-- A forced third color can remain entirely unproductive through scoring.
This is a separate witness from the all-low-number bound. -/
theorem three_wager_exposure (p : Bool) (s : Strategy)
    (floor : Uniform p s (fun n => 3 ≤ n)) :
    ∃ a ω, 0 < s.val a ∧ ∀ r, ∃ j : Color,
      let l := (finalBoard p a (blocker p wagerPool) ω r).cols p j
      l ≠ [] ∧ (∀ c ∈ l, rank c = 0) ∧ score l ≤ -40 := by
  obtain ⟨a,ha⟩ := some_weight s
  have size : wagerPool.card = 33 := by decide
  obtain ⟨ω,h⟩ := isolate_match p wagerPool (by omega) (by omega) a
  exact ⟨a,ω,ha,fun r => wager_round (h r) (floor a ha _ ω r)⟩

/-- Every round opens at least k colors and every active expedition
scores at least v at the end of its round. -/
def ColumnFloor (p : Bool) (s : Strategy) (k : ℕ) (v : ℤ) :=
  Uniform p s (fun n => k ≤ n) ∧ ∀ a, 0 < s.val a → ∀ b ω r j,
    let l := (finalBoard p a b ω r).cols p j
    l ≠ [] → v ≤ score l

/-- For three compulsory colors, −40 is the sharp worst-case final
per-expedition floor, even when follow-up plays are unrestricted. -/
theorem three_column_floor (p : Bool) (v : ℤ) :
    (∃ s, ColumnFloor p s 3 v) ↔ v ≤ -40 := by
  constructor
  · rintro ⟨s,hfloor,hv⟩
    obtain ⟨a,ω,ha,h⟩ := three_wager_exposure p s hfloor
    obtain ⟨j,live,_,loss⟩ := h 0
    exact (hv a ha _ ω 0 j live).trans loss
  · intro cap
    refine ⟨purePlan (Collector.plan 3),?_,?_⟩
    · intro a ha b ω r
      exact (collector_exact p (k := 3) (by decide) a ha b ω r).ge
    · intro a ha b ω r j
      have he : a = Collector.plan 3 := by
        by_contra hn
        simp [purePlan,hn] at ha
      have heq : (if p then (if p then a else b) else (if p then b else a)) =
          Collector.plan 3 := by cases p <;> exact he
      have small : ((finalBoard p a b ω r).cols p j).length ≤ 1 :=
        (Collector.round_result p _ _ heq ω
          (Finish.prior (if p then b else a) (if p then a else b) ω r) r).2 j
      intro l live
      change l.length ≤ 1 at small
      obtain ⟨c,t,ht⟩ := List.exists_cons_of_ne_nil live
      rw [ht] at small ⊢
      have nil : t = [] := by simpa using small
      have h : (-40 : ℤ) ≤ score [c] := by
        by_cases hw : rank c = 0 <;> simp [score,hw]
        omega
      rw [nil]
      exact cap.trans h

end LostCities.OpeningTarget
