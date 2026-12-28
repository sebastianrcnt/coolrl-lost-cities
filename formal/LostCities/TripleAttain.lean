import LostCities.TripleCap
import LostCities.TriplePair

/-! The exact joint score frontier, at the minimum placement count.
The upper bound holds for arbitrary final-round play, including stalls.
The examples use only stock draws and attain the minimum even if every
decision, including a discard, is charged after the first opening. -/
namespace LostCities.Budget.Triple.Pair
open Counts Finish

def optimum (j k : Fin 6) : ℤ :=
  let m := (j.val : ℤ) + (k.val : ℤ)
  min (7*m) (45-2*m)

structure Efficient (j k : Fin 6) (d : Board) : Prop where
  count : ∀ p, opened d p = (target j k p).val
  budget : ∀ p, depth d p ≤ 3*(target j k p).val
  clean : ∀ p i, 0 ≤ score (d.cols p i)

def final (x y : Plan) (ω : Chance) :=
  play x y 2 (setup x y ω) 400 (beginFinal ω (pre x y ω))

def scores (j k : Fin 6) : Set ℤ :=
  {v | ∃ x y ω, Efficient j k (final x y ω) ∧
    points (final x y ω) false + points (final x y ω) true = v}

theorem upper (j k : Fin 6) (x y : Plan) (ω : Chance)
    (ok : Efficient j k (final x y ω)) :
    points (final x y ω) false + points (final x y ω) true ≤ optimum j k := by
  let b := beginFinal ω (pre x y ω)
  let d := final x y ω
  have fresh_eq (p i) : fresh b d p i = d.cols p i := if_pos rfl
  have active_eq (p) : tally active b d p = (target j k p).val := by
    simp only [tally,fresh_eq,active]
    exact ok.count p
  have budget_eq (p) : tally List.length b d p ≤ 3*tally active b d p := by
    rw [active_eq]
    simp only [tally,fresh_eq]
    exact ok.budget p
  have red_eq (p) : tally red b d p = 0 := by
    unfold tally
    apply Finset.sum_eq_zero
    intro i _
    rw [fresh_eq]
    exact if_neg (not_lt.mpr (ok.clean p i))
  have len (p i) : fresh b d p i ≠ [] → (fresh b d p i).length = 3 :=
    exact_cards x y 2 (setup x y ω) p 400 b (red_eq p) (budget_eq p) i
  have ord (p i) : Ordered (fresh b d p i) :=
    fresh_ordered x y 2 (setup x y ω) p 400 b i
  have supply : Supply d :=
    (Supply.visited (show Visit x y ω 400 b from .first)).play_ok x y 2 (setup x y ω) 400
  have hv := (point_bound supply len ord).2
  have eq (p) : net b d p = points d p := by simp only [net,fresh_eq,points]
  rw [eq,eq,simultaneousCount,active_eq,active_eq,Nat.cast_add] at hv
  exact hv

def witness (j k : Fin 6) := outcome (kit j k) j k

theorem board_record (j k : Fin 6) (p : Bool) (i : Color) :
    if chosen j k p i then
      ((witness j k).cols p i).length = 3 ∧
      score ((witness j k).cols p i) = prize j k p i
    else (witness j k).cols p i = [] := by
  unfold witness
  rw [outcome_board]
  exact record p j k i

private theorem chosen_count :
    ∀ j k : Fin 6, ∀ p : Bool,
      (∑ i : Color, if chosen j k p i then 1 else 0 : ℕ) = (target j k p).val := by
  simp only [Color,Fin.sum_univ_succ]
  decide

def actualPay (j k : Fin 6) (p : Bool) :=
  ∑ i : Color, if chosen j k p i then prize j k p i else 0

set_option maxHeartbeats 600000 in
private theorem pay_sum : ∀ j k : Fin 6,
    actualPay j k false + actualPay j k true = optimum j k := by
  simp only [actualPay,Color,Fin.sum_univ_succ]
  decide

theorem witness_points (j k : Fin 6) (p : Bool) :
    points (witness j k) p = actualPay j k p := by
  apply Finset.sum_congr rfl
  intro i _
  have h := board_record j k p i
  split at h
  · rename_i a; rw [if_pos a]; exact h.2
  · rename_i a; rw [if_neg a,h]; rfl

theorem all_positive (j k : Fin 6) (p : Bool) (i : Color)
    (h : (witness j k).cols p i ≠ []) :
    0 < score ((witness j k).cols p i) := by
  have z := board_record j k p i
  split at z
  · rw [z.2]; unfold prize; split_ifs <;> decide
  · contradiction

theorem realized_counts (j k : Fin 6) : Efficient j k (witness j k) := by
  constructor
  · intro p
    refine Eq.trans ?_ (chosen_count j k p)
    apply Finset.sum_congr rfl
    intro i _
    have h := board_record j k p i
    split at h
    · rename_i a
      have ne : (witness j k).cols p i ≠ [] := List.length_pos_iff.mp (by omega)
      rw [if_neg ne,if_pos a]
    · rename_i a; rw [if_neg a,if_pos h]
  · intro p
    rw [← chosen_count j k p,Finset.mul_sum]
    apply Finset.sum_le_sum
    intro i _
    have h := board_record j k p i
    split at h
    · rename_i a; rw [if_pos a,h.1]; decide
    · rename_i a; rw [if_neg a,h]; decide
  · intro p i
    by_cases he : (witness j k).cols p i = []
    · rw [he]; exact le_rfl
    · exact (all_positive j k p i he).le

theorem achieved (j k : Fin 6) :
    points (witness j k) false + points (witness j k) true = optimum j k := by
  rw [witness_points,witness_points,pay_sum]

/-- All 36 maxima are attained. These are joint physical optima for a
fixed number of placements, not values of the zero-sum margin game. -/
theorem exact_optimum (j k : Fin 6) : IsGreatest (scores j k) (optimum j k) := by
  refine ⟨⟨plan j,plan k,deals (kit j k),realized_counts j k,achieved j k⟩,?_⟩
  rintro v ⟨x,y,ω,ok,rfl⟩
  exact upper j k x y ω ok

/-- At the exact optimum each seat can postpone every placement until
their last 3k decisions and then place on every turn. The k=0 window
is the actual terminal board rather than a decision with no moves left. -/
theorem timing (j k : Fin 6) (p : Bool) :
    let q := 3 * (target j k p).val
    let s := origins (kit j k) j k
    ∃ u, (0 < q → Visit (plan j) (plan k) (deals (kit j k)) (clock q) u) ∧
      (q = 0 → u = witness j k) ∧
      u.stock.length = 2*q ∧ opened u p = 0 ∧
      plays (plan j) (plan k) 2 s p (clock q) u = q ∧
      play (plan j) (plan k) 2 s (clock q) u = witness j k := by
  let q := 3 * (target j k p).val
  obtain ⟨u,z,v,he,h⟩ := prefix_at (kit j k) j k q (by unfold q;omega)
  have hc := congrArg Position.cols (h p le_rfl)
  change u.cols p = fun _ => [] at hc
  have size : u.stock.length = 2*q := by rw [z.deck,stock_length _ _ z.size]
  refine ⟨u,v,?_,size,by simp [opened,hc],(remaining _ j k z p le_rfl).1,he⟩
  intro zero
  have empty := List.length_eq_zero_iff.mp (size.trans (by rw [show q = 0 from zero]))
  rw [Counts.empty_play u empty] at he
  exact he

end LostCities.Budget.Triple.Pair
