import LostCities.SignalSelect
import LostCities.OpenConservation

/-! Reachable empty tables. Forty-two cards must be in piles just after
the first opening when only one stock card is left. -/
noncomputable section
open scoped Classical
namespace LostCities.Finish.Signal
open Counts LastTurn Budget OpenChoice

variable {b : Board} {x y : Plan} {ω : Chance} {n : ℕ} {a : Move}

theorem pile_size (hv : Visit x y ω (n+3) b) (empty : ∀ p, opened b p = 0)
    (ha : legal b a = true) (hp : a.place = true)
    (last : (step b 2 (turn (n+2)) a).stock.length = 1) :
    let d := step b 2 (turn (n+2)) a
    (∑ k, (d.pile k).length) = 42 := by
  let w := fun _ : Card => (1 : ℕ)
  let d := step b 2 (turn (n+2)) a
  have cols (p) := opened_zero p b (empty p)
  have live : b.stock ≠ [] := by
    intro e
    simp [step,resolve_fixed b a ha,e,drawFrom] at last
    cases h : a.source <;> simp [h] at last
  have ht : total w d = 60 := by
    rw [show total w d = total w b from step_total w b 2 _ a live,visit_total w hv]
    simp [w,Card]
  have top : tableWorth w d.cols = 1 := by
    simp only [d,step,resolve_fixed b a ha,hp,↓reduceIte]
    rw [push_board w b]
    simp [tableWorth,rowsWorth,cols,worth,w]
  have count (l : List Card) : worth w l = l.length := by
    induction l with
    | nil => rfl
    | cons a l ih =>
      change 1 + worth w l = _
      rw [List.length_cons,ih,Nat.add_comm]
  have hand : handsWorth w d.hand = 16 := by simp [handsWorth,handWorth,w]
  change d.stock.length = 1 at last
  rw [total,hand,count,last,top,rowsWorth] at ht
  simp_rw [count] at ht
  change (∑ k, (d.pile k).length) = 42
  omega

theorem reachable_iff (hv : Visit x y ω (n+3) b) (empty : ∀ p, opened b p = 0)
    (ha : legal b a = true) (hp : a.place = true)
    (last : (step b 2 (turn (n+2)) a).stock.length = 1)
    (s : Bool → Starts) (c : ℤ) (z : Move)
    (hz : Best (other (step b 2 (turn (n+2)) a)) z) :
    dominates b s c (n+1) a select 1 ↔
      ∀ i, score [b.hand b.actor a.slot] + gain (other (step b 2 (turn (n+2)) a)) z <
        score [b.hand (!b.actor) i] := by
  obtain ⟨bound,hc⟩ := visit_inv hv
  have eq : 400-(n+3) = (turn (n+2)).val := by simp only [turn]; omega
  rw [eq] at hc
  apply opening_select_iff b s c n a (by omega) hc empty ha hp last _ z hz
  by_contra! no
  have size := pile_size hv empty ha hp last
  simp [no] at size

private theorem compare (i j : Card) (g : ℤ) (pos : 0 ≤ g) (hi : 0 < rank i) :
    score [i] + g < score [j] ↔ (rank i : ℤ) + g < rank j := by
  have ne : rank i ≠ 0 := by omega
  by_cases h : rank j = 0 <;> simp [score,ne,h] <;> omega

/-- For a numerical opener add the best available closing gain to its rank.
Dominance requires this adjusted rank to be below all eight rival ranks. -/
theorem rank_iff (hv : Visit x y ω (n+3) b) (empty : ∀ p, opened b p = 0)
    (ha : legal b a = true) (hp : a.place = true)
    (num : 0 < rank (b.hand b.actor a.slot))
    (last : (step b 2 (turn (n+2)) a).stock.length = 1)
    (s : Bool → Starts) (c : ℤ) (z : Move)
    (hz : Best (other (step b 2 (turn (n+2)) a)) z) :
    dominates b s c (n+1) a select 1 ↔
      ∀ i, (rank (b.hand b.actor a.slot) : ℤ) +
        gain (other (step b 2 (turn (n+2)) a)) z < rank (b.hand (!b.actor) i) := by
  rw [reachable_iff hv empty ha hp last s c z hz]
  exact forall_congr' fun i => compare _ _ _ (best_nonneg hz) num

end LostCities.Finish.Signal
