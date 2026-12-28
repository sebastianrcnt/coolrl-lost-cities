import LostCities.Purify

/-! Crossed comparisons lift from paths to mixed strategies. The two
deviation maps need not be identical or be mutual best responses. -/
noncomputable section
open scoped Classical
namespace LostCities.Finish
open LastTurn Counts Redundancy

structure Comparison where
  f : Plan → Plan
  g : Plan → Plan
  le : ∀ i j ω, margin i (g j) ω ≤ margin (f i) j ω

namespace Comparison
variable (d : Comparison)

def F (x : Strategy) : Strategy := stdSimplex.map d.f x
def G (y : Strategy) : Strategy := stdSimplex.map d.g y

theorem pure_le (i j : Plan) : payoff i (d.g j) ≤ payoff (d.f i) j := by
  unfold payoff
  exact div_le_div_of_nonneg_right
    (Finset.sum_le_sum fun ω _ => Int.cast_le.mpr (d.le i j ω)) (Nat.cast_nonneg _)

theorem pure_lt (i j : Plan) (ω : Chance) (h : margin i (d.g j) ω < margin (d.f i) j ω) :
    payoff i (d.g j) < payoff (d.f i) j := by
  unfold payoff
  apply div_lt_div_of_pos_right _ (Nat.cast_pos.mpr chance_positive)
  refine strict_integral _ _ ?_ ω (Int.cast_lt.mpr h)
  exact fun w => Int.cast_le.mpr (d.le i j w)

theorem at_f (x y : Strategy) :
    value (d.F x) y = avg x (fun i => avg y (payoff (d.f i))) := by
  unfold value F
  rw [expected_avg,avg_map]
  simp only [Function.comp_def]

theorem at_g (x y : Strategy) :
    value x (d.G y) = avg x (fun i => avg y (fun j => payoff i (d.g j))) := by
  unfold value G
  rw [expected_avg]
  exact congrArg (avg x) (funext fun i => avg_map _ _ (payoff i))

theorem ordered (x y : Strategy) : value x (d.G y) ≤ value (d.F x) y := by
  rw [at_f,at_g]
  exact avg_mono x fun i => avg_mono y (d.pure_le i)

/-- A best response to the new strategy can be countered by a deviation
against the old one with at least as large a margin. -/
theorem contracts (x y a b : Strategy) :
    value a (d.G y) - value (d.F x) b ≤ value (d.F a) y - value x (d.G b) :=
  sub_le_sub (d.ordered a y) (d.ordered x b)

theorem nash {x y : Strategy} (h : IsNash x y) : IsNash (d.F x) (d.G y) := by
  have all (a b : Strategy) : value a (d.G y) ≤ value (d.F x) b :=
    (d.ordered a y).trans ((h.1 _).trans ((h.2 _).trans (d.ordered x b)))
  exact ⟨fun a => all a _,fun b => all _ b⟩

theorem equal {x y : Strategy} (h : IsNash x y) {i j : Plan}
    (hi : 0 < x.val i) (hj : 0 < y.val j) (ω : Chance) :
    margin i (d.g j) ω = margin (d.f i) j ω := by
  refine le_antisymm (d.le i j ω) ?_
  by_contra! lt
  have he : value (d.F x) y ≤ value x (d.G y) := (h.1 _).trans (h.2 _)
  rw [at_f,at_g] at he
  exact (not_lt.mpr he) (avg_lt x (fun u => avg_mono y (d.pure_le u)) hi
    (avg_lt y (d.pure_le i) hj (d.pure_lt i j ω lt)))
end Comparison

namespace Close

def cert : Comparison := ⟨close,close,crossed⟩

theorem preserves {x y : Strategy} (h : IsNash x y) : IsNash (cert.F x) (cert.G y) :=
  cert.nash h

variable {x y : Strategy} {i j : Plan} {ω : Chance} {n : ℕ} {b : Board}

theorem zero {x y : Strategy} (h : IsNash x y) {i j : Plan} (hi : 0 < x.val i)
    (hj : 0 < y.val j) (ω : Chance) : spread i j ω = 0 :=
  sub_eq_zero.mpr (cert.equal h hi hj ω).symm

theorem best_two (h : IsNash x y) (hi : 0 < x.val i) (hj : 0 < y.val j)
    (hv : Visit i j ω (n+1) b) (hd : Takes b (chosen i j (setup i j ω) n b)) (m : Move) :
    now b 0 m ≤ now b 0 (chosen i j (setup i j ω) n b) := by
  obtain ⟨hn,hc⟩ := visit_inv hv
  have ht : (turn n).val = 399-n := Nat.mod_eq_of_lt (by omega)
  rw [show 400-(n+1) = (turn n).val by omega] at hc
  have live : b.stock ≠ [] := by intro e; have := hd.1; simp [e] at this
  have he := at_draw hv hd
  rw [zero h hi hj,loss] at he
  exact ((optimal b _ _ hc live).2.2 m).trans (sub_nonpos.mp he)

theorem best_one (h : IsNash x y) (hi : 0 < x.val i) (hj : 0 < y.val j)
    (hv : Visit i j ω (n+1+1) b) (hd : Takes b (chosen i j (setup i j ω) (n+1) b))
    (m : Move) :
    let s := setup i j ω
    let d := go i j s (n+1) b
    now d 0 m ≤ now d 0 (chosen i j s n d) := by
  let s := setup i j ω
  let a := chosen i j s (n+1) b
  let d := go i j s (n+1) b
  let z := select (view b s (n+1))
  obtain ⟨hn,hc⟩ := visit_inv hv
  have ht : (turn (n+1)).val = 399-(n+1) := Nat.mod_eq_of_lt (by omega)
  rw [show 400-(n+1+1) = (turn (n+1)).val by omega] at hc
  have live : b.stock ≠ [] := by intro e; have := hd.1; simp [e] at this
  have hz : Best b z := optimal b s (n+1) hc live
  have he : rule b z a = a := (fix_spec b a z hd hz).2.2
    (le_antisymm (hz.2.2 _) (best_two h hi hj hv hd z))
  have eq := zero h hi hj ω
  rw [at_two hv hd.1.ge,same_action i j s (n+1) b hc live he] at eq
  have hd1 : d.stock.length = 1 := drops _ _ _ hd
  have live' : d.stock ≠ [] := by intro e; simp [e] at hd1
  have hc' : Consistent d (turn n).val := advance b n (by omega) hc a
  have bound := one i j s n (by omega) d hc' hd1
  rw [loss,eq] at bound
  exact ((optimal d s n hc' live').2.2 m).trans (sub_nonpos.mp bound)

theorem no_open {s : Bool → Starts}
    (best : ∀ m, now b 0 m ≤ now b 0 (chosen i j s n b)) :
    opened (go i j s n b) b.actor = opened b b.actor := by
  apply le_antisymm _ (count_mono b _ _)
  by_contra! ho
  have h := opening_cost b (turn n) (chosen i j s n b) ho
  have eq (a : Move) : points (step b 2 (turn n) a) (!b.actor) = points b (!b.actor) := by
    unfold points; rw [unchanged_other]
  let a := chosen i j s n b
  have e := best (discard a)
  change points (step b 2 (turn n) (discard a)) b.actor -
    points (step b 2 (turn n) (discard a)) (!b.actor) ≤
    points (step b 2 (turn n) a) b.actor - points (step b 2 (turn n) a) (!b.actor) at e
  have de : points (step b 2 (turn n) (discard a)) b.actor = points b b.actor := by
    unfold points; rw [unchanged_discard]
  rw [eq,eq,de] at e
  dsimp only [a] at e
  omega

/-- On every equilibrium path, neither the move that takes the
penultimate stock card nor the immediate reply can open an expedition.
The reply is allowed to take a pile. -/
theorem both_counts (h : IsNash x y) (hi : 0 < x.val i) (hj : 0 < y.val j)
    (hv : Visit i j ω (n+1+1) b) (hd : Takes b (chosen i j (setup i j ω) (n+1) b)) :
    let s := setup i j ω
    let d := go i j s (n+1) b
    opened d b.actor = opened b b.actor ∧
      opened (go i j s n d) d.actor = opened d d.actor := by
  exact ⟨no_open (best_two h hi hj hv hd),
    no_open (best_one h hi hj hv hd)⟩
end Close
end LostCities.Finish
