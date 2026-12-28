import LostCities.FullSupport

/-! Even after identifying payoff-equivalent plans, an optimal strategy
cannot give positive mass to every equivalence class. -/
noncomputable section
open scoped Classical
namespace LostCities.Finish
open LastTurn Counts Redundancy

def Covers (p : Bool) (x : Strategy) : Prop :=
  ∀ i : Plan, ∃ j, 0 < x.val j ∧ ∀ a : Plan,
    (if p then payoff a j else payoff j a) = (if p then payoff a i else payoff i a)

/-- Ordinary turn 44 (not the ply cap), and the fifth color is in hand.
Taking the last stock card as one opens that color is strictly worse. -/
theorem strict_pair :
    ∃ i j, payoff i (improve j) < payoff i j := by
  obtain ⟨m,hl,hd,_,loss⟩ := losing_open_reachable 4 (by decide)
  let i := policy 4
  let j := late 4 m
  let b := trace 4 43
  have hv : Visit i j sample (356+1) b := visit_before 4 m 43 le_rfl
  have hs : b.stock.length = 1 := (last_stock_counts 4 (by decide)).1
  have live : b.stock ≠ [] := by intro e; simp [e] at hs
  have ha : b.actor = true := (trace_clock 4 43 (by decide)).2
  have move : chosen i j (setup i j sample) 356 b = m := by
    simp [chosen,ha,j,late,view,show turn 356 = 43 from rfl]
  have he : EndsHere b 356 (chosen i j (setup i j sample) 356 b) :=
    .inr ⟨hs,by rw [move,resolve_fixed _ _ hl,hd]⟩
  have eq := terminal_difference hv live he
  have con := (visit_inv hv).2
  have best := (optimal b (setup i j sample) 356 con live).2.2 (discard m)
  have ls : now b 0 m + 10 ≤ now b 0 (discard m) := by
    have hs' := loss i j
    rw [immediate _ hs m hd,immediate _ hs (discard m) rfl,zero_add,zero_add] at hs'
    exact hs'
  dsimp only at eq
  rw [move,ha] at eq
  change -margin i (improve j) sample - -margin i j sample = _ at eq
  refine ⟨i,j,right_strict i j sample ?_⟩
  omega

private theorem optimal_column {x y : Strategy} (h : IsNash x y)
    (j : Plan) (hj : 0 < y.val j) : value x (purePlan j) = value x y := by
  refine le_antisymm ?_ (h.2 _)
  by_contra! bad
  have lo (a) := h.2 (purePlan a)
  have lt : avg y (fun _ => value x y) < avg y (fun a => value x (purePlan a)) :=
    avg_lt y lo hj bad
  have e : avg y (fun a => value x (purePlan a)) = value x y := by
    simp only [avg,pure_right]
    unfold value MatrixGame.expected
    simp_rw [Finset.mul_sum]
    conv_lhs => rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro a _
    apply Finset.sum_congr rfl
    intro c _
    ring
  rw [e] at lt
  unfold avg at lt
  rw [← Finset.sum_mul,y.property.2,one_mul] at lt
  exact lt_irrefl _ lt

theorem not_cover_both {x y : Strategy} (h : IsNash x y) :
    ¬ (Covers false x ∧ Covers true y) := by
  rintro ⟨hx,hy⟩
  obtain ⟨i,j,strict⟩ := strict_pair
  obtain ⟨i',hi,ei⟩ := hx i
  obtain ⟨j',hj,ej⟩ := hy j
  simp only [Bool.false_eq_true,↓reduceIte] at ei ej
  have eq : value x (purePlan j) = value x y := by
    rw [← optimal_column h j' hj,pure_right,pure_right]
    simp only [ej]
  have lt : value x (purePlan (improve j)) < value x (purePlan j) := by
    rw [pure_right,pure_right]
    have step : payoff i' (improve j) < payoff i' j := by rw [ei,ei]; exact strict
    exact avg_lt x (f := fun a => payoff a (improve j)) (g := fun a => payoff a j)
      (fun a => right_weak a j) hi step
  exact (not_lt.mpr (h.2 _)) (lt.trans_eq eq)

theorem mirror_cover {x : Strategy} {p : Bool} (h : Covers p x) : Covers (!p) (mirror x) := by
  intro i
  obtain ⟨j,hj,he⟩ := h (swapPlan i)
  refine ⟨swapPlan j,?_,?_⟩
  · change 0 < x.val (swapPlan.symm (swapPlan j))
    rwa [Equiv.symm_apply_apply]
  intro a
  have h1 := he (swapPlan a)
  have h2 := payoff_swap (swapPlan a) (swapPlan i)
  have h3 := payoff_swap (swapPlan i) (swapPlan a)
  have h4 := payoff_swap (swapPlan a) j
  have h5 := payoff_swap j (swapPlan a)
  simp only [swapPlan_swapPlan] at h2 h3 h4 h5
  cases p <;> simp only [Bool.not_true,Bool.not_false,Bool.false_eq_true,↓reduceIte] at h1 ⊢
  · exact h5.trans ((congrArg Neg.neg h1).trans h3.symm)
  · exact h4.trans ((congrArg Neg.neg h1).trans h2.symm)

theorem neither_covers {x y : Strategy} (h : IsNash x y) :
    ¬ Covers false x ∧ ¬ Covers true y := by
  have g := symmetric_nash h
  exact ⟨fun hx => not_cover_both (cross_equilibrium h g).1 ⟨hx,mirror_cover hx⟩,
    fun hy => not_cover_both (cross_equilibrium g h).1 ⟨mirror_cover hy,hy⟩⟩

end LostCities.Finish
