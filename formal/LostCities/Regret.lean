import LostCities.Visit

/-! Quantitative link between a concrete, observable terminal mistake
and the combined unilateral improvement (NashConv, without division by 2). -/
noncomputable section
open scoped Classical
namespace LostCities.Finish
open LastTurn Counts Redundancy

theorem idempotent (i : Plan) : improve (improve i) = improve i := by
  funext u
  simp only [improve]
  split_ifs <;> simp_all

/-- Replacing both strategies by repaired versions cannot increase the
gap against *any fixed pair* of deviations. -/
theorem gap_contracts (x y a b : Strategy) :
    value a (repaired y) - value (repaired x) b ≤ value a y - value x b :=
  sub_le_sub (value_bounds a y).1 (value_bounds x b).2

theorem repaired_nash {x y : Strategy} (h : IsNash x y) :
    IsNash (repaired x) (repaired y) := by
  have all (a b : Strategy) : value a (repaired y) ≤ value (repaired x) b :=
    (value_bounds a y).1.trans ((h.1 a).trans ((h.2 b).trans (value_bounds x b).2))
  exact ⟨fun a => all a _,fun b => all _ b⟩

def OpenAtEnd (i j : Plan) (ω : Chance) : Prop :=
  ∃ n b, Visit i j ω (n+1) b ∧ b.stock ≠ [] ∧
    EndsHere b n (chosen i j (setup i j ω) n b) ∧
    opened b b.actor < opened (go i j (setup i j ω) n b) b.actor

def openProb (x y : Strategy) :=
  avg x (fun i => avg y (fun j =>
    (∑ ω : Chance, if OpenAtEnd i j ω then (1 : ℝ) else 0) / Fintype.card Chance))

theorem ten (i j : Plan) (ω : Chance) (h : OpenAtEnd i j ω) :
    margin i (improve j) ω + 10 ≤ margin (improve i) j ω := by
  obtain ⟨n,b,hv,hs,he,ho⟩ := h
  have eq := terminal_difference hv hs he
  obtain ⟨hn,hc⟩ := visit_inv hv
  have ht : (turn n).val = 399-n := Nat.mod_eq_of_lt (by omega)
  rw [show 400-(n+1) = (turn n).val by omega] at hc
  let a := chosen i j (setup i j ω) n b
  have best := (optimal b (setup i j ω) n hc hs).2.2 (discard a)
  have loss : now b 0 a + 10 ≤ now b 0 (discard a) := by
    have h1 := opening_cost b (turn n) a ho
    have h2 (m : Move) : points (step b 2 (turn n) m) (!b.actor) = points b (!b.actor) := by
      unfold points; rw [unchanged_other]
    have h3 : points (step b 2 (turn n) (discard a)) b.actor = points b b.actor := by
      unfold points; rw [unchanged_discard]
    change points (step b 2 (turn n) a) b.actor - points (step b 2 (turn n) a) (!b.actor) + 10 ≤
      points (step b 2 (turn n) (discard a)) b.actor - points (step b 2 (turn n) (discard a)) (!b.actor)
    rw [h2,h2,h3]; omega
  have hL : margin i j ω ≤ margin (improve i) j ω := margin_improves i j false ω
  have hR : margin i (improve j) ω ≤ margin i j ω := neg_le_neg_iff.mp (margin_improves i j true ω)
  have cost := loss.trans best
  dsimp only [a] at cost
  dsimp only at eq
  cases ha : b.actor <;> simp only [ha,row,col,signed,Bool.false_eq_true,↓reduceIte] at eq <;> omega

private theorem per_pair (i j : Plan) :
    10 * ((∑ ω : Chance, if OpenAtEnd i j ω then (1 : ℝ) else 0) / Fintype.card Chance) ≤
      payoff (improve i) j - payoff i (improve j) := by
  unfold payoff
  rw [← sub_div,← Finset.sum_sub_distrib,← mul_div_assoc,Finset.mul_sum]
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
  apply Finset.sum_le_sum
  intro ω _
  split
  · rename_i h
    have e := ten i j ω h
    rw [mul_one,le_sub_iff_add_le,add_comm]
    exact_mod_cast e
  · rw [mul_zero,sub_nonneg]
    have hL : margin i j ω ≤ margin (improve i) j ω := margin_improves i j false ω
    have hR : margin i (improve j) ω ≤ margin i j ω := neg_le_neg_iff.mp (margin_improves i j true ω)
    exact Int.cast_le.mpr (hR.trans hL)

private theorem distribute {S : Type} [Fintype S] (x : MatrixGame.Mix S)
    (f g h : S → ℝ) (le : ∀ i, 10 * f i ≤ g i - h i) :
    10 * avg x f ≤ avg x g - avg x h := by
  unfold avg
  rw [Finset.mul_sum,← Finset.sum_sub_distrib]
  apply Finset.sum_le_sum
  intro i _
  rw [mul_left_comm,← mul_sub]
  exact mul_le_mul_of_nonneg_left (le i) (x.property.1 i)

/-- Probability is per match, including both seats, all shuffles and plans.
This bound only counts openings on the actual last action. -/
theorem open_bound (x y : Strategy) :
    10 * openProb x y ≤ value (repaired x) y - value x (repaired y) := by
  rw [row_value,col_value]
  apply distribute
  intro i
  apply distribute
  exact per_pair i

theorem approx_bound (x y : Strategy) (ε : ℝ)
    (h : ∀ a b, value a y - value x b ≤ ε) : openProb x y ≤ ε / 10 :=
  (le_div_iff₀ (by norm_num : (0:ℝ) < 10)).mpr
    ((mul_comm _ _).le.trans ((open_bound x y).trans (h _ _)))

end LostCities.Finish
