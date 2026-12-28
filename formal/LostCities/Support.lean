import LostCities.Correction

/-! Ex-post optimality on the support of a Nash profile follows here only
because the improvement is observation-legal and uniformly harmless. -/
noncomputable section
open scoped Classical
namespace LostCities.Finish
open LastTurn Counts Redundancy

def repaired (x : Strategy) : Strategy := stdSimplex.map improve x

theorem strict_integral {A : Type} [Fintype A] (f g : A → ℝ)
    (h : ∀ a, f a ≤ g a) (u : A) (hu : f u < g u) :
    (∑ a, f a) < ∑ a, g a :=
  Finset.sum_lt_sum (fun a _ => h a) ⟨u, Finset.mem_univ _,hu⟩

theorem left_weak (x y : Plan) : payoff x y ≤ payoff (improve x) y := by
  unfold payoff
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
  apply Finset.sum_le_sum
  intro ω _
  apply Int.cast_le.mpr
  exact margin_improves x y false ω

theorem right_weak (x y : Plan) : payoff x (improve y) ≤ payoff x y := by
  unfold payoff
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
  apply Finset.sum_le_sum
  intro ω _
  apply Int.cast_le.mpr
  exact neg_le_neg_iff.mp (margin_improves x y true ω)

theorem left_strict (x y : Plan) (w : Chance)
    (ht : margin x y w < margin (improve x) y w) :
    payoff x y < payoff (improve x) y := by
  unfold payoff
  apply div_lt_div_of_pos_right _ (Nat.cast_pos.mpr chance_positive)
  refine strict_integral _ _ ?_ w (Int.cast_lt.mpr ht)
  intro ω
  apply Int.cast_le.mpr
  exact margin_improves x y false ω

theorem right_strict (x y : Plan) (w : Chance)
    (ht : margin x (improve y) w < margin x y w) :
    payoff x (improve y) < payoff x y := by
  unfold payoff
  apply div_lt_div_of_pos_right _ (Nat.cast_pos.mpr chance_positive)
  refine strict_integral _ _ ?_ w (Int.cast_lt.mpr ht)
  intro ω
  apply Int.cast_le.mpr
  exact neg_le_neg_iff.mp (margin_improves x y true ω)

theorem avg_mono {S : Type} [Fintype S] (x : MatrixGame.Mix S)
    {f g : S → ℝ} (h : ∀ i, f i ≤ g i) : avg x f ≤ avg x g :=
  Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (h i) (x.property.1 i)

theorem avg_lt {S : Type} [Fintype S] (x : MatrixGame.Mix S)
    {f g : S → ℝ} (h : ∀ i, f i ≤ g i) {a : S} (ha : 0 < x.val a) (hh : f a < g a) :
    avg x f < avg x g :=
  strict_integral _ _ (fun i => mul_le_mul_of_nonneg_left (h i) (x.property.1 i))
    a (mul_lt_mul_of_pos_left hh ha)

theorem row_value (x y : Strategy) :
    value (repaired x) y = avg x (fun i => avg y (payoff (improve i))) := by
  unfold value repaired
  rw [expected_avg,avg_map]
  simp only [Function.comp_def]

theorem col_value (x y : Strategy) :
    value x (repaired y) = avg x (fun i => avg y (fun j => payoff i (improve j))) := by
  unfold value repaired
  rw [expected_avg]
  exact congrArg (avg x) (funext fun i => avg_map _ _ (payoff i))

theorem value_bounds (x y : Strategy) :
    value x (repaired y) ≤ value x y ∧ value x y ≤ value (repaired x) y := by
  rw [row_value,col_value]
  unfold value
  rw [expected_avg]
  exact ⟨avg_mono x fun i => avg_mono y (right_weak i),
    avg_mono x fun i => avg_mono y (left_weak i)⟩

/-- If x,y admit at most ε units of combined unilateral improvement,
then the sum of the two last-decision gains cannot exceed ε. -/
theorem regret_bound (x y : Strategy) (ε : ℝ)
    (approx : ∀ a b, value a y - value x b ≤ ε) :
    0 ≤ (value (repaired x) y - value x y) + (value x y - value x (repaired y)) ∧
      (value (repaired x) y - value x y) + (value x y - value x (repaired y)) ≤ ε := by
  obtain ⟨lo,hi⟩ := value_bounds x y
  exact ⟨add_nonneg (sub_nonneg.mpr hi) (sub_nonneg.mpr lo),
    by rw [sub_add_sub_cancel]; exact approx _ _⟩

theorem support_equal {x y : Strategy} (h : IsNash x y) {i j : Plan}
    (hi : 0 < x.val i) (hj : 0 < y.val j) (ω : Chance) (p : Bool) :
    margin (row p i) (col p j) ω = margin i j ω := by
  cases p with
  | false =>
    change margin (improve i) j ω = _
    refine le_antisymm ?_ (margin_improves i j false ω)
    by_contra! hh
    apply (not_lt.mpr (h.1 (repaired x)))
    rw [row_value]
    unfold value
    rw [expected_avg]
    exact avg_lt x (fun a => avg_mono y (left_weak a)) hi
      (avg_lt y (left_weak i) hj (left_strict i j ω hh))
  | true =>
    change margin i (improve j) ω = _
    refine le_antisymm (neg_le_neg_iff.mp (margin_improves i j true ω)) ?_
    by_contra! hh
    apply (not_lt.mpr (h.2 (repaired y)))
    rw [col_value]
    unfold value
    rw [expected_avg]
    exact avg_lt x (fun a => avg_mono y (right_weak a)) hi
      (avg_lt y (right_weak i) hj (right_strict i j ω hh))
end LostCities.Finish
