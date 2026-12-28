import LostCities.CountGap

noncomputable section
open scoped Classical
namespace LostCities.Range
open MatrixGame Counts

private theorem generalBound {S Ω : Type} [Fintype S] [Fintype Ω] [Nonempty Ω]
    (c : Round → S → S → Ω → ℕ) (cap : ∀ r i j ω, c r i j ω ≤ 5) (f g : ℕ → ℝ) (a b : ℝ)
    (h : ∀ k, k ≤ 5 → f k ≤ a + b * g k) (x y : Mix S) :
    let obs := fun (v : ℕ → ℝ) (i j : S) =>
      (∑ ω : Ω, ∑ r : Round, v (c r i j ω)) / (3 * Fintype.card Ω)
    expected (obs f) x y ≤ a + b * expected (obs g) x y := by
  intro obs
  have point (i j : S) : obs f i j ≤ a + b * obs g i j := by
    have cmp := Finset.sum_le_sum (s := Finset.univ) (fun ω _ =>
      Finset.sum_le_sum (s := Finset.univ) (fun r _ =>
        h (c r i j ω) (cap r i j ω)))
    unfold obs
    refine (div_le_div_of_nonneg_right cmp (by positivity : (0:ℝ) ≤ 3 * Fintype.card Ω)).trans ?_
    simp only [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const, Finset.card_univ,
      nsmul_eq_mul, Round, Fintype.card_fin, Nat.cast_ofNat]
    have pos : (0:ℝ) < Fintype.card Ω := by exact_mod_cast Fintype.card_pos
    field_simp
    exact le_of_eq (by ring)
  have step (s : Mix S) (u v : S → ℝ) (cmp : ∀ i, u i ≤ a + b * v i) :
      ∑ i, s.val i * u i ≤ a + b * ∑ i, s.val i * v i := by
    calc
      _ ≤ ∑ i, s.val i * (a + b * v i) :=
        Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (cmp i) (s.property.1 i)
      _ = _ := by
        simp_rw [mul_add, mul_left_comm _ b, Finset.sum_add_distrib, ← Finset.sum_mul,
          ← Finset.mul_sum, s.property.2, one_mul]
  exact step x _ _ (fun i => step y _ _ (point i))

private theorem liftBound (p : Bool) (f g : ℕ → ℝ) (a b : ℝ)
    (h : ∀ k, k ≤ 5 → f k ≤ a + b * g k) (x y : Strategy) :
    metric (observations p f) x y ≤ a + b * metric (observations p g) x y := by
  exact generalBound (count p) (fun _ _ _ _ => opened_le_five _ _) f g a b h x y

theorem five_bounds (p : Bool) (x y : Strategy) :
    5 * metric (frequency p 5) x y ≤ metric (average p) x y ∧
    metric (average p) x y ≤ 4 + metric (frequency p 5) x y := by
  let f : ℕ → ℝ := fun k => if k = 5 then 1 else 0
  have l := liftBound p f Nat.cast 0 (1/5) (by
    intro k hk
    unfold f
    split
    · subst k; norm_num
    · positivity) x y
  have r := liftBound p Nat.cast f 4 1 (by
    intro k hk
    unfold f
    split
    · subst k; norm_num
    · have t : (k:ℝ) ≤ 4 := by exact_mod_cast (show k ≤ 4 by omega)
      simpa using t) x y
  change 5 * metric (observations p f) x y ≤ metric (observations p Nat.cast) x y ∧
    metric (observations p Nat.cast) x y ≤ 4 + metric (observations p f) x y
  constructor <;> linarith

theorem ninety_nine (p : Bool) (x y : Strategy) (h : 4.99 ≤ metric (average p) x y) :
    0.99 ≤ metric (frequency p 5) x y := by linarith [(five_bounds p x y).2]

end LostCities.Range
