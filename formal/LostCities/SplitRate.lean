import LostCities.SplitStock

/-! Opening-rate bounds for the chosen pair of mixed strategies. No
replacement opponent is used in any expectation in this file. -/
noncomputable section
open scoped Classical
namespace LostCities.SplitStock
open Denial OpeningTarget Counts Redundancy Finish

/-- Change just the order of the deck in round r, retaining the coin. -/
def change (r : Round) (ω : Chance) (d : Deal) : Chance :=
  Function.update ω r (d,(ω r).2)

private def exchange (r : Round) : Chance × Deal → Chance × Deal :=
  fun w => (change r w.1 w.2, (w.1 r).1)

private theorem twice (r : Round) : Function.Involutive (exchange r) := by
  intro w
  simp [exchange,change]

private theorem prior_change (x y : Plan) (ω : Chance) (r : Round) (d : Deal) :
    prior x y (change r ω d) r = prior x y ω r := by
  have keep (s : MatchState) (u : Round) (hne : u ≠ r) :
      nextRound x y (change r ω d) s u = nextRound x y ω s u := by
    simp only [nextRound,change,Function.update_of_ne hne]
  unfold prior
  split
  · rfl
  next h0 =>
    split
    · exact keep _ 0 (Ne.symm h0)
    next h1 =>
      unfold pre
      rw [keep _ 1 (Ne.symm h1),keep _ 0 (Ne.symm h0)]

private theorem local_many (x y : Plan) (ω : Chance) (r : Round) :
    ∃ f : Code ↪ Deal, ∀ a : Code, Narrow (finalBoard false x y (change r ω (f a)) r) r := by
  obtain ⟨f,h⟩ := many_deals x y (prior x y ω r) r (ω r).2
  refine ⟨f,fun a => ?_⟩
  simp only [finalBoard,Bool.false_eq_true,↓reduceIte,prior_change]
  exact h a _ (by simp [change])

def epsilon : ℝ := (Fintype.card Code : ℝ) / Fintype.card Deal

theorem epsilon_eq :
    epsilon = ((Nat.factorial 12 : ℝ)^5 / (Nat.factorial 60 : ℝ)) := by
  unfold epsilon Code Deal Color Card
  rw [Fintype.card_fun, Fintype.card_perm, Fintype.card_fin, Fintype.card_fin,
    Fintype.card_perm, Fintype.card_fin, Nat.cast_pow]

theorem epsilon_pos : 0 < epsilon :=
  div_pos (Nat.cast_pos.mpr Fintype.card_pos) (Nat.cast_pos.mpr Fintype.card_pos)

private theorem inject_bound {A B : Type} [Fintype A] [Fintype B] (f : B → ℝ)
    (nn : ∀ b, 0 ≤ f b) (q : ℝ) (e : A ↪ B) (h : ∀ a, q ≤ f (e a)) :
    (Fintype.card A : ℝ) * q ≤ ∑ b, f b := by
  calc
    _ = ∑ _ : A, q := by rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    _ ≤ ∑ a : A, f (e a) := Finset.sum_le_sum fun a _ => h a
    _ = ∑ b ∈ Finset.univ.map e, f b := (Finset.sum_map _ e f).symm
    _ ≤ _ := Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) (fun b _ _ => nn b)

private theorem mass (r : Round) (f : Chance → ℝ) (nn : ∀ ω, 0 ≤ f ω)
    (q : ℝ) (h : ∀ ω, ∃ e : Code ↪ Deal, ∀ a, q ≤ f (change r ω (e a))) :
    q * epsilon ≤ (∑ ω, f ω) / Fintype.card Chance := by
  have pos : 0 < (Fintype.card Deal : ℝ) := Nat.cast_pos.mpr Fintype.card_pos
  have pos' : 0 < (Fintype.card Chance : ℝ) := Nat.cast_pos.mpr Fintype.card_pos
  let e : Chance × Deal ≃ Chance × Deal := ⟨exchange r,exchange r,twice r,twice r⟩
  rw [epsilon,← mul_div_assoc,mul_comm q, div_le_div_iff₀ pos pos']
  calc
    (Fintype.card Code : ℝ) * q * (Fintype.card Chance : ℝ) = ∑ _ : Chance, (Fintype.card Code : ℝ) * q := by rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul,mul_comm]
    _ ≤ ∑ ω : Chance, ∑ d, f (change r ω d) := by
      apply Finset.sum_le_sum
      intro ω _
      obtain ⟨d,hd⟩ := h ω
      exact inject_bound _ (fun j => nn (change r ω j)) q d hd
    _ = ∑ w : Chance × Deal, f (e w).1 := by rw [Fintype.sum_prod_type];rfl
    _ = ∑ w : Chance × Deal, f w.1 := Equiv.sum_comp e (fun w => f w.1)
    _ = _ := by rw [Fintype.sum_prod_type];simp only [Finset.sum_const,Finset.card_univ,nsmul_eq_mul,← Finset.mul_sum];rw [mul_comm]

def joint (x y : Strategy) (f : Plan → Plan → Chance → ℝ) :=
  avg x fun i => avg y fun j => (∑ ω, f i j ω) / Fintype.card Chance

private theorem lower (x y : Strategy) (q : ℝ) (f : Plan → Plan → Chance → ℝ)
    (h : ∀ i j, q ≤ (∑ ω, f i j ω) / Fintype.card Chance) :
    q ≤ joint x y f := by
  have aux (u : Strategy) (g : Plan → ℝ) (hg : ∀ a, q ≤ g a) : q ≤ avg u g := by
    calc
      _ = ∑ a, u.val a * q := by rw [← Finset.sum_mul,u.property.2,one_mul]
      _ ≤ _ := Finset.sum_le_sum (fun i _ => mul_le_mul_of_nonneg_left (hg i) (u.property.1 i))
  exact aux x _ fun i => aux y _ (h i)

private theorem affine (x y : Strategy) (a b c : ℝ) (f g : Plan → Plan → Chance → ℝ) :
    joint x y (fun i j ω => a + b * f i j ω + c * g i j ω) =
      a + b * joint x y f + c * joint x y g := by
  have pos : (Fintype.card Chance : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  have aux {S : Type} [Fintype S] (u : MatrixGame.Mix S) (m n : S → ℝ) :
      avg u (fun i => a + b * m i + c * n i) = a + b * avg u m + c * avg u n := by
    simp only [avg,mul_add, Finset.sum_add_distrib,Finset.mul_sum]
    rw [← Finset.sum_mul,u.property.2,one_mul]
    congr 1
    · congr 1;apply Finset.sum_congr rfl; intros;ring
    · apply Finset.sum_congr rfl;intros;ring
  have eq (i j : Plan) :
      (∑ ω, (a + b * f i j ω + c * g i j ω)) / Fintype.card Chance =
      a + b * ((∑ ω, f i j ω) / Fintype.card Chance) +
        c * ((∑ ω, g i j ω) / Fintype.card Chance) := by
    simp only [Finset.sum_add_distrib,← Finset.mul_sum,Finset.sum_const,
      Finset.card_univ,nsmul_eq_mul,add_div]
    rw [mul_comm (Fintype.card Chance : ℝ) a,mul_div_cancel_right₀ _ pos,mul_div_assoc,mul_div_assoc]
  unfold joint
  simp_rw [eq,aux]

def meanOpened (x y : Strategy) (r : Round) : ℝ :=
  joint x y (fun i j ω => total (finalBoard false i j ω r)) / 2

def supplyRate (x y : Strategy) (r : Round) (k : ℕ) : ℝ :=
  joint x y (fun i j ω => if k ≤ suppliedColors (finalBoard false i j ω r) r then 1 else 0)

private theorem total_max (b : Board) : (total b : ℝ) ≤ 10 := by
  have h := Nat.add_le_add (opened_le_five b false) (opened_le_five b true)
  exact_mod_cast (show total b ≤ 10 from h)

/-- For any pair of independent plan draws, either there is a deficit
from opening five each, or some mass comes from games in which at least
k distinct colors have pile-supplied expeditions. The denominator is one
round's shuffle space, with other rounds and coin flips held fixed. -/
theorem tradeoff (x y : Strategy) (r : Round) (k : ℕ) (hk : k ≤ 4) :
    (5 - (k : ℝ)) * epsilon ≤
      10 - 2 * meanOpened x y r + (5 - (k : ℝ)) * supplyRate x y r k := by
  let f (i j : Plan) (ω : Chance) : ℝ := total (finalBoard false i j ω r)
  let g (i j : Plan) (ω : Chance) : ℝ :=
    if k ≤ suppliedColors (finalBoard false i j ω r) r then 1 else 0
  let q := 5 - (k : ℝ)
  have hq : 0 ≤ q := sub_nonneg.mpr (by exact_mod_cast hk.trans (show 4 ≤ 5 by decide))
  have nn (i j : Plan) (ω : Chance) : 0 ≤ 10 + -1 * f i j ω := by
    have h : f i j ω ≤ 10 := total_max _
    linarith
  have h : q * epsilon ≤
      joint x y (fun i j ω => 10 + -1 * f i j ω + q * g i j ω) := by
    apply lower
    intro i j
    apply mass r
    · intro ω
      apply add_nonneg (nn i j ω)
      apply mul_nonneg hq
      unfold g;split <;> norm_num
    · intro ω
      obtain ⟨e,he⟩ := local_many i j ω r
      refine ⟨e,fun a => ?_⟩
      have hd := he a
      unfold g
      split
      · rw [mul_one]; exact le_add_of_nonneg_left (nn _ _ _)
      next lt =>
        have hbound := opening_bound hd
        have hsum : total (finalBoard false i j (change r ω (e a)) r) + 5 ≤ 10 + k := by omega
        have hc : f i j (change r ω (e a)) + 5 ≤ 10 + (k : ℝ) := by unfold f;exact_mod_cast hsum
        unfold q;linarith
  rw [affine] at h
  change q * epsilon ≤ 10 - 2 * (joint x y f / 2) + q * joint x y g
  linarith

/-- Under this observable restriction the *actual* mean falls below five. -/
theorem below_five (x y : Strategy) (r : Round)
    (small : supplyRate x y r 4 < epsilon) : meanOpened x y r < 5 := by
  have h := tradeoff x y r 4 le_rfl
  norm_num at h
  linarith

/-- If the maximum is attained by a strategy pair, that pair must sometimes
build entire expeditions from pile pickups in at least four distinct colors. -/
theorem full_requires_supply {x y : Strategy} (r : Round)
    (full : meanOpened x y r = 5) :
    epsilon ≤ supplyRate x y r 4 :=
  le_of_not_gt fun h => (below_five x y r h).ne full


def bothRate (x y : Strategy) (r : Round) : ℝ :=
  joint x y (fun i j ω => if total (finalBoard false i j ω r) = 10 then 1 else 0)

/-- Probability that *both* players open all five, in an actual paired match. -/
theorem both_bound (x y : Strategy) (r : Round) :
    bothRate x y r ≤ 1 - epsilon + supplyRate x y r 4 := by
  let f (i j : Plan) (ω : Chance) : ℝ := if total (finalBoard false i j ω r) = 10 then 1 else 0
  let g (i j : Plan) (ω : Chance) : ℝ :=
    if 4 ≤ suppliedColors (finalBoard false i j ω r) r then 1 else 0
  have h : 1 * epsilon ≤ joint x y (fun i j ω => 1 + -1 * f i j ω + 1 * g i j ω) := by
    apply lower
    intro i j
    apply mass r
    · intro ω
      unfold f g
      split_ifs <;> norm_num
    · intro ω
      obtain ⟨e,he⟩ := local_many i j ω r
      refine ⟨e,fun a => ?_⟩
      have hbound := opening_bound (he a)
      unfold f g
      split_ifs <;> first | norm_num1; done | exfalso; omega
  rw [affine] at h
  change joint x y f ≤ 1 - epsilon + joint x y g
  linarith

/-- With no fourth pile-supplied color, simultaneous all-five play and
an average of five each are both impossible. -/
theorem few_supplies (x y : Strategy) (r : Round) (h : supplyRate x y r 4 = 0) :
    meanOpened x y r ≤ 5 - epsilon / 2 ∧ bothRate x y r ≤ 1 - epsilon := by
  have h1 := tradeoff x y r 4 le_rfl
  have h2 := both_bound x y r
  rw [h] at h1 h2
  norm_num at h1
  constructor <;> linarith


private theorem avg_const (x : Strategy) (z : ℝ) : avg x (fun _ => z) = z := by
  rw [avg,← Finset.sum_mul,x.property.2,one_mul]

/-- One deficit on a positive-weight pair of plans suffices for a strict
opening deficit, even when the two strategies can otherwise recycle freely. -/
theorem one_deficit {x y : Strategy} {i j : Plan} (hi : 0 < x.val i) (hj : 0 < y.val j)
    (r : Round) (ω : Chance) (miss : total (finalBoard false i j ω r) < 10) :
    meanOpened x y r < 5 := by
  let f (a b : Plan) (w : Chance) : ℝ := total (finalBoard false a b w r)
  let g (a b : Plan) := (∑ w, f a b w) / Fintype.card Chance
  have pos : 0 < (Fintype.card Chance : ℝ) := Nat.cast_pos.mpr Fintype.card_pos
  have c : (∑ _ : Chance, (10 : ℝ)) = 10 * Fintype.card Chance := by
    rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_comm]
  have bound (a b : Plan) : g a b ≤ 10 := by
    unfold g
    rw [div_le_iff₀ pos,← c]
    exact Finset.sum_le_sum fun w _ => total_max _
  have strict : g i j < 10 := by
    unfold g
    rw [div_lt_iff₀ pos,← c]
    exact strict_integral _ _ (fun _ => total_max _) ω (by unfold f; exact_mod_cast miss)
  have lt : avg x (fun a => avg y (g a)) < avg x (fun _ => avg y (fun _ => 10)) :=
    avg_lt x (fun a => avg_mono y (bound a)) hi (avg_lt y (bound i) hj strict)
  rw [avg_const,avg_const] at lt
  change avg x (fun a => avg y (g a)) / 2 < 5
  linarith

/-- A positive-weight pair need only have a three-color pickup cap on *one*
prior history, with its current seat order and coin fixed. No restriction
on any other histories or plan pairs is needed. -/
theorem support_strict {x y : Strategy} {i j : Plan} (hi : 0 < x.val i) (hj : 0 < y.val j)
    (r : Round) (ω : Chance)
    (limited : ∀ d : Deal, suppliedColors (finalBoard false i j (change r ω d) r) r ≤ 3) :
    meanOpened x y r < 5 := by
  obtain ⟨f,hf⟩ := local_many i j ω r
  let a : Code := fun _ => Equiv.refl _
  apply one_deficit hi hj r (change r ω (f a))
  have := opening_bound (hf a)
  have := limited (f a)
  omega

end LostCities.SplitStock
