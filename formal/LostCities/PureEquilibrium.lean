import LostCities.Regret
import Mathlib.Data.Fintype.Pigeonhole
import LostCities.CountRange

/-! Pure equilibria of the full three-round game. The second argument
of total is written in the first player's coordinates. -/
noncomputable section
open scoped Classical
namespace LostCities.Pure

def ExistsPair : Prop := ∃ i j : Plan, IsNash (purePlan i) (purePlan j)

def total (i j : Plan) : ℤ := ∑ ω : Chance, margin i (swapPlan j) ω

theorem scaled (i j : Plan) :
    payoff i (swapPlan j) = (total i j : ℝ) / Fintype.card Chance := by
  simp only [payoff,total,Int.cast_sum]

theorem reverse (i j : Plan) : total j i = -total i j := by
  have h := payoff_swap i (swapPlan j)
  rw [swapPlan_swapPlan, scaled, scaled, ← neg_div] at h
  have e := (div_left_inj' (Nat.cast_pos.mpr chance_positive : (0:ℝ) < _).ne').mp h
  exact_mod_cast e

theorem self (i : Plan) : total i i = 0 := by
  have h := reverse i i
  omega

def Safe (i : Plan) : Prop := ∀ j, 0 ≤ total i j

theorem safe_iff (i : Plan) : Safe i ↔ ∀ j, 0 ≤ payoff i j := by
  have d : (0:ℝ) < Fintype.card Chance := Nat.cast_pos.mpr chance_positive
  constructor
  · intro h j
    rw [← swapPlan_swapPlan j,scaled]
    exact div_nonneg (by exact_mod_cast h (swapPlan j)) d.le
  · intro h j
    have e := h (swapPlan j)
    rw [scaled, le_div_iff₀ d,zero_mul] at e
    exact_mod_cast e

theorem pair_iff (i j : Plan) :
    IsNash (purePlan i) (purePlan (swapPlan j)) ↔ Safe i ∧ Safe j := by
  rw [safe_iff,safe_iff]
  have flip (k : Plan) : payoff k (swapPlan j) = - payoff j (swapPlan k) := by
    simpa using payoff_swap j (swapPlan k)
  have eval (x y : Plan) : value (purePlan x) (purePlan y) = payoff x y := by
    rw [pure_left]
    simp [purePlan,Pi.single_apply]
  constructor
  · intro h
    have z := equilibrium_value_zero h
    constructor
    · intro k
      simpa only [eval] using z.ge.trans (h.2 (purePlan k))
    · intro k
      have a := (h.1 (purePlan (swapPlan k))).trans z.le
      rw [eval,flip,swapPlan_swapPlan,neg_nonpos] at a
      exact a
  · rintro ⟨a,b⟩
    have z : payoff i (swapPlan j) = 0 :=
      le_antisymm (by rw [flip]; exact neg_nonpos.mpr (b _)) (a _)
    constructor
    · intro u
      rw [eval,z,pure_right]
      refine Finset.sum_nonpos fun k _ => mul_nonpos_of_nonneg_of_nonpos (u.property.1 k) ?_
      rw [flip]
      exact neg_nonpos.mpr (b _)
    · intro v
      rw [eval,z,pure_left]
      exact Finset.sum_nonneg fun k _ => mul_nonneg (v.property.1 k) (a k)

theorem one_plan : ExistsPair ↔ ∃ i, Safe i := by
  constructor
  · rintro ⟨i,j,h⟩
    rw [← swapPlan_swapPlan j] at h
    exact ⟨i,((pair_iff _ _).mp h).1⟩
  · rintro ⟨i,h⟩
    exact ⟨i,swapPlan i,(pair_iff i i).mpr ⟨h,h⟩⟩

theorem mirror : ExistsPair ↔ ∃ i, IsNash (purePlan i) (purePlan (swapPlan i)) := by
  simp only [pair_iff,and_self,one_plan]

theorem counter : ¬ ExistsPair ↔ ∀ i, ∃ j, 1 ≤ total j i := by
  rw [one_plan]
  unfold Safe
  push Not
  exact forall_congr' fun i => exists_congr fun j => by rw [reverse i j]; omega

theorem one_sided : ExistsPair ↔
    (∃ i y, IsNash (purePlan i) y) ∨ (∃ x j, IsNash x (purePlan j)) := by
  constructor
  · rintro ⟨i,j,h⟩
    exact .inl ⟨i,_,h⟩
  rw [one_plan]
  rintro (⟨i,y,h⟩|⟨x,j,h⟩)
  · refine ⟨i,(safe_iff i).mpr fun k => ?_⟩
    have a := (equilibrium_value_zero h).ge.trans (h.2 (purePlan k))
    rw [pure_left] at a
    simpa [purePlan,Pi.single_apply] using a
  · refine ⟨swapPlan j,(safe_iff _).mpr fun k => ?_⟩
    have a := (h.1 (purePlan (swapPlan k))).trans (equilibrium_value_zero h).le
    rw [pure_right] at a
    have b : payoff (swapPlan k) j ≤ 0 := by simpa [purePlan,Pi.single_apply] using a
    simpa only [swapPlan_swapPlan] using
      (show 0 ≤ payoff (swapPlan j) (swapPlan (swapPlan k)) by
        rw [payoff_swap]; exact neg_nonneg.mpr b)

open Finish

/-- Restrict both quantifiers to plans already fixed by terminal correction. -/
theorem reduced : ExistsPair ↔
    ∃ i, improve i = i ∧ ∀ j, improve j = j → 0 ≤ payoff i j := by
  rw [one_plan]
  constructor
  · rintro ⟨i,h⟩
    exact ⟨improve i,idempotent i,fun j _ => ((safe_iff i).mp h j).trans (left_weak i j)⟩
  · rintro ⟨i,_,h⟩
    exact ⟨i,(safe_iff i).mpr fun j => (h _ (idempotent j)).trans (right_weak i j)⟩

/-- With no pure equilibrium, one can choose a winning deterministic
response to every plan, even requiring a terminally corrected response. -/
theorem cover : ¬ ExistsPair ↔
    ∃ f : Plan → Plan, ∀ i, improve (f i) = f i ∧ 1 ≤ total (f i) i := by
  rw [counter]
  constructor
  · intro h
    choose f hf using h
    refine ⟨fun i => improve (f i),fun i => ⟨idempotent _,(hf i).trans ?_⟩⟩
    have a := left_weak (f i) (swapPlan i)
    rw [scaled,scaled,div_le_div_iff_of_pos_right (Nat.cast_pos.mpr chance_positive)] at a
    exact_mod_cast a
  · rintro ⟨f,hf⟩ i
    exact ⟨_,(hf i).2⟩

/-- Every strict response map repeats, and not with period one or two. -/
theorem cycle (f : Plan → Plan) (wins : ∀ i, 1 ≤ total (f i) i) (start : Plan) :
    ∃ a b : ℕ, a + 3 ≤ b ∧ f^[a] start = f^[b] start := by
  let u := fun n : ℕ => f^[n] start
  have step (n : ℕ) : 1 ≤ total (u (n+1)) (u n) := by
    simpa only [u, Function.iterate_succ_apply'] using wins (u n)
  have gap (a b : ℕ) (lt : a < b) (eq : u a = u b) : a + 3 ≤ b := by
    by_contra! bad
    have s := step a
    rcases (show b = a+1 ∨ b = a+2 by omega) with rfl|rfl
    · rw [← eq,self] at s
      omega
    · have t := step (a+1)
      rw [← eq,reverse] at t
      omega
  obtain ⟨a,b,ne,e⟩ := Finite.exists_ne_map_eq_of_infinite u
  rcases lt_or_gt_of_ne ne with l|l
  · exact ⟨a,b,gap a b l e,e⟩
  · exact ⟨b,a,gap b a l e.symm,e.symm⟩

private theorem avg_max {S : Type} [Fintype S] [Nonempty S] (x : MatrixGame.Mix S)
    (v : S → ℝ) : ∃ i, ∑ j, x.val j * v j ≤ v i := by
  obtain ⟨i,_,best⟩ := Finset.univ.exists_max_image v Finset.univ_nonempty
  refine ⟨i,le_trans (b := ∑ j, x.val j * v i) ?_ ?_⟩
  · exact Finset.sum_le_sum fun j h => mul_le_mul_of_nonneg_left (best j h) (x.property.1 j)
  · rw [← Finset.sum_mul,x.property.2,one_mul]

-- No single fixed opponent, even a randomized one, can refute all plans.
theorem fixed_opponent (y : Strategy) :
    ∃ i, improve i = i ∧ 0 ≤ value (purePlan i) y := by
  obtain ⟨x,z,h⟩ := exists_nash
  obtain ⟨i,hi⟩ := avg_max x (fun j => ∑ k, y.val k * payoff j k)
  have cmp : value x y ≤ value (purePlan i) y := by
    rw [pure_left]
    exact hi
  refine ⟨improve i,idempotent i,((equilibrium_value_zero h).ge.trans
    ((h.2 y).trans cmp)).trans ?_⟩
  rw [pure_left,pure_left]
  exact Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (left_weak i j) (y.property.1 j)

/-- A uniform margin gap whenever a deterministic plan is exploitable. -/
theorem gap : ¬ ExistsPair ↔
    ∀ i, ∃ j, (1:ℝ) / Fintype.card Chance ≤ payoff j (swapPlan i) := by
  rw [counter]
  apply forall_congr'
  intro i
  apply exists_congr
  intro j
  rw [scaled,div_le_div_iff_of_pos_right (Nat.cast_pos.mpr chance_positive)]
  exact_mod_cast Iff.rfl

end LostCities.Pure
