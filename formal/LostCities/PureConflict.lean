import LostCities.PureBranch
import LostCities.DenialBelief

noncomputable section
open scoped Classical
namespace LostCities.Pure
open Finish Redundancy

theorem positive_term {S : Type} [Fintype S] (x : MatrixGame.Mix S) (f : S → ℝ)
    (lo : 0 ≤ ∑ k, x.val k * f k) {i : S} (hi : 0 < x.val i) (loss : f i < 0) :
    ∃ k, 0 < x.val k ∧ 0 < f k := by
  by_contra! bad
  apply lo.not_gt
  apply Finset.sum_neg'
  · intro k _
    rcases (x.property.1 k).eq_or_lt with e|a
    · rw [← e,zero_mul]
    · exact mul_nonpos_of_nonneg_of_nonpos a.le (bad k a)
  · exact ⟨i,Finset.mem_univ i,mul_neg_of_pos_of_neg hi loss⟩

/-- If an equilibrium gives positive mass to a plan that loses against
a fixed opponent, another supported plan must strictly beat that opponent. -/
theorem offset {x y : Strategy} (h : IsNash x y) {i j : Plan}
    (hi : 0 < x.val i) (loss : payoff i j < 0) :
    ∃ k, 0 < x.val k ∧ 0 < payoff k j ∧ Split i k j := by
  have lo := (equilibrium_value_zero h).ge.trans (h.2 (purePlan j))
  rw [pure_right] at lo
  obtain ⟨k,hk,good⟩ := positive_term x (fun k => payoff k j) lo hi loss
  exact ⟨k,hk,good,Classical.byContradiction fun no => (loss.trans good).ne (same_payoff i k j no).symm⟩

def Conflict (x : Strategy) (i j : Plan) : Prop :=
  payoff i j < 0 ∧ ∃ k, 0 < x.val k ∧ 0 < payoff k j ∧ Split i k j

theorem compulsory : ¬ ExistsPair ↔ ∀ x y, IsNash x y →
    ∀ i, 0 < x.val i → ∃ j, Conflict x i j := by
  constructor
  · intro no x y h i hi
    have bad : ¬ ∀ j, 0 ≤ payoff i j :=
      fun ok => no (one_plan.mpr ⟨i,(safe_iff i).mpr ok⟩)
    push Not at bad
    obtain ⟨j,hj⟩ := bad
    exact ⟨j,hj,offset h hi hj⟩
  · rintro all ⟨i,j,h⟩
    obtain ⟨a,_,k,hk,_,ne⟩ := all _ _ h i (by simp [purePlan])
    have e : k = i := by
      by_contra q
      simp [purePlan,q] at hk
    subst k
    exact no_self i a ne

/-- A conflict witnessed by an opponent plan with positive equilibrium
weight gives two positive-probability continuations in actual equilibrium play. -/
def OnPath (x y : Strategy) : Prop :=
  ∃ i k j, 0 < x.val i ∧ 0 < x.val k ∧ 0 < y.val j ∧ Split i k j

theorem path_if_loss {x y : Strategy} (h : IsNash x y) {i j : Plan}
    (hi : 0 < x.val i) (hj : 0 < y.val j) (loss : payoff i j < 0) :
    OnPath x y := by
  obtain ⟨k,hk,_,ne⟩ := offset h hi loss
  exact ⟨i,k,j,hi,hk,hj,ne⟩

theorem outside {x y : Strategy} (h : IsNash x y) (no : ¬ OnPath x y)
    (absent : ¬ ExistsPair) {i : Plan} (hi : 0 < x.val i) :
    ∃ j, y.val j = 0 ∧ Conflict x i j := by
  obtain ⟨j,c⟩ := compulsory.mp absent x y h i hi
  exact ⟨j,le_antisymm (le_of_not_gt fun hj =>
    no (path_if_loss h hi hj c.1)) (y.property.1 j),c⟩

/-- In the absence of on-path splits, every pair in the support ties
in expectation over the deal, not necessarily deal by deal. -/
theorem ties {x y : Strategy} (h : IsNash x y) (no : ¬ OnPath x y)
    {i j : Plan} (hi : 0 < x.val i) (hj : 0 < y.val j) : payoff i j = 0 := by
  have zero (k l : Plan) (hk : 0 < x.val k) (hl : 0 < y.val l) : 0 ≤ payoff k l :=
    le_of_not_gt (fun loss => no (path_if_loss h hk hl loss))
  refine le_antisymm (le_of_not_gt ?_) (zero i j hi hj)
  intro pos
  have e := (h.1 (purePlan i)).trans (equilibrium_value_zero h).le
  rw [pure_left] at e
  have u : 0 ≤ ∑ l, y.val l * -payoff i l := by
    simp only [mul_neg,Finset.sum_neg_distrib,neg_nonneg]
    exact e
  obtain ⟨l,hl,bad⟩ := positive_term y (fun l => -payoff i l) u hj (neg_neg_of_pos pos)
  exact (zero i l hi hl).not_gt (neg_pos.mp bad)

theorem path_if_nonzero {x y : Strategy} (h : IsNash x y) {i j : Plan}
    (hi : 0 < x.val i) (hj : 0 < y.val j) (ne : payoff i j ≠ 0) :
    OnPath x y := Classical.byContradiction fun no => ne (ties h no hi hj)

theorem quiet_equilibrium_iff : ExistsPair ↔
    ∃ x y, IsNash x y ∧ ∀ i, 0 < x.val i → ∀ k, 0 < x.val k → ∀ j, ¬ Split i k j := by
  constructor
  · rintro ⟨a,b,h⟩
    refine ⟨_,_,h,?_⟩
    have only (i) (hi : 0 < (purePlan a).val i) : i = a := by
      by_contra ne
      simp [purePlan,ne] at hi
    intro i hi k hk j
    rw [only i hi,only k hk]
    exact no_self _ _
  · rintro ⟨x,y,h,quiet⟩
    by_contra no
    obtain ⟨i,hi⟩ := OpeningTarget.some_weight x
    obtain ⟨j,_,k,hk,_,sp⟩ := compulsory.mp no x y h i hi
    exact quiet i hi k hk j sp

end LostCities.Pure

namespace LostCities.Denial.Hidden
open Redundancy Finish

private theorem pure_saddle (M : Plan → Plan → ℝ) (a b : Plan) (v : ℝ)
    (hi : ∀ i, M i b ≤ v) (lo : ∀ j, v ≤ M a j) :
    MatrixGame.Nash M (purePlan a) (purePlan b) := by
  have const (x : Strategy) : avg x (fun _ => v) = v := by
    simp [avg,← Finset.sum_mul,x.property.2]
  have upper (x : Strategy) : MatrixGame.expected M x (purePlan b) ≤ v := by
    have e := avg_mono x (f := fun i => M i b) (g := fun _ => v) hi
    rw [const] at e
    simpa [avg,MatrixGame.expected,purePlan,Pi.single_apply] using e
  have lower (y : Strategy) : v ≤ MatrixGame.expected M (purePlan a) y := by
    have e := avg_mono y (f := fun _ => v) (g := M a) lo
    rw [const] at e
    simpa [avg,MatrixGame.expected,purePlan,Pi.single_apply] using e
  exact ⟨fun x => (upper x).trans (lower _),fun y => (upper _).trans (lower y)⟩

theorem pure_every_prior (p : ℝ) (lo : 0 ≤ p) (hi : p ≤ 1) :
    MatrixGame.Nash (payoff p) (purePlan (if p ≤ 1/2 then slow else fast)) (purePlan counter) :=
  pure_saddle _ _ _ _ (saddle p lo hi).1 (saddle p lo hi).2

theorem both_at_half :
    MatrixGame.Nash (payoff (1/2)) (purePlan slow) (purePlan counter) ∧
    MatrixGame.Nash (payoff (1/2)) (purePlan fast) (purePlan counter) := by
  have a := saddle (1/2) (by norm_num) (by norm_num)
  refine ⟨by simpa using pure_every_prior (1/2) (by norm_num) (by norm_num),
    pure_saddle _ _ _ _ a.1 ?_⟩
  intro y
  rw [show patient (1/2) = quick (1/2) by norm_num [quick,patient],max_self]
  exact (lower (1/2) (by norm_num) (by norm_num) y).1

end LostCities.Denial.Hidden
