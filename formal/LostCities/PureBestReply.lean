import LostCities.PureConflict

/-! At a vertex of the security polytope a nontrivial split is exposed
by an exact best response. A best response need not itself be minimax. -/
noncomputable section
open scoped Classical
namespace LostCities.Pure
open Corner

section
variable {S : Type} [Fintype S] (A : S → S → ℝ)

private theorem rigid {x : S → ℝ} (vx : vertex A x) (z : S → ℝ)
    (mass : ∑ i, z i = 1) (sub : tight A x ⊆ tight A z) : z = x := by
  let v (k) := dot x (coeff A k)
  let d (k) := v k - dot z (coeff A k)
  let P := Finset.univ.filter fun k => 0 < d k
  by_cases hp : P.Nonempty
  · obtain ⟨k,hk,low⟩ := P.exists_min_image (fun l => v l / d l) hp
    have dk := (Finset.mem_filter.mp hk).2
    have vk : 0 < v k := by
      refine lt_of_le_of_ne (vx.1.2 k) ?_
      intro e
      have eq : dot z (coeff A k) = 0 := sub (show k ∈ tight A x from e.symm)
      exact dk.not_ge (by unfold d; rw [eq,← e,sub_zero])
    let t := v k / d k
    have pos : 0 < t := div_pos vk dk
    let w := fun i => x i + t * (z i - x i)
    have residual (l) : dot w (coeff A l) = v l - t * d l := by
      simp only [dot,w,d,v,add_mul,mul_assoc,sub_mul,Finset.sum_add_distrib,
        Finset.sum_sub_distrib,← Finset.mul_sum]
      ring
    have hw : good A w := by
      constructor
      · simp [w,Finset.sum_add_distrib,← Finset.mul_sum,Finset.sum_sub_distrib,vx.1.1,mass]
      intro l
      rw [residual,sub_nonneg]
      by_cases hd : 0 < d l
      · exact (le_div_iff₀ hd).mp (low l (Finset.mem_filter.mpr ⟨Finset.mem_univ _,hd⟩))
      exact (mul_nonpos_of_nonneg_of_nonpos pos.le (not_lt.mp hd)).trans (vx.1.2 l)
    have eq : w = x := by
      apply vx.2 w hw
      intro l hl
      change dot w (coeff A l) = 0
      rw [residual]
      unfold d
      rw [show v l = 0 from hl,show dot z (coeff A l) = 0 from sub hl]
      ring
    funext i
    have a : x i + t * (z i - x i) = x i := congrFun eq i
    exact sub_eq_zero.mp ((mul_eq_zero.mp (add_eq_left.mp a)).resolve_left pos.ne')
  · refine vx.2 z ⟨mass,fun l => ?_⟩ sub
    have hd : ¬ 0 < d l := fun e => hp ⟨l,Finset.mem_filter.mpr ⟨Finset.mem_univ _,e⟩⟩
    exact (vx.1.2 l).trans (sub_nonpos.mp (le_of_not_gt hd))

private theorem atom_vertex (i : S) (x : S → ℝ) (g : good A x)
    (single : ∀ k, k ≠ i → x k = 0) : vertex A x := by
  refine ⟨g,?_⟩
  intro z hz sub
  have off (k) (ne : k ≠ i) : z k = 0 := by
    have e : Sum.inl k ∈ tight A x := by simp [tight,single k ne]
    simpa [tight] using sub e
  funext k
  by_cases h : k = i
  · subst k
    have m := hz.1.trans g.1.symm
    rw [Finset.sum_eq_single i (fun j _ ne => off j ne) (by simp),
        Finset.sum_eq_single i (fun j _ ne => single j ne) (by simp)] at m
    exact m
  rw [off k h,single k h]
end

def BestReply (x : Strategy) (j : Plan) : Prop :=
  ∀ y : Strategy, value x (purePlan j) ≤ value x y

theorem exposed {x y : Strategy} (h : IsNash x y) (vx : vertex Range.left x.val)
    {i : Plan} (hi : 0 < x.val i) (ne : purePlan i ≠ x) :
    ∃ j, BestReply x j ∧ ∃ a, 0 < x.val a ∧ Conflict x a j := by
  have fail : ¬ tight Range.left x.val ⊆ tight Range.left (purePlan i).val :=
    fun sub => ne (Subtype.ext (rigid _ vx _ (purePlan i).property.2 sub))
  obtain ⟨k,hk,bad⟩ := Set.not_subset.mp fail
  rcases k with l|j
  · have e : x.val l = 0 := by simpa [tight] using hk
    have neq : l ≠ i := fun q => hi.ne' (q ▸ e)
    exact False.elim (bad (by simp [tight,purePlan,neq]))
  have eq : value x (purePlan j) = 0 := by rw [pure_right]; exact hk
  have nonzero : payoff i j ≠ 0 := by
    simpa [tight,dot,coeff,Range.left,purePlan,Pi.single_apply] using bad
  have pick (a : Plan) (ha : 0 < x.val a) (loss : payoff a j < 0) :
      ∃ b, 0 < x.val b ∧ 0 < payoff b j ∧ Split a b j := offset h ha loss
  have best : BestReply x j := fun z => eq.le.trans ((equilibrium_value_zero h).ge.trans (h.2 z))
  by_cases neg : payoff i j < 0
  · exact ⟨j,best,i,hi,neg,pick i hi neg⟩
  have pos : 0 < payoff i j := lt_of_le_of_ne (not_lt.mp neg) (Ne.symm nonzero)
  rw [pure_right] at eq
  have nn : 0 ≤ ∑ a, x.val a * -payoff a j := by simp only [mul_neg,Finset.sum_neg_distrib,eq,neg_zero,le_refl]
  obtain ⟨a,ha,opp⟩ := positive_term x (fun a => -payoff a j) nn hi (neg_neg_of_pos pos)
  have loss := neg_pos.mp opp
  exact ⟨j,best,a,ha,loss,pick a ha loss⟩

theorem reply_test : ¬ ExistsPair ↔
    ∀ x y, IsNash x y → vertex Range.left x.val →
      ∃ j, BestReply x j ∧ ∃ a, 0 < x.val a ∧ Conflict x a j := by
  constructor
  · intro no x y h vx
    obtain ⟨i,hi⟩ := OpeningTarget.some_weight x
    exact exposed h vx hi (fun eq => no (one_sided.mpr (.inl ⟨i,y,eq.symm ▸ h⟩)))
  · rintro all ⟨i,k,h⟩
    have vx : vertex Range.left (purePlan i).val :=
      atom_vertex Range.left i _ ((Range.secure _ _).mp h).1 (by intro l ne; simp [purePlan,ne])
    obtain ⟨j,best,a,ha,loss,_⟩ := all _ _ h vx
    have eq : a = i := by
      by_contra ne
      simp [purePlan,ne] at ha
    subst a
    have safe := (equilibrium_value_zero h).ge.trans (h.2 (purePlan j))
    rw [pure_right] at safe
    exact loss.not_ge (by simpa [purePlan,Pi.single_apply] using safe)

theorem vertex_pure_iff {x y : Strategy} (h : IsNash x y) (vx : vertex Range.left x.val) :
    (∃ i, x = purePlan i) ↔ ∀ j, BestReply x j → ¬ OnPath x (purePlan j) := by
  constructor
  · rintro ⟨i,rfl⟩ j _ ⟨a,b,c,ha,hb,_,ne⟩
    have only (k) (hk : 0 < (purePlan i).val k) : k = i := by
      by_contra q
      simp [purePlan,q] at hk
    rw [only a ha,only b hb] at ne
    exact no_self i c ne
  · intro quiet
    obtain ⟨i,hi⟩ := OpeningTarget.some_weight x
    refine ⟨i,?_⟩
    by_contra ne
    obtain ⟨j,best,a,ha,_,b,hb,_,sp⟩ := exposed h vx hi (Ne.symm ne)
    exact quiet j best ⟨a,b,j,ha,hb,by simp [purePlan],sp⟩

end LostCities.Pure
