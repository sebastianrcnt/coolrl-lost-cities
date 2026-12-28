import LostCities.ZeroCap

/-! Finite reduction for linear observables of equilibrium strategies.
A corner is determined by the tight probability and security constraints.
No enumeration of real-valued strategies is required in the criterion. -/
noncomputable section
open scoped Classical
namespace LostCities.Corner
open MatrixGame
variable {S : Type} [Fintype S]

def dot (x f : S → ℝ) := ∑ i, x i * f i

def coeff (A : S → S → ℝ) : S ⊕ S → S → ℝ
  | .inl i => Pi.single i 1
  | .inr j => A j

@[simp] theorem coordinate (A : S → S → ℝ) (x : S → ℝ) (i : S) :
    dot x (coeff A (.inl i)) = x i := by simp [dot,coeff,Pi.single_apply]

variable (A : S → S → ℝ)

def good (x : S → ℝ) : Prop :=
  (∑ i, x i) = 1 ∧ ∀ k, 0 ≤ dot x (coeff A k)

def tight (x : S → ℝ) : Set (S ⊕ S) := {k | dot x (coeff A k) = 0}

def vertex (x : S → ℝ) := good A x ∧
  ∀ z, good A z → tight A x ⊆ tight A z → z = x

theorem finite : Set.Finite {x | vertex A x} := by
  refine Set.Finite.of_injOn (f := tight A) (t := Set.univ) (fun _ _ => Set.mem_univ _) ?_ (Set.toFinite _)
  intro x hx z hz h
  exact (hx.2 z hz.1 h.le).symm

theorem compact : IsCompact {x | good A x} := by
  have cl : IsClosed {x | good A x} := by
    unfold good
    simp only [Set.setOf_and, Set.setOf_forall]
    exact (isClosed_eq (by fun_prop) continuous_const).inter
      (isClosed_iInter fun i => isClosed_le continuous_const (by unfold dot; fun_prop))
  apply (isCompact_stdSimplex ℝ S).of_isClosed_subset cl
  intro x hx
  exact ⟨fun i => by simpa using hx.2 (.inl i), hx.1⟩

private theorem further (x z : S → ℝ) (hx : good A x) (hz : good A z)
    (sub : tight A x ⊆ tight A z) (ne : z ≠ x) :
    ∃ (w : S → ℝ) (t : ℝ), good A w ∧ 0 < t ∧ tight A x ⊂ tight A w ∧
      ∀ f, dot w f = dot x f + t * (dot x f - dot z f) := by
  let v (k) := dot x (coeff A k)
  let d (k) := dot z (coeff A k) - v k
  let P := Finset.univ.filter fun k => 0 < d k
  have nonempty : P.Nonempty := by
    have : ∃ i, x i < z i := by
      by_contra! h
      have he := (Finset.sum_eq_sum_iff_of_le (s := Finset.univ) (fun i _ => h i)).mp
        (hz.1.trans hx.1.symm)
      exact ne (funext fun i => he i (Finset.mem_univ _))
    obtain ⟨i,hi⟩ := this
    exact ⟨.inl i,by simp [P,d,v,hi]⟩
  obtain ⟨k,hk,first⟩ := P.exists_min_image (fun l => v l / d l) nonempty
  have dk := (Finset.mem_filter.mp hk).2
  let t := v k / d k
  have vk : 0 < v k := by
    refine lt_of_le_of_ne (hx.2 k) ?_
    intro e
    have eq : dot z (coeff A k) = 0 := sub (show k ∈ tight A x from e.symm)
    exact dk.not_ge (by unfold d; rw [eq]; exact sub_nonpos.mpr (hx.2 k))
  have pos : 0 < t := div_pos vk dk
  let w := fun i => x i + t * (x i - z i)
  have eq (f) : dot w f = dot x f + t * (dot x f - dot z f) := by
    simp only [dot,w,add_mul,mul_assoc,sub_mul,Finset.sum_add_distrib,
      Finset.sum_sub_distrib,← Finset.mul_sum]
  have residual (j) : dot w (coeff A j) = v j - t * d j := by
    rw [eq]; unfold d v; ring
  refine ⟨w,t,⟨?_,?_⟩,pos,⟨?_,?_⟩,eq⟩
  · simp [w,Finset.sum_add_distrib,← Finset.mul_sum,Finset.sum_sub_distrib,hx.1,hz.1]
  · intro j
    rw [residual,sub_nonneg]
    by_cases hd : 0 < d j
    · exact (le_div_iff₀ hd).mp (first j (Finset.mem_filter.mpr ⟨Finset.mem_univ _,hd⟩))
    · exact (mul_nonpos_of_nonneg_of_nonpos pos.le (not_lt.mp hd)).trans (hx.2 j)
  · intro j hj
    change dot w _ = 0
    rw [eq,show dot x (coeff A j) = 0 from hj,show dot z (coeff A j) = 0 from sub hj]
    ring
  · intro back
    have zero : k ∈ tight A w := by
      change dot w _ = 0
      rw [residual,show t = v k / d k from rfl,div_mul_cancel₀ _ dk.ne',sub_self]
    exact vk.ne' (back zero)

theorem best (f : S → ℝ) (exists_good : ∃ x, good A x) :
    ∃ x, vertex A x ∧ ∀ z, good A z → dot z f ≤ dot x f := by
  obtain ⟨x,hx,hmax⟩ := (compact A).exists_isMaxOn exists_good
    (show Continuous (fun z => dot z f) by unfold dot; fun_prop).continuousOn
  let H := {z | good A z ∧ dot z f = dot x f}
  obtain ⟨a,⟨ha,e⟩,maximal⟩ := Set.Finite.exists_maximalFor' (tight A) H
    (Set.toFinite _) ⟨x,hx,rfl⟩
  have opt (z) (hz : good A z) : dot z f ≤ dot a f := e.symm ▸ hmax hz
  refine ⟨a,⟨ha,?_⟩,opt⟩
  intro z hz sub
  by_contra ne
  obtain ⟨w,t,hw,pos,bigger,eq⟩ := further A a z ha hz sub ne
  have le : dot a f ≤ dot w f := by
    rw [eq]
    exact le_add_of_nonneg_right (mul_nonneg pos.le (sub_nonneg.mpr (opt z hz)))
  have mem : w ∈ H := ⟨hw,(le_antisymm (opt w hw) le).trans e⟩
  exact bigger.2 (maximal mem bigger.1)

end LostCities.Corner
