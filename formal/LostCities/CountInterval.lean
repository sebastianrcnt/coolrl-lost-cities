import LostCities.CountRange

/-! Intermediate opening frequencies are attained by actual Nash pairs.
We mix one seat at a time, retaining the independence of private plans. -/
noncomputable section
open scoped Classical
namespace LostCities.Range
open Corner MatrixGame

def blend (x z : Strategy) (t : ℝ) (lo : 0 ≤ t) (hi : t ≤ 1) : Strategy :=
  ⟨fun i => (1-t)*x.val i + t*z.val i,
   fun i => add_nonneg (mul_nonneg (by linarith) (x.property.1 i))
     (mul_nonneg lo (z.property.1 i)), by
     rw [Finset.sum_add_distrib,← Finset.mul_sum,← Finset.mul_sum,x.property.2,z.property.2]
     ring⟩

theorem affine (x z : Strategy) (t : ℝ) (lo : 0 ≤ t) (hi : t ≤ 1) (f : Plan → ℝ) :
    dot (blend x z t lo hi).val f = (1-t)*dot x.val f + t*dot z.val f := by
  simp only [dot,blend,add_mul,mul_assoc,Finset.sum_add_distrib,← Finset.mul_sum]

theorem blend_good (A : Plan → Plan → ℝ) {x z : Strategy}
    (a : good A x.val) (b : good A z.val) (t : ℝ) (lo : 0 ≤ t) (hi : t ≤ 1) :
    good A (blend x z t lo hi).val := by
  refine ⟨(blend x z t lo hi).property.2,fun i => ?_⟩
  rw [affine]
  exact add_nonneg (mul_nonneg (by linarith) (a.2 i)) (mul_nonneg lo (b.2 i))

private theorem interpolate {A : Plan → Plan → ℝ} {x z : Strategy}
    (a : good A x.val) (b : good A z.val) (f : Plan → ℝ) (v : ℝ)
    (l : dot x.val f ≤ v) (h : v ≤ dot z.val f) :
    ∃ w : Strategy, good A w.val ∧ dot w.val f = v := by
  rcases l.eq_or_lt with e | e
  · exact ⟨x,a,e⟩
  let t := (v - dot x.val f)/(dot z.val f - dot x.val f)
  have pos := sub_pos.mpr (e.trans_le h)
  have lo : 0 ≤ t := div_nonneg (sub_nonneg.mpr l) pos.le
  have hi : t ≤ 1 := (div_le_one pos).mpr (by linarith)
  refine ⟨blend x z t lo hi, blend_good A a b t lo hi,?_⟩
  rw [affine]
  have eq : t * (dot z.val f - dot x.val f) = v - dot x.val f :=
    div_mul_cancel₀ _ pos.ne'
  linarith

theorem intermediate (M : Plan → Plan → ℝ) {x y u w : Strategy}
    (a : IsNash x y) (b : IsNash u w) (v : ℝ)
    (l : metric M x y ≤ v) (h : v ≤ metric M u w) :
    ∃ i j, IsNash i j ∧ metric M i j = v := by
  obtain ⟨ax,ay⟩ := (secure _ _).mp a
  obtain ⟨bu,bw⟩ := (secure _ _).mp b
  rcases le_total v (metric M u y) with leftHalf | rightHalf
  · obtain ⟨z,hz,eq⟩ := interpolate ax bu (fun i => dot y.val (M i)) v l leftHalf
    exact ⟨z,y,(secure _ _).mpr ⟨hz,ay⟩,eq⟩
  · rw [swap] at rightHalf h
    obtain ⟨z,hz,eq⟩ := interpolate ay bw (fun j => dot u.val (fun i => M i j)) v rightHalf h
    exact ⟨u,z,(secure _ _).mpr ⟨bu,hz⟩,(swap _ _ _).trans eq⟩

def outcomes (M : Plan → Plan → ℝ) : Set ℝ := {v | ∃ x y, IsNash x y ∧ metric M x y = v}

theorem endpoints (M : Plan → Plan → ℝ) :
    ∃ a ∈ corners, ∃ b ∈ corners, outcomes M =
      Set.Icc (metric M a.1 a.2) (metric M b.1 b.2) := by
  obtain ⟨a,ha,minA⟩ := attained (fun i j => -M i j)
  obtain ⟨b,hb,maxB⟩ := attained M
  have neg (x y) : metric (fun i j => -M i j) x y = -metric M x y := by
    simp [metric,expected]
  refine ⟨a,ha,b,hb,Set.ext fun v => ⟨?_,?_⟩⟩
  · rintro ⟨x,y,h,rfl⟩
    have lo := minA _ _ h
    rw [neg,neg,neg_le_neg_iff] at lo
    exact ⟨lo,maxB _ _ h⟩
  · exact fun h => intermediate M (valid ha) (valid hb) v h.1 h.2

theorem opening_interval (p : Bool) :
    ∃ a ∈ corners, ∃ b ∈ corners, outcomes (average p) =
      Set.Icc (metric (average p) a.1 a.2) (metric (average p) b.1 b.2) :=
  endpoints _

theorem rate_interval (p : Bool) (k : ℕ) :
    ∃ a ∈ corners, ∃ b ∈ corners, outcomes (frequency p k) =
      Set.Icc (metric (frequency p k) a.1 a.2) (metric (frequency p k) b.1 b.2) :=
  endpoints _

end LostCities.Range
