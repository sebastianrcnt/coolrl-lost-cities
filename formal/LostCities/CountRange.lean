import LostCities.Corner
import LostCities.CountUpper

/-! Exact reduction of the equilibrium range of an opening statistic to
a finite family of strategy pairs. These are full-game equilibria. -/
noncomputable section
open scoped Classical
namespace LostCities.Range
open Corner MatrixGame Counts

def left (j i : Plan) := payoff i j
def right (i j : Plan) := - payoff i j

def metric (M : Plan → Plan → ℝ) (x y : Strategy) := expected M x y

theorem swap (M : Plan → Plan → ℝ) (x y : Strategy) :
    metric M x y = dot y.val (fun j => dot x.val (fun i => M i j)) := by
  unfold metric expected dot
  simp_rw [Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro j _
  apply Finset.sum_congr rfl
  intro i _
  ring

theorem secure (x y : Strategy) : IsNash x y ↔ good left x.val ∧ good right y.val := by
  constructor
  · intro h
    have eq := equilibrium_value_zero h
    refine ⟨⟨x.property.2,?_⟩,⟨y.property.2,?_⟩⟩
    · rintro (i|j)
      · simpa using x.property.1 i
      · have a := eq.ge.trans (h.2 (purePlan j))
        rw [pure_right] at a
        exact a
    · rintro (j|i)
      · simpa using y.property.1 j
      · have a := (h.1 (purePlan i)).trans eq.le
        rw [pure_left] at a
        simpa [dot,coeff,right] using a
  rintro ⟨a,b⟩
  have lo (v : Strategy) : 0 ≤ value x v := by
    change 0 ≤ metric payoff x v
    rw [swap]
    exact Finset.sum_nonneg (fun j _ => mul_nonneg (v.property.1 j) (a.2 (.inr j)))
  have hi (u : Strategy) : value u y ≤ 0 := by
    unfold value expected
    refine Finset.sum_nonpos ?_
    intro i _
    exact mul_nonpos_of_nonneg_of_nonpos (u.property.1 i) (by
      simpa [dot,coeff,right] using b.2 (.inr i))
  exact ⟨fun u => (hi u).trans (lo y), fun v => (hi x).trans (lo v)⟩

def corners : Set (Strategy × Strategy) :=
  {q | vertex left q.1.val ∧ vertex right q.2.val}

theorem finite_pairs : corners.Finite := by
  let f : Strategy × Strategy → (Plan → ℝ) × (Plan → ℝ) :=
    fun q => (q.1.val,q.2.val)
  refine Set.Finite.of_injOn (f := f) (fun _ h => h) ?_
    ((Corner.finite left).prod (Corner.finite right))
  intro a _ b _ h
  exact Prod.ext (Subtype.ext (congrArg Prod.fst h)) (Subtype.ext (congrArg Prod.snd h))

theorem valid {q : Strategy × Strategy} (h : q ∈ corners) : IsNash q.1 q.2 :=
  (secure _ _).mpr ⟨h.1.1,h.2.1⟩

private def pack {A : Plan → Plan → ℝ} (x : Plan → ℝ) (h : good A x) : Strategy :=
  ⟨x, fun i => by simpa using h.2 (.inl i),h.1⟩

theorem dominates (M : Plan → Plan → ℝ) {x y : Strategy} (h : IsNash x y) :
    ∃ q ∈ corners, metric M x y ≤ metric M q.1 q.2 := by
  obtain ⟨a,b⟩ := (secure x y).mp h
  obtain ⟨u,hu,mu⟩ := best left (fun i => dot y.val (M i)) ⟨x.val,a⟩
  obtain ⟨v,hv,mv⟩ := best right (fun j => dot u (fun i => M i j)) ⟨y.val,b⟩
  refine ⟨(pack u hu.1,pack v hv.1),⟨hu,hv⟩,?_⟩
  refine le_trans (b := metric M (pack u hu.1) y) (mu _ a) ?_
  rw [swap,swap M (pack u hu.1) (pack v hv.1)]
  exact mv _ b

theorem attained (M : Plan → Plan → ℝ) :
    ∃ q ∈ corners, ∀ x y, IsNash x y → metric M x y ≤ metric M q.1 q.2 := by
  obtain ⟨x,y,h⟩ := exists_nash
  obtain ⟨q,hq,_⟩ := dominates M h
  obtain ⟨z,hz,high⟩ := finite_pairs.toFinset.exists_max_image
    (fun u => metric M u.1 u.2) ⟨q,finite_pairs.mem_toFinset.mpr hq⟩
  refine ⟨z,finite_pairs.mem_toFinset.mp hz,?_⟩
  intro x y h
  obtain ⟨w,hw,cmp⟩ := dominates M h
  exact cmp.trans (high _ (finite_pairs.mem_toFinset.mpr hw))

/-- The same finite set suffices for every round, count, seat and threshold. -/
theorem upper_test (M : Plan → Plan → ℝ) (b : ℝ) :
    (∀ x y, IsNash x y → metric M x y < b) ↔
    ∀ q ∈ corners, metric M q.1 q.2 < b := by
  constructor
  · exact fun h q hq => h _ _ (valid hq)
  intro h x y hn
  obtain ⟨q,hq,cmp⟩ := dominates M hn
  exact cmp.trans_lt (h q hq)

def count (p : Bool) (r : Round) (i j : Plan) (ω : Chance) :=
  opened (roundEnd i j ω (Finish.prior i j ω r) r) p

def observations (p : Bool) (f : ℕ → ℝ) (i j : Plan) : ℝ :=
  (∑ ω : Chance, ∑ r : Round, f (count p r i j ω)) / (3 * Fintype.card Chance)

def average (p : Bool) := observations p Nat.cast
def frequency (p : Bool) (k : ℕ) := observations p (fun a => if a = k then 1 else 0)

theorem threshold (p : Bool) :
    (∃ x y, IsNash x y ∧ 4.99 ≤ metric (average p) x y) ↔
    ∃ q ∈ corners, 4.99 ≤ metric (average p) q.1 q.2 := by
  constructor
  · rintro ⟨x,y,h,hh⟩
    obtain ⟨q,hq,cmp⟩ := dominates (average p) h
    exact ⟨q,hq,hh.trans cmp⟩
  · rintro ⟨q,hq,h⟩
    exact ⟨_,_,valid hq,h⟩

end LostCities.Range
