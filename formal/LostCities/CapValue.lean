import LostCities.OpenCap
import LostCities.Collector
import LostCities.CountUpper

/-! Attainment and dual certificates for a one-sided opening cap. -/
noncomputable section
open scoped Classical
namespace LostCities.OpenCap

-- Duplicate a feasible row for every excluded row. Only the row player
-- is constrained, so the square minimax theorem still applies.
private def row (k : ℕ) (i : Plan) := if Capped k i then i else Collector.plan 0

private theorem feasible (k : ℕ) (i : Plan) : Capped k (row k i) := by
  unfold row
  split
  · assumption
  intro j ω
  have h := Collector.force_count false (k := 0) (by decide) (Collector.plan 0) j rfl ω
  exact ⟨(h _ _).le.trans (Nat.zero_le k), (h _ _).le.trans (Nat.zero_le k),
    (h _ _).le.trans (Nat.zero_le k)⟩

private theorem project {S : Type} [Fintype S] (P : S → Prop) (r : S → S)
    (hr : ∀ i, P (r i)) (M : S → S → ℝ) (x : MatrixGame.Mix S) :
    ∃ z : MatrixGame.Mix S, (∀ i, 0 < z.val i → P i) ∧ ∀ y,
      MatrixGame.expected M z y = MatrixGame.expected (fun i => M (r i)) x y := by
  let w (a : S) := ∑ i, if r i = a then x.val i else 0
  have sum (f : S → ℝ) : ∑ a, w a * f a = ∑ i, x.val i * f (r i) := by
    unfold w
    simp_rw [Finset.sum_mul]
    rw [Finset.sum_comm]
    simp [ite_mul]
  have hn (a) : 0 ≤ w a := by
    apply Finset.sum_nonneg
    intro i _
    split
    · exact x.property.1 i
    · exact le_rfl
  have ht : ∑ a, w a = 1 := by simpa [x.property.2] using sum (fun _ => 1)
  refine ⟨⟨w,hn,ht⟩, ?_, ?_⟩
  case refine_2 =>
    intro y
    exact sum (fun a => ∑ j, y.val j * M a j)
  intro a ha
  change 0 < w a at ha
  by_contra h
  have ne (i) : r i ≠ a := fun e => h (e ▸ hr i)
  simp [w,ne] at ha

theorem saddle (k : ℕ) :
    ∃ x y : Strategy, CappedMix k x ∧ (∀ z, value x y ≤ value x z) ∧
      ∀ i, Capped k i → value (purePlan i) y ≤ value x y := by
  obtain ⟨a,y,ha,hy⟩ := MatrixGame.exists_nash (fun i => payoff (row k i))
  obtain ⟨x,c,e⟩ := project (Capped k) (row k) (feasible k) payoff a
  change ∀ y, value x y = _ at e
  refine ⟨x,y,c,fun z => by rw [e,e]; exact hy z, ?_⟩
  intro i hi
  rw [e]
  refine le_trans ?_ (ha (purePlan i))
  simp [value, MatrixGame.expected, purePlan, Pi.single_apply, row, hi]

theorem upper {k : ℕ} {v : ℝ} {y : Strategy}
    (h : ∀ i, Capped k i → value (purePlan i) y ≤ v)
    {x : Strategy} (c : CappedMix k x) : value x y ≤ v := by
  calc
    value x y ≤ ∑ i, x.val i * v := by
      unfold value MatrixGame.expected
      apply Finset.sum_le_sum
      intro i _
      rcases (x.property.1 i).eq_or_lt with e|e
      · rw [← e, zero_mul, zero_mul]
      · rw [← pure_left]
        exact mul_le_mul_of_nonneg_left (h i (c i e)) e.le
    _ = v := by rw [← Finset.sum_mul,x.property.2,one_mul]

theorem optimum (k : ℕ) : ∃ v, Holds k v ∧
    ∃ y : Strategy, ∀ i, Capped k i → value (purePlan i) y ≤ v := by
  obtain ⟨x,y,c,h,g⟩ := saddle k
  exact ⟨_,⟨x,c,h⟩,y,g⟩

def V (k : ℕ) : ℝ := (optimum k).choose

theorem attained (k : ℕ) : Holds k (V k) := (optimum k).choose_spec.1

theorem holds_iff (k : ℕ) (v : ℝ) : Holds k v ↔ v ≤ V k := by
  refine ⟨?_,fun h => (attained k).anti h⟩
  rintro ⟨x,c,h⟩
  obtain ⟨y,g⟩ := (optimum k).choose_spec.2
  exact (h y).trans (upper g c)

theorem negative_iff (k : ℕ) : V k < 0 ↔
    ∃ y : Strategy, ∀ i, Capped k i → value (purePlan i) y < 0 := by
  constructor
  · intro h
    obtain ⟨y,g⟩ := (optimum k).choose_spec.2
    exact ⟨y,fun i c => (g i c).trans_lt h⟩
  rintro ⟨y,h⟩
  obtain ⟨x,c,g⟩ := attained k
  refine (g y).trans_lt ?_
  obtain ⟨i,hi⟩ : ∃ i, 0 < x.val i := by
    by_contra! he
    have hz (i) := le_antisymm (he i) (x.property.1 i)
    have ht := x.property.2
    simp [hz] at ht
  simp_rw [pure_left] at h
  unfold value MatrixGame.expected
  apply Finset.sum_neg'
  · intro j _
    rcases (x.property.1 j).eq_or_lt with e|e
    · rw [← e,zero_mul]
    · exact (mul_neg_of_pos_of_neg e (h j (c j e))).le
  · refine ⟨i,?_,mul_neg_of_pos_of_neg hi (h i (c i hi))⟩
    simp

theorem four_zero_iff : V 4 = 0 ↔ ∃ x y, IsNash x y ∧ CappedMix 4 x := by
  constructor
  · intro h
    obtain ⟨x,c,g⟩ := attained 4
    obtain ⟨a,b,n⟩ := exists_nash
    have le := n.1
    rw [equilibrium_value_zero n] at le
    rw [h] at g
    exact ⟨x,b,⟨fun z => (le z).trans (g b),fun z => (le x).trans (g z)⟩,c⟩
  rintro ⟨x,y,n,c⟩
  refine le_antisymm (holds_le_zero (attained 4)) ((holds_iff 4 0).mp ⟨x,c,?_⟩)
  have g := n.2
  rwa [equilibrium_value_zero n] at g

open OpeningTarget

-- The opponent here need not be an equilibrium opponent.
def CanReachFive (i : Plan) : Prop :=
  ∃ j ω r, count false i j ω r = 5

theorem reach_iff (i : Plan) : CanReachFive i ↔ ¬ Capped 4 i := by
  constructor
  · rintro ⟨j,ω,r,e⟩ c
    obtain ⟨h₀,h₁,h₂⟩ := c j ω
    have h : count false i j ω r ≤ 4 := by
      fin_cases r
      · exact h₀
      · exact h₁
      · exact h₂
    omega
  intro h
  by_contra hn
  apply h
  intro j ω
  have le (r : Round) : count false i j ω r ≤ 4 := by
    have ht : count false i j ω r ≤ 5 := Counts.opened_le_five _ _
    have ne : count false i j ω r ≠ 5 := fun e => hn ⟨j,ω,r,e⟩
    omega
  exact ⟨le 0,le 1,le 2⟩

theorem four_negative_iff : V 4 < 0 ↔
    ∀ x y, IsNash x y → ∃ i, 0 < x.val i ∧ CanReachFive i := by
  have le := holds_le_zero (attained 4)
  constructor
  · intro h x y n
    by_contra! hn
    apply h.ne
    exact four_zero_iff.mpr ⟨x,y,n,fun i hi =>
      by_contra fun hc => hn i hi ((reach_iff i).mpr hc)⟩
  intro h
  refine lt_of_le_of_ne le ?_
  intro e
  obtain ⟨x,y,n,c⟩ := four_zero_iff.mp e
  obtain ⟨i,hi,a⟩ := h x y n
  exact (reach_iff i).mp a (c i hi)

/-- A strategy safe against every opponent subject to the same cap.
Opponents are expressed as first-seat plans and then mirrored. -/
def Safe (k : ℕ) (x : Strategy) : Prop :=
  CappedMix k x ∧ ∀ j, Capped k j → 0 ≤ value x (purePlan (swapPlan j))

theorem exists_safe (k : ℕ) : ∃ x, Safe k x := by
  let M (i j : Plan) := payoff (row k i) (swapPlan (row k j))
  have anti (i j : Plan) : M j i = -M i j := by
    simpa only [M,swapPlan_swapPlan] using payoff_swap (row k i) (swapPlan (row k j))
  obtain ⟨a,b,n⟩ := MatrixGame.exists_nash M
  have zero := MatrixGame.fair_value M (Equiv.refl _) (fun _ => rfl) anti n
  obtain ⟨x,c,e⟩ := project (Capped k) (row k) (feasible k) payoff a
  refine ⟨x,c,?_⟩
  intro j hj
  have g := n.2 (purePlan j)
  rw [zero] at g
  unfold value
  rw [e]
  simpa [MatrixGame.expected, purePlan, Pi.single_apply, M, show row k j = j from if_pos hj]
    using g

/-- It suffices to examine optimal defenders in the symmetric capped game.
Each may face a different deterministic attack. -/
theorem four_attack_iff : V 4 < 0 ↔ ∀ x, Safe 4 x →
    ∃ j, CanReachFive j ∧ value x (purePlan (swapPlan j)) < 0 := by
  constructor
  · intro h x s
    have lose : ∃ j, value x (purePlan j) < 0 := by
      by_contra! hn
      apply (not_le.mpr h)
      apply (holds_iff 4 0).mp
      refine ⟨x,s.1,fun y => ?_⟩
      simp_rw [pure_right] at hn
      unfold value MatrixGame.expected
      simp_rw [Finset.mul_sum]
      rw [Finset.sum_comm]
      apply Finset.sum_nonneg
      intro j _
      have t := mul_nonneg (y.property.1 j) (hn j)
      rw [Finset.mul_sum] at t
      simpa only [mul_left_comm] using t
    obtain ⟨j,hj⟩ := lose
    refine ⟨swapPlan j, (reach_iff _).mpr ?_, by rwa [swapPlan_swapPlan]⟩
    intro c
    have g := s.2 _ c
    rw [swapPlan_swapPlan] at g
    exact (not_le.mpr hj) g
  intro h
  by_contra! hn
  obtain ⟨x,c,g⟩ := (holds_iff 4 0).mpr hn
  obtain ⟨j,_,hj⟩ := h x ⟨c, fun j _ => g _⟩
  exact (not_le.mpr hj) (g _)

end LostCities.OpenCap
