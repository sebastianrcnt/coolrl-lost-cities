import LostCities.Path

noncomputable section
namespace LostCities.LastTurn
open Redundancy
open scoped Classical

theorem payoff_le (x y : Plan) (k : Fin 8) : payoff x (patch k y) ≤ payoff x y := by
  unfold payoff
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
  apply Finset.sum_le_sum
  intro ω _
  exact Int.cast_le.mpr (margin_le x y k ω)

def changeLast (y : Strategy) (k : Fin 8) : Strategy := stdSimplex.map (patch k) y

theorem change_le (x y : Strategy) (k : Fin 8) : value x (changeLast y k) ≤ value x y := by
  unfold value changeLast
  rw [expected_avg,expected_avg]
  apply Finset.sum_le_sum
  intro i _
  apply mul_le_mul_of_nonneg_left _ (x.property.1 i)
  dsimp only
  rw [avg_map]
  apply Finset.sum_le_sum
  intro j _
  exact mul_le_mul_of_nonneg_left (payoff_le i j k) (y.property.1 j)

theorem change_nash {x y : Strategy} (h : IsNash x y) (k : Fin 8) :
    IsNash x (changeLast y k) := by
  have e := le_antisymm (change_le x y k) (h.2 _)
  exact ⟨fun z => (change_le z y k).trans ((h.1 z).trans e.ge),
    fun z => e.le.trans (h.2 z)⟩

/-- Ex ante probability of prescribing this actual, resolved move at the
given decision. This is not conditioning on a zero-probability event. -/
def prescribe (y : Strategy) (b : Board) (m : Move) : ℝ :=
  avg y (fun p => if resolve b (p (view b hands 0)) = m then 1 else 0)

theorem always (y : Strategy) (k : Fin 8) (b : Board)
    (ha : b.actor = true) (hq : Quiet (b.past true) 399) (hs : b.stock ≠ []) (m : Move) :
    prescribe (changeLast y k) b m = if dump k = m then 1 else 0 := by
  have hd : legal b (dump k) = true := by simp [legal,dump,hs]
  have hp (p : Plan) : patch k p (view b hands 0) = dump k := by
    simp [patch,view,ha,hq,show turn 0 = 399 from rfl]
  unfold prescribe changeLast
  rw [avg_map]
  simp only [avg, Function.comp_apply,hp, resolve_fixed b _ hd, ← Finset.sum_mul,y.property.2,one_mul]

/-- Legal reachability is witnessed by the fixed deal and cyclePlan for
both players. The two equilibria need not themselves follow cyclePlan. -/
theorem different_at_reachable :
    ∃ (b : Board) (x y z : Strategy), Prefix 1 b ∧ b.stock.length = 42 ∧
      b.actor = true ∧ b.hand true 1 = 9 ∧ b.hand true 7 = 15 ∧
      legal b (dump 1) = true ∧ legal b (dump 7) = true ∧
      IsNash x y ∧ IsNash x z ∧
      prescribe y b (dump 1) = 1 ∧ prescribe z b (dump 1) = 0 ∧
      prescribe z b (dump 7) = 1 ∧ y ≠ z := by
  obtain ⟨b,hp,_,hl⟩ := path 1 (by decide)
  obtain ⟨_,ha,hq,h1,h7⟩ := inv hp
  have hs : b.stock ≠ [] := by intro e; simp [e] at hl
  obtain ⟨x,y,h⟩ := exists_nash
  have a := always y 1 b ha hq hs (dump 1)
  have d := always y 7 b ha hq hs (dump 1)
  have c := always y 7 b ha hq hs (dump 7)
  have ne : dump 7 ≠ dump 1 := fun he => (by decide : (7 : Fin 8) ≠ 1) (congrArg Move.slot he)
  rw [if_pos rfl] at a c
  rw [if_neg ne] at d
  refine ⟨b,x,changeLast y 1,changeLast y 7,hp,hl,ha,h1,h7,?_,?_,change_nash h 1,
    change_nash h 7,a,d,c,?_⟩
  · simp [legal,dump,hs]
  · simp [legal,dump,hs]
  · intro e
    rw [e,d] at a
    exact zero_ne_one a
end LostCities.LastTurn
