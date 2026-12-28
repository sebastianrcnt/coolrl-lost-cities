import LostCities.RiskEight

/-! Connect a proposed placement to the risk inequality. The deck-based
clock requires a stock-drawing opponent. The ply-based clock does not. -/
noncomputable section
namespace LostCities.OpenRisk
open Budget Recovery

/-- One complete scenario, including the specified action and subsequent
plans. The number n counts plies remaining *after* this action. -/
structure Scenario where
  b : Board
  x : Plan
  y : Plan
  r : Round
  s : Bool → Starts
  n : ℕ
  t : Ply
  a : Move

namespace Scenario
variable (u : Scenario)

def card := u.b.hand u.b.actor u.a.slot
def before := u.b.cols u.b.actor (color u.card)
def start := (u.card :: u.before).map rank
def after := step u.b u.r u.t u.a
def final := (play u.x u.y u.r u.s u.n u.after).cols u.b.actor (color u.card)
def points := score u.final
def turns := plays u.x u.y u.r u.s u.b.actor u.n u.after

structure Valid : Prop where
  sound : Sound u.b
  live : u.b.stock ≠ []
  ok : legal u.b u.a = true
  placed : u.a.place = true

theorem changed (h : u.Valid) :
    u.after.cols u.b.actor (color u.card) = u.card :: u.before := by
  simp [after,step,resolve_fixed _ _ h.ok,h.placed,before,card]

theorem listed_scenario (h : u.Valid) {T : ℕ} (time : u.turns ≤ T) :
    u.points ∈ outcomes T u.start := by
  have sound : Sound u.after := h.sound.moved u.r u.t u.a h.live
  have result := listed_play u.x u.y u.r u.s u.b.actor u.n u.after (color u.card) sound time
  rw [u.changed h] at result
  exact result

theorem from_eight (h : u.Valid) {w : ℕ} (he : u.start = 8 :: List.replicate w 0) :
    Eight w u.final := by
  have e := trajectory u.x u.y u.r u.s u.b.actor u.n u.after (color u.card)
  rw [u.changed h] at e
  simp only [start,List.map_cons,List.cons.injEq] at he
  exact ⟨_,_,_,he.2,he.1,e⟩

theorem by_plies : u.turns ≤ u.n / 2 := by
  have bound := clock_bound u.x u.y u.r u.s u.b.actor u.n u.after
  have other : u.after.actor ≠ u.b.actor := by
    change (!u.b.actor) ≠ u.b.actor
    cases u.b.actor <;> decide
  rw [if_neg other] at bound
  unfold turns
  omega

theorem by_stock (h : u.Valid) (race : Racing u.b.actor u.x u.y) :
    u.turns ≤ timeAfter u.b.stock.length u.a :=
  time_after_move u.x u.y u.r u.s u.n u.b u.t u.a h.ok race

end Scenario

variable {Ω : Type} [Fintype Ω] (μ : MatrixGame.Mix Ω) (u : Ω → Scenario)
  {l : List ℕ} {T : ℕ}

/-- The distribution may incorporate arbitrary correlations among the
hidden cards and plans. Only its positive weight outcomes matter. -/
theorem action_minimum
    (ok : ∀ i, 0 < μ.val i → (u i).Valid ∧ (u i).start = l ∧ (u i).turns ≤ T)
    (nonneg : 0 ≤ mean μ (Scenario.points ∘ u)) :
    threshold (outcomes T l) ≤ success μ (Scenario.points ∘ u) := by
  apply minimum μ _ _ nonneg
  intro i hi
  obtain ⟨valid,start,cap⟩ := ok i hi
  rw [← start]
  exact (u i).listed_scenario valid cap

/-- With D stock cards before the move and a racing opponent, a pile
pickup leaves at most D−1 further own turns and a stock draw at most D−2.
A rival who recycles piles need not respect that clock. -/
theorem stock_minimum (D : ℕ) (pile : Bool)
    (ok : ∀ i, 0 < μ.val i → (u i).Valid ∧ (u i).start = l ∧
      (u i).b.stock.length = D ∧ (u i).a.source.isSome = pile ∧
      Racing (u i).b.actor (u i).x (u i).y)
    (nonneg : 0 ≤ mean μ (Scenario.points ∘ u)) :
    threshold (outcomes (if pile then D-1 else D-2) l) ≤ success μ (Scenario.points ∘ u) := by
  apply action_minimum μ u _ nonneg
  intro i hi
  obtain ⟨valid,start,deck,source,race⟩ := ok i hi
  refine ⟨valid,start,?_⟩
  simpa only [timeAfter,deck,source] using (u i).by_stock valid race

theorem ply_minimum
    (ok : ∀ i, 0 < μ.val i → (u i).Valid ∧ (u i).start = l ∧ (u i).n / 2 ≤ T)
    (nonneg : 0 ≤ mean μ (Scenario.points ∘ u)) :
    threshold (outcomes T l) ≤ success μ (Scenario.points ∘ u) := by
  apply action_minimum μ u _ nonneg
  intro i hi
  obtain ⟨valid,start,room⟩ := ok i hi
  exact ⟨valid,start,(u i).by_plies.trans room⟩

theorem eight_action {w : ℕ} (hw : w ≤ 3)
    (ok : ∀ i, 0 < μ.val i → (u i).Valid ∧ (u i).start = 8 :: List.replicate w 0) :
    0 ≤ mean μ (Scenario.points ∘ u) ↔
    (2 + prob μ (shortNine ∘ Scenario.final ∘ u) +
      10 * prob μ (neither ∘ Scenario.final ∘ u)) / 9 ≤ prob μ (both ∘ Scenario.final ∘ u) :=
  exact_eight μ (Scenario.final ∘ u) hw (fun i hi => (u i).from_eight (ok i hi).1 (ok i hi).2)

end LostCities.OpenRisk
