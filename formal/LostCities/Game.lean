import LostCities.Rules
import LostCities.Minimax

noncomputable section
open scoped Classical
namespace LostCities

/-- Average over all triples of independent shuffled decks and fair tie-breaks. -/
def payoff (x y : Plan) : ℝ :=
  (∑ ω : Chance, (margin x y ω : ℝ)) / Fintype.card Chance

theorem chance_positive : 0 < Fintype.card Chance := Fintype.card_pos

theorem plans_finite : Finite Plan := inferInstance

abbrev Strategy := MatrixGame.Mix Plan

/-- Expected final score difference, with independent randomization over plans. -/
def value (x y : Strategy) : ℝ := MatrixGame.expected payoff x y

def IsNash (x y : Strategy) : Prop :=
  (∀ x' : Strategy, value x' y ≤ value x y) ∧
  (∀ y' : Strategy, value x y ≤ value x y')

/-- The capped three-round game has a mixed Nash equilibrium. -/
theorem exists_nash : ∃ x y : Strategy, IsNash x y :=
  MatrixGame.exists_nash payoff

end LostCities
