import LostCities.Rules

/-! Public test for an opening followed by a pickup. The first two inputs
to unsafeOpen are the acting player's columns before the move and the
card being placed. The last input is the publicly visible pickup. -/
namespace LostCities.Budget

def increment (e : Color → List Card) (c : Card) :=
  score (c :: e (color c)) - score (e (color c))

def unsafeOpen (e : Color → List Card) (c d : Card) : Prop :=
  e (color c) = [] ∧ (playable (e (color d)) d = true → score [c] + increment e d < 0)

def costly (b : Board) (a : Move) : Prop :=
  a.place = true ∧ a.source.isSome = true ∧
  unsafeOpen (b.cols b.actor) (b.hand b.actor a.slot) ((drawFrom b a).headD 0)

end LostCities.Budget
