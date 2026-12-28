import LostCities.Fair
import LostCities.Symmetry
import LostCities.Infinite

namespace LostCities
open scoped Classical
open Cardinal Redundancy

/-- Every equilibrium gives expected cumulative margin zero to each seat. -/
theorem equilibrium_value_zero {x y : Strategy} (h : IsNash x y) :
    value x y = 0 :=
  MatrixGame.fair_value payoff swapPlan swapPlan_swapPlan payoff_swap h

/-- Strategies taken from different equilibria also guarantee zero when paired. -/
theorem cross_equilibrium {x y u v : Strategy} (h : IsNash x y) (k : IsNash u v) :
    IsNash x v ∧ value x v = 0 := by
  have a := equilibrium_value_zero h
  have b := equilibrium_value_zero k
  have e : value x v = 0 :=
    le_antisymm ((k.1 x).trans b.le) (a.ge.trans (h.2 v))
  exact ⟨⟨fun z => (k.1 z).trans (b.trans e.symm).le,
    fun z => (e.trans a.symm).le.trans (h.2 z)⟩, e⟩

-- Count each seat's strategies separately, too.
abbrev RowOptimal := {x : Strategy // ∃ y, IsNash x y}
abbrev ColOptimal := {y : Strategy // ∃ x, IsNash x y}

private theorem exact_size {P : Strategy → Prop}
    (f : Weight → Subtype P) (hf : Function.Injective f) :
    #(Subtype P) = 𝔠 := by
  refine le_antisymm ((mk_subtype_le P).trans strategies_upper) ?_
  simpa only [Weight, mk_Icc_real zero_lt_one] using mk_le_of_injective hf

theorem row_optimal_cardinality : #RowOptimal = 𝔠 := by
  obtain ⟨x,y,h⟩ := exists_nash
  refine exact_size (P := fun a => ∃ b, IsNash a b)
    (fun t => ⟨vary x t, vary y t, vary_nash h t t⟩) ?_
  intro t u htu
  exact vary_injective x (congrArg Subtype.val htu)

theorem col_optimal_cardinality : #ColOptimal = 𝔠 := by
  obtain ⟨x,y,h⟩ := exists_nash
  refine exact_size (P := fun b => ∃ a, IsNash a b)
    (fun t => ⟨vary y t, vary x t, vary_nash h t t⟩) ?_
  intro t u htu
  exact vary_injective y (congrArg Subtype.val htu)

end LostCities
