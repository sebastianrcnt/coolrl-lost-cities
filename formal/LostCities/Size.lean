import LostCities.Game
import Mathlib.Analysis.Real.Cardinality

namespace LostCities
open Cardinal
open scoped Classical

abbrev Equilibria := {p : Strategy × Strategy // IsNash p.1 p.2}

/-- A distribution over the finite space of plans needs only finitely
many real coordinates. This bound applies to all strategies, optimal or not. -/
theorem strategies_upper : #Strategy ≤ 𝔠 := by
  calc
    #Strategy ≤ #(Plan → ℝ) := mk_subtype_le _
    _ = 𝔠 ^ #Plan := by rw [mk_arrow, lift_id, lift_id, mk_real]
    _ ≤ 𝔠 ^ ℵ₀ := power_le_power_left continuum_ne_zero mk_le_aleph0
    _ = 𝔠 := continuum_power_aleph0

theorem equilibria_upper : #Equilibria ≤ 𝔠 := by
  calc
    #Equilibria ≤ #(Strategy × Strategy) := mk_subtype_le _
    _ = #Strategy * #Strategy := by rw [mk_prod, lift_id]
    _ ≤ 𝔠 * 𝔠 := mul_le_mul' strategies_upper strategies_upper
    _ = 𝔠 := continuum_mul_self

theorem size_of_interval (f : Set.Icc (0 : ℝ) 1 → Equilibria) (hf : Function.Injective f) :
    #Equilibria = 𝔠 := by
  refine le_antisymm equilibria_upper ?_
  simpa only [mk_Icc_real zero_lt_one] using mk_le_of_injective hf

end LostCities
