import LostCities.RiskHorizon

/-! A zero-point expedition is not a profit. For cards on which ties
are possible, remove ties from the effective probability mass. -/
noncomputable section
open scoped Classical
namespace LostCities.OpenRisk
open Redundancy

variable {Ω : Type} [Fintype Ω] (μ : MatrixGame.Mix Ω) (s : Ω → ℤ)

def profit := prob μ (fun i => 0 < s i)
def tied := prob μ (fun i => s i = 0)

theorem split_success : success μ s = profit μ s + tied μ s := by
  simp only [success,profit,tied,prob,avg,← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  rcases lt_trichotomy (s i) 0 with neg|eq|pos
  · simp [neg.not_ge,neg.ne,neg.not_gt]
  · simp [eq]
  · simp [pos,pos.le,pos.ne']

/-- Allow exact break-even plays to carry zero weight on both sides.
After removing ties, the probability of profit among strictly positive
and strictly negative scores must reach the same threshold. -/
theorem profit_bound {xs : List ℤ} (legal : ∀ i, 0 < μ.val i → s i ∈ xs) :
    mean μ s + (downside xs : ℝ) * (1 - tied μ s) ≤
      ((upside xs : ℝ) + downside xs) * profit μ s := by
  have le : (upside xs : ℝ) * tied μ s ≤ charge μ s xs := by
    simp only [tied,prob,charge,avg,Finset.mul_sum]
    apply Finset.sum_le_sum
    intro i _
    rcases (μ.property.1 i).eq_or_lt with zero|pos
    · simp [← zero]
    by_cases eq : s i = 0
    · simp [eq,shortfall,mul_comm]
    simp only [if_neg eq,mul_zero]
    exact mul_nonneg pos.le (by exact_mod_cast shortfall_nonneg (legal i pos))
  have e := exact_mean μ s xs
  rw [split_success] at e
  linarith

theorem profit_required {xs : List ℤ} (legal : ∀ i, 0 < μ.val i → s i ∈ xs)
    (nonneg : 0 ≤ mean μ s) :
    threshold xs * (1 - tied μ s) ≤ profit μ s := by
  rw [threshold,div_mul_eq_mul_div,div_le_iff₀ (denominator xs),mul_comm (profit μ s)]
  exact (le_add_of_nonneg_left nonneg).trans (profit_bound μ s legal)

theorem strict_profit_required {xs : List ℤ} (legal : ∀ i, 0 < μ.val i → s i ∈ xs)
    (positive : 0 < mean μ s) :
    threshold xs * (1 - tied μ s) < profit μ s := by
  rw [threshold,div_mul_eq_mul_div,div_lt_iff₀ (denominator xs),mul_comm (profit μ s)]
  exact (lt_add_of_pos_left _ positive).trans_le (profit_bound μ s legal)

/-- Even optimistically, numbered starts need two more placements
and investment-only starts need three more. -/
theorem too_late (r w t : ℕ) (cap : w ≤ 3)
    (late : (2 ≤ r ∧ r ≤ 10 ∧ t ≤ 1) ∨ (r = 0 ∧ 1 ≤ w ∧ t ≤ 2)) :
    ∀ v ∈ outcomes t (if r = 0 then List.replicate w 0 else hand r w), v < 0 := by
  rcases late with ⟨lo,hi,nt⟩|⟨rfl,lo,nt⟩
  · interval_cases r <;> interval_cases t <;> interval_cases w <;> decide +kernel
  · interval_cases w <;> interval_cases t <;> decide +kernel

end LostCities.OpenRisk
