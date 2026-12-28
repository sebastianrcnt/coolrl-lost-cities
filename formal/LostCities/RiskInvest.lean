import LostCities.RiskHorizon

/-! After investments alone, additional wagers are still possible.
Optimize over the final number of investments subject to the turn budget. -/
namespace LostCities.OpenRisk
open Budget

/-- Best score conditional on a final count j of wagers. Candidates
using up all placements on investments are never optimal here. -/
def stake (t w j : ℕ) : ℤ :=
  let n := min 9 (w+t-j)
  (1 + (j : ℤ)) * ((staircase n 10 : ℤ) - 20) + (if 8 ≤ n+j then 20 else 0)

def invest (t w : ℕ) : ℤ × ℤ :=
  (max (stake t w w) (max (stake t w (min (w+1) 3)) (stake t w 3)),1 + (w : ℤ))

set_option maxHeartbeats 5000000 in
private theorem finite_table (t w : ℕ) (lo : 3 ≤ t) (hi : t ≤ 12-w)
    (hw : 1 ≤ w) (cap : w ≤ 3) :
    figures t (List.replicate w 0) = invest t w := by
  interval_cases w <;> interval_cases t <;> decide +kernel

theorem wager_formula (t w : ℕ) (lo : 3 ≤ t) (hw : 1 ≤ w) (cap : w ≤ 3) :
    figures t (List.replicate w 0) = invest t w := by
  have eq : slots (List.replicate w 0) = 12-w := by interval_cases w <;> decide
  have same : invest (min t (12-w)) w = invest t w := by
    have aux (j : ℕ) (hi : j ≤ 3) : stake (min t (12-w)) w j = stake t w j := by
      unfold stake
      rw [show min 9 (w + min t (12-w)-j) = min 9 (w+t-j) by omega]
    rw [invest,aux _ cap,aux _ (min_le_right _ _),aux _ le_rfl]
    rfl
  rw [← same,← finite_table _ _ (by omega) (min_le_right _ _) hw cap]
  unfold figures
  rw [saturated (List.replicate w 0) t,eq]

theorem investment_threshold (t w : ℕ) (lo : 3 ≤ t) (hw : 1 ≤ w) (cap : w ≤ 3) :
    threshold (outcomes t (List.replicate w 0)) =
      let pair := invest t w
      (pair.2 : ℝ) / ((pair.1 : ℝ) + pair.2) := by
  rw [← wager_formula t w lo hw cap]
  rfl

end LostCities.OpenRisk
