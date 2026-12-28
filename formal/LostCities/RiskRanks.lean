import LostCities.RiskHorizon

namespace LostCities.OpenRisk
open Budget

/-- After the first number r and w investments, take the largest possible
further ranks. The deficit refers to a failed recovery, not a tied score. -/
def compact (t r w : ℕ) : ℤ × ℤ :=
  let n := min t (10-r)
  let m := 1 + (w : ℤ)
  (m * ((r : ℤ) + staircase n 10 - 20) + (if 8 ≤ w+1+n then 20 else 0),
    m * (if 6 ≤ r then 10 - (r : ℤ) else 1))

set_option maxHeartbeats 3000000 in
private theorem finite_table (t r w : ℕ) (lo : 2 ≤ t) (hi : t ≤ 10-r)
    (low : 2 ≤ r) (high : r ≤ 8) (hw : w ≤ 3) :
    figures t (hand r w) = compact t r w := by
  interval_cases r <;> interval_cases t <;> interval_cases w <;> decide +kernel

/-- Every turn budget of at least two. Additional time does not help once
the last rank has been exhausted. No restriction on the opponent. -/
theorem number_formula (t r w : ℕ) (lo : 2 ≤ t) (low : 2 ≤ r) (high : r ≤ 8) (hw : w ≤ 3) :
    figures t (hand r w) = compact t r w := by
  have eq : slots (hand r w) = 10-r := by simp [slots,hand,show r ≠ 0 by omega]
  have same : compact (min t (10-r)) r w = compact t r w := by simp [compact]
  rw [← same,← finite_table _ _ _ (by omega) (min_le_right _ _) low high hw]
  unfold figures
  rw [saturated (hand r w) t,eq]

theorem number_threshold (t r w : ℕ) (lo : 2 ≤ t) (low : 2 ≤ r) (high : r ≤ 8) (hw : w ≤ 3) :
    threshold (outcomes t (hand r w)) =
      let pair := compact t r w
      (pair.2 : ℝ) / ((pair.1 : ℝ) + pair.2) := by
  rw [← number_formula t r w lo low high hw]
  rfl

end LostCities.OpenRisk
