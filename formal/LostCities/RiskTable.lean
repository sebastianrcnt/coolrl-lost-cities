import LostCities.RiskAction

/-! Audited values for short placements. The tables contain upper gain
and smallest deficit in points, before converting to percentages. -/
namespace LostCities.OpenRisk

def figures (t : ℕ) (l : List ℕ) :=
  let xs := outcomes t l
  (upside xs,downside xs)

def hand (r w : ℕ) := r :: List.replicate w 0

def numberData (r : ℕ) : ℤ × ℤ :=
  ((r : ℤ) - 1, if 6 ≤ r then 10 - (r : ℤ) else 1)

/-- With two further placements the return bonus is impossible. Wagers
scale both extrema equally. The minimum deficit jumps at six because
the two smallest followups already sum to fifteen. -/
theorem two_more (r w : ℕ) (lo : 2 ≤ r) (hi : r ≤ 8) (cap : w ≤ 3) :
    figures 2 (hand r w) =
      ((1 + (w : ℤ)) * (numberData r).1,(1 + (w : ℤ)) * (numberData r).2) := by
  interval_cases r <;> interval_cases w <;> decide +kernel

theorem two_threshold (r w : ℕ) (lo : 2 ≤ r) (hi : r ≤ 8) (cap : w ≤ 3) :
    threshold (outcomes 2 (hand r w)) =
      if r < 6 then 1 / (r : ℝ) else (10 - (r : ℝ)) / 9 := by
  obtain ⟨up,dn⟩ := Prod.mk.inj (two_more r w lo hi cap)
  unfold threshold
  rw [up,dn]
  interval_cases r <;> interval_cases w <;> norm_num [numberData]

theorem short_wager (w : ℕ) (lo : 1 ≤ w) (hi : w ≤ 3) :
    figures 3 (List.replicate w 0) = (7 * (1 + (w : ℤ)),1 + (w : ℤ)) := by
  interval_cases w <;> decide +kernel

theorem wager_threshold (w : ℕ) (lo : 1 ≤ w) (hi : w ≤ 3) :
    threshold (outcomes 3 (List.replicate w 0)) = 1 / 8 := by
  obtain ⟨up,dn⟩ := Prod.mk.inj (short_wager w lo hi)
  unfold threshold
  rw [up,dn]
  interval_cases w <;> norm_num

end LostCities.OpenRisk
