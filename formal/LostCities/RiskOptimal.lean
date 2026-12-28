import LostCities.RiskInvest
import LostCities.RiskRanks
import LostCities.RiskStrict

/-! Optimality of the risk inequality given only a score list.
A mixture of its two extremal returns attains the bound. This is
sharp over probability laws on the list, and does not assert that every
law can be induced by play or by a uniform shuffle. -/
noncomputable section
namespace LostCities.OpenRisk

theorem extremes {xs : List ℤ} (good : ∃ v ∈ xs, 0 ≤ v) (bad : ∃ v ∈ xs, v < 0) :
    upside xs ∈ xs ∧ -downside xs ∈ xs := by
  obtain ⟨g,hg,nonneg⟩ := good
  obtain ⟨b,hb,neg⟩ := bad
  constructor
  · unfold upside
    cases e : xs.max? with
    | none => rw [List.max?_eq_none_iff.mp e] at hg;contradiction
    | some v =>
      obtain ⟨mem,le⟩ := List.max?_eq_some_iff.mp e
      exact (max_eq_right (nonneg.trans (le g hg))).symm ▸ mem
  · rw [downside,neg_neg]
    cases e : (xs.filter (· < 0)).max? with
    | none =>
      have member : b ∈ xs.filter (· < 0) := List.mem_filter.mpr ⟨hb,decide_eq_true neg⟩
      rw [List.max?_eq_none_iff.mp e] at member
      contradiction
    | some v => exact (List.mem_filter.mp (List.max?_eq_some_iff.mp e).1).1

theorem threshold_range (xs : List ℤ) : 0 < threshold xs ∧ threshold xs ≤ 1 := by
  refine ⟨div_pos (by exact_mod_cast downside_pos xs) (denominator xs),?_⟩
  rw [threshold,div_le_iff₀ (denominator xs),one_mul]
  exact le_add_of_nonneg_left (by exact_mod_cast upside_nonneg xs)

/-- No larger necessary constant follows from the score list alone.
Even two outcomes suffice to break even at exactly the threshold. -/
theorem sharp {xs : List ℤ} (good : ∃ v ∈ xs, 0 ≤ v) (bad : ∃ v ∈ xs, v < 0) :
    ∃ (μ : MatrixGame.Mix Bool) (s : Bool → ℤ), (∀ i, s i ∈ xs) ∧
      mean μ s = 0 ∧ success μ s = threshold xs := by
  obtain ⟨high,low⟩ := extremes good bad
  obtain ⟨pos,le⟩ := threshold_range xs
  let μ : MatrixGame.Mix Bool := ⟨fun b => if b then threshold xs else 1 - threshold xs,
    by
      constructor
      · intro b;cases b
        · exact sub_nonneg.mpr le
        · exact pos.le
      · simp⟩
  let s := fun b : Bool => if b then upside xs else -downside xs
  refine ⟨μ,s,fun b => by cases b;exact low;exact high,?_,?_⟩
  · simp only [mean,Redundancy.avg,Fintype.sum_bool,μ,s,Bool.false_eq_true,
      ↓reduceIte,Int.cast_neg,threshold]
    have h := (denominator xs).ne'
    field_simp
    ring
  · simp [success,prob,Redundancy.avg,μ,s,upside_nonneg,(downside_pos xs).not_ge]

/-- An immediately usable bound for a numbered opening with any preceding
investments. T is an upper bound on our further placements. -/
theorem numbered_action {Ω : Type} [Fintype Ω] (μ : MatrixGame.Mix Ω)
    (u : Ω → Scenario) {r w T : ℕ} (lo : 2 ≤ T) (low : 2 ≤ r) (high : r ≤ 8) (hw : w ≤ 3)
    (ok : ∀ i, 0 < μ.val i → (u i).Valid ∧ (u i).start = hand r w ∧ (u i).turns ≤ T)
    (nonneg : 0 ≤ mean μ (Scenario.points ∘ u)) :
    let pair := compact T r w
    (pair.2 : ℝ) / ((pair.1 : ℝ) + pair.2) ≤ success μ (Scenario.points ∘ u) := by
  have h := action_minimum μ u ok nonneg
  rw [number_threshold T r w lo low high hw] at h
  exact h

theorem wager_action {Ω : Type} [Fintype Ω] (μ : MatrixGame.Mix Ω)
    (u : Ω → Scenario) {w T : ℕ} (lo : 3 ≤ T) (hw : 1 ≤ w) (cap : w ≤ 3)
    (ok : ∀ i, 0 < μ.val i → (u i).Valid ∧
      (u i).start = List.replicate w 0 ∧ (u i).turns ≤ T)
    (nonneg : 0 ≤ mean μ (Scenario.points ∘ u)) :
    let pair := invest T w
    (pair.2 : ℝ) / ((pair.1 : ℝ) + pair.2) ≤ success μ (Scenario.points ∘ u) := by
  have h := action_minimum μ u ok nonneg
  rw [investment_threshold T w lo hw cap] at h
  exact h

end LostCities.OpenRisk
