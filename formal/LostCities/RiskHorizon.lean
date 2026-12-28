import LostCities.RiskTable

/-! Every score list stabilizes once the remaining ranks are exhausted.
In particular no time budget can rescue a first number above eight. -/
namespace LostCities.OpenRisk

def slots (l : List ℕ) :=
  if l.headD 0 = 0 then 9 + (3 - investments l) else 10 - l.headD 0

theorem fewer {v : ℕ} {l : List ℕ} (mem : v ∈ choices l) :
    slots (v :: l) < slots l := by
  unfold choices at mem
  rcases List.mem_append.mp mem with bet|card
  · split at bet
    · rename_i h
      obtain rfl := List.mem_singleton.mp bet
      simp only [slots,List.headD_cons,h.1,↓reduceIte]
      have next : investments (0 :: l) = investments l + 1 := by simp [investments]
      omega
    · contradiction
  · obtain ⟨rank,above⟩ := List.mem_filter.mp card
    have range : 2 ≤ v ∧ v ≤ 10 := by
      simp [Recovery.highFirst] at rank
      omega
    have hi := of_decide_eq_true above
    simp only [slots,List.headD_cons]
    split_ifs <;> omega

theorem plateau (l : List ℕ) (t : ℕ) (room : slots l ≤ t) :
    outcomes (t+1) l = outcomes t l := by
  induction t generalizing l with
  | zero =>
    have closed : choices l = [] := by
      apply List.eq_nil_iff_forall_not_mem.mpr
      intro v hv
      exact (Nat.not_lt_zero _) ((fewer hv).trans_le room)
    simp [outcomes,closed]
  | succ t ih =>
    simp only [outcomes]
    congr 1
    apply List.flatMap_congr
    intro v hv
    exact ih _ (by have := fewer hv; omega)

theorem saturated (l : List ℕ) (t : ℕ) :
    outcomes t l = outcomes (min t (slots l)) l := by
  by_cases early : t ≤ slots l
  · rw [min_eq_left early]
  rw [min_eq_right (by omega)]
  have room : slots l ≤ t := by omega
  clear early
  induction t,room using Nat.le_induction with
  | base => rfl
  | succ t h ih => exact (plateau l t h).trans ih

theorem dead_number (r w t : ℕ) (high : 9 ≤ r) (valid : r ≤ 10) (cap : w ≤ 3) :
    ∀ s ∈ outcomes t (hand r w), s < 0 := by
  rw [saturated]
  have bound : slots (hand r w) ≤ 1 := by simp [slots,hand];split <;> omega
  have small : min t (slots (hand r w)) ≤ 1 := (min_le_right _ _).trans bound
  generalize min t (slots (hand r w)) = n at small ⊢
  interval_cases n <;> interval_cases r <;> interval_cases w <;> decide +kernel

theorem dead_mean {Ω : Type} [Fintype Ω] (μ : MatrixGame.Mix Ω)
    (u : Ω → Scenario) {r w : ℕ} (high : 9 ≤ r) (valid : r ≤ 10) (cap : w ≤ 3)
    (ok : ∀ i, 0 < μ.val i → (u i).Valid ∧ (u i).start = hand r w) :
    mean μ (Scenario.points ∘ u) < 0 := by
  apply impossible μ _ _ (dead_number r w 1 high valid cap)
  intro i hi
  obtain ⟨h,start⟩ := ok i hi
  have mem := (u i).listed_scenario h le_rfl
  rw [start,saturated] at mem
  rw [saturated (hand r w) 1]
  have bound : slots (hand r w) ≤ 1 := by simp [slots,hand];split <;> omega
  rw [min_eq_right bound]
  by_cases early : (u i).turns < slots (hand r w)
  · rw [show min (u i).turns (slots (hand r w)) = 0 by omega,outcomes,List.mem_singleton] at mem
    change (u i).points ∈ _
    rw [mem];exact stopped _ _
  · rwa [min_eq_right (by omega)] at mem

end LostCities.OpenRisk
