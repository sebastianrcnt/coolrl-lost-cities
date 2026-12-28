import LostCities.RiskTree
import LostCities.Support

/-! The return of one expedition under an arbitrary finite distribution
on complete continuations. No independence between draws, hidden cards
or strategy choices is required. -/
namespace LostCities.OpenRisk

/-- Largest possible upside, or zero if the expedition cannot profit. -/
def upside (xs : List ℤ) := max 0 (xs.max?.getD 0)

/-- Smallest loss. If there are no losses, the failure weight is zero
and any positive default works. -/
def downside (xs : List ℤ) := -((xs.filter (· < 0)).max?.getD (-1))

theorem upside_nonneg (xs : List ℤ) : 0 ≤ upside xs := le_max_left _ _

theorem downside_pos (xs : List ℤ) : 0 < downside xs := by
  unfold downside
  cases h : (xs.filter (· < 0)).max? with
  | none => decide
  | some v =>
    have bad := (List.mem_filter.mp (List.max?_eq_some_iff.mp h).1).2
    simpa using bad

theorem best {s : ℤ} {xs : List ℤ} (mem : s ∈ xs) :
    s ≤ upside xs ∧ (s < 0 → s ≤ -downside xs) := by
  have high (a : List ℤ) (d : ℤ) (ha : s ∈ a) : s ≤ a.max?.getD d := by
    cases h : a.max? with
    | none => rw [List.max?_eq_none_iff.mp h] at ha;contradiction
    | some v => exact (List.max?_eq_some_iff.mp h).2 s ha
  refine ⟨(high xs 0 mem).trans (le_max_right _ _),fun neg => ?_⟩
  rw [downside,neg_neg]
  exact high _ _ (List.mem_filter.mpr ⟨mem,decide_eq_true neg⟩)

noncomputable section
open scoped Classical
open Redundancy Finish

variable {Ω : Type} [Fintype Ω] (μ : MatrixGame.Mix Ω) (s : Ω → ℤ)

def mean := avg μ (fun i => (s i : ℝ))

def prob (event : Ω → Prop) := avg μ (fun i => if event i then (1 : ℝ) else 0)

def success := prob μ (fun i => 0 ≤ s i)

/-- Losses worse than the smallest deficit, and wins below the upper
envelope, are charged as a nonnegative slack in the probability test. -/
def shortfall (xs : List ℤ) (v : ℤ) :=
  (if 0 ≤ v then upside xs else -downside xs) - v

theorem shortfall_nonneg {xs : List ℤ} {v : ℤ} (hv : v ∈ xs) : 0 ≤ shortfall xs v := by
  unfold shortfall
  apply sub_nonneg.mpr
  split
  · exact (best hv).1
  · exact (best hv).2 (by omega)

def charge (xs : List ℤ) := avg μ (fun i => (shortfall xs (s i) : ℝ))

theorem charge_nonneg {xs : List ℤ} (legal : ∀ i, 0 < μ.val i → s i ∈ xs) :
    0 ≤ charge μ s xs := by
  apply Finset.sum_nonneg
  intro i _
  rcases (μ.property.1 i).eq_or_lt with e|lt
  · rw [← e,zero_mul]
  exact mul_nonneg lt.le (by dsimp only;exact_mod_cast shortfall_nonneg (legal i lt))

theorem exact_mean (xs : List ℤ) :
    mean μ s + downside xs + charge μ s xs =
      ((upside xs : ℝ) + downside xs) * success μ s := by
  have replace : (downside xs : ℝ) = avg μ (fun _ => (downside xs : ℝ)) := by
    rw [avg,← Finset.sum_mul,μ.property.2,one_mul]
  conv_lhs => lhs; rhs; rw [replace]
  simp only [mean,charge,success,prob,avg,← Finset.sum_add_distrib,Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  by_cases good : 0 ≤ s i <;> simp [shortfall,good] <;> ring

theorem denominator (xs : List ℤ) : 0 < (upside xs : ℝ) + downside xs :=
  add_pos_of_nonneg_of_pos (by exact_mod_cast upside_nonneg xs)
    (Int.cast_pos.mpr (downside_pos _))

/-- The exact criterion includes the full distribution of shortfalls.
The simpler bound below is necessary but need not be sufficient. -/
theorem exact_test (xs : List ℤ) :
    0 ≤ mean μ s ↔
    ((downside xs : ℝ) + charge μ s xs) / ((upside xs : ℝ) + downside xs) ≤ success μ s := by
  rw [div_le_iff₀ (denominator xs),mul_comm (success μ s),← exact_mean]
  constructor <;> intro <;> linarith

def threshold (xs : List ℤ) : ℝ := (downside xs : ℝ) / ((upside xs : ℝ) + downside xs)

theorem minimum {xs : List ℤ} (legal : ∀ i, 0 < μ.val i → s i ∈ xs)
    (nonneg : 0 ≤ mean μ s) : threshold xs ≤ success μ s := by
  apply le_trans _ ((exact_test μ s xs).mp nonneg)
  exact div_le_div_of_nonneg_right (le_add_of_nonneg_right (charge_nonneg μ s legal))
    (denominator xs).le

theorem impossible {xs : List ℤ} (legal : ∀ i, 0 < μ.val i → s i ∈ xs)
    (red : ∀ v ∈ xs, v < 0) : mean μ s < 0 := by
  have le : mean μ s ≤ ∑ i, μ.val i * (-1 : ℝ) := by
    apply Finset.sum_le_sum
    intro i _
    rcases (μ.property.1 i).eq_or_lt with e|lt
    · simp [← e]
    have h := red _ (legal i lt)
    exact mul_le_mul_of_nonneg_left (by dsimp only; exact_mod_cast (show s i ≤ -1 by omega)) lt.le
  rw [← Finset.sum_mul,μ.property.2,one_mul] at le
  exact le.trans_lt (by norm_num)

end
end LostCities.OpenRisk
