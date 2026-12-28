import LostCities.Budget
import LostCities.Behavior
import LostCities.OpenConservation

/-! Rank budgets in one color. A weight argument proves that even with
the eight-card bonus, twenty in numbered cards is the exact threshold
for an opened expedition to avoid a loss. All deals, both seats. -/
namespace LostCities.Recovery
open Budget Finish OpenChoice

def ranks : List ℕ := [0,0,0,2,3,4,5,6,7,8,9,10]
def supply (f : ℕ → ℕ) := (ranks.map f).sum
def stockWeight (i : Color) (f : ℕ → ℕ) (c : Card) :=
  if color c = i then f (rank c) else 0
def amount (l : List Card) := (l.map rank).sum

theorem supply_eq (i : Color) (f : ℕ → ℕ) :
    ∑ c, stockWeight i f c = supply f := by
  have aux (l : List Card) : (l.map (stockWeight i f)).sum =
      (((l.filter (fun c => color c == i)).map rank).map f).sum := by
    induction l with
    | nil => rfl
    | cons a l ih =>
      rw [List.map_cons,List.sum_cons,ih]
      by_cases h : color a = i <;> simp [stockWeight,h]
  have hl : (((List.ofFn (id : Card → Card)).filter
      (fun c => color c == i)).map rank) = ranks := by fin_cases i <;> decide
  have eq := aux (List.ofFn (id : Card → Card))
  rw [hl,List.map_ofFn,List.sum_ofFn] at eq
  exact eq

structure Sound (b : Board) : Prop where
  fits : ∀ p i, ∀ c ∈ b.cols p i, color c = i
  funds : ∀ i f, total (stockWeight i f) b = supply f

theorem Sound.dealt (d : Deal) (p : Bool) (past : Bool → History) :
    Sound (deal d p past) :=
  ⟨fun _ _ _ h => False.elim (List.not_mem_nil h),
    fun i f => (deal_total _ _ _ _).trans (supply_eq i f)⟩

theorem Sound.moved {b : Board} (h : Sound b) (r : Round) (t : Ply) (a : Move)
    (live : b.stock ≠ []) : Sound (step b r t a) := by
  refine ⟨?_,fun i f => (step_total _ b r t a live).trans (h.funds i f)⟩
  intro p i c
  simp only [step]
  split
  · by_cases hp : p = b.actor
    · subst p
      rw [Function.update_self]
      by_cases hi : i = color (b.hand b.actor (resolve b a).slot)
      · subst i
        rw [Function.update_self]
        intro mem
        rcases List.mem_cons.mp mem with rfl | mem
        · rfl
        · exact h.fits _ _ _ mem
      · rw [Function.update_of_ne hi]
        exact h.fits _ _ _
    · rw [Function.update_of_ne hp]; exact h.fits _ _ _
  · exact h.fits _ _ _

theorem Sound.continue_play {b : Board} (h : Sound b) (x y : Plan)
    (r : Round) (s : Bool → Starts) (n : ℕ) : Sound (play x y r s n b) := by
  induction n generalizing b with
  | zero => exact h
  | succ n ih =>
    rw [play]
    split
    · exact h
    rename_i live
    exact ih (h.moved _ _ _ (by simpa using live))

theorem Sound.occurs {b : Board} {x y : Plan} {ω : Chance} {r : Round} {n : ℕ}
    (h : Occurs x y ω r n b) : Sound b := by
  induction h with
  | start => exact .dealt _ _ _
  | more _ live ih => exact ih.moved _ _ _ live

theorem Sound.visit {b : Board} {x y : Plan} {ω : Chance} {n : ℕ}
    (h : Visit x y ω n b) : Sound b := by
  induction h with
  | first => exact .dealt _ _ _
  | more _ live _ ih => exact ih.moved _ _ _ live

theorem shared {b : Board} (h : Sound b) (p : Bool) (i : Color) (f : ℕ → ℕ) :
    worth (f ∘ rank) (b.cols p i) + worth (f ∘ rank) (b.cols (!p) i) ≤ supply f := by
  have bound (z : Bool) :
      worth (f ∘ rank) (b.cols z i) ≤ rowsWorth (stockWeight i f) (b.cols z) := by
    have eq : (b.cols z i).map (f ∘ rank) = (b.cols z i).map (stockWeight i f) := by
      apply List.map_congr_left
      intro c hc
      simp [stockWeight,h.fits z i _ hc]
    unfold worth
    rw [eq]
    exact Finset.single_le_sum (f := fun j => worth (stockWeight i f) (b.cols z j))
      (fun _ _ => Nat.zero_le _) (Finset.mem_univ i)
  have bal := h.funds i f
  simp only [total,tableWorth,Fintype.sum_bool] at bal
  have hz := bound false
  have ho := bound true
  cases p <;> simp only [Bool.not_true,Bool.not_false] <;> omega

theorem joint_ranks {b : Board} (h : Sound b) (p : Bool) (i : Color) :
    amount (b.cols p i) + amount (b.cols (!p) i) ≤ 54 :=
  shared h p i id

/-- The entire color has only 28 points of shortfall below a six per card.
Compared to the floor 6*8, that forces at least 20 points at length eight. -/
theorem mass_floor {b : Board} (h : Sound b) (p : Bool) (i : Color) :
    6 * (b.cols p i).length ≤ amount (b.cols p i) + 28 := by
  let f := fun r : ℕ => 6-r
  have ht (l : List Card) : 6*l.length ≤ amount l + worth (f ∘ rank) l := by
    induction l with
    | nil => exact Nat.zero_le _
    | cons a l ih =>
      simp only [amount,worth,List.map_cons,List.sum_cons,List.length_cons,
        Function.comp_apply,f] at ih ⊢
      omega
  have hl := ht (b.cols p i)
  have hq := shared h p i f
  rw [show supply f = 28 from rfl] at hq
  omega

theorem bonus_funded {b : Board} (h : Sound b) (p : Bool) (i : Color)
    (bonus : 8 ≤ (b.cols p i).length) : 20 ≤ amount (b.cols p i) := by
  have := mass_floor h p i
  omega

theorem negative_identity {b : Board} (h : Sound b) (p : Bool) (i : Color)
    (opened : b.cols p i ≠ []) (low : amount (b.cols p i) < 20) :
    score (b.cols p i) = ((amount (b.cols p i) : ℤ) - 20) * (1 + (bets (b.cols p i) : ℤ)) := by
  have short : ¬8 ≤ (b.cols p i).length := fun h₀ => low.not_ge (bonus_funded h p i h₀)
  simp [score,short,opened,amount,bets]

theorem break_even_iff {b : Board} (h : Sound b) (p : Bool) (i : Color)
    (opened : b.cols p i ≠ []) :
    0 ≤ score (b.cols p i) ↔ 20 ≤ amount (b.cols p i) := by
  constructor
  · intro hs
    by_contra! low
    rw [negative_identity h p i opened low] at hs
    exact (not_lt.mpr hs) (mul_neg_of_neg_of_pos (by omega) (by omega))
  · intro enough
    have ne : (b.cols p i).isEmpty = false := by simp [opened]
    simp only [score,ne,Bool.false_eq_true,↓reduceIte]
    unfold amount at enough
    exact add_nonneg (mul_nonneg (by omega) (by omega)) (by split <;> decide)

end LostCities.Recovery
