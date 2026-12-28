import LostCities.FourStock

/-! Tight columns in the five- to eight-placement endgames.
The score maximum pins down the entire rank sequence, including the number
of wagers. Rank 0 denotes an investment card. -/
namespace LostCities.WagerStock
open Budget

/-- Chronological ranks, indexed by the number of placements available. -/
def schedule : ℕ → List ℕ
  | 5 => [0,7,8,9,10]
  | 6 => [0,0,7,8,9,10]
  | 7 => [0,0,6,7,8,9,10]
  | 8 => [0,0,0,6,7,8,9,10]
  | _ => []

private def down : ℕ → ℕ → List ℕ
  | 0, _ => []
  | n+1, c => c :: down n (c-1)

/-- A zero at the top of an ordered column leaves only wagers below. -/
private theorem all_wagers {l : List Card} (h : Ordered l) (hc : limit l = 0) :
    bets l = l.length ∧ l.map rank = List.replicate l.length 0 := by
  induction l with
  | nil => simp [bets]
  | cons a l ih =>
    obtain ⟨hp,hl⟩ := h
    change rank a = 0 at hc
    have low : limit l = 0 := by
      cases l with
      | nil => rfl
      | cons b l => simpa [playable,hc] using hp
    obtain ⟨be,me⟩ := ih hl low
    have eq : bets (a::l) = bets l + 1 := by simp [bets,hc]
    simp [eq,hc,be,me,List.replicate_succ]

/-- Equality in the staircase sum bound forces the top ranks with no gaps. -/
private theorem tight {l : List Card} (h : Ordered l) (c : ℕ) (hc : limit l ≤ c) :
    (l.map rank).sum ≤ staircase (l.length - bets l) c ∧
    ((l.map rank).sum = staircase (l.length - bets l) c →
      l.map rank = down (l.length - bets l) c ++ List.replicate (bets l) 0) := by
  induction l generalizing c with
  | nil => simp [bets,staircase,down]
  | cons a l ih =>
    change rank a ≤ c at hc
    by_cases hz : rank a = 0
    · obtain ⟨be,me⟩ := all_wagers h hz
      rw [be,me,Nat.sub_self]
      simp [staircase,down]
    obtain ⟨hp,hl⟩ := h
    have ht : limit l ≤ c-1 := by
      cases l with
      | nil => simp [limit]
      | cons d l =>
        simp [playable] at hp
        change rank d ≤ _
        omega
    obtain ⟨hs,he⟩ := ih hl _ ht
    have be : bets (a::l) = bets l := by simp [bets,hz]
    have bn : bets l ≤ l.length := List.length_filter_le _ _
    rw [List.map_cons,List.sum_cons,List.length_cons,be,
      show l.length + 1 - bets l = (l.length-bets l) + 1 by omega,staircase,down]
    refine ⟨by omega,fun eq => ?_⟩
    rw [he (by omega),show rank a = c by omega]
    rfl

private def bound (n w : ℕ) : ℤ :=
  ((staircase (n-w) 10 : ℤ) - 20) * (1 + (w : ℤ)) +
    (if n ≥ 8 then 20 else 0)

private theorem sole : ∀ n w : Fin 9, 5 ≤ n.val → w.val ≤ n.val →
    ceiling n.val ≤ bound n.val w.val →
    bound n.val w.val = ceiling n.val ∧
    down (n.val-w.val) 10 ++ List.replicate w.val 0 = (schedule n.val).reverse := by decide

theorem forced_column {l : List Card} {D : ℕ} (lo : 5 ≤ D) (hi : D ≤ 8)
    (h : Ordered l) (hn : l.length ≤ D) (high : ceiling D ≤ score l) :
    l.length = D ∧ l.map rank = (schedule D).reverse := by
  have cap := column_ceiling h (by omega)
  have strict : ∀ n i : Fin 9, 5 ≤ n.val → i.val < n.val → ceiling i.val < ceiling n.val :=
    by decide
  have eq : l.length = D := by
    by_contra bad
    have := strict ⟨D,by omega⟩ ⟨l.length,by omega⟩ lo (by dsimp; omega)
    exact (not_lt.mpr (high.trans cap)) this
  subst D
  have top : limit l ≤ 10 := by
    cases l with
    | nil => simp [limit]
    | cons a _ => exact OpenChoice.rank_le a
  obtain ⟨le,t⟩ := tight h 10 top
  have nonempty : l.isEmpty = false := by
    have : l ≠ [] := List.length_pos_iff.mp (by omega)
    simp [this]
  have bets_le : bets l ≤ l.length := List.length_filter_le _ _
  have pos : 0 < 1 + (bets l : ℤ) := by omega
  have scoreEq : score l = ((l.map rank).sum - 20 : ℤ) * (1 + (bets l : ℤ)) +
      (if l.length ≥ 8 then 20 else 0) := by
    simp only [score,nonempty,Bool.false_eq_true,↓reduceIte,bets]
  have ub : score l ≤ bound l.length (bets l) := by
    rw [scoreEq,bound]
    exact add_le_add_left (mul_le_mul_of_nonneg_right
      (sub_le_sub (Int.ofNat_le.mpr le) le_rfl) pos.le) _
  obtain ⟨value,pattern⟩ := sole ⟨l.length,by omega⟩ ⟨bets l,by omega⟩ lo bets_le (high.trans ub)
  have exactSum : (l.map rank).sum = staircase (l.length - bets l) 10 := by
    by_contra bad
    have lt : score l < bound l.length (bets l) := by
      rw [scoreEq,bound]
      exact add_lt_add_left (mul_lt_mul_of_pos_right
        (sub_lt_sub_right (Int.ofNat_lt.mpr (lt_of_le_of_ne le bad)) _) pos) _
    exact (not_lt.mpr high) (lt.trans_eq value)
  exact ⟨rfl,(t exactSum).trans pattern⟩


private def orderedRanks : List ℕ → Bool
  | [] => true
  | [_] => true
  | a::b::l => (b == 0 || decide (b < a)) && orderedRanks (b::l)

private theorem order_of_ranks (l : List Card)
    (h : orderedRanks (l.map rank) = true) : Ordered l := by
  induction l with
  | nil => trivial
  | cons a l ih =>
    cases l with
    | nil => exact ⟨rfl,trivial⟩
    | cons b l =>
      rw [List.map_cons,List.map_cons,orderedRanks,Bool.and_eq_true] at h
      exact ⟨h.1,ih h.2⟩

private def rankScore (l : List ℕ) : ℤ :=
  if l.isEmpty then 0 else
    ((l.sum : ℤ) - 20) * (1 + ((l.filter (· == 0)).length : ℤ)) +
      (if l.length ≥ 8 then 20 else 0)

private theorem rank_score (l : List Card) : score l = rankScore (l.map rank) := by
  simp [rankScore,score,List.filter_map,Function.comp_def]

theorem schedule_data {D : ℕ} (lo : 5 ≤ D) (hi : D ≤ 8) :
    (schedule D).length = D ∧ (schedule D).head? = some 0 ∧
    0 < ceiling D := by
  interval_cases D <;> decide

theorem schedule_ok {D : ℕ} {l : List Card} (lo : 5 ≤ D) (hi : D ≤ 8)
    (hr : l.map rank = (schedule D).reverse) : Ordered l ∧ score l = ceiling D := by
  constructor
  · apply order_of_ranks
    rw [hr]
    interval_cases D <;> decide
  · rw [rank_score,hr]
    interval_cases D <;> decide


/-- The larger of the unrestricted payoff with one fewer placement
and the payoff from playing only numbers with all placements. -/
def threshold (D : ℕ) := max (ceiling (D-1))
  ((staircase D 10 : ℤ) - 20 + if D ≥ 8 then 20 else 0)

theorem threshold_table :
    [5,6,7,8].map threshold = [20,28,42,60] ∧
    [5,6,7,8].map ceiling = [28,42,60,100] := by decide

private theorem no_bets {a : Card} (ha : rank a ≠ 0) (l : List Card)
    (h : Ordered (l ++ [a])) : bets (l ++ [a]) = 0 := by
  induction l with
  | nil => simp [bets,ha]
  | cons c l ih =>
    have hc : rank c ≠ 0 := by
      intro hz
      have eq := (all_wagers h hz).2
      have last : rank a ∈ ((c::l) ++ [a]).map rank := by simp
      rw [eq,List.mem_replicate] at last
      exact ha last.2
    have tail := ih h.2
    simpa [bets,hc] using tail

theorem without_wager {D : ℕ} {a : Card} {l : List Card} (lo : 5 ≤ D) (hi : D ≤ 8)
    (h : Ordered (l ++ [a])) (hn : (l ++ [a]).length ≤ D)
    (ha : rank a ≠ 0) : score (l ++ [a]) ≤ threshold D := by
  by_cases eq : (l ++ [a]).length = D
  · have top : limit (l ++ [a]) ≤ 10 := by
      cases l with
      | nil => exact OpenChoice.rank_le a
      | cons b _ => exact OpenChoice.rank_le b
    have le := (tight h 10 top).1
    have hb := no_bets ha l h
    rw [eq,hb,Nat.sub_zero] at le
    have ne : (l ++ [a]).isEmpty = false := by simp
    have hs : score (l ++ [a]) =
        ((l ++ [a]).map rank).sum - 20 + (if D ≥ 8 then 20 else 0 : ℤ) := by
      unfold bets at hb
      simp only [score,ne,Bool.false_eq_true,↓reduceIte,hb,eq]
      simp
    rw [hs]
    exact le_max_of_le_right (by omega)
  · have small := column_ceiling h (by omega)
    have tab : ∀ d i : Fin 9, 5 ≤ d.val → i.val < d.val →
        ceiling i.val ≤ ceiling (d.val-1) := by decide
    apply le_max_of_le_left
    exact small.trans (tab ⟨D,by omega⟩ ⟨(l ++ [a]).length,by omega⟩ lo (by dsimp; omega))

end LostCities.WagerStock
