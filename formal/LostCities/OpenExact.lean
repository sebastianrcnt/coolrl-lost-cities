import LostCities.OpenBounds

/-! Equality cases for the stock-draw upper bound. If the opponent takes
stock on each turn, attaining seven points forces exactly one new column
and it must finish with precisely 8,9,10. -/
namespace LostCities.OpenChoice
open LastTurn Counts

theorem zero_unchanged {l z : List Card} (h : locked l) (e : Extend 2 l z)
    (eq : score z = score l) : z = l := by
  cases e with
  | same => rfl
  | @grow _ _ a _ ha e =>
    have := h a ha
    subst l
    rw [show score [] = 0 from rfl] at eq
    have hneg : twoCap (rank a) < 0 := by
      have := rank_le a
      unfold twoCap
      split_ifs <;> omega
    have := two_cap e
    omega

theorem triple_forced {l z : List Card} (h : locked l) (e : Extend 3 l z)
    (eq : score z = score l + 7) :
    l = [] ∧ ∃ a b c, z = [c,b,a] ∧ rank a = 8 ∧ rank b = 9 ∧ rank c = 10 := by
  cases e with
  | same => omega
  | @grow _ _ a _ ha e =>
    have := h a ha
    subst l
    refine ⟨rfl,?_⟩
    rw [show score [] = 0 from rfl,zero_add] at eq
    have bound := (three_cap e).trans (cap_bounds a).2.2
    have hr : rank a = 8 := by split at bound <;> omega
    cases e with
    | same => have := single_nonpos a; omega
    | @grow _ _ b _ hb e =>
      cases e with
      | same => have := two_low a b; omega
      | @grow _ _ c _ hc e =>
        cases e
        have h1 := rank_le b
        have h2 := rank_le c
        simp only [playable,Bool.or_eq_true,beq_iff_eq,decide_eq_true_eq] at hb hc
        exact ⟨a,b,c,rfl,hr,by omega,by omega⟩

theorem three_upper {l z : List Card} (h : locked l) (e : Extend 3 l z) :
    score z ≤ score l + 7 := by
  cases e with
  | same => omega
  | grow play tail =>
    have h := three_bound h play tail
    split at h <;> omega

theorem key_budget (b : Board) (s : Bool → Starts) (n : ℕ) (x : Plan)
    (ha : b.actor = true) (hs : b.stock.length = 3) :
    let z := play stop x 2 s (n+1) b
    let k := color (card b (x (view b s n)))
    z.cols false = b.cols false ∧
      Extend 3 (b.cols true k) (z.cols true k) ∧
      ∀ i, i ≠ k → Extend 2 (b.cols true i) (z.cols true i) := by
  let m := x (view b s n)
  let d := step b 2 (turn n) m
  let z := play stop x 2 s (n+1) b
  let k := color (card b m)
  have live : b.stock ≠ [] := by intro e; simp [e] at hs
  have hd : d.actor = false := by change (!b.actor) = false;rw [ha];rfl
  have h2 : budget d ≤ 2 := by
    rw [budget,hd]
    simp only [d,step,drawFrom]
    cases (resolve b m).source <;> simp [hs]
  have eq : z = play stop x 2 s n d := by
    rw [show z = play stop x 2 s (n+1) b from rfl,unfold_play,if_neg (by simp [live])]
    unfold go chosen
    rw [if_pos ha]
  have he (i) : Extend 2 (d.cols true i) (z.cols true i) := by
    rw [eq]
    exact (extend_play x s i d n).1.mono h2
  refine ⟨?_,?_,?_⟩
  · have other : d.cols false = b.cols false := by
      have h := unchanged_other b (turn n) m
      rw [ha] at h
      exact h
    change z.cols false = _
    rw [eq,← other]
    funext i
    exact (extend_play x s i d n).2
  · have h := extend_play x s k b (n+1)
    rw [show budget b = 3 by simp [budget,ha,hs]] at h
    exact h.1
  · intro i h
    have unchanged : d.cols true i = b.cols true i := by
      rcases column_change b (turn n) m i live ha with e|⟨_,eq,_,_⟩
      · exact e
      · exact (h eq.symm).elim
    rw [← unchanged]
    exact he i

def Completion (b z : Board) : Prop :=
  opened z true = opened b true + 1 ∧
  ∃ k a d c, b.cols true k = [] ∧ z.cols true k = [c,d,a] ∧
    rank a = 8 ∧ rank d = 9 ∧ rank c = 10 ∧
    ∀ i, i ≠ k → z.cols true i = b.cols true i

theorem finish_eight (b : Board) (s : Bool → Starts) (n : ℕ) (x : Plan)
    (ha : b.actor = true) (hs : b.stock.length = 3) (hl : ∀ i, locked (b.cols true i))
    (best : lead b + 7 ≤ result s (n+1) b x stop) :
    Completion b (play stop x 2 s (n+1) b) := by
  let z := play stop x 2 s (n+1) b
  let k := color (card b (x (view b s n)))
  obtain ⟨other,hk,hi⟩ := key_budget b s n x ha hs
  have opp : points z false = points b false := by unfold points;rw [other]
  change points b true - points b false + 7 ≤ points z true - points z false at best
  have he : points b true + 7 ≤ points z true := by omega
  change Extend 3 (b.cols true k) (z.cols true k) at hk
  have e : 7 = ∑ i : Color, (if i = k then 7 else 0 : ℤ) := by simp
  unfold points at he
  rw [e,← Finset.sum_add_distrib] at he
  have bounds (i : Color) : score (z.cols true i) ≤
      score (b.cols true i) + (if i = k then 7 else 0 : ℤ) := by
    split
    · rename_i eq
      subst i
      exact three_upper (hl k) hk
    · rename_i ne
      rw [add_zero]
      exact two_bound (hl i) (hi i ne)
  have eq (i : Color) : score (z.cols true i) =
      score (b.cols true i) + (if i = k then 7 else 0 : ℤ) := by
    refine le_antisymm (bounds i) ?_
    by_contra! bad
    exact (not_lt.mpr he) (Finset.sum_lt_sum (fun j _ => bounds j)
      ⟨i,Finset.mem_univ i,bad⟩)
  have same (i : Color) (ne : i ≠ k) : z.cols true i = b.cols true i := by
    apply zero_unchanged (hl i) (hi i ne)
    simpa only [if_neg ne,add_zero] using eq i
  have gain := eq k
  rw [if_pos rfl] at gain
  obtain ⟨empty,a,d,c,hcol,h1,h2,h3⟩ := triple_forced (hl k) hk gain
  refine ⟨?_,k,a,d,c,empty,hcol,h1,h2,h3,same⟩
  have one : 1 = ∑ i : Color, (if i = k then 1 else 0 : ℕ) := by simp
  change opened z true = _
  rw [opened,opened,one,← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  by_cases ne : i = k
  · subst i; simp [hcol,empty]
  · simp [same i ne,ne]

end LostCities.OpenChoice
