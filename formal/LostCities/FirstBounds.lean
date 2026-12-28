import LostCities.FirstLock

/-! How much can the alternative earn on a suitably chosen first deal? -/
namespace LostCities.First
open OpenChoice SafeStart Recovery Isolation Budget

theorem numeric_floor {e : Color → List Card} (hn : Numeric e) :
    (rowsWorth rank e : ℤ) - 100 ≤ ∑ k, score (e k) := by
  have each (k : Color) : (worth rank (e k) : ℤ) - 20 ≤ score (e k) := by
    have no : ((e k).filter (fun c => rank c == 0)) = [] := by
      apply List.filter_eq_nil_iff.mpr
      intro c hc
      simp [(hn k c hc).ne']
    unfold score worth
    split
    · rename_i h
      simp [List.isEmpty_iff.mp h]
    rw [no]
    simp
    split <;> omega
  have h := Finset.sum_le_sum (s := Finset.univ) (fun k _ => each k)
  simpa [rowsWorth,Finset.sum_sub_distrib,Color] using h

theorem never_bet {A : Finset Card} (all : ∀ c, rank c = 0 → c ∈ A)
    (x : Plan) (s : Bool → Starts) (n : ℕ) (r : Round) (b : Board)
    (h : Numeric (b.cols false)) : Numeric ((play (block A) x r s n b).cols false) := by
  induction n generalizing b with
  | zero => exact h
  | succ n ih =>
    rw [play]
    split
    · exact h
    apply ih
    intro k d hd
    cases act : b.actor with
    | true =>
      simp only [step,act,↓reduceIte] at hd
      split at hd <;> exact h k _ hd
    | false =>
      simp only [step,act,Bool.false_eq_true,↓reduceIte] at hd
      split at hd
      · rename_i placed
        unfold resolve at hd placed
        split at placed
        · rename_i ok
          rw [if_pos ok,Function.update_self,Function.update_apply] at hd
          split at hd
          · rcases List.mem_cons.mp hd with rfl|old
            · simp only [block,decide_eq_true_eq] at placed
              exact Nat.pos_of_ne_zero (fun eq => placed (all _ eq))
            exact h _ _ old
          exact h _ _ hd
        · contradiction
      exact h _ _ hd

def low (r : ℕ) := if r ≤ 4 then r else 0
def bet (r : ℕ) := if r = 0 then 1 else 0
def flag (H : Finset Card) (c : Card) := if c ∈ H then 1 else 0

theorem small_column {b : Board} (sound : Sound b) (j : Color) {H : Finset Card}
    (mem : ∀ c ∈ b.cols true j, 4 < rank c → c ∈ H) :
    score (b.cols true j) ≤ 40 * (worth (flag H) (b.cols true j) : ℤ) := by
  let l := b.cols true j
  have L : worth (low ∘ rank) l ≤ 9 := (Nat.le_add_right _ _).trans (shared sound true j low)
  have B : worth (bet ∘ rank) l ≤ 3 := (Nat.le_add_right _ _).trans (shared sound true j bet)
  have eq (v : List Card) : bets v = worth (bet ∘ rank) v := by
    induction v with
    | nil => rfl
    | cons c v ih =>
      by_cases z : rank c = 0 <;> simp [bets,worth,bet,z] at ih ⊢ <;> omega
  rw [← eq] at B
  have cap (v : List Card) (ok : ∀ c ∈ v, 4 < rank c → c ∈ H) :
      (v.map rank).sum ≤ worth (low ∘ rank) v + 10 * worth (flag H) v := by
    induction v with
    | nil => simp
    | cons c v ih =>
      have q := ih (fun a ha => ok a (by simp [ha]))
      have p := ok c (by simp)
      have r : rank c ≤ 10 := by unfold rank;split <;> omega
      simp only [worth,List.map_cons,List.sum_cons,Function.comp_apply] at q ⊢
      have one : rank c ≤ low (rank c) + 10 * flag H c := by
        by_cases e : rank c ≤ 4
        · simp [low,e]
        simp [low,e,flag,p (by omega),r]
      omega
  have mass : 6*l.length ≤ (l.map rank).sum + 28 := mass_floor sound true j
  have bound := cap l mem
  change score l ≤ _
  unfold score
  split
  · positivity
  change (((l.map rank).sum : ℤ) - 20) * (1 + (bets l : ℤ)) +
    (if l.length ≥ 8 then 20 else 0) ≤ 40 * (worth (flag H) l : ℤ)
  have dis : bets l = 0 ∨ bets l = 1 ∨ bets l = 2 ∨ bets l = 3 := by omega
  rcases dis with e|e|e|e <;> rw [e] <;> split <;> omega

def Paid (b : Board) := ∀ w : Card → ℕ, total w b = ∑ c, w c

theorem paid (l r : Plan) (ω : Chance) (s : MatchState) (j : Round) :
    Paid (roundEnd l r ω s j) := by
  intro w
  simp only [roundEnd,conserved,deal_total]

theorem available (b : Board) (h : Paid b) (w : Card → ℕ) :
    rowsWorth w (b.cols true) ≤ ∑ c, w c := by
  rw [← h]
  simp only [total,tableWorth,Fintype.sum_bool]
  omega

theorem bad_start (d : Deal) (p : Bool) (u : Plan) :
    ∃ (y : Plan) (e : Deal), initialHand e true = initialHand d p ∧
      ∀ ω : Chance, ω 0 = (e,true) →
        let b := roundEnd y u ω initialMatch 0
        points b true - points b false ≤ 420 := by
  let H := (raw d p).toFinset
  let W := Finset.univ.filter (fun c : Card => rank c = 0)
  have hw : W.card = 15 := by decide
  have sz : H.card = 8 := raw_size _ _
  have sub : H ∪ W ⊆ H ∪ OpeningTarget.weakPool := by
    apply Finset.union_subset_union_right
    intro c hc
    simp [OpeningTarget.weakPool,(Finset.mem_filter.mp hc).2]
  have le : (H ∪ W).card ≤ 30 := (Finset.card_union_le _ _).trans (by omega)
  have ge : 30 ≤ (H ∪ OpeningTarget.weakPool).card :=
    le_trans (by decide : 30 ≤ OpeningTarget.weakPool.card)
      (Finset.card_le_card Finset.subset_union_right)
  obtain ⟨A,inc,out,size⟩ := Finset.exists_subsuperset_card_eq sub le ge
  obtain ⟨e,hand,cont⟩ := constrained d p A
    (Finset.Subset.trans Finset.subset_union_left inc) size initialMatch 0 u true
  refine ⟨block A,e,hand,fun ω he => ?_⟩
  let b := roundEnd (block A) u ω initialMatch 0
  have num : Numeric (b.cols false) :=
    never_bet (A := A) (fun c eq => inc (Finset.mem_union_right H
      (Finset.mem_filter.mpr ⟨Finset.mem_univ _,eq⟩))) _ _ _ _ _ (by intro k c hc;cases hc)
  have fl : -100 ≤ points b false := by
    have e := numeric_floor num
    unfold points
    omega
  have sound : Sound b := (Sound.dealt _ _ _).continue_play _ _ _ _ _
  have each (j : Color) := small_column sound j (H := H) (by
    intro c hc hi
    rcases Finset.mem_union.mp (out ((cont ω he j c hc).1)) with h|h
    · exact h
    exact False.elim (hi.not_ge (Finset.mem_filter.mp h).2))
  have bound : points b true ≤ 40 * (rowsWorth (flag H) (b.cols true) : ℤ) := by
    simp only [points,rowsWorth,Nat.cast_sum,Finset.mul_sum]
    exact Finset.sum_le_sum fun k _ => each k
  have count := available b (paid _ _ _ _ _) (flag H)
  have eq : ∑ c, flag H c = 8 := by simp [flag,sz]
  rw [eq] at count
  change points b true - points b false ≤ 420
  omega
end LostCities.First
