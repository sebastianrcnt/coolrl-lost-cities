import LostCities.HandPool

/-! Worst-case limitations conditional on an arbitrary initial hand.
The player's choices after the deal can depend on the entire history. -/
noncomputable section
open scoped Classical
namespace LostCities.SafeStart
open OpenChoice Isolation OpeningTarget Budget

/-- The tie-break and every card in the player's starting hand are fixed.
The opponent and remaining shuffle can still limit access to thirty cards. -/
theorem given_hand (d : Deal) (p tie : Bool) (A : Finset Card)
    (h : (raw d p).toFinset ⊆ A) (size : A.card = 30) :
    ∃ b : Plan, ∀ a : Plan, ∃ ω : Chance,
      initialHand (ω 0).1 p = initialHand d p ∧ (ω 0).2 = tie ∧
      Contained A ((finalBoard p a b ω 0).cols p) := by
  cases p with
  | true =>
    refine ⟨block A,fun a => ?_⟩
    obtain ⟨e,he,hb⟩ := constrained d true A h size initialMatch 0 a tie
    exact ⟨fun _ => (e,tie),he,rfl,hb (fun _ => (e,tie)) rfl⟩
  | false =>
    refine ⟨swapPlan (block A),fun a => ?_⟩
    obtain ⟨e,he,hb⟩ := constrained d false A h size initialMatch 0 (swapPlan a) (!tie)
    let ω : Chance := fun _ => (e,!tie)
    refine ⟨reverseChance ω,?_,Bool.not_not _,?_⟩
    · have hf := congrArg (fun u : Board => u.hand false)
        (flip_deal e false initialMatch.past)
      exact hf.trans he
    · have eq := mirror_final (block A) (swapPlan a) ω 0
      rw [swapPlan_swapPlan] at eq
      rw [eq]
      exact hb ω rfl

private theorem conserved (w : Card → ℕ) (x y : Plan) (r : Round) (s : Bool → Starts)
    (n : ℕ) (b : Board) : total w (play x y r s n b) = total w b := by
  induction n generalizing b with
  | zero => rfl
  | succ n ih =>
    rw [play]
    split
    · rfl
    rename_i live
    dsimp only
    rw [ih]
    exact step_total _ _ _ _ _ (by simpa using live)

private theorem available (w : Card → ℕ) (p : Bool) (a b : Plan) (ω : Chance) (j : Color) :
    worth w ((finalBoard p a b ω 0).cols p j) ≤ ∑ i, w i := by
  let f := finalBoard p a b ω 0
  have h : total w f = ∑ i, w i := by simp only [f,finalBoard,roundEnd,conserved,deal_total]
  have h1 : worth w (f.cols p j) ≤ rowsWorth w (f.cols p) :=
    Finset.single_le_sum (f := fun i => worth w (f.cols p i))
      (fun _ _ => Nat.zero_le _) (Finset.mem_univ _)
  have h2 : rowsWorth w (f.cols p) ≤ tableWorth w f.cols :=
    Finset.single_le_sum (f := fun q => rowsWorth w (f.cols q))
      (fun _ _ => Nat.zero_le _) (Finset.mem_univ _)
  rw [← h]
  exact (h1.trans h2).trans (Nat.le_add_left _ _)

def indicator (A : Finset Card) (c : Card) : ℕ := if c ∈ A then 1 else 0

private theorem indicator_sum (A : Finset Card) : (∑ c, indicator A c) = A.card := by
  unfold indicator
  rw [← Finset.card_filter]
  simp

def high (c : Card) := if 3 < rank c then 1 else 0

private theorem size_bound {A : Finset Card} {p : Bool} {a b : Plan} {ω : Chance}
    (h : Contained A ((finalBoard p a b ω 0).cols p)) (j : Color) :
    let l := (finalBoard p a b ω 0).cols p j
    l.length ≤ (group A j).card ∧ worth high l ≤ (highs A j).card := by
  intro l
  have mem (c) (hc : c ∈ l) : c ∈ group A j := Finset.mem_filter.mpr (h j c hc)
  have eq : l.length = worth (indicator (group A j)) l := by
    have aux (t : List Card) (incl : ∀ c ∈ t, c ∈ group A j) :
        t.length = worth (indicator (group A j)) t := by
      induction t with
      | nil => rfl
      | cons c tail ih =>
        have step := ih (fun z hz => incl z (List.mem_cons_of_mem _ hz))
        simp [worth,indicator,incl c (by simp),Nat.add_comm] at step ⊢
        exact step
    exact aux l mem
  have other : worth high l = worth (indicator (highs A j)) l := by
    unfold worth
    apply congrArg List.sum
    apply List.map_congr_left
    intro c hc
    simp [high,indicator,highs,mem c hc]
  rw [eq,other,← indicator_sum (group A j),← indicator_sum (highs A j)]
  exact ⟨available _ p a b ω j,available _ p a b ω j⟩

private theorem low_sum (l : List Card) :
    (l.map rank).sum + 3 * bets l ≤ 3 * l.length + 7 * worth high l := by
  induction l with
  | nil => simp [bets,worth]
  | cons c tail ih =>
    have r : rank c ≤ 10 := by unfold rank;split <;> omega
    have w : worth high (c::tail) = high c + worth high tail := rfl
    rw [List.length_cons,List.map_cons,List.sum_cons,w]
    by_cases zero : rank c = 0
    · have e : bets (c::tail) = bets tail + 1 := by simp [bets,zero]
      rw [e,zero,show high c = 0 by simp [high,zero]]
      omega
    · have e : bets (c::tail) = bets tail := by simp [bets,zero]
      rw [e]
      have le : rank c ≤ 3 + 7 * high c := by unfold high; split <;> omega
      omega

theorem second_score {l : List Card} (ord : Ordered l)
    (cap : l.length ≤ 4 ∨ l.length ≤ 5 ∧ worth high l ≤ 2) : score l ≤ 14 := by
  rcases cap with few|⟨few,h⟩
  · refine (column_ceiling ord (by omega)).trans ?_
    exact (by decide : ∀ n : Fin 5, ceiling n ≤ 14) ⟨_,by omega⟩
  have bound := low_sum l
  by_cases he : l = []
  · simp [he,score]
  simp only [score,show l.isEmpty = false by simp [he],Bool.false_eq_true,
    ↓reduceIte,if_neg (show ¬ l.length ≥ 8 by omega),add_zero]
  change (((l.map rank).sum : ℤ) - 20) * (1 + (bets l : ℤ)) ≤ 14
  by_cases t : 3 ≤ bets l
  · have e : ((l.map rank).sum : ℤ) - 20 ≤ 0 := by omega
    exact (mul_nonpos_of_nonpos_of_nonneg e (by positivity)).trans (by decide)
  have co : bets l = 0 ∨ bets l = 1 ∨ bets l = 2 := by omega
  rcases co with e|e|e <;> rw [e] <;> norm_num only <;> omega

def winners (v : ℤ) (b : Board) (p : Bool) : Finset Color :=
  Finset.univ.filter (fun j => b.cols p j ≠ [] ∧ v ≤ score (b.cols p j))

/-- A uniform guarantee on the first round conditional on one's starting
hand and the first player. At least k expeditions must each earn v points. -/
def Guarantee (d : Deal) (p tie : Bool) (k : ℕ) (v : ℤ) (s : Strategy) :=
  ∀ a, 0 < s.val a → ∀ b (ω : Chance), initialHand (ω 0).1 p = initialHand d p →
    (ω 0).2 = tie → k ≤ (winners v (finalBoard p a b ω 0) p).card

private theorem cap_count {d : Deal} {p tie : Bool} {k : ℕ} {v : ℤ} {s : Strategy}
    (g : Guarantee d p tie k v s) (A : Finset Card)
    (inc : (raw d p).toFinset ⊆ A) (sz : A.card = 30)
    (S : Finset Color) (weak : ∀ j ∉ S, ∀ l : List Card, Ordered l →
      l.length ≤ (group A j).card → worth high l ≤ (highs A j).card → score l < v) :
    k ≤ S.card := by
  obtain ⟨a,ha⟩ := some_weight s
  obtain ⟨b,hb⟩ := given_hand d p tie A inc sz
  obtain ⟨ω,hand,first,h⟩ := hb a
  apply (g a ha b ω hand first).trans
  apply Finset.card_le_card
  intro j hj
  by_contra ne
  obtain ⟨len,hi⟩ := size_bound h j
  have low := weak j ne _ (proper_final p a b ω 0 j) len hi
  exact low.not_ge (Finset.mem_filter.mp hj).2.2

/-- Even a perfectly chosen starting hand cannot guarantee a third
profitable color, nor a second color above fourteen, nor one above 100.
The statement allows a different, unrestricted continuation for every
subsequent information state. -/
theorem hand_limits {d : Deal} {p tie : Bool} {k : ℕ} {v : ℤ} {s : Strategy}
    (g : Guarantee d p tie k v s) (pos : 0 < v) :
    k = 0 ∨ (k = 1 ∧ v ≤ 100) ∨ (k = 2 ∧ v ≤ 14) := by
  have size := raw_size d p
  have third : k ≤ 2 := by
    obtain ⟨A,S,inc,sz,ss,cap⟩ := two_colors _ size
    rw [← ss]
    apply cap_count g A inc sz
    intro j hj l ord len _
    have small := len.trans (cap j hj)
    have z := column_ceiling ord (by omega)
    have l0 := (by decide : ∀ m : Fin 3, ceiling m.val ≤ 0) ⟨l.length,by omega⟩
    exact (z.trans l0).trans_lt pos
  have second : 14 < v → k ≤ 1 := by
    intro large
    obtain ⟨A,i,inc,sz,cap⟩ := second_cap _ size
    suffices k ≤ ({i} : Finset Color).card by simpa using this
    apply cap_count g A inc sz
    intro j hj l ord len hi
    have q := cap j (by simpa using hj)
    exact (second_score ord (by omega)).trans_lt large
  have first : 100 < v → k ≤ 0 := by
    intro large
    obtain ⟨A,inc,sz,cap⟩ := one_cap _ size
    apply cap_count g A inc sz ∅
    intro j _ l ord len _
    have small := len.trans (cap j)
    have z := column_ceiling ord (by omega)
    have l0 := (by decide : ∀ m : Fin 9, ceiling m.val ≤ 100) ⟨l.length,by omega⟩
    exact (z.trans l0).trans_lt large
  omega

end LostCities.SafeStart
