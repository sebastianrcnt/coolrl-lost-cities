import LostCities.Correction

/-! Opponent always draws stock. No matter how many piles the mover recycles,
three stock cards give at most three plays to that mover. With all existing
expeditions blocked at 10, the only way to gain seven points in this budget
starts with an 8 and a pile draw. -/
namespace LostCities.OpenChoice
open LastTurn Counts

def locked (l : List Card) : Prop :=
  ∀ c, playable l c = true → l = []

theorem ten_locked (c : Card) (t : List Card) (h : rank c = 10) :
    locked (c :: t) := by
  intro d e
  have hd : rank d ≤ 10 := by unfold rank; split <;> omega
  simp [playable,h,hd.not_gt] at e

inductive Extend : ℕ → List Card → List Card → Prop
  | same {n l} : Extend n l l
  | grow {n l c z} : playable l c = true → Extend n (c::l) z → Extend (n+1) l z

theorem Extend.mono {n m : ℕ} {l z} (e : Extend n l z) (h : n ≤ m) :
    Extend m l z := by
  induction e generalizing m with
  | same => exact .same
  | grow ha _ ih =>
    cases m with
    | zero => omega
    | succ m => exact .grow ha (ih (by omega))

theorem rank_le (a : Card) : rank a ≤ 10 := by unfold rank; split <;> omega

theorem two_low (a b : Card) : score [b,a] ≤ 0 := by
  have ha := rank_le a
  have hb := rank_le b
  by_cases ra : rank a = 0 <;> by_cases rb : rank b = 0 <;> simp [score,ra,rb] <;> omega

/-- Upper envelope after a play on an empty column with one or two
future opportunities. The identity of the remaining ranks is unrestricted. -/
def twoCap (r : ℕ) : ℤ :=
  if r = 0 then -20 else if r = 10 then -10 else (r : ℤ) - 10

def threeCap (r : ℕ) : ℤ :=
  if r = 0 then -2 else if r = 10 then -10 else if r = 9 then -1 else (r : ℤ) - 1

theorem cap_bounds (c : Card) :
    twoCap (rank c) ≤ 0 ∧ twoCap (rank c) ≤ threeCap (rank c) ∧
      threeCap (rank c) ≤ (if rank c = 8 then 7 else 6) := by
  have h := rank_le c
  unfold twoCap threeCap
  split_ifs <;> omega

theorem one_card (a : Card) : score [a] ≤ twoCap (rank a) := by
  have h := rank_le a
  by_cases ha : rank a = 0
  · simp [score,twoCap,ha]
  · simp [score,twoCap,ha]
    split <;> omega

theorem two_cards (a b : Card) (hab : playable [a] b = true) :
    score [b,a] ≤ twoCap (rank a) := by
  have ha := rank_le a
  have hb := rank_le b
  simp only [playable,Bool.or_eq_true,beq_iff_eq,decide_eq_true_eq] at hab
  by_cases ra : rank a = 0
  · by_cases rb : rank b = 0 <;> simp [score,twoCap,ra,rb]
    omega
  have rb : rank b ≠ 0 := by omega
  simp [score,twoCap,ra,rb]
  split <;> omega

theorem three_cards (a b c : Card) (hab : playable [a] b = true)
    (hbc : playable [b,a] c = true) : score [c,b,a] ≤ threeCap (rank a) := by
  have ha := rank_le a
  have hb := rank_le b
  have hc := rank_le c
  simp only [playable,Bool.or_eq_true,beq_iff_eq,decide_eq_true_eq] at hab hbc
  by_cases ra : rank a = 0
  · by_cases rb : rank b = 0 <;> by_cases rc : rank c = 0 <;>
      simp [score,threeCap,ra,rb,rc] <;> omega
  have rb : rank b ≠ 0 := by omega
  have rc : rank c ≠ 0 := by omega
  simp [score,threeCap,ra,rb,rc]
  split_ifs <;> omega

theorem two_cap {z : List Card} {a : Card} (e : Extend 1 [a] z) :
    score z ≤ twoCap (rank a) := by
  cases e with
  | same => exact one_card a
  | @grow _ _ b _ hb e =>
    cases e
    exact two_cards a b hb

theorem three_cap {z : List Card} {a : Card} (e : Extend 2 [a] z) :
    score z ≤ threeCap (rank a) := by
  cases e with
  | same => exact (one_card a).trans (cap_bounds a).2.1
  | @grow _ _ b _ hb e =>
    cases e with
    | same => exact (two_cards a b hb).trans (cap_bounds a).2.1
    | @grow _ _ c _ hc e =>
      cases e
      exact three_cards a b c hb hc

theorem three_high (a b c : Card) (hab : playable [a] b = true)
    (hbc : playable [b,a] c = true) : score [c,b,a] ≤ (if rank a = 8 then 7 else 6) := by
  exact (three_cards a b c hab hbc).trans (cap_bounds a).2.2

theorem two_bound {l z : List Card} (h : locked l) (e : Extend 2 l z) :
    score z ≤ score l := by
  cases e with
  | same => exact le_rfl
  | @grow _ _ a _ ha e =>
    have := h a ha
    subst l
    cases e with
    | same => exact single_nonpos _
    | @grow _ _ b _ _ e =>
      cases e
      exact two_low _ _

theorem three_bound {l z : List Card} {a : Card} (h : locked l)
    (ha : playable l a = true) (e : Extend 2 (a::l) z) :
    score z ≤ score l + (if rank a = 8 then 7 else 6) := by
  have he := h a ha
  subst l
  have hs : score [] = 0 := rfl
  rw [hs,zero_add]
  exact (three_cap e).trans (cap_bounds a).2.2

def budget (b : Board) := b.stock.length - (if b.actor then 0 else 1)

theorem column_change (b : Board) (t : Ply) (m : Move) (i : Color)
    (hs : b.stock ≠ []) (ha : b.actor = true) :
    let c := b.hand true (resolve b m).slot
    (step b 2 t m).cols true i = b.cols true i ∨
      ((resolve b m).place = true ∧ color c = i ∧ playable (b.cols true i) c = true ∧
       (step b 2 t m).cols true i = c :: b.cols true i) := by
  let c := b.hand true (resolve b m).slot
  by_cases hp : (resolve b m).place = true
  · by_cases hi : color c = i
    · subst i
      have h := (Bool.and_eq_true_iff.mp (resolve_legal b m hs)).1
      simp only [hp,ha,Bool.not_true,Bool.false_or] at h
      refine .inr ⟨hp,rfl,h,?_⟩
      simp only [step,hp,ha,↓reduceIte,Function.update_self,c]
    · left
      have hi' : i ≠ color (b.hand true (resolve b m).slot) := Ne.symm hi
      simp only [step,hp,ha,↓reduceIte,Function.update_self,Function.update_of_ne hi']
  · left
    simp [step,hp]

theorem extend_play (x : Plan) (s : Bool → Starts) (i : Color) (b : Board) (n : ℕ) :
    Extend (budget b) (b.cols true i) ((play stop x 2 s n b).cols true i) ∧
    (play stop x 2 s n b).cols false i = b.cols false i := by
  induction n generalizing b with
  | zero => exact ⟨.same,rfl⟩
  | succ n ih =>
    rw [unfold_play]
    split
    · exact ⟨.same,rfl⟩
    rename_i h
    have hs : b.stock ≠ [] := by simpa using h
    let m := chosen stop x s n b
    let d := step b 2 (turn n) m
    obtain ⟨he,ho⟩ := ih d
    have act : d.actor = !b.actor := rfl
    cases ha : b.actor with
    | false =>
      have hm : m = dump 0 := by simp [m,chosen,ha,stop,dump]
      have hc : d.cols = b.cols := by rw [show d = step b 2 (turn n) m from rfl,hm,discard_cols]
      have heq : d.stock.length = b.stock.length - 1 := by
        simp [d,hm,step,resolve,legal,dump,drawFrom,hs]
      have hb : budget d = budget b := by simp [budget,act,ha,heq]
      rw [hb,hc] at he
      rw [hc] at ho
      exact ⟨he,ho⟩
    | true =>
      have hle : d.stock.length ≤ b.stock.length := by
        simp only [d,step,drawFrom]
        cases (resolve b m).source <;> simp
      have hb : budget d + 1 ≤ budget b := by
        have := List.length_pos_iff.mpr hs
        simp [budget,act,ha]
        omega
      have eq : d.cols false = b.cols false := by
        have h := unchanged_other b (turn n) m
        rw [ha] at h
        exact h
      refine ⟨?_,ho.trans (congrFun eq _)⟩
      rcases column_change b (turn n) m i hs ha with h|⟨_,_,hp,h⟩
      · change d.cols true i = _ at h
        rw [h] at he
        exact he.mono (by omega)
      · change d.cols true i = _ at h
        rw [h] at he
        exact (Extend.grow hp he).mono hb

def lead (b : Board) : ℤ := points b true - points b false

/-- Final-round score difference from the mover's perspective. The incoming
carry cancels because all statements compare policies at the same board. -/
def result (s : Bool → Starts) (n : ℕ) (b : Board) (x y : Plan) : ℤ :=
  lead (play y x 2 s n b)

def card (b : Board) (m : Move) := b.hand true (resolve b m).slot

def allowance (b : Board) (m : Move) : ℤ :=
  if (resolve b m).place = true ∧ (resolve b m).source ≠ none then
    if rank (card b m) = 8 then 7 else 6
  else 0

theorem allowance_bounds (b : Board) (m : Move) :
    0 ≤ allowance b m ∧ allowance b m ≤ 7 := by
  unfold allowance
  split
  · split <;> decide
  · decide

theorem placement_opens (b : Board) (t : Ply) (m : Move)
    (hs : b.stock ≠ []) (ha : b.actor = true) (hc : ∀ i, locked (b.cols true i))
    (hp : (resolve b m).place = true) :
    opened (step b 2 t m) true = opened b true + 1 := by
  let c := card b m
  have h := (Bool.and_eq_true_iff.mp (resolve_legal b m hs)).1
  simp only [hp,ha,Bool.not_true,Bool.false_or] at h
  have empty : b.cols true (color c) = [] := hc _ _ h
  have he : 1 = ∑ j : Color, (if j = color c then 1 else 0 : ℕ) := by simp
  unfold opened
  rw [he, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro j _
  have eq : (step b 2 t m).cols true =
      Function.update (b.cols true) (color c) (c :: b.cols true (color c)) := by
    simp only [step,hp,ha,↓reduceIte,Function.update_self]
    rfl
  rw [eq]
  by_cases hj : j = color c
  · subst j; simp [empty]
  · simp [hj]

def cap (b : Board) (m : Move) : ℤ :=
  if (resolve b m).place then
    if (resolve b m).source = none then twoCap (rank (card b m)) else threeCap (rank (card b m))
  else 0

theorem cap_le (b : Board) (m : Move) : cap b m ≤ allowance b m := by
  by_cases h : (resolve b m).place = true
  · by_cases d : (resolve b m).source = none
    · simpa only [cap,h,d,allowance,↓reduceIte,not_true_eq_false,and_false] using
        (cap_bounds (card b m)).1
    · rw [cap,if_pos h,if_neg d,allowance,if_pos ⟨h,d⟩]
      exact (cap_bounds (card b m)).2.2
  · simp [cap,allowance,h]

theorem stock_cap (b : Board) (s : Bool → Starts) (x : Plan) (n : ℕ)
    (ha : b.actor = true) (hs : b.stock.length = 3) (hc : ∀ i, locked (b.cols true i)) :
    result s (n+1) b x stop ≤ lead b + cap b (x (view b s n)) := by
  let m := x (view b s n)
  let d := step b 2 (turn n) m
  let z := play stop x 2 s n d
  let key := color (card b m)
  have live : b.stock ≠ [] := by intro e; simp [e] at hs
  have hd : d.actor = false := by change (!b.actor) = false; rw [ha]; rfl
  have h2 : budget d ≤ 2 := by
    rw [budget,hd]
    simp only [d,step,drawFrom]
    cases (resolve b m).source <;> simp [hs]
  have h1 (hd' : (resolve b m).source = none) : budget d ≤ 1 := by
    rw [budget,hd]
    simp [d,step,drawFrom,hd',hs]
  have he : points z false = points b false := by
    apply Finset.sum_congr rfl
    intro i _
    have eq : d.cols false = b.cols false := by
      have h := unchanged_other b (turn n) m
      rw [ha] at h
      exact h
    exact congrArg score ((extend_play x s i d n).2.trans (congrFun eq _))
  have bound : points z true ≤ points b true + cap b m := by
    have eq : cap b m = ∑ i : Color, if i = key then cap b m else 0 := by simp
    unfold points
    rw [eq,← Finset.sum_add_distrib]
    apply Finset.sum_le_sum
    intro i _
    have e : Extend (budget d) (d.cols true i) (z.cols true i) := (extend_play x s i d n).1
    rcases column_change b (turn n) m i live ha with h|⟨hp,hi,hp',h⟩
    · change d.cols true i = _ at h
      rw [h] at e
      refine (two_bound (hc i) (e.mono h2)).trans (le_add_of_nonneg_right ?_)
      split
      · rename_i hi
        by_cases hp : (resolve b m).place = true
        · subst i
          have he : d.cols true key = card b m :: b.cols true key := by
            simp only [d,step,hp,ha,↓reduceIte,Function.update_self,key,card]
          rw [he] at h
          have := congrArg List.length h
          simp at this
        · simp [cap,hp]
      · exact le_rfl
    · change d.cols true i = card b m :: b.cols true i at h
      rw [h] at e
      rw [if_pos (show i = key from hi.symm)]
      have empty := hc i _ hp'
      rw [cap,if_pos hp,empty,show score [] = 0 from rfl,zero_add]
      rw [empty] at e
      split
      · rename_i none
        exact two_cap (e.mono (h1 none))
      · exact three_cap (e.mono h2)
  have step_eq : go stop x s n b = d := by
    unfold go chosen
    rw [if_pos ha]
  unfold result
  rw [unfold_play,if_neg (by simp [live]),step_eq]
  change points z true - points z false ≤ points b true - points b false + cap b m
  omega

theorem stock_upper (b : Board) (s : Bool → Starts) (x : Plan) (n : ℕ)
    (ha : b.actor = true) (hs : b.stock.length = 3) (hc : ∀ i, locked (b.cols true i)) :
    result s (n+1) b x stop ≤ lead b + allowance b (x (view b s n)) := by
  exact (stock_cap b s x n ha hs hc).trans (add_le_add_right (cap_le b _) _)

theorem optimal_first (b : Board) (s : Bool → Starts) (x : Plan) (n : ℕ)
    (ha : b.actor = true) (hs : b.stock.length = 3) (hc : ∀ i, locked (b.cols true i))
    (secure : lead b + 7 ≤ result s (n+1) b x stop) :
    let m := x (view b s n)
    legal b m = true ∧ m.source ≠ none ∧ m.place = true ∧ rank (b.hand true m.slot) = 8 ∧
      opened (step b 2 (turn n) m) true = opened b true + 1 := by
  let m := x (view b s n)
  have h := stock_upper b s x n ha hs hc
  have hi : 7 ≤ allowance b m := by unfold m; omega
  unfold allowance at hi
  split at hi
  · rename_i hp
    have hr : rank (card b m) = 8 := by split at hi <;> omega
    have hl : legal b m = true := by
      by_contra bad
      have he := hp.1
      simp [resolve,bad] at he
    have hq := placement_opens b (turn n) m (by intro e; simp [e] at hs) ha hc hp.1
    unfold card at hr
    rw [resolve_fixed _ _ hl] at hp hr
    exact ⟨hl,hp.2,hp.1,hr,hq⟩
  · omega

end LostCities.OpenChoice
