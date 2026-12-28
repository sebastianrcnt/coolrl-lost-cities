import LostCities.FourStock
import LostCities.Visit

/-! With two stock cards, the row player can earn nine more points
by allowing an extra turn. That same turn gives the rival eighteen
more points. Local maximin objectives therefore prescribe opposite draws. -/
noncomputable section
namespace LostCities.Denial
open LastTurn Counts Budget Sequence Finish
open OpenChoice (Extend)

def mine (i : Color) : List Card := if i = 0 then [9] else []
def theirs (i : Color) : List Card := if i = 1 then [21,12] else []

structure Window (b : Board) : Prop where
  actor : b.actor = false
  deck : b.stock.length = 2
  plenty : 4 ≤ supply b
  history : Consistent b 42
  row : b.cols false = mine
  col : b.cols true = theirs
  r9 : b.hand false 6 = 10
  r10 : b.hand false 7 = 11
  c9 : b.hand true 6 = 22
  c10 : b.hand true 7 = 23

structure Visible (b : Board) : Prop where
  actor : b.actor = false
  deck : b.stock.length = 2
  plenty : 4 ≤ supply b
  history : Consistent b 42
  row : b.cols false = mine
  col : b.cols true = theirs
  r9 : b.hand false 6 = 10
  r10 : b.hand false 7 = 11

def Window.visible {b : Board} (h : Window b) : Visible b :=
  ⟨h.actor,h.deck,h.plenty,h.history,h.row,h.col,h.r9,h.r10⟩

theorem initial_scores (b : Board) (h : Window b) :
    points b false = -12 ∧ points b true = -24 := by
  rw [points,points,h.row,h.col]
  simp only [Color,Fin.sum_univ_succ]
  decide

private theorem short_row {l : List Card} (e : Extend 1 [9] l) :
    score l ≤ -2 := (OpenChoice.two_cap e).trans (by decide)

private theorem long_row {l : List Card} (e : Extend 3 [9] l) :
    score l ≤ 7 := by
  cases e with
  | same => decide
  | @grow _ _ a _ ha e =>
    cases e with
    | same => have := OpenChoice.two_low 9 a; omega
    | @grow _ _ b _ hb e =>
      cases e with
      | same => exact OpenChoice.three_high 9 a b ha hb
      | @grow _ _ c _ hc _ =>
        have := OpenChoice.rank_le c
        simp only [playable,Bool.or_eq_true,beq_iff_eq,decide_eq_true_eq,
          show rank 9 = 8 from rfl] at ha hb hc
        omega

private theorem rival_pair {l : List Card} (e : Extend 2 [21,12] l) :
    score l ≤ 14 ∧ (Extend 1 [21,12] l → score l ≤ -4) := by
  have one {z : List Card} (hz : Extend 1 [21,12] z) : score z ≤ -4 := by
    cases hz with
    | same => decide
    | @grow _ _ a _ ha e =>
      cases e
      have := OpenChoice.rank_le a
      simp only [playable,Bool.or_eq_true,beq_iff_eq,decide_eq_true_eq,
        show rank 21 = 8 from rfl] at ha
      have pos : rank a ≠ 0 := by omega
      simp [score,pos,show rank 21 = 8 from rfl,show rank 12 = 0 from rfl]
      omega
  refine ⟨?_,one⟩
  cases e with
  | same => decide
  | @grow _ _ a _ ha e =>
    cases e with
    | same => have := one (.grow ha .same); omega
    | @grow _ _ c _ hc e =>
      cases e
      have := OpenChoice.rank_le c
      simp only [playable,Bool.or_eq_true,beq_iff_eq,decide_eq_true_eq,
        show rank 21 = 8 from rfl] at ha hc
      simp [score,show rank a = 9 by omega,show rank c = 10 by omega,
        show rank 21 = 8 from rfl,show rank 12 = 0 from rfl]

private theorem other_nonpos {l : List Card} (e : Extend 2 [] l) : score l ≤ 0 :=
  OpenChoice.two_bound (fun _ _ => rfl) e

theorem rival_upper (x y : Plan) (s : Bool → Starts) (n : ℕ) (b : Board)
    (hc : b.cols true = theirs) (ht : plays x y 2 s true n b ≤ 2) :
    points (play x y 2 s n b) true ≤
      if plays x y 2 s true n b ≤ 1 then -4 else 14 := by
  let v : ℤ := if plays x y 2 s true n b ≤ 1 then -4 else 14
  have term (i : Color) :
      score ((play x y 2 s n b).cols true i) ≤ if i = 1 then v else 0 := by
    have e := FourStock.extension x y s true n b i
    rw [hc,theirs] at e
    by_cases hi : i = 1
    · rw [if_pos hi] at e ⊢
      obtain ⟨le,one⟩ := rival_pair (e.mono ht)
      unfold v
      split
      · exact one (e.mono (by assumption))
      · exact le
    · rw [if_neg hi] at e ⊢
      exact other_nonpos (e.mono ht)
  have le := Finset.sum_le_sum (s := Finset.univ) (fun i _ => term i)
  simpa [points,v] using le

theorem row_short (x y : Plan) (s : Bool → Starts) (n : ℕ) (b : Board)
    (hc : b.cols false = mine) (ht : plays x y 2 s false n b ≤ 1) :
    points (play x y 2 s n b) false ≤ -2 := by
  have term (i : Color) :
      score ((play x y 2 s n b).cols false i) ≤ if i = 0 then -2 else 0 := by
    have e := FourStock.extension x y s false n b i
    rw [hc,mine] at e
    by_cases hi : i = 0
    · rw [if_pos hi] at e ⊢
      exact short_row (e.mono ht)
    · rw [if_neg hi] at e ⊢
      exact other_nonpos (e.mono (by omega))
  have le := Finset.sum_le_sum (s := Finset.univ) (fun i _ => term i)
  simpa [points] using le


private theorem fresh3 {l : List Card} (e : Extend 3 [] l) : score l ≤ 7 := by
  cases e with
  | same => decide
  | @grow _ _ c _ _ e =>
    have le := (OpenChoice.three_cap e).trans (OpenChoice.cap_bounds c).2.2
    split at le <;> omega

private theorem positive {l : List Card} (pos : 0 < score l) : 3 ≤ l.length := by
  match l with
  | [] => simp [score] at pos
  | [a] => have := single_nonpos a; omega
  | [a,d] => have := OpenChoice.two_low d a; omega
  | _::_::_::_ => simp

/-- Even if the opponent's two moves permit a third placement, the
8 can only be followed by 9 and 10. A fresh profitable expedition would
use all three placements and cannot be combined with either of them. -/
theorem row_long (x y : Plan) (s : Bool → Starts) (n : ℕ) (b : Board)
    (hc : b.cols false = mine) (ht : plays x y 2 s false n b ≤ 3) :
    points (play x y 2 s n b) false ≤ 7 := by
  let z := play x y 2 s n b
  have old : depth b false = 1 := by rw [depth,hc]; simp only [Color,Fin.sum_univ_succ]; decide
  have total : depth z false ≤ 4 := (growth x y 2 s false n b).trans (by omega)
  have term (i : Color) : score (z.cols false i) ≤ 7 ∧
      (0 < score (z.cols false i) → 3 ≤ (z.cols false i).length) := by
    have e := (FourStock.extension x y s false n b i).mono ht
    rw [hc,mine] at e
    constructor
    · split at e
      · exact long_row e
      · exact fresh3 e
    · exact positive
  change ∑ i, score (z.cols false i) ≤ 7
  by_cases pos : ∃ i, 0 < score (z.cols false i)
  · obtain ⟨i,hi⟩ := pos
    have neg (j : Color) (ne : j ≠ i) : score (z.cols false j) ≤ 0 := by
      by_contra! h
      have len : ∑ k ∈ ({j,i} : Finset Color), (z.cols false k).length ≤ depth z false :=
        Finset.sum_le_sum_of_subset (Finset.subset_univ _)
      rw [Finset.sum_pair ne] at len
      have := (term i).2 hi
      have := (term j).2 h
      omega
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i)]
    have hn : ∑ j ∈ Finset.univ.erase i, score (z.cols false j) ≤ 0 :=
      Finset.sum_nonpos (fun j hj => neg j (Finset.mem_erase.mp hj).1)
    have := (term i).1
    omega
  · push Not at pos
    exact le_trans (Finset.sum_nonpos (fun i _ => pos i)) (by decide)

def fast : Plan := line 42 [(7,11)]
def slow : Plan := line 42 [(6,10),(7,11)]
def close : Plan := line 43 [(7,23)]
def exploit : Plan := line 43 [(6,22),(7,23)]

theorem fast_visible (b : Board) (h : Visible b) (s : Bool → Starts) (y : Plan) :
    points (play fast y 2 s 358 b) false = -2 ∧
    points (play fast y 2 s 358 b) true ≤ -4 := by
  have f : Follows (if false then y else fast) 42 [(7,11)] := follows _ _ _ (fun _ _ => rfl)
  let z := Profit.addCard (b.cols false) 11
  have ready : Ready (b.hand false) (b.cols false) [(7,11)] z := by
    refine .cons h.r10 ?_ (by simp) (.nil _ _)
    rw [h.row]; decide
  have eq := finish_script false fast y s _ 358 b _ (by decide) h.actor h.history
    ready f (by rw [h.deck]; decide) (by have := h.plenty; simp; omega) (by decide)
  have count := replies false fast y s 358 b (by decide) h.history [(7,11)]
    (by rw [if_pos h.actor]; exact f)
  simp [h.actor,h.deck] at count
  have bound := rival_upper fast y s 358 b h.col (by omega)
  rw [if_pos count] at bound
  refine ⟨?_,bound⟩
  rw [points,eq]; unfold z; rw [h.row]; simp only [Color,Fin.sum_univ_succ]; decide

theorem fast_earns (b : Board) (h : Window b) (s : Bool → Starts) (y : Plan) :
    points (play fast y 2 s 358 b) false = -2 ∧
    points (play fast y 2 s 358 b) true ≤ -4 :=
  fast_visible b h.visible s y

theorem slow_visible (b : Board) (h : Visible b) (s : Bool → Starts) (y : Plan) :
    points (play slow y 2 s 358 b) false = 7 ∧
    points (play slow y 2 s 358 b) true ≤ 14 := by
  have f : Follows (if false then y else slow) 42 [(6,10),(7,11)] :=
    follows _ _ _ (fun _ _ => rfl)
  let z := Profit.addCard (Profit.addCard (b.cols false) 10) 11
  have ready : Ready (b.hand false) (b.cols false) [(6,10),(7,11)] z := by
    refine .cons h.r9 ?_ (by simp) (.cons h.r10 ?_ (by simp) (.nil _ _)) <;> rw [h.row] <;> decide
  have eq := finish_script false slow y s _ 358 b _ (by decide) h.actor h.history
    ready f (by rw [h.deck]; decide) (by have := h.plenty; simp; omega) (by decide)
  have count := replies false slow y s 358 b (by decide) h.history [(6,10),(7,11)]
    (by rw [if_pos h.actor]; exact f)
  simp [h.actor,h.deck] at count
  have bound := rival_upper slow y s 358 b h.col count
  refine ⟨?_,by split at bound <;> omega⟩
  rw [points,eq]; unfold z; rw [h.row]; simp only [Color,Fin.sum_univ_succ]; decide

theorem slow_earns (b : Board) (h : Window b) (s : Bool → Starts) (y : Plan) :
    points (play slow y 2 s 358 b) false = 7 ∧
    points (play slow y 2 s 358 b) true ≤ 14 :=
  slow_visible b h.visible s y


/-- The rival only checks the publicly known stock length on ply 43.
With one left it takes 10 and ends play. With two it plays 9 then 10. -/
def respond : Plan := fun i =>
  if i.ply.val = 43 ∧ (proxy i).stock.length = 1 then close i else exploit i

def after (b : Board) (s : Bool → Starts) (x : Plan) :=
  step b 2 (turn 357) (x (view b s 357))

abbrev delay (b : Board) (s : Bool → Starts) (x : Plan) :=
  (after b s x).stock.length = 2

theorem delay_visible (b : Board) (h : Visible b) (s : Bool → Starts) (x : Plan) :
    delay b s x ↔ (resolve b (x (view b s 357))).source ≠ none := by
  unfold delay after
  cases e : (resolve b (x (view b s 357))).source <;> simp [step,drawFrom,e,h.deck]

theorem delay_iff (b : Board) (h : Window b) (s : Bool → Starts) (x : Plan) :
    delay b s x ↔ (resolve b (x (view b s 357))).source ≠ none :=
  delay_visible b h.visible s x

private theorem first (b : Board) (h : Visible b) (s : Bool → Starts) (x y : Plan) :
    play x y 2 s 358 b = play x y 2 s 357 (after b s x) := by
  have live : b.stock ≠ [] := by have := h.deck; intro e; simp [e] at this
  rw [unfold_play,if_neg (by simp [live])]
  simp [go,chosen,h.actor,after]

private theorem later (x : Plan) (s : Bool → Starts) (b : Board) (n : ℕ) (hn : n ≤ 356) :
    play x respond 2 s n b = play x exploit 2 s n b := by
  induction n generalizing b with
  | zero => rfl
  | succ n ih =>
    have time : (turn n).val ≠ 43 := by simp only [turn]; omega
    have sameMove : go x respond s n b = go x exploit s n b := by
      unfold go chosen
      split <;> simp [respond,view,time]
    rw [unfold_play,unfold_play,sameMove,ih _ (by omega)]

private theorem branch (x : Plan) (s : Bool → Starts) (d : Board)
    (hc : Consistent d 43) (ha : d.actor = true)
    (hd : d.stock.length = 1 ∨ d.stock.length = 2) :
    play x respond 2 s 357 d =
      if d.stock.length = 2 then play x exploit 2 s 357 d else play x close 2 s 357 d := by
  have live : d.stock ≠ [] := by intro e; simp [e] at hd
  have stock := (same d s 356 hc).2.2.2.2
  have time : (view d s 356).ply.val = 43 := rfl
  rcases hd with one|two
  · have he : go x respond s 356 d = go x close s 356 d := by
      simp only [go,chosen,ha,↓reduceIte,respond,time,stock,one,and_self]
    have empty : (go x close s 356 d).stock = [] := by
      apply stock_empty d one.le
      simp only [chosen,ha,↓reduceIte]
      simp [close,line,time,put,draw]
    rw [if_neg (by omega),unfold_play,unfold_play x close,he,empty_play _ empty,empty_play _ empty]
  · have he : go x respond s 356 d = go x exploit s 356 d := by
      simp [go,chosen,ha,respond,stock,two]
    rw [if_pos two,unfold_play,unfold_play x exploit,he,later _ _ _ 356 le_rfl]

private theorem one_reply (x : Plan) (s : Bool → Starts) (d : Board)
    (hc : Consistent d 43) (ha : d.actor = true)
    (hd : d.stock.length = 1) (ht : 3 ≤ supply d)
    (cols : d.cols true = theirs) (ten : d.hand true 7 = 23) :
    points (play x close 2 s 357 d) true = -4 ∧ plays x close 2 s false 357 d = 0 := by
  let z := Profit.addCard (d.cols true) 23
  have ready : Ready (d.hand true) (d.cols true) [(7,23)] z := by
    refine .cons ten ?_ (by simp) (.nil _ _)
    rw [cols]; decide
  have eq := finish_script true x close s _ 357 d _ (by decide) ha hc ready
    (follows _ _ _ (fun _ _ => rfl)) (by rw [hd]; decide) (by simp; omega) (by decide)
  have race : Racing false x close := by
    intro i hi
    have ht : i.seat = true := by cases e : i.seat <;> simp_all
    simp only [if_pos ht,close,line]
    split
    · simp [put,draw]
    · rfl
  have cap := race_clock x close 2 s false 357 d race (by intro e; simp [e] at hd)
  rw [hd,if_neg (by simp [ha])] at cap
  refine ⟨?_,by omega⟩
  rw [points,eq]; unfold z; rw [cols]; simp only [Color,Fin.sum_univ_succ]; decide

private theorem two_replies (x : Plan) (s : Bool → Starts) (d : Board)
    (hc : Consistent d 43) (ha : d.actor = true)
    (hd : d.stock.length = 2) (ht : 3 ≤ supply d)
    (cols : d.cols true = theirs) (nine : d.hand true 6 = 22) (ten : d.hand true 7 = 23) :
    points (play x exploit 2 s 357 d) true = 14 := by
  let z := Profit.addCard (Profit.addCard (d.cols true) 22) 23
  have ready : Ready (d.hand true) (d.cols true) [(6,22),(7,23)] z := by
    refine .cons nine ?_ (by simp) (.cons ten ?_ (by simp) (.nil _ _)) <;> rw [cols] <;> decide
  have eq := finish_script true x exploit s _ 357 d _ (by decide) ha hc ready
    (follows _ _ _ (fun _ _ => rfl)) (by rw [hd]; decide) (by simp; omega) (by decide)
  rw [points,eq]; unfold z; rw [cols]; simp only [Color,Fin.sum_univ_succ]; decide


/-- One observation-based reply certifies both upper bounds and the
tradeoff for every row plan. -/
theorem response (b : Board) (h : Window b) (s : Bool → Starts) (x : Plan) :
    let z := play x respond 2 s 358 b
    if delay b s x then points z false ≤ 7 ∧ points z true = 14
    else points z false ≤ -2 ∧ points z true = -4 := by
  let d := after b s x
  have hc : Consistent d 43 := Finish.next _ (turn 357) _ h.history
  have ha : d.actor = true := by simp [d,after,step,h.actor]
  have hd : d.stock.length = 1 ∨ d.stock.length = 2 := by
    simp only [d,after,step]
    split
    · exact .inr h.deck
    · rename_i bad
      cases e : (resolve b (x (view b s 357))).source with
      | none => simp [drawFrom,e,h.deck]
      | some j => simp [e] at bad
  have hs : 3 ≤ supply d := by
    have le : supply b ≤ supply d + 1 := (resources b (turn 357) (x (view b s 357))).2
    have := h.plenty
    omega
  have hand : d.hand true = b.hand true := by simp [d,after,step,h.actor]
  have cols : d.cols true = theirs := by
    have eq : d.cols (!b.actor) = b.cols (!b.actor) := unchanged_other _ _ _
    rw [h.actor] at eq
    exact eq.trans h.col
  have nine : d.hand true 6 = 22 := by rw [hand,h.c9]
  have ten : d.hand true 7 = 23 := by rw [hand,h.c10]
  dsimp only
  rw [first b h.visible,branch x s d hc ha hd]
  change (if d.stock.length = 2 then _ else _)
  rcases hd with one|two
  · rw [if_neg (by omega)]
    simp only [if_neg (show d.stock.length ≠ 2 by omega)]
    obtain ⟨score,count⟩ := one_reply x s d hc ha one hs cols ten
    refine ⟨?_,score⟩
    rw [← first b h.visible s x close]
    apply row_short _ _ _ _ _ h.row
    have live : b.stock ≠ [] := by have := h.deck; intro e; simp [e] at this
    rw [plays,if_neg (by simp [live])]
    change (if b.actor = false then 1 else 0) +
      plays x close 2 s false 357 (go x close s 357 b) ≤ 1
    have eq : go x close s 357 b = d := by simp [go,chosen,h.actor,d,after]
    rw [eq,count,if_pos h.actor]
  · rw [if_pos two]
    simp only [if_pos two]
    refine ⟨?_,two_replies x s d hc ha two hs cols nine ten⟩
    rw [← first b h.visible s x exploit]
    apply row_long _ _ _ _ _ h.row
    have count := replies true x exploit s 358 b (by decide) h.history [(6,22),(7,23)]
      (by rw [h.actor]; exact follows _ _ _ (fun _ _ => rfl))
    simpa [h.actor,h.deck] using count

def own (b : Board) (s : Bool → Starts) (x y : Plan) : ℤ :=
  points (play x y 2 s 358 b) false

def diff (b : Board) (s : Bool → Starts) (x y : Plan) : ℤ :=
  own b s x y - points (play x y 2 s 358 b) true

theorem limits (b : Board) (h : Window b) (s : Bool → Starts) (x : Plan) :
    own b s x respond ≤ 7 ∧ diff b s x respond ≤ 2 ∧
    own b s x respond + diff b s x respond ≤ 0 := by
  have eq := response b h s x
  unfold diff own
  dsimp only at eq
  split at eq <;> omega

theorem distinct (b : Board) (h : Window b) (s : Bool → Starts) :
    IsGreatest {v : ℤ | ∃ x, ∀ y, v ≤ own b s x y} 7 ∧
    IsGreatest {v : ℤ | ∃ x, ∀ y, v ≤ diff b s x y} 2 ∧
    (∀ x, (∀ y, 7 ≤ own b s x y) → delay b s x ∧ diff b s x respond = -7) ∧
    (∀ x, (∀ y, 2 ≤ diff b s x y) → ¬delay b s x ∧ own b s x respond = -2) := by
  refine ⟨⟨⟨slow,fun y => (slow_earns b h s y).1.ge⟩,?_⟩,⟨⟨fast,?_⟩,?_⟩,?_,?_⟩
  · rintro v ⟨x,hx⟩
    exact (hx respond).trans (limits b h s x).1
  · intro y
    unfold diff own
    have := fast_earns b h s y
    omega
  · rintro v ⟨x,hx⟩
    exact (hx respond).trans (limits b h s x).2.1
  · intro x hx
    have le := hx respond
    have eq := response b h s x
    dsimp only at eq
    unfold diff own at *
    split at eq
    · exact ⟨by assumption,by omega⟩
    · omega
  · intro x hx
    have le := hx respond
    have eq := response b h s x
    dsimp only at eq
    unfold diff own at *
    split at eq
    · omega
    · exact ⟨by assumption,by omega⟩


/-- A certificate for the exact first card. Card 10 is rank 9 in color
0, card 11 is its ten. Physical IDs follow the game's zero-based encoding. -/
def Chooses (b : Board) (s : Bool → Starts) (x : Plan) (a : Card) (pile : Bool) : Prop :=
  let m := x (view b s 357)
  legal b m = true ∧ m.place = true ∧ b.hand false m.slot = a ∧ m.source.isSome = pile

private theorem after_props (b : Board) (h : Visible b) (s : Bool → Starts) (x : Plan) :
    let d := after b s x
    d.stock.length = 1 ∨ d.stock.length = 2 := by
  simp only [after,step]
  split
  · exact .inr h.deck
  · rename_i bad
    cases e : (resolve b (x (view b s 357))).source with
    | none => simp [drawFrom,e,h.deck]
    | some j => simp [e] at bad

private theorem one_more {a : Card} {z : List Card} (ok : playable [9] a = true)
    (e : Extend 1 [a,9] z) (le : 7 ≤ score z) : rank a = 9 := by
  cases e with
  | same => have := OpenChoice.two_low 9 a; omega
  | @grow _ _ c _ hc _ =>
    have := OpenChoice.rank_le c
    simp only [playable,Bool.or_eq_true,beq_iff_eq,decide_eq_true_eq,
      show rank 9 = 8 from rfl] at ok hc
    omega

private theorem none_more {a : Card} {z : List Card} (ok : playable [9] a = true)
    (e : Extend 0 [a,9] z) (le : -2 ≤ score z) : rank a = 10 := by
  cases e
  simp only [playable,Bool.or_eq_true,beq_iff_eq,decide_eq_true_eq,
    show rank 9 = 8 from rfl] at ok
  have := OpenChoice.rank_le a
  simp [score,show rank a ≠ 0 by omega,show rank 9 = 8 from rfl] at le
  omega

private theorem close_races (x : Plan) : Racing false x close := by
  intro i hi
  have ht : i.seat = true := by cases e : i.seat <;> simp_all
  simp only [if_pos ht,close,line]
  split
  · simp [put,draw]
  · rfl

theorem racing_limit (b : Board) (h : Visible b) (s : Bool → Starts) (x y : Plan) (race : Racing false x y) :
    own b s x y ≤ 7 ∧ (7 ≤ own b s x y → Chooses b s x 10 true) ∧
      (¬delay b s x → -2 ≤ own b s x y → Chooses b s x 11 false) := by
  let d := after b s x
  let m := x (view b s 357)
  let z := play x y 2 s 358 b
  have live : b.stock ≠ [] := by have := h.deck; intro e; simp [e] at this
  have t := race_clock x y 2 s false 358 b race live
  rw [if_pos h.actor,h.deck] at t
  have total : plays x y 2 s false 358 b ≤ 2 := by omega
  have hd : d.stock.length = 1 ∨ d.stock.length = 2 := after_props b h s x
  have act : d.actor = true := by simp [d,after,step,h.actor]
  have count := race_clock x y 2 s false 357 d race (by intro e; simp [e] at hd)
  rw [if_neg (by simp [act])] at count
  have stock : ¬delay b s x → d.stock.length = 1 := by
    intro neg; exact hd.resolve_right neg
  have ext := FourStock.extension x y s false 357 d 0
  change Extend _ _ ((play x y 2 s 357 (after b s x)).cols false 0) at ext
  rw [← first b h s x y] at ext
  change Extend _ _ (z.cols false 0) at ext
  have main : own b s x y ≤ score (z.cols false 0) := by
    have term (i : Color) : score (z.cols false i) ≤
        if i = 0 then score (z.cols false 0) else 0 := by
      by_cases eq : i = 0
      · simp [eq]
      · rw [if_neg eq]
        have e := FourStock.extension x y s false 358 b i
        rw [h.row,mine,if_neg eq] at e
        exact other_nonpos (e.mono total)
    have le := Finset.sum_le_sum (s := Finset.univ) fun i _ => term i
    simpa [own,points,z] using le
  refine ⟨row_long x y s 358 b h.row (by omega),?_⟩
  by_cases changed : d.cols false 0 = [9]
  · rw [changed] at ext
    have low := short_row (ext.mono (by omega))
    refine ⟨fun high => by omega,fun neg high => ?_⟩
    have eq : z.cols false 0 = [9] := by
      have e := ext.mono (show plays x y 2 s false 357 d ≤ 0 by have := stock neg; omega)
      exact (show ∀ l u : List Card, Extend 0 l u → u = l from
        fun _ _ e => by cases e; rfl) _ _ e
    rw [eq,show score [9] = -12 by decide] at main
    omega
  have placed : (resolve b m).place = true ∧ color (b.hand false (resolve b m).slot) = 0 := by
    change (step b _ _ m).cols false 0 ≠ [9] at changed
    simp only [step,h.actor,h.row] at changed
    split at changed
    · rename_i hp
      refine ⟨hp,?_⟩
      by_contra bad
      simp [Function.update_of_ne (Ne.symm bad),mine] at changed
    · exact (changed (by rw [h.row]; rfl)).elim
  have legalMove : legal b m = true := by
    by_contra bad
    simp [resolve,bad] at placed
  have resolved := resolve_fixed b m legalMove
  rw [resolved] at placed
  obtain ⟨hp,col⟩ := placed
  let a := b.hand false m.slot
  have ok : playable [9] a = true := by
    have := (Bool.and_eq_true_iff.mp legalMove).1
    simpa [h.actor,hp,col,h.row,mine,a] using this
  have put : d.cols false 0 = [a,9] := by
    change (step b _ _ m).cols false 0 = _
    simp [step,resolved,h.actor,hp,col,h.row,mine,a]
  rw [put] at ext
  have source : delay b s x ↔ m.source ≠ none := by
    have eq := delay_visible b h s x
    change delay b s x ↔ (resolve b m).source ≠ none at eq
    rwa [resolved] at eq
  have id9 : ∀ r : Card, color r = 0 → rank r = 9 → r = 10 := by decide
  have id10 : ∀ r : Card, color r = 0 → rank r = 10 → r = 11 := by decide
  constructor
  · intro top
    have delay' : delay b s x := by
      by_contra no
      have e := ext.mono (show plays x y 2 s false 357 d ≤ 0 by have := stock no; omega)
      have := none_more ok e (by omega)
      have eq : z.cols false 0 = [a,9] :=
        (show ∀ l u : List Card, Extend 0 l u → u = l from fun _ _ e => by cases e; rfl) _ _ e
      rw [eq] at main
      have := OpenChoice.two_low 9 a
      omega
    have ra := one_more ok (ext.mono (by omega)) (by omega)
    exact ⟨legalMove,hp,id9 a col ra,Option.isSome_iff_ne_none.mpr (source.mp delay')⟩
  · intro neg top
    have ra := none_more ok (ext.mono (by have := stock neg; omega)) (by omega)
    have src : m.source = none := by by_contra bad; exact neg (source.mpr bad)
    exact ⟨legalMove,hp,id10 a col ra,by change m.source.isSome = false; rw [src]; rfl⟩


theorem close_limit (b : Board) (h : Window b) (s : Bool → Starts) (x : Plan) :
    own b s x close ≤ 7 ∧ (7 ≤ own b s x close → Chooses b s x 10 true) ∧
      (¬delay b s x → -2 ≤ own b s x close → Chooses b s x 11 false) :=
  racing_limit b h.visible s x close (close_races x)

theorem take_ten (b : Board) (h : Window b) (s : Bool → Starts) (x : Plan)
    (optimal : 2 ≤ diff b s x respond) : Chooses b s x 11 false := by
  have eq := response b h s x
  dsimp only at eq
  unfold diff own at optimal
  split at eq
  · omega
  rename_i neg
  apply (close_limit b h s x).2.2 neg
  let d := after b s x
  have hc : Consistent d 43 := Finish.next _ (turn 357) _ h.history
  have ha : d.actor = true := by simp [d,after,step,h.actor]
  have samePlay : play x respond 2 s 358 b = play x close 2 s 358 b := by
    rw [first b h.visible,first b h.visible s x close,branch x s d hc ha (after_props b h.visible s x)]
    exact if_neg neg
  unfold own
  rw [← samePlay]
  omega

theorem forced (b : Board) (h : Window b) (s : Bool → Starts) :
    (∀ x, (∀ y, 7 ≤ own b s x y) → Chooses b s x 10 true) ∧
    (∀ x, (∀ y, 2 ≤ diff b s x y) → Chooses b s x 11 false) :=
  ⟨fun x win => (close_limit b h s x).2.1 (win close),
    fun x win => take_ten b h s x (win respond)⟩

end LostCities.Denial
