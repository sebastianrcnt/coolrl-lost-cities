import LostCities.LastTurn

namespace LostCities.LastTurn

/-- Both seats always discard. In round three, after two stock draws,
alternate drawing from the other color's pile. -/
def cyclePlan : Plan := fun i =>
  if i.round = 2 ∧ 2 ≤ i.ply.val then
    ⟨0,false,some (if color (i.hand 0) = 0 then 1 else 0)⟩
  else dump 0

def fixed : Chance := fun _ => (Equiv.refl _,false)

def init : MatchState := ⟨0,fun _ _ => none, fun _ _ _ => none⟩
def preceding := nextRound cyclePlan cyclePlan fixed
  (nextRound cyclePlan cyclePlan fixed init 0) 1

theorem scoreless (r : Round) (hr : r ≠ 2) (s : Bool → Starts) (n : Nat) (b : Board) :
    (play cyclePlan cyclePlan r s n b).cols = b.cols := by
  induction n generalizing b with
  | zero => rfl
  | succ n ih =>
    rw [play]
    split
    · rfl
    · dsimp only
      rw [ih]
      simp only [ite_self,cyclePlan, hr,false_and, ↓reduceIte]
      exact discard_cols _ _ _ _

theorem unchanged (r : Round) (hr : r ≠ 2) (s : MatchState) :
    (nextRound cyclePlan cyclePlan fixed s r).margin = s.margin := by
  simp [nextRound, points, scoreless r hr,deal, score]

theorem tied : preceding.margin = 0 := by
  unfold preceding
  rw [unchanged 1 (by decide), unchanged 0 (by decide)]
  rfl

def start := deal (fixed 2).1 false preceding.past
def hands (p : Bool) : Starts := Function.update (preceding.starts p) 2 (some (start.hand p))

theorem actual_start :
    nextRound cyclePlan cyclePlan fixed preceding 2 =
      let b := play cyclePlan cyclePlan 2 hands 400 start
      (⟨0 + points b false - points b true,hands,b.past⟩ : MatchState) := by
  simp only [nextRound, tied, ↓reduceIte]
  rfl

/-- Prefix of the actual play recursion. n counts plies *including* the
upcoming decision. Every request on this witness path is legal as written. -/
inductive Prefix : Nat → Board → Prop
  | first : Prefix 400 start
  | more {n : Nat} {b : Board} (h : Prefix (n+1) b) (hs : b.stock ≠ [])
      (hl : legal b (chosen cyclePlan cyclePlan hands n b) = true) :
      Prefix n (go cyclePlan cyclePlan hands n b)

theorem prefix_play {n : Nat} {b : Board} (h : Prefix n b) :
    play cyclePlan cyclePlan 2 hands 400 start = play cyclePlan cyclePlan 2 hands n b := by
  induction h with
  | first => rfl
  | more _ hs _ ih =>
    rw [ih,unfold_play,if_neg (by simp [hs])]

def other (k : Color) : Color := if k = 0 then 1 else 0

/-- The two configurations alternate. Either both piles have one available
card, or one has two and the other player's next two pickups use that pile. -/
inductive Loop (b : Board) : Prop
  | double (k l : Color) (a d : Card) (tail : List Card)
      (hk : other l = k) (hl : other k = l) (hne : l ≠ k)
      (ha : color (b.hand b.actor 0) = l) (hb : color (b.hand (!b.actor) 0) = l)
      (hp : b.pile k = a :: d :: tail) (hc : color a = k) (hd : color d = k)
  | single (k l : Color) (a d : Card) (t u : List Card)
      (hk : other l = k) (hl : other k = l) (hne : l ≠ k)
      (ha : color (b.hand b.actor 0) = l) (hb : color (b.hand (!b.actor) 0) = k)
      (hp : b.pile k = a :: t) (hq : b.pile l = d :: u) (hc : color a = k) (hd : color d = l)

def pickup (k : Color) : Move := ⟨0,false,some k⟩

theorem cycle_action {n : Nat} (hn : n ≤ 397) (b : Board) :
    chosen cyclePlan cyclePlan hands n b = pickup (other (color (b.hand b.actor 0))) := by
  have ht : 2 ≤ (turn n).val := by
    rw [show (turn n).val = 399 - n from Nat.mod_eq_of_lt (by omega)]
    omega
  simp [chosen,cyclePlan,view,ht,pickup,other]

theorem loop_move (b : Board) (t : Ply) (k l : Color) (a : Card) (tail : List Card)
    (hne : l ≠ k) (ha : color (b.hand b.actor 0) = l) (hp : b.pile k = a :: tail) :
    legal b (pickup k) = true ∧
    let c := step b 2 t (pickup k)
    c.actor = !b.actor ∧ c.hand c.actor 0 = b.hand (!b.actor) 0 ∧
    c.hand (!c.actor) 0 = a ∧ c.pile k = tail ∧ c.pile l = b.hand b.actor 0 :: b.pile l ∧
    c.stock = b.stock := by
  have h : legal b (pickup k) = true := by simp [legal,pickup,ha,hp,hne.symm]
  refine ⟨h,?_⟩
  simp only [step,resolve_fixed b _ h]
  cases he : b.actor <;> rw [he] at ha <;> simp [drawFrom, pickup, hp, hne, ha]

theorem loop_next {n : Nat} {b : Board} (hn : n ≤ 397) (h : Loop b) :
    legal b (chosen cyclePlan cyclePlan hands n b) = true ∧
    Loop (go cyclePlan cyclePlan hands n b) ∧
    (go cyclePlan cyclePlan hands n b).stock = b.stock := by
  unfold go
  rw [cycle_action hn]
  cases h with
  | double k l a d t hk hl hne ha hb hp hc hd =>
    rw [ha,hk]
    obtain ⟨ok,_,h1,h2,h3,h4,h5⟩ := loop_move b (turn n) k l a (d::t) hne ha hp
    exact ⟨ok,.single k l d _ t _ hk hl hne ((congrArg color h1).trans hb) (by rw [h2,hc]) h3 h4 hd ha,h5⟩
  | single k l a d t u hk hl hne ha hb hp hq hc hd =>
    rw [ha,hk]
    obtain ⟨ok,_,h1,h2,_,h4,h5⟩ := loop_move b (turn n) k l a t hne ha hp
    rw [hq] at h4
    exact ⟨ok,.double l k _ d u hl hk hne.symm ((congrArg color h1).trans hb) (by rw [h2,hc]) h4 ha hd,h5⟩

def one := go cyclePlan cyclePlan hands 399 start
def two := go cyclePlan cyclePlan hands 398 one

theorem start_hand (p : Bool) (i : Fin 8) :
    start.hand p i = ⟨i.val + (if p then 8 else 0), by split <;> omega⟩ := by
  change initialHand (Equiv.refl Card) p i = _
  unfold initialHand
  simp only [Equiv.refl_apply,List.mergeSort_eq_self (α := Card) (· ≤ ·)
    ((List.pairwise_ofFn (f := fun j : Fin 8 => (⟨j.val + (if p then 8 else 0), by split <;> omega⟩ : Card))).mpr
      (by intro a b h; change a.val + _ ≤ b.val + _; omega)), List.getElem_ofFn]

theorem first_two : Prefix 398 two ∧ Loop two ∧ two.stock.length = 42 := by
  refine ⟨.more (.more .first ?_ ?_) ?_ ?_, .double 0 1 8 0 [] ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_, ?_⟩ <;>
    try decide +kernel
  have hc : color (start.hand false 0) = 0 := by rw [start_hand];rfl
  have hd : color (start.hand true 0) = 0 := by rw [start_hand];rfl
  have h0 : one.pile 0 = [start.hand false 0] := by
    change Function.update start.pile (color (start.hand false 0)) [start.hand false 0] 0 = _
    rw [hc,Function.update_self]
  change Function.update one.pile (color (start.hand true 0)) (start.hand true 0 :: one.pile (color (start.hand true 0))) 0 = _
  rw [hd, Function.update_self,h0,start_hand,start_hand]
  rfl

theorem path (n : Nat) (hn : n ≤ 398) :
    ∃ b, Prefix n b ∧ Loop b ∧ b.stock.length = 42 := by
  induction hn using Nat.decreasingInduction with
  | self => exact ⟨two,first_two⟩
  | of_succ n hn ih =>
    obtain ⟨b,hp,hl,hs⟩ := ih
    obtain ⟨ok,hm,he⟩ := loop_next (n := n) (by omega) hl
    exact ⟨_,.more hp (by intro h; simp [h] at hs) ok,hm,by rw [he,hs]⟩

theorem quiet_step (b : Board) (m : Move) (t : Ply) (hl : legal b m = true)
    (hm : m.place = false) (q : Bool) (h : Quiet (b.past q) t.val) :
    Quiet ((step b 2 t m).past q) (t.val+1) := by
  intro i hi e he
  simp only [step,Function.update_self,resolve_fixed b m hl] at he
  by_cases eq : i = t
  · subst i
    rw [Function.update_self, Option.some.injEq] at he
    subst e
    exact hm
  · rw [Function.update_of_ne eq] at he
    exact h i (by have := Fin.val_ne_of_ne eq; omega) e he

theorem inv {n : Nat} {b : Board} (h : Prefix n b) :
    n ≤ 400 ∧ b.actor = decide (n % 2 = 1) ∧
    Quiet (b.past true) (400-n) ∧ b.hand true 1 = 9 ∧ b.hand true 7 = 15 := by
  induction h with
  | first =>
    exact ⟨le_rfl,rfl,by intro i hi; omega,by rw [start_hand];rfl,by rw [start_hand];rfl⟩
  | @more n b _ _ hl ih =>
    obtain ⟨hn,ha,hq,h1,h7⟩ := ih
    let m := chosen cyclePlan cyclePlan hands n b
    have hm : m.slot = 0 ∧ m.place = false := by
      simp only [m, chosen, ite_self,cyclePlan]
      split <;> exact ⟨rfl,rfl⟩
    have ht : (turn n).val = 399 - n := Nat.mod_eq_of_lt (by omega)
    refine ⟨by omega,?_,?_,?_⟩
    · change (!b.actor) = _
      rw [ha]
      apply Bool.eq_iff_iff.mpr
      simp only [Bool.not_eq_true', decide_eq_true_eq, decide_eq_false_iff_not]
      omega
    · rw [show 400 - n = (turn n).val + 1 by omega]
      exact quiet_step b m _ hl hm.2 _ (by rw [ht,show 399 - n = 400 - (n+1) by omega];exact hq)
    · change (step b 2 (turn n) m).hand true 1 = 9 ∧ (step b 2 (turn n) m).hand true 7 = 15
      simp only [step,resolve_fixed b m hl,hm.1]
      cases b.actor <;> simp [h1,h7]

end LostCities.LastTurn
