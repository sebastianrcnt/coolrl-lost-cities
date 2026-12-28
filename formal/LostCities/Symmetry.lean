import LostCities.Game

/-! Seat reversal preserves the law of chance and reverses the realized margin. -/
namespace LostCities

private def flipEvent (e : Event) : Event := { e with actor := !e.actor }

private def flipHistory (h : History) : History :=
  fun r t => (h r t).map flipEvent

private theorem flip_twice (h : History) : flipHistory (flipHistory h) = h := by
  funext r t
  simp only [flipHistory]
  cases h r t <;> simp [flipEvent]

private def flipView (i : Info) : Info :=
  { i with seat := !i.seat, past := flipHistory i.past }

private theorem flipView_twice (i : Info) : flipView (flipView i) = i := by
  simp [flipView,flip_twice]

/-- Relabel the player's seat and the actor of every past public move. -/
def swapPlan : Plan ≃ Plan where
  toFun x i := x (flipView i)
  invFun x i := x (flipView i)
  left_inv x := by funext i; simp [flipView_twice]
  right_inv x := by funext i; simp [flipView_twice]

@[simp] theorem swapPlan_swapPlan (x : Plan) : swapPlan (swapPlan x) = x :=
  swapPlan.left_inv x

def flipBoard (b : Board) : Board where
  hand p := b.hand (!p)
  stock := b.stock
  pile := b.pile
  cols p := b.cols (!p)
  actor := !b.actor
  past p := flipHistory (b.past (!p))

private theorem flip_resolve (b : Board) (m : Move) :
    resolve (flipBoard b) m = resolve b m := by
  simp [resolve,legal,flipBoard]

private theorem flip_draw (b : Board) (m : Move) :
    drawFrom (flipBoard b) m = drawFrom b m := rfl

private theorem flip_update {α : Type} (f : Bool → α) (p : Bool) (x : α) :
    Function.update (fun i => f (!i)) (!p) x = fun i => Function.update f p x (!i) := by
  funext i
  cases p <;> cases i <;> rfl

private theorem flip_record (p a : Bool) (c : Card) (m : Move) (d : Card)
    (h : History) (r : Round) (t : Ply) :
    Function.update (flipHistory h) r
      (Function.update (flipHistory h r) t (some (visible p (!a) c m d))) =
    flipHistory (Function.update h r
      (Function.update (h r) t (some (visible (!p) a c m d)))) := by
  funext r' t'
  by_cases hr : r' = r
  · subst r'
    by_cases ht : t' = t
    · subst t'
      cases p <;> cases a <;> simp [flipHistory,visible,flipEvent]
    · simp [flipHistory,ht]
  · simp [flipHistory,hr]

private theorem flip_step (b : Board) (r : Round) (t : Ply) (m : Move) :
    step (flipBoard b) r t m = flipBoard (step b r t m) := by
  simp only [step,flip_resolve,flip_draw]
  simp only [flipBoard,Bool.not_not,flip_update,flip_record]
  cases (resolve b m).place <;> rfl

private theorem flip_move (x y : Plan) (b : Board) (r : Round) (t : Ply)
    (starts : Bool → Starts) :
    (if (flipBoard b).actor then swapPlan x else swapPlan y)
      ⟨(flipBoard b).actor,r,t,(flipBoard b).hand (flipBoard b).actor,
       starts (!(flipBoard b).actor),(flipBoard b).past (flipBoard b).actor⟩ =
    (if b.actor then y else x) ⟨b.actor,r,t,b.hand b.actor,starts b.actor,b.past b.actor⟩ := by
  cases h : b.actor <;> simp [flipBoard,h,swapPlan,flipView,flip_twice]

theorem flip_play (x y : Plan) (r : Round) (starts : Bool → Starts)
    (n : Nat) (b : Board) :
    play (swapPlan y) (swapPlan x) r (fun i => starts (!i)) n (flipBoard b) =
    flipBoard (play x y r starts n b) := by
  induction n generalizing b with
  | zero => rfl
  | succ n ih =>
    simp only [play, show (flipBoard b).stock = b.stock from rfl, flip_move, flip_step, ih]
    split <;> rfl

private def flipSlot (i : Card) : Card :=
  if h : i.val < 8 then ⟨i.val + 8, by omega⟩
  else if i.val < 16 then ⟨i.val - 8, by omega⟩ else i

private theorem slot_twice (i : Card) : flipSlot (flipSlot i) = i := by
  exact (by decide : ∀ j : Card, flipSlot (flipSlot j) = j) i

private def reverseDeal (d : Deal) : Deal :=
  (show Deal from ⟨flipSlot, flipSlot, slot_twice, slot_twice⟩).trans d

private def position (q : Bool) (k : Fin 8) : Card :=
  ⟨k.val + (if q then 8 else 0), by split <;> omega⟩

private theorem flip_hand (d : Deal) (p : Bool) :
    initialHand (reverseDeal d) p = initialHand d (!p) := by
  have he : (fun i : Fin 8 => reverseDeal d
      ⟨i.val + (if p then 8 else 0), by split <;> omega⟩) =
      (fun i : Fin 8 => d ⟨i.val + (if !p then 8 else 0), by split <;> omega⟩) := by
    funext i
    apply congrArg d
    exact (by decide : ∀ q : Bool, ∀ k : Fin 8, flipSlot (position q k) =
      position (!q) k) p i
  unfold initialHand
  simp only [he]

private theorem flip_stock (d : Deal) :
    (List.ofFn (reverseDeal d)).drop 16 = (List.ofFn d).drop 16 := by
  apply List.ext_getElem
  · simp
  intro i h₁ h₂
  simp only [List.getElem_drop, List.getElem_ofFn]
  apply congrArg d
  apply Fin.ext
  simp [flipSlot, show ¬ 16 + i < 8 by omega]

def flipPast (h : Bool → History) (p : Bool) := flipHistory (h (!p))

theorem flip_deal (d : Deal) (p : Bool) (h : Bool → History) :
    deal (reverseDeal d) (!p) (flipPast h) = flipBoard (deal d p h) := by
  simp only [deal,flipBoard,flip_stock,funext (flip_hand d)]
  rfl

def reverseChance (ω : Chance) : Chance :=
  fun r => (reverseDeal (ω r).1, !(ω r).2)

theorem reverse_twice (ω : Chance) : reverseChance (reverseChance ω) = ω := by
  funext r
  apply Prod.ext
  · apply Equiv.ext
    intro i
    exact congrArg (ω r).1 (slot_twice i)
  · exact Bool.not_not _

def flipMatch (s : MatchState) : MatchState :=
  ⟨-s.margin, fun i => s.starts (!i), flipPast s.past⟩

theorem flip_first (m : ℤ) (p : Bool) :
    (if -m = 0 then !p else decide (-m < 0)) =
    !(if m = 0 then p else decide (m < 0)) := by
  rcases lt_trichotomy m 0 with h|h|h
  · simp [h,h.ne,not_lt.mpr h.le]
  · simp [h]
  · simp [h,h.ne',not_lt.mpr h.le]

theorem flip_next (x y : Plan) (ω : Chance) (s : MatchState) (r : Round) :
    nextRound (swapPlan y) (swapPlan x) (reverseChance ω) (flipMatch s) r =
    flipMatch (nextRound x y ω s r) := by
  simp only [nextRound, reverseChance,flipMatch]
  erw [flip_first s.margin (ω r).2, flip_deal]
  let b := deal (ω r).1 (if s.margin = 0 then (ω r).2 else decide (s.margin < 0)) s.past
  let starts := fun p => Function.update (s.starts p) r (some (b.hand p))
  erw [flip_play x y r starts 400 b]
  simp only [flipBoard,points,Bool.not_false,Bool.not_true]
  congr 1
  exact (show ∀ m a b : ℤ, -m + b - a = -(m + a - b) by intros; omega)
    s.margin (points (play x y r starts 400 b) false) (points (play x y r starts 400 b) true)

private theorem flip_margin (x y : Plan) (ω : Chance) :
    margin (swapPlan y) (swapPlan x) (reverseChance ω) = -margin x y ω := by
  let s : MatchState := ⟨0,fun _ _ => none,fun _ _ _ => none⟩
  have hs : s = flipMatch s := by rfl
  change (nextRound _ _ _ (nextRound _ _ _ (nextRound _ _ _ s 0) 1) 2).margin = _
  conv_lhs => rw [hs,flip_next,flip_next,flip_next]
  rfl

theorem payoff_swap (x y : Plan) : payoff (swapPlan y) (swapPlan x) = -payoff x y := by
  let e : Chance ≃ Chance := ⟨reverseChance,reverseChance,reverse_twice,reverse_twice⟩
  unfold payoff
  rw [← Equiv.sum_comp e (fun ω => (margin (swapPlan y) (swapPlan x) ω : ℝ))]
  simp only [show ∀ ω, e ω = reverseChance ω from fun _ => rfl, flip_margin,
    Int.cast_neg,Finset.sum_neg_distrib,neg_div]

end LostCities
