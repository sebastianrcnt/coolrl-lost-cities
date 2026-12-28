import LostCities.FirstMatch

/-! Signals are public actions, never private draws. The rival can remember
the opening throughout this round and both subsequent rounds. -/
noncomputable section
namespace LostCities.First
open Absolute Counts LastTurn Finish

def firstBoard (p : Bool) (ω : Chance) := deal (ω 0).1 p initialMatch.past
def starts (p : Bool) (ω : Chance) : Bool → Starts :=
  fun q => Function.update (initialMatch.starts q) 0 (some ((firstBoard p ω).hand q))

def opening (p : Bool) (d : Deal) : Info :=
  ⟨p,0,0,initialHand d p,Function.update (fun _ => none) 0 (some (initialHand d p)),
    initialMatch.past p⟩

theorem identical (p : Bool) (d e : Deal) (h : initialHand d p = initialHand e p) :
    opening p d = opening p e := by simp only [opening,h]

def firstWorld (p : Bool) (ω : Chance) (coin : (ω 0).2 = p) : World (opening p (ω 0).1) where
  left := stop
  right := stop
  chance := ω
  b := firstBoard p ω
  n := 399
  path := by
    have e : start stop stop ω 0 = firstBoard p ω := by
      simp [start,before,initialMatch,coin,firstBoard]
    rw [← e]
    exact Prefix.first
  live := by
    apply List.length_pos_iff.mp
    simp [firstBoard,deal,Card]
  obs := by
    change see 0 (originals stop stop ω 0) 399 (firstBoard p ω) = _
    rfl

def after (p : Bool) (ω : Chance) (a : Move) (x y : Plan) : MatchState :=
  let d := play (L p x y) (R p x y) 0 (starts p ω) 399 (step (firstBoard p ω) 0 0 a)
  ⟨points d false - points d true, starts p ω,d.past⟩

def rest (p : Bool) (ω : Chance) (s : MatchState) (x y : Plan) :=
  signed p (advance p x y ω (advance p x y ω s 1) 2).margin

theorem eval (p : Bool) (ω : Chance) (coin : (ω 0).2 = p) (a : Move) (x y : Plan) :
    Absolute.value (firstWorld p ω coin) a x y = rest p ω (after p ω a x y) x y := by
  have eq : (firstWorld p ω coin).s = starts p ω := by
    change originals stop stop ω 0 = _
    rfl
  rw [Absolute.value,eq]
  simp only [before,opening,↓reduceIte,initialMatch,zero_add,List.foldl,
    show (0 : Round) ≠ 2 by decide]
  rfl

theorem first_step (p : Bool) (ω : Chance) (coin : (ω 0).2 = p) (x y : Plan) :
    advance p x y ω initialMatch 0 = after p ω (x (opening p (ω 0).1)) x y := by
  let b := firstBoard p ω
  have eq : (if b.actor then R p x y else L p x y) = x := by
    change (if p then R p x y else L p x y) = x
    cases p <;> rfl
  have live : b.stock ≠ [] := (firstWorld p ω coin).live
  have run : play (L p x y) (R p x y) 0 (starts p ω) 400 b =
      play (L p x y) (R p x y) 0 (starts p ω) 399
        (step b 0 0 (x (opening p (ω 0).1))) := by
    rw [Rush.advance _ _ _ _ 399 b live,Rush.ask,eq]
    rfl
  unfold advance nextRound
  simp only [initialMatch,ite_true,coin,zero_add]
  unfold after
  unfold starts at run
  simp only [b,firstBoard,initialMatch] at run
  rw [run]
  rfl

def notice (p : Bool) (d : Deal) (a : Move) : Event :=
  ⟨p,initialHand d p a.slot,a.place,a.source,none⟩

theorem written (p : Bool) (ω : Chance) {a : Move} (ok : legal (firstBoard p ω) a = true) :
    (step (firstBoard p ω) 0 0 a).past (!p) 0 0 = some (notice p (ω 0).1 a) := by
  have stock : a.source = none := by
    cases h : a.source with
    | none => rfl
    | some => simp [legal,firstBoard,deal,h] at ok
  simp only [step,resolve_fixed _ _ ok,Function.update_self,visible,stock]
  cases p <;> simp [firstBoard,deal,notice,stock]

theorem remember (p : Bool) (x y z : Plan) (s : Bool → Starts) (r : Round)
    (e : Event) (agree : ∀ i : Info, i.round = r → i.past 0 0 = some e → y i = z i)
    (n : ℕ) (b : Board) (time : r ≠ 0 ∨ n ≤ 399) (mem : b.past (!p) 0 0 = some e) :
    let d := play (L p x y) (R p x y) r s n b
    d.past (!p) 0 0 = some e ∧ d = play (L p x z) (R p x z) r s n b := by
  induction n generalizing b with
  | zero => exact ⟨mem,rfl⟩
  | succ n ih =>
    by_cases emp : b.stock = []
    · simp [play,emp,mem]
    rw [Rush.advance _ _ _ _ _ _ emp,Rush.advance _ _ _ _ _ _ emp]
    have eq : Rush.ask (L p x y) (R p x y) r s n b =
        Rush.ask (L p x z) (R p x z) r s n b := by
      cases p <;> cases h : b.actor <;> simp [Rush.ask,L,R,h] <;> apply agree _ rfl mem
    rw [eq]
    apply ih _ (time.imp_right (by omega))
    rcases time with ne | lt
    · simp [step,Ne.symm ne,mem]
    have diff : (0 : Ply) ≠ Profit.turn n := by
      intro ht
      have hv := congrArg Fin.val ht
      simp only [Profit.turn,Fin.val_zero] at hv
      omega
    by_cases hr : r = 0
    · subst r; rw [Rush.step_past _ _ _ _ _ _ diff];exact mem
    simp [step,Ne.symm hr,mem]

theorem carry (p : Bool) (ω : Chance) (x y z : Plan) (s : MatchState) (r : Round)
    (hr : r ≠ 0) (e : Event)
    (agree : ∀ i : Info, i.round = r → i.past 0 0 = some e → y i = z i)
    (mem : s.past (!p) 0 0 = some e) :
    (advance p x y ω s r).past (!p) 0 0 = some e ∧
    advance p x y ω s r = advance p x z ω s r := by
  let q := if s.margin = 0 then (ω r).2 else decide (s.margin < 0)
  let b := deal (ω r).1 q s.past
  let hands := fun j => Function.update (s.starts j) r (some (b.hand j))
  obtain ⟨a,c⟩ := remember p x y z hands r e agree 400 b (.inl hr) mem
  refine ⟨a,?_⟩
  unfold advance nextRound
  dsimp only [hands,b,q] at c ⊢
  rw [c]

theorem switch (p : Bool) (ω : Chance) (coin : (ω 0).2 = p) (x y v z : Plan)
    {a : Move} (ok : legal (firstBoard p ω) a = true)
    (agree : ∀ i : Info, i.past 0 0 = some (notice p (ω 0).1 a) →
      y i = (if i.round = 0 then v else z) i) :
    Absolute.value (firstWorld p ω coin) a x y = rest p ω (after p ω a x v) x z := by
  rw [eval]
  let e := notice p (ω 0).1 a
  have h := remember p x y v (starts p ω) 0 e
    (fun i hi h => by rw [agree i h,if_pos hi]) 399 _ (.inr le_rfl) (written p ω ok)
  have past : (after p ω a x y).past (!p) 0 0 = some e := h.1
  have same : after p ω a x y = after p ω a x v := by unfold after;rw [h.2]
  have later (r : Round) (ne : r ≠ 0) := fun (i : Info) (hi : i.round = r)
      (m : i.past 0 0 = some e) => (agree i m).trans
        (congrArg (fun f : Plan => f i) (if_neg (hi ▸ ne : i.round ≠ 0)))
  obtain ⟨h1,e1⟩ := carry p ω x y z _ 1 (by decide) e (later _ (by decide)) past
  obtain ⟨_,e2⟩ := carry p ω x y z _ 2 (by decide) e (later _ (by decide)) h1
  unfold rest
  rw [e2,e1,same]
end LostCities.First
