import LostCities.DenialMix
import LostCities.OpenConservation

/-! The rival's 9 and 10 may instead be the final two stock cards.
Only these two pairs of physical cards are exchanged. -/
noncomputable section
namespace LostCities.Denial.Hidden
open LastTurn Finish Sequence
open Example

def swapPair : Deal := (Equiv.swap 22 58).trans (Equiv.swap 23 59)

def shuffle : Deal := layout.trans swapPair
def weakChance : Chance := fun r => if r = 2 then (shuffle,false) else sample r

def alterHand (h : Bool → Hand) : Bool → Hand := fun p i =>
  if p = true ∧ 6 ≤ i.val then swapPair (h p i) else h p i

def alter (b : Board) : Board :=
  { b with hand := alterHand b.hand, stock := b.stock.map swapPair }

private theorem initial_cards : initialHand shuffle = alterHand (initialHand layout) := by
  have eq (d : Deal) (p : Bool)
      (h : ∀ i j : Fin 8, i < j →
        d ⟨i.val + (if p then 8 else 0),by split <;> omega⟩ ≤
        d ⟨j.val + (if p then 8 else 0),by split <;> omega⟩)
      (i : Fin 8) : initialHand d p i =
        d ⟨i.val + (if p then 8 else 0),by split <;> omega⟩ := by
    let f := fun j : Fin 8 => d ⟨j.val + (if p then 8 else 0),by split <;> omega⟩
    have e : (List.ofFn f).mergeSort = List.ofFn f := by
      apply List.mergeSort_eq_self
      apply List.pairwise_ofFn.mpr
      exact h
    change ((List.ofFn f).mergeSort)[i.val]'_ = _
    simp only [e,List.getElem_ofFn]; rfl
  funext p i
  unfold alterHand
  rw [eq shuffle p (by cases p <;> decide),eq layout p (by cases p <;> decide)]
  cases p <;> fin_cases i <;> rfl

private theorem begin_eq : beginFinal weakChance (pre plan plan weakChance) = alter (board 0) := by
  have preEq : pre plan plan weakChance = pre plan plan sample := rfl
  rw [preEq]
  change beginFinal weakChance earlier = _
  rw [beginFinal,tied,if_pos rfl]
  change deal shuffle false earlier.past = _
  rw [board,alter,deal,deal,initial_cards]
  have deck : List.ofFn shuffle = (List.ofFn layout).map swapPair := by
    rw [List.map_ofFn]; rfl
  rw [deck,List.map_drop]


private theorem deck (t : ℕ) : (board t).stock = (List.ofFn layout).drop (16+t) := by
  induction t with
  | zero => rfl
  | succ t ih =>
    have src : (resolve (board t) (move t)).source = none := by unfold resolve move; split_ifs <;> rfl
    simp only [board,step,src,drawFrom,Option.isSome_none,Bool.false_eq_true,
      ↓reduceIte,ih,List.tail_drop,Nat.add_assoc]

private theorem drawn (t : ℕ) (ht : t < 42) :
    ((board t).stock.map swapPair).headD 0 = (board t).stock.headD 0 := by
  have id : ∀ i : Card, 16 ≤ i.val → i.val < 58 → swapPair (layout i) = layout i := by decide
  have ok : 16+t < (List.ofFn layout).length := by rw [List.length_ofFn]; omega
  rw [deck,List.headD_eq_head?_getD,List.headD_eq_head?_getD,List.head?_map,
    List.head?_drop,List.getElem?_eq_getElem ok,List.getElem_ofFn]
  exact id ⟨16+t,by omega⟩ (by simp) (by simp; omega)

private theorem hand_update (h : Bool → Hand) (p : Bool) (i : Fin 8) (hi : i.val < 6)
    (c : Card) :
    Function.update (alterHand h) p (Function.update (alterHand h p) i c) =
      alterHand (Function.update h p (Function.update (h p) i c)) := by
  funext q j
  by_cases eq : q = p
  · subst q
    by_cases same : j = i
    · subst j; simp [alterHand,hi.not_ge]
    · simp [alterHand,same]
  · simp [alterHand,eq]

theorem commutes (t : ℕ) (ht : t < 42) :
    step (alter (board t)) 2 ⟨t%400,Nat.mod_lt _ (by decide)⟩ (move t) = alter (board (t+1)) := by
  let b := board t
  let m := move t
  have src : m.source = none := by unfold m move; split_ifs <;> rfl
  have slot : m.slot.val < 6 := by unfold m move; split_ifs <;> decide
  have held : alterHand b.hand b.actor m.slot = b.hand b.actor m.slot := by
    simp [alterHand,slot.not_ge]
  have legalMove : legal (alter b) m = true := by
    have old : legal b m = true := legal_prefix t ht
    simpa only [legal,alter,src,held,List.isEmpty_map] using old
  have pre : resolve b m = m := resolve_fixed _ _ (legal_prefix t ht)
  have pre' := resolve_fixed _ _ legalMove
  have draw : (b.stock.map swapPair).headD 0 = b.stock.headD 0 := drawn t ht
  rw [board]
  change step (alter b) 2 _ m = alter (step b 2 _ m)
  simp only [step,pre,pre',src,drawFrom,Option.isSome_none,Bool.false_eq_true,↓reduceIte]
  simp only [alter,held,draw,List.map_tail,hand_update _ _ _ slot]


theorem seen (t : ℕ) (ht : t ≤ 42) :
    Visit plan plan weakChance (400-t) (alter (board t)) := by
  induction t with
  | zero => rw [← begin_eq]; exact .first
  | succ t ih =>
    have h := ih (by omega)
    rw [show 400-t = (400-(t+1))+1 by omega] at h
    have len : (alter (board t)).stock.length = 44-t := by
      simp [alter,deck_length]
    have live' : (alter (board t)).stock ≠ [] := List.length_pos_iff.mp (by omega)
    have more := h.more live' (by intro e;unfold EndsHere at e;omega)
    have time : turn (400 - (t+1)) = (⟨t % 400,Nat.mod_lt _ (by decide)⟩ : Ply) := by
      unfold turn; congr 2;omega
    have he : (turn (400 - (t+1))).val = t := by
      rw [time]; exact Nat.mod_eq_of_lt (by omega)
    have choice : ∀ s, chosen plan plan s (400-(t+1)) (alter (board t)) =
        move t := by intro s; simp only [chosen,view,plan,he,ite_self,↓reduceIte]
    unfold go at more
    rw [choice,time,commutes t (by omega)] at more
    exact more

def rich := board 42
def poor := alter rich
def sr := setup plan plan sample
def sp := setup plan plan weakChance

theorem rich_ok : Window rich := actual.2
theorem poor_seen : Visit plan plan weakChance 358 poor := seen 42 (by decide)

theorem stock_pair : rich.stock = [58,59] ∧ poor.stock = [22,23] := by
  have eq : rich.stock = [58,59] := by unfold rich; rw [deck]; rfl
  exact ⟨eq,by unfold poor alter; simp only [eq]; rfl⟩

theorem hands_pair :
    rich.hand true 6 = 22 ∧ rich.hand true 7 = 23 ∧
    poor.hand true 6 = 58 ∧ poor.hand true 7 = 59 := by
  exact ⟨rich_ok.c9,rich_ok.c10,by
    change swapPair (rich.hand true 6) = 58 ∧ swapPair (rich.hand true 7) = 59
    rw [rich_ok.c9,rich_ok.c10]; exact ⟨rfl,rfl⟩⟩

theorem same_view : view rich sr 357 = view poor sp 357 := by
  have initial : sp false = sr false := by
    change hands weakChance (pre plan plan weakChance) false =
      hands sample (pre plan plan sample) false
    have preEq : pre plan plan weakChance = pre plan plan sample := rfl
    unfold hands
    rw [begin_eq,preEq]
    have eq0 : beginFinal sample (pre plan plan sample) = board 0 := by
      change beginFinal sample Example.earlier = _
      rw [beginFinal,tied,if_pos rfl]; rfl
    have eq : (alter (board 0)).hand false = (board 0).hand false := by
      funext i; simp [alter,alterHand]
    rw [eq0,eq]
  simp only [view,poor,alter,rich_ok.actor,initial]
  congr 1

end LostCities.Denial.Hidden
