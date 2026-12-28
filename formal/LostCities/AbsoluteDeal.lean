import LostCities.AbsoluteReply

/-! A physical deal with two stock cards, 42 placements and no discards. -/
noncomputable section
namespace LostCities.Absolute.Example
open LastTurn Counts Finish Budget

def order : List Card :=
  [0,23,33,34,46,50,51,52,19,20,21,22,24,54,55,56,
   1,25,2,26,3,27,4,28,5,29,6,30,7,31,8,32,9,35,10,36,11,37,
   12,38,13,39,14,40,15,41,16,42,17,43,18,44,48,45,49,47,53,57,58,59]

private theorem length : order.length = 60 := rfl
private theorem distinct_cards : order.Nodup := by decide

def layout : Deal := by
  let f : Card → Card := fun i => order.get (Fin.cast length.symm i)
  have h : Function.Injective f := by
    intro i j he
    exact Fin.ext (congrArg (@Fin.val order.length) (distinct_cards.get_inj_iff.mp he))
  exact Equiv.ofBijective f ((Fintype.bijective_iff_injective_and_card f).mpr ⟨h,rfl⟩)


def sample : Chance := fun _ => (layout,false)
def move (t : ℕ) : Move := ⟨if t%2 = 0 then 0 else 4,true,none⟩

def plan : Plan := fun u => if u.round = 2 then move u.ply.val else dump 7

def earlier := pre plan plan sample

theorem tied : earlier.margin = 0 := by
  have cols (r : Round) (hr : r ≠ 2) (s : Bool → Starts) (n : ℕ) (b : Board) :
      (play plan plan r s n b).cols = b.cols := by
    induction n generalizing b with
    | zero => rfl
    | succ n ih =>
      rw [play]
      split
      · rfl
      · dsimp only
        rw [ih]
        simp only [ite_self,plan,hr,↓reduceIte,discard_cols]
  have eq (r : Round) (hr : r ≠ 2) (s : MatchState) :
      (nextRound plan plan sample s r).margin = s.margin := by
    simp [nextRound,points,cols r hr,deal,score]
  unfold earlier pre
  rw [eq 1 (by decide),eq 0 (by decide)]
  rfl

private theorem sorted (p : Bool) (i : Fin 8) :
    initialHand layout p i = layout ⟨i.val + (if p then 8 else 0),by split <;> omega⟩ := by
  let f := fun j : Fin 8 => layout ⟨j.val + (if p then 8 else 0),by split <;> omega⟩
  have eq : (List.ofFn f).mergeSort = List.ofFn f := by
    apply List.mergeSort_eq_self
    apply List.pairwise_ofFn.mpr
    cases p <;> decide
  change ((List.ofFn f).mergeSort)[i.val]'_ = _
  simp only [eq,List.getElem_ofFn]; rfl

def raw : Bool → Hand := fun p i => layout ⟨i.val + (if p then 8 else 0),by split <;> omega⟩

def board : ℕ → Board
  | 0 => { deal layout false earlier.past with hand := raw }
  | t+1 => step (board t) 2 ⟨t%400,Nat.mod_lt _ (by decide)⟩ (move t)

theorem clock (t : ℕ) :
    (board t).actor = decide (t%2 = 1) ∧
    (board t).stock.length = 44-t := by
  induction t with
  | zero =>
    refine ⟨rfl,?_⟩
    simp only [board,deal,List.length_drop,List.length_ofFn]
  | succ t ih =>
    have src : (resolve (board t) (move t)).source = none := by
      unfold resolve move
      split_ifs <;> rfl
    simp only [board,step,ih.1,src,drawFrom,Option.isSome_none,Bool.false_eq_true,
      ↓reduceIte,List.length_tail,ih.2]
    refine ⟨?_,by omega⟩
    apply Bool.eq_iff_iff.mpr
    simp; omega

theorem deck_length (t : ℕ) : (board t).stock.length = 44-t := (clock t).2

theorem live (t : ℕ) (h : t < 44) : (board t).stock ≠ [] := by
  apply List.length_pos_iff.mp
  rw [deck_length]; omega

theorem reachable (t : ℕ) (ht : t ≤ 43) :
    Prefix plan plan sample 2 (400-t) (board t) := by
  induction t with
  | zero =>
    have eq : start plan plan sample 2 = board 0 := by
      change beginFinal sample earlier = _
      rw [beginFinal,tied,if_pos rfl]
      change deal layout false earlier.past = board 0
      unfold deal
      rw [show initialHand layout = raw from funext fun p => funext (sorted p)]
      rfl
    rw [← eq]
    exact .first
  | succ t ih =>
    have h := ih (by omega)
    rw [show 400-t = (400-(t+1))+1 by omega] at h

    have time : turn (400 - (t+1)) = (⟨t % 400,Nat.mod_lt _ (by decide)⟩ : Ply) := by
      unfold turn; congr 2;omega
    have he : (turn (400 - (t+1))).val = t := by
      rw [time]; exact Nat.mod_eq_of_lt (by omega)
    have more := Prefix.more h (live t (by omega))
    simp only [see,plan,he,ite_self,↓reduceIte] at more
    rw [time] at more
    exact more

set_option maxRecDepth 8000
set_option maxHeartbeats 2000000

def mine : Color → List Card :=
  ![[11,10,9,8,7,6,5,4,3,2,1,0],[18,17,16,15,14,13,12],[],[],[49,48]]
def theirs : Color → List Card :=
  ![[],[],[35,32,31,30,29,28,27,26,25,24],[47,45,44,43,42,41,40,39,38,37,36],[]]
def pocket : Hand := ![53,23,33,34,46,50,51,52]





def stream (p : Bool) : List Card :=
  if p then [24,25,26,27,28,29,30,31,32,35,36,37,38,39,40,41,42,43,44,45,47,57]
  else [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,48,49,53,58]

def count (t : ℕ) (p : Bool) := if p then t/2 else (t+1)/2

def snap (t : ℕ) : Board where
  hand := fun p => Function.update (raw p) (if p then 4 else 0)
    ((stream p)[count t p]?.getD 0)
  actor := decide (t%2 = 1)
  stock := order.drop (16+t)
  cols := fun p k => ((stream p).take (count t p)).reverse.filter (fun c => color c == k)
  pile := fun _ => []
  past := fun _ _ _ => none

def Same (b d : Board) : Prop :=
  (∀ p j, b.hand p j = d.hand p j) ∧ b.stock = d.stock ∧ (∀ k, b.pile k = d.pile k) ∧
    (∀ p k, b.cols p k = d.cols p k) ∧ b.actor = d.actor

theorem check (t : Fin 43) :
    Same (step (snap t) 2 0 (move t)) (snap (t.val+1)) := by
  fin_cases t <;> unfold Same <;> decide +kernel

theorem replayed (t : ℕ) (ht : t ≤ 43) : board t = { snap t with past := (board t).past } := by
  induction t with
  | zero =>
    have h : Same (board 0) (snap 0) := by unfold Same; decide +kernel
    exact congr h
  | succ t ih =>
    have hh := check ⟨t,by omega⟩
    apply congr
    rw [board,ih (by omega)]
    exact hh
where
  congr {b d : Board} (h : Same b d) : b = { d with past := b.past } := by
    obtain ⟨h,e,f,g,a⟩ := h
    have eh := funext fun p => funext (h p)
    have ef := funext f
    have eg := funext fun p => funext (g p)
    cases b; cases d; simp_all only

end LostCities.Absolute.Example
