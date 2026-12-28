import LostCities.Budget
import LostCities.Visit

/-! A single shuffle simultaneously realizes every pair of individual
break-even thresholds. In a color shared by both players, one uses 5,7,10
and the other 6,8,9; the roles reverse on two of the five colors.
The plans use only the round, the public clock, and hand slots. -/
namespace LostCities.Budget.Triple
open LastTurn Counts Finish

private def pack : Card → Card := ![
    6,8,11,12,13,14,15,16,7,9,
    10,17,24,25,26,27,0,1,2,3,
    4,5,28,29,36,37,38,39,40,41,
    54,55,56,57,59,58,43,42,45,44,
    46,47,31,30,33,32,34,35,18,19,
    20,21,23,22,48,49,50,51,52,53]

private def inv : Card → Card := ![
    16,17,18,19,20,21,0,8,1,9,
    10,2,3,4,5,6,7,11,48,49,
    50,51,53,52,12,13,14,15,22,23,
    43,42,45,44,46,47,24,25,26,27,
    28,29,37,36,39,38,40,41,54,55,
    56,57,58,59,30,31,32,33,35,34]

set_option maxRecDepth 4000 in
def layout : Deal where
  toFun := pack
  invFun := inv
  left_inv := by exact (by decide : ∀ c : Card, inv (pack c) = c)
  right_inv := by exact (by decide : ∀ c : Card, pack (inv c) = c)

def clock (q : ℕ) := 356 + 2*q

def pocket (p : Bool) : Fin 3 → Card :=
  if p then ![7,9,10] else ![6,8,11]

def slot (i : Fin 3) : Fin 8 := ⟨i.val,by omega⟩
def index (q : ℕ) : Fin 3 := ⟨2-q%3,by omega⟩

/-- q counts pairs of plies remaining after the current pair. -/
def move (k : Fin 6) (q : ℕ) : Move :=
  if q < 3*k.val then ⟨slot (index q),true,none⟩ else dump 7

def plan (k : Fin 6) : Plan := fun i =>
  if i.round = 2 then move k ((43-i.ply.val)/2) else dump 7

theorem stock_only (k : Fin 6) (i : Info) : (plan k i).source = none := by
  unfold plan move
  split_ifs <;> rfl

abbrev Columns := Color → List Card
structure Position where
  held : Fin 3 → Card
  cols : Columns

theorem sorted_hand (p : Bool) :
    ∀ i, initialHand layout p (slot i) = pocket p i := by
  let raw := fun i : Fin 8 => layout ⟨i.val + (if p then 8 else 0),by split <;> omega⟩
  have hf : (List.ofFn raw).mergeSort = List.ofFn raw := by
    apply List.mergeSort_eq_self
    apply List.pairwise_ofFn.mpr
    unfold raw
    cases p <;> decide
  intro i
  change ((List.ofFn raw).mergeSort)[(slot i).val]'(by simp) = _
  simp only [hf,List.getElem_ofFn]
  have hh : ∀ j, raw (slot j) = pocket p j := by unfold raw; cases p <;> decide
  exact hh i

structure Kit where
  deck : Deal
  reserved : Bool → Fin 3 → Card
  hand : ∀ p i, initialHand deck p (slot i) = reserved p i

def common : Kit := ⟨layout,pocket,sorted_hand⟩

def deals (D : Kit) : Chance := fun _ => (D.deck,false)
abbrev shuffle := deals common

variable (D : Kit)
def stock (q : ℕ) := (List.ofFn D.deck).drop (60 - 2*q)

def cardAt (p : Bool) (q : ℕ) := D.deck
  ⟨(58-2*q+(if p then 1 else 0)) % 60, Nat.mod_lt _ (by decide)⟩

def initial (p : Bool) : Position := ⟨D.reserved p,fun _ => []⟩
def atSeat (b : Board) (p : Bool) : Position := ⟨fun i => b.hand p (slot i),b.cols p⟩

/-- Projection of one placement onto our three active slots and columns.
An invalid placement still discards the same slot under resolve. -/
def put (p : Bool) (q : ℕ) (v : Position) : Position :=
  let i := index q
  let c := v.held i
  let k := color c
  ⟨Function.update v.held i (cardAt D p q),
   if playable (v.cols k) c then Function.update v.cols k (c :: v.cols k) else v.cols⟩

def simulate (p : Bool) : ℕ → Position → Position
  | 0, v => v
  | q+1, v => simulate p q (put D p q v)

def result (p : Bool) (k : Fin 6) := (simulate D p (3*k.val) (initial D p)).cols

theorem stock_length (q : ℕ) (h : q ≤ 22) : (stock D q).length = 2*q := by
  simp [stock,Card]; omega

theorem stock_cons (q : ℕ) (h : q+1 ≤ 22) :
    stock D (q+1) = cardAt D false q :: cardAt D true q :: stock D q := by
  have h₁ : 58-2*q < 60 := by omega
  have h₂ : 58-2*q+1 < 60 := by omega
  have pull (j : ℕ) (hj : j < 60) :
      (List.ofFn D.deck).drop j =
        D.deck ⟨j,hj⟩ :: (List.ofFn D.deck).drop (j+1) := by
    rw [List.drop_eq_getElem_cons (by simp [Card,hj]),List.getElem_ofFn]
  unfold stock
  rw [show 60-2*(q+1) = 58-2*q by omega,pull _ h₁,pull _ h₂]
  simp only [cardAt,Bool.false_eq_true,↓reduceIte,Nat.add_zero,
    Nat.mod_eq_of_lt h₁,Nat.mod_eq_of_lt h₂,show 58-2*q+1+1 = 60-2*q by omega]

def update (p : Bool) (q : ℕ) (k : Fin 6) (v : Position) :=
  if q < 3*k.val then put D p q v else v

theorem unchanged (b : Board) (t : Ply) (m : Move) (p : Bool) (hp : p ≠ b.actor) :
    atSeat (step b 2 t m) p = atSeat b p := by
  simp only [atSeat,step,Function.update_of_ne hp]
  split <;> simp [Function.update_of_ne hp]

theorem acted (b : Board) (p : Bool) (hp : b.actor = p)
    (q : ℕ) (k : Fin 6) (t : Ply) (l : List Card)
    (stocked : b.stock = cardAt D p q :: l) :
    atSeat (step b 2 t (move k q)) p = update D p q k (atSeat b p) := by
  have hs : b.stock ≠ [] := by simp [stocked]
  unfold move update
  split
  · let i := index q
    let a : Move := ⟨slot i,true,none⟩
    let c := b.hand p (slot i)
    have he : legal b a = playable (b.cols p (color c)) c := by
      simp [legal,hp,hs,a,c]
    have ma : (resolve b a).place = playable (b.cols p (color c)) c := by
      unfold resolve
      rw [he]
      split
      · rename_i good; rw [good]
      · rename_i bad; rw [Bool.eq_false_iff.mpr bad]
    have mi : (resolve b a).slot = slot i := by unfold resolve; split <;> rfl
    have md : (drawFrom b (resolve b a)).headD 0 = cardAt D p q := by
      have m : (resolve b a).source = none := by unfold resolve; split <;> rfl
      simp [drawFrom,m,stocked]
    change atSeat (step b 2 t a) p = _
    simp only [atSeat,step,md,mi,ma,hp,Function.update_self,put]
    congr 1
    · funext j
      have hie : slot j = slot i ↔ j = i := by simp [slot,Fin.ext_iff]
      simp only [Function.update_apply,hie,i]
    · split
      · simp [i,Function.update_self]
      · simp
  · have hl : legal b (dump 7) = true := by simp [legal,dump,hs]
    have hh (i : Fin 3) : slot i ≠ (dump 7).slot := by
      intro hi
      have he : i.val = 7 := congrArg Fin.val hi
      omega
    simp only [atSeat,step,resolve_fixed _ _ hl,hp,Function.update_self,Function.update_of_ne (hh _)]
    rfl

set_option maxRecDepth 6000 in
set_option maxHeartbeats 1000000 in
theorem record (p : Bool) (k : Fin 6) :
    ∀ i : Color, if i.val < k.val then (result common p k i).length = 3 ∧
      score (result common p k i) = (if (p == (i.val = 2 ∨ i.val = 3)) then 2 else 3)
      else result common p k i = [] := by
  cases p <;> fin_cases k <;> decide


end LostCities.Budget.Triple
