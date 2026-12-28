import LostCities.Recovery

/-! Sharp examples for the public rank test. -/
namespace LostCities.Recovery
open Budget Finish OpenChoice

theorem nine_or_ten (c : Card) (opp : List Card) (high : 9 ≤ rank c) :
    ceiling [c] opp ≤ 19 := by
  have bound : rank c ≤ 10 := by unfold rank; split <;> omega
  have h : rank c = 9 ∨ rank c = 10 := by omega
  simp only [ceiling,ceilingAt,amount,limit,List.map_cons,List.map_nil,List.sum_cons,
    List.sum_nil,Nat.add_zero,mul_zero]
  rcases h with h | h
  · rw [h,show supply (excess 9 0) = 10 from rfl]; omega
  · rw [h,show supply (excess 10 0) = 0 from rfl]; omega

private theorem lower_weight (w : Card → ℕ) {a : Card} {l : List Card} (ha : a ∈ l) :
    w a ≤ worth w l := by
  induction l with
  | nil => simp at ha
  | cons c l ih =>
    have h : worth w (c::l) = w c + worth w l := rfl
    rw [h]
    rcases List.mem_cons.mp ha with rfl | mem
    · omega
    · exact (ih mem).trans (Nat.le_add_left _ _)

theorem eight_blocked (c : Card) (opp : List Card) (eight : rank c = 8)
    (high : ∃ a ∈ opp, 9 ≤ rank a) : ceiling [c] opp ≤ 18 := by
  obtain ⟨a,ha,h⟩ := high
  have hw := lower_weight (excess 8 0 ∘ rank) ha
  have eq : (excess 8 0 ∘ rank) a = rank a := by
    simp [excess,show 8 < rank a by omega]
  rw [eq] at hw
  simp only [ceiling,ceilingAt,amount,limit,List.map_cons,List.map_nil,List.sum_cons,
    List.sum_nil,Nat.add_zero,mul_zero,eight,show supply (excess 8 0) = 19 from rfl]
  omega

/-- Opening on 8 can recover only if neither 9 nor 10 was played
by the opponent. Opening on 9 or 10 can never recover. -/
theorem high_opening (x y : Plan) (r : Round) (s : Bool → Starts) (n : ℕ)
    (b : Board) (sound : Sound b) (live : b.stock ≠ []) (t : Ply)
    (a : Move) (ha : legal b a = true) (placed : a.place = true) :
    let c := b.hand b.actor a.slot
    let k := color c
    b.cols b.actor k = [] →
    (9 ≤ rank c ∨ (rank c = 8 ∧ ∃ d ∈ b.cols (!b.actor) k, 9 ≤ rank d)) →
    score ((play x y r s n (step b r t a)).cols b.actor k) < 0 := by
  let c := b.hand b.actor a.slot
  let k := color c
  let opp := b.cols (!b.actor) k
  dsimp only
  intro empty bad
  have low : ceiling [c] opp < 20 := by
    rcases bad with h | ⟨h,m⟩
    · exact (nine_or_ten c opp h).trans_lt (by decide)
    · exact (eight_blocked c opp h m).trans_lt (by decide)
  have loss := placement_loss x y r s n b sound live t a ha placed
  dsimp only at loss
  rw [empty] at loss
  exact (loss low).trans_lt (mul_neg_of_neg_of_pos (by change (ceiling [c] opp : ℤ)-20 < 0; omega)
    (by omega))

namespace Boundary

/-- The same nine numerals are split 20/34 or 19/35. -/
def swapDeck : Deal :=
  (Equiv.swap 6 11).trans ((Equiv.swap 6 9).trans ((Equiv.swap 6 7).trans
    ((Equiv.swap 6 12).trans ((Equiv.swap 6 10).trans (Equiv.swap 6 8)))))

def cards (block : Bool) : Deal := if block then swapDeck else Equiv.refl _
def seed (block : Bool) : Chance := fun _ => (cards block,false)

def request (block : Bool) (t : ℕ) : Move :=
  if t % 2 = 0 then
    if 10 ≤ t ∧ t < 20 then
      ⟨⟨(3 + (t-10)/2)%8,by omega⟩,decide (t < 18) || !block,none⟩
    else LastTurn.dump 0
  else if t < 10 then ⟨⟨(t/2)%8,by omega⟩,decide (t < 9) || block,none⟩
    else LastTurn.dump 0
def actor (block : Bool) : Plan := fun i => request block i.ply.val

def raw (block p : Bool) : Hand := fun i =>
  cards block ⟨i.val + (if p then 8 else 0),by split <;> omega⟩

def start (block : Bool) :=
  { deal (cards block) false initialMatch.past with hand := raw block }

theorem start_eq (block : Bool) : start block = deal (cards block) false initialMatch.past := by
  have hh : raw block = initialHand (cards block) := by
    funext p i
    have sorted : (List.ofFn (raw block p)).mergeSort = List.ofFn (raw block p) := by
      apply List.mergeSort_eq_self
      apply List.pairwise_ofFn.mpr
      cases block <;> cases p <;> decide
    change _ = ((List.ofFn (raw block p)).mergeSort)[i.val]'(by simp)
    simp only [sorted,List.getElem_ofFn]
  rw [start,hh]
  rfl

def trace (block : Bool) : ℕ → Board
  | 0 => start block
  | t+1 => step (trace block t) 0 ⟨t%400,by omega⟩ (request block t)

theorem remaining (block : Bool) (n : ℕ) : (trace block n).stock.length = 44-n := by
  induction n with
  | zero => simp [trace,start,deal,Card]
  | succ n ih =>
    have hd : (resolve (trace block n) (request block n)).source = none := by
      unfold resolve request; split_ifs <;> rfl
    simp [trace,step,drawFrom,hd,ih]; omega

theorem reached (block : Bool) (n : ℕ) (hn : n ≤ 20) :
    Occurs (actor block) (actor block) (seed block) 0 (400-n) (trace block n) := by
  induction n with
  | zero => rw [trace,start_eq]; exact .start
  | succ n ih =>
    have hv := ih (by omega)
    rw [show 400-n = (400-(n+1))+1 by omega] at hv
    have live : (trace block n).stock ≠ [] := by
      apply List.length_pos_iff.mp; rw [remaining]; omega
    have he := hv.more live
    have eq : (LastTurn.turn (400-(n+1))).val = n := by simp only [LastTurn.turn]; omega
    have ht : LastTurn.turn (400-(n+1)) = (⟨n%400,by omega⟩ : Ply) :=
      Fin.ext (eq.trans (Nat.mod_eq_of_lt (by omega)).symm)
    simp only [ite_self,obs,actor,ht,Nat.mod_eq_of_lt (show n<400 by omega)] at he
    rw [trace]
    simpa only [Nat.mod_eq_of_lt (show n<400 by omega)] using he

set_option maxRecDepth 6000 in
set_option maxHeartbeats 800000 in
theorem boundary34 :
    (trace false 20).cols false 0 = [7,6,5,4,3] ∧
    (trace false 20).cols true 0 = [11,10,9,8] := by decide +kernel

set_option maxRecDepth 6000 in
theorem boundary35 :
    (trace true 20).cols false 0 = [11,5,4,3] ∧
    (trace true 20).cols true 0 = [10,9,8,7,6] := by decide +kernel

set_option maxRecDepth 6000 in
theorem waiting (block : Bool) :
    (trace block 10).cols false 0 = [] ∧
    amount ((trace block 10).cols true 0) = (if block then 35 else 34) := by
  cases block <;> decide +kernel

private theorem after20 (block : Bool) (s : Bool → Starts) (n : ℕ) (hn : n ≤ 380)
    (b : Board) : (play (actor block) (actor block) 0 s n b).cols = b.cols := by
  induction n generalizing b with
  | zero => rfl
  | succ n ih =>
    rw [play]
    split
    · rfl
    dsimp only
    rw [ih (by omega)]
    have stop : request block ((399 - n) % 400) = LastTurn.dump 0 := by
      unfold request
      split_ifs <;> first | rfl | omega
    simp only [ite_self,actor,stop,LastTurn.discard_cols]

theorem replay (block : Bool) (s : Bool → Starts) (n : ℕ) (hn : n ≤ 20) :
    (play (actor block) (actor block) 0 s (400-n) (trace block n)).cols =
      (trace block 20).cols := by
  induction hn using Nat.decreasingInduction with
  | self => exact after20 block s 380 le_rfl _
  | of_succ n ht ih =>
    have live : (trace block n).stock ≠ [] := by
      apply List.length_pos_iff.mp; rw [remaining]; omega
    rw [show 400-n = 400-(n+1)+1 by omega,play,if_neg (by simp [live])]
    dsimp only
    have he : 399-(400-(n+1)) = n := by omega
    simp only [ite_self,actor,he,Nat.mod_eq_of_lt (show n<400 by omega)]
    rw [trace] at ih
    simpa only [Nat.mod_eq_of_lt (show n<400 by omega)] using ih

/-- On both deals the row seat waits until the opponent has committed
34 or 35 numbered points. The remaining five or four numbers respectively
recover exactly twenty or nineteen points before costs. -/
theorem sharp (block : Bool) :
    let x := actor block
    let w := seed block
    let s := ledger w (prior x x w 0) 0
    ∃ b, Occurs x x w 0 390 b ∧ b.stock.length = 34 ∧ b.actor = false ∧ b.cols false 0 = [] ∧
      amount (b.cols true 0) = (if block then 35 else 34) ∧
      let d := play x x 0 s 390 b
      d.cols false 0 ≠ [] ∧ amount (d.cols false 0) = (if block then 19 else 20) ∧
      score (d.cols false 0) = (if block then -1 else 0) := by
  let b := trace block 10
  let x := actor block
  let w := seed block
  let s := ledger w (prior x x w 0) 0
  refine ⟨b,reached block 10 (by decide),remaining block 10,rfl,
    (waiting block).1,(waiting block).2,?_⟩
  have he : (play x x 0 s 390 b).cols = (trace block 20).cols := replay block s 10 (by decide)
  dsimp only
  rw [he]
  cases block
  · rw [boundary34.1]; decide
  · rw [boundary35.1]; decide

end Boundary
end LostCities.Recovery
