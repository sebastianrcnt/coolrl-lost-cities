import LostCities.RecoveryCases
import LostCities.RecoveryTime

/-! Practical corollaries of the public rank and time tests. -/
namespace LostCities.Recovery
open Budget Finish OpenChoice

private theorem supply_order (f : ℕ → ℕ) (h : f 0 = 0) :
    supply f = (highFirst.map f).sum := by
  simp only [supply,ranks,highFirst,List.map_cons,List.map_nil,
    List.sum_cons,List.sum_nil,h]
  omega

private theorem partition (f : ℕ → ℕ) (spent l : List ℕ) :
    (l.map (fun v => if v ∈ spent then f v else 0)).sum +
      ((l.filter (fun v => v ∉ spent)).map f).sum = (l.map f).sum := by
  induction l with
  | nil => simp
  | cons a l ih =>
    simp at ih
    by_cases h : a ∈ spent <;> simp [h] <;> omega

private theorem drop_small (l : List ℕ) (h : ℕ) :
    (l.map (excess h 0)).sum = (l.filter (fun a => h < a)).sum := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    rw [List.map_cons,List.sum_cons,ih]
    by_cases ok : h < a <;> simp [ok,excess]

/-- On physical boards the inventory filter and the public ceiling agree. -/
theorem inventory {b : Board} (sound : Sound b) (p : Bool) (i : Color)
    (own : List Card) :
    ceiling own (b.cols (!p) i) = amount own + (available own (b.cols (!p) i)).sum := by
  let opp := b.cols (!p) i
  let f := excess (limit own) 0
  let g := fun v => if v ∈ opp.map rank then f v else 0
  have spend : worth (g ∘ rank) opp = worth (f ∘ rank) opp := by
    unfold worth
    congr 1
    apply List.map_congr_left
    intro c hc
    exact if_pos (show rank c ∈ opp.map rank from List.mem_map_of_mem hc)
  have part : supply g + (available own opp).sum = supply f := by
    have h := partition f (opp.map rank) highFirst
    rw [supply_order g (by simp [g,f,excess]),supply_order f (by simp [f,excess])]
    unfold f at h
    rw [drop_small] at h
    exact h
  have h : worth (g ∘ rank) opp ≤ supply g :=
    (Nat.le_add_left _ _).trans (shared sound p i g)
  rw [spend] at h
  have low := left_over own opp 0
  simp only [Nat.sub_zero] at low
  change supply f - worth (f ∘ rank) opp ≤ ((available own opp).map id).sum at low
  rw [List.map_id] at low
  change amount own + 0*0 + (supply f - worth (f ∘ rank) opp) =
    amount own + (available own opp).sum
  unfold f at *
  omega

theorem fresh_test {b : Board} (sound : Sound b) (p : Bool) (i : Color) :
    possible [] (b.cols (!p) i) = true ↔ amount (b.cols (!p) i) ≤ 34 := by
  rw [possible,decide_eq_true_eq,← inventory sound p i [],ceiling_empty]
  omega

private theorem strict (own opp : List Card) : (available own opp).Pairwise (· > ·) :=
  ((show highFirst.Pairwise (· > ·) by decide).filter _).filter _

private theorem range (own opp : List Card) :
    ∀ a ∈ available own opp, 2 ≤ a ∧ a ≤ 10 := by
  intro a ha
  have h := (List.mem_filter.mp (List.mem_filter.mp ha).1).1
  simp [highFirst] at h
  omega

private theorem two_low (l : List ℕ) (ord : l.Pairwise (· > ·))
    (h : ∀ a ∈ l, 2 ≤ a ∧ a ≤ 10) : (l.take 2).sum < 20 := by
  match l with
  | [] => decide
  | [a] =>
    have := (h a (by simp)).2
    simp; omega
  | a::b::l =>
    have := (h a (by simp)).2
    have ab := (List.pairwise_cons.mp ord).1 b (by simp)
    simp; omega

private theorem five_high (l : List ℕ) (ord : l.Pairwise (· > ·))
    (h : ∀ a ∈ l, 2 ≤ a ∧ a ≤ 10) (len : 5 ≤ l.length) :
    20 ≤ (l.take 5).sum := by
  match l with
  | a::b::c::d::e::_ =>
    have := (h e (by simp)).1
    obtain ⟨f,g⟩ := List.pairwise_cons.mp ord
    obtain ⟨j,k⟩ := List.pairwise_cons.mp g
    obtain ⟨m,n⟩ := List.pairwise_cons.mp k
    have ab := f b (by simp)
    have bc := j c (by simp)
    have cd := m d (by simp)
    have de := (List.pairwise_cons.mp n).1 e (by simp)
    simp; omega
  | [] | [_] | [_,_] | [_,_,_] | [_,_,_,_] => simp at len

theorem at_most_five (own opp : List Card) (h : possible own opp = true) :
    needed own opp ≤ 5 := by
  suffices 20 ≤ amount own + ((available own opp).take 5).sum from
    ((needed_iff _ _ _).mp this).2
  by_cases len : 5 ≤ (available own opp).length
  · have := five_high _ (strict own opp) (range own opp) len
    omega
  · rw [List.take_of_length_le (by omega)]
    exact of_decide_eq_true h

/-- The optimistic price for a fresh color is 3, 4 or 5 placements,
unless it is impossible even when every uncommitted number is available. -/
theorem three_to_five (opp : List Card) (h : possible [] opp = true) :
    3 ≤ needed [] opp ∧ needed [] opp ≤ 5 := by
  refine ⟨?_,at_most_five _ _ h⟩
  by_contra! low
  have high := (needed_iff [] opp 2).mpr ⟨h,by omega⟩
  rw [show amount [] = 0 from rfl,zero_add] at high
  exact Nat.not_le_of_gt (two_low _ (strict [] opp) (range [] opp)) high

theorem examples :
    (possible [] [] = true ∧ needed [] [] = 3) ∧
    (possible [] [11,10,9] = true ∧ needed [] [11,10,9] = 4) ∧
    (possible [] [11,10,9,8] = true ∧ needed [] [11,10,9,8] = 5) ∧
    possible [] [10,9,8,7,6] = false := by decide

variable (x y : Plan) (r : Round) (s : Bool → Starts) (n : ℕ) (b : Board)
  (p : Bool) (S : Finset Color)

theorem capacity_clock (sound : Sound b) :
    (S.filter (fun i => funded ((play x y r s n b).cols p i))).card ≤
      capacity b p ((n + (if b.actor = p then 1 else 0))/2) S := by
  apply capacity_bound x y r s n b p sound
  have := clock_bound x y r s p n b
  omega

theorem capacity_race (sound : Sound b) (hr : Racing p x y) (live : b.stock ≠ []) :
    (S.filter (fun i => funded ((play x y r s n b).cols p i))).card ≤
      capacity b p (b.stock.length - (if b.actor = p then 0 else 1)) S := by
  apply capacity_bound x y r s n b p sound
  have := race_clock x y r s p n b hr live
  omega

private def above (c v : ℕ) : ℕ := if c < v then 1 else 0

private theorem pay (l : List Card) (c d : ℕ) :
    let k := worth (above c ∘ rank) l
    let e := worth (excess 0 c ∘ rank) l
    k ≤ l.length ∧ e + c*k ≤ amount l ∧
      e ≤ worth (excess 0 d ∘ rank) l + (d-c)*k := by
  induction l with
  | nil => simp [amount,worth]
  | cons a l ih =>
    simp only [worth,amount,List.map_cons,List.sum_cons,List.length_cons,
      Function.comp_apply,Nat.mul_add] at ih ⊢
    by_cases h : c < rank a
    · simp only [above,if_pos h,Nat.mul_one] at *
      unfold excess at *
      split_ifs <;> omega
    · simp only [above,if_neg h,Nat.mul_zero] at *
      unfold excess at *
      split_ifs <;> omega

/-- Minimum points the opponent must commit to rule out break-even in
t plays, for t=3,4,5, in the relaxation using only public columns. -/
def threshold (t : ℕ) : ℕ := if t = 3 then 26 else if t = 4 then 33 else 35

private theorem table (t c k e : ℕ)
    (ht : 3 ≤ t ∧ t ≤ 5) (hc : t*c < 20)
    (loss : t*c + supply (excess 0 c) < 20 + e)
    (spent : e ≤ supply (excess 0 (11-t)) + (11-t-c)*k) :
    t ≤ k ∧ threshold t ≤ e + c*k := by
  have hc' : c ≤ 6 := by nlinarith
  obtain ⟨lt,gt⟩ := ht
  interval_cases t <;> interval_cases c <;>
    norm_num [threshold,supply,ranks,excess] at * <;> omega

/-- An unopened color is blocked for t placements when even the best t
uncommitted numbers cannot cover its opening cost. -/
def blocked (t : ℕ) (opp : List Card) : Prop :=
  ((available [] opp).take t).sum < 20

instance (t : ℕ) (opp : List Card) : Decidable (blocked t opp) := by
  unfold blocked; infer_instance

theorem block_cost (sound : Sound b) (i : Color) (t : ℕ) (ht : 3 ≤ t ∧ t ≤ 5)
    (h : blocked t (b.cols (!p) i)) :
    t ≤ (b.cols (!p) i).length ∧ threshold t ≤ amount (b.cols (!p) i) := by
  let opp := b.cols (!p) i
  let l := available [] opp
  let c := l[t]?.getD 0
  let d := 11 - t
  let e := worth (excess 0 c ∘ rank) opp
  let k := worth (above c ∘ rank) opp
  have cut : supply (excess 0 c) - e ≤ (l.map (· - c)).sum := left_over [] opp c
  have eq : t*c + (l.map (·-c)).sum = (l.take t).sum := price_exact [] opp t
  have short : (l.take t).sum < 20 := h
  have cap : worth (excess 0 d ∘ rank) opp ≤ supply (excess 0 d) :=
    (Nat.le_add_left _ _).trans (shared sound p i (excess 0 d))
  have ht' : k ≤ opp.length ∧ e + c*k ≤ amount opp ∧
      e ≤ worth (excess 0 d ∘ rank) opp + (d-c)*k := pay opp c d
  have lim : e ≤ supply (excess 0 d) + (d-c)*k := by omega
  have bound := table t c k e ht (by omega) (by omega) lim
  exact ⟨bound.1.trans ht'.1,bound.2.trans ht'.2.1⟩

theorem block_limit (sound : Sound b) (t : ℕ) (ht : 3 ≤ t ∧ t ≤ 5) :
    let n := (Finset.univ.filter (fun i => blocked t (b.cols (!p) i))).card
    t*n ≤ depth b (!p) ∧ threshold t*n ≤ ∑ i, amount (b.cols (!p) i) := by
  let A := Finset.univ.filter (fun i => blocked t (b.cols (!p) i))
  have cap (k : ℕ) (f : Color → ℕ) (h : ∀ i ∈ A, k ≤ f i) :
      k * A.card ≤ ∑ i, f i := by
    calc
      _ = ∑ _ ∈ A, k := by simp [Nat.mul_comm]
      _ ≤ ∑ i ∈ A, f i := Finset.sum_le_sum h
      _ ≤ ∑ i, f i := Finset.sum_le_univ_sum_of_nonneg fun _ => Nat.zero_le _
  have stop (i) (hi : i ∈ A) := block_cost b p sound i t ht (Finset.mem_filter.mp hi).2
  exact ⟨cap t (fun i => (b.cols (!p) i).length) (fun i hi => (stop i hi).1),
    cap (threshold t) _ (fun i hi => (stop i hi).2)⟩

theorem block_loss (sound : Sound b) (i : Color) (t : ℕ)
    (fresh : b.cols p i = []) (h : blocked t (b.cols (!p) i))
    (room : ((play x y r s n b).cols p i).length ≤ t)
    (ne : (play x y r s n b).cols p i ≠ []) :
    score ((play x y r s n b).cols p i) < 0 := by
  have hi := top_bound x y r s n b p i sound t (by omega)
  simp only [fresh,show amount [] = 0 from rfl,zero_add] at hi
  exact lt_of_not_ge fun low => (Nat.not_le_of_gt h)
    (((break_even_iff (sound.continue_play x y r s n) p i ne).mp low).trans hi)

/-- Once five placements are available, the test depends only on the
opponent's total. It is still a test on public columns, not a draw guarantee. -/
theorem block_five (sound : Sound b) (i : Color) (t : ℕ) (ht : 5 ≤ t) :
    blocked t (b.cols (!p) i) ↔ 35 ≤ amount (b.cols (!p) i) := by
  have eq := needed_iff [] (b.cols (!p) i) t
  rw [show amount [] = 0 from rfl,zero_add] at eq
  unfold blocked
  constructor
  · intro blocked
    by_contra! low
    have ok := (fresh_test sound p i).mpr (by omega)
    exact blocked.not_ge (eq.mpr ⟨ok,(at_most_five _ _ ok).trans ht⟩)
  · intro high
    exact lt_of_not_ge fun enough =>
      (Nat.not_le_of_gt high) ((fresh_test sound p i).mp (eq.mp enough).1)

/-- Equal opposing totals can leave very different numbers uncommitted
when there are only three or four placements left. -/
theorem patterns :
    (amount [11,10,8] = 26 ∧ blocked 3 [11,10,8]) ∧
    (amount [9,8,7,6] = 26 ∧ ¬blocked 3 [9,8,7,6]) ∧
    (amount [11,10,9,7] = 33 ∧ blocked 4 [11,10,9,7]) ∧
    (amount [9,8,7,6,5,4] = 33 ∧ ¬blocked 4 [9,8,7,6,5,4]) := by decide

theorem race_blocked (sound : Sound b) (i : Color) (t : ℕ)
    (hr : Racing p x y) (live : b.stock ≠ [])
    (clock : b.stock.length ≤ t + (if b.actor = p then 0 else 1))
    (fresh : b.cols p i = []) (h : blocked t (b.cols (!p) i))
    (ne : (play x y r s n b).cols p i ≠ []) :
    score ((play x y r s n b).cols p i) < 0 := by
  have cap := length_cap x y r s n b p i
  have race := race_clock x y r s p n b hr live
  rw [fresh,List.length_nil] at cap
  exact block_loss x y r s n b p sound i t fresh h (by omega) ne

namespace BlockWitness

/-- The three decks assign the opponent 7,9,10 or 6,8,9,10 or 5,6,7,8,9. -/
def cards (t : ℕ) : Deal :=
  if t = 3 then Equiv.refl _ else if t = 4 then Equiv.swap 7 8 else Boundary.swapDeck
def seed (t : ℕ) : Chance := fun _ => (cards t,false)
def request (t n : ℕ) : Move :=
  if n%2 = 0 then LastTurn.dump 0
  else ⟨⟨(n/2 + (if t = 3 ∧ n > 1 then 1 else 0))%8,by omega⟩,true,none⟩
def actor (t : ℕ) : Plan := fun i => request t i.ply.val

def raw (t : ℕ) (p : Bool) : Hand := fun i =>
  cards t ⟨i.val + (if p then 8 else 0),by split <;> omega⟩

def start (t : ℕ) :=
  { deal (cards t) false initialMatch.past with hand := raw t }

theorem start_eq (t : ℕ) (ht : 3 ≤ t ∧ t ≤ 5) : start t = deal (cards t) false initialMatch.past := by
  have hh : raw t = initialHand (cards t) := by
    funext p i
    have sorted : (List.ofFn (raw t p)).mergeSort = List.ofFn (raw t p) := by
      apply List.mergeSort_eq_self
      apply List.pairwise_ofFn.mpr
      obtain ⟨lo,hi⟩ := ht
      interval_cases t <;> cases p <;> decide
    change _ = ((List.ofFn (raw t p)).mergeSort)[i.val]'(by simp)
    simp only [sorted,List.getElem_ofFn]
  rw [start,hh]
  rfl

def trace (t : ℕ) : ℕ → Board
  | 0 => start t
  | n+1 => step (trace t n) 0 ⟨n%400,by omega⟩ (request t n)

theorem remaining (t n : ℕ) : (trace t n).stock.length = 44-n := by
  induction n with
  | zero => simp [trace,start,deal,Card]
  | succ n ih =>
    have hd : (resolve (trace t n) (request t n)).source = none := by
      unfold resolve; split
      · unfold request; split <;> rfl
      · rfl
    simp [trace,step,drawFrom,hd,ih]; omega

theorem reached (t n : ℕ) (ht : 3 ≤ t ∧ t ≤ 5) (hn : n ≤ 10) :
    Occurs (actor t) (actor t) (seed t) 0 (400-n) (trace t n) := by
  induction n with
  | zero => rw [trace,start_eq t ht]; exact .start
  | succ n ih =>
    have hv := ih (by omega)
    rw [show 400-n = (400-(n+1))+1 by omega] at hv
    have live : (trace t n).stock ≠ [] := by
      apply List.length_pos_iff.mp; rw [remaining]; omega
    have he := hv.more live
    have eq : (LastTurn.turn (400-(n+1))).val = n := by simp only [LastTurn.turn]; omega
    have ht : LastTurn.turn (400-(n+1)) = (⟨n%400,by omega⟩ : Ply) :=
      Fin.ext (eq.trans (Nat.mod_eq_of_lt (by omega)).symm)
    simp only [ite_self,obs,actor,ht,Nat.mod_eq_of_lt (show n<400 by omega)] at he
    rw [trace]
    simpa only [Nat.mod_eq_of_lt (show n<400 by omega)] using he

set_option maxRecDepth 7000 in
set_option maxHeartbeats 1200000 in
theorem sharp (t : ℕ) (ht : 3 ≤ t ∧ t ≤ 5) :
    ∃ b, Occurs (actor t) (actor t) (seed t) 0 (400-2*t) b ∧ b.stock.length = 44-2*t ∧
      b.actor = false ∧ b.cols false 0 = [] ∧ (b.cols true 0).length = t ∧
      amount (b.cols true 0) = threshold t ∧ blocked t (b.cols true 0) := by
  refine ⟨_,reached t (2*t) ht (by omega),remaining t _,?_⟩
  obtain ⟨lo,hi⟩ := ht
  interval_cases t <;> decide +kernel

end BlockWitness

end LostCities.Recovery
