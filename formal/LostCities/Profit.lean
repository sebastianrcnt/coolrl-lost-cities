import LostCities.Results

/-! A uniformly safe opening with a strictly positive chance of a profit. -/
namespace LostCities

def initialMatch : MatchState := ⟨0, fun _ _ => none, fun _ _ _ => none⟩

def roundEnd (x y : Plan) (ω : Chance) (s : MatchState) (r : Round) : Board :=
  let first := if s.margin = 0 then (ω r).2 else decide (s.margin < 0)
  let b := deal (ω r).1 first s.past
  let starts := fun p => Function.update (s.starts p) r (some (b.hand p))
  play x y r starts 400 b

def earned (x y : Plan) (ω : Chance) (p : Bool) : ℤ :=
  let s₁ := nextRound x y ω initialMatch 0
  let s₂ := nextRound x y ω s₁ 1
  points (roundEnd x y ω initialMatch 0) p +
    points (roundEnd x y ω s₁ 1) p + points (roundEnd x y ω s₂ 2) p

theorem margin_earned (x y : Plan) (ω : Chance) :
    margin x y ω = earned x y ω false - earned x y ω true := by
  have h (s : MatchState) (r : Round) : (nextRound x y ω s r).margin =
      s.margin + points (roundEnd x y ω s r) false - points (roundEnd x y ω s r) true := rfl
  change (nextRound x y ω (nextRound x y ω (nextRound x y ω initialMatch 0) 1) 2).margin = _
  rw [h, h, h, show initialMatch.margin = 0 from rfl]
  unfold earned
  dsimp only
  ring

namespace Profit
def good (h : Hand) : Bool := h 5 == 9 && h 6 == 10 && h 7 == 11
def active (r : Round) (s : Starts) : Bool := r == 0 && (s r).any good
def put (i : Fin 8) : Move := ⟨i,true,none⟩
def request (r : Round) (s : Starts) (t : Ply) : Move :=
  if active r s && decide (t.val < 6) then
    put (if t.val < 2 then 5 else if t.val < 4 then 6 else 7)
  else ⟨0,false,none⟩
end Profit

open Profit
/-- In round one, play 8,9,10 only if the original hand guarantees all three.
Otherwise discard. Draw stock every time. -/
def profitPlan : Plan := fun i => request i.round i.starts i.ply

namespace Profit
def turn (n : Nat) : Ply := ⟨(399 - n) % 400, Nat.mod_lt _ (by decide)⟩
def go (y : Plan) (r : Round) (s : Bool → Starts) (n : Nat) (b : Board) : Board :=
  let m := (if b.actor then y else profitPlan)
    ⟨b.actor,r,turn n,b.hand b.actor,s b.actor,b.past b.actor⟩
  step b r (turn n) m

theorem advance (y : Plan) (r : Round) (s : Bool → Starts) (n : Nat) (b : Board)
    (hs : 0 < b.stock.length) :
    play profitPlan y r s (n+1) b = play profitPlan y r s n (go y r s n b) := by
  rw [play, if_neg (by simpa using (List.ne_nil_of_length_pos hs))]; rfl

variable (y : Plan) (r : Round) (s : Bool → Starts)

theorem stock (n : Nat) (b : Board) :
    b.stock.length ≤ (go y r s n b).stock.length + 1 := by
  have aux (t : Ply) (m : Move) : b.stock.length ≤ (step b r t m).stock.length + 1 := by
    simp only [step, drawFrom]
    cases (resolve b m).source <;> simp
    omega
  exact aux _ _

theorem other (n : Nat) (b : Board) (ha : b.actor = true) :
    (go y r s n b).actor = false ∧ (go y r s n b).hand false = b.hand false ∧
    (go y r s n b).cols false = b.cols false := by
  have aux (t : Ply) (m : Move) : (step b r t m).actor = false ∧
      (step b r t m).hand false = b.hand false ∧ (step b r t m).cols false = b.cols false := by
    simp only [step,ha]
    split <;> simp
  exact aux _ _

theorem quiet (n : Nat) (b : Board)
    (h : active r (s false) = false ∨ n ≤ 394) :
    (play profitPlan y r s n b).cols false = b.cols false := by
  induction n generalizing b with
  | zero => rfl
  | succ n ih =>
    by_cases stop : b.stock = []
    · rw [play]; simp [stop]
    rw [advance y r s n b (List.length_pos_iff.mpr stop), ih _ (h.imp_right Nat.le_of_succ_le)]
    cases ha : b.actor with
    | true => exact (other y r s n b ha).2.2
    | false =>
      have skip : request r (s false) (turn n) = ⟨0,false,none⟩ := by
        unfold request
        rcases h with h|h
        · simp [h]
        · have ht : 6 ≤ (turn n).val := by
            rw [show (turn n).val = 399 - n from Nat.mod_eq_of_lt (by omega)]
            omega
          simp [not_lt_of_ge ht]
      simp only [go, ha, Bool.false_eq_true, ↓reduceIte, profitPlan, skip]
      simp [step, resolve]

def addCard (cols : Color → List Card) (c : Card) :=
  Function.update cols (color c) (c :: cols (color c))

theorem own (n : Nat) (b : Board) (i : Fin 8) (c : Card)
    (ha : b.actor = false) (hs : 0 < b.stock.length) (hc : b.hand false i = c)
    (hp : playable (b.cols false (color c)) c = true)
    (hm : request r (s false) (turn n) = put i) :
    (go y r s n b).actor = true ∧
    (∀ j, j ≠ i → (go y r s n b).hand false j = b.hand false j) ∧
    (go y r s n b).cols false = addCard (b.cols false) c := by
  have hl : legal b (put i) = true := by
    simp [legal, ha, put, hc, hp, List.ne_nil_of_length_pos hs]
  have hg : go y r s n b = step b r (turn n) (put i) := by
    simp [go, profitPlan, ha, hm]
  rw [hg]
  simp only [step, resolve_fixed b _ hl]
  simp [ha, put, hc, addCard]
  constructor
  · intro j hj
    exact Function.update_of_ne hj _ _
  · rw [ha, Function.update_self]

/-- Each pair of plies includes exactly one move of ours. -/
theorem pair (n : Nat) (b : Board) (i : Fin 8) (c : Card)
    (hs : 2 ≤ b.stock.length) (hc : b.hand false i = c)
    (hp : playable (b.cols false (color c)) c = true)
    (hm : request r (s false) (turn (n+1)) = put i)
    (hm' : request r (s false) (turn n) = put i) :
    ∃ d, play profitPlan y r s (n+2) b = play profitPlan y r s n d ∧
      b.stock.length ≤ d.stock.length + 2 ∧
      (∀ j, j ≠ i → d.hand false j = b.hand false j) ∧
      d.cols false = addCard (b.cols false) c := by
  let b' := go y r s (n+1) b
  have h1 : b.stock.length ≤ b'.stock.length + 1 := stock y r s _ _
  have h2 := stock y r s n b'
  refine ⟨go y r s n b', ?_, by omega, ?_⟩
  · exact (advance y r s (n+1) b (by omega)).trans (advance y r s n b' (by omega))
  cases ha : b.actor with
  | false =>
    obtain ⟨ha',hh,he⟩ := own y r s _ b i c ha (by omega) hc hp hm
    obtain ⟨_,hh',he'⟩ := other y r s n b' ha'
    exact ⟨fun j hj => (congrFun hh' j).trans (hh j hj), he'.trans he⟩
  | true =>
    obtain ⟨ha',hh,he⟩ := other y r s (n+1) b ha
    have hh0 : b'.hand false = b.hand false := hh
    have he0 : b'.cols false = b.cols false := he
    obtain ⟨_,hh',he'⟩ := own y r s n b' i c ha' (by omega)
      (by rw [hh0, hc]) (by rw [he0, hp]) hm'
    rw [hh0] at hh'
    rw [he0] at he'
    exact ⟨hh',he'⟩

def startCols : Color → List Card := fun _ => []

theorem seven (b : Board) (hs : 6 ≤ b.stock.length)
    (he : b.cols false = startCols) (hg : good (b.hand false) = true)
    (ha : active r (s false) = true) :
    points (play profitPlan y r s 400 b) false = 7 := by
  simp [good] at hg
  obtain ⟨⟨hp,hq⟩,hr⟩ := hg
  obtain ⟨d,hd,sd,dd,ed⟩ := pair y r s 398 b 5 9 (by omega) hp
    (by rw [he]; rfl) (by unfold request; rw [ha]; rfl) (by unfold request; rw [ha]; rfl)
  rw [he] at ed
  obtain ⟨e,ee,se,de,ce⟩ := pair y r s 396 d 6 10 (by omega)
    ((dd 6 (by decide)).trans hq) (by rw [ed]; rfl)
    (by unfold request; rw [ha]; rfl) (by unfold request; rw [ha]; rfl)
  rw [ed] at ce
  obtain ⟨f,ff,_,_,cf⟩ := pair y r s 394 e 7 11 (by omega)
    ((de 7 (by decide)).trans ((dd 7 (by decide)).trans hr)) (by rw [ce]; rfl)
    (by unfold request; rw [ha]; rfl) (by unfold request; rw [ha]; rfl)
  rw [ce] at cf
  change points (play profitPlan y r s (398+2) b) false = 7
  rw [hd,ee,ff]
  unfold points
  rw [quiet y r s 394 f (Or.inr le_rfl), cf]
  rw [Finset.sum_eq_single (0 : Color)]
  · rfl
  · intro k _ hk
    unfold addCard
    rw [Function.update_of_ne (show k ≠ color 11 from hk),
      Function.update_of_ne (show k ≠ color 10 from hk),
      Function.update_of_ne (show k ≠ color 9 from hk)]
    rfl
  · simp

theorem computed (ω : Chance) (state : MatchState) :
    points (roundEnd profitPlan y ω state r) false =
      if r == 0 && good (initialHand (ω r).1 false) then 7 else 0 := by
  let first := if state.margin = 0 then (ω r).2 else decide (state.margin < 0)
  let b := deal (ω r).1 first state.past
  let starts := fun p => Function.update (state.starts p) r (some (b.hand p))
  have ha : active r (starts false) = (r == 0 && good (initialHand (ω r).1 false)) := by
    simp [active,starts,b,deal]
  change points (play profitPlan y r starts 400 b) false = _
  rw [← ha]
  cases h : active r (starts false) with
  | false =>
    simp only [points, quiet y r starts 400 b (Or.inl h)]
    simp [b,deal,score]
  | true =>
    rw [ha] at h
    exact seven y r starts b (by simp [b,deal]) rfl
      (Bool.and_eq_true_iff.mp h).2 (ha.trans h)

end Profit

theorem profit_exact (y : Plan) (ω : Chance) :
    earned profitPlan y ω false = if good (initialHand (ω 0).1 false) then 7 else 0 := by
  simp [earned,computed]

theorem profit_nonneg (y : Plan) (ω : Chance) : 0 ≤ earned profitPlan y ω false := by
  rw [profit_exact]; split <;> decide

def profitChance : Chance := fun _ => (Equiv.addRight (4 : Card),false)

theorem profit_pos (y : Plan) : 0 < earned profitPlan y profitChance false := by
  rw [profit_exact]
  have h : ([4,5,6,7,8,9,10,11] : List Card).mergeSort = [4,5,6,7,8,9,10,11] := by
    apply List.mergeSort_of_pairwise
    decide
  have hh : initialHand (profitChance 0).1 false = fun i => (⟨i.val + 4, by omega⟩ : Card) := by
    funext i
    have raw : List.ofFn (fun i : Fin 8 => (profitChance 0).1 ⟨i.val + 0, by omega⟩) =
        [4,5,6,7,8,9,10,11] := by rfl
    simp only [initialHand, Bool.false_eq_true, ↓reduceIte, raw, h]
    fin_cases i <;> rfl
  rw [hh]
  decide

end LostCities
