import LostCities.Infinite
import LostCities.Results

/-! A pair of optimal continuations at a legally reachable decision. -/
noncomputable section
open scoped Classical
namespace LostCities.LastTurn

def turn (n : Nat) : Ply := ⟨(399 - n) % 400, Nat.mod_lt _ (by decide)⟩

def view (b : Board) (s : Bool → Starts) (n : Nat) : Info :=
  ⟨b.actor,2,turn n,b.hand b.actor,s b.actor,b.past b.actor⟩

def chosen (x y : Plan) (s : Bool → Starts) (n : Nat) (b : Board) : Move :=
  (if b.actor then y else x) (view b s n)

def go (x y : Plan) (s : Bool → Starts) (n : Nat) (b : Board) : Board :=
  step b 2 (turn n) (chosen x y s n b)

theorem unfold_play (x y : Plan) (s : Bool → Starts) (n : Nat) (b : Board) :
    play x y 2 s (n+1) b =
    if b.stock.isEmpty then b else play x y 2 s n (go x y s n b) := by
  rw [play]; rfl

def Quiet (h : History) (t : Nat) : Prop :=
  ∀ i : Ply, i.val < t → ∀ e, h 2 i = some e → e.place = false

-- Information is checked from each player's own public transcript.
def Good (b : Board) (t : Nat) : Prop :=
  ∀ q, Quiet (b.past q) t → ∀ p k, b.cols p k = []

theorem good_step (b : Board) (m : Move) (t : Ply) (hg : Good b t.val) :
    Good (step b 2 t m) (t.val+1) := by
  intro q h
  have hp : Quiet (b.past q) t.val := by
    intro i hi e he
    apply h i (by omega) e
    have hne : i ≠ t := ne_of_apply_ne Fin.val hi.ne
    simpa only [step, Function.update_self, Function.update_of_ne hne] using he
  have hd : (resolve b m).place = false := by
    have he := h t (by omega) (visible q b.actor (b.hand b.actor (resolve b m).slot)
      (resolve b m) ((drawFrom b (resolve b m)).headD 0))
      (by simp only [step, Function.update_self])
    exact he
  simpa only [step, hd, Bool.false_eq_true, ↓reduceIte] using hg q hp

def dump (k : Fin 8) : Move := ⟨k,false,none⟩

def patch (k : Fin 8) (y : Plan) : Plan := fun i =>
  if i.round = 2 ∧ i.ply = 399 ∧ Quiet i.past 399 then dump k else y i

theorem discard_cols (b : Board) (k : Fin 8) (r : Round) (t : Ply) :
    (step b r t (dump k)).cols = b.cols := by
  simp only [step,resolve,dump]
  split <;> rfl

theorem single_nonpos (c : Card) : score [c] ≤ 0 := by
  have h : rank c ≤ 10 := by unfold rank; split <;> omega
  by_cases e : rank c = 0
  · simp [score,e]
  · simp [score,e]; omega

def diff (b : Board) := points b false - points b true

theorem dump_best (b : Board) (ha : b.actor = true) (hc : ∀ p k, b.cols p k = [])
    (m : Move) (k : Fin 8) :
    diff (step b 2 399 (dump k)) ≤ diff (step b 2 399 m) := by
  unfold diff points
  rw [discard_cols]
  apply sub_le_sub
  · apply Finset.sum_le_sum
    intro i _
    simp only [step, ha]
    split <;> simp
  · apply Finset.sum_le_sum
    intro i _
    simp only [step, ha]
    split
    · rw [Function.update_self]
      rw [Function.update_apply]
      split
      · simp only [hc, show score [] = 0 from rfl]
        exact single_nonpos _
      · exact le_rfl
    · exact le_rfl

theorem final_le (x y : Plan) (k : Fin 8) (s : Bool → Starts)
    (n : Nat) (b : Board) (hn : n ≤ 400) (hg : Good b (400-n)) :
    diff (play x (patch k y) 2 s n b) ≤ diff (play x y 2 s n b) := by
  induction n generalizing b with
  | zero => simp [play]
  | succ n ih =>
    rw [unfold_play, unfold_play]
    split
    · exact le_rfl
    have ht : (turn n).val = 399 - n := Nat.mod_eq_of_lt (by omega)
    have hh : Good b (turn n).val := by rw [ht, show 399 - n = 400 - (n+1) by omega]; exact hg
    by_cases h : n = 0
    · subst n
      simp only [play, go, chosen, view, show turn 0 = 399 from rfl]
      cases ha : b.actor
      · simp
      · simp only [↓reduceIte, patch, true_and]
        split
        · apply dump_best b ha
          exact hg true (by assumption)
        · exact le_rfl
    · have ne : turn n ≠ 399 := by
        intro eq
        rw [eq] at ht
        change 399 = _ at ht
        omega
      have eq : go x (patch k y) s n b = go x y s n b := by
        unfold go chosen
        cases b.actor <;> simp [patch,view,ne]
      rw [eq]
      apply ih _ (by omega)
      rw [show 400-n = (turn n).val + 1 by omega]
      exact good_step _ _ _ hh

theorem earlier (x y : Plan) (k : Fin 8) (r : Round) (hr : r ≠ 2)
    (s : Bool → Starts) (n : Nat) (b : Board) :
    play x (patch k y) r s n b = play x y r s n b := by
  induction n generalizing b with
  | zero => rfl
  | succ n ih =>
    rw [play,play]
    split
    · rfl
    · dsimp only
      rw [ih]
      cases b.actor <;> simp [patch,hr]

theorem earlier_round (x y : Plan) (k : Fin 8) (ω : Chance) (s : MatchState)
    (r : Round) (hr : r ≠ 2) :
    nextRound x (patch k y) ω s r = nextRound x y ω s r := by
  simp only [nextRound, earlier x y k r hr]

theorem margin_le (x y : Plan) (k : Fin 8) (ω : Chance) :
    margin x (patch k y) ω ≤ margin x y ω := by
  have last (s : MatchState) :
      (nextRound x (patch k y) ω s 2).margin ≤ (nextRound x y ω s 2).margin := by
    simp only [nextRound, add_sub_assoc]
    apply add_le_add_right
    exact final_le x y k _ 400 _ le_rfl (by intro _ _ _ _; rfl)
  simp only [margin,List.foldl_cons,List.foldl_nil, earlier_round x y k ω _ 0 (by decide),
    earlier_round x y k ω _ 1 (by decide)]
  exact last _
end LostCities.LastTurn
