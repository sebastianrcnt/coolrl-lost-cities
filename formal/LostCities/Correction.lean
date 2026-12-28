import LostCities.Public
import LostCities.ZeroCap

noncomputable section
open scoped Classical
namespace LostCities.Finish
open LastTurn Counts

-- All legal actions can be placed with a stock draw, without changing
-- the immediate score. This holds even when the 400th ply ends the round.
theorem cash_any (b : Board) (hs : b.stock ≠ []) (m : Move) (hl : legal b m = true) :
    legal b (cash m) = true ∧ now b 0 (cash m) = now b 0 m := by
  have hc : legal b (cash m) = true :=
    Bool.and_eq_true_iff.mpr ⟨(Bool.and_eq_true_iff.mp hl).1,by simp [cash,hs]⟩
  refine ⟨hc,?_⟩
  simp only [now,points,step,resolve_fixed b m hl,resolve_fixed b _ hc]
  rfl

def Best (b : Board) (m : Move) : Prop :=
  legal b m = true ∧ m.source = none ∧ ∀ a, now b 0 a ≤ now b 0 m

theorem best_exists (b : Board) (hs : b.stock ≠ []) : ∃ m, Best b m := by
  obtain ⟨a,_,h⟩ := Finset.exists_max_image Finset.univ (now b 0) Finset.univ_nonempty
  obtain ⟨hc,he⟩ := cash_any b hs _ (resolve_legal b a hs)
  have eq : now b 0 (resolve b a) = now b 0 a := by
    simp only [now,points,step,resolve_fixed _ _ (resolve_legal b a hs)]
  exact ⟨_,hc,rfl,fun m => by rw [he,eq]; exact h m (Finset.mem_univ _)⟩

def select (i : Info) : Move :=
  if h : (proxy i).stock ≠ [] then Classical.choose (best_exists _ h) else dump 0

theorem optimal (b : Board) (s : Bool → Starts) (n : ℕ)
    (h : Consistent b (turn n).val) (hs : b.stock ≠ []) :
    Best b (select (view b s n)) := by
  have hn : (proxy (view b s n)).stock ≠ [] := by
    intro hh
    have e := (same b s n h).2.2.2.2
    rw [hh,List.length_nil] at e
    exact hs (List.length_eq_zero_iff.mp e.symm)
  have best : Best (proxy (view b s n)) (select (view b s n)) := by
    rw [select,dif_pos hn]
    exact Classical.choose_spec (best_exists _ hn)
  obtain ⟨hl,hd,hm⟩ := best
  rw [legal_public _ _ _ h] at hl
  refine ⟨hl,hd,fun m => ?_⟩
  have e (a : Move) : now (proxy (view b s n)) 0 a = now b 0 a := by
    calc
      _ = now (proxy (view b s n)) n a := rfl
      _ = now b n a := now_public b s n h a
      _ = _ := rfl
  rw [← e,← e (select _)]
  exact hm m

def EndsHere (b : Board) (n : ℕ) (a : Move) : Prop :=
  n = 0 ∨ (b.stock.length = 1 ∧ (resolve b a).source = none)

/-- A deterministic postprocessor for a pure plan. On every nonterminal
decision it leaves even an invalid proposal's original code unchanged. -/
def improve (x : Plan) : Plan := fun i =>
  if i.round = 2 ∧ EndsHere (proxy i) (399 - i.ply.val) (x i)
  then select i else x i

def row (p : Bool) (x : Plan) : Plan := if p then x else improve x
def col (p : Bool) (y : Plan) : Plan := if p then improve y else y

def lead (p : Bool) (b : Board) : ℤ := points b p - points b (!p)

theorem move_eq (x y : Plan) (s : Bool → Starts) (p : Bool) (n : ℕ) (b : Board)
    (hn : n < 400) (hc : Consistent b (turn n).val) :
    chosen (row p x) (col p y) s n b =
      if b.actor = p ∧ EndsHere b n (chosen x y s n b) then select (view b s n)
      else chosen x y s n b := by
  have ht : 399 - (turn n).val = n := by
    rw [show (turn n).val = 399-n from Nat.mod_eq_of_lt (by omega)]
    omega
  have eq (m : Move) : EndsHere (proxy (view b s n)) (399 - (view b s n).ply.val) m ↔
      EndsHere b n m := by
    change EndsHere _ (399 - (turn n).val) m ↔ _
    rw [ht]
    simp only [EndsHere,(same b s n hc).2.2.2.2,resolve_public b s n hc]
  have r : (view b s n).round = 2 := rfl
  cases p <;> cases ha : b.actor <;> simp [chosen,row,col,ha,improve,r,eq]

theorem ends_play (b : Board) (m : Move) (s : Bool → Starts) (x y : Plan) (n : ℕ)
    (he : EndsHere b n m) :
    play x y 2 s n (step b 2 (turn n) m) = step b 2 (turn n) m := by
  rcases he with rfl|⟨hs,hd⟩
  · rfl
  apply empty_play
  simp only [step,drawFrom,hd]
  have ht : b.stock.tail = [] := by rw [← List.length_eq_zero_iff,List.length_tail,hs]
  exact ht

theorem end_value (b : Board) (m : Move) (s : Bool → Starts) (x y : Plan) (n : ℕ)
    (he : EndsHere b n m) :
    lead b.actor (play x y 2 s n (step b 2 (turn n) m)) = now b 0 m := by
  rw [ends_play _ _ _ _ _ _ he]
  rfl

theorem improved_last (x y : Plan) (p : Bool) (s : Bool → Starts) (n : ℕ) (b : Board)
    (hn : n ≤ 400) (hc : Consistent b (400-n)) :
    lead p (play x y 2 s n b) ≤ lead p (play (row p x) (col p y) 2 s n b) := by
  induction n generalizing b with
  | zero => exact le_rfl
  | succ n ih =>
    rw [unfold_play,unfold_play]
    split
    · exact le_rfl
    rename_i he
    have hs : b.stock ≠ [] := by simpa using he
    have ht : (turn n).val = 400 - (n+1) := by
      rw [show (turn n).val = 399-n from Nat.mod_eq_of_lt (by omega)]
      omega
    rw [← ht] at hc
    unfold go
    rw [move_eq _ _ _ _ _ _ hn hc]
    split
    · rename_i h
      obtain ⟨ha,hend⟩ := h
      subst p
      obtain ⟨hl,hd,hm⟩ := optimal b s n hc hs
      have hd' : EndsHere b n (select (view b s n)) :=
        hend.imp_right fun hh => ⟨hh.1, by rw [resolve_fixed _ _ hl,hd]⟩
      rw [end_value _ _ _ _ _ _ hend,end_value _ _ _ _ _ _ hd']
      exact hm _
    · apply ih _ (by omega)
      rw [show 400-n = (turn n).val + 1 by omega]
      exact next _ _ _ hc

theorem previous (x y : Plan) (p : Bool) (ω : Chance) (s : MatchState) (r : Round)
    (hr : r ≠ 2) :
    nextRound (row p x) (col p y) ω s r = nextRound x y ω s r := by
  have eq (starts : Bool → Starts) (n : ℕ) (b : Board) :
      play (row p x) (col p y) r starts n b = play x y r starts n b := by
    induction n generalizing b with
    | zero => rfl
    | succ n ih =>
      rw [play,play]
      split
      · rfl
      dsimp only
      rw [ih]
      cases p <;> cases b.actor <;> simp [row,col,improve,hr]
  simp only [nextRound,eq]

def signed (p : Bool) (x : ℤ) := if p then -x else x

/-- Against every plan and on every shuffle, the corrected player cannot
lose margin. The opponent is not required to play rationally. -/
theorem margin_improves (x y : Plan) (p : Bool) (ω : Chance) :
    signed p (margin x y ω) ≤ signed p (margin (row p x) (col p y) ω) := by
  have last (s : MatchState) :
      signed p (nextRound x y ω s 2).margin ≤
      signed p (nextRound (row p x) (col p y) ω s 2).margin := by
    let b := deal (ω 2).1 (if s.margin = 0 then (ω 2).2 else decide (s.margin < 0)) s.past
    let a := fun q => Function.update (s.starts q) 2 (some (b.hand q))
    have h := improved_last x y p a 400 b le_rfl (initial _ _ _)
    let u := play x y 2 a 400 b
    let v := play (row p x) (col p y) 2 a 400 b
    change lead p u ≤ lead p v at h
    change signed p (s.margin + points u false - points u true) ≤
      signed p (s.margin + points v false - points v true)
    cases p <;> simp only [signed,lead,Bool.false_eq_true,Bool.not_true,Bool.not_false,↓reduceIte] at * <;> omega
  simp only [margin,List.foldl_cons,List.foldl_nil,previous x y p ω _ 0 (by decide),
    previous x y p ω _ 1 (by decide)]
  exact last _
end LostCities.Finish
