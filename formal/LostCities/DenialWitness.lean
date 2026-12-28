import LostCities.Denial

/-! A normal two-stock position reached after 42 legal moves of the
third round. Both earlier rounds end in ties. The clock never binds. -/
noncomputable section
namespace LostCities.Denial.Example
open LastTurn Counts Finish

def order : List Card :=
  [0,1,2,3,4,9,10,11,12,13,14,15,16,21,22,23,
   5,6,7,8,17,18,19,20,24,25,26,27,28,29,30,31,
   32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,
   48,49,50,51,52,53,54,55,56,57,58,59]

private theorem length : order.length = 60 := rfl
private theorem distinct_cards : order.Nodup := by decide

def layout : Deal := by
  let f : Card → Card := fun i => order.get (Fin.cast length.symm i)
  have h : Function.Injective f := by
    intro i j he
    exact Fin.ext (congrArg (@Fin.val order.length) (distinct_cards.get_inj_iff.mp he))
  exact Equiv.ofBijective f ((Fintype.bijective_iff_injective_and_card f).mpr ⟨h,rfl⟩)

private theorem sorted (p : Bool) (i : Fin 8) :
    initialHand layout p i = layout ⟨i.val + (if p then 8 else 0),by split <;> omega⟩ := by
  let f := fun j : Fin 8 => layout ⟨j.val + (if p then 8 else 0),by split <;> omega⟩
  have eq : (List.ofFn f).mergeSort = List.ofFn f := by
    apply List.mergeSort_eq_self
    apply List.pairwise_ofFn.mpr
    cases p <;> decide
  change ((List.ofFn f).mergeSort)[i.val]'_ = _
  simp only [eq,List.getElem_ofFn]; rfl

def fresh : Bool → Hand := fun p => if p then ![12,13,14,15,16,21,22,23] else ![0,1,2,3,4,9,10,11]

private theorem hands_eq : initialHand layout = fresh := by
  funext p i
  rw [sorted]
  cases p <;> fin_cases i <;> rfl

def sample : Chance := fun _ => (layout,false)

def move (t : ℕ) : Move :=
  if t = 0 ∨ t = 3 then ⟨5,true,none⟩ else
    if t = 1 then ⟨0,true,none⟩ else dump 0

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

def board : ℕ → Board
  | 0 => deal layout false earlier.past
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

theorem reachable (t : ℕ) (ht : t ≤ 42) :
    Visit plan plan sample (400-t) (board t) := by
  induction t with
  | zero =>
    have eq : beginFinal sample (pre plan plan sample) = board 0 := by
      change beginFinal sample earlier = _
      rw [beginFinal,tied,if_pos rfl]
      rfl
    rw [← eq]
    exact .first
  | succ t ih =>
    have h := ih (by omega)
    rw [show 400-t = (400-(t+1))+1 by omega] at h
    have len := deck_length t
    have more := h.more (live t (by omega)) (by intro e;unfold EndsHere at e;omega)
    have time : turn (400 - (t+1)) = (⟨t % 400,Nat.mod_lt _ (by decide)⟩ : Ply) := by
      unfold turn; congr 2;omega
    have he : (turn (400 - (t+1))).val = t := by
      rw [time]; exact Nat.mod_eq_of_lt (by omega)
    have choice : ∀ s, chosen plan plan s (400-(t+1)) (board t) =
        move t := by intro s; simp only [chosen,view,plan,he,ite_self,↓reduceIte]
    unfold go at more
    rw [choice,time] at more
    exact more


theorem pile_count (t : ℕ) : t ≤ Sequence.piles (board t) + 4 := by
  induction t with
  | zero => omega
  | succ t ih =>
    by_cases early : t < 4
    · omega
    have act : move t = dump 0 := by simp [move,show t ≠ 0 by omega,show t ≠ 1 by omega,show t ≠ 3 by omega]
    let b := board t
    let i := color (b.hand b.actor 0)
    have eq : (board (t+1)).pile =
        Function.update b.pile i (b.hand b.actor 0 :: b.pile i) := by
      rw [board,act]
      have fixed : resolve b (dump 0) = dump 0 := by unfold resolve; split <;> rfl
      change (step b 2 _ (dump 0)).pile = _
      simp only [step,fixed]
      rfl
    have ht (j : Color) : ((board (t+1)).pile j).length =
        (b.pile j).length + (if j = i then 1 else 0) := by
      rw [eq]
      by_cases e : j = i
      · subst j; simp
      · simp [e]
    have delta : Sequence.piles (board (t+1)) = Sequence.piles b + 1 := by
      simp only [Sequence.piles,ht,Finset.sum_add_distrib]
      simp
    rw [delta]
    unfold b; omega


private theorem held (t : ℕ) (p : Bool) (j : Fin 8) (hj : 6 ≤ j.val) :
    (board t).hand p j = initialHand layout p j := by
  induction t with
  | zero => rfl
  | succ t ih =>
    have slot : (resolve (board t) (move t)).slot ≠ j := by
      have ne : (move t).slot ≠ j := by
        unfold move; split_ifs <;> simp [dump] <;> omega
      unfold resolve; split <;> exact ne
    simp only [board,step]
    by_cases h : p = (board t).actor
    · subst p
      rw [Function.update_self,Function.update_of_ne (Ne.symm slot)]
      exact ih
    · rw [Function.update_of_ne h]; exact ih

theorem legal_prefix (t : ℕ) (ht : t < 42) : legal (board t) (move t) = true := by
  by_cases early : t < 4
  · interval_cases t <;> simp only [board,deal,hands_eq] <;> rfl
  · have eq : move t = dump 0 := by
      simp [move,show t ≠ 0 by omega,show t ≠ 1 by omega,show t ≠ 3 by omega]
    rw [eq]
    exact legal_discard _ (live _ (by omega)) (dump 0)

private theorem rows (t : ℕ) (lo : 4 ≤ t) :
    (board t).cols false = mine ∧ (board t).cols true = theirs := by
  induction t,lo using Nat.le_induction with
  | base =>
    simp only [board,deal,hands_eq]
    constructor <;> funext j <;> fin_cases j <;> rfl
  | succ t ht ih =>
    have eq : move t = dump 0 := by
      simp [move,show t ≠ 0 by omega,show t ≠ 1 by omega,show t ≠ 3 by omega]
    rw [board,eq,discard_cols]
    exact ih

theorem actual : Visit plan plan sample 358 (board 42) ∧ Window (board 42) := by
  have seen : Visit plan plan sample 358 (board 42) := reachable 42 (by decide)
  obtain ⟨a,d⟩ := clock 42
  obtain ⟨r,c⟩ := rows 42 (by decide)
  refine ⟨seen,a,d,?_,(visit_inv seen).2,r,c,?_,?_,?_,?_⟩
  · have := pile_count 42
    unfold Sequence.supply
    omega
  all_goals rw [held _ _ _ (by decide),sorted]; rfl

end LostCities.Denial.Example
