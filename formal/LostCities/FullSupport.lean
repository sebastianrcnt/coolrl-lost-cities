import LostCities.Visit

/-! No completely mixed equilibrium of the complete-plan normal form.
The obstruction already occurs at an ordinary last stock draw on ply 44. -/
noncomputable section
namespace LostCities.Finish
open LastTurn Counts

def late (k : ℕ) (m : Move) : Plan := fun i =>
  if i.round = 2 ∧ i.ply = 43 then m else policy k i

theorem same_earlier (k : ℕ) (m : Move) :
    pre (policy k) (late k m) sample = beforeFinal k := by
  have prev (r : Round) (hr : r ≠ 2) (s : Bool → Starts) (n : ℕ) (b : Board) :
      play (policy k) (late k m) r s n b = play (policy k) (policy k) r s n b := by
    induction n generalizing b with
    | zero => rfl
    | succ n ih =>
      rw [play,play]
      split
      · rfl
      dsimp only
      rw [ih]
      cases b.actor <;> simp [late,hr]
  have eq (s : MatchState) (r : Round) (hr : r ≠ 2) :
      nextRound (policy k) (late k m) sample s r =
        nextRound (policy k) (policy k) sample s r := by
    simp only [nextRound,prev r hr]
  unfold pre
  rw [eq _ 0 (by decide),eq _ 1 (by decide)]
  rfl

theorem visit_before (k : ℕ) (m : Move) (n : ℕ) (hn : n ≤ 43) :
    Visit (policy k) (late k m) sample (400-n) (trace k n) := by
  induction n with
  | zero =>
    have he : beginFinal sample (pre (policy k) (late k m) sample) = trace k 0 := by
      rw [same_earlier,beginFinal,tied,if_pos rfl]
      rfl
    rw [← he]
    exact Visit.first
  | succ n ih =>
    have hs := (trace_clock k n (by omega)).1
    have live : (trace k n).stock ≠ [] := by intro h; simp [h] at hs; omega
    have h := ih (by omega)
    rw [show 400-n = (400-(n+1))+1 by omega] at h
    have more := h.more live (by intro e; unfold EndsHere at e; omega)
    have ht : turn (400 - (n+1)) = (⟨n % 400,Nat.mod_lt _ (by decide)⟩ : Ply) := by
      unfold turn; congr 2; omega
    have hd : (turn (400 - (n+1))).val = n := by rw [ht]; exact Nat.mod_eq_of_lt (by omega)
    have ne : turn (400 - (n+1)) ≠ 43 := by
      intro e; rw [e] at hd; change 43 = n at hd; omega
    have move : ∀ s, chosen (policy k) (late k m) s (400-(n+1)) (trace k n) = request k n := by
      intro s
      unfold chosen
      split <;> simp only [late,view,ne,policy,hd,↓reduceIte,and_false]
    unfold go at more
    rw [move,ht] at more
    exact more

def FullSupport (x : Strategy) : Prop := ∀ i, 0 < x.val i

/-- For each of the five possible opening numbers, a pair of pure plans
cannot both be assigned positive mass by a Nash pair. -/
theorem excluded_pair {x y : Strategy} (hn : IsNash x y) (k : ℕ) (hk : k < 5) :
    ∃ m, legal (trace k 43) m = true ∧ m.source = none ∧
      opened (step (trace k 43) 2 43 m) (trace k 43).actor = k+1 ∧
      (x.val (policy k) = 0 ∨ y.val (late k m) = 0) := by
  obtain ⟨m,hl,hd,ho,_⟩ := losing_open_reachable k hk
  refine ⟨m,hl,hd,ho,?_⟩
  by_contra! hp
  have hx := lt_of_le_of_ne (x.property.1 _) (Ne.symm hp.1)
  have hy := lt_of_le_of_ne (y.property.1 _) (Ne.symm hp.2)
  have hv : Visit (policy k) (late k m) sample (356+1) (trace k 43) :=
    visit_before k m 43 le_rfl
  obtain ⟨hs,hk0,_,_⟩ := last_stock_counts k hk.le
  have live : (trace k 43).stock ≠ [] := by intro e; simp [e] at hs
  have ha : (trace k 43).actor = true := (trace_clock k 43 (by decide)).2
  have move : ∀ s, chosen (policy k) (late k m) s 356 (trace k 43) = m := by
    intro s
    simp [chosen,ha,late,view,show turn 356 = 43 from rfl]
  have eq := no_final_open hn hx hy hv live (.inr ⟨hs,by rw [move, resolve_fixed _ _ hl,hd]⟩)
  unfold go at eq
  rw [move,show turn 356 = 43 from rfl,ho,hk0] at eq
  omega

theorem not_both_full {x y : Strategy} (h : IsNash x y) :
    ¬ (FullSupport x ∧ FullSupport y) := by
  intro a
  obtain ⟨_,_,_,_,he⟩ := excluded_pair h 4 (by decide)
  exact he.elim (a.1 _).ne' (a.2 _).ne'

open scoped Classical
def mirror := MatrixGame.relabel swapPlan

theorem mirror_mirror (x : Strategy) : mirror (mirror x) = x :=
  MatrixGame.relabel_twice swapPlan swapPlan_swapPlan x

theorem reversed (x y : Strategy) : value (mirror y) (mirror x) = -value x y :=
  MatrixGame.expected_relabel payoff swapPlan payoff_swap x y

theorem symmetric_nash {x y : Strategy} (h : IsNash x y) : IsNash (mirror y) (mirror x) := by
  constructor
  · intro a
    have hh := reversed x (mirror a)
    rw [mirror_mirror] at hh
    rw [hh,reversed]
    exact neg_le_neg (h.2 _)
  · intro a
    have hh := reversed (mirror a) y
    rw [mirror_mirror] at hh
    rw [hh,reversed]
    exact neg_le_neg (h.1 _)

theorem neither_full {x y : Strategy} (h : IsNash x y) :
    ¬ FullSupport x ∧ ¬ FullSupport y := by
  have g := symmetric_nash h
  exact ⟨fun hx => not_both_full (cross_equilibrium h g).1
    ⟨hx,fun i => hx (swapPlan.symm i)⟩,
    fun hy => not_both_full (cross_equilibrium g h).1
      ⟨fun i => hy (swapPlan.symm i),hy⟩⟩
end LostCities.Finish
