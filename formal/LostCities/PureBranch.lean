import LostCities.PureEquilibrium
import LostCities.OptimalCounts
import LostCities.Recall

/-! A genuine split in a mixed strategy must concern executed moves at a
common reachable board, not arbitrary prescriptions at impossible histories. -/
noncomputable section
open scoped Classical
namespace LostCities.Pure
open Finish LastTurn Redundancy

def Fork (i k j : Plan) (ω : Chance) (r : Round) : Prop :=
  let s := prior i j ω r
  prior k j ω r = s ∧
  ∃ n b, Occurs i j ω r (n+1) b ∧ Occurs k j ω r (n+1) b ∧
    b.stock ≠ [] ∧ b.actor = false ∧
    let u := obs (ledger ω s r) r n b
    legal b (resolve b (i u)) = true ∧ legal b (resolve b (k u)) = true ∧
    resolve b (i u) ≠ resolve b (k u)

def Split (i k j : Plan) : Prop := ∃ ω r, Fork i k j ω r

theorem no_self (i j : Plan) : ¬ Split i i j := by
  rintro ⟨_,_,_,_,_,_,_,_,_,_,_,ne⟩
  exact ne rfl

private theorem same_round (i k j : Plan) (ω : Chance) (r : Round)
    (hs : prior k j ω r = prior i j ω r) (h : ¬ Fork i k j ω r) :
    nextRound k j ω (prior i j ω r) r = nextRound i j ω (prior i j ω r) r := by
  let s := ledger ω (prior i j ω r) r
  have run (n : ℕ) (b : Board) (a : Occurs i j ω r n b) (d : Occurs k j ω r n b) :
      play k j r s n b = play i j r s n b := by
    induction n generalizing b with
    | zero => rfl
    | succ n ih =>
      rw [play,play]
      split
      · rfl
      rename_i live
      have hl : b.stock ≠ [] := by simpa using live
      let u := obs s r n b
      have hm : resolve b ((if b.actor then j else k) u) =
          resolve b ((if b.actor then j else i) u) := by
        cases he : b.actor
        · simp only [Bool.false_eq_true,↓reduceIte]
          by_contra ne
          exact h ⟨hs,n,b,a,d,hl,he,resolve_legal _ _ hl,resolve_legal _ _ hl,Ne.symm ne⟩
        · rfl
      have move : step b r (turn n) ((if b.actor then j else k) u) =
          step b r (turn n) ((if b.actor then j else i) u) := by simp only [step,hm]
      have more := Occurs.more d hl
      rw [hs] at more
      change Occurs k j ω r n (step b r (turn n) ((if b.actor then j else k) u)) at more
      rw [move] at more
      exact (congrArg (play k j r s n) move).trans (ih _ (.more a hl) more)
  have other := Occurs.start (x := k) (y := j) (ω := ω) (r := r)
  rw [hs] at other
  have eq := run 400 _ .start other
  exact congrArg (fun b : Board => MatchState.mk
    ((prior i j ω r).margin + points b false - points b true) s b.past) eq

theorem same_margin (i k j : Plan) (h : ¬ Split i k j) (ω : Chance) :
    margin k j ω = margin i j ω := by
  have no (r) : ¬ Fork i k j ω r := fun e => h ⟨ω,r,e⟩
  have h0 := same_round i k j ω 0 (by simp [prior]) (no 0)
  simp only [prior, if_true] at h0
  have h1 := same_round i k j ω 1 (by
    simp only [prior,show (1 : Round) ≠ 0 by decide,if_false,if_true]
    exact h0) (no 1)
  simp only [prior,show (1 : Round) ≠ 0 by decide,if_false,if_true] at h1
  have e : pre k j ω = pre i j ω :=
    (congrArg (fun v => nextRound k j ω v 1) h0).trans h1
  have h2 := same_round i k j ω 2 (by
    simp only [prior,show (2 : Round) ≠ 0 by decide,show (2 : Round) ≠ 1 by decide,if_false]
    exact e) (no 2)
  simp only [prior,show (2 : Round) ≠ 0 by decide,show (2 : Round) ≠ 1 by decide,if_false] at h2
  have finish : nextRound k j ω (pre k j ω) 2 = nextRound i j ω (pre i j ω) 2 :=
    (congrArg (fun v => nextRound k j ω v 2) e).trans h2
  exact congrArg MatchState.margin finish

theorem same_payoff (i k j : Plan) (h : ¬ Split i k j) :
    payoff k j = payoff i j := by simp only [payoff,same_margin i k j h]

end LostCities.Pure
