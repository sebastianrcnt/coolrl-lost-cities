import LostCities.Sequence
import LostCities.OpenBounds

/-! Four-card endgames. When the existing columns are blocked, a player
can secure 14 points with a seven (or wager), eight, nine and ten.
A stock-drawing opponent makes every part of this rank pattern necessary. -/
noncomputable section
namespace LostCities.FourStock
open LastTurn Counts Budget
open OpenChoice (locked Extend)

theorem extension (x y : Plan) (s : Bool → Starts) (p : Bool) (n : ℕ) (b : Board)
    (k : Color) : Extend (plays x y 2 s p n b) (b.cols p k) ((play x y 2 s n b).cols p k) := by
  induction n generalizing b with
  | zero => rw [play]; exact .same
  | succ n ih =>
    rw [unfold_play,plays]
    split
    · exact .same
    rename_i live
    let m := chosen x y s n b
    let d := go x y s n b
    change Extend ((if b.actor = p then 1 else 0) + plays x y 2 s p n d)
      (b.cols p k) ((play x y 2 s n d).cols p k)
    have e := ih d
    have unchanged (eq : d.cols p k = b.cols p k) :
        Extend ((if b.actor = p then 1 else 0) + plays x y 2 s p n d)
          (b.cols p k) ((play x y 2 s n d).cols p k) := by
      rw [eq] at e
      exact e.mono (by omega)
    by_cases hp : p = b.actor
    · subst p
      by_cases place : (resolve b m).place = true
      · by_cases hk : k = color (b.hand b.actor (resolve b m).slot)
        · subst k
          have ok := (Bool.and_eq_true_iff.mp (resolve_legal b m (by simpa using live))).1
          simp [place] at ok
          rw [if_pos rfl,Nat.add_comm]
          refine .grow ok ?_
          simpa only [d,go,step,← show m = chosen x y s n b from rfl,place,
            ↓reduceIte,Function.update_self] using e
        · apply unchanged
          change (step b 2 (turn n) m).cols _ k = _
          simp [step,place,hk]
      · apply unchanged
        change (step b 2 (turn n) m).cols _ k = _
        simp [step,place]
    · apply unchanged
      simp only [d,go,step]
      split <;> simp [hp]

private theorem fixed {l z : List Card} {n : ℕ} (h : locked l) (e : Extend n l z)
    (hne : l ≠ []) : z = l := by
  cases e with
  | same => rfl
  | grow ok _ => exact (hne (h _ ok)).elim

theorem locked_net (x y : Plan) (s : Bool → Starts) (p : Bool) (n : ℕ) (b : Board)
    (h : ∀ k, locked (b.cols p k)) :
    let d := play x y 2 s n b
    points d p - points b p = net b d p := by
  dsimp only [points,net]
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl ?_
  intro k _
  by_cases he : b.cols p k = []
  · simp [fresh,he,score]
  · rw [fixed (h k) (extension x y s p n b k) he]
    simp [fresh,he,score]

theorem zero_net (b d : Board) (p : Bool) (h : tally active b d p = 0) :
    net b d p = 0 := by
  apply Finset.sum_eq_zero
  intro k hk
  have le : active (fresh b d p k) ≤ tally active b d p :=
    Finset.single_le_sum (f := fun j => active (fresh b d p j)) (fun _ _ => Nat.zero_le _) hk
  rw [h] at le
  by_cases he : fresh b d p k = [] <;> simp [active,he,score] at le ⊢

theorem upper (x y : Plan) (s : Bool → Starts) (p : Bool) (n : ℕ) (b : Board)
    (h : ∀ k, locked (b.cols p k)) (ht : plays x y 2 s p n b ≤ 4) :
    let d := play x y 2 s n b
    points d p ≤ points b p + 14 ∧
    (points b p + 7 < points d p →
      opened d p = opened b p + 1 ∧ plays x y 2 s p n b = 4) := by
  let d := play x y 2 s n b
  have hs := locked_net x y s p n b h
  have ho := count_difference x y 2 s p n b
  have hf := opened_le_five d p
  dsimp only at hs ho ⊢
  by_cases hz : tally active b d p = 0
  · have := zero_net b d p hz
    unfold d at *
    omega
  have hi : 1 ≤ opened d p - opened b p := by unfold d at *; omega
  have table : ∀ i : Fin 6, 1 ≤ i.val →
      allowance i.val 3 ≤ 14 ∧ (7 < allowance i.val 3 → i.val = 1) ∧
      allowance i.val 2 ≤ 7 := by decide
  obtain ⟨h4,h1,h3⟩ := table ⟨opened d p - opened b p,by omega⟩ hi
  unfold d at *
  dsimp only at h4 h1 h3
  have bound := total_ceiling x y 2 s p n b 3 (by omega) (by omega)
  dsimp only at bound
  refine ⟨by omega,fun high => ⟨by have := h1 (by omega); omega,?_⟩⟩
  by_contra won
  have small := total_ceiling x y 2 s p n b 2 (by omega) (by omega)
  dsimp only at small
  omega


private theorem persist {l z : List Card} {n : ℕ} (e : Extend n l z)
    (hne : l ≠ []) : z ≠ [] := by
  induction e with
  | same => exact hne
  | grow _ _ ih => exact ih (by simp)

private theorem single_net (b z : Board) (p : Bool) (k : Color)
    (he : b.cols p k = []) (hn : z.cols p k ≠ [])
    (ht : tally active b z p = 1) :
    net b z p = score (z.cols p k) := by
  have hk := Finset.mem_univ k
  have zero : ∑ j ∈ Finset.univ.erase k, active (fresh b z p j) = 0 := by
    unfold tally at ht
    rw [← Finset.add_sum_erase _ _ hk] at ht
    have one : active (fresh b z p k) = 1 := by simp [active,fresh,he,hn]
    omega
  unfold net
  rw [← Finset.add_sum_erase _ _ hk]
  have eq : ∑ j ∈ Finset.univ.erase k, score (fresh b z p j) = 0 := by
    apply Finset.sum_eq_zero
    intro j hj
    have le := Finset.single_le_sum (f := fun i => active (fresh b z p i))
      (fun _ _ => Nat.zero_le _) hj
    rw [zero] at le
    by_cases h : fresh b z p j = [] <;> simp [active,h,score] at le ⊢
  rw [eq,add_zero]
  simp [fresh,he]

/-- In four placements the maximum 14 can be attained in exactly two ways
up to the physical identity of the cards. The list is newest first. -/
theorem ranks {a : Card} {z : List Card} (e : Extend 3 [a] z) (h : 14 ≤ score z) :
    (rank a = 7 ∨ rank a = 0) ∧
    ∃ b c d, z = [d,c,b,a] ∧ rank b = 8 ∧ rank c = 9 ∧ rank d = 10 := by
  cases e with
  | same => have := single_nonpos a; omega
  | @grow _ _ b _ hb e =>
    cases e with
    | same => have := OpenChoice.two_low a b; omega
    | @grow _ _ c _ hc e =>
      cases e with
      | same =>
        have bound := OpenChoice.three_high a b c hb hc
        split at bound <;> omega
      | @grow _ _ d _ hd e =>
        cases e
        have bd := OpenChoice.rank_le d
        have bc := OpenChoice.rank_le c
        simp only [playable,Bool.or_eq_true,beq_iff_eq,decide_eq_true_eq] at hb hc hd
        have rb : rank b ≠ 0 := by
          intro rb
          have ra : rank a = 0 := by omega
          by_cases rc : rank c = 0 <;> by_cases rd : rank d = 0 <;>
            simp [score,ra,rb,rc,rd] at h <;> omega
        have rc : rank c ≠ 0 := by omega
        have rd : rank d ≠ 0 := by omega
        refine ⟨?_,b,c,d,rfl,?_⟩ <;>
          by_cases ra : rank a = 0 <;> simp [score,ra,rb,rc,rd] at h <;> omega


/-- More than seven extra points require four plays on a new column. -/
theorem above_seven (x y : Plan) (s : Bool → Starts) (p : Bool) (n : ℕ) (b : Board)
    (ha : b.actor = p) (hd : b.stock.length = 4) (h : ∀ k, locked (b.cols p k))
    (race : Racing p x y)
    (high : points b p + 7 < points (play x y 2 s (n+1) b) p) :
    let z := play x y 2 s (n+1) b
    let m := chosen x y s n b
    let a := b.hand p m.slot
    points z p ≤ points b p + 14 ∧ opened z p = opened b p + 1 ∧
    legal b m = true ∧ m.place = true ∧ m.source ≠ none ∧
    b.cols p (color a) = [] ∧ Extend 3 [a] (z.cols p (color a)) ∧
    points z p - points b p = score (z.cols p (color a)) := by
  have live : b.stock ≠ [] := by intro e; simp [e] at hd
  have nempty : b.stock.isEmpty = false := by simp [live]
  have clock := race_clock x y 2 s p (n+1) b race live
  rw [hd,if_pos ha,Nat.add_zero] at clock
  obtain ⟨bound,eq⟩ := upper x y s p (n+1) b h clock
  obtain ⟨ho,ht⟩ := eq (by omega)
  have hs := locked_net x y s p (n+1) b h
  have count := count_difference x y 2 s p (n+1) b
  dsimp only at hs count ⊢
  refine ⟨by omega,ho,?_⟩
  let m := chosen x y s n b
  let d := go x y s n b
  let z := play x y 2 s n d
  have final : play x y 2 s (n+1) b = z := by rw [unfold_play,if_neg (by simp [nempty])]
  rw [final] at high hs count ho ⊢
  rw [plays,if_neg (by simp [nempty])] at ht
  change (if b.actor = p then 1 else 0) + plays x y 2 s p n d = 4 at ht
  rw [if_pos ha] at ht
  have next : plays x y 2 s p n d = 3 := by omega
  have pile : (resolve b m).source ≠ none := by
    intro e
    have len : d.stock.length = 3 := by
      change (step b 2 (turn n) m).stock.length = _
      simp [step,e,drawFrom,hd]
    have race' := race_clock x y 2 s p n d race (by intro e'; simp [e'] at len)
    have opp : d.actor ≠ p := by simp [d,go,step,ha]
    rw [next,if_neg opp,len] at race'
    omega
  have legalMove : legal b m = true := by
    by_contra bad
    simp [resolve,bad] at pile
  have res := resolve_fixed b m legalMove
  rw [res] at pile
  have place : m.place = true := by
    by_contra dump
    have same : d.cols = b.cols := by
      change (step b 2 (turn n) m).cols = _
      simp [step,res,dump]
    have sameScore : points d p = points b p := by rw [points,points,same]
    have ub := (upper x y s p n d (by rw [same]; exact h) (by omega)).2
    have high' : points d p + 7 < points z p := by omega
    have := (ub high').2
    omega
  let a := b.hand p m.slot
  have ok : playable (b.cols p (color a)) a = true := by
    have := (Bool.and_eq_true_iff.mp legalMove).1
    simpa [ha,place,a] using this
  have he := h (color a) a ok
  refine ⟨legalMove,place,pile,he,?_⟩
  have put : d.cols p (color a) = [a] := by
    change (step b 2 (turn n) m).cols p (color a) = _
    simp only [step,res,place,ha,a,↓reduceIte,Function.update_self]
    change a :: b.cols p (color a) = _
    rw [he]
  have e := extension x y s p n d (color a)
  rw [put,next] at e
  have hn : z.cols p (color a) ≠ [] := persist e (by simp)
  rw [single_net b z p _ he hn (by omega)] at hs
  exact ⟨e,hs⟩


/-- Necessary first move and terminal column against a stock-drawing rival.
This holds for every number of old blocked expeditions and for either seat. -/
theorem necessary (x y : Plan) (s : Bool → Starts) (p : Bool) (n : ℕ) (b : Board)
    (ha : b.actor = p) (hd : b.stock.length = 4) (h : ∀ k, locked (b.cols p k))
    (race : Racing p x y)
    (high : points b p + 14 ≤ points (play x y 2 s (n+1) b) p) :
    let z := play x y 2 s (n+1) b
    let m := chosen x y s n b
    let a := b.hand p m.slot
    points z p = points b p + 14 ∧ opened z p = opened b p + 1 ∧
    legal b m = true ∧ m.place = true ∧ m.source ≠ none ∧
    b.cols p (color a) = [] ∧ (rank a = 7 ∨ rank a = 0) ∧
    ∃ u v w, z.cols p (color a) = [w,v,u,a] ∧
      rank u = 8 ∧ rank v = 9 ∧ rank w = 10 := by
  obtain ⟨limit,count,ok,placed,pile,empty,e,eq⟩ :=
    above_seven x y s p n b ha hd h race (by omega)
  exact ⟨le_antisymm limit high,count,ok,placed,pile,empty,
    ranks e (by omega)⟩

theorem first_eight (x y : Plan) (s : Bool → Starts) (p : Bool) (n : ℕ) (b : Board)
    (ha : b.actor = p) (hd : b.stock.length = 4) (h : ∀ k, locked (b.cols p k))
    (race : Racing p x y)
    (hr : rank (b.hand p (chosen x y s n b).slot) = 8) :
    points (play x y 2 s (n+1) b) p ≤ points b p + 7 := by
  by_contra! high
  obtain ⟨_,_,_,_,_,_,e,eq⟩ := above_seven x y s p n b ha hd h race high
  have bound {a : Card} {l : List Card} (h : rank a = 8) (ext : Extend 3 [a] l) :
      score l ≤ 7 := by
    cases ext with
    | same => exact (single_nonpos _).trans (by decide)
    | @grow _ _ u _ hu e =>
      cases e with
      | same => exact (OpenChoice.two_low _ _).trans (by decide)
      | @grow _ _ v _ hv e =>
        cases e with
        | same => simpa [h] using OpenChoice.three_high a u v hu hv
        | @grow _ _ w _ hw e =>
          simp only [playable,Bool.or_eq_true,beq_iff_eq,decide_eq_true_eq] at hu hv hw
          have := OpenChoice.rank_le w
          omega
  have := bound hr e
  omega

open Sequence Finish

/-- Four reserved slots of the same color suffice. No assumption is made
on the opponent's draws, hidden cards or available moves. -/
theorem four (p : Bool) (n : ℕ) (i j k l : Fin 8) (a b c d : Card)
    (ra : rank a = 7 ∨ rank a = 0) (rb : rank b = 8) (rc : rank c = 9) (rd : rank d = 10)
    (cb : color b = color a) (cc : color c = color a) (cd : color d = color a) :
    ∃ strategy : Plan, Follows strategy (400-n) [(i,a),(j,b),(k,c),(l,d)] ∧
    ∀ (x y : Plan) (s : Bool → Starts) (z : Board),
    (if p then y else x) = strategy → n ≤ 400 → z.actor = p →
    Consistent z (400-n) → z.hand p i = a → z.hand p j = b → z.hand p k = c →
    z.hand p l = d → z.cols p (color a) = [] → 4 ≤ z.stock.length →
    7 ≤ supply z → 7 ≤ n →
    points (play x y 2 s n z) p = points z p + 14 := by
  let script : Script := [(i,a),(j,b),(k,c),(l,d)]
  let plan := line (400-n) script
  have followsPlan : Follows plan (400-n) script := follows _ _ _ (fun _ _ => rfl)
  refine ⟨plan,followsPlan,?_⟩
  intro x y s z he hn ha hc hi hj hk hl empty hd ht hn'
  have ji : j ≠ i := by rintro rfl; rw [← hi] at ra; rw [← hj] at rb; omega
  have ki : k ≠ i := by rintro rfl; rw [← hi] at ra; rw [← hk] at rc; omega
  have kj : k ≠ j := by rintro rfl; rw [← hj] at rb; rw [← hk] at rc; omega
  have li : l ≠ i := by rintro rfl; rw [← hi] at ra; rw [← hl] at rd; omega
  have lj : l ≠ j := by rintro rfl; rw [← hj] at rb; rw [← hl] at rd; omega
  have lk : l ≠ k := by rintro rfl; rw [← hk] at rc; rw [← hl] at rd; omega
  let cols := Profit.addCard (Profit.addCard (Profit.addCard (Profit.addCard
    (z.cols p) a) b) c) d
  have ready : Ready (z.hand p) (z.cols p) [(i,a),(j,b),(k,c),(l,d)] cols := by
    refine .cons hi (by simp [empty,playable]) (by simp [ji,ki,li]) ?_
    refine .cons hj ?_ (by simp [kj,lj]) ?_
    · unfold Profit.addCard; rw [cb]; rcases ra with r|r <;> simp [playable,r,rb]
    refine .cons hk (by unfold Profit.addCard; rw [cc,cb]; simp [playable,rb,rc]) (by simp [lk]) ?_
    exact .cons hl (by unfold Profit.addCard; rw [cd,cc,cb]; simp [playable,rc,rd])
      (by simp) (.nil _ _)
  have eq := finish_script p x y s _ n z cols hn ha hc ready
    (by rw [he]; exact followsPlan) hd (by simp; omega) (by simp; omega)
  unfold points
  rw [eq]
  have term (u : Color) :
      score (cols u) = score (z.cols p u) + (if u = color a then 14 else 0) := by
    by_cases hu : u = color a
    · subst u; unfold cols Profit.addCard; rw [cd,cc,cb]
      rcases ra with r|r <;> simp [empty,score,r,rb,rc,rd]
    · unfold cols Profit.addCard; rw [cd,cc,cb]; simp [hu]
  simp_rw [term]
  simp [Finset.sum_add_distrib]


/-- Own-score guarantee over all pure replies, with the seat fixed. -/
def Guarantees (p : Bool) (π : Plan) (s : Bool → Starts) (n : ℕ) (b : Board) (v : ℤ) : Prop :=
  ∀ x y : Plan, (if p then y else x) = π →
    points b p + v ≤ points (play x y 2 s n b) p

private theorem test_reply (p : Bool) (π : Plan) :
    ∃ x y : Plan, (if p then y else x) = π ∧ Racing p x y := by
  let fast : Plan := fun _ => ⟨0,false,none⟩
  refine ⟨if p then fast else π, if p then π else fast, by cases p <;> rfl, ?_⟩
  intro i hi
  cases p <;> cases e : i.seat <;> simp [e,fast] at hi ⊢

theorem guarantee_upper (p : Bool) (π : Plan) (s : Bool → Starts) (n : ℕ)
    (b : Board) (v : ℤ) (hd : b.stock.length = 4) (h : ∀ k, locked (b.cols p k))
    (hv : Guarantees p π s n b v) : v ≤ 14 := by
  obtain ⟨x,y,he,race⟩ := test_reply p π
  have clock := race_clock x y 2 s p n b race (by intro e; simp [e] at hd)
  have bound := (upper x y s p n b h (by omega)).1
  have := hv x y he
  omega

/-- Without a playable wager, every plan securing 14 must open with 7
and draw from a pile, even if it was never designed as a fixed script. -/
theorem optimal_first (p : Bool) (π : Plan) (s : Bool → Starts) (n : ℕ) (b : Board)
    (ha : b.actor = p) (hd : b.stock.length = 4) (h : ∀ k, locked (b.cols p k))
    (hv : Guarantees p π s (n+1) b 14) :
    let m := π (view b s n)
    let a := b.hand p m.slot
    legal b m = true ∧ m.place = true ∧ m.source ≠ none ∧
    b.cols p (color a) = [] ∧ (rank a = 7 ∨ rank a = 0) ∧
    ((∀ i, let c := b.hand p i
           playable (b.cols p (color c)) c = true → rank c ≠ 0) → rank a = 7) := by
  obtain ⟨x,y,he,race⟩ := test_reply p π
  have need := necessary x y s p n b ha hd h race (hv x y he)
  have hm : chosen x y s n b = π (view b s n) := by rw [chosen,ha,he]
  dsimp only at need ⊢
  rw [hm] at need
  obtain ⟨_,_,ok,place,pile,empty,ranks',_⟩ := need
  exact ⟨ok,place,pile,empty,ranks',fun noWager =>
    ranks'.resolve_right (noWager _ (by simp [empty,playable]))⟩

/-- The greatest own-score guarantee is 14. The witness also preserves
or improves the margin whenever the other player's old columns are blocked.
This is a lower bound on the margin, not a characterization of its optimum. -/
theorem exact_gain (p : Bool) (s : Bool → Starts) (n : ℕ) (z : Board)
    (hn : n ≤ 400) (ha : z.actor = p) (hc : Consistent z (400-n))
    (hd : z.stock.length = 4) (ht : 3 ≤ piles z) (time : 7 ≤ n)
    (h : ∀ u, locked (z.cols p u))
    (i j k l : Fin 8) (a b c d : Card)
    (hi : z.hand p i = a) (hj : z.hand p j = b) (hk : z.hand p k = c) (hl : z.hand p l = d)
    (ra : rank a = 7 ∨ rank a = 0) (rb : rank b = 8) (rc : rank c = 9) (rd : rank d = 10)
    (cb : color b = color a) (cc : color c = color a) (cd : color d = color a)
    (empty : z.cols p (color a) = []) :
    IsGreatest {v : ℤ | ∃ π, Guarantees p π s n z v} 14 ∧
    ∃ π : Plan, Guarantees p π s n z 14 ∧
      ∀ x y : Plan, (if p then y else x) = π →
        let f := play x y 2 s n z
        points f p = points z p + 14 ∧
        ((∀ u, locked (z.cols (!p) u)) →
          points z p - points z (!p) ≤ points f p - points f (!p)) := by
  obtain ⟨π,follow,win⟩ := four p n i j k l a b c d ra rb rc rd cb cc cd
  have earn (x y : Plan) (he : (if p then y else x) = π) :=
    win x y s z he hn ha hc hi hj hk hl empty hd.ge (by unfold supply; omega) time
  have goal : Guarantees p π s n z 14 := fun x y he => (earn x y he).ge
  refine ⟨⟨⟨π,goal⟩,?_⟩,π,goal,?_⟩
  · rintro v ⟨σ,hv⟩
    exact guarantee_upper p σ s n z v hd h hv
  · intro x y he
    refine ⟨earn x y he,?_⟩
    intro opp
    have clock := replies p x y s n z hn hc [(i,a),(j,b),(k,c),(l,d)]
      (by rw [he,if_pos ha,Nat.add_zero]; exact follow)
    simp [ha,hd] at clock
    have limit := (upper x y s (!p) n z opp clock).1
    have := earn x y he
    omega

end LostCities.FourStock
