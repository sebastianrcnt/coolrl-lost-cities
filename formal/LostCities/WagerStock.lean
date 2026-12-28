import LostCities.WagerShape

/-! Exact own-score guarantees for five to eight stock cards. A generic
reserve of hand slots secures the optimum against arbitrary replies.
A rival who always draws stock witnesses the cost of deviating. -/
noncomputable section
namespace LostCities.WagerStock
open LastTurn Counts Budget
open OpenChoice (locked Extend)
open FourStock (Guarantees)

theorem threshold_bounds {D : ℕ} (lo : 5 ≤ D) (hi : D ≤ 8) :
    0 ≤ threshold D ∧ threshold D < ceiling D := by
  interval_cases D <;> decide

private theorem totals : ∀ d : Fin 9, ∀ i : Fin 6, 5 ≤ d.val → 1 ≤ i.val →
    allowance i.val (d.val-1) ≤ ceiling d.val ∧
    allowance i.val (d.val-2) ≤ threshold d.val := by decide

/-- With old columns blocked, beating the threshold requires every
placement and exactly one new expedition. -/
theorem upper (x y : Plan) (s : Bool → Starts) (p : Bool) (n : ℕ) (b : Board)
    (D : ℕ) (lo : 5 ≤ D) (hi : D ≤ 8)
    (h : ∀ k, locked (b.cols p k)) (ht : plays x y 2 s p n b ≤ D) :
    let d := play x y 2 s n b
    points d p ≤ points b p + ceiling D ∧
    (points b p + threshold D < points d p →
      opened d p = opened b p + 1 ∧ plays x y 2 s p n b = D) := by
  let d := play x y 2 s n b
  have hs := FourStock.locked_net x y s p n b h
  have ho := count_difference x y 2 s p n b
  have hf := opened_le_five d p
  dsimp only at hs ho ⊢
  obtain ⟨nonneg,lt⟩ := threshold_bounds lo hi
  by_cases hz : tally active b d p = 0
  · have := FourStock.zero_net b d p hz
    unfold d at *
    omega
  have hj : 1 ≤ opened d p - opened b p := by unfold d at *; omega
  obtain ⟨big,small⟩ := totals ⟨D,by omega⟩ ⟨opened d p - opened b p,by omega⟩ lo hj
  unfold d at *
  dsimp only at big small
  have bound := total_ceiling x y 2 s p n b (D-1) (by omega) (by omega)
  dsimp only at bound
  refine ⟨by omega,fun high => ?_⟩
  by_contra won
  have sub := total_ceiling x y 2 s p n b (D-2) (by omega) (by omega)
  dsimp only at sub
  omega

theorem extension_suffix {l z : List Card} {n : ℕ} (e : Extend n l z) :
    ∃ t, z = t ++ l := by
  induction e with
  | same => exact ⟨[],rfl⟩
  | @grow _ _ a _ _ _ ih =>
    obtain ⟨t,rfl⟩ := ih
    exact ⟨t ++ [a],by simp⟩

theorem single_fresh_score (b z : Board) (p : Bool) (k : Color)
    (he : b.cols p k = []) (hn : z.cols p k ≠ [])
    (ht : tally active b z p = 1) :
    net b z p = score (z.cols p k) := by
  rw [net,Finset.sum_eq_single k]
  · simp [fresh,he]
  · intro j _ ne
    have le : ∑ i ∈ ({j,k} : Finset Color), active (fresh b z p i) ≤ tally active b z p :=
      Finset.sum_le_sum_of_subset (Finset.subset_univ _)
    rw [Finset.sum_pair ne,ht] at le
    have one : active (fresh b z p k) = 1 := by simp [active,fresh,he,hn]
    by_cases empty : fresh b z p j = []
    · rw [empty]; rfl
    · have two : active (fresh b z p j) = 1 := by simp [active,empty]
      omega
  · simp

/-- Any score above the threshold against a racing opponent forces a
wager and a pile draw. Reaching the ceiling fixes all the subsequent ranks. -/
theorem necessary (x y : Plan) (s : Bool → Starts) (p : Bool) (n : ℕ) (b : Board)
    (D : ℕ) (lo : 5 ≤ D) (hi : D ≤ 8)
    (ha : b.actor = p) (hd : b.stock.length = D) (h : ∀ k, locked (b.cols p k))
    (race : Racing p x y)
    (high : points b p + threshold D < points (play x y 2 s (n+1) b) p) :
    let z := play x y 2 s (n+1) b
    let m := chosen x y s n b
    let a := b.hand p m.slot
    points z p ≤ points b p + ceiling D ∧ opened z p = opened b p + 1 ∧
    legal b m = true ∧ m.place = true ∧ m.source ≠ none ∧
    b.cols p (color a) = [] ∧ rank a = 0 ∧
    (points b p + ceiling D ≤ points z p →
      (z.cols p (color a)).map rank = (schedule D).reverse) := by
  have live : b.stock ≠ [] := by intro e; simp [e] at hd; omega
  have nempty : b.stock.isEmpty = false := by simp [live]
  have clock := race_clock x y 2 s p (n+1) b race live
  rw [hd,if_pos ha,Nat.add_zero] at clock
  obtain ⟨bound,eq⟩ := upper x y s p (n+1) b D lo hi h clock
  obtain ⟨ho,ht⟩ := eq (by omega)
  have hs := FourStock.locked_net x y s p (n+1) b h
  have count := count_difference x y 2 s p (n+1) b
  dsimp only at hs count ⊢
  refine ⟨by omega,ho,?_⟩
  let m := chosen x y s n b
  let d := go x y s n b
  let z := play x y 2 s n d
  have final : play x y 2 s (n+1) b = z := by rw [unfold_play,if_neg (by simp [nempty])]
  rw [final] at high hs count ho ⊢
  rw [plays,if_neg (by simp [nempty])] at ht
  change (if b.actor = p then 1 else 0) + plays x y 2 s p n d = D at ht
  rw [if_pos ha] at ht
  have next : plays x y 2 s p n d = D-1 := by omega
  have pile : (resolve b m).source ≠ none := by
    intro e
    have len : d.stock.length = D-1 := by
      change (step b 2 (turn n) m).stock.length = _
      simp [step,e,drawFrom,hd]
    have race' := race_clock x y 2 s p n d race (by intro e'; simp [e'] at len; omega)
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
    have ub := (upper x y s p n d D lo hi (by rw [same]; exact h) (by omega)).2
    have high' : points d p + threshold D < points z p := by omega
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
  have e := FourStock.extension x y s p n d (color a)
  rw [put,next] at e
  obtain ⟨l,hl⟩ := extension_suffix e
  change z.cols p (color a) = l ++ [a] at hl
  have hn : z.cols p (color a) ≠ [] := by rw [hl]; simp
  rw [single_fresh_score b z p _ he hn (by omega),hl] at hs
  have len := card_budget x y 2 s p (n+1) b
  have ordered := fresh_ordered x y 2 s p (n+1) b (color a)
  dsimp only at len
  rw [final] at len ordered
  have eqf : fresh b z p (color a) = l ++ [a] := by simp [fresh,he,hl]
  rw [eqf] at ordered
  have cap : (l ++ [a]).length ≤ D := by
    rw [← eqf]
    exact le_trans (Finset.single_le_sum (f := fun k => (fresh b z p k).length)
      (fun _ _ => Nat.zero_le _) (Finset.mem_univ (color a))) (len.trans clock)
  refine ⟨?_,fun eq' => ?_⟩
  · by_contra notBet
    have := without_wager lo hi ordered cap notBet
    omega
  · rw [hl]
    exact (forced_column lo hi ordered cap (by omega)).2

open Sequence Finish

/-- A reservation lists the hand slots in chronological order. The slots
must be distinct, including for repeated investments. -/
structure Reserved (b : Board) (p : Bool) (k : Color) (D : ℕ) (l : Script) : Prop where
  empty : b.cols p k = []
  distinct : (l.map Prod.fst).Nodup
  hand : ∀ e ∈ l, b.hand p e.1 = e.2
  colorEq : ∀ e ∈ l, color e.2 = k
  ranks : (l.map Prod.snd).map rank = schedule D

private theorem tail_ordered (l t : List Card) (h : Ordered (l ++ t)) : Ordered t := by
  induction l with
  | nil => exact h
  | cons _ _ ih => exact ih h.2

private theorem ready_aux (l : Script) (k : Color) (e : Color → List Card) (h : Hand)
    (distinct : (l.map Prod.fst).Nodup)
    (hand : ∀ a ∈ l, h a.1 = a.2) (colorEq : ∀ a ∈ l, color a.2 = k)
    (ordered : Ordered ((l.map Prod.snd).reverse ++ e k)) :
    Ready h e l (Function.update e k ((l.map Prod.snd).reverse ++ e k)) := by
  induction l generalizing e with
  | nil => simp; exact .nil _ _
  | cons a l ih =>
    obtain ⟨i,c⟩ := a
    have col : color c = k := colorEq (i,c) (by simp)
    simp only [List.map_cons,List.nodup_cons] at distinct
    simp only [List.map_cons,List.reverse_cons,List.append_assoc,
      List.singleton_append] at ordered ⊢
    refine .cons (hand (i,c) (by simp)) ?_ ?_ ?_
    · rw [col]
      exact (tail_ordered _ _ ordered).1
    · intro a ha eq
      apply distinct.1
      exact List.mem_map.mpr ⟨a,ha,eq⟩
    · have eq : Profit.addCard e c = Function.update e k (c :: e k) := by
        rw [Profit.addCard,col]
      have order : Ordered ((l.map Prod.snd).reverse ++ (Profit.addCard e c) k) := by
        rw [eq,Function.update_self]; exact ordered
      have next := ih (Profit.addCard e c) distinct.2
        (fun a ha => hand a (List.mem_cons_of_mem _ ha))
        (fun a ha => colorEq a (List.mem_cons_of_mem _ ha)) order
      rw [eq,Function.update_self,Function.update_idem] at next
      rw [eq]
      exact next

/-- One plan, independent of the hidden deal and the rival's moves,
completes all the reservations and adds exactly the ceiling. -/
theorem secure (p : Bool) (s : Bool → Starts) (n : ℕ) (b : Board) (D : ℕ)
    (lo : 5 ≤ D) (hi : D ≤ 8)
    (hn : n ≤ 400) (ha : b.actor = p) (hc : Consistent b (400-n))
    (hd : D ≤ b.stock.length) (ht : 2*D ≤ supply b + 1) (time : 2*D ≤ n+1)
    (k : Color) (l : Script) (reserve : Reserved b p k D l)
    (x y : Plan) (he : (if p then y else x) = line (400-n) l) :
    let z := play x y 2 s n b
    z.cols p = Function.update (b.cols p) k (l.map Prod.snd).reverse ∧
    points z p = points b p + ceiling D := by
  have len : l.length = D := by
    have eq := congrArg List.length reserve.ranks
    simpa only [List.length_map,(schedule_data lo hi).1] using eq
  obtain ⟨ordered,scoreEq⟩ := schedule_ok (l := (l.map Prod.snd).reverse)
    lo hi (by rw [List.map_reverse,reserve.ranks])
  have ready := ready_aux l k (b.cols p) (b.hand p) reserve.distinct reserve.hand
    reserve.colorEq (by rw [reserve.empty,List.append_nil]; exact ordered)
  rw [reserve.empty,List.append_nil] at ready
  have eq := finish_script p x y s _ n b _ hn ha hc ready
    (by rw [he]; exact follows _ _ _ (fun _ _ => rfl)) (by omega) (by omega) (by omega)
  refine ⟨eq,?_⟩
  unfold points
  rw [eq]
  have term (u : Color) :
      score (Function.update (b.cols p) k (l.map Prod.snd).reverse u) =
      score (b.cols p u) + (if u = k then ceiling D else 0) := by
    by_cases hu : u = k
    · subst u; simp [scoreEq,reserve.empty,show score [] = 0 from rfl]
    · simp [hu]
  simp_rw [term]
  simp [Finset.sum_add_distrib]

theorem stock_opponent (p : Bool) (π : Plan) :
    ∃ x y : Plan, (if p then y else x) = π ∧ Racing p x y := by
  let fast : Plan := fun _ => ⟨0,false,none⟩
  refine ⟨if p then fast else π, if p then π else fast, by cases p <;> rfl, ?_⟩
  intro i hi
  cases p <;> cases e : i.seat <;> simp [e,fast] at hi ⊢

theorem guarantee_upper (p : Bool) (π : Plan) (s : Bool → Starts) (n : ℕ)
    (b : Board) (v : ℤ) (D : ℕ) (lo : 5 ≤ D) (hi : D ≤ 8)
    (hd : b.stock.length = D) (h : ∀ k, locked (b.cols p k))
    (hv : Guarantees p π s n b v) : v ≤ ceiling D := by
  obtain ⟨x,y,he,race⟩ := stock_opponent p π
  have clock := race_clock x y 2 s p n b race (by intro e; simp [e] at hd; omega)
  have bound := (upper x y s p n b D lo hi h (by omega)).1
  have := hv x y he
  omega

/-- A plan guaranteeing more than 20, 28, 42 or 60 points (for 5, 6, 7
or 8 stock cards) must open with an investment and take a discard. -/
theorem first (p : Bool) (π : Plan) (s : Bool → Starts) (n : ℕ) (b : Board)
    (D : ℕ) (lo : 5 ≤ D) (hi : D ≤ 8)
    (ha : b.actor = p) (hd : b.stock.length = D) (h : ∀ k, locked (b.cols p k))
    (v : ℤ) (hv : Guarantees p π s (n+1) b v) (big : threshold D < v) :
    let m := π (view b s n)
    let a := b.hand p m.slot
    legal b m = true ∧ m.place = true ∧ m.source ≠ none ∧
    b.cols p (color a) = [] ∧ rank a = 0 := by
  obtain ⟨x,y,he,race⟩ := stock_opponent p π
  have need := necessary x y s p n b D lo hi ha hd h race (by have := hv x y he; omega)
  have hm : chosen x y s n b = π (view b s n) := by rw [chosen,ha,he]
  dsimp only at need ⊢
  rw [hm] at need
  obtain ⟨_,_,ok,place,pile,empty,bet,_⟩ := need
  exact ⟨ok,place,pile,empty,bet⟩

/-- The maximum guaranteed gain in own points. If the opponent is
also blocked, the same policy preserves or improves the score margin. -/
theorem exact_gain (p : Bool) (s : Bool → Starts) (n : ℕ) (b : Board)
    (D : ℕ) (lo : 5 ≤ D) (hi : D ≤ 8)
    (hn : n ≤ 400) (ha : b.actor = p) (hc : Consistent b (400-n))
    (hd : b.stock.length = D) (ht : D - 1 ≤ piles b) (time : 2*D ≤ n+1)
    (h : ∀ u, locked (b.cols p u)) (k : Color) (l : Script) (reserve : Reserved b p k D l) :
    IsGreatest {v : ℤ | ∃ π, Guarantees p π s n b v} (ceiling D) ∧
    Guarantees p (line (400-n) l) s n b (ceiling D) ∧
    ∀ x y : Plan, (if p then y else x) = line (400-n) l →
      let f := play x y 2 s n b
      points f p = points b p + ceiling D ∧
      ((∀ u, locked (b.cols (!p) u)) →
        points b p - points b (!p) ≤ points f p - points f (!p)) := by
  have earn (x y : Plan) (he : (if p then y else x) = line (400-n) l) :=
    (secure p s n b D lo hi hn ha hc hd.ge (by unfold supply; omega) time k l reserve x y he).2
  have goal : Guarantees p (line (400-n) l) s n b (ceiling D) := fun x y he => (earn x y he).ge
  refine ⟨⟨⟨_,goal⟩,?_⟩,goal,?_⟩
  · rintro v ⟨σ,hv⟩
    exact guarantee_upper p σ s n b v D lo hi hd h hv
  · intro x y he
    refine ⟨earn x y he,?_⟩
    intro opp
    have clock := replies p x y s n b hn hc l
      (by rw [he,if_pos ha,Nat.add_zero]; exact follows _ _ _ (fun _ _ => rfl))
    have len : l.length = D := by
      have eq := congrArg List.length reserve.ranks
      simpa only [List.length_map,(schedule_data lo hi).1] using eq
    rw [if_pos ha,len,hd] at clock
    have limit := (upper x y s (!p) n b D lo hi opp (by omega)).1
    have := earn x y he
    omega

end LostCities.WagerStock
