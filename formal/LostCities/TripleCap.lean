import LostCities.Triple
import LostCities.OpenConservation

/-! Competition for ranks at the minimum number of turns. A color with
two break-even triples can contribute at most five points in total. -/
namespace LostCities.Budget.Triple
open Counts Finish

/-- The surplus above a floor of four is 1+2+3+4+5+6 per color.
No claim about hidden-card probabilities is used. -/
def surplus (i : Color) (c : Card) := if color c = i then rank c - 4 else 0

private theorem quota (i : Color) : (∑ c, surplus i c) = 21 := by
  rw [← List.sum_ofFn]
  fin_cases i <;> decide

structure Supply (b : Board) : Prop where
  fits : ∀ p i, ∀ c ∈ b.cols p i, color c = i
  conserved : ∀ i, OpenChoice.total (surplus i) b = 21

theorem Supply.step_ok {b : Board} (h : Supply b) (r : Round) (t : Ply) (m : Move)
    (live : b.stock ≠ []) : Supply (step b r t m) := by
  refine ⟨?_,fun i => (OpenChoice.step_total _ b r t m live).trans (h.conserved i)⟩
  intro p i c
  simp only [step]
  split
  · by_cases hp : p = b.actor
    · subst p
      rw [Function.update_self]
      by_cases hi : i = color (b.hand b.actor (resolve b m).slot)
      · subst i
        rw [Function.update_self]
        intro mem
        rcases List.mem_cons.mp mem with rfl | mem
        · rfl
        · exact h.fits _ _ _ mem
      · rw [Function.update_of_ne hi]
        exact h.fits _ _ _
    · rw [Function.update_of_ne hp]; exact h.fits _ _ _
  · exact h.fits _ _ _

theorem Supply.play_ok {b : Board} (h : Supply b) (x y : Plan) (r : Round)
    (s : Bool → Starts) (n : ℕ) : Supply (play x y r s n b) := by
  induction n generalizing b with
  | zero => exact h
  | succ n ih =>
    rw [play]
    split
    · exact h
    rename_i live
    exact ih (h.step_ok _ _ _ (by simpa using live))

theorem Supply.visited {b : Board} {x y : Plan} {ω : Chance} {n : ℕ}
    (h : Visit x y ω n b) : Supply b := by
  induction h with
  | first =>
    exact ⟨fun _ _ _ e => False.elim (List.not_mem_nil e),
      fun i => (OpenChoice.deal_total _ _ _ _).trans (quota i)⟩
  | more _ live _ ih => exact ih.step_ok _ _ _ live

private theorem surplus_le {d : Board} (h : Supply d) (b : Board) (i : Color) :
    OpenChoice.worth (surplus i) (fresh b d false i) +
      OpenChoice.worth (surplus i) (fresh b d true i) ≤ 21 := by
  have bound (p) : OpenChoice.worth (surplus i) (fresh b d p i) ≤
      OpenChoice.rowsWorth (surplus i) (d.cols p) := by
    unfold fresh
    split
    · exact Finset.single_le_sum (f := fun j => OpenChoice.worth (surplus i) (d.cols p j))
        (fun j _ => Nat.zero_le _) (Finset.mem_univ i)
    · exact Nat.zero_le _
  have he := h.conserved i
  simp only [OpenChoice.total,OpenChoice.tableWorth,Fintype.sum_bool] at he
  have h₁ := bound false
  have h₂ := bound true
  omega

private theorem worth_cap (i : Color) {l : List Card} (h : ∀ c ∈ l, color c = i) :
    (l.map rank).sum ≤ 4*l.length + OpenChoice.worth (surplus i) l := by
  induction l with
  | nil => exact Nat.zero_le _
  | cons a l ih =>
    have ha := h a (by simp)
    have hl := ih (fun c hc => h c (by simp [hc]))
    have he : OpenChoice.worth (surplus i) (a::l) =
        (rank a - 4) + OpenChoice.worth (surplus i) l := by
      simp [OpenChoice.worth,surplus,ha]
    rw [he,List.length_cons,List.map_cons,List.sum_cons]
    omega

/-- A wager cannot improve a three-card expedition. The other two numbers
sum to at most 20, even if one ignores uniqueness. -/
theorem three_score {l : List Card} (h : l.length = 3) :
    score l + 20 ≤ ((l.map rank).sum : ℤ) := by
  have rank_le (c : Card) : rank c ≤ 10 := by unfold rank; split <;> omega
  match l with
  | [a,b,c] =>
    have := rank_le a
    have := rank_le b
    have := rank_le c
    by_cases ha : rank a = 0 <;> by_cases hb : rank b = 0 <;>
      by_cases hc : rank c = 0 <;> simp [score,ha,hb,hc] <;> omega
  | [] | [_] | [_,_] | _::_::_::_::_ => simp at h

theorem three_shared {d : Board} (h : Supply d) (b : Board) (i : Color)
    (hl : (fresh b d false i).length = 3) (hr : (fresh b d true i).length = 3) :
    score (fresh b d false i) + score (fresh b d true i) ≤ 5 := by
  have fit (p) : ∀ c ∈ fresh b d p i, color c = i := by
    unfold fresh
    split
    · exact h.fits p i
    · simp
  have h₁ := worth_cap i (fit false)
  have h₂ := worth_cap i (fit true)
  have hw := surplus_le h b i
  have hl' := three_score hl
  have hr' := three_score hr
  omega

def simultaneousCount (b d : Board) :=
  tally active b d false + tally active b d true

def together (b d : Board) (i : Color) : ℕ :=
  active (fresh b d false i) * active (fresh b d true i)

def overlap (b d : Board) : ℕ := ∑ i, together b d i

private theorem minimum {l : List Card} (h : Ordered l) (hr : red l = 0) :
    3 * active l ≤ l.length := by
  by_cases empty : l = []
  · simp [empty,active]
  rw [active,if_neg empty]
  have nonneg : 0 ≤ score l := by unfold red at hr; split at hr <;> omega
  by_contra! short
  have pos := List.length_pos_iff.mpr empty
  have cap := column_ceiling h (by omega)
  have req : l.length = 1 ∨ l.length = 2 := by omega
  rcases req with len|len <;> rw [len] at cap <;> simp [ceiling] at cap <;> omega

/-- With no losing expedition and the minimum card count, every new
expedition consists of exactly three cards. -/
theorem exact_cards (x y : Plan) (r : Round) (s : Bool → Starts) (p : Bool)
    (n : ℕ) (b : Board)
    (hr : tally red b (play x y r s n b) p = 0)
    (ht : tally List.length b (play x y r s n b) p ≤ 3 * tally active b (play x y r s n b) p)
    (i : Color) (placed : fresh b (play x y r s n b) p i ≠ []) :
    (fresh b (play x y r s n b) p i).length = 3 := by
  let d := play x y r s n b
  have low (j) : 3 * active (fresh b d p j) ≤ (fresh b d p j).length := by
    apply minimum (fresh_ordered x y r s p n b j)
    exact Finset.sum_eq_zero_iff_of_nonneg (fun _ _ => Nat.zero_le _) |>.mp hr j (Finset.mem_univ j)
  have budget : tally List.length b d p ≤ 3 * tally active b d p := ht
  have he : active (fresh b d p i) = 1 := if_neg placed
  have h₀ := low i
  change (fresh b d p i).length = 3
  by_contra bad
  refine (not_lt.mpr budget) ?_
  rw [tally,tally,Finset.mul_sum]
  exact Finset.sum_lt_sum (fun j _ => low j) ⟨i,Finset.mem_univ i,by omega⟩

theorem exact_length (x y : Plan) (r : Round) (s : Bool → Starts) (p : Bool)
    (n : ℕ) (b : Board)
    (hr : tally red b (play x y r s n b) p = 0)
    (ht : plays x y r s p n b ≤ 3 * tally active b (play x y r s n b) p)
    (i : Color) (placed : fresh b (play x y r s n b) p i ≠ []) :
    (fresh b (play x y r s n b) p i).length = 3 :=
  exact_cards x y r s p n b hr ((card_budget x y r s p n b).trans ht) i placed

private theorem pair_envelope {b d : Board} (h : Supply d)
    (short : ∀ p i, fresh b d p i ≠ [] → (fresh b d p i).length = 3)
    (ord : ∀ p i, Ordered (fresh b d p i)) (i : Color) :
    let l := fresh b d false i
    let r := fresh b d true i
    score l + score r + 9 * (together b d i : ℤ) ≤
      7 * ((active l : ℤ) + (active r : ℤ)) := by
  have cap (p) (ne : fresh b d p i ≠ []) : score (fresh b d p i) ≤ 7 := by
    have len := short p i ne
    have hm := column_ceiling (ord p i) (by omega)
    rw [len] at hm; exact hm
  dsimp only [together]
  by_cases a : fresh b d false i = []
  · by_cases z : fresh b d true i = []
    · rw [a,z]; decide
    · have hi := cap true z
      simp only [a,active,if_neg z,↓reduceIte,show score [] = 0 from rfl]
      omega
  · by_cases z : fresh b d true i = []
    · have hi := cap false a
      simp only [z,active,if_neg a,↓reduceIte,show score [] = 0 from rfl]
      omega
    have both := three_shared h b i (short false i a) (short true i z)
    simp only [active,if_neg a,if_neg z]
    omega

theorem overlap_floor (b d : Board) :
    simultaneousCount b d ≤ 5 + overlap b d := by
  unfold simultaneousCount tally overlap
  conv_rhs =>
    lhs
    rw [← show (∑ _ : Color, (1 : ℕ)) = 5 by simp [Color]]
  rw [← Finset.sum_add_distrib,← Finset.sum_add_distrib]
  apply Finset.sum_le_sum
  intro i _
  unfold together active
  split_ifs <;> decide

theorem point_bound {b d : Board} (h : Supply d)
    (short : ∀ p i, fresh b d p i ≠ [] → (fresh b d p i).length = 3)
    (ord : ∀ p i, Ordered (fresh b d p i)) :
    let m := (simultaneousCount b d : ℤ)
    let v := net b d false + net b d true
    v + 9 * (overlap b d : ℤ) ≤ 7*m ∧ v ≤ min (7*m) (45 - 2*m) := by
  have h₁ : net b d false + net b d true + 9 * (overlap b d : ℤ) ≤
      7 * (simultaneousCount b d : ℤ) := by
    unfold net overlap simultaneousCount tally
    simp only [Nat.cast_sum,Nat.cast_add,← Finset.sum_add_distrib,Finset.mul_sum]
    exact Finset.sum_le_sum fun i _ => pair_envelope h short ord i
  have h₂ := overlap_floor b d
  exact ⟨h₁,by omega⟩

/-- m counts the two players' new expeditions, counting a shared color
twice. In the minimum-turn regime, joint score peaks at most at 35 for
m=5, then the upper bound drops two points per extra expedition. -/
theorem joint_cap {x y : Plan} {ω : Chance} {n : ℕ} {b : Board}
    (h : Visit x y ω n b)
    (hr : ∀ p, tally red b (play x y 2 (setup x y ω) n b) p = 0)
    (ht : ∀ p, plays x y 2 (setup x y ω) p n b ≤
      3 * tally active b (play x y 2 (setup x y ω) n b) p) :
    let d := play x y 2 (setup x y ω) n b
    let m := (simultaneousCount b d : ℤ)
    let v := net b d false + net b d true
    v + 9 * (overlap b d : ℤ) ≤ 7*m ∧ v ≤ min (7*m) (45 - 2*m) :=
  point_bound ((Supply.visited h).play_ok _ _ _ _ _)
    (fun p => exact_length x y _ _ p n b (hr p) (ht p))
    (fun p i => fresh_ordered x y _ _ p n b i)

/-- Both players need exactly five profitable or break-even colors, with
at most fifteen decisions each from an empty board. -/
theorem five_cap {x y : Plan} {ω : Chance} {n : ℕ} {b : Board}
    (h : Visit x y ω n b)
    (empty : ∀ p, opened b p = 0)
    (five : ∀ p, opened (play x y 2 (setup x y ω) n b) p = 5)
    (hr : ∀ p, tally red b (play x y 2 (setup x y ω) n b) p = 0)
    (ht : ∀ p, plays x y 2 (setup x y ω) p n b ≤ 15) :
    let d := play x y 2 (setup x y ω) n b
    points d false + points d true ≤ 25 ∧ min (points d false) (points d true) ≤ 12 := by
  let d := play x y 2 (setup x y ω) n b
  have eq (p) : tally active b d p = 5 := by
    have he : tally active b d p + opened b p = opened d p :=
      count_difference x y _ _ p n b
    rw [empty,add_zero,five] at he
    exact he
  have total : simultaneousCount b d = 10 := by rw [simultaneousCount,eq,eq]
  have scores (p) : net b d p = points d p := by
    simp [net,points,fresh,opened_zero p b (empty p)]
  have t (p) : plays x y 2 (setup x y ω) p n b ≤ 3*tally active b d p := by
    rw [eq]; exact ht p
  have hi := (joint_cap h hr t).2
  change net b d false + net b d true ≤ min (7*(simultaneousCount b d : ℤ))
    (45-2*(simultaneousCount b d : ℤ)) at hi
  rw [scores,scores,total] at hi
  change points d false + points d true ≤ 25 ∧ min (points d false) (points d true) ≤ 12
  omega

/-- Both the joint score and the smaller of the two scores attain the
preceding upper bounds on the same deal under ordinary stock draws. -/
theorem five_tight :
    ∃ b, Visit (plan 5) (plan 5) shuffle (clock 15) b ∧ b.stock.length = 30 ∧
      (∀ p, opened b p = 0 ∧ plays (plan 5) (plan 5) 2 (starts 5 5) p (clock 15) b = 15) ∧
      let d := play (plan 5) (plan 5) 2 (starts 5 5) (clock 15) b
      (∀ p, opened d p = 5 ∧ tally red b d p = 0) ∧
      points d false + points d true = 25 ∧ min (points d false) (points d true) = 12 := by
  obtain ⟨b,z,hv,he,h⟩ := prefix_at common 5 5 15 (by decide)
  have t (p) : 15 = 3*(target 5 5 p).val := by cases p <;> rfl
  refine ⟨b,hv (by decide),by rw [z.deck,stock_length common _ z.size],?_,?_⟩
  · intro p
    have hc := congrArg Position.cols (h p (t p).ge)
    change b.cols p = fun _ => [] at hc
    exact ⟨by simp [opened,hc],(remaining common 5 5 z p (t p).le).1⟩
  · dsimp only
    change play (plan 5) (plan 5) 2 (starts 5 5) (clock 15) b = last 5 5 at he
    rw [he]
    refine ⟨fun p => ?_,by rw [perfect_split.1,perfect_split.2];decide⟩
    have cnt : opened (last 5 5) p = 5 := by
      rw [(simultaneous 5 5 p).1]; cases p <;> rfl
    refine ⟨cnt,?_⟩
    unfold tally
    apply Finset.sum_eq_zero
    intro i _
    have ne : (last 5 5).cols p i ≠ [] := by
      have c := colors 5 5 p i
      rw [if_pos (by cases p <;> exact i.isLt)] at c
      exact List.length_pos_iff.mp (by omega)
    have pos := ((simultaneous 5 5 p).2 i ne).2.1
    unfold fresh
    split
    · exact if_neg (by omega)
    · rfl

end LostCities.Budget.Triple
