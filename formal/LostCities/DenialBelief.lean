import LostCities.DenialPoor

/-! A two-deal prior at a common information state. The row player
uses one policy, and the rival can also implement both counterplays
with a single policy that checks its own private hand. -/
noncomputable section
open scoped Classical
namespace LostCities.Denial.Hidden
open LastTurn Counts Finish Sequence Budget Redundancy

def counter : Plan := fun i => if i.hand 7 = 23 then respond i else stop i

private theorem same_poor (x : Plan) (n : ℕ) (b : Board) (hand : b.hand true 7 ≠ 23) :
    play x counter 2 sp n b = play x stop 2 sp n b := by
  induction n generalizing b with
  | zero => rfl
  | succ n ih =>
    have eq : go x counter sp n b = go x stop sp n b := by
      unfold go chosen
      split
      · rename_i ha
        simp only [counter,view,ha,if_neg hand]
      · rfl
    have keep : (go x stop sp n b).hand true 7 ≠ 23 := by
      unfold go chosen
      cases ha : b.actor with
      | false => simpa [step,ha]
      | true =>
        have fixed : resolve b (stop (view b sp n)) = dump 0 := by
          unfold resolve; split <;> rfl
        simp only [step,ha,↓reduceIte,fixed,Function.update_self]
        simpa [dump]
    rw [unfold_play,unfold_play x stop,eq,ih _ keep]

private theorem later_stop (i : Info) (hi : 46 ≤ i.ply.val) : respond i = stop i := by
  have a : i.ply.val ≠ 43 := by omega
  have b : i.ply.val ≠ 45 := by omega
  simp [respond,exploit,line,a,b,stop,dump]

private theorem keep_slot (i : Info) (hi : i.ply.val < 45) :
    (respond i).slot ≠ 7 ∨
    ((proxy i).stock.length = 1 ∧ (respond i).source = none) := by
  unfold respond
  split
  · rename_i h
    right
    exact ⟨h.2,by simp [close,line,h.1,put,draw]⟩
  · left
    simp only [exploit,line]
    split
    · simp [put]
    · simp [show i.ply.val ≠ 45 by omega,dump]

private theorem same_rich (x : Plan) (n : ℕ) (b : Board)
    (hn : n ≤ 358) (hc : Consistent b (400-n))
    (held : 355 ≤ n → b.stock ≠ [] → b.hand true 7 = 23) :
    play x counter 2 sr n b = play x respond 2 sr n b := by
  induction n generalizing b with
  | zero => rfl
  | succ n ih =>
    rw [unfold_play,unfold_play x respond]
    split
    · rfl
    rename_i notEmpty
    have live : b.stock ≠ [] := by simpa using notEmpty
    have time : (turn n).val = 399-n := Nat.mod_eq_of_lt (by omega)
    have he : (turn n).val = 400-(n+1) := by omega
    have seen : Consistent b (turn n).val := by rwa [he]
    have eq : go x counter sr n b = go x respond sr n b := by
      unfold go chosen
      split
      · rename_i ha
        have act : counter (view b sr n) = respond (view b sr n) := by
          unfold counter
          by_cases first : 355 ≤ n+1
          · exact if_pos (by simp [view,ha,held first live])
          · rw [later_stop _ (by change 46 ≤ (turn n).val; omega),ite_self]
        rw [act]
      · rfl
    rw [eq]
    apply ih _ (by omega)
    · rw [show 400-n = (turn n).val+1 by omega]
      exact Finish.next _ _ _ seen
    intro earlier active
    have old := held (by omega) live
    unfold go chosen at active ⊢
    by_cases ha : b.actor = true
    · rw [if_pos ha] at active ⊢
      have early : (view b sr n).ply.val < 45 := by change (turn n).val < 45; omega
      rcases keep_slot (view b sr n) early with slot | ⟨stock,src⟩
      · have ne : 7 ≠ (resolve b (respond (view b sr n))).slot := by
          unfold resolve; split <;> exact Ne.symm slot
        simp only [step,ha,Function.update_self,Function.update_of_ne ne,old]
      · rw [(same b sr n seen).2.2.2.2] at stock
        exact (active (stock_empty b stock.le _ src _)).elim
    · simp [step,Function.update_of_ne (Ne.symm ha),old]

theorem single_counter (x : Plan) :
    play x counter 2 sr 358 rich = play x respond 2 sr 358 rich ∧
    play x counter 2 sp 358 poor = play x stop 2 sp 358 poor := by
  refine ⟨same_rich x _ _ le_rfl rich_ok.history (fun _ _ => rich_ok.c10),same_poor x _ _ ?_⟩
  rw [hands_pair.2.2.2]
  decide


/-- p is the prior mass on the deal where the rival holds 9 and 10.
This conditional two-deal model makes no posterior claim for the full game. -/
def payoff (p : ℝ) (x y : Plan) :=
  p * (diff rich sr x y : ℝ) + (1-p) * (diff poor sp x y : ℝ)

def quick (p : ℝ) := 22 - 20*p
def patient (p : ℝ) := 31 - 38*p

theorem break_even (p : ℝ) :
    (quick p < patient p ↔ p < 1/2) ∧
    (quick p = patient p ↔ p = 1/2) ∧
    (patient p < quick p ↔ 1/2 < p) := by
  unfold quick patient
  refine ⟨⟨?_,?_⟩,⟨?_,?_⟩,⟨?_,?_⟩⟩ <;> intro eq <;> linarith

theorem lower (p : ℝ) (lo : 0 ≤ p) (hi : p ≤ 1) (y : Plan) :
    quick p ≤ payoff p fast y ∧ patient p ≤ payoff p slow y := by
  have q : (2 : ℝ) ≤ diff rich sr fast y := by
    have le : 2 ≤ diff rich sr fast y := by
      unfold diff own
      have := fast_earns rich rich_ok sr y
      omega
    exact_mod_cast le
  have a : (-7 : ℝ) ≤ diff rich sr slow y := by
    have le : -7 ≤ diff rich sr slow y := by
      unfold diff own
      have := slow_earns rich rich_ok sr y
      omega
    exact_mod_cast le
  have q' : (22 : ℝ) ≤ diff poor sp fast y := by exact_mod_cast (poor_lower y).1
  have a' : (31 : ℝ) ≤ diff poor sp slow y := by exact_mod_cast (poor_lower y).2
  unfold quick patient payoff
  constructor
  · linarith [mul_le_mul_of_nonneg_left q lo,mul_le_mul_of_nonneg_left q' (sub_nonneg.mpr hi)]
  · linarith [mul_le_mul_of_nonneg_left a lo,mul_le_mul_of_nonneg_left a' (sub_nonneg.mpr hi)]

theorem reduction (p : ℝ) (x : Plan) :
    payoff p x counter =
    p * (diff rich sr x respond : ℝ) + (1-p) * (diff poor sp x stop : ℝ) := by
  unfold payoff diff own
  rw [(single_counter x).1,(single_counter x).2]

private theorem caps (x : Plan) :
    if delay rich sr x then
      (diff rich sr x respond : ℝ) ≤ -7 ∧ (diff poor sp x stop : ℝ) ≤ 31
    else
      (diff rich sr x respond : ℝ) ≤ 2 ∧ (diff poor sp x stop : ℝ) ≤ 22 := by
  have h := response rich rich_ok sr x
  dsimp only at h
  have low := poor_upper x
  split
  · rename_i hit
    rw [if_pos hit] at h low
    have le : diff rich sr x respond ≤ -7 := by unfold diff own; omega
    exact ⟨by exact_mod_cast le,by exact_mod_cast low⟩
  · rename_i miss
    rw [if_neg miss] at low
    exact ⟨by exact_mod_cast (limits rich rich_ok sr x).2.1,by exact_mod_cast low⟩

theorem upper (p : ℝ) (lo : 0 ≤ p) (hi : p ≤ 1) (x : Plan) :
    payoff p x counter ≤ if delay rich sr x then patient p else quick p := by
  rw [reduction]
  unfold patient quick
  have ends := caps x
  split at ends
  · rename_i hit
    rw [if_pos hit]
    linarith [mul_le_mul_of_nonneg_left ends.1 lo,
      mul_le_mul_of_nonneg_left ends.2 (sub_nonneg.mpr hi)]
  · rename_i miss
    rw [if_neg miss]
    linarith [mul_le_mul_of_nonneg_left ends.1 lo,
      mul_le_mul_of_nonneg_left ends.2 (sub_nonneg.mpr hi)]

theorem saddle (p : ℝ) (lo : 0 ≤ p) (hi : p ≤ 1) :
    let x := if p ≤ 1/2 then slow else fast
    (∀ a, payoff p a counter ≤ max (quick p) (patient p)) ∧
    (∀ y, max (quick p) (patient p) ≤ payoff p x y) := by
  refine ⟨fun a => (upper p lo hi a).trans ?_,?_⟩
  · split <;> simp
  · intro y
    split
    · rename_i small
      rw [max_eq_right (show quick p ≤ patient p by unfold quick patient; linarith)]
      exact (lower p lo hi y).2
    · rename_i big
      rw [max_eq_left (show patient p ≤ quick p by unfold quick patient; linarith)]
      exact (lower p lo hi y).1


theorem same_choice (x : Plan) (c : Card) (pile : Bool) :
    Chooses poor sp x c pile ↔ Chooses rich sr x c pile := by
  unfold Chooses
  rw [← same_view]
  have legalEq (m : Move) : legal poor m = legal rich m := by
    rw [← legal_public poor sp 357 poor_hc,← same_view,legal_public rich sr 357 rich_ok.history]
  have held (b : Board) : (alter b).hand false = b.hand false := by
    funext i; simp [alter,alterHand]
  have poorHand : poor.hand false = rich.hand false := held rich
  simp only [legalEq,poorHand]

private theorem poor_tight (x : Plan) (le : (31 : ℝ) ≤ diff poor sp x stop) :
    Chooses rich sr x 10 true := by
  have reached : (31 : ℤ) ≤ diff poor sp x stop := by exact_mod_cast le
  rw [diff,poor_stop] at reached
  have race : Racing false x stop := by
    intro i hi
    cases e : i.seat <;> simp [e,stop] at hi ⊢
  apply (same_choice x 10 true).mp
  exact (racing_limit poor poor_visible sp x stop race).2.1 (by omega)

theorem forced (p : ℝ) (lo : 0 ≤ p) (hi : p ≤ 1) (x : Plan)
    (opt : max (quick p) (patient p) ≤ payoff p x counter) :
    (p ≤ 1/2 ∧ Chooses rich sr x 10 true) ∨
    (1/2 ≤ p ∧ Chooses rich sr x 11 false) := by
  have le := upper p lo hi x
  have bounds := caps x
  have q := (le_max_left _ _).trans opt
  have a := (le_max_right _ _).trans opt
  split at bounds
  · rename_i hit
    rw [if_pos hit] at le
    have small : p ≤ 1/2 := by unfold quick patient at *; linarith
    refine .inl ⟨small,poor_tight x ?_⟩
    by_contra! bad
    rw [reduction] at a
    unfold patient at a
    linarith [mul_le_mul_of_nonneg_left bounds.1 lo,
      mul_lt_mul_of_pos_left bad (show 0 < 1-p by linarith)]
  · rename_i miss
    rw [if_neg miss] at le
    have big : 1/2 ≤ p := by unfold quick patient at *; linarith
    refine .inr ⟨big,take_ten rich rich_ok sr x ?_⟩
    have top : (2 : ℝ) ≤ diff rich sr x respond := by
      by_contra! bad
      rw [reduction] at q
      unfold quick at q
      linarith [mul_lt_mul_of_pos_left bad (show 0 < p by linarith),
        mul_le_mul_of_nonneg_left bounds.2 (sub_nonneg.mpr hi)]
    exact_mod_cast top

end LostCities.Denial.Hidden
