import LostCities.OnPath

/-! At the same clock and score with the same hand, columns and legal
actions, an opponent's draw source can reverse the correct opening rank.
Here optimality means maximising one's own guaranteed points. -/
noncomputable section
namespace LostCities.StockFork
open LastTurn (view turn chosen go dump)
open Finish OpenChoice.Example

def take : Move := ⟨7,false,some 0⟩
def alter (k : ℕ) := Cut.splice 360 (fun _ _ => take) (prefixPlan k)
def long (k : ℕ) := step (board k 40) 2 40 take
def short (k : ℕ) := board k 41

theorem prior (k : ℕ) : pre (alter k) (alter k) sample = earlier k := by
  unfold pre alter earlier
  rw [Cut.before _ _ _ _ _ _ _ 1 (by decide),Cut.before _ _ _ _ _ _ _ 0 (by decide)]
  rfl

theorem shared (k t : ℕ) (ht : t ≤ 40) :
    Visit (alter k) (alter k) sample (400-t) (board k t) := by
  induction t with
  | zero =>
    have eq : beginFinal sample (pre (alter k) (alter k) sample) = board k 0 := by
      rw [prior,beginFinal,tied,if_pos rfl]
      rfl
    rw [← eq]
    exact .first
  | succ t ih =>
    have h := ih (by omega)
    rw [show 400-t = 400-(t+1)+1 by omega] at h
    have len := deck_length k t
    have more := h.more (live k t (by omega)) (by intro e;unfold EndsHere at e;omega)
    have time : turn (400 - (t+1)) = (⟨t % 400,Nat.mod_lt _ (by decide)⟩ : Ply) := by
      unfold turn; congr 2; omega
    have he : (turn (400 - (t+1))).val = t := by
      rw [time]; exact Nat.mod_eq_of_lt (by omega)
    have choice : ∀ s, chosen (alter k) (alter k) s (400-(t+1)) (board k t) =
        prefixMove k t := by
      intro s
      simp only [chosen,view,alter,Cut.splice,prefixPlan,he,ite_self,↓reduceIte,
        true_and,if_neg (show ¬ 400-360 ≤ t by omega)]
    unfold go at more
    rw [choice,time] at more
    exact more

theorem reached (k : ℕ) : Visit (alter k) (alter k) sample 359 (long k) := by
  have h : Visit (alter k) (alter k) sample (359+1) (board k 40) := shared k 40 le_rfl
  have len := deck_length k 40
  have more := h.more (live k 40 (by decide)) (by intro e; unfold EndsHere at e; omega)
  have choice (s) : chosen (alter k) (alter k) s 359 (board k 40) = take := by
    rw [chosen,ite_self,alter,Cut.splice,if_pos ⟨rfl,by change 40 ≤ (turn 359).val; decide⟩]
  unfold go at more
  rw [choice] at more
  exact more

theorem original (k : ℕ) : Visit (prefixPlan k) (prefixPlan k) sample 359 (short k) :=
  reachable k 41 le_rfl

theorem source (k : ℕ) (hk : k ≤ 4) :
    legal (board k 40) take = true ∧
    (long k).pile = Function.update (short k).pile 0 ((short k).pile 0).tail ∧
    (short k).pile 4 ≠ [] := by
  have c : (board k 40).hand (board k 40).actor 7 = 48 :=
    recent k 38 hk (by decide) (by decide)
  have p : (short k).pile = Function.update (board k 40).pile 4
      (48 :: (board k 40).pile 4) := by
    change (board k (40+1)).pile = _
    rw [push k 40 hk (by decide) (by decide)]
    rw [show shuffle ⟨14+40,by decide⟩ = 48 from rfl,show color 48 = 4 from rfl]
  have h : 3 ≤ ((short k).pile 0).length := (piles k hk).1
  rw [p,Function.update_of_ne (by decide : (0 : Color) ≠ 4)] at h
  have live : (board k 40).pile 0 ≠ [] := List.length_pos_iff.mp (by omega)
  have ok : legal (board k 40) take = true := by
    simp [legal,take,c,live,show color 48 = 4 from rfl]
  refine ⟨ok,?_,by simp [p]⟩
  simp only [long,step,resolve_fixed _ _ ok]
  simp only [take,c,show color 48 = 4 from rfl,
    drawFrom,Bool.false_eq_true,↓reduceIte,p,Function.update_of_ne (by decide : (0 : Color) ≠ 4)]


theorem cold (k : ℕ) :
    (long k).actor = true ∧ (long k).cols = (short k).cols ∧
    (long k).hand true = (short k).hand true := by
  have act : (board k 40).actor = false := (clock k 40).1
  have eq : short k = step (board k 40) 2 40 (dump 7) := by
    change board k (40+1) = _
    rw [board,discard_phase k 40 (by decide)]
    rfl
  rw [eq]
  have skip : (resolve (board k 40) take).place = false := by unfold resolve;split <;> rfl
  have skip' : (resolve (board k 40) (dump 7)).place = false := by unfold resolve;split <;> rfl
  simp [long,step,act,skip,skip']

theorem room (k : ℕ) (hk : k ≤ 4) :
    (long k).stock.length = 4 ∧ 3 ≤ Sequence.piles (long k) := by
  obtain ⟨ok,e,ne⟩ := source k hk
  have h : 3 ≤ ((short k).pile 0).length := (piles k hk).1
  constructor
  · simp only [long,step,resolve_fixed _ _ ok]
    exact deck_length k 40
  · have bound : ∑ i : Color, ((if i = 0 then 2 else 0) + (if i = 4 then 1 else 0 : ℕ)) = 3 := by
      simp [Finset.sum_add_distrib]
    rw [← bound]
    apply Finset.sum_le_sum
    intro i _
    rw [e]
    by_cases first : i = 0
    · subst i; simp; omega
    by_cases last : i = 4
    · subst i; simpa using List.length_pos_iff.mpr ne
    simp [first,last]

theorem indistinguishable (k : ℕ) (hk : k ≤ 4) :
    (long k).hand true = (short k).hand true ∧
    (long k).cols = (short k).cols ∧
    Counts.opened (long k) true = k ∧
    ∀ a, legal (long k) a = legal (short k) a := by
  obtain ⟨act,cols,hand⟩ := cold k
  have ht : (short k).actor = true := (window k hk).mover
  have sc : (short k).stock ≠ [] := live k 41 (by decide)
  have lc : (long k).stock ≠ [] := List.length_pos_iff.mp (by rw [(room k hk).1]; decide)
  have eq (i : Color) : ((long k).pile i).isEmpty = ((short k).pile i).isEmpty := by
    rw [(source k hk).2.1]
    by_cases e : i = 0
    · subst i; rw [Function.update_self]
      have h : 3 ≤ ((short k).pile 0).length := (piles k hk).1
      apply Bool.eq_iff_iff.mpr
      simp only [List.isEmpty_iff_length_eq_zero,List.length_tail]
      omega
    · rw [Function.update_of_ne e]
  refine ⟨hand,cols,?_,?_⟩
  · unfold Counts.opened; rw [cols]; exact count k hk
  · intro a
    have he : (long k).stock.isEmpty = (short k).stock.isEmpty := by
      apply Bool.eq_iff_iff.mpr; simp [lc,sc]
    cases h : a.source <;> simp [legal,h,act,ht,hand,cols,he,eq]

def starts (k : ℕ) := setup (prefixPlan k) (prefixPlan k) sample
def gain (k : ℕ) (b : Board) (x : Plan) :=
  points (play Counts.stop x 2 (starts k) 359 b) true - points b true

theorem four_value (k : ℕ) (hk : k ≤ 4) :
    IsGreatest {v : ℤ | ∃ π, FourStock.Guarantees true π (starts k) 359 (long k) v} 14 := by
  obtain ⟨ha,cols,hand⟩ := cold k
  have seven : (short k).hand true 0 = 8 := (kept k 41 0 (by decide)).trans (sorted true 0)
  have w : OpenChoice.Window (short k) := window k hk
  refine (FourStock.exact_gain true (starts k) 359 (long k) (by decide) ha
    (visit_inv (reached k)).2 (room k hk).1 (room k hk).2 (by decide)
    (by rw [cols]; exact frozen k hk) 0 1 2 3 8 9 10 11
    (hand ▸ seven) (hand ▸ w.eight) (hand ▸ w.nine) (hand ▸ w.ten)
    (.inl rfl) rfl rfl rfl rfl rfl rfl ?_).1
  rw [cols]; exact w.openable

theorem three_value (k : ℕ) (hk : k ≤ 4) :
    IsGreatest {v : ℤ | ∃ π, FourStock.Guarantees true π (starts k) 359 (short k) v} 7 := by
  have w : OpenChoice.Window (short k) := window k hk
  constructor
  · obtain ⟨plan,_,win⟩ := Sequence.three true 359 1 2 3 9 10 11 rfl rfl rfl rfl rfl
    refine ⟨plan,?_⟩
    intro x y he
    have h : 3 ≤ Sequence.piles (short k) := w.reserve.trans
      (Finset.single_le_sum (f := fun i => ((short k).pile i).length)
        (fun _ _ => Nat.zero_le _) (Finset.mem_univ 0))
    exact (win x y (starts k) _ he (by decide) w.mover (visit_inv (original k)).2
      w.eight w.nine w.ten w.openable w.stock.ge
      (by unfold Sequence.supply; rw [w.stock]; omega) (by decide)).ge
  · rintro v ⟨x,h⟩
    have le := (ThreeStock.upper _ (starts k) 358 x w.mover w.stock (frozen k hk)).1
    have lo := h Counts.stop x rfl
    exact le_of_add_le_add_left (lo.trans le)


def choosesEight (k : ℕ) (b : Board) (x : Plan) :=
  let m := x (view b (starts k) 358)
  m.place = true ∧ rank (b.hand true m.slot) = 8

open scoped Classical
def price (k : ℕ) (b : Board) (x : Plan) : ℤ := if choosesEight k b x then 1 else 0

theorem short_limit (k : ℕ) (hk : k ≤ 4) (x : Plan) :
    gain k (short k) x ≤ 6 + price k (short k) x := by
  have w : OpenChoice.Window (short k) := window k hk
  have cap := (ThreeStock.upper (short k) (starts k) 358 x w.mover w.stock (frozen k hk)).1
  have hl : OpenChoice.result (starts k) 359 (short k) x Counts.stop =
      OpenChoice.lead (short k) + gain k (short k) x := by
    have ho : points (play Counts.stop x 2 (starts k) 359 (short k)) false =
        points (short k) false := by
      apply Finset.sum_congr rfl
      intro q _
      exact congrArg score (OpenChoice.extend_play x (starts k) q (short k) 359).2
    unfold OpenChoice.result OpenChoice.lead gain; omega
  unfold price
  split
  · change points (play Counts.stop x 2 (starts k) 359 (short k)) true ≤ _ at cap
    unfold gain; omega
  · rename_i miss
    by_contra! bad
    have e := OpenChoice.optimal_first (short k) (starts k) x 358 w.mover w.stock
      (frozen k hk) (by rw [hl]; omega)
    exact miss ⟨e.2.2.1,e.2.2.2.1⟩

theorem long_limit (k : ℕ) (hk : k ≤ 4) (x : Plan) :
    gain k (long k) x ≤ 14 - 7 * price k (long k) x := by
  obtain ⟨ha,cols,_⟩ := cold k
  have lock : ∀ q, OpenChoice.locked ((long k).cols true q) := by rw [cols]; exact frozen k hk
  have deck := (room k hk).1
  have race : Budget.Racing true Counts.stop x := by
    intro i hi; rw [if_neg hi]; rfl
  have le := Budget.race_clock Counts.stop x 2 (starts k) true 359 (long k) race
    (by intro e; simp [e] at deck)
  have cap := (FourStock.upper Counts.stop x (starts k) true 359 (long k) lock (by omega)).1
  unfold gain price
  split
  · rename_i hit
    have bound := FourStock.first_eight Counts.stop x (starts k) true 358 (long k) ha
      deck lock race (by simp only [chosen,ha,↓reduceIte]; exact hit.2)
    rw [show 358+1 = 359 from rfl] at bound
    omega
  · omega

/-- Even the draw-stock/discard-only reply is enough to separate
two strategies with identical rank-eight probabilities. -/
theorem regret (k : ℕ) (hk : k ≤ 4) (x y : Plan)
    (same : price k (short k) x = price k (long k) y) :
    1 ≤ (7 - gain k (short k) x) + (14 - gain k (long k) y) := by
  have := short_limit k hk x
  have := long_limit k hk y
  have : 0 ≤ price k (long k) y := by unfold price; split <;> decide
  omega

theorem conflict (k : ℕ) (hk : k ≤ 4) (x y : Plan)
    (hx : FourStock.Guarantees true x (starts k) 359 (short k) 7)
    (hy : FourStock.Guarantees true y (starts k) 359 (long k) 14) :
    x (view (short k) (starts k) 358) ≠ y (view (long k) (starts k) 358) := by
  intro same
  have he : price k (short k) x = price k (long k) y := by
    unfold price choosesEight
    dsimp only
    rw [same,(cold k).2.2]
  have bad := regret k hk x y he
  have := hx Counts.stop x rfl
  have := hy Counts.stop y rfl
  unfold gain at bad
  omega

open Redundancy

theorem mixed (k : ℕ) (hk : k ≤ 4) (x y : Strategy)
    (same : avg x (fun a => (price k (short k) a : ℝ)) =
            avg y (fun a => (price k (long k) a : ℝ))) :
    7 * (7 - avg x (fun a => (gain k (short k) a : ℝ))) +
    (14 - avg y (fun a => (gain k (long k) a : ℝ))) ≥ 7 := by
  have hu := avg_mono x (f := fun a => (gain k (short k) a : ℝ))
    (g := fun a => 6 + (price k (short k) a : ℝ))
    (fun a => by dsimp only; exact_mod_cast short_limit k hk a)
  have hv := avg_mono y (f := fun a => (gain k (long k) a : ℝ))
    (g := fun a => 14 - 7 * (price k (long k) a : ℝ))
    (fun a => by dsimp only; exact_mod_cast long_limit k hk a)
  have h6 := OpenChoice.constant x 6
  have h14 := OpenChoice.constant y 14
  have scale (f : Plan → ℝ) : avg y (fun a => 7 * f a) = 7 * avg y f := by
    unfold avg
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl (fun _ _ => mul_left_comm _ _ _)
  have scale' := scale (fun a => (price k (long k) a : ℝ))
  simp only [avg,mul_add,mul_sub,Finset.sum_add_distrib,Finset.sum_sub_distrib] at *
  linarith only [hu,hv,h6,h14,same,scale']

end LostCities.StockFork
