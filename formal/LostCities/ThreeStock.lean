import LostCities.FourStock

/-! Exact maximin in own points with three stock cards. For the margin,
a separate condition limits the opponent's score. -/
noncomputable section
namespace LostCities.ThreeStock
open LastTurn Counts OpenChoice

structure Window (b : Board) (n : ℕ) (i j k : Fin 8) (a d c : Card) : Prop where
  actor : b.actor = true
  history : Finish.Consistent b (400-n)
  clock : 5 ≤ n
  bound : n ≤ 400
  deck : b.stock.length = 3
  piles : 2 ≤ Sequence.piles b
  eight : b.hand true i = a
  nine : b.hand true j = d
  ten : b.hand true k = c
  ra : rank a = 8
  rd : rank d = 9
  rc : rank c = 10
  cd : color d = color a
  cc : color c = color a
  empty : b.cols true (color a) = []
  frozen : ∀ q, locked (b.cols true q)

theorem upper (b : Board) (s : Bool → Starts) (n : ℕ) (x : Plan)
    (ha : b.actor = true) (hd : b.stock.length = 3) (hl : ∀ q, locked (b.cols true q)) :
    points (play stop x 2 s (n+1) b) true ≤ points b true + 7 ∧
    result s (n+1) b x stop ≤ lead b + 7 := by
  have h := stock_upper b s x n ha hd hl
  have bound := (allowance_bounds b (x (view b s n))).2
  have eq : points (play stop x 2 s (n+1) b) false = points b false := by
    apply Finset.sum_congr rfl
    intro q _
    exact congrArg score (extend_play x s q b (n+1)).2
  unfold result lead at *
  omega

/-- The same policy works across all compatible hidden states. The
opponent need not know the three cards to enforce the reverse bound. -/
theorem saddle (n : ℕ) (i j k : Fin 8) (a d c : Card)
    (ra : rank a = 8) (rd : rank d = 9) (rc : rank c = 10)
    (cd : color d = color a) (cc : color c = color a) :
    ∃ plan : Plan, ∀ (b : Board) (s : Bool → Starts), Window b n i j k a d c →
    (∀ y, points (play y plan 2 s n b) true = points b true + 7) ∧
    (∀ x, points (play stop x 2 s n b) true ≤ points b true + 7) := by
  obtain ⟨plan,_,h⟩ := Sequence.three true n i j k a d c ra rd rc cd cc
  refine ⟨plan,?_⟩
  intro b s w
  constructor
  · intro y
    exact h y plan s b rfl w.bound w.actor w.history w.eight w.nine w.ten w.empty
      w.deck.ge (by unfold Sequence.supply; rw [w.deck]; have := w.piles; omega) w.clock
  · intro x
    cases n with
    | zero => have := w.clock; omega
    | succ n => exact (upper b s n x w.actor w.deck w.frozen).1

theorem rival_extension (x y : Plan) (s : Bool → Starts) (n : ℕ) (b : Board) (q : Color) :
    Extend (Budget.plays y x 2 s false n b) (b.cols false q)
      ((play y x 2 s n b).cols false q) :=
  FourStock.extension y x s false n b q

/-- Only two rival replies fit before the round limit. -/
def Harmless (b : Board) (n : ℕ) : Prop :=
  n ≤ 5 ∧ ∀ q, locked (b.cols false q)

theorem rival_cap (s : Bool → Starts) (b : Board) (n : ℕ) (x y : Plan)
    (ha : b.actor = true) (h : Harmless b n) :
    points (play y x 2 s n b) false ≤ points b false := by
  apply Finset.sum_le_sum
  intro q _
  have e := rival_extension x y s n b q
  obtain ⟨time,h⟩ := h
  apply two_bound (h q)
  apply e.mono
  have cap := Budget.clock_bound y x 2 s false n b
  simp [ha] at cap
  omega

/-- Score margin saddle, with explicit assumptions on the rival. -/
theorem margin_saddle (n : ℕ) (i j k : Fin 8) (a d c : Card)
    (ra : rank a = 8) (rd : rank d = 9) (rc : rank c = 10)
    (cd : color d = color a) (cc : color c = color a) :
    ∃ plan : Plan, ∀ (b : Board) (s : Bool → Starts), Window b n i j k a d c →
    Harmless b n →
    (∀ y, lead b + 7 ≤ result s n b plan y) ∧
    (∀ x, result s n b x stop ≤ lead b + 7) := by
  obtain ⟨plan,h⟩ := saddle n i j k a d c ra rd rc cd cc
  refine ⟨plan,?_⟩
  intro b s w hh
  constructor
  · intro y
    have h1 := (h b s w).1 y
    have h2 := rival_cap s b n plan y w.actor hh
    unfold result lead
    omega
  · intro x
    cases n with
    | zero => have := w.clock; omega
    | succ n => exact (upper b s n x w.actor w.deck w.frozen).2

theorem own_mandatory {b : Board} {n : ℕ} {i j k : Fin 8} {a d c : Card}
    (w : Window b (n+1) i j k a d c) (s : Bool → Starts) (x : Plan)
    (secure : ∀ y, points b true + 7 ≤ points (play y x 2 s (n+1) b) true) :
    let m := x (view b s n)
    legal b m = true ∧ m.source ≠ none ∧ m.place = true ∧ rank (b.hand true m.slot) = 8 ∧
      opened (step b 2 (turn n) m) true = opened b true + 1 := by
  apply optimal_first b s x n w.actor w.deck w.frozen
  have eq : points (play stop x 2 s (n+1) b) false = points b false := by
    apply Finset.sum_congr rfl
    intro q _
    exact congrArg score (extend_play x s q b (n+1)).2
  have := secure stop
  unfold result lead
  omega

theorem mandatory {b : Board} {n : ℕ} {i j k : Fin 8} {a d c : Card}
    (w : Window b (n+1) i j k a d c) (s : Bool → Starts) (x : Plan)
    (secure : ∀ y, lead b + 7 ≤ result s (n+1) b x y) :
    let m := x (view b s n)
    legal b m = true ∧ m.source ≠ none ∧ m.place = true ∧ rank (b.hand true m.slot) = 8 ∧
      opened (step b 2 (turn n) m) true = opened b true + 1 :=
  optimal_first b s x n w.actor w.deck w.frozen (secure stop)


/-- Three or fewer replies after a position with no expandable columns.
In order to score seven the rival must already have an eight. -/
def ceiling (b : Board) : ℤ := if ∃ j, rank (b.hand false j) = 8 then 7 else 6

theorem rival_three (s : Bool → Starts) (b : Board) (n : ℕ) (x y : Plan)
    (ha : b.actor = false) (hl : ∀ q, locked (b.cols false q))
    (time : Budget.plays y x 2 s false n b ≤ 3) :
    points (play y x 2 s n b) false ≤ points b false + ceiling b := by
  have pos : 0 ≤ ceiling b := by unfold ceiling; split <;> decide
  cases n with
  | zero => exact le_add_of_nonneg_right pos
  | succ n =>
    rw [unfold_play]
    by_cases dead : b.stock.isEmpty = true
    · rw [if_pos dead]; exact le_add_of_nonneg_right pos
    rw [if_neg dead]
    rw [Budget.plays,if_neg dead] at time
    let m := chosen y x s n b
    let t := turn n
    let z := step b 2 t m
    let a := b.hand false (resolve b m).slot
    change (if b.actor = false then 1 else 0) + Budget.plays y x 2 s false n z ≤ 3 at time
    rw [if_pos ha] at time
    have cap : Budget.plays y x 2 s false n z ≤ 2 := by omega
    have eq : ceiling b = ∑ i : Color, if i = color a then ceiling b else 0 := by simp
    unfold points
    rw [eq,← Finset.sum_add_distrib]
    apply Finset.sum_le_sum
    intro q _
    have e := (rival_extension x y s n z q).mono cap
    by_cases hq : (resolve b m).place = true ∧ color a = q
    · obtain ⟨hp,rfl⟩ := hq
      rw [if_pos rfl]
      have live : b.stock ≠ [] := by simpa using dead
      have ok := (Bool.and_eq_true_iff.mp (resolve_legal b m live)).1
      simp only [hp,ha,Bool.not_true,Bool.false_or] at ok
      have up : z.cols false (color a) = a :: b.cols false (color a) := by
        simp [z,step,ha,hp,a]
      rw [up] at e
      refine (three_bound (hl _) ok e).trans (by
        apply add_le_add_right
        unfold ceiling
        split
        · rename_i hr
          rw [if_pos ⟨_,hr⟩]
        · split <;> decide)
    · have same : z.cols false q = b.cols false q := by
        by_cases hp : (resolve b m).place = true
        · have ne : q ≠ color a := by intro e; exact hq ⟨hp,e.symm⟩
          unfold a at ne
          simp [z,step,ha,hp,ne]
        · simp [z,step,hp]
      rw [same] at e
      exact (two_bound (hl q) e).trans (le_add_of_nonneg_right (by split <;> omega))

theorem first_skip (s : Bool → Starts) (b : Board) (n : ℕ) (x y : Plan)
    (ha : b.actor = true) (hl : ∀ q, locked (b.cols false q))
    (time : Budget.plays y x 2 s false n b ≤ 3) :
    points (play y x 2 s n b) false ≤ points b false + ceiling b := by
  have pos : 0 ≤ ceiling b := by unfold ceiling; split <;> decide
  cases n with
  | zero => exact le_add_of_nonneg_right pos
  | succ n =>
    rw [unfold_play]
    by_cases dead : b.stock.isEmpty = true
    · rw [if_pos dead]; exact le_add_of_nonneg_right pos
    rw [if_neg dead]
    rw [Budget.plays,if_neg dead] at time
    let m := chosen y x s n b
    let z := step b 2 (turn n) m
    change (if b.actor = false then 1 else 0) + Budget.plays y x 2 s false n z ≤ 3 at time
    have eq : z.cols false = b.cols false := by
      have e := unchanged_other b (turn n) m
      rw [ha] at e
      exact e
    have hc : ceiling z = ceiling b := by simp [ceiling,z,step,ha]
    have hz := rival_three s z n x y (by simp [z,step,ha]) (by rw [eq]; exact hl) (by omega)
    unfold points at *
    rw [eq,hc] at hz
    exact hz


/-- No clock constraint beyond five available plies. The mover need not
know which cards the rival has. No loss in margin even if they have an
eight, a strict margin gain if they have none. Own old columns may be live. -/
theorem safe_triple (n : ℕ) (i j k : Fin 8) (a d c : Card)
    (ra : rank a = 8) (rd : rank d = 9) (rc : rank c = 10)
    (cd : color d = color a) (cc : color c = color a) :
    ∃ plan : Plan, ∀ (b : Board) (s : Bool → Starts) (y : Plan),
    n ≤ 400 → b.actor = true → Finish.Consistent b (400-n) →
    b.hand true i = a → b.hand true j = d → b.hand true k = c →
    b.cols true (color a) = [] → b.stock.length = 3 → 2 ≤ Sequence.piles b → 5 ≤ n →
    (∀ q, locked (b.cols false q)) →
    points (play y plan 2 s n b) true = points b true + 7 ∧
    Budget.plays y plan 2 s false n b ≤ 3 ∧
    lead b ≤ result s n b plan y ∧
    ((∀ u, rank (b.hand false u) ≠ 8) → lead b + 1 ≤ result s n b plan y) := by
  obtain ⟨plan,hf,h⟩ := Sequence.three true n i j k a d c ra rd rc cd cc
  refine ⟨plan,?_⟩
  intro b s y hn ha hc hi hj hk empty hd ht clock hl
  have own := h y plan s b rfl hn ha hc hi hj hk empty hd.ge
    (by unfold Sequence.supply; omega) clock
  have turns := Sequence.replies true y plan s n b hn hc [(i,a),(j,d),(k,c)]
    (by simpa [ha] using hf)
  simp only [ha,↓reduceIte,hd,List.length_cons,List.length_nil,Bool.not_true] at turns
  have time : Budget.plays y plan 2 s false n b ≤ 3 := turns
  have foe := first_skip s b n plan y ha hl time
  refine ⟨own,time,?_,?_⟩
  · have : ceiling b ≤ 7 := by unfold ceiling; split <;> decide
    unfold result lead
    omega
  · intro absent
    have : ceiling b = 6 := if_neg (by simpa only [not_exists] using absent)
    unfold result lead
    omega

end LostCities.ThreeStock
