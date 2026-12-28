import LostCities.StockFork

/-! Exact price of requiring the same probability of placing an eight
on the two observations. Later decisions may depend on the board. -/
noncomputable section
open scoped Classical
namespace LostCities.StockFork
open LastTurn (view)
open Finish OpenChoice.Example Redundancy

def choose (a b : Plan) : Strategy :=
  ⟨_,(convex_stdSimplex ℝ Plan) (purePlan a).property (purePlan b).property
    (show (0:ℝ) ≤ 1/8 by norm_num) (show (0:ℝ) ≤ 7/8 by norm_num) (by norm_num)⟩

theorem avg_choose (a b : Plan) (g : Plan → ℝ) :
    avg (choose a b) g = (1/8) * g a + (7/8) * g b := by
  have hp (p : Plan) : avg (purePlan p) g = g p := by
    simp [avg,purePlan,Pi.single_apply]
  have h : avg (choose a b) g = (1/8) * avg (purePlan a) g + (7/8) * avg (purePlan b) g := by
    simp only [avg,choose,Pi.add_apply,Pi.smul_apply,smul_eq_mul,
      add_mul,mul_assoc,Finset.sum_add_distrib,Finset.mul_sum]
  rw [h,hp,hp]

def outcome (k : ℕ) (b : Board) (y x : Plan) : ℝ :=
  ((points (play y x 2 (starts k) 359 b) true - points b true : ℤ) : ℝ)

def freq (k : ℕ) (b : Board) (x : Strategy) := avg x (fun a => (price k b a : ℝ))

def feasible (k : ℕ) (r : ℝ) : Prop :=
  ∃ x y : Strategy, freq k (short k) x = freq k (long k) y ∧
    ∀ z, 7 - avg x (outcome k (short k) z) ≤ r ∧
         14 - avg y (outcome k (long k) z) ≤ r

theorem lower (k : ℕ) (hk : k ≤ 4) (r : ℝ) (h : feasible k r) : 7/8 ≤ r := by
  obtain ⟨x,y,eq,win⟩ := h
  obtain ⟨a,b⟩ := win Counts.stop
  have h := mixed k hk x y eq
  change 7 * (7 - avg x (outcome k (short k) Counts.stop)) +
    (14 - avg y (outcome k (long k) Counts.stop)) ≥ 7 at h
  linarith

theorem exact (k : ℕ) (hk : k ≤ 4) : IsLeast {r | feasible k r} (7/8) := by
  refine ⟨?_,fun r h => lower k hk r h⟩
  obtain ⟨a,fa,ha⟩ := Sequence.three true 359 1 2 3 9 10 11 rfl rfl rfl rfl rfl
  obtain ⟨b,fb,hb⟩ := Sequence.three_score true 359 0 2 3 8 10 11 (.inl rfl) rfl rfl rfl rfl
  obtain ⟨c,fc,hc⟩ := FourStock.four true 359 0 1 2 3 8 9 10 11
    (.inl rfl) rfl rfl rfl rfl rfl rfl
  have w : OpenChoice.Window (short k) := window k hk
  have seven : (short k).hand true 0 = 8 := (kept k 41 0 (by decide)).trans (sorted true 0)
  obtain ⟨act,cols,hand⟩ := cold k
  obtain ⟨deck,pile⟩ := room k hk
  have h : 3 ≤ Sequence.piles (short k) := w.reserve.trans
    (Finset.single_le_sum (f := fun i => ((short k).pile i).length)
      (fun _ _ => Nat.zero_le _) (Finset.mem_univ 0))
  have hs : 5 ≤ Sequence.supply (short k) := by unfold Sequence.supply; rw [w.stock]; omega
  have hl : 7 ≤ Sequence.supply (long k) := by unfold Sequence.supply; omega
  have v := (visit_inv (original k)).2
  have v' := (visit_inv (reached k)).2
  have empty : (long k).cols true 0 = [] := by rw [cols]; exact w.openable
  refine ⟨choose a b,choose a c,?_,?_⟩
  · rw [freq,freq,avg_choose,avg_choose]
    have eq (d : Board) : (view d (starts k) 358).ply.val = 400-359 := rfl
    simp only [price,choosesEight,fa.1 _ (eq _),fb.1 _ (eq _),fc.1 _ (eq _),
      Sequence.put,hand,seven,w.eight]
  · intro z
    have p := ha z a (starts k) _ rfl (by decide) w.mover v w.eight w.nine w.ten
      w.openable w.stock.ge hs (by decide)
    have q := hb z b (starts k) _ rfl (by decide) w.mover v seven w.nine w.ten
      w.openable w.stock.ge hs (by decide)
    have u := ha z a (starts k) (long k) rfl (by decide) act v' (hand ▸ w.eight)
      (hand ▸ w.nine) (hand ▸ w.ten) empty (by omega) (by omega) (by decide)
    have t := hc z c (starts k) (long k) rfl (by decide) act v' (hand ▸ seven)
      (hand ▸ w.eight) (hand ▸ w.nine) (hand ▸ w.ten) empty deck.ge hl (by decide)
    rw [avg_choose,avg_choose]
    simp only [outcome,p,q,u,t,if_neg (by decide : rank 8 ≠ 8),add_sub_cancel_left]
    norm_num

end LostCities.StockFork
