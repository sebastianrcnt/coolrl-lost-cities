import LostCities.TreeLower

noncomputable section
open scoped Classical
namespace LostCities.Tree
open LastTurn Sequence

theorem late (r : Round) (f : Board → ℕ) (l : ℕ) (floor : ∀ b, l ≤ f b)
    (n : ℕ) (b : Board) (ok : Clean b) (one : b.stock.length = 1) :
    30^n * l * credit b ≤ 5 * leaves r f n b := by
  induction n generalizing b with
  | zero =>
    simp only [leaves,pow_zero,one_mul]
    rw [mul_comm]
    exact Nat.mul_le_mul (by unfold credit; split <;> decide) (floor b)
  | succ n ih =>
    have live : b.stock ≠ [] := by intro e; simp [e] at one
    rw [leaves,if_neg (by simpa using live),pow_succ]
    let g := edge b r (turn n) (leaves r f n)
    have each (i j) : 30^n * l * fee b r (turn n) i j ≤ 5 * g ⟨i,false,some j⟩ := by
      let m : Move := ⟨i,false,some j⟩
      change 30^n * l * edge b r (turn n) credit m ≤ 5 * edge b r (turn n) (leaves r f n) m
      unfold edge
      split
      · rename_i hl
        have st := (resources_exact b r (turn n) m hl).1
        have e : (step b r (turn n) m).stock.length = 1 := by simpa [m,one] using st
        exact ih _ (preserve ok _ _ live _ hl rfl) e
      · simp
    calc
      _ = 30^n * l * (30 * credit b) := by ring
      _ ≤ 30^n * l * (∑ i, ∑ j, fee b r (turn n) i j) :=
        Nat.mul_le_mul_left _ (flow ok one r _)
      _ ≤ 5 * (∑ i : Fin 8, ∑ j : Color, g ⟨i,false,some j⟩) := by
        simp only [Finset.mul_sum]
        exact Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => each i j
      _ ≤ _ := by
        apply Nat.mul_le_mul_left
        apply Finset.sum_le_sum
        intro i _
        exact le_trans (Finset.sum_le_sum fun j _ => Nat.le_add_right _ _)
          (Nat.le_add_left _ _)

theorem early (r : Round) (f : Board → ℕ) (l : ℕ) (floor : ∀ b, l ≤ f b)
    (n a : ℕ) (b : Board) (ok : Clean b) (stock : b.stock.length = a + 1) :
    8^a * 30^n * l * 4 ≤ 5 * leaves r f (n+a) b := by
  induction a generalizing b with
  | zero =>
    rw [pow_zero,one_mul]
    exact le_trans (Nat.mul_le_mul_left _ (show 4 ≤ credit b by unfold credit; split <;> decide))
      (late r f l floor n b ok stock)
  | succ a ih =>
    have live : b.stock ≠ [] := by intro e; simp [e] at stock
    rw [Nat.add_succ n a,leaves,if_neg (by simpa using live)]
    let g := edge b r (turn (n+a)) (leaves r f (n+a))
    have each (i) : 8^a * 30^n * l * 4 ≤ 5 * g ⟨i,false,none⟩ := by
      let m : Move := ⟨i,false,none⟩
      have hl : legal b m = true := by simp [legal,m,live]
      have st := (resources_exact b r (turn (n+a)) m hl).1
      unfold g edge
      rw [if_pos hl]
      apply ih _ (preserve ok _ _ live m hl rfl)
      simpa [m,stock] using st
    calc
      _ = ∑ _ : Fin 8, 8^a * 30^n * l * 4 := by simp [pow_succ]; ring
      _ ≤ 5 * (∑ i : Fin 8, g ⟨i,false,none⟩) := by
        rw [Finset.mul_sum]
        exact Finset.sum_le_sum fun i _ => each i
      _ ≤ _ := Nat.mul_le_mul_left _ (Finset.sum_le_sum fun i _ =>
        le_trans (Nat.le_add_right _ _) (Nat.le_add_right _ _))

def L : ℕ := 8^43 * 30^357 * 4 / 5
def U : ℕ := 40^400 * 22^44

set_option exponentiation.threshold 500 in
theorem round_bounds (r : Round) (d : Deal) (p : Bool) (past : Bool → History)
    (f : Board → ℕ) (l u : ℕ) (bounds : ∀ b, l ≤ f b ∧ f b ≤ u) :
    L*l ≤ leaves r f 400 (deal d p past) ∧ leaves r f 400 (deal d p past) ≤ U*u := by
  let b := deal d p past
  have ok := initial d p past
  have st : b.stock.length = 44 := by simp [b,deal,Card]
  constructor
  · have low := early r f l (fun v => (bounds v).1) 357 43 b ok st
    have e : 8^43 * 30^357 * l * 4 = 5 * (L*l) := by
      rw [← mul_assoc,show 5 * L = 8^43 * 30^357 * 4 by decide]
      ring
    rw [e] at low
    exact Nat.le_of_mul_le_mul_left low (by decide)
  · have high := upper r f u (fun v => (bounds v).2) 400 b
    have w : weight b = 22^44 := by
      unfold weight
      rw [st,show supply b = 44 from ok.size,← mul_pow]
      rfl
    rw [w] at high
    exact high

end LostCities.Tree
