import LostCities.OpenConservation
import LostCities.Sequence
import Mathlib.Data.Fintype.Perm

/-! Leaf counts, with one edge per legal slot / play-or-discard / draw source.
The continuation cost allows all three rounds to be counted without assuming
that the second and third starters are independent coin flips. -/
noncomputable section
open scoped Classical
namespace LostCities.Tree
open Sequence OpenChoice LastTurn

def edge (b : Board) (r : Round) (t : Ply) (f : Board → ℕ) (m : Move) :=
  if legal b m then f (step b r t m) else 0

def fan (g : Move → ℕ) :=
  ∑ i : Fin 8, (g ⟨i,false,none⟩ + g ⟨i,true,none⟩ +
    ∑ c : Color, (g ⟨i,false,some c⟩ + g ⟨i,true,some c⟩))

def leaves (r : Round) (f : Board → ℕ) : ℕ → Board → ℕ
  | 0, b => f b
  | n+1, b => if b.stock.isEmpty then f b else
      fan (edge b r (turn n) (leaves r f n))

theorem first (d : Deal) (p : Bool) (past : Bool → History) (r : Round) :
    leaves r (fun _ => 1) 1 (deal d p past) = 16 := by
  have h : (deal d p past).stock.length = 44 := by simp [deal,Card]
  have l : (deal d p past).stock ≠ [] := by intro e; simp [e] at h
  have empty (c) : (deal d p past).pile c = [] := rfl
  have cols (a c) : (deal d p past).cols a c = [] := rfl
  simp [leaves,fan,edge,legal,empty,cols,playable,l]

theorem resources_exact (b : Board) (r : Round) (t : Ply) (m : Move)
    (hl : legal b m = true) :
    (step b r t m).stock.length + (if m.source.isSome then 0 else 1) = b.stock.length ∧
    supply (step b r t m) + (if m.place then 1 else 0) = supply b := by
  let c := b.hand b.actor m.slot
  let u := if m.place then b.pile else Function.update b.pile (color c) (c :: b.pile (color c))
  have add : (∑ i, (u i).length) + (if m.place then 1 else 0) = piles b + 1 := by
    unfold u piles
    split
    · rfl
    · have e := swap_sum List.length b.pile (color c) (c :: b.pile (color c))
      rw [List.length_cons] at e
      omega
  have live := draw_available b m hl
  unfold supply
  unfold piles at add ⊢
  cases src : m.source with
  | none =>
    have st : (step b r t m).stock = b.stock.tail := by simp [step,resolve_fixed b m hl,src,drawFrom]
    have pu : (step b r t m).pile = u := by simp only [step,resolve_fixed b m hl,src]; rfl
    simp only [drawFrom,src] at live
    have h := List.length_pos_of_ne_nil live
    simp only [st,pu,List.length_tail,Option.isSome_none,Bool.false_eq_true,↓reduceIte]
    omega
  | some k =>
    have st : (step b r t m).stock = b.stock := by simp [step,resolve_fixed b m hl,src]
    have pu : (step b r t m).pile = Function.update u k (b.pile k).tail := by
      simp only [step,resolve_fixed b m hl,src,drawFrom]; rfl
    have same : u k = b.pile k := by
      by_cases h : m.place = true
      · simp [u,h]
      have ne : k ≠ color c := by
        simp [legal,src,h] at hl
        exact hl.2
      simp [u,h,ne]
    simp only [drawFrom,src] at live
    have h := List.length_pos_of_ne_nil live
    have e := swap_sum List.length u k (b.pile k).tail
    rw [same,List.length_tail] at e
    simp only [st,pu,Option.isSome_some,↓reduceIte]
    omega

def weight (b : Board) := 2 ^ b.stock.length * 11 ^ supply b

def charge (m : Move) : ℕ :=
  (if m.source.isSome then 2 else 1) * (if m.place then 1 else 11)

theorem cost (b : Board) (r : Round) (t : Ply) (m : Move) (hl : legal b m = true) :
    22 * weight (step b r t m) = charge m * weight b := by
  obtain ⟨s,p⟩ := resources_exact b r t m hl
  unfold weight charge
  rw [← s,← p,pow_add,pow_add]
  cases m.place <;> cases m.source <;> norm_num <;> ring

def rate (b : Board) (m : Move) := if legal b m then charge m else 0

theorem budget (b : Board) : fan (rate b) ≤ 880 := by
  have bound (m : Move) : rate b m ≤ charge m := by unfold rate; split <;> simp
  calc
    _ ≤ ∑ _ : Fin 8, (110 : ℕ) := by
      apply Finset.sum_le_sum
      intro i _
      let k := color (b.hand b.actor i)
      have e : ∑ c : Color, (if c = k then 2 else 24 : ℕ) = 98 := by
        have eq (c : Color) : (if c = k then 2 else 24 : ℕ) + (if c = k then 22 else 0) = 24 := by
          split <;> decide
        have h := Finset.sum_congr (s₁ := Finset.univ) rfl (fun c _ => eq c)
        simp only [Finset.sum_add_distrib] at h
        simp [Color] at h
        omega
      rw [show (110:ℕ) = 11+1+98 by decide,← e]
      refine Nat.add_le_add (Nat.add_le_add (bound _) (bound _)) (Finset.sum_le_sum ?_)
      intro c _
      split
      · rename_i he
        subst c
        have z : rate b ⟨i,false,some k⟩ = 0 := by simp [rate,legal,k]
        rw [z,zero_add]
        exact bound _
      · exact Nat.add_le_add (bound _) (bound _)
    _ = _ := by simp

private theorem scale_fan (a : ℕ) (g : Move → ℕ) :
    a * fan g = fan (fun m => a * g m) := by simp only [fan,Finset.mul_sum,mul_add]

theorem fan_le {g h : Move → ℕ} (le : ∀ m, g m ≤ h m) : fan g ≤ fan h :=
  Finset.sum_le_sum fun _ _ => Nat.add_le_add (Nat.add_le_add (le _) (le _))
    (Finset.sum_le_sum fun _ _ => Nat.add_le_add (le _) (le _))

theorem upper (r : Round) (f : Board → ℕ) (u : ℕ) (cap : ∀ b, f b ≤ u)
    (n : ℕ) (b : Board) : leaves r f n b ≤ 40^n * weight b * u := by
  have base (b : Board) (k : ℕ) : f b ≤ 40^k * weight b * u :=
    (cap b).trans (Nat.le_mul_of_pos_left u (by unfold weight; positivity))
  induction n generalizing b with
  | zero => exact base b 0
  | succ n ih =>
    rw [leaves]
    split
    · exact base b _
    apply Nat.le_of_mul_le_mul_left _ (by decide : 0 < 22)
    rw [scale_fan]
    calc
      _ ≤ fan (fun m => (40^n * weight b * u) * rate b m) := by
        apply fan_le
        intro m
        unfold edge rate
        split
        · rename_i hl
          refine (Nat.mul_le_mul_left 22 (ih (step b r (turn n) m))).trans ?_
          rw [show 22 * (40^n * weight (step b r (turn n) m) * u) =
            40^n * (22 * weight (step b r (turn n) m)) * u by ring,cost b r _ _ hl]
          exact le_of_eq (by ring)
        · simp
      _ ≤ _ := by
        rw [← scale_fan,pow_succ]
        exact (Nat.mul_le_mul_left _ (budget b)).trans_eq (by ring)

end LostCities.Tree
