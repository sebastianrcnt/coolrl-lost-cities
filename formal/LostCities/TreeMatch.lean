import LostCities.TreeLeaves
import Mathlib.Data.Fintype.Powerset
import Mathlib.Data.Fintype.Sigma

/-! Uniform bounds for any deal indexing, in particular all permutations
or one representative per two unordered hands and ordered stock. -/
noncomputable section
open scoped Classical
namespace LostCities.Tree

abbrev Eight (α : Type) := {s : Finset α // s.card = 8}
abbrev Rest (a : Eight Card) := {c : Card // c ∉ a.val}
abbrev Pack := Σ a : Eight Card, Eight (Rest a) × Equiv.Perm (Fin 44)

def deals : ℕ := Nat.choose 60 8 * Nat.choose 52 8 * Nat.factorial 44

theorem pack_count : Fintype.card Pack = deals := by
  have rem (a : Eight Card) : Fintype.card (Rest a) = 52 := by
    unfold Rest
    rw [Fintype.card_subtype_compl]
    simp [Card,a.property]
  rw [Fintype.card_sigma]
  simp only [Fintype.card_prod, Eight,Fintype.card_finset_len,rem,Fintype.card_perm,
    Fintype.card_fin,Finset.sum_const,Finset.card_univ,smul_eq_mul,Card,deals]
  ring

theorem permutations : Fintype.card Deal = deals * Nat.factorial 8 ^ 2 := by
  rw [Fintype.card_perm,Fintype.card_fin]
  decide +kernel

def startCount (m : ℤ) (g : Bool → ℕ) :=
  if m = 0 then g false + g true else g (decide (m < 0))

variable {D : Type} [Fintype D] (decode : D → Deal)

def series : List Round → ℤ → (Bool → History) → ℕ
  | [], _, _ => 1
  | r :: rs, m, past =>
    ∑ d : D, startCount m fun p =>
      leaves r (fun b => series rs (m + points b false - points b true) b.past)
        400 (deal (decode d) p past)

theorem ongoing (rs : List Round) (m : ℤ) (past : Bool → History) :
    (Fintype.card D * L)^rs.length ≤ series decode rs m past ∧
    series decode rs m past ≤ (2 * Fintype.card D * U)^rs.length := by
  induction rs generalizing m past with
  | nil => simp [series]
  | cons r rs ih =>
    let l := (Fintype.card D * L)^rs.length
    let u := (2 * Fintype.card D * U)^rs.length
    let f := fun b => series decode rs (m + points b false - points b true) b.past
    let g := fun d p => leaves r f 400 (deal (decode d) p past)
    have single (d p) : L*l ≤ g d p ∧ g d p ≤ U*u :=
      round_bounds r _ _ _ f l u (fun b => ih _ _)
    have each (d) : L*l ≤ startCount m (g d) ∧ startCount m (g d) ≤ 2*(U*u) := by
      unfold startCount
      split
      · have a := single d false
        have b := single d true
        omega
      · have a := single d (decide (m < 0))
        omega
    rw [series,List.length_cons,pow_succ,pow_succ]
    constructor
    · calc
        _ = ∑ _ : D, L*l := by rw [Finset.sum_const,Finset.card_univ,smul_eq_mul]; unfold l; ring
        _ ≤ _ := Finset.sum_le_sum fun d _ => (each d).1
    · calc
        _ ≤ ∑ _ : D, 2*(U*u) := Finset.sum_le_sum fun d _ => (each d).2
        _ = _ := by rw [Finset.sum_const,Finset.card_univ,smul_eq_mul]; unfold u; ring

def games := series decode [0,1,2] 0 (fun _ _ _ => none)

theorem three :
    2 * (Fintype.card D * L)^3 ≤ games decode ∧ games decode ≤ (2 * Fintype.card D * U)^3 := by
  refine ⟨?_,(ongoing decode [0,1,2] 0 _).2⟩
  let l := (Fintype.card D * L)^2
  let u := (2 * Fintype.card D * U)^2
  let f := fun b => series decode [1,2] (0 + points b false - points b true) b.past
  have s (d : D) (p : Bool) :
      L*l ≤ leaves 0 f 400 (deal (decode d) p (fun _ _ _ => none)) :=
    (round_bounds 0 _ _ _ f l u (fun b => ongoing decode [1,2] _ _)).1
  rw [games,series]
  calc
    _ = ∑ _ : D, (L*l + L*l) := by
      rw [Finset.sum_const,Finset.card_univ,smul_eq_mul]; unfold l; ring
    _ ≤ _ := Finset.sum_le_sum fun d _ => Nat.add_le_add (s d false) (s d true)

theorem standard (f : Pack → Deal) :
    2 * (deals * L)^3 ≤ games f ∧ games f ≤ (2 * deals * U)^3 := by
  rw [← pack_count]
  exact three f

end LostCities.Tree
