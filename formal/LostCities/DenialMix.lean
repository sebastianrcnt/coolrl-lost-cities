import LostCities.DenialWitness

/-! Exact tradeoff between guaranteed own points and guaranteed
score difference under independent randomization at this decision. -/
noncomputable section
open scoped Classical
namespace LostCities.Denial.Mixed
open LastTurn Finish Redundancy

def atom (π : Plan) : Strategy := ⟨Pi.single π 1,single_mem_stdSimplex ℝ π⟩

def expected (f : Plan → Plan → ℤ) (μ ν : Strategy) : ℝ :=
  avg μ fun x => avg ν fun y => (f x y : ℝ)

def Safe (f : Plan → Plan → ℤ) (μ : Strategy) (v : ℝ) :=
  ∀ ν, v ≤ expected f μ ν

def Feasible (b : Board) (s : Bool → Starts) (u v : ℝ) : Prop :=
  ∃ μ, Safe (own b s) μ u ∧ Safe (diff b s) μ v

private theorem pure_reply (f : Plan → Plan → ℤ) (μ : Strategy) (v : ℝ)
    (h : Safe f μ v) (y : Plan) :
    v ≤ avg μ (fun x => (f x y : ℝ)) := by
  simpa [expected,avg,atom,Pi.single_apply] using h (atom y)

private theorem constant (μ : Strategy) (c : ℝ) : avg μ (fun _ => c) = c := by
  simp [avg,← Finset.sum_mul,μ.property.2]

/-- A single publicly observable counterstrategy witnesses all three
inequalities, including the impossibility of attaining both maxima. -/
theorem upper (b : Board) (h : Window b) (s : Bool → Starts) (u v : ℝ)
    (fit : Feasible b s u v) : u ≤ 7 ∧ v ≤ 2 ∧ u + v ≤ 0 := by
  obtain ⟨μ,ownOk,diffOk⟩ := fit
  have a := pure_reply _ μ _ ownOk respond
  have d := pure_reply _ μ _ diffOk respond
  refine ⟨le_trans a ?_,le_trans d ?_,le_trans (add_le_add a d) ?_⟩
  · exact (avg_mono μ (g := fun _ => (7 : ℝ))
      (fun x => show (own b s x respond : ℝ) ≤ 7 by exact_mod_cast (limits b h s x).1)).trans_eq (constant μ _)
  · exact (avg_mono μ (g := fun _ => (2 : ℝ))
      (fun x => show (diff b s x respond : ℝ) ≤ 2 by exact_mod_cast (limits b h s x).2.1)).trans_eq (constant μ _)
  · have le : avg μ (fun x => (own b s x respond : ℝ) + diff b s x respond) ≤
        avg μ (fun _ => (0 : ℝ)) := by
      apply avg_mono
      intro x
      exact_mod_cast (limits b h s x).2.2
    rw [constant] at le
    simpa only [avg,mul_add,Finset.sum_add_distrib] using le

def mix (q : ℝ) (lo : 0 ≤ q) (hi : q ≤ 1) : Strategy :=
  ⟨_,(convex_stdSimplex ℝ Plan) (atom slow).property (atom fast).property
    lo (sub_nonneg.mpr hi) (show q + (1-q) = 1 by ring)⟩

private theorem integrate (q : ℝ) (lo : 0 ≤ q) (hi : q ≤ 1) (f : Plan → ℝ) :
    avg (mix q lo hi) f = q * f slow + (1-q) * f fast := by
  have atomAvg (x : Plan) : avg (atom x) f = f x := by simp [avg,atom,Pi.single_apply]
  rw [← atomAvg slow,← atomAvg fast]
  simp only [avg,mix,Pi.add_apply,Pi.smul_apply,smul_eq_mul,
    add_mul,mul_assoc,Finset.sum_add_distrib,Finset.mul_sum]

theorem line (b : Board) (h : Window b) (s : Bool → Starts)
    (q : ℝ) (lo : 0 ≤ q) (hi : q ≤ 1) :
    Safe (own b s) (mix q lo hi) (-2 + 9*q) ∧ Safe (diff b s) (mix q lo hi) (2 - 9*q) := by
  have slowScore (y : Plan) : (own b s slow y : ℝ) = 7 := by
    change (points (play slow y 2 s 358 b) false : ℝ) = _
    rw [(slow_earns b h s y).1]; norm_num
  have fastScore (y : Plan) : (own b s fast y : ℝ) = -2 := by
    change (points (play fast y 2 s 358 b) false : ℝ) = _
    rw [(fast_earns b h s y).1]; norm_num
  constructor
  · intro ν
    rw [expected,integrate]
    simp_rw [slowScore,fastScore]
    rw [constant,constant]
    linarith
  · intro ν
    have slowMin : avg ν (fun _ => (-7 : ℝ)) ≤ avg ν (fun y => (diff b s slow y : ℝ)) := by
      apply avg_mono
      intro y
      have le : -7 ≤ diff b s slow y := by
        unfold diff own
        have := slow_earns b h s y
        omega
      exact_mod_cast le
    have fastMin : avg ν (fun _ => (2 : ℝ)) ≤ avg ν (fun y => (diff b s fast y : ℝ)) := by
      apply avg_mono
      intro y
      have le : 2 ≤ diff b s fast y := by
        unfold diff own
        have := fast_earns b h s y
        omega
      exact_mod_cast le
    rw [constant] at slowMin fastMin
    rw [expected,integrate]
    exact le_trans (by linarith : 2 - 9*q ≤ q * (-7) + (1-q) * 2)
      (add_le_add (mul_le_mul_of_nonneg_left slowMin lo)
        (mul_le_mul_of_nonneg_left fastMin (sub_nonneg.mpr hi)))

theorem frontier (b : Board) (h : Window b) (s : Bool → Starts) (u v : ℝ) :
    Feasible b s u v ↔ u ≤ 7 ∧ v ≤ 2 ∧ u + v ≤ 0 := by
  refine ⟨upper b h s u v,?_⟩
  rintro ⟨hu,hv,sum⟩
  let q := max 0 ((u+2)/9)
  have lo : 0 ≤ q := le_max_left _ _
  have hi : q ≤ 1 := max_le (by norm_num) (by linarith)
  have left : u ≤ -2 + 9*q := by have : (u+2)/9 ≤ q := le_max_right _ _; linarith
  have right : v ≤ 2 - 9*q := by
    have : q ≤ (2-v)/9 := max_le (by linarith) (by linarith)
    linarith
  obtain ⟨a,d⟩ := line b h s q lo hi
  exact ⟨_,fun ν => left.trans (a ν),fun ν => right.trans (d ν)⟩


private theorem saturates (μ : Strategy) (g : Plan → ℝ) (v : ℝ)
    (cap : ∀ x, g x ≤ v) (secure : v ≤ avg μ g) :
    ∀ x, 0 < μ.val x → v ≤ g x := by
  intro x pos
  by_contra! bad
  have strict := avg_lt μ (f := g) (g := fun _ => v) cap pos bad
  rw [constant] at strict
  exact (not_lt.mpr secure) strict

theorem support (b : Board) (h : Window b) (s : Bool → Starts) (μ : Strategy) :
    (Safe (own b s) μ 7 → ∀ x, 0 < μ.val x → Chooses b s x 10 true) ∧
    (Safe (diff b s) μ 2 → ∀ x, 0 < μ.val x → Chooses b s x 11 false) := by
  constructor
  · intro safe x pos
    have le := pure_reply _ μ _ safe close
    have cap (π : Plan) : (own b s π close : ℝ) ≤ 7 := by
      exact_mod_cast (close_limit b h s π).1
    have reached := saturates μ _ 7 cap le x pos
    exact (close_limit b h s x).2.1 (by exact_mod_cast reached)
  · intro safe x pos
    have le := pure_reply _ μ _ safe respond
    have cap (π : Plan) : (diff b s π respond : ℝ) ≤ 2 := by
      exact_mod_cast (limits b h s π).2.1
    have reached := saturates μ _ 2 cap le x pos
    exact take_ten b h s x (by exact_mod_cast reached)

theorem reached :
    ∃ (π : Plan) (ω : Chance) (b : Board), Visit π π ω 358 b ∧
      let s := setup π π ω
      (∀ u v, Feasible b s u v ↔ u ≤ 7 ∧ v ≤ 2 ∧ u + v ≤ 0) ∧
      (∀ μ, Safe (own b s) μ 7 → ∀ x, 0 < μ.val x → Chooses b s x 10 true) ∧
      (∀ μ, Safe (diff b s) μ 2 → ∀ x, 0 < μ.val x → Chooses b s x 11 false) := by
  obtain ⟨seen,h⟩ := Example.actual
  exact ⟨_,_,_,seen,frontier _ h _,fun μ => (support _ h _ μ).1,
    fun μ => (support _ h _ μ).2⟩

end LostCities.Denial.Mixed
