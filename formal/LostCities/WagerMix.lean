import LostCities.WagerTurn
import LostCities.Support

/-! First-action probabilities give a lower bound on lost own points.
The opponent always discards and draws from stock, independently of the
sampled plan. No equilibrium or margin claim is made. -/
noncomputable section
open scoped Classical
namespace LostCities.WagerStock.Turn.Mixed
open LastTurn Counts Budget Finish Redundancy

/-- Draw stock and discard regardless of the sampled policy. -/
def gain (p : Bool) (b : Board) (s : Bool → Starts) (n : ℕ) (π : Plan) : ℤ :=
  let x := if p then stop else π
  let y := if p then π else stop
  points (play x y 2 s (n+1) b) p - points b p

/-- The move is a legal play to the wagered color with a pile draw. -/
def continues (b : Board) (k : Color) (m : Move) : Prop :=
  legal b m = true ∧ m.place = true ∧ m.source ≠ none ∧ color (b.hand b.actor m.slot) = k

def playsRank (b : Board) (k : Color) (m : Move) (r : ℕ) : Prop :=
  continues b k m ∧ rank (b.hand b.actor m.slot) = r

/-- Score gap certified from a single move. The 34 point term covers
all discards, stock draws and plays to another color. -/
def cost (b : Board) (k : Color) (m : Move) : ℤ :=
  if continues b k m then
    let r := rank (b.hand b.actor m.slot)
    if 2 ≤ r ∧ r ≤ 6 then 4 * (6 - (r : ℤ)) else 1
  else 34

theorem cost_spec (b : Board) (k : Color) (m : Move) :
    0 ≤ cost b k m ∧ (cost b k m = 0 ↔ playsRank b k m 6) := by
  unfold cost playsRank
  dsimp only
  by_cases h : continues b k m
  · rw [if_pos h,and_iff_right h]
    split <;> omega
  · rw [if_neg h]; simp [h]

theorem cost_bound (p : Bool) (b : Board) (s : Bool → Starts) (n : ℕ)
    (k : Color) (hw : Window b p k) (π : Plan) :
    gain p b s n π + cost b k (π (view b s n)) ≤ 180 := by
  let x := if p then stop else π
  let y := if p then π else stop
  let m := π (view b s n)
  have race : Racing p x y := by
    intro i hi
    cases p <;> cases e : i.seat <;> simp [x,y,e,stop] at hi ⊢
  have eq : chosen x y s n b = m := by
    rw [chosen,hw.actor]; cases p <;> rfl
  obtain ⟨le,tight,cond⟩ := racing_upper x y s p n b k hw race
  rw [eq] at tight cond
  change points (play x y 2 s (n+1) b) p - points b p + cost b k m ≤ 180
  by_cases cont : continues b k m
  · rw [cost,if_pos cont,hw.actor]
    dsimp only
    split
    · rename_i range
      have := cond range.1 range.2
      unfold fourthCap at this
      omega
    · by_contra bad
      have := (tight (by omega)).2.2.2.2
      omega
  · rw [cost,if_neg cont]
    by_contra bad
    obtain ⟨legalMove,place,pile,clr,_⟩ := must x y s p n b k hw race (by omega)
    rw [eq] at legalMove place pile clr
    exact cont ⟨legalMove,place,pile,by rw [hw.actor,clr]⟩

/-- Integrate over whole plans to retain all correlations across turns. -/
theorem expected_bound (p : Bool) (b : Board) (s : Bool → Starts) (n : ℕ)
    (k : Color) (hw : Window b p k) (μ : Strategy) :
    avg μ (fun π => (gain p b s n π : ℝ)) +
      avg μ (fun π => (cost b k (π (view b s n)) : ℝ)) ≤ 180 := by
  have le : avg μ (fun π => (gain p b s n π : ℝ) + cost b k (π (view b s n))) ≤
      avg μ (fun _ => (180 : ℝ)) := by
    apply avg_mono
    intro π
    exact_mod_cast cost_bound p b s n k hw π
  simpa only [avg,mul_add,Finset.sum_add_distrib,← Finset.sum_mul,μ.property.2,one_mul] using le

theorem support (p : Bool) (b : Board) (s : Bool → Starts) (n : ℕ)
    (k : Color) (hw : Window b p k) (μ : Strategy)
    (high : 180 ≤ avg μ (fun π => (gain p b s n π : ℝ))) :
    ∀ π, 0 < μ.val π → playsRank b k (π (view b s n)) 6 := by
  intro π pos
  by_contra bad
  have le := expected_bound p b s n k hw μ
  have strict : avg μ (fun _ => (0 : ℝ)) <
      avg μ (fun σ => (cost b k (σ (view b s n)) : ℝ)) := by
    apply avg_lt μ _ pos
    · have nonneg := cost_spec b k (π (view b s n))
      exact_mod_cast lt_of_le_of_ne nonneg.1 (Ne.symm (mt nonneg.2.mp bad))
    · intro σ
      change (0 : ℝ) ≤ (cost b k (σ (view b s n)) : ℝ)
      exact_mod_cast (cost_spec b k (σ (view b s n))).1
  simp [avg] at strict le high
  linarith

def probability (μ : Strategy) (i : Info) (event : Move → Prop) : ℝ :=
  avg μ (fun π => if event (π i) then (1 : ℝ) else 0)

private theorem weights (b : Board) (k : Color) (m : Move) :
    34 * (if ¬continues b k m then (1 : ℝ) else 0) +
    16 * (if playsRank b k m 2 then (1 : ℝ) else 0) +
    12 * (if playsRank b k m 3 then (1 : ℝ) else 0) +
    8 * (if playsRank b k m 4 then (1 : ℝ) else 0) +
    4 * (if playsRank b k m 5 then (1 : ℝ) else 0) ≤ cost b k m := by
  by_cases h : continues b k m
  · by_cases h2 : rank (b.hand b.actor m.slot) = 2
    · simp [playsRank,cost,h,h2]
    by_cases h3 : rank (b.hand b.actor m.slot) = 3
    · simp [playsRank,cost,h,h3]
    by_cases h4 : rank (b.hand b.actor m.slot) = 4
    · simp [playsRank,cost,h,h4]
    by_cases h5 : rank (b.hand b.actor m.slot) = 5
    · simp [playsRank,cost,h,h5]
    simp [playsRank,h,h2,h3,h4,h5]
    exact (cost_spec b k m).1
  · simp [playsRank,cost,h]

/-- Lower bound on the expected score loss using only first-move
probabilities. The five events are mutually exclusive. -/
theorem probability_bound (p : Bool) (b : Board) (s : Bool → Starts) (n : ℕ)
    (k : Color) (hw : Window b p k) (μ : Strategy) :
    let i := view b s n
    let P := fun r => probability μ i (fun m => playsRank b k m r)
    34 * probability μ i (fun m => ¬continues b k m) +
      16 * P 2 + 12 * P 3 + 8 * P 4 + 4 * P 5 ≤
      180 - avg μ (fun π => (gain p b s n π : ℝ)) := by
  dsimp only
  have h := expected_bound p b s n k hw μ
  refine le_trans ?_ (show avg μ (fun π => (cost b k (π (view b s n)) : ℝ)) ≤
      180 - avg μ (fun π => (gain p b s n π : ℝ)) by linarith)
  simp only [probability,avg,Finset.mul_sum,← Finset.sum_add_distrib]
  apply Finset.sum_le_sum
  intro π _
  have := mul_le_mul_of_nonneg_left (weights b k (π (view b s n))) (μ.property.1 π)
  simp only [mul_add] at this
  by_cases ok : continues b k (π (view b s n)) <;>
    simpa [ok,mul_comm] using this

private def atom (π : Plan) : Strategy := ⟨Pi.single π 1,single_mem_stdSimplex ℝ π⟩

/-- Expected change in the focal player's own points from this decision
onward, with independently sampled continuation plans. -/
def own (p : Bool) (b : Board) (s : Bool → Starts) (n : ℕ) (μ ν : Strategy) : ℝ :=
  avg μ (fun π => avg ν (fun σ =>
    let x := if p then σ else π
    let y := if p then π else σ
    ((points (play x y 2 s (n+1) b) p - points b p : ℤ) : ℝ)))

private theorem against_stop (p : Bool) (b : Board) (s : Bool → Starts) (n : ℕ)
    (μ : Strategy) : own p b s n μ (atom stop) = avg μ (fun π => (gain p b s n π : ℝ)) := by
  simp [own,avg,atom,Pi.single_apply,gain]

/-- Mixing changes neither the value of the local guarantee nor the
required first action on its support. -/
theorem exact (s : Bool → Starts) (p : Bool) (n : ℕ) (b : Board)
    (k : Color) (hw : Window b p k)
    (hn : n+1 ≤ 400) (time : 9 ≤ n+1) (hc : Consistent b (400-(n+1)))
    (supply' : 4 ≤ Sequence.piles b)
    (i j m o t : Fin 8) (h : Packet b p k i j m o t) (six : rank (b.hand p i) = 6) :
    IsGreatest {v : ℝ | ∃ μ : Strategy, ∀ ν, v ≤ own p b s n μ ν} 180 ∧
    ∀ μ : Strategy, (∀ ν, 180 ≤ own p b s n μ ν) →
      ∀ π, 0 < μ.val π → playsRank b k (π (view b s n)) 6 := by
  obtain ⟨π,hπ⟩ := (exact_six s p n b k hw hn time hc supply' i j m o t h six).1.1
  refine ⟨⟨⟨atom π,?_⟩,?_⟩,?_⟩
  · intro ν
    have bound (σ : Plan) :
        (180 : ℝ) ≤ ((points (play (if p then σ else π) (if p then π else σ)
          2 s (n+1) b) p - points b p : ℤ) : ℝ) := by
      have le := hπ (if p then σ else π) (if p then π else σ) (by cases p <;> rfl)
      exact_mod_cast (show (180 : ℤ) ≤ _ - points b p by omega)
    have lower := avg_mono ν bound
    simpa [avg,own,atom,Pi.single_apply,← Finset.sum_mul,ν.property.2] using lower
  · rintro v ⟨μ,guarantee⟩
    have le := guarantee (atom stop)
    rw [against_stop] at le
    have cap := expected_bound p b s n k hw μ
    have pos : 0 ≤ avg μ (fun π => (cost b k (π (view b s n)) : ℝ)) := by
      apply Finset.sum_nonneg
      intro σ _
      have val : (0 : ℝ) ≤ (cost b k (σ (view b s n)) : ℝ) := by
        exact_mod_cast (cost_spec b k (σ (view b s n))).1
      exact mul_nonneg (μ.property.1 σ) val
    linarith
  · intro μ guarantee
    apply support p b s n k hw μ
    rw [← against_stop]
    exact guarantee _

end LostCities.WagerStock.Turn.Mixed
