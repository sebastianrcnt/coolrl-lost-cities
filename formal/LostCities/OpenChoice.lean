import LostCities.OpenWitness
import LostCities.OpenExact
import LostCities.OpenSources
import LostCities.OpenConservation

/-! Openings that are *required* by optimal continuation play, with
three stock cards and 359 plies left. No assertion that any particular
ex ante equilibrium reaches these histories. -/
noncomputable section
open scoped Classical
namespace LostCities.OpenChoice
open LastTurn Counts Redundancy

/-- Maximize the change in the current seat's lead (true), with the
opponent (false) minimizing. Rank and suit data stay private as in play. -/
def change (s : Bool → Starts) (n : ℕ) (b : Board) (x y : Plan) : ℝ :=
  ((result s n b x y - lead b : ℤ) : ℝ)

def Effective (b : Board) (t : Ply) (m : Move) :=
  legal b m = true ∧ m.source ≠ none ∧ m.place = true ∧ rank (b.hand true m.slot) = 8 ∧
  opened (step b 2 t m) true = opened b true + 1

def waste (b : Board) (s : Bool → Starts) (n : ℕ) (x : Plan) : ℝ :=
  let a := resolve b (x (view b s n))
  if a.place = false ∨ a.source = none then 1 else 0

theorem pure_bounds (n : ℕ) (hn : n+4 < 400) (s : Bool → Starts) (b : Board)
    (w : Window b) (hl : ∀ i, locked (b.cols true i)) :
    (∀ y, 7 ≤ change s (n+5) b (build n) y) ∧
    (∀ x, change s (n+5) b x stop ≤ 7) ∧
    change s (n+5) b (build n) stop = 7 := by
  obtain ⟨lo,hi,eq⟩ := saddle n hn s b w hl
  refine ⟨fun y => ?_,fun x => ?_,?_⟩ <;> unfold change
  · exact_mod_cast (show (7 : ℤ) ≤ result s (n+5) b (build n) y - lead b by
      have := lo y; omega)
  · exact_mod_cast (show result s (n+5) b x stop - lead b ≤ (7 : ℤ) by
      have := hi x; omega)
  · rw [eq]; norm_num

theorem pure_price (b : Board) (s : Bool → Starts) (n : ℕ) (x : Plan)
    (ha : b.actor = true) (hs : b.stock.length = 3) (hl : ∀ i, locked (b.cols true i)) :
    change s (n+1) b x stop + 7 * waste b s n x ≤ 7 := by
  have hi := stock_upper b s x n ha hs hl
  let m := x (view b s n)
  change _ ≤ lead b + allowance b m at hi
  have bound : change s (n+1) b x stop ≤ (allowance b m : ℝ) := by
    unfold change
    exact_mod_cast (show result s (n+1) b x stop - lead b ≤ allowance b m by omega)
  unfold waste
  dsimp only
  split
  · rename_i bad
    have h : allowance b m = 0 := by
      unfold allowance
      apply if_neg
      rintro ⟨p,u⟩
      rcases bad with h|h
      · exact Bool.noConfusion (h.symm.trans p)
      · exact u h
    rw [h] at bound
    norm_num at bound ⊢
    exact bound
  · rw [mul_zero,add_zero]
    exact bound.trans (by exact_mod_cast (allowance_bounds b m).2)

theorem constant (x : Strategy) (a : ℝ) : avg x (fun _ => a) = a := by
  rw [avg,← Finset.sum_mul,x.property.2,one_mul]

theorem vs_stop (s : Bool → Starts) (n : ℕ) (b : Board) (x : Strategy) :
    MatrixGame.expected (change s n b) x (purePlan stop) =
      avg x (fun i => change s n b i stop) := by
  simp [MatrixGame.expected,avg,purePlan,Pi.single_apply]

/-- Probability of discarding or drawing stock on this decision times
seven is a lower bound on the loss against the stock-drawing response. -/
theorem price (b : Board) (s : Bool → Starts) (n : ℕ) (x : Strategy)
    (ha : b.actor = true) (hs : b.stock.length = 3) (hl : ∀ i, locked (b.cols true i)) :
    7 * avg x (waste b s n) ≤ 7 - MatrixGame.expected (change s (n+1) b) x (purePlan stop) := by
  rw [vs_stop,le_sub_iff_add_le',avg,avg,Finset.mul_sum,← Finset.sum_add_distrib]
  conv_rhs => rw [← constant x 7]
  apply Finset.sum_le_sum
  intro i _
  rw [mul_left_comm 7,← mul_add]
  exact mul_le_mul_of_nonneg_left (pure_price b s n i ha hs hl) (x.property.1 _)

theorem build_min (n : ℕ) (hn : n+4 < 400) (s : Bool → Starts) (b : Board) (w : Window b)
    (hl : ∀ i, locked (b.cols true i)) (y : Strategy) :
    7 ≤ MatrixGame.expected (change s (n+5) b) (purePlan (build n)) y := by
  have h := Finish.avg_mono y (f := fun _ => 7) (g := change s (n+5) b (build n))
    (pure_bounds n hn s b w hl).1
  rw [constant] at h
  simpa [MatrixGame.expected,purePlan,Pi.single_apply,avg] using h

theorem stop_max (n : ℕ) (hn : n+4 < 400) (s : Bool → Starts) (b : Board) (w : Window b)
    (hl : ∀ i, locked (b.cols true i)) (x : Strategy) :
    MatrixGame.expected (change s (n+5) b) x (purePlan stop) ≤ 7 := by
  have h := Finish.avg_mono x (g := fun _ => 7) (f := fun i => change s (n+5) b i stop)
    (pure_bounds n hn s b w hl).2.1
  rw [constant] at h
  rw [vs_stop]
  exact h

theorem local_equilibrium (n : ℕ) (hn : n+4 < 400) (s : Bool → Starts)
    (b : Board) (w : Window b) (hl : ∀ i, locked (b.cols true i)) :
    MatrixGame.Nash (change s (n+5) b) (purePlan (build n)) (purePlan stop) := by
  constructor
  · intro x
    exact (stop_max n hn s b w hl x).trans (build_min n hn s b w hl _)
  · intro y
    exact (stop_max n hn s b w hl _).trans (build_min n hn s b w hl y)

theorem must_open (n : ℕ) (hn : n+4 < 400) (s : Bool → Starts) (b : Board)
    (w : Window b) (hl : ∀ i, locked (b.cols true i)) {x y : Strategy}
    (eq : MatrixGame.Nash (change s (n+5) b) x y) :
    MatrixGame.expected (change s (n+5) b) x y = 7 ∧
    ∀ i : Plan, 0 < x.val i → Effective b (turn (n+4)) (i (view b s (n+4))) := by
  have lo := (build_min n hn s b w hl y).trans (eq.1 _)
  have hi := (eq.2 _).trans (stop_max n hn s b w hl x)
  refine ⟨le_antisymm hi lo,fun i h => ?_⟩
  apply optimal_first b s i (n+4) w.mover w.stock hl
  by_contra! bad
  change result s (n+5) b i stop < lead b + 7 at bad
  have bad' : change s (n+5) b i stop < 7 := by
    unfold change
    exact_mod_cast (show result s (n+5) b i stop - lead b < (7 : ℤ) by omega)
  have e := Finish.avg_lt x (f := fun i => change s (n+5) b i stop) (g := fun _ => 7)
    (pure_bounds n hn s b w hl).2.1 h bad'
  rw [constant,← vs_stop] at e
  exact (not_lt.mpr (lo.trans (eq.2 _))) e

def Visible (k : ℕ) (b : Board) : Prop :=
  Window b ∧ (∀ i, locked (b.cols true i)) ∧ opened b true = k ∧
  (∀ c ∈ b.stock, rank c = 0)

theorem same_window {i j x y : Plan} {ω ν : Chance} {n k : ℕ} {a b : Board}
    (ha : Finish.Visit i j ω (n+1) a) (hb : Finish.Visit x y ν (n+1) b)
    (sameView : view a (Finish.setup i j ω) n = view b (Finish.setup x y ν) n)
    (vis : Visible k a) : Visible k b := by
  obtain ⟨w,lockedA,countA,stk⟩ := vis
  have ht : b.actor = true := (congrArg Info.seat sameView).symm.trans w.mover
  have hand : a.hand true = b.hand true := by
    have he : a.hand a.actor = b.hand b.actor := congrArg Info.hand sameView
    rw [w.mover,ht] at he
    exact he
  have ca := (Finish.visit_inv ha).2
  have cb := (Finish.visit_inv hb).2
  have he : a.past a.actor = b.past b.actor := congrArg Info.past sameView
  have eq : Finish.table a = Finish.table b := by rw [← ca a.actor,← cb b.actor,he]
  have pile : b.pile = a.pile := congrArg Finish.Table.piles eq.symm
  have cols : b.cols = a.cols := congrArg Finish.Table.cols eq.symm
  have len : b.stock.length = a.stock.length := congrArg Finish.Table.left eq.symm
  have zero := (hidden_sum rank ha hb sameView w.mover).symm.trans
    ((zero_hidden a).mpr ⟨w.hand,stk⟩)
  obtain ⟨wagers,deck⟩ := (zero_hidden b).mp zero
  refine ⟨⟨ht,len.trans w.stock,?_,?_,?_,?_,?_,?_,wagers,?_,?_,?_,?_⟩,?_,?_,deck⟩
  · rw [cols,w.openable]
  · rw [← hand,w.eight]
  · rw [← hand,w.nine]
  · rw [← hand,w.ten]
  · intro c h
    exact ⟨.inl (deck c h),wager_mild (deck c h)⟩
  · rw [cols];exact w.empty
  · rw [pile];exact w.reserve
  · rw [pile];exact w.safe
  · rw [pile];exact w.target
  · rw [pile];exact w.top
  · rw [cols];exact lockedA
  · simpa only [opened,cols] using countA

/-- The observation occurs on a legal 41-ply prefix, and the entire
information set shares the endgame certificate. The first two rounds tie. -/
theorem information_set (k : ℕ) (hk : k ≤ 4) :
    ∃ u : Info, (∃ i j ω a, Finish.Visit i j ω 359 a ∧ view a (Finish.setup i j ω) 358 = u) ∧
      ∀ i j ω b, Finish.Visit i j ω 359 b →
        view b (Finish.setup i j ω) 358 = u → Visible k b := by
  let i := Example.prefixPlan k
  let s := Finish.setup i i Example.sample
  let a := Example.board k 41
  have h : Finish.Visit i i Example.sample (358+1) a := Example.reachable k 41 le_rfl
  have v : Visible k a := ⟨Example.window k hk,Example.frozen k hk,Example.count k hk,
    Example.hidden_wagers k⟩
  refine ⟨view a s 358,⟨i,i,Example.sample,a,h,rfl⟩,?_⟩
  intro x y ω b hb he
  exact same_window h hb he.symm v

/-- At each starting count 0..4 there is an actual observation for which
every compatible continuation game requires opening one more expedition.
This concerns the local value. Ex ante equilibrium reach is not assumed. -/
theorem all_five (k : ℕ) (hk : k ≤ 4) :
    ∃ u : Info, (∃ i j ω a, Finish.Visit i j ω 359 a ∧ view a (Finish.setup i j ω) 358 = u) ∧
      ∀ i j ω b, Finish.Visit i j ω 359 b →
        view b (Finish.setup i j ω) 358 = u →
        let s := Finish.setup i j ω
        b.actor = true ∧ b.stock.length = 3 ∧ opened b true = k ∧
        (∀ y, lead b + 7 ≤ result s 359 b (build 354) y ∧
          opened (play y (build 354) 2 s 359 b) true = k+1) ∧
        MatrixGame.Nash (change s 359 b) (purePlan (build 354)) (purePlan stop) ∧
        ∀ x y, MatrixGame.Nash (change s 359 b) x y →
          MatrixGame.expected (change s 359 b) x y = 7 ∧
          ∀ p : Plan, 0 < x.val p → Effective b 41 (p u) := by
  obtain ⟨u,reach,all⟩ := information_set k hk
  refine ⟨u,reach,?_⟩
  intro i j ω b h he s
  obtain ⟨w,hl,hk',_⟩ := all i j ω b h he
  refine ⟨w.mover,w.stock,hk',fun y => ?_,local_equilibrium 354 (by decide) s b w hl,?_⟩
  · rw [← hk']
    exact profitable 354 (by decide) s y b w
  · intro x y eq
    obtain ⟨val,eff⟩ := must_open 354 (by decide) s b w hl eq
    rw [← he]
    exact ⟨val,eff⟩

def missed (b : Board) (s : Bool → Starts) (n : ℕ) (x : Plan) : ℝ :=
  7 - (cap b (x (view b s n)) : ℝ)

/-- A first-action lower bound on the gap to +7. It uses only the score
increment at issue, the current hand, and the draw-source decision. -/
theorem price_by_rank (b : Board) (s : Bool → Starts) (n : ℕ) (x : Strategy)
    (ha : b.actor = true) (hs : b.stock.length = 3) (hl : ∀ i, locked (b.cols true i)) :
    avg x (missed b s n) ≤ 7 - MatrixGame.expected (change s (n+1) b) x (purePlan stop) := by
  rw [vs_stop,le_sub_iff_add_le',avg,avg,← Finset.sum_add_distrib]
  conv_rhs => rw [← constant x 7]
  apply Finset.sum_le_sum
  intro i _
  rw [← mul_add]
  apply mul_le_mul_of_nonneg_left _ (x.property.1 _)
  have h := stock_cap b s i n ha hs hl
  have le : change s (n+1) b i stop ≤ (cap b (i (view b s n)) : ℝ) := by
    unfold change
    exact_mod_cast (show result s (n+1) b i stop - lead b ≤ cap b (i (view b s n)) by omega)
  unfold missed
  linarith

/-- In particular, leading with 7 (including a pile pickup) is strictly
suboptimal. Even 7-9-10 yields six points. -/
theorem seven_first (b : Board) (s : Bool → Starts) (n : ℕ) (x : Plan)
    (hn : n+4 < 400) (w : Window b) (hl : ∀ i, locked (b.cols true i))
    (seven : rank (card b (x (view b s (n+4)))) = 7) :
    result s (n+5) b x stop + 1 ≤ result s (n+5) b (build n) stop := by
  have h : result s (n+5) b x stop ≤ lead b + allowance b (x (view b s (n+4))) :=
    stock_upper b s x (n+4) w.mover w.stock hl
  rw [(saddle n hn s b w hl).2.2]
  rw [allowance,seven] at h
  split at h <;> omega

/-- Existing expeditions in the reachable example are all profitable.
The new expedition raises the guaranteed lead from 7k to 7(k+1). -/
theorem winning_example (k : ℕ) (hk : k ≤ 4) :
    let b := Example.board k 41
    let s := Finish.setup (Example.prefixPlan k) (Example.prefixPlan k) Example.sample
    Finish.Visit (Example.prefixPlan k) (Example.prefixPlan k) Example.sample 359 b ∧
    lead b = 7 * (k : ℤ) ∧ opened b true = k ∧
    (∀ y, 7 * (k+1 : ℤ) ≤ result s 359 b (build 354) y) ∧
    (∀ x, result s 359 b x stop ≤ 7 * (k+1 : ℤ)) ∧
    (∀ x, rank (card b (x (view b s 358))) = 7 → result s 359 b x stop ≤ 7 * (k : ℤ) + 6) := by
  intro b s
  have w : Window b := Example.window k hk
  have hl : ∀ i, locked (b.cols true i) := Example.frozen k hk
  have ahead : lead b = 7 * (k : ℤ) := Example.ahead k hk
  obtain ⟨lo,hi,_⟩ := saddle 354 (by decide) s b w hl
  change ∀ y, lead b + 7 ≤ result s 359 b (build 354) y at lo
  change ∀ x, result s 359 b x stop ≤ lead b + 7 at hi
  refine ⟨Example.reachable k 41 le_rfl,ahead,Example.count k hk,?_,?_,?_⟩
  · intro y; have := lo y; omega
  · intro x; have := hi x; omega
  · intro x hr
    have seven : result s 359 b x stop + 1 ≤ result s 359 b (build 354) stop :=
      seven_first b s 354 x (by decide) w hl hr
    have := hi (build 354)
    omega

/-- A posterior over hidden histories, without an independence assumption
on hand, stock order or previous deals. The plans retain their private
observations. Only the distribution of the underlying history is averaged. -/
def weighted {W : Type} [Fintype W] (μ : MatrixGame.Mix W) (s : W → Bool → Starts)
    (n : ℕ) (b : W → Board) (x y : Plan) :=
  avg μ (fun w => change (s w) n (b w) x y)

theorem avg_same {W : Type} [Fintype W] (μ : MatrixGame.Mix W) (c : ℝ) :
    avg μ (fun _ => c) = c := by
  rw [avg,← Finset.sum_mul,μ.property.2,one_mul]

theorem weighted_complete {W : Type} [Fintype W] (μ : MatrixGame.Mix W)
    (s : W → Bool → Starts) (b : W → Board) (n : ℕ) (hn : n+4 < 400)
    (h : ∀ w, Window (b w) ∧ ∀ i, locked ((b w).cols true i)) :
    let m := weighted μ s (n+5) b
    (∀ y, 7 ≤ MatrixGame.expected m (purePlan (build n)) y) ∧
    (∀ x, MatrixGame.expected m x (purePlan stop) ≤ 7) ∧
    MatrixGame.Nash m (purePlan (build n)) (purePlan stop) ∧
    ∀ x y, MatrixGame.Nash m x y →
      MatrixGame.expected m x y = 7 ∧
      ∀ i, 0 < x.val i → ∀ w, 0 < μ.val w →
        Effective (b w) (turn (n+4)) (i (view (b w) (s w) (n+4))) ∧
          Completion (b w) (play stop i 2 (s w) (n+5) (b w)) := by
  intro m
  have lo (y : Plan) : 7 ≤ m (build n) y := by
    rw [← avg_same μ 7]
    exact Finish.avg_mono μ (fun w => (pure_bounds n hn (s w) (b w) (h w).1 (h w).2).1 y)
  have hi (x : Plan) : m x stop ≤ 7 := by
    rw [← avg_same μ 7]
    exact Finish.avg_mono μ (fun w => (pure_bounds n hn (s w) (b w) (h w).1 (h w).2).2.1 x)
  have left (y : Strategy) : 7 ≤ MatrixGame.expected m (purePlan (build n)) y := by
    have e := Finish.avg_mono y (f := fun _ => 7) (g := m (build n)) lo
    rw [constant] at e
    simpa [MatrixGame.expected,purePlan,Pi.single_apply,avg] using e
  have stop_eq (x : Strategy) :
      MatrixGame.expected m x (purePlan stop) = avg x (fun i => m i stop) := by
    simp [MatrixGame.expected,purePlan,Pi.single_apply,avg]
  have right (x : Strategy) : MatrixGame.expected m x (purePlan stop) ≤ 7 := by
    rw [stop_eq,← constant x 7]
    exact Finish.avg_mono x hi
  refine ⟨left,right,⟨fun x => (right x).trans (left _),fun y => (right _).trans (left y)⟩,?_⟩
  intro x y eq
  have lower := (left y).trans (eq.1 _)
  have upper := (eq.2 _).trans (right x)
  refine ⟨le_antisymm upper lower,?_⟩
  intro i hi' w hw
  have h0 := (h w).1
  suffices ok : lead (b w) + 7 ≤ result (s w) (n+5) (b w) i stop from
    ⟨optimal_first _ _ _ _ h0.mover h0.stock (h w).2 ok,
      finish_eight _ _ _ _ h0.mover h0.stock (h w).2 ok⟩
  by_contra! bad
  have worse : change (s w) (n+5) (b w) i stop < 7 := by
    unfold change
    exact_mod_cast (show result (s w) (n+5) (b w) i stop - lead (b w) < (7 : ℤ) by omega)
  have gap : m i stop < 7 := by
    rw [← avg_same μ 7]
    exact Finish.avg_lt μ (f := fun w => change (s w) (n+5) (b w) i stop) (g := fun _ => 7)
      (fun u => (pure_bounds n hn (s u) (b u) (h u).1 (h u).2).2.1 i) hw worse
  have deficit := Finish.avg_lt x (f := fun i => m i stop) (g := fun _ => 7) hi hi' gap
  rw [constant,← stop_eq] at deficit
  exact not_lt.mpr (lower.trans (eq.2 _)) deficit

/-- For each k there is an actual observation at which the mover must open
immediately under *every* finite posterior on compatible histories. -/
theorem every_belief (k : ℕ) (hk : k ≤ 4) :
    ∃ u : Info, (∃ i j ω a, Finish.Visit i j ω 359 a ∧ view a (Finish.setup i j ω) 358 = u) ∧
    ∀ {W : Type} [Fintype W] (μ : MatrixGame.Mix W) (i j : W → Plan)
      (ω : W → Chance) (b : W → Board),
      (∀ w, Finish.Visit (i w) (j w) (ω w) 359 (b w)) →
      (∀ w, view (b w) (Finish.setup (i w) (j w) (ω w)) 358 = u) →
      let s := fun w => Finish.setup (i w) (j w) (ω w)
      let m := weighted μ s 359 b
      MatrixGame.Nash m (purePlan (build 354)) (purePlan stop) ∧
      ∀ x y, MatrixGame.Nash m x y →
        MatrixGame.expected m x y = 7 ∧
        ∀ p, 0 < x.val p → ∀ w, 0 < μ.val w →
          opened (b w) true = k ∧ Effective (b w) 41 (p u) := by
  obtain ⟨u,existsView,all⟩ := information_set k hk
  refine ⟨u,existsView,?_⟩
  intro W inst μ i j ω b hv hu s m
  have vis (w : W) := all _ _ _ _ (hv w) (hu w)
  obtain ⟨_,_,eq,support⟩ := weighted_complete μ s b 354 (by decide)
    (fun w => ⟨(vis w).1,(vis w).2.1⟩)
  refine ⟨eq,?_⟩
  intro x y hxy
  obtain ⟨val,action⟩ := support x y hxy
  refine ⟨val,?_⟩
  intro p hp w hw
  rw [← hu w]
  exact ⟨(vis w).2.2.1,(action p hp w hw).1⟩

/-- Any mixed equilibrium against any compatible belief has the same
equality case against the stock-drawing response, even if that response
itself is out of support in the specified equilibrium. -/
theorem equilibrium_finish {W : Type} [Fintype W] (μ : MatrixGame.Mix W)
    (s : W → Bool → Starts) (b : W → Board) (n : ℕ) (hn : n+4 < 400)
    (h : ∀ w, Window (b w) ∧ ∀ i, locked ((b w).cols true i))
    (x y : Strategy) (eq : MatrixGame.Nash (weighted μ s (n+5) b) x y)
    (i : Plan) (hi : 0 < x.val i) (w : W) (hw : 0 < μ.val w) :
    Completion (b w) (play stop i 2 (s w) (n+5) (b w)) :=
  ((weighted_complete μ s b n hn h).2.2.2 x y eq).2 i hi w hw |>.2

def priorPlan := Example.prefixPlan 4
def priorStarts := Finish.setup priorPlan priorPlan Example.sample
def observed := view four priorStarts 358

theorem actual_four : Finish.Visit priorPlan priorPlan Example.sample 359 four :=
  Example.reachable 4 41 le_rfl

private theorem observed_hand (a b : Board) (s t : Bool → Starts)
    (ha : a.actor = true) (hb : b.actor = true) (h : view a s 358 = view b t 358) :
    a.hand true = b.hand true := by
  have hh : a.hand a.actor = b.hand b.actor := congrArg Info.hand h
  rw [ha,hb] at hh
  exact hh

/-- The public conditions used for unrestricted first-pile choice hold on
the entire information set, via conservation and the reconstructed piles. -/
theorem compatible_four {i j : Plan} {ω : Chance} {b : Board}
    (h : Finish.Visit i j ω 359 b) (hu : view b (Finish.setup i j ω) 358 = observed) :
    Visible 4 b ∧ Access low b ∧ (∀ k, b.pile k ≠ []) ∧
      (∀ m, legal b m = legal four m) ∧ b.hand true = four.hand true := by
  have v : Visible 4 four := ⟨Example.window 4 le_rfl, Example.frozen 4 le_rfl,
    Example.count 4 le_rfl,Example.hidden_wagers 4⟩
  have vis := same_window (n := 358) actual_four h hu.symm v
  have a : Finish.Consistent b (turn 358).val := (Finish.visit_inv h).2
  have e : Finish.Consistent four (turn 358).val := (Finish.visit_inv actual_four).2
  have pile : b.pile = four.pile := by
    rw [← (Finish.same b (Finish.setup i j ω) 358 a).2.2.2.1,hu]
    exact (Finish.same four priorStarts 358 e).2.2.2.1
  refine ⟨vis,⟨?_,?_,?_⟩,?_,?_,?_⟩
  · intro k; simp [low,vis.1.hand]
  · rw [pile]; exact low_access.piles
  · intro c hc; exact (vis.2.2.2 c hc).le.trans (by decide)
  · rw [pile]; exact all_piles
  · intro m
    rw [← Finish.legal_public b (Finish.setup i j ω) 358 a,hu]
    exact Finish.legal_public four priorStarts 358 e m
  · exact observed_hand b four (Finish.setup i j ω) priorStarts vis.1.mover v.1.mover hu

def attainable (m : Plan → Plan → ℝ) (a : Move) : Prop :=
  ∃ x y, MatrixGame.Nash m x y ∧ ∃ p : Plan, 0 < x.val p ∧ p observed = a

/-- Exactly five first actions occur with positive probability in at least
one local equilibrium. All involve playing the eight and taking a pile,
and *every* choice of pile is admitted, for every compatible posterior. -/
theorem exact_sources {W : Type} [Fintype W] (μ : MatrixGame.Mix W) (i j : W → Plan)
    (ω : W → Chance) (b : W → Board)
    (hv : ∀ w, Finish.Visit (i w) (j w) (ω w) 359 (b w))
    (hu : ∀ w, view (b w) (Finish.setup (i w) (j w) (ω w)) 358 = observed) :
    let s := fun w => Finish.setup (i w) (j w) (ω w)
    let m := weighted μ s 359 b
    {a | attainable m a} = Set.range firstEight ∧ {a | attainable m a}.ncard = 5 := by
  intro s m
  have facts (w : W) := compatible_four (hv w) (hu w)
  have cert (w : W) : Window (b w) ∧ ∀ k, locked ((b w).cols true k) :=
    ⟨(facts w).1.1,(facts w).1.2.1⟩
  obtain ⟨_,hi,_,support⟩ := weighted_complete μ s b 354 (by decide) cert
  have covered (src : Color) (y : Strategy) :
      7 ≤ MatrixGame.expected m (purePlan (startEight src)) y := by
    have lo (r : Plan) : 7 ≤ m (startEight src) r := by
      rw [← avg_same μ 7]
      apply Finish.avg_mono
      intro w
      obtain ⟨v,lim,avail,_⟩ := facts w
      have bound := start_guarantee (b w) v.1 src (avail src) lim (s w) r
      unfold change
      exact_mod_cast (show (7 : ℤ) ≤ result (s w) 359 (b w) (startEight src) r - lead (b w)
        by omega)
    have e := Finish.avg_mono y (f := fun _ => 7) (g := m (startEight src)) lo
    rw [constant] at e
    simpa [MatrixGame.expected,purePlan,Pi.single_apply,avg] using e
  have yes : ∃ w, 0 < μ.val w := by
    by_contra! no
    have le := Finset.sum_nonpos (s := Finset.univ) (fun w _ => no w)
    rw [μ.property.2] at le
    exact (not_lt.mpr le) zero_lt_one
  have eq : {a | attainable m a} = Set.range firstEight := by
    ext a
    constructor
    · rintro ⟨x,y,hn,p,hp,rfl⟩
      obtain ⟨w,hw⟩ := yes
      obtain ⟨_,_,_,legalEq,hand⟩ := facts w
      have eff : Effective (b w) 41 (p (view (b w) (s w) 358)) :=
        ((support x y hn).2 p hp w hw).1
      have hu' : view (b w) (s w) 358 = observed := hu w
      rw [hu'] at eff
      obtain ⟨legalA,src,place,rankA,_⟩ := eff
      rw [legalEq] at legalA
      rw [hand] at rankA
      obtain ⟨k,hk⟩ := first_spec _ ⟨legalA,src,place,rankA⟩
      exact ⟨k,hk.symm⟩
    · rintro ⟨src,rfl⟩
      refine ⟨purePlan (startEight src),purePlan stop,?_,startEight src,?_,rfl⟩
      · exact ⟨fun x => (hi x).trans (covered src _),fun y => (hi _).trans (covered src y)⟩
      · simp [purePlan]
  have inj : Function.Injective firstEight := by
    intro a d he
    exact Option.some.inj (congrArg Move.source he)
  refine ⟨eq,?_⟩
  rw [eq,Set.ncard_range_of_injective inj]
  simp [Color]

end LostCities.OpenChoice
