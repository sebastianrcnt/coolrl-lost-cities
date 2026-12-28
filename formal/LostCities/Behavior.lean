import LostCities.Cover
import Mathlib.Analysis.SpecialFunctions.Exp

/-! Legal-action exploration in an imperfect-information game.
Pre-sampling one independent choice per information state is sufficient:
the (round, ply) part of an observation cannot repeat within a match. -/
noncomputable section
open scoped Classical
namespace LostCities.Finish
open LastTurn

abbrev Law := Info → MatrixGame.Mix Move

def productLaw (π : Law) : Strategy :=
  ⟨fun i => ∏ u, (π u).val (i u),
    fun i => Finset.prod_nonneg fun u _ => (π u).property.1 (i u), by
      rw [← Fintype.prod_sum]
      simp only [fun u => (π u).property.2,Finset.prod_const_one]⟩

private theorem some_pos (q : MatrixGame.Mix Move) : ∃ m, 0 < q.val m := by
  by_contra! h
  have e := Finset.sum_nonpos (s := Finset.univ) (fun m _ => h m)
  rw [q.property.2] at e
  exact not_lt.mpr e zero_lt_one

private def liftPlan (π : Law) (i : Plan) : Plan := fun u =>
  if 0 < (π u).val (i u) then i u
  else if 0 < (π u).val (dump (i u).slot) then dump (i u).slot
  else Classical.choose (some_pos (π u))

private theorem lift_pos (π : Law) (i : Plan) :
    0 < (productLaw π).val (liftPlan π i) := by
  unfold productLaw
  dsimp only
  refine Finset.prod_pos ?_
  intro u _
  unfold liftPlan
  split
  · assumption
  split
  · assumption
  exact Classical.choose_spec (some_pos (π u))

def prior (x y : Plan) (ω : Chance) (r : Round) :=
  if r = 0 then initialMatch else if r = 1 then nextRound x y ω initialMatch 0 else pre x y ω

def boardAt (ω : Chance) (s : MatchState) (r : Round) :=
  deal (ω r).1 (if s.margin = 0 then (ω r).2 else decide (s.margin < 0)) s.past

def ledger (ω : Chance) (s : MatchState) (r : Round) :=
  fun q => Function.update (s.starts q) r (some ((boardAt ω s r).hand q))

def obs (s : Bool → Starts) (r : Round) (n : ℕ) (b : Board) : Info :=
  ⟨b.actor,r,turn n,b.hand b.actor,s b.actor,b.past b.actor⟩

inductive Occurs (x y : Plan) (ω : Chance) (r : Round) : ℕ → Board → Prop
  | start : Occurs x y ω r 400 (boardAt ω (prior x y ω r) r)
  | more {n b} (h : Occurs x y ω r (n+1) b) (live : b.stock ≠ []) :
    Occurs x y ω r n (step b r (turn n) ((if b.actor then y else x)
      (obs (ledger ω (prior x y ω r) r) r n b)))

def Positive (p : Bool) (π : Law) : Prop :=
  ∀ x y ω r n b, Occurs x y ω r (n+1) b → b.stock ≠ [] → b.actor = p →
    ∀ m, legal b m = true → 0 < (π (obs (ledger ω (prior x y ω r) r) r n b)).val m

private theorem lift_eq (π : Law) (i : Plan) (b : Board) (u : Info) (hs : b.stock ≠ [])
    (hp : ∀ m, legal b m = true → 0 < (π u).val m) :
    resolve b (liftPlan π i u) = resolve b (i u) := by
  unfold liftPlan
  split
  · rfl
  rename_i hn
  have bad : legal b (i u) ≠ true := fun h => hn (hp _ h)
  have good : legal b (dump (i u).slot) = true := by simp [legal,dump,hs]
  rw [if_pos (hp _ good),resolve_fixed _ _ good,resolve,if_neg bad]
  rfl

private theorem play_eq {π : Law} {p : Bool} (hp : Positive p π) (x y : Plan)
    (ω : Chance) (r : Round) (n : ℕ) (b : Board) (h : Occurs x y ω r n b) :
    let s := ledger ω (prior x y ω r) r
    play (if p then x else liftPlan π x) (if p then liftPlan π y else y) r s n b =
      play x y r s n b := by
  induction n generalizing b with
  | zero => rfl
  | succ n ih =>
    dsimp only
    rw [play,play]
    split
    · rfl
    rename_i live
    have hs : b.stock ≠ [] := by simpa using live
    let u := obs (ledger ω (prior x y ω r) r) r n b
    have eq : resolve b ((if b.actor then (if p then liftPlan π y else y)
        else (if p then x else liftPlan π x)) u) =
        resolve b ((if b.actor then y else x) u) := by
      cases ha : b.actor <;> cases p <;> simp only [Bool.false_eq_true,↓reduceIte]
      · exact lift_eq π x b u hs (hp x y ω r n b h hs ha)
      · exact lift_eq π y b u hs (hp x y ω r n b h hs ha)
    have he : step b r (turn n) ((if b.actor then (if p then liftPlan π y else y)
        else (if p then x else liftPlan π x)) u) =
        step b r (turn n) ((if b.actor then y else x) u) := by simp only [step,eq]
    dsimp only
    exact (congrArg (play _ _ r _ n) he).trans (ih _ (.more h hs))

private theorem round_eq {π : Law} {p : Bool} (hp : Positive p π) (x y : Plan)
    (ω : Chance) (r : Round) :
    nextRound (if p then x else liftPlan π x) (if p then liftPlan π y else y)
      ω (prior x y ω r) r = nextRound x y ω (prior x y ω r) r := by
  have eq := play_eq hp x y ω r 400 _ .start
  exact congrArg (fun b : Board => MatchState.mk
    ((prior x y ω r).margin + points b false - points b true)
    (ledger ω (prior x y ω r) r) b.past) eq

private theorem margin_eq {π : Law} {p : Bool} (hp : Positive p π) (x y : Plan)
    (ω : Chance) :
    margin (if p then x else liftPlan π x) (if p then liftPlan π y else y)
      ω = margin x y ω := by
  let z := nextRound (if p then x else liftPlan π x) (if p then liftPlan π y else y) ω
  have h0 : z initialMatch 0 = nextRound x y ω initialMatch 0 := round_eq hp x y ω 0
  have h1 : z (nextRound x y ω initialMatch 0) 1 = pre x y ω := round_eq hp x y ω 1
  change (z (z (z initialMatch 0) 1) 2).margin = _
  rw [h0,h1]
  exact congrArg MatchState.margin (round_eq hp x y ω 2)

theorem positive_covers {π : Law} {p : Bool} (hp : Positive p π) :
    Covers p (productLaw π) := by
  intro i
  refine ⟨_,lift_pos π i,fun a => ?_⟩
  cases p
  · change payoff (liftPlan π i) a = payoff i a
    have he (ω) : margin (liftPlan π i) a ω = margin i a ω := margin_eq hp i a ω
    simp only [payoff,he]
  · change payoff a (liftPlan π i) = payoff a i
    have he (ω) : margin a (liftPlan π i) ω = margin a i ω := margin_eq hp a i ω
    simp only [payoff,he]

theorem no_positive {π : Law} (z : Strategy) :
    (Positive false π → ¬ IsNash (productLaw π) z) ∧
    (Positive true π → ¬ IsNash z (productLaw π)) :=
  ⟨fun hp h => (neither_covers h).1 (positive_covers hp),
   fun hp h => (neither_covers h).2 (positive_covers hp)⟩

abbrev Mask := Info → {s : Finset Move // s.Nonempty}

def IncludesLegal (p : Bool) (mask : Mask) : Prop :=
  ∀ x y ω r n b, Occurs x y ω r (n+1) b → b.stock ≠ [] → b.actor = p →
    ∀ m, legal b m = true → m ∈ (mask (obs (ledger ω (prior x y ω r) r) r n b)).val

private def weight (mask : Mask) (z : Info → Move → ℝ) (u : Info) (m : Move) :=
  if m ∈ (mask u).val then Real.exp (z u m) else 0

private theorem weight_nonneg (mask : Mask) (z : Info → Move → ℝ) (u : Info) (m : Move) :
    0 ≤ weight mask z u m := by
  unfold weight
  split
  · exact (Real.exp_pos _).le
  · exact le_rfl

private theorem normalizer_pos (mask : Mask) (z : Info → Move → ℝ) (u : Info) :
    0 < ∑ m, weight mask z u m := by
  obtain ⟨m,hm⟩ := (mask u).property
  exact Finset.sum_pos' (fun m _ => weight_nonneg mask z u m)
    ⟨m,Finset.mem_univ m,by rw [weight,if_pos hm]; exact Real.exp_pos _⟩

def maskedSoftmax (mask : Mask) (z : Info → Move → ℝ) : Law := fun u =>
  ⟨fun m => weight mask z u m / ∑ a, weight mask z u a,
   fun m => div_nonneg (weight_nonneg mask z u m) (normalizer_pos mask z u).le,
   by simp only [div_eq_mul_inv,← Finset.sum_mul,mul_inv_cancel₀ (normalizer_pos mask z u).ne']⟩

theorem softmax_positive {p : Bool} {mask : Mask} (ok : IncludesLegal p mask)
    (z : Info → Move → ℝ) : Positive p (maskedSoftmax mask z) := by
  intro x y ω r n b h live ha m hl
  have hm := ok x y ω r n b h live ha m hl
  apply div_pos _ (normalizer_pos mask z _)
  rw [weight,if_pos hm]
  exact Real.exp_pos _

/-- Arbitrary real logits and the ordinary legality mask cannot yield
an exact equilibrium on either side. No quantitative gap is asserted. -/
theorem no_masked_softmax (mask : Mask) (z : Info → Move → ℝ) (rival : Strategy) :
    (IncludesLegal false mask → ¬ IsNash (productLaw (maskedSoftmax mask z)) rival) ∧
    (IncludesLegal true mask → ¬ IsNash rival (productLaw (maskedSoftmax mask z))) :=
  ⟨fun h => (no_positive rival).1 (softmax_positive h z),
    fun h => (no_positive rival).2 (softmax_positive h z)⟩

end LostCities.Finish
