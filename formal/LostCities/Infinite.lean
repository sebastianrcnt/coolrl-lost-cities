import LostCities.Size
import Mathlib.Order.Interval.Set.Infinite

/-! Multiplicity in the full normal form. All changes are confined to histories
with no own initial hand for the current round. Such histories are unreachable.
No claim is made about distinct distributions of actual play. -/
noncomputable section
open scoped Classical
namespace LostCities

namespace Redundancy

def mark (c : Bool) (x : Plan) : Plan := fun i =>
  if (i.starts i.round).isSome then x i else ⟨0, c, none⟩

def agrees (x x' : Plan) : Prop :=
  ∀ i : Info, (i.starts i.round).isSome = true → x' i = x i

theorem mark_agrees (c : Bool) (x : Plan) : agrees x (mark c x) := by
  intro i hi
  simp [mark, hi]

variable {x y x' y' : Plan}

theorem play_congr (hx : agrees x x') (hy : agrees y y')
    (r : Round) (starts : Bool → Starts) (hs : ∀ p, (starts p r).isSome = true)
    (n : Nat) (b : Board) :
    play x' y' r starts n b = play x y r starts n b := by
  induction n generalizing b with
  | zero => rfl
  | succ n ih =>
    rw [play, play]
    split
    · rfl
    · dsimp only
      rw [ih]
      cases ha : b.actor <;> simp only [Bool.false_eq_true, ↓reduceIte]
      · rw [hx _ (hs false)]
      · rw [hy _ (hs true)]

theorem round_congr (hx : agrees x x') (hy : agrees y y') (ω : Chance) :
    nextRound x' y' ω = nextRound x y ω := by
  funext s r
  unfold nextRound
  dsimp only
  rw [play_congr hx hy r _ (by intro p; simp)]

theorem payoff_congr (hx : agrees x x') (hy : agrees y y') :
    payoff x' y' = payoff x y := by
  unfold payoff margin
  simp_rw [round_congr hx hy]

def avg {S : Type} [Fintype S] (s : MatrixGame.Mix S) (g : S → ℝ) := ∑ i, s.val i * g i

theorem avg_map {S : Type} [Fintype S] (f : S → S) (s : MatrixGame.Mix S) (g : S → ℝ) :
    avg (stdSimplex.map f s) g = avg s (g ∘ f) := by
  change (∑ i, FunOnFinite.linearMap ℝ ℝ f s.val i * g i) = _
  unfold avg
  rw [← Finset.sum_fiberwise Finset.univ f (fun i => s.val i * (g ∘ f) i)]
  apply Finset.sum_congr rfl
  intro i _
  rw [FunOnFinite.linearMap_apply_apply, Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro j hj
  have h : f j = i := (Finset.mem_filter.mp hj).2
  simp [h]

theorem expected_avg {S : Type} [Fintype S] (M : S → S → ℝ) (s z : MatrixGame.Mix S) :
    MatrixGame.expected M s z = avg s (fun i => avg z (M i)) := rfl

abbrev Weight := Set.Icc (0 : ℝ) 1

def vary (s : Strategy) (t : Weight) : Strategy :=
  ⟨_, (convex_stdSimplex ℝ Plan) (stdSimplex.map (mark true) s).property
    (stdSimplex.map (mark false) s).property t.property.1
    (sub_nonneg.mpr t.property.2) (add_sub_cancel ..)⟩

theorem avg_vary (s : Strategy) (t : Weight) (g : Plan → ℝ) :
    avg (vary s t) g = t.val * avg s (g ∘ mark true) +
      (1 - t.val) * avg s (g ∘ mark false) := by
  rw [← avg_map, ← avg_map]
  simp only [avg, vary, Pi.add_apply, Pi.smul_apply, smul_eq_mul,
    add_mul, mul_assoc, Finset.sum_add_distrib, Finset.mul_sum]

def absent : Info := ⟨false, 0, 0, fun _ => 0, fun _ => none, fun _ _ => none⟩

def readMark (p : Plan) : ℝ := if (p absent).place then 1 else 0

theorem recover (s : Strategy) (t : Weight) : avg (vary s t) readMark = t.val := by
  rw [avg_vary]
  simp [avg, readMark, mark, absent, s.property.2]

theorem vary_injective (s : Strategy) : Function.Injective (vary s) := by
  intro t u h
  apply Subtype.ext
  rw [← recover s t, ← recover s u, h]

theorem avg_comp {S : Type} [Fintype S] (M : S → S → ℝ)
    (f : S → S) (z : MatrixGame.Mix S) (h : ∀ i j, M (f i) j = M i j) :
    (fun i => avg z (M i)) ∘ f = (fun i => avg z (M i)) := by
  funext i
  exact congrArg (avg z) (funext (h i))

theorem vary_left_aux (M : Plan → Plan → ℝ)
    (hM : ∀ c i j, M (mark c i) j = M i j) (s z : Strategy) (t : Weight) :
    MatrixGame.expected M (vary s t) z = MatrixGame.expected M s z := by
  rw [expected_avg, expected_avg]
  rw [avg_vary, avg_comp M _ z (hM true), avg_comp M _ z (hM false)]
  ring

theorem vary_left (s z : Strategy) (t : Weight) :
    value (vary s t) z = value s z :=
  vary_left_aux payoff (fun c i _ => payoff_congr (mark_agrees c i) (fun _ _ => rfl)) s z t

theorem vary_right (s z : Strategy) (t : Weight) :
    value z (vary s t) = value z s := by
  unfold value
  rw [expected_avg, expected_avg]
  apply congrArg (avg z)
  funext i
  have hg (c : Bool) : (payoff i) ∘ mark c = payoff i := by
    funext j
    exact payoff_congr (fun _ _ => rfl) (mark_agrees c j)
  rw [avg_vary, hg, hg]
  ring

theorem vary_nash {s z : Strategy} (h : IsNash s z) (t u : Weight) :
    IsNash (vary s t) (vary z u) := by
  simp only [IsNash, vary_right, vary_left]
  exact h

end Redundancy

open Redundancy

/-- Either player may independently encode any real number in [0,1] in
their plan distribution without changing the equilibrium payoff. -/
theorem many_equilibria : Nonempty ((Weight × Weight) ↪ Equilibria) := by
  obtain ⟨s,z,h⟩ := exists_nash
  refine ⟨⟨fun p => ⟨(vary s p.1, vary z p.2), vary_nash h _ _⟩, ?_⟩⟩
  intro p q hpq
  exact Prod.ext (vary_injective s (congrArg (fun a : Equilibria => a.val.1) hpq))
    (vary_injective z (congrArg (fun a : Equilibria => a.val.2) hpq))

theorem infinite_equilibria : Infinite Equilibria := by
  haveI : Infinite Weight := Set.Icc.infinite (by norm_num : (0 : ℝ) < 1)
  obtain ⟨f⟩ := many_equilibria
  exact Infinite.of_injective f f.injective

open Cardinal

theorem equilibrium_cardinality : #Equilibria = 𝔠 := by
  obtain ⟨f⟩ := many_equilibria
  apply size_of_interval (fun t => f (t,t))
  intro a b h
  exact congrArg Prod.fst (f.injective h)

end LostCities
