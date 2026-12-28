import LostCities.CountUpper
import LostCities.Collector

/-! Sharp universal floor for the number of expeditions. "Uniform" refers to
the support of a strategy, all rival plans, and all shuffles. The additional
score statements refer to Nash equilibria of the original zero-sum game. -/
noncomputable section
open scoped Classical
namespace LostCities.OpeningTarget
open Counts Denial

def Uniform (p : Bool) (s : Strategy) (P : ℕ → Prop) : Prop :=
  ∀ a, 0 < s.val a → ∀ b ω r, P (count p a b ω r)

/-- The target can be specified exactly, even when the opponent is chosen
after the collector's deterministic policy has been revealed. -/
theorem collector_exact (p : Bool) {k : ℕ} (hk : k ≤ 3) :
    Uniform p (purePlan (Collector.plan k)) (fun n => n = k) := by
  intro a ha b ω r
  have he : a = Collector.plan k := by
    by_contra hn
    simp [purePlan,hn] at ha
  subst a
  apply Collector.force_count p hk
  cases p <;> rfl

theorem some_weight (s : Strategy) : ∃ a, 0 < s.val a := by
  by_contra! h
  have ht := Finset.sum_nonpos (s := Finset.univ) (fun a _ => h a)
  rw [s.property.2] at ht
  exact not_lt.mpr ht zero_lt_one

/-- A fixed counterplan defeats every hard minimum of four or five on
a positive-probability event, even simultaneously in all three rounds. -/
theorem no_floor_four (p : Bool) (s : Strategy) :
    ¬ Uniform p s (fun n => 4 ≤ n) := by
  obtain ⟨a,ha⟩ := some_weight s
  obtain ⟨ω,hω⟩ := three_ceiling p a
  intro h
  exact (Nat.not_succ_le_self 3) ((h a ha (counter p) ω 0).trans (hω 0))

/-- Classification for a general allowed set of round counts. This includes
a fixed target, an interval, and a minimum target as special cases. -/
theorem uniform_iff (p : Bool) (P : ℕ → Prop) :
    (∃ s, Uniform p s P) ↔ ∃ k, k ≤ 3 ∧ P k := by
  constructor
  · rintro ⟨s,h⟩
    obtain ⟨a,ha⟩ := some_weight s
    obtain ⟨ω,hω⟩ := three_ceiling p a
    exact ⟨_,hω 0,h a ha (counter p) ω 0⟩
  · rintro ⟨k,hk,hP⟩
    refine ⟨purePlan (Collector.plan k),fun a ha b ω r => ?_⟩
    exact (collector_exact p hk a ha b ω r).symm ▸ hP

theorem fixed_iff (p : Bool) (k : ℕ) :
    (∃ s, Uniform p s (fun n => n = k)) ↔ k ≤ 3 := by
  rw [uniform_iff]
  simp

theorem floor_iff (p : Bool) (k : ℕ) :
    (∃ s, Uniform p s (fun n => k ≤ n)) ↔ k ≤ 3 := by
  rw [uniform_iff]
  exact ⟨fun ⟨_,h,h'⟩ => h'.trans h,fun h => ⟨k,h,le_rfl⟩⟩

theorem not_zero {x y : Strategy} (h : IsNash x y) :
    ¬ Uniform false x (· = 0) ∧ ¬ Uniform true y (· = 0) := by
  obtain ⟨⟨i,ω,hi,hω⟩,⟨j,v,hj,hv⟩⟩ := equilibrium_requires_open h
  constructor
  · intro hx
    have he (r) := hx i hi (swapPlan profitPlan) ω r
    have e : totalOpens i (swapPlan profitPlan) ω false = 0 := by
      change count false i (swapPlan profitPlan) ω 0 + count false i (swapPlan profitPlan) ω 1 +
        count false i (swapPlan profitPlan) ω 2 = 0
      rw [he 0,he 1,he 2]
    omega
  · intro hy
    have he (r) := hy j hj profitPlan v r
    have e : totalOpens profitPlan j v true = 0 := by
      change count true j profitPlan v 0 + count true j profitPlan v 1 +
        count true j profitPlan v 2 = 0
      rw [he 0,he 1,he 2]
    omega

/-- A necessary condition only. We do not conclude that a fixed one-,
two-, or three-expedition plan can be score-optimal. -/
theorem fixed_nash_candidates {x y : Strategy} (h : IsNash x y) {k : ℕ}
    (fixed : Uniform false x (· = k) ∨ Uniform true y (· = k)) : 1 ≤ k ∧ k ≤ 3 := by
  have upper : k ≤ 3 := fixed.elim
    (fun hx => (fixed_iff false k).mp ⟨x,hx⟩)
    (fun hy => (fixed_iff true k).mp ⟨y,hy⟩)
  have lower : k ≠ 0 := by
    rintro rfl
    exact fixed.elim (not_zero h).1 (not_zero h).2
  omega

private theorem nonpos (p : Bool) {k : ℕ} (x y : Plan)
    (hx : (if p then y else x) = Collector.plan k) (ω : Chance) :
    earned x y ω p ≤ 0 := by
  have h (s : MatchState) (r : Round) : points (roundEnd x y ω s r) p ≤ 0 := by
    exact (Collector.round_bounds p x y hx ω s r).2.trans
      (mul_nonpos_of_nonpos_of_nonneg (by decide) (by positivity))
  exact add_nonpos (add_nonpos (h _ _) (h _ _)) (h _ _)

/-- The construction realizes the count target but is never score-optimal.
No optimal seat can even randomize exclusively over such collectors. -/
theorem needs_noncollector {x y : Strategy} (h : IsNash x y) :
    (∃ a, 0 < x.val a ∧ ∀ k, a ≠ Collector.plan k) ∧
    (∃ b, 0 < y.val b ∧ ∀ k, b ≠ Collector.plan k) := by
  obtain ⟨a,ω,ha,hω⟩ := row_scores h
  obtain ⟨b,v,hb,hv⟩ := column_scores h
  exact ⟨⟨a,ha,fun _ eq => (not_lt.mpr (nonpos false _ _ eq ω)) hω⟩,
    ⟨b,hb,fun _ eq => (not_lt.mpr (nonpos true _ _ eq v)) hv⟩⟩

theorem collector_not_nash (k : ℕ) (z : Strategy) :
    ¬ IsNash (purePlan (Collector.plan k)) z ∧ ¬ IsNash z (purePlan (Collector.plan k)) := by
  constructor
  · intro h
    obtain ⟨a,ha,ne⟩ := (needs_noncollector h).1
    simp [purePlan,ne k] at ha
  · intro h
    obtain ⟨a,ha,ne⟩ := (needs_noncollector h).2
    simp [purePlan,ne k] at ha

end LostCities.OpeningTarget
