import LostCities.Quotas

/-! Specialization of the eligible-card collector to unrestricted openings. -/
noncomputable section
namespace LostCities.Collector
open Counts

def plan (k : ℕ) : Plan := Selection.plan (fun _ => True) k

theorem round_result (p : Bool) {k : ℕ} (x y : Plan)
    (hx : (if p then y else x) = plan k) (ω : Chance) (s : MatchState) (r : Round) :
    (k ≤ 3 → opened (roundEnd x y ω s r) p = k) ∧
      ∀ j, ((roundEnd x y ω s r).cols p j).length ≤ 1 := by
  have z := Selection.round_result (fun _ => True) p x y (k := k) hx ω s r
  exact ⟨fun hk => z.1 ((Selection.no_threshold k).mpr hk),fun j => (z.2 j).1⟩

theorem force_count (p : Bool) {k : ℕ} (hk : k ≤ 3) (x y : Plan)
    (hx : (if p then y else x) = plan k) (ω : Chance) (s : MatchState) (r : Round) :
    opened (roundEnd x y ω s r) p = k :=
  (round_result p x y hx ω s r).1 hk

theorem round_bounds (p : Bool) {k : ℕ} (x y : Plan)
    (hx : (if p then y else x) = plan k) (ω : Chance) (s : MatchState) (r : Round) :
    let b := roundEnd x y ω s r;
    (-(40 : ℤ) * opened b p ≤ points b p ∧ points b p ≤ -(10 : ℤ) * opened b p) :=
  Selection.round_bounds (fun _ => True) p x y (k := k) hx ω s r

theorem earned_bounds (p : Bool) {k : ℕ} (hk : k ≤ 3) (x y : Plan)
    (hx : (if p then y else x) = plan k) (ω : Chance) :
    -(120 : ℤ) * k ≤ earned x y ω p ∧ earned x y ω p ≤ -(30 : ℤ) * k :=
  Selection.earned_bounds (fun _ => True) p ((Selection.no_threshold k).mpr hk) x y hx ω

end LostCities.Collector
