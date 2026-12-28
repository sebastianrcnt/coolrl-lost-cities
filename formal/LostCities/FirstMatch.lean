import LostCities.FirstDeal
import LostCities.Absolute

/-! Seat-independent score bounds. Each deal depends only on the fixed
alternative plan and information through the start of its round. -/
noncomputable section
namespace LostCities.First
open Finish

def L (p : Bool) (x y : Plan) := if p then y else x
def R (p : Bool) (x y : Plan) := if p then x else y
def endAt (p : Bool) (x y : Plan) := roundEnd (L p x y) (R p x y)
def advance (p : Bool) (x y : Plan) := nextRound (L p x y) (R p x y)

theorem add (p : Bool) (x y : Plan) (ω : Chance) (s : MatchState) (r : Round) :
    signed p (advance p x y ω s r).margin =
    signed p s.margin + lead p (endAt p x y ω s r) := by
  change signed p (s.margin + points (endAt p x y ω s r) false -
    points (endAt p x y ω s r) true) = _
  cases p <;> simp [signed,lead] <;> omega

def rev (d : Deal) := (reverseChance (fun _ => (d,false)) 0).1

theorem rev_hand (d : Deal) (p : Bool) : initialHand (rev d) p = initialHand d (!p) :=
  congrArg (fun b : Board => b.hand p) (flip_deal d false initialMatch.past)

theorem rev_eq (ω : Chance) (r : Round) (d : Deal) (e : (ω r).1 = rev d) :
    (reverseChance ω r).1 = d := by
  change rev (ω r).1 = d
  rw [e]
  exact congrArg (fun v : Chance => (v 0).1) (reverse_twice (fun _ => (d,false)))

theorem flipped (x y : Plan) (ω : Chance) (s : MatchState) (r : Round) :
    lead false (endAt false x (swapPlan y) ω s r) =
    lead true (roundEnd y (swapPlan x) (reverseChance ω) (flipMatch s) r) := by
  have h := flip_roundEnd x (swapPlan y) ω s r
  rw [swapPlan_swapPlan] at h
  rw [h]; rfl

theorem first (p : Bool) (d : Deal) (x : Plan) :
    ∃ (y : Plan) (e : Deal), initialHand e p = initialHand d p ∧
      ∀ ω : Chance, ω 0 = (e,p) → lead p (endAt p x y ω initialMatch 0) ≤ 420 := by
  cases p with
  | true => exact bad_start d true x
  | false =>
    obtain ⟨y,e,hand,h⟩ := bad_start d false (swapPlan x)
    refine ⟨swapPlan y,rev e,(rev_hand _ _).trans hand,fun ω he => ?_⟩
    rw [flipped]
    have eq : reverseChance ω 0 = (e,true) :=
      Prod.ext (rev_eq _ _ _ (by rw [he])) (by simp [reverseChance,he])
    exact h _ eq

def guardPlan (p : Bool) := if p then Isolation.block pool else swapPlan (Isolation.block pool)
theorem next_deal (p : Bool) (x : Plan) (s : MatchState) (r : Round) :
    ∃ d, initialHand d (!p) = gift ∧ ∀ ω : Chance, ω r = (d,!p) →
      lead p (endAt p x (guardPlan p) ω s r) ≤ -26 := by
  cases p with
  | true =>
    obtain ⟨d,h,z⟩ := later x s r
    exact ⟨d,h,fun ω e => z ω (congrArg Prod.fst e) (congrArg Prod.snd e)⟩
  | false =>
    obtain ⟨d,h,z⟩ := later (swapPlan x) (flipMatch s) r
    refine ⟨rev d,(rev_hand _ _).trans h,fun ω he => ?_⟩
    change lead false (endAt false x (swapPlan _) ω s r) ≤ _
    rw [flipped]
    exact z _ (rev_eq _ _ _ (by rw [he])) (by simp [reverseChance,he])

theorem current (p : Bool) (x y : Plan) (s : MatchState) (r : Round) (ω ν : Chance)
    (h : ω r = ν r) : advance p x y ω s r = advance p x y ν s r := by
  simp only [advance,nextRound,h]

def path (p : Bool) (x y z : Plan) (ω : Chance) :=
  let s := advance p x y ω initialMatch 0
  let t := advance p x z ω s 1
  signed p (advance p x z ω t 2).margin

theorem adverse (p : Bool) (d : Deal) (x : Plan) :
    ∃ (y : Plan) (ω : Chance), initialHand (ω 0).1 p = initialHand d p ∧
      (ω 0).2 = p ∧ initialHand (ω 1).1 (!p) = gift ∧ initialHand (ω 2).1 (!p) = gift ∧
      path p x y (guardPlan p) ω ≤ 368 := by
  let z := guardPlan p
  obtain ⟨y,e,hand,h⟩ := first p d x
  let s := advance p x y (fun _ => (e,p)) initialMatch 0
  obtain ⟨f,g1,h1⟩ := next_deal p x s 1
  let t := advance p x z (fun _ => (f,!p)) s 1
  obtain ⟨g,g2,h2⟩ := next_deal p x t 2
  let ω : Chance := fun r => if r = 0 then (e,p) else if r = 1 then (f,!p) else (g,!p)
  refine ⟨y,ω,hand,rfl,g1,g2,?_⟩
  have hs : advance p x y ω initialMatch 0 = s := current _ _ _ _ _ _ _ rfl
  have ht : advance p x z ω s 1 = t := current _ _ _ _ _ _ _ rfl
  have a : signed p s.margin ≤ 420 := by
    rw [← hs,add,show signed p initialMatch.margin = 0 by cases p <;> rfl,zero_add]
    exact h ω rfl
  have b : signed p t.margin ≤ 394 := by
    rw [← ht,add]
    exact (add_le_add a (h1 ω rfl)).trans (by decide)
  unfold path
  dsimp only
  rw [hs,ht,add]
  exact (add_le_add b (h2 ω rfl)).trans (by decide)

end LostCities.First
