import LostCities.HandBook

/-! Sharp guarantees conditional on an initially favorable hand. -/
noncomputable section
open scoped Classical
namespace LostCities.SafeStart
open OpeningTarget Finish

/-- Any hand listed in canonical increasing order has a real deal. -/
theorem realize (h : Hand) (mono : StrictMono h) (p : Bool) :
    ∃ d : Deal, initialHand d p = h := by
  let l := List.ofFn h
  let u := l.toFinsetᶜ.toList
  have hn : l.Nodup := List.nodup_ofFn.mpr mono.injective
  have nd : (l ++ u).Nodup :=
    hn.append (Finset.nodup_toList _) (by rw [List.disjoint_left];simp [u])
  have len : (l ++ u).length = 60 := by
    rw [List.length_append,show u.length = l.toFinsetᶜ.card by simp [u],
      Finset.card_compl,List.toFinset_card_of_nodup hn]
    simp [Card,l]
  obtain ⟨d,hd⟩ := Denial.as_deal _ nd len
  have eq : (fun i : Fin 8 => d ⟨i.val + 0,by omega⟩) = h := by
    funext i
    have hh := congrArg (fun l => l[i.val]?) hd
    simp only [l,List.getElem?_append_left (show i.val < (List.ofFn h).length by simp),
      List.getElem?_eq_getElem (show i.val < (List.ofFn d).length by simp;omega),
      List.getElem?_eq_getElem (show i.val < (List.ofFn h).length by simp),
      List.getElem_ofFn,Option.some.injEq] at hh
    exact hh
  have sorted : (List.ofFn h).mergeSort = List.ofFn h :=
    List.mergeSort_eq_self (· ≤ ·) (List.pairwise_ofFn.mpr (fun _ _ hlt => (mono hlt).le))
  have obtain0 : initialHand d false = h := by
    funext i
    simp only [initialHand,Bool.false_eq_true,↓reduceIte,eq,sorted,List.getElem_ofFn]
  cases p with
  | false => exact ⟨d,obtain0⟩
  | true =>
    refine ⟨(reverseChance (fun _ => (d,false)) 0).1,?_⟩
    have hf := congrArg (fun u : Board => u.hand true) (flip_deal d false initialMatch.past)
    exact hf.trans obtain0

theorem outcome (p : Bool) (a : Plan) (ha : 0 < (purePlan baseline).val a) (b : Plan)
    (ω : Chance) (r : Round) :
    let h := initialHand (ω r).1 p
    (finalBoard p a b ω r).cols p = schedule h (book h) 8 := by
  have eq : a = baseline := by
    by_contra ne
    simp [purePlan,ne] at ha
  have hx : (if p then (if p then a else b) else (if p then b else a)) = baseline := by
    cases p <;> exact eq
  exact execute p _ _ r (prior (if p then b else a) (if p then a else b) ω r) ω hx

theorem safe_policy (p : Bool) : OwnGuarantee p (purePlan baseline) 0 := by
  intro a ha b ω
  have pos (r : Round) : 0 ≤ points (finalBoard p a b ω r) p := by
    unfold points
    apply Finset.sum_nonneg
    intro j _
    rw [outcome p a ha b ω r]
    exact safe_book _ _
  rw [as_sum]
  exact add_nonneg (add_nonneg (pos 0) (pos 1)) (pos 2)

def one : Hand := ![0,1,2,7,8,9,10,11]
def two : Hand := ![0,9,10,11,12,21,22,23]

theorem one_mono : StrictMono one :=
  fun i j h => (by decide : ∀ i j, i < j → one i < one j) i j h

theorem two_mono : StrictMono two :=
  fun i j h => (by decide : ∀ i j, i < j → two i < two j) i j h

theorem one_points : valuation one 0 (fun _ => true) = 100 := by decide

theorem two_points :
    valuation two 0 (fun _ => true) = 14 ∧ valuation two 1 (fun _ => true) = 14 := by decide

/-- A lower bound can be certified by any one subset of the hand per
color. The baseline attains all such certificates simultaneously. -/
theorem certified {d : Deal} {p : Bool} {h : Hand} {k : ℕ} {v : ℤ}
    (tie : Bool) (pos : 0 < v) (hand : initialHand d p = h)
    (S : Finset Color) (sz : k ≤ S.card)
    (good : ∀ j ∈ S, ∃ m : Mask, v ≤ valuation h j m) :
    Guarantee d p tie k v (purePlan baseline) := by
  intro a ha b ω start _
  have cols := outcome p a ha b ω 0
  dsimp only at cols
  rw [start,hand] at cols
  apply sz.trans
  apply Finset.card_le_card
  intro j hj
  obtain ⟨m,hm⟩ := good j hj
  have z := hm.trans (optimal_book h j m)
  unfold valuation at z
  rw [← cols] at z
  refine Finset.mem_filter.mpr ⟨Finset.mem_univ _,?_,z⟩
  intro empty
  rw [empty,show score [] = 0 from rfl] at z
  exact pos.not_ge z

/-- One fixed policy, both seats and both possible starters. Wagers,
6,7,8,9,10 secure 100 points in one color. Wager,8,9,10 in each of
two colors secure 14 points apiece. -/
theorem sharp_baseline (p tie : Bool) (k : ℕ) (v : ℤ) (pos : 0 < v) :
    (∃ d, Guarantee d p tie k v (purePlan baseline)) ↔
    k = 0 ∨ (k = 1 ∧ v ≤ 100) ∨ (k = 2 ∧ v ≤ 14) := by
  constructor
  · rintro ⟨d,g⟩
    exact hand_limits g pos
  rintro (rfl|⟨rfl,le⟩|⟨rfl,le⟩)
  · exact ⟨Equiv.refl _,fun _ _ _ _ _ _ => Nat.zero_le _⟩
  · obtain ⟨d,hd⟩ := realize one one_mono p
    refine ⟨d,certified tie pos hd {0} (by decide) ?_⟩
    intro j hj
    obtain rfl := Finset.mem_singleton.mp hj
    exact ⟨_,le.trans_eq one_points.symm⟩
  · obtain ⟨d,hd⟩ := realize two two_mono p
    refine ⟨d,certified tie pos hd {0,1} (by decide) ?_⟩
    intro j hj
    simp only [Finset.mem_insert,Finset.mem_singleton] at hj
    rcases hj with rfl|rfl
    · exact ⟨_,le.trans_eq two_points.1.symm⟩
    · exact ⟨_,le.trans_eq two_points.2.symm⟩

/-- Requiring a globally nonnegative own match score costs nothing
in terms of the best first-hand guarantees for individual expeditions. -/
theorem safe_frontier (p tie : Bool) (k : ℕ) (v : ℤ) (pos : 0 < v) :
    (∃ d s, OwnGuarantee p s 0 ∧ Guarantee d p tie k v s) ↔
    k = 0 ∨ (k = 1 ∧ v ≤ 100) ∨ (k = 2 ∧ v ≤ 14) := by
  constructor
  · rintro ⟨d,s,_,g⟩
    exact hand_limits g pos
  intro bound
  obtain ⟨d,h⟩ := (sharp_baseline p tie k v pos).mpr bound
  exact ⟨d,_,safe_policy p,h⟩

end LostCities.SafeStart
