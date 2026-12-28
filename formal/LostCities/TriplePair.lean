import LostCities.Triple

/-! Attaining the maximum joint score with prescribed opening counts.
The plans are the same for all deals. The existence witness is a different
permutation when the required overlap changes. Numbered colors are visited
in the orders 0,2,3,4,1 and 1,4,3,2,0. A lone player takes 8,9,10. When
both claim the color they split the top six numbers 5,7,10 and 6,8,9. -/
namespace LostCities.Budget.Triple.Pair
open Counts Finish

private def base : Card → Card := ![
    6,7,8,24,25,26,27,28,21,22,
    23,36,37,38,39,40,0,1,2,3,
    4,5,12,13,14,15,16,17,29,41,
    18,9,19,10,20,11,54,33,55,34,
    56,35,42,45,43,46,44,47,30,57,
    31,58,32,59,48,49,50,51,52,53]

private def reverseBase : Card → Card := ![
    16,17,18,19,20,21,0,1,2,31,
    33,35,22,23,24,25,26,27,30,32,
    34,8,9,10,3,4,5,6,7,28,
    48,50,52,37,39,41,11,12,13,14,
    15,29,42,44,46,43,45,47,54,55,
    56,57,58,59,36,38,40,49,51,53]

set_option maxRecDepth 4000 in
private def fixed : Deal where
  toFun := base
  invFun := reverseBase
  left_inv := by exact (by decide : ∀ c : Card, reverseBase (base c) = c)
  right_inv := by exact (by decide : ∀ c : Card, base (reverseBase c) = c)

private def splitRanks : Equiv.Perm (Fin 12) where
  toFun := ![0,1,2,3,4,5,6,8,11,7,9,10]
  invFun := ![0,1,2,3,4,5,6,9,7,10,11,8]
  left_inv := by decide
  right_inv := by decide

private def highRow : Equiv.Perm (Fin 12) where
  toFun := ![0,1,2,3,4,5,9,10,11,6,7,8]
  invFun := ![0,1,2,3,4,5,9,10,11,6,7,8]
  left_inv := by decide
  right_inv := by decide

private def coord : Card ≃ Color × Fin 12 where
  toFun := fun c => (color c,⟨c.val%12,by omega⟩)
  invFun := fun x => ⟨12*x.1.val+x.2.val,by omega⟩
  left_inv := by
    intro c
    apply Fin.ext
    simp only [color]; omega
  right_inv := by
    rintro ⟨a,b⟩
    apply Prod.ext <;> apply Fin.ext <;> simp only [color] <;> omega

def order : Color → Color := ![0,4,1,2,3]

def chosen (j k : Fin 6) (p : Bool) (i : Color) : Bool :=
  if p then decide (4 - (order i).val < k.val) else decide ((order i).val < j.val)

private def award (a b : Bool) : Equiv.Perm (Fin 12) :=
  if a then if b then splitRanks else highRow else Equiv.refl _

private def mapping (f : Color → Equiv.Perm (Fin 12)) : Equiv.Perm (Color × Fin 12) where
  toFun := fun x => (x.1,f x.1 x.2)
  invFun := fun x => (x.1,(f x.1).symm x.2)
  left_inv := by rintro ⟨i,r⟩; simp
  right_inv := by rintro ⟨i,r⟩; simp

private def relabel (f : Color → Equiv.Perm (Fin 12)) : Deal :=
  coord.trans ((mapping f).trans coord.symm)

def change (j k : Fin 6) (i : Color) :=
  award (chosen j k false i) (chosen j k true i)

def deck (j k : Fin 6) : Deal := fixed.trans (relabel (change j k))

def position (p : Bool) (i : Fin 8) : Card :=
  ⟨i.val + (if p then 8 else 0),by split <;> omega⟩

private def raw (j k : Fin 6) (p : Bool) (i : Fin 8) : Card :=
  deck j k (position p i)

set_option maxRecDepth 4000 in
set_option maxHeartbeats 900000 in
private theorem sorted : ∀ j k : Fin 6, ∀ p : Bool, ∀ a b : Fin 8,
    a < b → raw j k p a ≤ raw j k p b := by decide

def kit (j k : Fin 6) : Kit where
  deck := deck j k
  reserved := fun p i => raw j k p (slot i)
  hand := by
    intro p i
    have hf : (List.ofFn (raw j k p)).mergeSort = List.ofFn (raw j k p) := by
      apply List.mergeSort_eq_self
      apply List.pairwise_ofFn.mpr
      exact sorted j k p
    change ((List.ofFn (raw j k p)).mergeSort)[(slot i).val]'(by simp) = _
    simp only [hf,List.getElem_ofFn]

def prize (j k : Fin 6) (p : Bool) (i : Color) : ℤ :=
  if chosen j k (!p) i then (if p then 3 else 2) else 7

set_option maxRecDepth 8000 in
set_option maxHeartbeats 3000000 in
theorem record (p : Bool) (j k : Fin 6) :
    ∀ i : Color, if chosen j k p i then
      (result (kit j k) p (target j k p) i).length = 3 ∧
      score (result (kit j k) p (target j k p) i) = prize j k p i
      else result (kit j k) p (target j k p) i = [] := by
  cases p <;> fin_cases j <;> fin_cases k <;> decide

end LostCities.Budget.Triple.Pair
