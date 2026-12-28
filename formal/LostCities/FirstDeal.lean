import LostCities.FirstBounds

/-! One hand which can either give away 234 points, or keep the other
seat at zero and earn at least 26, on the same physical deal. -/
namespace LostCities.First
open OpenChoice SafeStart Recovery Isolation Budget Denial

def gift : Hand := ![7,12,13,24,25,36,37,48]
def weak : Hand := ![0,1,2,3,4,5,6,14]
def run : List Card := [8,9,10,11,20,21,22,23,32,33,34,35,43,44,45,46,47,55,56,57,58,59]
def spare : List Card := [15,16,17,18,19,26,27,28,29,30,31,38,39,40,41,42,49,50,51,52,53,54]
def pool : Finset Card := (List.ofFn weak ++ spare).toFinset
def order := (List.ofFn gift ++ List.ofFn weak) ++ (run ++ spare)

theorem len : order.length = 60 := rfl
theorem nodup : order.Nodup := by decide +kernel
noncomputable def pack := Classical.choose (as_deal order nodup len)
theorem unpack : List.ofFn pack = order := Classical.choose_spec (as_deal order nodup len)

theorem pockets (p : Bool) : initialHand pack p = if p then weak else gift := by
  let f := fun i : Fin 8 => pack ⟨i.val + (if p then 8 else 0),by split <;> omega⟩
  have eq : f = if p then weak else gift := by
    funext i
    let j : Card := ⟨i.val + (if p then 8 else 0),by split <;> omega⟩
    have he : f i = (List.ofFn pack)[j.val]'(by simp) := by rw [List.getElem_ofFn]
    rw [he]
    have he' := congrArg (fun l => l[j.val]?) unpack
    dsimp only at he'
    rw [List.getElem?_eq_getElem (by simp),List.getElem?_eq_getElem (by rw [len];exact j.isLt),
      Option.some.injEq] at he'
    rw [he']
    cases p <;> fin_cases i <;> rfl
  have sort : (List.ofFn f).mergeSort = List.ofFn f := by
    apply List.mergeSort_eq_self
    apply List.pairwise_ofFn.mpr
    rw [eq]; cases p <;> decide
  funext i
  change ((List.ofFn f).mergeSort)[i.val]'_ = _
  simp only [sort,List.getElem_ofFn]
  exact congrFun eq i

theorem init (p : Bool) (h : Bool → History) :
    Lock pool (deal pack p h) run spare ∧
    Track pool (deal pack p h) run ∧
    (deal pack p h).stock = run ++ spare := by
  constructor
  · constructor
    · intro j c e; cases e
    · change ∀ j, initialHand pack true j ∈ pool
      rw [pockets]; decide +kernel
    · intro j c e;cases e
    · intro c hc; exact List.mem_toFinset.mpr (List.mem_append_right _ hc)
    · change Isolation.Ready pool (fun _ => []) (initialHand pack false 0) run
      rw [pockets]
      simp only [run,Isolation.Ready]
      (repeat' apply And.intro) <;> decide +kernel
    · change 22 ≤ 22 + (if p then 1 else 2)
      omega
  · constructor
    · constructor
      · intro j c e; cases e
      · change Strong pool (initialHand pack false 0)
        rw [pockets]; unfold Strong; decide +kernel
      · intro c _
        have h : ∀ d : Card, d ∈ run → Strong pool d := by unfold Strong; decide +kernel
        exact h _ ‹_›
      · exact Nat.le_add_left _ _
    · change (List.ofFn pack).drop 16 = _
      rw [unpack];rfl

theorem poolBound (b : Board) (fund : Paid b) (h : done pool b) :
    points b true - points b false ≤ -26 := by
  have each (k : Color) : score (b.cols true k) ≤ 0 := by
    let w (f : Card → ℕ) := fun c => if c ∈ pool ∧ color c = k then f c else 0
    have bound (f : Card → ℕ) : worth f (b.cols true k) ≤ ∑ c, w f c := by
      have eq : worth f (b.cols true k) = worth (w f) (b.cols true k) := by
        unfold worth
        congr 1
        exact List.map_congr_left fun c hc => (if_pos (h.1 _ _ hc)).symm
      rw [eq]
      exact (Finset.single_le_sum (f := fun j => worth (w f) (b.cols true j))
        (fun _ _ => Nat.zero_le _) (Finset.mem_univ _)).trans (available b fund _)
    have mass : (b.cols true k |>.map rank).sum ≤ 20 := by
      apply (bound rank).trans
      rw [← List.sum_ofFn]
      fin_cases k <;> decide +kernel
    have size : (b.cols true k).length ≤ 7 := by
      have le := bound (fun _ => 1)
      have small : (∑ c, w (fun _ => 1) c) ≤ 7 := by
        rw [← List.sum_ofFn]
        fin_cases k <;> decide +kernel
      simpa [worth] using le.trans small
    unfold score
    split
    · exact le_rfl
    rw [if_neg (by omega),add_zero]
    exact mul_nonpos_of_nonpos_of_nonneg (by omega) (by positivity)
  have low := numeric_floor h.2.1
  have hi : points b true ≤ 0 := Finset.sum_nonpos (fun k _ => each k)
  have m := h.2.2
  unfold points at *
  omega

theorem later (u : Plan) (s : MatchState) (r : Round) :
    ∃ d : Deal, initialHand d false = gift ∧ ∀ ω : Chance, (ω r).1 = d →
      (ω r).2 = false →
      let b := roundEnd (Isolation.block pool) u ω s r
      points b true - points b false ≤ -26 := by
  let p := if s.margin = 0 then false else decide (s.margin < 0)
  let b := deal pack p s.past
  let st := fun q => Function.update (s.starts q) r (some (b.hand q))
  obtain ⟨h,tr,hp⟩ := init p s.past
  obtain ⟨l,perm,ok⟩ := First.deny (r := r) u st 400 h (by rw [hp]) tr
    (by unfold clock;rw [hp];change 2*44 ≤ _;omega)
  obtain ⟨d,hd⟩ := real_deal pack l perm
  refine ⟨d,?_,fun ω he ht => ?_⟩
  · exact (congrArg (fun q => q.hand false) (hd p s.past)).trans (pockets false)
  apply poolBound _ (paid _ _ _ _ _)
  simp only [roundEnd,he,ht,hd]
  exact ok

noncomputable def give := byHand (fun _ _ => true)

theorem give_score (p : Bool) (x y : Plan) (ω : Chance) (s : MatchState) (r : Round)
    (use : (if p then y else x) = give) (gifted : initialHand (ω r).1 p = gift) :
    points (roundEnd x y ω s r) p = -234 := by
  unfold points
  rw [executeBy (fun _ _ => true) p x y r s ω use,gifted]
  rw [← List.sum_ofFn]
  decide +kernel
end LostCities.First
