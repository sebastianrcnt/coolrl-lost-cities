import LostCities.SignalDraw
import LostCities.FullSupport
import LostCities.PublicLoss

/-! A reachable distinction between security and pointwise dominance.
The opponent can voluntarily open a wager on the signal of a pile draw. -/
noncomputable section
open scoped Classical
namespace LostCities.Finish.Signal.Witness
open Counts LastTurn Budget

def b := trace 0 43
def a : Move := ⟨0,true,some 0⟩
def wedge : Move := ⟨0,true,none⟩

theorem reached : Visit (policy 0) (late 0 a) sample 357 b :=
  visit_before 0 a 43 le_rfl
theorem stock : b.stock.length = 1 := (trace_clock 0 43 (by decide)).1
theorem actor : b.actor = true := (trace_clock 0 43 (by decide)).2

private theorem first (p : Bool) :
    (trace 0 0).hand p 0 = (if p then 8 else 0) ∧
    (trace 0 0).hand false 6 = 6 ∧ (trace 0 0).hand true 2 = 24 ∧
    (trace 0 0).hand false 7 = 7 := by
  let d := (sample 2).1
  let raw : Bool → Hand := fun q i => d ⟨i.val + (if q then 8 else 0),by split <;> omega⟩
  have eq : initialHand d = raw := by
    funext q i
    have sorted : (List.ofFn (raw q)).mergeSort = List.ofFn (raw q) := by
      apply List.mergeSort_eq_self
      apply List.pairwise_ofFn.mpr
      cases q <;> decide
    change ((List.ofFn (raw q)).mergeSort)[i.val]'(by simp) = _
    simp only [sorted,List.getElem_ofFn]
  change initialHand d p 0 = _ ∧ initialHand d false 6 = 6 ∧
    initialHand d true 2 = 24 ∧ initialHand d false 7 = 7
  rw [eq]
  cases p <;> decide

private theorem next (n : ℕ) :
    trace 0 (n+1) = step (trace 0 n) 2 ⟨n%400,by omega⟩ drawOnly := by
  rw [trace]
  simp [request]

theorem same (n : ℕ) (p : Bool) :
    (trace 0 n).hand p 0 = (if p then 8 else 0) ∧
    (∀ i, (trace 0 n).cols p i = []) := by
  induction n with
  | zero => exact ⟨(first p).1,fun _ => rfl⟩
  | succ n ih =>
    rw [next]
    simp only [step,resolve,drawOnly]
    split <;> by_cases h : p = (trace 0 n).actor
    all_goals first | simp only [Function.update_of_ne h]; exact ih | subst p; simp [ih]

theorem two_slots (n : ℕ) :
    (trace 0 n).hand false 6 = 6 ∧ (trace 0 n).hand true 2 = 24 := by
  induction n with
  | zero => exact ⟨(first false).2.1,(first false).2.2.1⟩
  | succ n ih =>
    rw [next]
    simp only [step,resolve,drawOnly]
    split <;> cases (trace 0 n).actor <;> simp [ih]

private theorem pile (n : ℕ) : (trace 0 (n+1)).pile 0 ≠ [] := by
  induction n with
  | zero =>
    rw [next]
    have eq : (trace 0 0).actor = false := rfl
    simp [step,resolve,drawOnly,eq,(first false).2.2.2,show color 7 = 0 from rfl]
  | succ n ih =>
    rw [next]
    simp only [step,resolve,drawOnly]
    split <;> simp only [Bool.false_eq_true,↓reduceIte]
    all_goals
      by_cases h : (0 : Color) = color ((trace 0 (n+1)).hand (trace 0 (n+1)).actor 7)
      · rw [h,Function.update_self]; simp
      · rw [Function.update_of_ne h]; exact ih

theorem no_cols (p : Bool) (j : Color) : b.cols p j = [] := (same 43 p).2 j
theorem slot (p : Bool) : b.hand p 0 = (if p then 8 else 0) := (same 43 p).1

theorem legal_a : legal b a = true := by
  have gen : ∀ n, 0 < n → (trace 0 n).pile 0 ≠ [] := by
    rintro (_|n) hn
    · omega
    · exact pile n
  have hp := gen 43 (by decide)
  rw [← b] at hp
  have can (d : Board) (he : ∀ p i, d.cols p i = []) (h : d.pile 0 ≠ []) :
      legal d a = true := by simp [legal,a,he,playable,h]
  exact can b no_cols hp

theorem cost : gain b a = -13 := by
  rw [gain_play legal_a rfl,actor,show a.slot = 0 from rfl,slot,increment,no_cols]
  rfl

private theorem late_fee (b : Board) (stock : b.stock.length = 1) (actor : b.actor = true)
    (legal_a : legal b a = true) (no_cols : ∀ p j, b.cols p j = [])
    (slot : b.hand false 0 = 0) : fee b 355 a wedge = -40 := by
  let d := step b 2 (turn 356) a
  have hs : d.stock.length = 1 := by
    simp only [d,step,resolve_fixed b a legal_a,show a.source = some 0 from rfl]
    exact stock
  have live : d.stock ≠ [] := by intro e; simp [e] at hs
  have hd : d.actor = false := by change (!b.actor) = false; rw [actor]; rfl
  have hc (j : Color) : d.cols false j = [] := by
    have q := unchanged_other b (turn 356) a
    rw [actor] at q
    exact (congrFun q j).trans (no_cols _ _)
  have hh : d.hand false 0 = 0 := by simp [d,step,actor,slot]
  have ok : legal d (cash wedge) = true := by simp [legal,hd,hc,playable,live,wedge,cash]
  change (if d.stock.isEmpty then (0 : ℤ) else gain d (cash wedge)) = _
  rw [if_neg (by simp [live]),gain_play ok rfl,hd,show (cash wedge).slot = 0 from rfl,
    hh,increment,hc]
  rfl

theorem bonus : fee b 355 a wedge = -40 := late_fee b stock actor legal_a no_cols (slot false)

theorem immediate_cap (z : Move) : gain b z ≤ 0 := by
  by_cases hl : legal b z = true
  · by_cases hp : z.place = true
    · rw [gain_play hl hp,increment,no_cols]
      simpa [show score [] = 0 from rfl] using single_nonpos (b.hand b.actor z.slot)
    · exact (gain_dump hl hp).le
  · rw [gain_eq b _ 0]
    have hp : (resolve b z).place = false := by simp only [resolve,if_neg hl]
    simp only [points,step,hp,Bool.false_eq_true,↓reduceIte,sub_self,le_refl]

/-- An immediate minus thirteen can beat all alternatives by twenty-seven
against one opponent. Against another it is thirteen worse than discarding.
Both opponents are ordinary plans. Neither result depends on our follow-up. -/
theorem reversal (s : Bool → Starts) :
    ∃ y, (∀ x, duel b s 0 355 a x y = 27) ∧
      (∀ z, event b a ≠ event b z → ∀ w, duel b s 0 355 z w y ≤ 0) ∧
      (∀ x, duel b s 0 355 a x stop = -13) ∧
      ∀ w v, duel b s 0 355 (Counts.discard a) w v = 0 := by
  have lead0 : lead b.actor b = 0 := by simp [lead,points,no_cols]
  have price : now b 0 a = -13 := by simpa [gain,lead0] using cost
  obtain ⟨y,hy,hz⟩ := reward b s 0 355 a stock (by decide) wedge
  refine ⟨y,?_,?_,?_,?_⟩
  · intro x; rw [hy,price,bonus]; norm_num
  · intro z ne w
    rw [hz z ne,zero_add]
    simpa [gain,lead0] using immediate_cap z
  · intro x
    have q := offer b s 0 355 a (limit_one b 355 a stock) x (Counts.discard wedge)
    rw [price,dump_zero,sub_zero,zero_add] at q
    exact q
  · intro w v
    have e : now b 0 (Counts.discard a) = 0 := by simpa [gain,lead0] using discard_zero b a
    unfold duel
    rw [immediate b stock _ rfl,zero_add]
    exact e

end LostCities.Finish.Signal.Witness
