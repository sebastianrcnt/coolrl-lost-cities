import LostCities.SignalRank

/-! A finite test for the more practical continuation that closes at
the best immediate score if the opponent gives us a move. The test
enumerates opponent responses, including every possible pile draw. -/
noncomputable section
open scoped Classical
namespace LostCities.Finish.Signal
open Counts LastTurn Budget

variable (b : Board) (s : Bool → Starts) (c : ℤ) (n : ℕ) (a : Move)

/-- The extra term accounts for the return move, unavailable if the
opponent takes the last stock card. -/
def extra (b : Board) (s : Bool → Starts) (n : ℕ) (a m : Move) (x : Plan) : ℤ :=
  let d := step b 2 (turn (n+2)) a
  let f := step d 2 (turn (n+1)) m
  if f.stock.isEmpty then 0 else gain f (x (view f s n))

private theorem return_value (d : Board) (hd : d.stock.length = 1) (m : Move)
    (x y : Plan) (take : ∀ i, (x i).source = none) (actor : d.actor = !b.actor) :
    let f := step d 2 (turn (n+1)) m
    finalValue (if b.actor then y else x) (if b.actor then x else y) s 0 (n+1) d m =
      0 + now d 0 m -
        (if f.stock.isEmpty then 0 else gain f (x (view f s n))) := by
  let f := step d 2 (turn (n+1)) m
  let i := if b.actor then y else x
  let j := if b.actor then x else y
  have hf : f.stock.length ≤ 1 := by
    simp only [f,step]
    cases he : (resolve d m).source <;> simp [drawFrom,he,hd]
  have ha : f.actor = b.actor := by change (!d.actor) = _; rw [actor,Bool.not_not]
  have eq : chosen i j s n f = x (view f s n) := by
    unfold chosen
    rw [ha]
    unfold i j
    cases b.actor <;> rfl
  change 0 + points (play i j 2 s (n+1) f) d.actor -
    points (play i j 2 s (n+1) f) (!d.actor) =
    0 + (points f d.actor - points f (!d.actor)) -
      (if f.stock.isEmpty then 0 else gain f (x (view f s n)))
  rw [unfold_play]
  split
  · omega
  · unfold go
    rw [eq,empty_play _ (stock_empty f hf _ (take _) _)]
    let z := x (view f s n)
    let h := step f 2 (turn n) z
    have hg : gain f z = points h (!d.actor) - points f (!d.actor) := gain_eq f z _
    have hc : points h d.actor = points f d.actor := by
      have h' := unchanged_other f (turn n) z
      have act : f.actor = !d.actor := rfl
      rw [act,Bool.not_not] at h'
      simp only [h,points,h']
    change 0 + points h d.actor - points h (!d.actor) =
      0 + (points f d.actor - points f (!d.actor)) - gain f z
    omega

theorem exact_response (last : (step b 2 (turn (n+2)) a).stock.length = 1)
    (x y : Plan) (take : ∀ i, (x i).source = none) :
    let d := step b 2 (turn (n+2)) a
    let m := y (view d s (n+1))
    duel b s c (n+1) a x y =
      c + now b 0 a - gain d m + extra b s n a m x := by
  let d := step b 2 (turn (n+2)) a
  let m := y (view d s (n+1))
  change duel b s c (n+1) a x y = c + now b 0 a - gain d m + extra b s n a m x
  rw [next_value b s c (n+1) a last,return_value b s n d last m x y take rfl]
  change c - (0 + now d 0 m - extra b s n a m x) =
    c + now b 0 a - gain d m + extra b s n a m x
  rw [← delta b c a (turn (n+2)) m]
  unfold d
  omega

/-- With a stock-closing plan on return, 96 response codes suffice to
classify strict dominance by an arbitrary legal move and continuation. -/
theorem close_test (hn : n+2 < 400) (ha : legal b a = true)
    (last : (step b 2 (turn (n+2)) a).stock.length = 1)
    (x : Plan) (take : ∀ i, (x i).source = none)
    (δ : ℤ) (pos : 0 < δ) (v : ℤ) (hv : saddle b s c (n+1) v) :
    dominates b s c (n+1) a x δ ↔
      ∀ m, c + now b 0 a - gain (step b 2 (turn (n+2)) a) m +
        extra b s n a m x + δ ≤ v := by
  rw [classify b s c (n+1) a hn ha last.le x δ pos v hv]
  constructor
  · intro h m
    have e := h (fun _ => m)
    rw [exact_response b s c n a last x _ take] at e
    exact e
  · intro h y
    rw [exact_response b s c n a last x y take]
    exact h _


/-- An arbitrary pile draw changes neither the other player's cards nor
their columns. These are all that matter for an immediate closing score. -/
theorem preserved (d : Board) (m : Move) (t : Ply)
    (live : d.stock ≠ []) (again : (step d 2 t m).stock ≠ [])
    (j : Move) (hj : j.source = none) :
    gain (step d 2 t m) j = gain (other d) j := by
  let f := step d 2 t m
  have hp : f.actor = !d.actor := rfl
  have hc : f.cols (!d.actor) = d.cols (!d.actor) := unchanged_other d t m
  have hh : f.hand (!d.actor) = d.hand (!d.actor) := by
    simp only [f,step]; cases d.actor <;> simp
  have ef : f.stock.isEmpty = false := by exact List.isEmpty_eq_false_iff.mpr again
  have ed : d.stock.isEmpty = false := by simp [live]
  have hr : resolve f j = resolve (other d) j := by
    simp only [resolve,legal,other,hp,hh,hc,hj,ef,ed]
  change gain f j = _
  rw [gain_eq f j 0,gain_eq (other d) j 0]
  have eq : (step f 2 0 j).cols f.actor = (step (other d) 2 0 j).cols (other d).actor := by
    simp only [step,hr,hp]
    split <;> simp only [Function.update_self,hh,hc,other]
  simp only [points,eq]
  rw [hp,hc]
  rfl

theorem next_bonus (hn : n+2 < 400)
    (hc : Consistent b (turn (n+2)).val)
    (last : (step b 2 (turn (n+2)) a).stock.length = 1)
    (m z : Move) (hz : Best (other (step b 2 (turn (n+2)) a)) z) :
    let d := step b 2 (turn (n+2)) a
    let f := step d 2 (turn (n+1)) m
    extra b s n a m select = if f.stock.isEmpty then 0 else gain (other d) z := by
  let d := step b 2 (turn (n+2)) a
  let f := step d 2 (turn (n+1)) m
  have live : d.stock ≠ [] := by intro e; change d.stock.length = 1 at last; simp [e] at last
  have hc' : Consistent d (turn (n+1)).val := by
    rw [show (turn (n+1)).val = (turn (n+2)).val + 1 by simp only [turn]; omega]
    exact next _ _ _ hc
  have hc'' : Consistent f (turn n).val := by
    rw [show (turn n).val = (turn (n+1)).val + 1 by simp only [turn]; omega]
    exact next _ _ _ hc'
  unfold extra
  dsimp only
  split
  · rfl
  · rename_i h
    have again : f.stock ≠ [] := by simpa [f,d] using h
    have best := optimal f s n hc'' again
    apply le_antisymm
    · rw [preserved d m _ live again _ best.2.1]
      exact sub_le_sub (hz.2.2 _) le_rfl
    · rw [← preserved d m (turn (n+1)) live again z hz.2.1]
      exact sub_le_sub (best.2.2 _) le_rfl

private theorem low (d : Board) (m : Move) (zero : ∀ i, d.cols d.actor i = []) :
    score [d.hand d.actor m.slot] ≤ gain d m := by
  by_cases ok : legal d m = true
  · by_cases hp : m.place = true
    · rw [gain_play ok hp,increment,zero,show score [] = 0 from rfl,sub_zero]
    · rw [gain_dump ok hp]; exact single_nonpos _
  · have hp : (resolve d m).place = false := by simp only [resolve,if_neg ok]
    rw [gain_eq d m 0]
    simp only [points,step,hp,Bool.false_eq_true,↓reduceIte,sub_self]
    exact single_nonpos _

/-- With an empty opposing table and a pile to take, each rival card
can simultaneously be opened and used as the move that extends the game.
Thus only eight opposing scores and our best return gain matter. -/
theorem bonus_iff (hn : n+2 < 400) (hc : Consistent b (turn (n+2)).val)
    (ha : legal b a = true)
    (last : (step b 2 (turn (n+2)) a).stock.length = 1)
    (zero : ∀ i, b.cols (!b.actor) i = [])
    (pile : ∃ k, (step b 2 (turn (n+2)) a).pile k ≠ [])
    (z : Move) (hz : Best (other (step b 2 (turn (n+2)) a)) z)
    (δ : ℤ) (pos : 0 < δ) (v : ℤ) (hv : saddle b s c (n+1) v) :
    dominates b s c (n+1) a select δ ↔
      ∀ i, c + now b 0 a + gain (other (step b 2 (turn (n+2)) a)) z + δ ≤
        v + score [b.hand (!b.actor) i] := by
  let d := step b 2 (turn (n+2)) a
  have eq : d.cols d.actor = b.cols (!b.actor) := unchanged_other b _ a
  have hh : d.hand d.actor = b.hand (!b.actor) := by
    simp only [d,step]; cases b.actor <;> simp
  have empty (i) : d.cols d.actor i = [] := by rw [eq,zero]
  rw [close_test b s c n a hn ha last select select_stock δ pos v hv]
  constructor
  · intro h i
    obtain ⟨k,hk⟩ := pile
    let m : Move := ⟨i,true,some k⟩
    have live : d.pile k ≠ [] := hk
    have ok : legal d m = true := by simp [legal,m,empty,playable,live]
    have same : (step d 2 (turn (n+1)) m).stock = d.stock := by
      simp only [step,resolve_fixed d m ok,show m.source = some k from rfl]
      rfl
    have he : (step d 2 (turn (n+1)) m).stock.isEmpty = false := by
      rw [same]; change d.stock.length = 1 at last
      simp; intro e; simp [e] at last
    have g : gain d m = score [b.hand (!b.actor) i] := by
      rw [gain_play ok rfl,increment,empty,hh,show score [] = 0 from rfl,sub_zero]
    have e := h m
    rw [next_bonus b s n a hn hc last m z hz] at e
    unfold d at he g
    rw [he,if_neg (by decide),g] at e
    omega
  · intro h m
    rw [next_bonus b s n a hn hc last m z hz]
    have e := h m.slot
    have lo := low d m empty
    rw [hh] at lo
    have pos' := best_nonneg hz
    unfold d at lo
    split <;> omega


theorem empty_saddle (hn : n+1 < 400) (hc : Consistent b (turn (n+1)).val)
    (empty : ∀ p, opened b p = 0) (ha : legal b a = true)
    (last : (step b 2 (turn (n+1)) a).stock.length = 1) :
    saddle b s c n c := by
  have cols (p) := opened_zero p b (empty p)
  have lead0 : lead b.actor b = 0 := by simp [lead,points,cols]
  have nil (d : Board) (h : ∀ i, d.cols d.actor i = []) (z : Move) (hz : Best d z) :
      gain d z = 0 := by
    apply le_antisymm _ (best_nonneg hz)
    by_cases hp : z.place = true
    · rw [gain_play hz.1 hp,increment,h,show score [] = 0 from rfl,sub_zero]
      exact single_nonpos _
    · exact (gain_dump hz.1 hp).le
  cases hd : a.source with
  | none =>
    have hs : b.stock.length = 2 := by
      simp [step,resolve_fixed b a ha,hd,drawFrom] at last; omega
    have live : (other b).stock ≠ [] := by
      change b.stock ≠ []; intro e; simp [e] at hs
    obtain ⟨z,hz⟩ := best_exists (other b) live
    have val := two b s c n z hs hn hc (empty _) hz
    simpa only [nil (other b) (cols _) z hz,lead0,add_zero,sub_zero] using val
  | some k =>
    have hs : b.stock.length = 1 := by simpa [step,resolve_fixed b a ha,hd] using last
    obtain ⟨z,hz⟩ := best_exists b (by intro e; simp [e] at hs)
    have val := one b s c n z hs hz
    have g : now b 0 z = 0 := by simpa only [gain,lead0,sub_zero] using nil b (cols _) z hz
    simpa only [g,add_zero] using val

/-- A pile gives the opponent the possibility of leaving a return move.
Compare the value of our opener plus best follow-up with a one-card
expedition for each of the eight opposing cards. -/
theorem opening_select_iff (hn : n+2 < 400) (hc : Consistent b (turn (n+2)).val)
    (empty : ∀ p, opened b p = 0) (ha : legal b a = true) (hp : a.place = true)
    (last : (step b 2 (turn (n+2)) a).stock.length = 1)
    (pile : ∃ k, (step b 2 (turn (n+2)) a).pile k ≠ [])
    (z : Move) (hz : Best (other (step b 2 (turn (n+2)) a)) z) :
    dominates b s c (n+1) a select 1 ↔
      ∀ i, score [b.hand b.actor a.slot] + gain (other (step b 2 (turn (n+2)) a)) z <
        score [b.hand (!b.actor) i] := by
  have cols (p) := opened_zero p b (empty p)
  have lead0 : lead b.actor b = 0 := by simp [lead,points,cols]
  have g := gain_play ha hp
  rw [gain,lead0,sub_zero,increment,cols,show score [] = 0 from rfl,sub_zero] at g
  rw [bonus_iff b s c n a hn hc ha last (cols _) pile z hz 1 (by decide) c
    (empty_saddle b s c (n+1) a hn hc empty ha last),g]
  exact forall_congr' fun i => by omega

end LostCities.Finish.Signal
