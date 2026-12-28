import LostCities.Correction

/-! When two stock cards remain, solve the branch in which the actor
draws stock. Both guarantees use ordinary observation-based plans. -/
noncomputable section
open scoped Classical
namespace LostCities.Finish
open LastTurn Counts

def gain (b : Board) (m : Move) := now b 0 m - lead b.actor b

theorem gain_eq (b : Board) (m : Move) (t : Ply) :
    gain b m = points (step b 2 t m) b.actor - points b b.actor := by
  change points (step b 2 t m) b.actor - points (step b 2 t m) (!b.actor) -
    (points b b.actor - points b (!b.actor)) = _
  have eq : points (step b 2 t m) (!b.actor) = points b (!b.actor) := by
    unfold points
    rw [unchanged_other]
  rw [eq]
  omega

theorem discard_zero (b : Board) (m : Move) : gain b (discard m) = 0 := by
  rw [gain_eq b _ 0]
  simp only [points,unchanged_discard,sub_self]

def other (b : Board) : Board := { b with actor := !b.actor }

theorem source_one (b : Board) (hs : b.stock.length = 2) (t : Ply)
    (a : Move) (ha : a.source = none) :
    (step b 2 t a).stock.length = 1 := by
  have he : (resolve b a).source = none := by unfold resolve; split <;> simp [ha]
  simp [step,he,drawFrom,hs]

theorem same_gain (b : Board) (hs : b.stock.length = 2) (t : Ply)
    (a : Move) (ha : a.source = none) (m : Move) (hd : m.source = none) :
    gain (step b 2 t a) m = gain (other b) m := by
  let d := step b 2 t a
  have hd1 : d.stock.length = 1 := source_one b hs t a ha
  have hm : d.actor = !b.actor := rfl
  have hc : d.cols (!b.actor) = b.cols (!b.actor) := unchanged_other b t a
  have hh : d.hand (!b.actor) = b.hand (!b.actor) := by
    simp only [d,step]; cases b.actor <;> simp
  have es : d.stock.isEmpty = false := by simp; intro e; simp [e] at hd1
  have eb : b.stock.isEmpty = false := by simp; intro e; simp [e] at hs
  have hr : resolve d m = resolve (other b) m := by
    simp only [resolve,legal,other,hm,hh,hc,hd,es,eb]
  change gain d m = _
  rw [gain_eq d m 0,gain_eq (other b) m 0]
  have eq : (step d 2 0 m).cols d.actor = (step (other b) 2 0 m).cols (other b).actor := by
    simp only [step,hr,hm]
    split <;> simp only [Function.update_self,hh,hc,other]
  simp only [points,eq]
  rw [hm,hc]
  rfl

/-- The opponent can score at most the same amount as if they had moved
first, since their own hand and columns do not change on this move. -/
theorem gain_cap (b : Board) (hs : b.stock.length = 2) (t : Ply)
    (a : Move) (ha : a.source = none) {m : Move} (best : Best (other b) m)
    (z : Move) : gain (step b 2 t a) z ≤ gain (other b) m := by
  let d := step b 2 t a
  have hd : d.stock ≠ [] := by
    have h : d.stock.length = 1 := source_one b hs t a ha
    intro e; simp [e] at h
  have eq : gain d (cash (resolve d z)) = gain d z := by
    unfold gain
    rw [(cash_any d hd _ (resolve_legal d z hd)).2]
    simp only [now,points,step,resolve_fixed _ _ (resolve_legal d z hd)]
  change gain d z ≤ _
  rw [← eq,same_gain b hs t a ha _ rfl]
  exact sub_le_sub (best.2.2 _) le_rfl

/-- Score after choosing a now, with the acting seat playing x thereafter
and the other seat playing y. The clock has n+1 plies left after a. -/
def duel (b : Board) (s : Bool → Starts) (c : ℤ) (n : ℕ) (a : Move) (x y : Plan) :=
  finalValue (if b.actor then y else x) (if b.actor then x else y) s c (n+1) b a

private theorem duel_eq (b : Board) (hs : b.stock.length = 2) (s : Bool → Starts)
    (c : ℤ) (n : ℕ) (a : Move) (ha : a.source = none) (x y : Plan) :
    let d := step b 2 (turn (n+1)) a
    duel b s c n a x y = c - finalValue (if b.actor then y else x)
      (if b.actor then x else y) s 0 n d (y (view d s n)) := by
  let d := step b 2 (turn (n+1)) a
  have live : d.stock ≠ [] := by
    have h : d.stock.length = 1 := source_one b hs _ a ha
    intro e; simp [e] at h
  let i := if b.actor then y else x
  let j := if b.actor then x else y
  have eq : chosen i j s n d = y (view d s n) := by
    have actor : d.actor = !b.actor := rfl
    unfold chosen
    rw [show (if d.actor then j else i) = y by
      rw [actor]; unfold i j; cases b.actor <;> rfl]
  change c + points (play i j 2 s (n+1) d) b.actor -
    points (play i j 2 s (n+1) d) (!b.actor) =
    c - finalValue i j s 0 n d (y (view d s n))
  rw [unfold_play,if_neg (by simp [live])]
  let last := play i j 2 s n (go i j s n d)
  rw [← eq]
  change c + points last b.actor - points last (!b.actor) =
    c - (0 + points last (!b.actor) - points last (!!b.actor))
  rw [Bool.not_not]; omega

private theorem transfer (b : Board) (t : Ply) (a z : Move) (c : ℤ) :
    let d := step b 2 t a
    c - (0 + now d 0 z) = c + now b 0 a - gain d z := by
  let d := step b 2 t a
  have he : lead d.actor d = -now b 0 a := by
    change points d (!b.actor) - points d (!!b.actor) =
      -(points d b.actor - points d (!b.actor))
    rw [Bool.not_not]; omega
  dsimp only
  unfold gain
  rw [he]
  omega

theorem two_lower (b : Board) (hs : b.stock.length = 2) (s : Bool → Starts)
    (c : ℤ) (n : ℕ) (a : Move) (ha : a.source = none) {m : Move}
    (best : Best (other b) m) (y : Plan) :
    c + now b 0 a - gain (other b) m ≤ duel b s c n a stop y := by
  let d := step b 2 (turn (n+1)) a
  let z := y (view d s n)
  have h1 : d.stock.length = 1 := source_one b hs _ a ha
  have pair : (if b.actor then y else stop,if b.actor then stop else y) = reply d y y := by
    have actor : d.actor = !b.actor := rfl
    unfold reply; rw [actor]; cases b.actor <;> rfl
  have p1 : (if b.actor then y else stop) = (reply d y y).1 := congrArg Prod.fst pair
  have p2 : (if b.actor then stop else y) = (reply d y y).2 := congrArg Prod.snd pair
  rw [duel_eq b hs s c n a ha,p1,p2]
  rw [answer d h1 z y y s 0 n]
  change _ ≤ c - (0 + now d 0 z)
  rw [transfer b _ a z c]
  exact sub_le_sub le_rfl (gain_cap b hs _ a ha best _)

theorem two_upper (b : Board) (hs : b.stock.length = 2) (s : Bool → Starts)
    (c : ℤ) (n : ℕ) (hn : n+1 < 400) (hc : Consistent b (turn (n+1)).val)
    (a : Move) (ha : a.source = none) {m : Move} (best : Best (other b) m)
    (x : Plan) :
    duel b s c n a x select = c + now b 0 a - gain (other b) m := by
  let d := step b 2 (turn (n+1)) a
  let z := select (view d s n)
  have h1 : d.stock.length = 1 := source_one b hs _ a ha
  have ht : (turn (n+1)).val + 1 = (turn n).val := by
    simp only [turn]; omega
  have hc' : Consistent d (turn n).val := ht ▸ next b _ a hc
  have hz : Best d z := optimal d s n hc' (by intro e; simp [e] at h1)
  have he : gain d z = gain (other b) m := by
    refine le_antisymm (gain_cap b hs _ a ha best z) ?_
    rw [← same_gain b hs (turn (n+1)) a ha m best.2.1]
    exact sub_le_sub (hz.2.2 m) le_rfl
  rw [duel_eq b hs s c n a ha,immediate d h1 z hz.2.1]
  change c - (0 + now d 0 z) = _
  rw [transfer b _ a z c,he]

/-- Sandwich for every stock-draw branch simultaneously. If we select the
best placement and guarantee a stop at our next turn, the rival cannot do
better than by immediately selecting their best closing move. Moreover the
exact cost of a worse stock placement survives subtraction of that response. -/
theorem two_stock_certificate (b : Board) (hs : b.stock.length = 2)
    (s : Bool → Starts) (c : ℤ) (n : ℕ) (hn : n+1 < 400)
    (hc : Consistent b (turn (n+1)).val) :
    let z := select (view b s (n+1))
    Best b z ∧ ∃ v : ℤ, (∀ y, v ≤ duel b s c n z stop y) ∧
      ∀ a : Move, a.source = none → ∀ x, duel b s c n a x select =
        v - (now b 0 z - now b 0 a) := by
  let z := select (view b s (n+1))
  have live : b.stock ≠ [] := by intro e; simp [e] at hs
  have hz : Best b z := optimal b s _ hc live
  obtain ⟨m,hm⟩ := best_exists (other b) live
  refine ⟨hz,c + now b 0 z - gain (other b) m,two_lower b hs s c n z hz.2.1 hm,?_⟩
  intro a ha x
  rw [two_upper b hs s c n hn hc a ha hm]
  dsimp only [z]
  omega

theorem two_opening_loss (b : Board) (hs : b.stock.length = 2)
    (s : Bool → Starts) (c : ℤ) (n : ℕ) (hn : n+1 < 400)
    (hc : Consistent b (turn (n+1)).val) (a : Move) (ha : a.source = none)
    (ho : opened b b.actor < opened (step b 2 (turn (n+1)) a) b.actor) (x y : Plan) :
    duel b s c n a x select + 10 ≤ duel b s c n (discard a) stop y := by
  have cost := opening_cost b _ a ho
  have loss : now b 0 a + 10 ≤ now b 0 (discard a) := by
    have h := gain_eq b a (turn (n+1))
    have g := discard_zero b a
    simp only [gain] at h g
    omega
  obtain ⟨m,hm⟩ := best_exists (other b) (show b.stock ≠ [] by intro e; simp [e] at hs)
  rw [two_upper b hs s c n hn hc a ha hm]
  have hi := two_lower b hs s c n (discard a) rfl hm y
  omega

end LostCities.Finish
