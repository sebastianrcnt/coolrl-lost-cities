import LostCities.Signal

/-! Comparing stock draws pointwise against an arbitrary responding plan.
Two cards remain. Rival may draw a pile, delay or deliberately lose. -/
noncomputable section
open scoped Classical
namespace LostCities.Finish.Signal
open Counts LastTurn

variable (b : Board) (s : Bool → Starts) (c : ℤ) (n : ℕ) (a z : Move)

theorem next_value (hs : (step b 2 (turn (n+1)) a).stock.length = 1) (x y : Plan) :
    let d := step b 2 (turn (n+1)) a
    duel b s c n a x y = c - finalValue (if b.actor then y else x)
      (if b.actor then x else y) s 0 n d (y (view d s n)) := by
  let d := step b 2 (turn (n+1)) a
  have live : d.stock ≠ [] := by
    have h : d.stock.length = 1 := hs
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

theorem delta (t : Ply) (q : Move) :
    let d := step b 2 t a
    c - (0 + now d 0 q) = c + now b 0 a - gain d q := by
  let d := step b 2 t a
  have he : lead d.actor d = -now b 0 a := by
    change points d (!b.actor) - points d (!!b.actor) =
      -(points d b.actor - points d (!b.actor))
    rw [Bool.not_not]; omega
  dsimp only
  unfold gain
  rw [he]
  omega

/-- Every immediate stock response exists and ends the round before x moves. -/
theorem force (hs : b.stock.length = 2) (ha : a.source = none) (x : Plan) (m : Move) :
    duel b s c n a x (fun _ => cash m) =
      c + now b 0 a - gain (other b) (cash m) := by
  let t := turn (n+1)
  let d := step b 2 t a
  have hd : d.stock.length = 1 := source_one b hs _ a ha
  rw [next_value b s c n a hd,immediate d hd (cash m) rfl]
  change c - (0 + now d 0 (cash m)) = _
  rw [delta b c a t, same_gain b hs t a ha _ rfl]

/-- If we end at our next opportunity, even a pile draw by the rival
gives the same outcome as some immediate stock response. -/
theorem stock_stop (hs : b.stock.length = 2) (ha : a.source = none) (y : Plan) :
    ∃ m, duel b s c n a stop y = c + now b 0 a - gain (other b) (cash m) := by
  let t := turn (n+1)
  let d := step b 2 t a
  let q := y (view d s n)
  have hd : d.stock.length = 1 := source_one b hs _ a ha
  have live : d.stock ≠ [] := by intro e; simp [e] at hd
  have pair : (if b.actor then y else stop,if b.actor then stop else y) = reply d y y := by
    have actor : d.actor = !b.actor := rfl
    unfold reply; rw [actor]; cases b.actor <;> rfl
  have p1 : (if b.actor then y else stop) = (reply d y y).1 := congrArg Prod.fst pair
  have p2 : (if b.actor then stop else y) = (reply d y y).2 := congrArg Prod.snd pair
  have eq : gain d (cash (resolve d q)) = gain d q := by
    unfold gain
    rw [(cash_any d live _ (resolve_legal d q live)).2]
    simp only [now,points,step,resolve_fixed _ _ (resolve_legal d q live)]
  refine ⟨resolve d q,?_⟩
  rw [next_value b s c n a hd,p1,p2,answer d hd q y y s 0 n]
  change c - (0 + now d 0 q) = _
  rw [delta b c a t,← eq,same_gain b hs t a ha _ rfl]

/-- The opponent has effectively sixteen stock replies. The irrelevant
source field of m is ignored by cash. -/
def spread (b : Board) : ℤ :=
  Finset.univ.sup' Finset.univ_nonempty (fun q : Move × Move =>
    gain (other b) (cash q.1) - gain (other b) (cash q.2))

theorem spread_iff (k : ℤ) :
    spread b ≤ k ↔ ∀ u v, gain (other b) (cash u) - gain (other b) (cash v) ≤ k := by
  simp [spread,Finset.sup'_le_iff]

/-- Exact pairwise pointwise dominance when the original plan stops.
The replacement may have *any* continuation. An integer margin of one
means strict improvement against every opponent. -/
theorem stock_iff (hs : b.stock.length = 2) (hn : n+1 < 400)
    (ha : a.source = none) (hz : z.source = none) (ne : event b a ≠ event b z)
    (δ : ℤ) :
    (∃ w, ∀ y, duel b s c n a stop y + δ ≤ duel b s c n z w y) ↔
      spread b + δ ≤ gain b z - gain b a := by
  constructor
  · rintro ⟨w,hw⟩
    rw [← le_sub_iff_add_le,spread_iff]
    intro u v
    have e : duel b s c n a stop (fun _ => cash v) + δ ≤
        duel b s c n z w (fun _ => cash u) :=
      (separated b s c (n+1) a z hn ne stop w δ).mp hw _ _
    rw [force b s c n a hs ha,force b s c n z hs hz] at e
    unfold gain at *
    omega
  · intro h
    refine ⟨stop,fun y => ?_⟩
    obtain ⟨u,hu⟩ := stock_stop b s c n z hs hz y
    obtain ⟨v,hv⟩ := stock_stop b s c n a hs ha y
    rw [hu,hv]
    have e := (spread_iff b _).mp le_rfl u v
    unfold gain at *
    omega

end LostCities.Finish.Signal
