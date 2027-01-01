import LostCities.Absolute
import LostCities.OpenConservation

/-! Comparison of two boards when one stock card is left: whoever closes with
the best public placement beats every reply that only has the same cards. -/
noncomputable section
open scoped Classical
namespace LostCities.Exchange
open LastTurn Counts Finish Budget

def ind (c : Card) : Card → ℕ := fun x => if x = c then 1 else 0

/-- Each of the 60 cards lies in exactly one place. -/
def Single (b : Board) : Prop := ∀ c, OpenChoice.total (ind c) b = 1

theorem Single.dealt (d : Deal) (p : Bool) (past : Bool → History) :
    Single (deal d p past) := by
  intro c
  rw [OpenChoice.deal_total]
  simp [ind]

theorem Single.moved {b : Board} (h : Single b) (r : Round) (t : Ply) (a : Move)
    (live : b.stock ≠ []) : Single (step b r t a) :=
  fun c => (OpenChoice.step_total _ b r t a live).trans (h c)

/-- At the last stock card the plan takes the best placement and closes. -/
def Closes (x : Plan) : Prop :=
  ∀ v : Info, v.round = 2 → (proxy v).stock.length = 1 → x v = select v

theorem closes_select : Closes select := fun _ _ _ => rfl

def seatPlay (q : Bool) (u v : Plan) (s : Bool → Starts) (n : ℕ) (b : Board) : Board :=
  play (if q then v else u) (if q then u else v) 2 s n b

theorem seat_go (u v : Plan) (s : Bool → Starts) (n : ℕ) (b : Board) (q : Bool)
    (live : b.stock ≠ []) :
    seatPlay q u v s (n+1) b = seatPlay q u v s n
      (step b 2 (turn n) ((if b.actor = q then u else v) (view b s n))) := by
  unfold seatPlay
  rw [unfold_play,if_neg (by simpa using live)]
  unfold go chosen
  congr 2
  cases q <;> cases b.actor <;> rfl

theorem lead_flip (p : Bool) (b : Board) : lead (!p) b = -lead p b := by
  unfold lead; rw [Bool.not_not]; omega

theorem now_lead (b : Board) (t : Ply) (m : Move) :
    lead b.actor (step b 2 t m) = now b 0 m := rfl

theorem dump_now (b : Board) (m : Move) : now b 0 (discard m) = lead b.actor b := by
  have h := discard_zero b m
  unfold gain at h; omega

theorem consistent_next {b : Board} {n : ℕ} (hn : n+1 < 400)
    (hc : Consistent b (turn (n+1)).val) (m : Move) :
    Consistent (step b 2 (turn (n+1)) m) (turn n).val := by
  have ht : (turn (n+1)).val + 1 = (turn n).val := by simp only [turn]; omega
  exact ht ▸ Finish.next b _ m hc

/-- A seat that closes at stock one keeps at least the present lead. -/
theorem keep (u v : Plan) (hu : Closes u) (s : Bool → Starts) (n : ℕ) (b : Board) (q : Bool)
    (ha : b.actor = q) (hn : n ≤ 400) (hc : 0 < n → Consistent b (turn (n-1)).val)
    (hs : b.stock.length ≤ 1) : lead q b ≤ lead q (seatPlay q u v s n b) := by
  cases n with
  | zero => exact le_rfl
  | succ n =>
    by_cases live : b.stock = []
    · unfold seatPlay; rw [empty_play b live]
    have h1 : b.stock.length = 1 := by
      have := List.length_pos_iff.mpr live; omega
    have hc' := hc (by omega)
    rw [Nat.add_sub_cancel] at hc'
    rw [seat_go _ _ _ _ _ _ live,if_pos ha,hu _ rfl ((same b s n hc').2.2.2.2.trans h1)]
    have hb := optimal b s n hc' live
    unfold seatPlay
    rw [empty_play _ (stock_empty b hs _ hb.2.1 _)]
    subst q
    rw [now_lead,← dump_now b (select (view b s n))]
    exact hb.2.2 _

/-- Exact result of closing. -/
theorem close_value (u v : Plan) (hu : Closes u) (s : Bool → Starts) (n : ℕ) (b : Board)
    (hc : Consistent b (turn n).val) (hs : b.stock.length = 1) :
    Best b (select (view b s n)) ∧
    lead b.actor (seatPlay b.actor u v s (n+1) b) = now b 0 (select (view b s n)) := by
  have live : b.stock ≠ [] := by intro e; simp [e] at hs
  have hb := optimal b s n hc live
  refine ⟨hb,?_⟩
  rw [seat_go _ _ _ _ _ _ live,if_pos rfl,hu _ rfl ((same b s n hc).2.2.2.2.trans hs)]
  unfold seatPlay
  rw [empty_play _ (stock_empty b hs.le _ hb.2.1 _)]
  rfl

theorem stock_le (b : Board) (r : Round) (t : Ply) (m : Move) :
    (step b r t m).stock.length ≤ b.stock.length := by
  simp only [step]
  cases h : (resolve b m).source <;> simp [drawFrom,h]

theorem resolve_twice (b : Board) (live : b.stock ≠ []) (m : Move) :
    resolve b (resolve b m) = resolve b m := resolve_fixed _ _ (resolve_legal b m live)

/-- One play facing a closing rival is worth no more than itself. -/
theorem answered (u v : Plan) (hv : Closes v) (s : Bool → Starts) (n : ℕ) (b : Board)
    (hn : n < 400) (hc : Consistent b (turn n).val) (hs : b.stock.length = 1) :
    lead b.actor (seatPlay b.actor u v s (n+1) b) ≤ now b 0 (u (view b s n)) := by
  have live : b.stock ≠ [] := by intro e; simp [e] at hs
  rw [seat_go _ _ _ _ _ _ live,if_pos rfl]
  let d := step b 2 (turn n) (u (view b s n))
  have h := keep v u hv s n d (!b.actor) rfl (by omega) (by
    intro pos
    obtain ⟨k,rfl⟩ : ∃ k, n = k+1 := ⟨n-1,by omega⟩
    exact consistent_next hn hc _) ((stock_le b 2 (turn n) _).trans hs.le)
  have e : seatPlay (!b.actor) v u s n d = seatPlay b.actor u v s n d := by
    unfold seatPlay; cases b.actor <;> rfl
  rw [e,lead_flip,lead_flip] at h
  change lead b.actor (seatPlay b.actor u v s n d) ≤ lead b.actor d
  omega

/-- If every playable card of the actor at a is also in hand at b, then a
followed by any closing rival is no better than closing at b. -/
theorem close_compare (a b : Board) (s : Bool → Starts) (n : ℕ) (hn : n < 400)
    (x y z w : Plan) (hy : Closes y) (hz : Closes z)
    (actor : a.actor = b.actor) (cols : a.cols = b.cols)
    (ca : Consistent a (turn n).val) (cb : Consistent b (turn n).val)
    (sa : a.stock.length = 1) (sb : b.stock.length = 1)
    (cards : ∀ i, playable (a.cols a.actor (color (a.hand a.actor i))) (a.hand a.actor i) = true →
      ∃ j, b.hand b.actor j = a.hand a.actor i) :
    lead a.actor (seatPlay a.actor x y s (n+1) a) ≤
      lead a.actor (seatPlay a.actor z w s (n+1) b) := by
  have la : a.stock ≠ [] := by intro e; simp [e] at sa
  have lb : b.stock ≠ [] := by intro e; simp [e] at sb
  refine (answered x y hy s n a hn ca sa).trans ?_
  obtain ⟨best,val⟩ := close_value z w hz s n b cb sb
  rw [← actor] at val
  rw [val]
  generalize x (view a s n) = m
  have led : lead a.actor a = lead b.actor b := by unfold lead points; rw [cols,actor]
  have hl := resolve_legal a m la
  have re : now a 0 m = now a 0 (resolve a m) := by
    simp only [now,points,step,resolve_twice a la]
  rw [re]
  by_cases place : (resolve a m).place = true
  · have ok := (Bool.and_eq_true_iff.mp hl).1
    simp only [place,Bool.not_true,Bool.false_or] at ok
    obtain ⟨j,hj⟩ := cards _ ok
    rw [← actor] at hj
    have hb : legal b ⟨j,true,none⟩ = true := by
      simp [legal,← cols,← actor,hj,ok,lb]
    have g1 := gain_play hl place
    have g2 := gain_play hb rfl
    rw [← cols,← actor] at g2
    dsimp only at g2
    rw [hj,← g1] at g2
    have := best.2.2 ⟨j,true,none⟩
    unfold gain at g2
    omega
  · have g1 := gain_dump hl place
    have := best.2.2 (discard m)
    rw [dump_now] at this
    unfold gain at g1
    omega

end LostCities.Exchange
