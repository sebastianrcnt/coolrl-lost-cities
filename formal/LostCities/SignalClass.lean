import LostCities.SignalTwo

/-! Is there *any* pure replacement that improves against every opponent?
For a stock count of one, or two with no current expeditions of our own,
the test reduces to comparing a worst reply and a best gift. -/
noncomputable section
open scoped Classical
namespace LostCities.Finish.Signal
open Counts LastTurn Budget

variable (b : Board) (s : Bool → Starts) (c : ℤ) (n : ℕ) (a z : Move)

/-- Seated saddle at this board. The opponent has a common response even
to actions that prolong the game by taking a discard. -/
def saddle (b : Board) (s : Bool → Starts) (c : ℤ) (n : ℕ) (v : ℤ) : Prop :=
  (∃ z w, legal b z = true ∧ ∀ y, v ≤ duel b s c n z w y) ∧
  (∃ u, ∀ z, legal b z = true → ∀ w, duel b s c n z w u ≤ v)

def dominates (b : Board) (s : Bool → Starts) (c : ℤ) (n : ℕ) (a : Move)
    (x : Plan) (δ : ℤ) : Prop :=
  ∃ z w, legal b z = true ∧ ∀ y, duel b s c n a x y + δ ≤ duel b s c n z w y

theorem after_eq (ha : legal b a = true) (hz : legal b z = true)
    (he : event b a = event b z) :
    (step b 2 (turn (n+1)) z).stock = (step b 2 (turn (n+1)) a).stock := by
  have src := (equal_signal ha hz he).1
  simp only [step,resolve_fixed b a ha,resolve_fixed b z hz,drawFrom,src]

/-- A publicly identical signal admits no strict improvement when the
other seat can force an immediate end. -/
theorem same_ends (ha : legal b a = true) (hz : legal b z = true)
    (he : event b a = event b z) (h : limit b n a) (x w : Plan) :
    duel b s c n a x stop = duel b s c n z w stop := by
  have h' : limit b n z := by
    unfold limit
    rw [after_eq b n a z ha hz he]
    exact h
  let q : Move := ⟨0,false,none⟩
  have eq (m : Move) (hm : limit b n m) (u : Plan) :
      duel b s c n m u stop = c + now b 0 m := by
    have e := offer b s c n m hm u (Counts.discard q)
    rw [dump_zero,sub_zero] at e
    exact e
  rw [eq a h,eq z h']
  have e := (equal_signal ha hz he).2
  unfold gain at e
  omega

/-- At a saddle, a strictly pointwise better replacement exists exactly
when the current plan, even with favorable replies, falls short of v. -/
theorem classify (hn : n+1 < 400) (ha : legal b a = true) (h : limit b n a)
    (x : Plan) (δ : ℤ) (pos : 0 < δ) (v : ℤ) (hv : saddle b s c n v) :
    dominates b s c n a x δ ↔ ∀ y, duel b s c n a x y + δ ≤ v := by
  constructor
  · rintro ⟨z,w,hz,hw⟩
    obtain ⟨u,hu⟩ := hv.2
    have ne : event b a ≠ event b z := by
      intro he
      have q := hw stop
      rw [same_ends b s c n a z ha hz he h x w] at q
      omega
    intro y
    exact ((separated b s c (n+1) a z hn ne x w δ).mp hw y u).trans (hu z hz w)
  · intro h
    obtain ⟨z,w,hz,hw⟩ := hv.1
    exact ⟨z,w,hz,fun y => (h y).trans (hw y)⟩

/-- Special case admitting a finite immediate test. The original plan
stops on return. The replacement and the opponent are unrestricted. -/
theorem test (hn : n+1 < 400) (ha : legal b a = true) (h : limit b n a)
    (δ : ℤ) (pos : 0 < δ) (v : ℤ) (hv : saddle b s c n v) :
    dominates b s c n a stop δ ↔
      ∀ m, c + now b 0 a - fee b n a m + δ ≤ v := by
  rw [classify b s c n a hn ha h stop δ pos v hv]
  constructor
  · intro good m
    rw [← offer b s c n a h stop m]
    exact good _
  · intro good y
    obtain ⟨m,hm⟩ := restrict b s c n a h y
    rw [hm]
    exact good m

/-- At D=1 the saddle is realized by the best immediate closing move.
Discarding to close at the earliest opportunity caps all alternatives. -/
theorem one (hs : b.stock.length = 1) (best : Best b z) :
    saddle b s c n (c + now b 0 z) := by
  constructor
  · refine ⟨z,stop,best.1,fun y => ?_⟩
    unfold duel
    rw [immediate b hs z best.2.1]
    exact le_rfl
  · refine ⟨stop,fun a _ x => ?_⟩
    let j : Move := ⟨0,false,none⟩
    have q := offer b s c n a (limit_one b n a hs) x (Counts.discard j)
    rw [dump_zero,sub_zero] at q
    exact q.le.trans (add_le_add_right (best.2.2 a) _)

theorem one_iff (hs : b.stock.length = 1) (hn : n+1 < 400)
    (ha : legal b a = true) (best : Best b z) (δ : ℤ) (pos : 0 < δ) :
    dominates b s c n a stop δ ↔
      ∀ m, gain b a - fee b n a m + δ ≤ gain b z := by
  rw [test b s c n a hn ha (limit_one b n a hs) δ pos _ (one b s c n z hs best)]
  unfold gain
  exact forall_congr' fun m => by omega

theorem two (hs : b.stock.length = 2) (hn : n+1 < 400)
    (hc : Consistent b (turn (n+1)).val) (he : opened b b.actor = 0)
    (best : Best (other b) z) :
    saddle b s c n (c + lead b.actor b - gain (other b) z) := by
  constructor
  · refine ⟨Counts.discard z,stop,legal_discard b (by intro e; simp [e] at hs) z,fun y => ?_⟩
    have free := discard_zero b z
    unfold gain at free
    rw [← sub_eq_zero.mp free]
    exact two_lower b hs s c n (Counts.discard z) rfl best y
  · refine ⟨select,fun a _ x => ?_⟩
    have cap := empty_upper b hs s c n hn hc he a x z best.2.1
    dsimp only at cap
    omega

theorem two_iff (hs : b.stock.length = 2) (hn : n+1 < 400)
    (hc : Consistent b (turn (n+1)).val) (he : opened b b.actor = 0)
    (ha : legal b a = true) (hd : a.source = none)
    (best : Best (other b) z) (δ : ℤ) (pos : 0 < δ) :
    dominates b s c n a stop δ ↔
      ∀ m, gain b a + δ + gain (other b) z ≤ gain (other b) (cash m) := by
  have h : limit b n a := (source_one b hs (turn (n+1)) a hd).le
  rw [test b s c n a hn ha h δ pos _ (two b s c n z hs hn hc he best)]
  apply forall_congr'
  intro m
  have e : fee b n a m = gain (other b) (cash m) := by
    have x := offer b s c n a h stop m
    rw [force b s c n a hs hd] at x
    omega
  rw [e]
  unfold gain
  omega

end LostCities.Finish.Signal
