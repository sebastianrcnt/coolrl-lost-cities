import LostCities.Profit

/-! A player who always draws from the stock ends the round within 88 plies.
The 400-ply limit can therefore bind only when both players recycle discards. -/
namespace LostCities
namespace Rush
open Profit

/-- The plan asks for the stock at every observation. -/
def DeckOnly (z : Plan) : Prop := ∀ i, (z i).source = none

theorem resolve_source (b : Board) (m : Move) (h : m.source = none) :
    (resolve b m).source = none := by
  unfold resolve
  split
  · exact h
  · rfl

theorem step_le (b : Board) (r : Round) (t : Ply) (m : Move) :
    (step b r t m).stock.length ≤ b.stock.length := by
  simp only [step, drawFrom]
  cases (resolve b m).source <;> simp

theorem step_stock (b : Board) (r : Round) (t : Ply) (m : Move) (h : m.source = none) :
    (step b r t m).stock.length = b.stock.length - 1 := by
  simp [step, drawFrom, resolve_source b m h]

theorem step_past (b : Board) (r : Round) (t u : Ply) (m : Move) (p : Bool) (h : u ≠ t) :
    (step b r t m).past p r u = b.past p r u := by
  simp [step, Function.update_of_ne h]

variable (x y : Plan) (r : Round) (s : Bool → Starts)

/-- The request made at a board when `n` further plies remain after it. -/
def ask (n : ℕ) (b : Board) : Move :=
  (if b.actor then y else x) ⟨b.actor,r,turn n,b.hand b.actor,s b.actor,b.past b.actor⟩

theorem advance (n : ℕ) (b : Board) (h : b.stock ≠ []) :
    play x y r s (n+1) b = play x y r s n (step b r (turn n) (ask x y r s n b)) := by
  rw [play, if_neg (by simpa using h)]; rfl

/-- Plies that can still be played: the rusher removes one stock card on each
of its own turns. -/
def left (q : Bool) (b : Board) : ℕ :=
  2 * b.stock.length - (if b.actor = q then 1 else 0)

theorem left_step (q : Bool) (hq : DeckOnly (if q then y else x)) (n : ℕ) (b : Board)
    (h : b.stock ≠ []) :
    left q (step b r (turn n) (ask x y r s n b)) + 1 ≤ left q b := by
  have pos : 0 < b.stock.length := List.length_pos_iff.mpr h
  have act : (step b r (turn n) (ask x y r s n b)).actor = !b.actor := rfl
  by_cases ha : b.actor = q
  · have src : (ask x y r s n b).source = none := by
      unfold ask
      rw [ha]
      exact hq _
    have len := step_stock b r (turn n) _ src
    simp only [left, act, len, ha, if_true]
    omega
  · have len := step_le b r (turn n) (ask x y r s n b)
    have na : (!b.actor) = q := by
      cases hb : b.actor <;> cases q <;> simp_all
    simp only [left, act, if_neg ha, na, if_true]
    omega

theorem turn_ne {m n : ℕ} (h : m < n) (hn : n ≤ 399) : turn m ≠ turn n := by
  simp only [turn, ne_eq, Fin.mk.injEq]
  omega

/-- Plies beyond the remaining count leave the transcript untouched. -/
theorem idle (q : Bool) (hq : DeckOnly (if q then y else x)) :
    ∀ n, n ≤ 400 → ∀ (b : Board) (m : ℕ), m + left q b < n → ∀ p,
      (play x y r s n b).past p r (turn m) = b.past p r (turn m) := by
  intro n
  induction n with
  | zero => intro _ b m h; omega
  | succ n ih =>
    intro hn b m h p
    by_cases stop : b.stock = []
    · rw [play]; simp [stop]
    have ls := left_step x y r s q hq n b stop
    rw [advance x y r s n b stop, ih (by omega) _ m (by omega) p]
    exact step_past b r (turn n) (turn m) _ p (turn_ne (by omega) (by omega))

/-- The stock is empty once the remaining count has been played. -/
theorem empties (q : Bool) (hq : DeckOnly (if q then y else x)) :
    ∀ n (b : Board), left q b ≤ n → (play x y r s n b).stock = [] := by
  intro n
  induction n with
  | zero =>
    intro b h
    have : b.stock.length = 0 := by
      unfold left at h
      split at h <;> omega
    simpa [play] using List.eq_nil_of_length_eq_zero this
  | succ n ih =>
    intro b h
    by_cases stop : b.stock = []
    · rw [play]; simp [stop]
    have ls := left_step x y r s q hq n b stop
    rw [advance x y r s n b stop]
    exact ih _ (by omega)

theorem deal_stock (d : Deal) (first : Bool) (past : Bool → History) :
    (deal d first past).stock.length = 44 := by
  simp [deal]

theorem left_deal (q : Bool) (d : Deal) (first : Bool) (past : Bool → History) :
    left q (deal d first past) ≤ 88 := by
  unfold left
  rw [deal_stock]
  split <;> omega

/-- If either seat always draws from the stock, every round ends with the
stock exhausted, so the 400-ply limit does not cut the round short. -/
theorem round_exhausts (q : Bool) (hq : DeckOnly (if q then y else x))
    (ω : Chance) (st : MatchState) :
    (roundEnd x y ω st r).stock = [] := by
  unfold roundEnd
  exact empties x y r _ q hq 400 _ ((left_deal q _ _ _).trans (by norm_num))

/-- In that case nothing is recorded at ply 88 or later: the round lasts at
most 88 plies. -/
theorem round_short (q : Bool) (hq : DeckOnly (if q then y else x))
    (ω : Chance) (st : MatchState) (t : Ply) (ht : 88 ≤ t.val) (p : Bool) :
    (roundEnd x y ω st r).past p r t = st.past p r t := by
  have et : t = turn (399 - t.val) := by
    apply Fin.ext
    simp only [turn]
    have := t.isLt
    omega
  unfold roundEnd
  rw [et]
  have ld := left_deal q (ω r).1
    (if st.margin = 0 then (ω r).2 else decide (st.margin < 0)) st.past
  have := t.isLt
  exact idle x y r _ q hq 400 le_rfl _ (399 - t.val) (by omega) p

end Rush
end LostCities
