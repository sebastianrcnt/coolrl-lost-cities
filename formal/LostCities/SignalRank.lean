import LostCities.SignalClass

/-! A sharp rank comparison on an empty table. When a legal opening leaves
one stock card, the original plan discards to close if it gets another
turn. A pointwise strict improvement exists exactly when every rival card
outranks the opener. A wager has rank zero. -/
noncomputable section
open scoped Classical
namespace LostCities.Finish.Signal
open Counts LastTurn Budget

theorem single_rank (a d : Card) :
    score [a] < score [d] ↔ rank a < rank d := by
  by_cases ha : rank a = 0 <;> by_cases hd : rank d = 0 <;>
    simp [score,ha,hd] <;> omega

private theorem cash_score (d : Board) (live : d.stock ≠ [])
    (zero : ∀ i, d.cols d.actor i = []) (m : Move) :
    gain d (cash m) = if m.place then score [d.hand d.actor m.slot] else 0 := by
  have ok : legal d (cash m) = true := by simp [legal,cash,zero,playable,live]
  by_cases hp : m.place = true
  · rw [if_pos hp,gain_play ok hp,increment,zero,show score [] = 0 from rfl,sub_zero]
    rfl
  · rw [if_neg hp,gain_dump ok hp]

private theorem best_empty (d : Board) (zero : ∀ i, d.cols d.actor i = [])
    (m : Move) (h : Best d m) : gain d m = 0 := by
  apply le_antisymm _ (best_nonneg h)
  by_cases hp : m.place = true
  · rw [gain_play h.1 hp,increment,zero,show score [] = 0 from rfl,sub_zero]
    exact single_nonpos _
  · exact (gain_dump h.1 hp).le

variable (b : Board) (s : Bool → Starts) (c : ℤ) (n : ℕ) (a : Move)

private theorem one_after (a : Move) (last : (step b 2 (turn (n+1)) a).stock.length = 1)
    (zero : ∀ i, b.cols (!b.actor) i = []) (m : Move) :
    fee b n a m = if m.place then score [b.hand (!b.actor) m.slot] else 0 := by
  let d := step b 2 (turn (n+1)) a
  have live : d.stock ≠ [] := by intro e; change d.stock.length = 1 at last; simp [e] at last
  have hd : d.actor = !b.actor := rfl
  have hh : d.hand d.actor = b.hand (!b.actor) := by
    simp only [d,step]; cases b.actor <;> simp
  have hc : ∀ i, d.cols d.actor i = [] := by
    rw [hd]
    have eq : d.cols (!b.actor) = b.cols (!b.actor) := unchanged_other _ _ _
    rw [eq]
    exact zero
  change (if d.stock.isEmpty then (0 : ℤ) else gain d (cash m)) = _
  rw [if_neg (by simp [live]),cash_score d live hc,hh]

private theorem reply_test (card : Card) (hand : Hand) :
    (∀ m : Move, score [card] + 1 ≤
      (if m.place then score [hand m.slot] else 0)) ↔
      ∀ i, rank card < rank (hand i) := by
  constructor
  · intro h i
    exact (single_rank _ _).mp (h ⟨i,true,none⟩)
  · intro h m
    have e := (single_rank _ _).mpr (h m.slot)
    split
    · omega
    · have := single_nonpos (hand m.slot); omega

/-- A single test handles D=1 plus a pile draw, and D=2 plus a stock draw.
Any legal continuation of the replacement is allowed, and the very same
opponent strategy is evaluated in both branches. -/
theorem opening_iff (hn : n+1 < 400) (hc : Consistent b (turn (n+1)).val)
    (empty : ∀ p, opened b p = 0) (ha : legal b a = true) (hp : a.place = true)
    (last : (step b 2 (turn (n+1)) a).stock.length = 1) :
    dominates b s c n a stop 1 ↔
      ∀ i, rank (b.hand b.actor a.slot) < rank (b.hand (!b.actor) i) := by
  have cols (p) := opened_zero p b (empty p)
  have g : gain b a = score [b.hand b.actor a.slot] := by
    rw [gain_play ha hp,increment,cols,show score [] = 0 from rfl,sub_zero]
  rw [← reply_test]
  cases hd : a.source with
  | none =>
    have hs : b.stock.length = 2 := by
      simp [step,resolve_fixed b a ha,hd,drawFrom] at last; omega
    have live : (other b).stock ≠ [] := by
      change b.stock ≠ []; intro e; simp [e] at hs
    obtain ⟨z,hz⟩ := best_exists (other b) live
    rw [two_iff b s c n a z hs hn hc (empty _) ha hd hz 1 (by decide),
      best_empty (other b) (cols _) _ hz,g,add_zero]
    exact forall_congr' fun m => by rw [cash_score (other b) live (cols _)]; rfl
  | some k =>
    have hs : b.stock.length = 1 := by
      simpa [step,resolve_fixed b a ha,hd] using last
    have live : b.stock ≠ [] := by intro e; simp [e] at hs
    obtain ⟨z,hz⟩ := best_exists b live
    rw [one_iff b s c n a z hs hn ha hz 1 (by decide),best_empty _ (cols _) _ hz,g]
    apply forall_congr'
    intro m
    rw [one_after b n a last (cols _) m]
    omega

end LostCities.Finish.Signal
