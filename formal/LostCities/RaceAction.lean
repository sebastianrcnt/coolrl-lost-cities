import LostCities.RecoveryCount

/-! Public test on a single proposed placement with a specified draw source.
Only the opponent's later draws are restricted, not their play/discard choices. -/
namespace LostCities.Recovery
open Budget Finish OpenChoice

def timeAfter (stock : ℕ) (a : Move) : ℕ :=
  if a.source.isSome then stock - 1 else stock - 2

def maxAfter (b : Board) (a : Move) : ℕ :=
  let c := b.hand b.actor a.slot
  let k := color c
  let mine := c :: b.cols b.actor k
  amount mine + ((available mine (b.cols (!b.actor) k)).take (timeAfter b.stock.length a)).sum

variable (x y : Plan) (r : Round) (s : Bool → Starts) (n : ℕ) (b : Board)
  (t : Ply) (a : Move)

theorem time_after_move (ok : legal b a = true) (race : Racing b.actor x y) :
    plays x y r s b.actor n (step b r t a) ≤ timeAfter b.stock.length a := by
  let d := step b r t a
  have neq : d.actor ≠ b.actor := by
    change (!b.actor) ≠ b.actor
    cases b.actor <;> decide
  have h := race_bound x y r s b.actor n d race
  have moves : plays x y r s b.actor n d ≤ d.stock.length - 1 := by
    simp only [if_neg neq] at h
    split at h
    · rename_i he
      have hn := List.isEmpty_iff.mp he
      rw [hn] at h
      simp only [List.length_nil] at h
      omega
    · omega
  apply moves.trans
  cases ha : a.source <;> simp [d,step,resolve_fixed b a ok,ha,drawFrom,timeAfter]
  omega

theorem action_loss (ok : legal b a = true) (placed : a.place = true)
    (sound : Sound b) (live : b.stock ≠ []) (race : Racing b.actor x y)
    (low : maxAfter b a < 20) :
    let c := b.hand b.actor a.slot
    let k := color c
    score ((play x y r s n (step b r t a)).cols b.actor k) ≤
      ((maxAfter b a : ℤ) - 20) * (1 + (bets (c :: b.cols b.actor k) : ℤ)) := by
  let c := b.hand b.actor a.slot
  let k := color c
  let d := step b r t a
  have mine : d.cols b.actor k = c :: b.cols b.actor k := by
    simp only [d,step,resolve_fixed b a ok,placed,↓reduceIte,Function.update_self]
    simp only [k,c,Function.update_self]
  have theirs : d.cols (!b.actor) k = b.cols (!b.actor) k := by
    simp only [d,step]
    split <;> cases b.actor <;> simp
  have hd := sound.moved r t a live
  have room := (length_cap x y r s n d b.actor k).trans
    (Nat.add_le_add_left (time_after_move x y r s n b t a ok race) _)
  have cap := top_bound x y r s n d b.actor k hd _ room
  dsimp only at cap
  rw [mine,theirs] at cap
  have nonempty : (play x y r s n d).cols b.actor k ≠ [] := by
    have more := (extension x y r s n d b.actor k).size
    rw [mine,List.length_cons] at more
    exact List.length_pos_iff.mp (by omega)
  have cert := loss_bound x y r s n d b.actor k hd _ low cap nonempty
  rw [mine] at cert
  exact cert

end LostCities.Recovery
