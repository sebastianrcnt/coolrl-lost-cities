import LostCities.RaceAction

/-! How many extra turns must the opponent supply? Count actual pile
draws after resolution, without restrictions on either strategy. -/
namespace LostCities.Recovery
open Budget Finish OpenChoice

def gifts (x y : Plan) (r : Round) (s : Bool → Starts) (p : Bool) : ℕ → Board → ℕ
  | 0, _ => 0
  | n+1, b =>
    if b.stock.isEmpty then 0 else
    let t : Ply := ⟨(399-n) % 400,Nat.mod_lt _ (by decide)⟩
    let m := (if b.actor then y else x)
      ⟨b.actor,r,t,b.hand b.actor,s b.actor,b.past b.actor⟩
    (if b.actor ≠ p ∧ (resolve b m).source.isSome then 1 else 0) +
      gifts x y r s p n (step b r t m)

variable (x y : Plan) (r : Round) (s : Bool → Starts) (p : Bool) (n : ℕ) (b : Board)

def baseTime (b : Board) (p : Bool) :=
  b.stock.length - (if b.actor = p then 0 else 1)

theorem with_gifts :
    plays x y r s p n b ≤ baseTime b p + gifts x y r s p n b := by
  induction n generalizing b with
  | zero => simp [plays]
  | succ n ih =>
    rw [plays,gifts]
    split
    · simp
    rename_i live
    have hs : b.stock ≠ [] := by simpa using live
    have hp := List.length_pos_iff.mpr hs
    let t : Ply := ⟨(399-n) % 400,Nat.mod_lt _ (by decide)⟩
    let i : Info := ⟨b.actor,r,t,b.hand b.actor,s b.actor,b.past b.actor⟩
    let a := (if b.actor then y else x) i
    let d := step b r t a
    change (if b.actor = p then 1 else 0) + plays x y r s p n d ≤
      baseTime b p + ((if b.actor ≠ p ∧ (resolve b a).source.isSome then 1 else 0) +
        gifts x y r s p n d)
    have h := ih d
    have hd : d.actor = !b.actor := rfl
    have len : d.stock.length =
        if (resolve b a).source.isSome then b.stock.length else b.stock.length-1 := by
      cases he : (resolve b a).source <;> simp [d,step,he,drawFrom]
    unfold baseTime at h ⊢
    rw [len,hd] at h
    by_cases he : b.actor = p
    · have ne : (!b.actor) ≠ p := by rw [he]; cases p <;> decide
      simp only [if_neg ne] at h
      simp only [if_pos he]
      split at h <;> omega
    · have eq : (!b.actor) = p := by cases p <;> cases ha : b.actor <;> simp [ha] at he ⊢
      simp only [if_pos eq] at h
      rw [if_neg he,if_neg he]
      by_cases pick : (resolve b a).source.isSome = true
      · rw [if_pos ⟨he,pick⟩]
        rw [if_pos pick] at h
        omega
      · rw [if_neg (by simp [pick])]
        rw [if_neg pick] at h
        omega

theorem collective (sound : Sound b) (S : Finset Color)
    (ok : ∀ j ∈ S, funded ((play x y r s n b).cols p j)) :
    (∑ j ∈ S, needed (b.cols p j) (b.cols (!p) j)) - baseTime b p ≤
      gifts x y r s p n b := by
  have h := (portfolio x y r s n b p sound S _ (with_gifts x y r s p n b) ok).2
  omega

theorem saved (t : Ply) (a : Move) (ok : legal b a = true) (placed : a.place = true)
    (sound : Sound b) (live : b.stock ≠ []) :
    let c := b.hand b.actor a.slot
    let k := color c
    let d := step b r t a
    let mine := c :: b.cols b.actor k
    funded ((play x y r s n d).cols b.actor k) →
      possible mine (b.cols (!b.actor) k) = true ∧
      needed mine (b.cols (!b.actor) k) - timeAfter b.stock.length a ≤
        gifts x y r s b.actor n d := by
  intro c k d mine ends
  have me : d.cols b.actor k = mine := by
    simp only [d,step,resolve_fixed b a ok,placed,↓reduceIte,Function.update_self]
    simp only [k,c,mine,Function.update_self]
  have them : d.cols (!b.actor) k = b.cols (!b.actor) k := by
    simp only [d,step]
    split <;> cases b.actor <;> simp
  have ne : d.actor ≠ b.actor := by
    change (!b.actor) ≠ b.actor
    cases b.actor <;> decide
  have time : baseTime d b.actor = timeAfter b.stock.length a := by
    rw [baseTime,if_neg ne]
    cases ha : a.source <;> simp [d,step,resolve_fixed b a ok,ha,drawFrom,timeAfter]
    omega
  have hd := sound.moved r t a live
  have h := time_needed x y r s n d b.actor k hd ends
  have l := length_cap x y r s n d b.actor k
  have g := with_gifts x y r s b.actor n d
  rw [time] at g
  rw [me,them] at h
  rw [me] at l
  exact ⟨h.1, by omega⟩

theorem new_colors (sound : Sound b) (S : Finset Color)
    (fresh : ∀ j ∈ S, b.cols p j = [])
    (ok : ∀ j ∈ S, funded ((play x y r s n b).cols p j)) :
    3 * S.card - baseTime b p ≤ gifts x y r s p n b := by
  have cost : 3 * S.card ≤ ∑ j ∈ S, needed (b.cols p j) (b.cols (!p) j) := by
    rw [Nat.mul_comm, ← smul_eq_mul, ← Finset.sum_const]
    apply Finset.sum_le_sum
    intro j hj
    have enough := (time_needed x y r s n b p j sound (ok j hj)).1
    rw [fresh j hj] at enough ⊢
    exact (three_to_five _ enough).1
  exact le_trans (Nat.sub_le_sub_right cost _) (collective x y r s p n b sound S ok)

/-- If the public race test flagged a move which nevertheless broke even,
the opponent must actually have drawn at least one pile card afterward. -/
theorem recovery_requires_delay (t : Ply) (a : Move) (ok : legal b a = true)
    (placed : a.place = true) (sound : Sound b) (live : b.stock ≠ [])
    (low : maxAfter b a < 20)
    (ends : funded ((play x y r s n (step b r t a)).cols b.actor
      (color (b.hand b.actor a.slot)))) :
    0 < gifts x y r s b.actor n (step b r t a) := by
  have h := saved x y r s n b t a ok placed sound live ends
  by_contra! none
  apply low.not_ge
  simp only [maxAfter]
  rw [needed_iff]
  exact ⟨h.1,by omega⟩

end LostCities.Recovery
