import LostCities.Absolute

/-! The rival gets a real turn but cannot extend the match. Bounds use
only public columns and cover even cards that cannot be in their hand. -/
noncomputable section
namespace LostCities.Absolute
open LastTurn Counts Finish Budget

def Range (e : Color → List Card) (L H : ℤ) : Prop :=
  L ≤ 0 ∧ 0 ≤ H ∧ ∀ c : Card, playable (e (color c)) c = true →
    L ≤ increment e c ∧ increment e c ≤ H

def Forced (b : Board) (n : ℕ) (a : Move) :=
  let d := step b 2 (turn (n+1)) a
  d.stock ≠ [] ∧ (n = 0 ∨ (d.stock.length = 1 ∧ ∀ k, d.pile k = []))

theorem bounds (b : Board) (n : ℕ) (a : Move) (s : Bool → Starts) (c L H : ℤ)
    (force : Forced b n a) (range : Range (b.cols (!b.actor)) L H) (x y : Plan) :
    let v := Finish.Signal.payoff b s c (n+1) a x y
    c + now b 0 a - H ≤ v ∧ v ≤ c + now b 0 a - L := by
  let d := step b 2 (turn (n+1)) a
  let l := if b.actor then y else x
  let r := if b.actor then x else y
  let m := chosen l r s n d
  have live : d.stock ≠ [] := force.1
  have hl := resolve_legal d m live
  have ends : EndsHere d n m := by
    rcases force.2 with h|⟨h,p⟩
    · exact .inl h
    refine .inr ⟨h,?_⟩
    change ∀ k, d.pile k = [] at p
    cases eq : (resolve d m).source with
    | none => rfl
    | some k => simp [legal,eq,p] at hl
  have same : d.cols d.actor = b.cols (!b.actor) := unchanged_other b _ _
  rw [← same] at range
  have g : L ≤ gain d (resolve d m) ∧ gain d (resolve d m) ≤ H := by
    by_cases hp : (resolve d m).place = true
    · rw [gain_play hl hp]
      apply range.2.2
      exact (by simpa [hp] using (Bool.and_eq_true_iff.mp hl).1)
    · rw [gain_dump hl hp]
      exact ⟨range.1,range.2.1⟩
  have eq : gain d (resolve d m) = gain d m := by
    simp only [gain,now,points,step,resolve_fixed _ _ hl]
  rw [eq] at g
  have eg : lead d.actor (play l r 2 s (n+1) d) = now d 0 m := by
    rw [unfold_play,if_neg (by simp [live])]
    exact end_value d m s l r n ends
  have ed : lead d.actor d = -now b 0 a := by
    change points d (!b.actor) - points d (!!b.actor) =
      -(points d b.actor - points d (!b.actor))
    rw [Bool.not_not]; omega
  have ef : Finish.Signal.payoff b s c (n+1) a x y = c - now d 0 m := by
    rw [← eg]
    let q := play l r 2 s (n+1) d
    change c + points q b.actor - points q (!b.actor) =
      c - (points q (!b.actor) - points q (!!b.actor))
    rw [Bool.not_not]; omega
  unfold gain at g
  dsimp only
  rw [ef]
  omega

variable {i : Info} {n : ℕ} {a z : Move} {L H δ : ℤ}

/-- Compare the worst reply after the alternative to the best possible
gift after the bad move. The rival can react differently to each. -/
theorem reply_gap (hr : i.round = 2) (live : Nonempty (World i))
    (clock : 399-i.ply.val = n+1) (pos : 0 < δ)
    (ha : legal (proxy i) a = true) (hz : legal (proxy i) z = true)
    (fa : ∀ w : World i, Forced w.b n a) (fz : ∀ w : World i, Forced w.b n z)
    (range : Range ((proxy i).cols (!(proxy i).actor)) L H)
    (gap : gain (proxy i) a + (H-L) + δ ≤ gain (proxy i) z) : Bad i a δ := by
  refine ⟨live,pos,z,(fun _ => z),rfl,fun w => ?_⟩
  have k := known hr w
  refine ⟨(k.ok _).symm.trans ha,(k.ok _).symm.trans hz,fun x y => ?_⟩
  rw [k.actor,k.cols] at range
  rw [value,value,if_pos hr,if_pos hr,k.clock,clock]
  have h1 := (bounds w.b n a w.s w.c L H (fa w) range x y).2
  have h2 := (bounds w.b n z w.s w.c L H (fz w) range (fun _ => z) y).1
  unfold gain at gap
  rw [k.score,k.score] at gap
  omega

theorem dry (hr : i.round = 2) (stock : (proxy i).stock.length = 2)
    (empty : ∀ k, (proxy i).pile k = []) (ha : legal (proxy i) a = true)
    (hp : a.place = true) (hd : a.source = none) (w : World i) : Forced w.b n a := by
  have k := known hr w
  rw [k.stock] at stock
  rw [k.piles] at empty
  have len := source_one w.b stock (turn (n+1)) a hd
  refine ⟨fun e => by rw [e] at len; contradiction,.inr ⟨len,fun j => ?_⟩⟩
  simp only [step,resolve_fixed _ _ ((k.ok a).symm.trans ha),hd,hp,↓reduceIte,empty]

end LostCities.Absolute
