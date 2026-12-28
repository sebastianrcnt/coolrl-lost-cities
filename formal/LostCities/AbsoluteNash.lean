import LostCities.Absolute
import LostCities.Recall

/-! A deviation at one information set, applied only to pure plans
prescribing the bad move, including invalid encodings of a legal discard. -/
noncomputable section
open scoped Classical
namespace LostCities.Absolute
open LastTurn Counts Finish Finish.Recall

variable {l r : Plan} {ω : Chance} {n : ℕ} {b : Board} {a : Move} {δ : ℤ}

theorem prefix_of_visit (v : Visit l r ω n b) : Prefix l r ω 2 n b := by
  induction v with
  | first => exact Prefix.first
  | more _ live _ ih => exact Prefix.more ih live

def atView (l r : Plan) (ω : Chance) (n : ℕ) (b : Board) :=
  view b (setup l r ω) n

def world (v : Visit l r ω (n+1) b) (live : b.stock ≠ []) : World (atView l r ω n b) :=
  ⟨l,r,ω,b,n,prefix_of_visit v,live,rfl⟩

def plays (i : Info) (a : Move) (x : Plan) : Prop := resolve (proxy i) (x i) = a

theorem resolve_eq (v : Visit l r ω (n+1) b) (x : Plan) :
    let i := atView l r ω n b
    resolve (proxy i) (x i) = resolve b (x i) := by
  obtain ⟨hn,hc⟩ := visit_inv v
  have ht : (turn n).val = 399-n := Nat.mod_eq_of_lt (by omega)
  rw [show 400-(n+1) = (turn n).val by omega] at hc
  exact resolve_public b _ n hc _

theorem run (v : Visit l r ω (n+1) b) (live : b.stock ≠ []) (x y : Plan)
    (e : resolve b (x (atView l r ω n b)) = a) :
    value (world v live) a x y =
      (world v live).c + lead b.actor
        (play (if b.actor then y else x) (if b.actor then x else y) 2 (setup l r ω) (n+1) b) := by
  let p := if b.actor then y else x
  let q := if b.actor then x else y
  have h : chosen p q (setup l r ω) n b = x (atView l r ω n b) := by
    unfold chosen
    rw [show (if b.actor then q else p) = x by unfold p q; cases b.actor <;> rfl]
    rfl
  have eq : go p q (setup l r ω) n b = step b 2 (turn n) a := by
    rw [go,h]
    simp only [step,e,resolve_fixed _ _ (e ▸ resolve_legal b _ live : legal b a = true)]
  change Finish.Signal.payoff b (setup l r ω) (world v live).c n a x y =
    _ + lead _ (play p q _ _ _ _)
  rw [unfold_play,if_neg (by simp [live]),eq]
  exact add_sub_assoc _ _ _

theorem improve_at (v : Visit l r ω (n+1) b) (live : b.stock ≠ [])
    {i : Info} (obs : atView l r ω n b = i) (u : Plan)
    (good : ∀ w : World i, legal w.b a = true ∧ legal w.b (u i) = true ∧
      ∀ x y : Plan, value w a x y + δ ≤ value w (u i) u y)
    (use : plays i a (if i.seat then r else l)) :
    δ ≤ change i u l r ω := by
  subst i
  let i := atView l r ω n b
  have ok := (good (world v live)).2.1
  have h := (good (world v live)).2.2 (if b.actor then r else l) (if b.actor then l else r)
  have was : resolve b ((if b.actor then r else l) i) = a :=
    (resolve_eq v (if b.actor then r else l)).symm.trans use
  rw [run v live _ _ was,run v live _ _ (resolve_fixed _ _ ok)] at h
  rw [on_visit v _ rfl,atView,if_pos rfl]
  change δ ≤ lead b.actor (play (if b.actor then l else u) (if b.actor then u else r)
    2 (setup l r ω) (n+1) b) - lead b.actor (play l r 2 (setup l r ω) (n+1) b)
  cases hp : b.actor <;> simp only [hp,↓reduceIte,Bool.false_eq_true] at h ⊢ <;> omega


def fixLeft (i : Info) (a : Move) (u l : Plan) : Plan :=
  if plays i a l then Cut.splice (400-i.ply.val) (left i u) l else l

def fixRight (i : Info) (a : Move) (u r : Plan) : Plan :=
  if plays i a r then Cut.splice (400-i.ply.val) (right i u) r else r

theorem diff_eq (i : Info) (a : Move) (u l r : Plan) (ω : Chance) :
    margin (fixLeft i a u l) r ω - margin l (fixRight i a u r) ω =
      if plays i a (if i.seat then r else l) then change i u l r ω else 0 := by
  cases e : i.seat <;> by_cases hl : plays i a l <;> by_cases hr : plays i a r <;>
    simp [fixLeft,fixRight,hl,hr,e,change,left,right,Cut.identity]

/-- No positive-probability pair of equilibrium plans can actually play an
absolute mistake in the final round. Prescriptions off path are unrestricted. -/
theorem excluded {x y : Strategy} (h : IsNash x y)
    (hl : 0 < x.val l) (hr : 0 < y.val r)
    (v : Visit l r ω (n+1) b) (live : b.stock ≠ []) (δ : ℤ) :
    ¬ Bad (atView l r ω n b) (resolve b (chosen l r (setup l r ω) n b)) δ := by
  let i := atView l r ω n b
  let a := resolve b (chosen l r (setup l r ω) n b)
  change ¬ Bad i a δ
  rintro ⟨_,pos,z,u,eq,good⟩
  subst z
  have use : plays i a (if i.seat then r else l) := resolve_eq v _
  have weak (j k : Plan) (d : Chance) :
      margin j (fixRight i a u k) d ≤ margin (fixLeft i a u j) k d := by
    rw [← sub_nonneg,diff_eq]
    by_cases chosenA : plays i a (if i.seat then k else j)
    · rw [if_pos chosenA]
      by_cases seen : Seen i j k d
      · obtain ⟨m,c,vis,obs⟩ := seen
        by_cases dry : c.stock = []
        · have ht : i.ply = turn m := congrArg Info.ply obs.symm
          rw [on_visit vis i ht u,if_pos obs,empty_play _ dry,empty_play _ dry,sub_self]
        exact pos.le.trans (improve_at vis dry obs u good chosenA)
      · rw [missed _ _ _ _ _ seen]
    · rw [if_neg chosenA]
  let cert : Comparison := ⟨fixLeft i a u,fixRight i a u,weak⟩
  have zero := sub_eq_zero.mpr (cert.equal h hl hr ω).symm
  change margin (fixLeft i a u l) r ω - margin l (fixRight i a u r) ω = 0 at zero
  rw [diff_eq,if_pos use] at zero
  exact (ne_of_gt (pos.trans_le (improve_at v live rfl u good use))) zero

end LostCities.Absolute
