import LostCities.ZeroCap

/-! Reordering the as-yet unseen stock. Every constructed ordering is
realized by a single fixed shuffle chosen in advance. -/
namespace LostCities.Denial

def restock (b : Board) (l : List Card) : Board := { b with stock := l }

theorem as_deal (l : List Card) (hn : l.Nodup) (len : l.length = 60) :
    ∃ d : Deal, List.ofFn d = l := by
  let f : Card → Card := fun i => l.get (Fin.cast len.symm i)
  have inj : Function.Injective f := by
    intro i j he
    have eq := hn.get_inj_iff.mp he
    exact Fin.ext (congrArg (@Fin.val l.length) eq)
  let e : Deal := Equiv.ofBijective f
    ((Fintype.bijective_iff_injective_and_card f).mpr ⟨inj,rfl⟩)
  refine ⟨e,?_⟩
  apply List.ext_getElem
  · rw [List.length_ofFn,len]
  intro i hi hi'
  rw [List.getElem_ofFn]
  rfl

theorem real_deal (d : Deal) (l : List Card)
    (h : l.Perm ((List.ofFn d).drop 16)) :
    ∃ d' : Deal, ∀ p past, deal d' p past = restock (deal d p past) l := by
  let front := (List.ofFn d).take 16
  have hf : front.length = 16 := by simp [front]
  have perm : (front ++ l).Perm (List.ofFn d) := by
    simpa [front] using h.append_left front
  have hn := perm.symm.nodup (List.nodup_ofFn.mpr d.injective)
  have len : (front ++ l).length = 60 := by rw [perm.length_eq,List.length_ofFn]
  obtain ⟨e,he⟩ := as_deal (front ++ l) hn len
  have early (i : Card) (hi : i.val < 16) : e i = d i := by
    have hi' : i.val < front.length := by omega
    have hi'' : e i = (List.ofFn e)[i.val]'(by simp) := by rw [List.getElem_ofFn]
    rw [hi'']
    simp only [he,List.getElem_append_left hi']
    simp only [front,List.getElem_take,List.getElem_ofFn]
  have hands (p : Bool) : initialHand e p = initialHand d p := by
    have eq : (fun i : Fin 8 => e ⟨i.val + (if p then 8 else 0),by split <;> omega⟩) =
        fun i : Fin 8 => d ⟨i.val + (if p then 8 else 0),by split <;> omega⟩ := by
      funext i
      apply early
      simp only
      split <;> omega
    unfold initialHand
    simp only [eq]
  have deck : (List.ofFn e).drop 16 = l := by
    rw [he, ← hf, List.drop_left]
  exact ⟨e,fun p past => by simp only [restock,deal,deck,funext hands]⟩

def t (n : ℕ) : Ply := ⟨(399-n)%400,Nat.mod_lt _ (by decide)⟩
def choose (r : Round) (x y : Plan) (s : Bool → Starts) (n : ℕ) (b : Board) : Move :=
  (if b.actor then y else x) ⟨b.actor,r,t n,b.hand b.actor,s b.actor,b.past b.actor⟩

theorem unfold_play {r : Round} (x y : Plan) (s : Bool → Starts) (n : ℕ) (b : Board) (hs : b.stock ≠ []) :
    play x y r s (n+1) b = play x y r s n (step b r (t n) (choose r x y s n b)) := by
  rw [play, if_neg (by simp [hs])]
  rfl

end LostCities.Denial

/-! Arbitrary stock-order certificates for any predicate on the final board. -/
namespace LostCities.Ordering
open Denial
variable (P : Board → Prop)
def Realized (r : Round) (x y : Plan) (s : Bool → Starts) (n : ℕ) (b : Board) : Prop :=
  ∃ l, l.Perm b.stock ∧ P (play x y r s n (restock b l))

variable {r : Round} {x y : Plan} {s : Bool → Starts} {n : ℕ} {b : Board}

theorem permuteBoard {l : List Card} (hp : l.Perm b.stock)
    (h : Realized P r x y s n (restock b l)) : Realized P r x y s n b := by
  obtain ⟨w,hw,he⟩ := h
  exact ⟨w,hw.trans hp,he⟩

theorem backBoard (hs : b.stock ≠ [])
    (h : Realized P r x y s n (step b r (t n) (choose r x y s n b))) :
    Realized P r x y s (n+1) b := by
  let m := choose r x y s n b
  let a := resolve b m
  obtain ⟨l,hp,he⟩ := h
  have same (w : List Card) (hw : w ≠ []) :
      resolve (restock b w) (choose r x y s n (restock b w)) = a := by
    change resolve (restock b w) m = resolve b m
    cases h : m.source <;> simp [resolve,legal,restock,h,hw,hs]
  have old : resolve b (choose r x y s n b) = a := rfl
  cases ha : a.source with
  | none =>
    obtain ⟨c,u,hu⟩ := List.exists_cons_of_ne_nil hs
    simp only [step,old,ha,drawFrom,hu,List.tail_cons] at hp
    refine ⟨c::l,hu.symm ▸ hp.cons c,?_⟩
    rw [unfold_play _ _ _ _ _ (by simp [restock])]
    have eq : step (restock b (c::l)) r (t n) (choose r x y s n (restock b (c::l))) =
        restock (step b r (t n) (choose r x y s n b)) l := by
      simp only [step,same _ (List.cons_ne_nil _ _),old,drawFrom,ha]
      simp [restock,hu]
    rw [eq]; exact he
  | some k =>
    have hp' : l.Perm b.stock := by simpa only [step,old,ha] using hp
    have hl : l ≠ [] := fun hnil => hs ((hnil ▸ hp'.symm : b.stock.Perm []).eq_nil)
    refine ⟨l,hp',?_⟩
    rw [unfold_play _ _ _ _ _ hl]
    have eq : step (restock b l) r (t n) (choose r x y s n (restock b l)) =
        restock (step b r (t n) (choose r x y s n b)) l := by
      simp only [step,same _ hl,old,drawFrom,ha]
      rfl
    rw [eq]; exact he

abbrev Denied (Q : (Color → List Card) → Prop) :=
  Realized (fun b => Q (b.cols true))

variable (Q : (Color → List Card) → Prop)

theorem permute {l : List Card} (hp : l.Perm b.stock)
    (h : Denied Q r x y s n (restock b l)) : Denied Q r x y s n b :=
  permuteBoard (fun d => Q (d.cols true)) hp h

theorem back (hs : b.stock ≠ [])
    (h : Denied Q r x y s n (step b r (t n) (choose r x y s n b))) :
    Denied Q r x y s (n+1) b :=
  backBoard (fun d => Q (d.cols true)) hs h

end LostCities.Ordering
