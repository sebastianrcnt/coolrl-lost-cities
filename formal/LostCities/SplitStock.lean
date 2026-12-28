import LostCities.CountUpper

/-! Against the actual pair of plans, a shuffle can separate the stock cards
each seat receives, regardless of the number of pile draws. -/

namespace LostCities.SplitStock
open Denial OpeningTarget Counts

/-- An actual pile pickup of this specific card in the given round. -/
def Picked (h : History) (r : Round) (p : Bool) (c : Card) : Prop :=
  ∃ t e, h r t = some e ∧ e.actor = p ∧ e.source ≠ none ∧ e.seenDraw = some c

private def Seen (h : History) (r : Round) (p : Bool) (c : Card) (n : ℕ) : Prop :=
  ∃ t : Ply, t.val < 400-n ∧ ∃ e, h r t = some e ∧ e.actor = p ∧
    e.source ≠ none ∧ e.seenDraw = some c

private def inside (l u : ℕ) (p : Bool) (c : Card) : Prop :=
  if p then u ≤ (color c).val else (color c).val ≤ l

private def ok (r : Round) (b : Board) (n l u : ℕ) (p : Bool) (c : Card) : Prop :=
  inside l u p c ∨ Seen (b.past p) r p c n

private structure Bound (r : Round) (b : Board) (n l u : ℕ) : Prop where
  clock : n ≤ 400
  order : l ≤ u
  deck : ∀ c ∈ b.stock, l ≤ (color c).val ∧ (color c).val ≤ u
  hand : ∀ p i, ok r b n l u p (b.hand p i)
  table : ∀ p j c, c ∈ b.cols p j → color c = j ∧ ok r b n l u p c

variable {r : Round} {b : Board} {n l u : ℕ}

private theorem recorded (m : Move) (p : Bool) (c : Card)
    (hc : n+1 ≤ 400) (h : Seen (b.past p) r p c (n+1)) :
    Seen ((step b r (t n) m).past p) r p c n := by
  obtain ⟨i,hi,e,he,he'⟩ := h
  have ht : (t n).val = 399 - n := Nat.mod_eq_of_lt (by omega)
  have ne : i ≠ t n := by intro eq;rw [eq] at hi;omega
  exact ⟨i,by omega,e,by simpa only [step,Function.update_self,
    Function.update_of_ne ne] using he,he'⟩

private theorem picked_now (m : Move) (hc : n+1 ≤ 400)
    (h : (resolve b m).source ≠ none) :
    Seen ((step b r (t n) m).past b.actor) r b.actor
      ((drawFrom b (resolve b m)).headD 0) n := by
  have ht : (t n).val = 399 - n := Nat.mod_eq_of_lt (by omega)
  refine ⟨t n,by omega,visible b.actor b.actor (b.hand b.actor (resolve b m).slot) (resolve b m)
     ((drawFrom b (resolve b m)).headD 0),?_,rfl,h,?_⟩
  · simp only [step,Function.update_self]
  · simp [visible]

private theorem old {l' u' : ℕ} (m : Move)
    (hc : n+1 ≤ 400) (hl : l ≤ l') (hu : u' ≤ u) {p : Bool} {c : Card}
    (h : ok r b (n+1) l u p c) : ok r (step b r (t n) m) n l' u' p c := by
  rcases h with h | h
  · left; cases p <;> simp [inside] at h ⊢ <;> omega
  · exact .inr (recorded m p c hc h)

private theorem progress {l' u' : ℕ} (m : Move)
    (h : Bound r b (n+1) l u) (hl : l ≤ l') (hu : u' ≤ u) (ord : l' ≤ u')
    (deck : ∀ c ∈ (step b r (t n) m).stock, l' ≤ (color c).val ∧ (color c).val ≤ u')
    (draw : (resolve b m).source = none → inside l' u' b.actor (b.stock.headD 0)) :
    Bound r (step b r (t n) m) n l' u' := by
  have prev {p c} (hv : ok r b (n+1) l u p c) := old m h.clock hl hu hv
  refine ⟨Nat.le_of_succ_le h.clock,ord,deck,?_,?_⟩
  · intro p i
    by_cases hp : p = b.actor
    · subst p
      by_cases hi : i = (resolve b m).slot
      · subst i
        have he : (step b r (t n) m).hand b.actor (resolve b m).slot =
            (drawFrom b (resolve b m)).headD 0 := by simp only [step,Function.update_self]
        rw [he]
        by_cases hd : (resolve b m).source = none
        · left; simpa only [drawFrom,hd] using draw hd
        · exact .inr (picked_now m h.clock hd)
      · have he : (step b r (t n) m).hand b.actor i = b.hand b.actor i := by
          simp only [step,Function.update_self,Function.update_of_ne hi]
        rw [he]
        exact prev (h.hand _ _)
    · have he : (step b r (t n) m).hand p i = b.hand p i := by
        simp only [step,Function.update_of_ne hp]
      rw [he]
      exact prev (h.hand _ _)
  · intro p j c hc
    have orig : c ∈ b.cols p j → color c = j ∧ ok r (step b r (t n) m) n l' u' p c :=
      fun h0 => ⟨(h.table _ _ _ h0).1,prev (h.table _ _ _ h0).2⟩
    simp only [step] at hc
    split at hc
    · by_cases hp : p = b.actor
      · subst p
        rw [Function.update_self,Function.update_apply] at hc
        split at hc
        · rename_i he
          rcases List.mem_cons.mp hc with rfl|hc
          · exact ⟨he.symm,prev (h.hand _ _)⟩
          · exact orig (by rw [he];exact hc)
        · exact orig hc
      · rw [Function.update_of_ne hp] at hc
        exact orig hc
    · exact orig hc



/-- Permute cards across colors, preserving each color's full order. -/
private structure Stable (v w : List Card) : Prop where
  perm : v.Perm w
  same : ∀ j : Color, v.filter (fun c => color c == j) = w.filter (fun c => color c == j)

private theorem Stable.id (v : List Card) : Stable v v :=
  ⟨List.Perm.refl v,fun _ => rfl⟩

private theorem Stable.cons {v w : List Card} (h : Stable v w) (c : Card) :
    Stable (c::v) (c::w) :=
  ⟨h.perm.cons _,fun j => by simp only [List.filter_cons,h.same]⟩

private theorem Stable.trans {v w z : List Card} (h : Stable v w) (k : Stable w z) :
    Stable v z := ⟨h.perm.trans k.perm,fun i => (h.same i).trans (k.same i)⟩

private theorem promote (v : List Card) (c : Card) (hc : c ∈ v) :
    ∃ d w, color d = color c ∧ Stable (d::w) v := by
  induction v with
  | nil => cases hc
  | cons a v ih =>
    by_cases h : color a = color c
    · exact ⟨a,v,h,.id _⟩
    obtain ⟨d,w,hd,hw⟩ := ih ((List.mem_cons.mp hc).resolve_left (by rintro rfl;exact h rfl))
    refine ⟨d,a::w,hd,Stable.trans ⟨List.Perm.swap _ _ _,?_⟩ (hw.cons a)⟩
    intro j
    by_cases hj : color a = j
    · subst j; simp [hd,Ne.symm h]
    · simp [List.filter_cons,hj]

private theorem prepare (h : Bound r b (n+1) l u) (live : b.stock ≠ []) :
    ∃ L : List Card, Stable L b.stock ∧
      ∀ m : Move, ∃ l' u', Bound r (step (restock b L) r (t n) m) n l' u' := by
  have hne : b.stock.toFinset.Nonempty := by
    obtain ⟨a,ha⟩ := List.exists_mem_of_ne_nil _ live
    exact ⟨a,List.mem_toFinset.mpr ha⟩
  have move (c : Card) (tail : List Card) (perm : Stable (c::tail) b.stock)
      (ord : ∀ a ∈ b.stock, if b.actor then (color a).val ≤ (color c).val else (color c).val ≤ (color a).val) :
      ∀ m : Move, ∃ l' u', Bound r (step (restock b (c :: tail)) r (t n) m)
        n l' u' := by
    intro m
    let d := restock b (c :: tail)
    have hc : c ∈ b.stock := perm.perm.mem_iff.mp (by simp)
    have hd : Bound r d (n+1) l u :=
      ⟨h.clock,h.order,fun a ha => h.deck _ (perm.perm.mem_iff.mp ha),h.hand,h.table⟩
    by_cases eq : (resolve d m).source = none
    · have st : (step d r (t n) m).stock = d.stock.tail := by
        simp only [step,eq,drawFrom];rfl
      obtain ⟨lo,hi⟩ := h.deck c hc
      cases act : b.actor with
      | false =>
        refine ⟨(color c).val,u,progress m hd lo le_rfl hi ?_ ?_⟩
        · intro a ha
          rw [st] at ha
          have mem := List.mem_of_mem_tail ha
          exact ⟨by simpa [act] using ord a (perm.perm.mem_iff.mp mem),(hd.deck _ mem).2⟩
        · simp [inside,restock,act]
      | true =>
        refine ⟨l,(color c).val,progress m hd le_rfl hi lo ?_ ?_⟩
        · intro a ha
          rw [st] at ha
          have mem := List.mem_of_mem_tail ha
          exact ⟨(hd.deck _ mem).1,by simpa [act] using ord a (perm.perm.mem_iff.mp mem)⟩
        · simp [inside,restock,act]
    · have st : (step d r (t n) m).stock = d.stock := by
        simp [step,eq]
      refine ⟨l,u,progress m hd le_rfl le_rfl h.order ?_ (fun hr => (eq hr).elim)⟩
      rw [st]; exact hd.deck
  cases ha : b.actor with
  | false =>
    obtain ⟨c,hc,hmin⟩ := Finset.exists_min_image b.stock.toFinset (fun c => (color c).val) hne
    have mem := List.mem_toFinset.mp hc
    obtain ⟨d,w,hd,hp⟩ := promote b.stock c mem
    exact ⟨_,hp,move d w hp
      (fun a hm => by simpa [ha,hd] using hmin a (List.mem_toFinset.mpr hm))⟩
  | true =>
    obtain ⟨c,hc,hmax⟩ := Finset.exists_max_image b.stock.toFinset (fun c => (color c).val) hne
    have mem := List.mem_toFinset.mp hc
    obtain ⟨d,w,hd,hp⟩ := promote b.stock c mem
    exact ⟨_,hp,move d w hp
      (fun a hm => by simpa [ha,hd] using hmax a (List.mem_toFinset.mpr hm))⟩

/-- All cards of this expedition were drawn from piles by its owner. -/
def Supplied (b : Board) (r : Round) (p : Bool) (j : Color) : Prop :=
  b.cols p j ≠ [] ∧ ∀ c ∈ b.cols p j, Picked (b.past p) r p c

/-- A single color can be shared without requiring any pile acquisition.
Every other color played by both seats has a pile-supplied side. -/
def Narrow (b : Board) (r : Round) : Prop :=
  ∃ z : Color, ∀ j : Color, j ≠ z → b.cols false j ≠ [] → b.cols true j ≠ [] →
    Supplied b r false j ∨ Supplied b r true j

private theorem narrow (h : Bound r b n l u) : Narrow b r := by
  have pick (p : Bool) (j : Color) (hne : b.cols p j ≠ [])
      (outside : ∀ c : Card, color c = j → ¬ inside l u p c) : Supplied b r p j := by
    refine ⟨hne,?_⟩
    intro c hc
    obtain ⟨col,ho⟩ := h.table p j c hc
    obtain ⟨i,_,he⟩ := ho.resolve_left (outside c col)
    exact ⟨i,he⟩
  let z : Color := ⟨min 4 (l), by omega⟩
  refine ⟨z,fun j hne hf ht => ?_⟩
  have ne : j.val ≠ min 4 (l) := Fin.val_ne_of_ne hne
  have lord := h.order
  by_cases lo : l < j.val
  · left
    exact pick false j hf (fun c eq => by
      have e : (color c).val = j.val := congrArg Fin.val eq
      simp [inside]; omega)
  · right
    exact pick true j ht (fun c eq => by
      have e : (color c).val = j.val := congrArg Fin.val eq
      simp [inside]; omega)

private def Good (x y : Plan) (s : Bool → Starts) (r : Round) (n : ℕ) (b : Board) : Prop :=
  ∃ L, Stable L b.stock ∧ Narrow (play x y r s n (restock b L)) r

-- Variant of Ordering.back which keeps the public draw history as well.
private theorem back {x y : Plan} {s : Bool → Starts} (hs : b.stock ≠ [])
    (h : Good x y s r n (step b r (t n) (choose r x y s n b))) :
    Good x y s r (n+1) b := by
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
    have hp' : Stable l b.stock := by simpa only [step,old,ha] using hp
    have hl : l ≠ [] := fun hnil => hs ((hnil ▸ hp'.perm.symm : b.stock.Perm []).eq_nil)
    refine ⟨l,hp',?_⟩
    rw [unfold_play _ _ _ _ _ hl]
    have eq : step (restock b l) r (t n) (choose r x y s n (restock b l)) =
        restock (step b r (t n) (choose r x y s n b)) l := by
      simp only [step,same _ hl,old,drawFrom,ha]
      rfl
    rw [eq]; exact he


private theorem sorted_stock (x y : Plan) (s : Bool → Starts)
    (h : Bound r b n l u) : Good x y s r n b := by
  induction n generalizing b l u with
  | zero => exact ⟨_,Stable.id _,narrow h⟩
  | succ n ih =>
    by_cases live : b.stock ≠ []
    · obtain ⟨L,perm,all⟩ := prepare h live
      let d := restock b L
      have hd : d.stock ≠ [] := fun he => live ((he ▸ perm.perm.symm : b.stock.Perm []).eq_nil)
      obtain ⟨_,_,hn⟩ := all (choose r x y s n d)
      obtain ⟨w,hw,hf⟩ := back hd (ih hn)
      exact ⟨w,hw.trans perm,hf⟩
    · refine ⟨_,Stable.id _,?_⟩
      rw [play,if_pos (by simp [restock,not_not.mp live])]
      exact narrow h

-- The initial hands are the eight lowest and eight highest cards.
private def slot (i : Card) : Card :=
  if i.val < 8 then i else if h : i.val < 16 then ⟨i.val + 44,by omega⟩
    else if i.val < 52 then i else ⟨i.val-44,by omega⟩

private theorem slot_twice (i : Card) : slot (slot i) = i :=
  (by decide : ∀ j : Card, slot (slot j) = j) i

private def layout : Deal := ⟨slot,slot,slot_twice,slot_twice⟩

private theorem stable_deal (d : Deal) (l : List Card)
    (h : Stable l ((List.ofFn d).drop 16)) :
    ∃ d' : Deal, Stable (List.ofFn d') (List.ofFn d) ∧ ∀ p past, deal d' p past = restock (deal d p past) l := by
  let front := (List.ofFn d).take 16
  have hf : front.length = 16 := by simp [front]
  have perm : (front ++ l).Perm (List.ofFn d) := by
    simpa [front] using h.perm.append_left front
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
  refine ⟨e,⟨by rw [he];exact perm,?_⟩,fun p past => by simp only [restock,deal,deck,funext hands]⟩
  intro j
  rw [he,List.filter_append,h.same,← List.filter_append]
  unfold front
  rw [List.take_append_drop]

abbrev Code := Color → Equiv.Perm (Fin 12)

private def pack : Color × Fin 12 ≃ Card := finProdFinEquiv

private def perColor (a : Code) : Color × Fin 12 ≃ Color × Fin 12 where
  toFun x := (x.1, a x.1 x.2)
  invFun x := (x.1, (a x.1).symm x.2)
  left_inv x := by simp
  right_inv x := by simp

private def relabel (a : Code) : Deal := pack.symm.trans ((perColor a).trans pack)

private theorem color_relabel (a : Code) (c : Card) : color (relabel a c) = color c := by
  have e (w : Color × Fin 12) : color (pack w) = w.1 :=
    (by decide : ∀ x : Color × Fin 12, color (pack x) = x.1) w
  obtain ⟨q,rfl⟩ := pack.surjective c
  simp [relabel,e,perColor]

private def laid (a : Code) : Deal := layout.trans (relabel a)

private theorem layout_color (p : Bool) (i : Fin 8) :
    inside 0 4 p (layout ⟨i.val + (if p then 8 else 0),by split <;> omega⟩) := by
  cases p <;> fin_cases i <;> unfold inside <;> simp only [Bool.false_eq_true,↓reduceIte] <;> decide

private theorem launch (a : Code) (q : Bool) (past : Bool → History) (r : Round) :
    Bound r (deal (laid a) q past) 400 0 4 := by
  refine ⟨le_rfl,by decide,?_,?_,?_⟩
  · intro c _; exact ⟨Nat.zero_le _,by omega⟩
  · intro p i
    left
    let f := fun j : Fin 8 => laid a ⟨j.val + (if p then 8 else 0), by split <;> omega⟩
    have mem : initialHand (laid a) p i ∈ (List.ofFn f).mergeSort := List.getElem_mem _
    rw [List.mem_mergeSort,List.mem_ofFn] at mem
    obtain ⟨j,hj⟩ := mem
    change inside 0 4 p (initialHand (laid a) p i)
    rw [← hj]
    simp only [f,laid,Equiv.trans_apply,inside,color_relabel]
    exact layout_color p j
  · intro _ _ _ h; cases h

private theorem code_deal (a : Code) (x y : Plan) (s : MatchState) (r : Round) (coin : Bool) :
    ∃ d : Deal, Stable (List.ofFn d) (List.ofFn (laid a)) ∧ ∀ ω : Chance, ω r = (d,coin) → Narrow (roundEnd x y ω s r) r := by
  let first := if s.margin = 0 then coin else decide (s.margin < 0)
  let b := deal (laid a) first s.past
  let starts := fun p => Function.update (s.starts p) r (some (b.hand p))
  obtain ⟨L,hL,h⟩ := sorted_stock x y starts (launch a first s.past r)
  obtain ⟨d,hst,hd⟩ := stable_deal (laid a) L hL
  refine ⟨d,hst,fun ω he => ?_⟩
  simp only [roundEnd,he,hd]
  exact h

private theorem filtered (a : Code) (k : Color) :
    (List.ofFn (laid a)).filter (fun c => color c == k) =
    ((List.ofFn layout).filter (fun c => color c == k)).map (relabel a) := by
  have e : List.ofFn (laid a) = (List.ofFn layout).map (relabel a) :=
    List.ofFn_comp' (⇑layout) (⇑(relabel a))
  rw [e,List.filter_map]
  simp only [Function.comp_def,color_relabel]

/-- All 12! choices in each color can be distinguished in the final deal
by reading its cards of that color in order. -/
theorem many_deals (x y : Plan) (s : MatchState) (r : Round) (coin : Bool) :
    ∃ f : Code ↪ Deal, ∀ a : Code, ∀ ω : Chance, ω r = (f a,coin) →
      Narrow (roundEnd x y ω s r) r := by
  choose f hf hg using fun a : Code => code_deal a x y s r coin
  refine ⟨⟨f,?_⟩,hg⟩
  intro a b h
  have same (c : Card) : relabel a c = relabel b c := by
    have eq := ((hf a).same (color c)).symm
    rw [h,(hf b).same,filtered,filtered] at eq
    apply List.map_inj_left.mp eq
    exact List.mem_filter.mpr ⟨List.mem_ofFn.mpr (layout.surjective c),by simp⟩
  funext k
  apply Equiv.ext
  intro i
  have hci := same (pack (k,i))
  simp only [relabel,Equiv.trans_apply,Equiv.symm_apply_apply,Equiv.apply_eq_iff_eq] at hci
  exact congrArg Prod.snd hci

theorem paired_deal (x y : Plan) (s : MatchState) (r : Round) (coin : Bool) :
    ∃ d : Deal, ∀ ω : Chance, ω r = (d,coin) → Narrow (roundEnd x y ω s r) r := by
  obtain ⟨d,_,h⟩ := code_deal (fun _ => Equiv.refl _) x y s r coin
  exact ⟨d,h⟩

noncomputable section
open scoped Classical

/-- Counts colors, not turns. Multiple pile grabs in one color contribute ≤ 1. -/
def suppliedColors (b : Board) (r : Round) : ℕ :=
  ∑ j : Color, if Supplied b r false j ∨ Supplied b r true j then 1 else 0

def total (b : Board) : ℕ := opened b false + opened b true

theorem opening_bound (h : Narrow b r) : total b ≤ 6 + suppliedColors b r := by
  obtain ⟨z,hz⟩ := h
  unfold total opened suppliedColors
  rw [← Finset.sum_add_distrib]
  have six : (6 : ℕ) = ∑ j : Color, (1 + if j = z then 1 else 0) := by
    simp [Color,Finset.sum_add_distrib]
  rw [six,← Finset.sum_add_distrib]
  apply Finset.sum_le_sum
  intro j _
  by_cases he : j = z
  · simp only [he,↓reduceIte];split_ifs <;> decide
  by_cases a : b.cols false j = []
  · simp only [a,↓reduceIte];split_ifs <;> decide
  by_cases d : b.cols true j = []
  · simp only [d,↓reduceIte];split_ifs <;> decide
  simp [he,a,d,hz j he a d]

/-- The obstruction occurs in all rounds of one possible three-round match,
even though the starter changes according to the accumulated scores. -/
theorem all_rounds (x y : Plan) :
    ∃ ω : Chance, ∀ r, Narrow (finalBoard false x y ω r) r := by
  obtain ⟨a,ha⟩ := paired_deal x y initialMatch 0 false
  let s := nextRound x y (fun _ => (a,false)) initialMatch 0
  obtain ⟨b,hb⟩ := paired_deal x y s 1 false
  let t := nextRound x y (fun _ => (b,false)) s 1
  obtain ⟨c,hc⟩ := paired_deal x y t 2 false
  let ω : Chance := fun r => (if r = 0 then a else if r = 1 then b else c,false)
  have same (u : MatchState) (r : Round) (d : Deal) (eq : ω r = (d,false)) :
      nextRound x y ω u r = nextRound x y (fun _ => (d,false)) u r := by
    simp only [nextRound,eq]
  have e1 : nextRound x y ω initialMatch 0 = s := same _ _ _ rfl
  have e2 : nextRound x y ω s 1 = t := same _ _ _ rfl
  refine ⟨ω,fun r => ?_⟩
  fin_cases r
  · exact ha ω rfl
  · change Narrow (roundEnd x y ω (nextRound x y ω initialMatch 0) 1) 1
    rw [e1]
    exact hb ω rfl
  · change Narrow (roundEnd x y ω
      (nextRound x y ω (nextRound x y ω initialMatch 0) 1) 2) 2
    rw [e1,e2]
    exact hc ω rfl

end
end LostCities.SplitStock
