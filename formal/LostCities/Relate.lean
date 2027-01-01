import LostCities.Shadow

/-! The coupling of the two worlds and its preservation by one move. -/
noncomputable section
open scoped Classical
namespace LostCities.Exchange
open LastTurn Counts Finish Budget

variable (p : Bool) (t₀ : Ply) (D X : Card) (H : Hand)

/-- World A discarded D and keeps X. World B discarded X and keeps D.
J records that seat p has since taken the discarded one back. -/
structure Rel (e : Equiv.Perm (Fin 8)) (k : ℕ) (J : Bool) (A B : Board) : Prop where
  actor : B.actor = A.actor
  stock : B.stock = A.stock
  cols : B.cols = A.cols
  hand : ∀ s, B.hand p s = face D X J (A.hand p (e s))
  rival : ∀ s, B.hand (!p) s = face D X J (A.hand (!p) s)
  pile : ∀ i, B.pile i = (A.pile i).map (face D X J)
  mine : B.hand p = shadow p t₀ D X H (A.past p 2) k
  pastB : B.past p = shift p t₀ D X D (A.past p) k
  pastA : A.past (!p) = shift p t₀ D X X (B.past (!p)) k
  jA : taken p t₀ D (A.past p 2) k = J
  jB : taken p t₀ X (B.past (!p) 2) k = J
  jC : taken p t₀ X (B.past p 2) k = J
  cA : Consistent A k
  cB : Consistent B k
  single : Single A
  outD : D ∉ A.stock
  outX : X ∉ A.stock
  dead : ∀ q, playable (A.cols q (color D)) D = false
  holds : J = false → (∃ b, A.hand p b = X) ∧ ∀ s, A.hand p s ≠ D

variable {p t₀ D X H} {e : Equiv.Perm (Fin 8)} {k : ℕ} {J : Bool} {A B : Board}

theorem dead_push {l : List Card} {c D : Card} (h : playable l D = false)
    (ok : playable l c = true) : playable (c::l) D = false := by
  cases l with
  | nil => simp [playable] at h
  | cons a l =>
    simp [playable] at h ok ⊢
    omega

/-- Legality with the corresponding card. -/
theorem Rel.legal_eq (R : Rel p t₀ D X H e k J A B) (same : color D = color X)
    (sA sB : Fin 8) (pl : Bool) (src : Option Color)
    (card : B.hand A.actor sB = face D X J (A.hand A.actor sA))
    (fixed : pl = true → face D X J (A.hand A.actor sA) = A.hand A.actor sA) :
    legal B ⟨sB,pl,src⟩ = legal A ⟨sA,pl,src⟩ := by
  have hp (i : Color) : (B.pile i).isEmpty = (A.pile i).isEmpty := by rw [R.pile]; simp
  unfold legal
  simp only [R.actor,R.stock,R.cols,card,face_color same,hp]
  cases pl with
  | false => rfl
  | true => rw [fixed rfl]

theorem head_map {l : List Card} (f : Card → Card) (h : l ≠ []) :
    (l.map f).headD 0 = f (l.headD 0) := by
  cases l with
  | nil => exact absurd rfl h
  | cons a l => rfl

theorem draw_eq (R : Rel p t₀ D X H e k J A B) (sA sB : Fin 8) (pl : Bool) (src : Option Color)
    (ok : legal A ⟨sA,pl,src⟩ = true) :
    (drawFrom B ⟨sB,pl,src⟩).headD 0 = face D X J ((drawFrom A ⟨sA,pl,src⟩).headD 0) := by
  have ne := draw_available A _ ok
  cases src with
  | none =>
    simp only [drawFrom] at ne ⊢
    rw [R.stock]
    have mem : A.stock.headD 0 ∈ A.stock := by
      cases h : A.stock with
      | nil => exact absurd h ne
      | cons a l => simp
    exact (face_id (.inr ⟨ne_of_mem_of_not_mem mem R.outD,ne_of_mem_of_not_mem mem R.outX⟩)).symm
  | some i =>
    simp only [drawFrom] at ne ⊢
    rw [R.pile,head_map _ ne]

/-- The card that is taken cannot be D from the stock. -/
theorem from_pile (A : Board) {c : Card} (out : c ∉ A.stock) (m : Move) (ok : legal A m = true)
    (h : (drawFrom A m).headD 0 = c) : m.source.isSome = true := by
  have ne := draw_available A _ ok
  cases hs : m.source with
  | some i => rfl
  | none =>
    simp only [drawFrom,hs] at ne h
    exfalso
    apply out
    cases hh : A.stock with
    | nil => exact absurd hh ne
    | cons a l => rw [hh] at h; simp at h; simp [h]

theorem conv_visible (q a : Bool) (J : Bool) (c z : Card) (sA sB : Fin 8) (pl : Bool)
    (src : Option Color) :
    conv D X J (visible q a c ⟨sA,pl,src⟩ z) =
      visible q a (face D X J c) ⟨sB,pl,src⟩ (face D X J z) := by
  unfold conv face visible rename
  cases J
  · simp only [Bool.false_eq_true,↓reduceIte]; split <;> rfl
  · rfl

/-- Piles after playing or discarding c of color k and drawing from src. -/
def rest (P : Color → List Card) (pl : Bool) (k : Color) (c : Card) :
    Option Color → Color → List Card
  | none => if pl then P else Function.update P k (c :: P k)
  | some j => Function.update (if pl then P else Function.update P k (c :: P k)) j (P j).tail

/-- B after a move, written with the actor, stock and columns of A. -/
def after (A B : Board) (u : Ply) (s : Fin 8) (pl : Bool) (src : Option Color)
    (a b w : Card) : Board where
  hand := Function.update B.hand A.actor (Function.update (B.hand A.actor) s w)
  stock := if src.isSome then A.stock else A.stock.tail
  pile := rest B.pile pl (color a) b src
  cols := if pl then Function.update A.cols A.actor
    (Function.update (A.cols A.actor) (color a) (a :: A.cols A.actor (color a))) else A.cols
  actor := !A.actor
  past := fun q => Function.update (B.past q) 2 (Function.update (B.past q 2) u
    (some (visible q A.actor b ⟨s,pl,src⟩ w)))

theorem or_flag {J : Bool} {P Q : Prop} {i : Decidable P} {j : Decidable Q}
    (h : J = false → (P ↔ Q)) : (J || @decide P i) = (J || @decide Q j) := by
  cases J
  · simpa using h rfl
  · rfl

/-- Corresponding moves keep the worlds coupled. -/
theorem Rel.advance (R : Rel p t₀ D X H e k J A B) (same : color D = color X)
    (u : Ply) (hu : u.val = k) (ht : t₀ < u) (live : A.stock ≠ [])
    (sA sB : Fin 8) (pl : Bool) (src : Option Color)
    (slot : sA = if A.actor = p then e sB else sB)
    (ok : legal A ⟨sA,pl,src⟩ = true)
    (fixed : pl = true → face D X J (A.hand A.actor sA) = A.hand A.actor sA)
    (kept : A.actor = p → J = false → A.hand p sA ≠ X) :
    ∃ e' J', Rel p t₀ D X H e' (k+1) J' (step A 2 u ⟨sA,pl,src⟩) (step B 2 u ⟨sB,pl,src⟩) := by
  subst hu
  have card : B.hand A.actor sB = face D X J (A.hand A.actor sA) := by
    by_cases h : A.actor = p
    · rw [if_pos h] at slot; rw [h,slot]; exact R.hand _
    · rw [if_neg h] at slot
      have : A.actor = !p := by cases p <;> cases ha : A.actor <;> simp [ha] at h ⊢
      rw [this,slot]; exact R.rival _
  have okB : legal B ⟨sB,pl,src⟩ = true := (R.legal_eq same sA sB pl src card fixed).trans ok
  have draw := draw_eq R sA sB pl src ok
  have lB : B.stock ≠ [] := by rw [R.stock]; exact live
  have nA := Finish.next A u ⟨sA,pl,src⟩ R.cA
  have nB := Finish.next B u ⟨sB,pl,src⟩ R.cB
  have sg := R.single.moved 2 u ⟨sA,pl,src⟩ live
  have tail : ∀ c, c ∉ A.stock → c ∉ (step A 2 u ⟨sA,pl,src⟩).stock := by
    intro c h
    simp only [step]
    split
    · exact h
    · rename_i hh
      have : drawFrom A (resolve A ⟨sA,pl,src⟩) = A.stock := by
        cases hs : (resolve A ⟨sA,pl,src⟩).source <;> simp [hs] at hh; simp [drawFrom,hs]
      rw [this]; exact fun g => h (List.mem_of_mem_tail g)
  have fromp : (drawFrom A ⟨sA,pl,src⟩).headD 0 = D → src.isSome = true :=
    from_pile A R.outD _ ok
  have iB : Function.Injective (B.hand p) := by
    intro i j h
    rw [R.hand,R.hand] at h
    have h' := congrArg (face D X J) h
    rw [face_face,face_face] at h'
    exact e.injective (R.single.inj p h')
  generalize hcA : A.hand A.actor sA = a at *
  generalize hzA : (drawFrom A ⟨sA,pl,src⟩).headD 0 = z at *
  let b := face D X J a
  let w := face D X J z
  have eqA : step A 2 u ⟨sA,pl,src⟩ = after A A u sA pl src a a z := by
    unfold step after
    simp only [resolve_fixed _ _ ok,hcA,hzA]
    cases src <;> cases pl <;> simp [drawFrom,rest]
  have eqB : step B 2 u ⟨sB,pl,src⟩ = after A B u sB pl src a b w := by
    unfold step after
    simp only [resolve_fixed _ _ okB,R.actor,card,draw,face_color same,R.cols]
    have hb : pl = true → face D X J a = a := fixed
    cases hp : pl
    · cases src <;> simp [drawFrom,b,w,R.stock,rest]
    · cases src <;> simp [drawFrom,b,w,R.stock,rest,hb hp]
  have hw : J = false → (w = X ↔ z = D) := by
    intro hJ
    simp only [w,face,hJ,Bool.false_eq_true,↓reduceIte]
    rw [Equiv.swap_apply_eq_iff,Equiv.swap_apply_right]
  rw [eqA,eqB]
  rw [eqA] at nA sg tail
  rw [eqB] at nB
  have evAB (q : Bool) : conv D X J (visible q A.actor a ⟨sA,pl,src⟩ z) =
      visible q A.actor b ⟨sB,pl,src⟩ w := conv_visible q A.actor J a z sA sB pl src
  have evBA (q : Bool) : conv D X J (visible q A.actor b ⟨sB,pl,src⟩ w) =
      visible q A.actor a ⟨sA,pl,src⟩ z := by
    rw [conv_visible q A.actor J b w sB sA pl src]
    simp only [b,w,face_face]
  have hand' (s : Fin 8) :
      Function.update B.hand A.actor (Function.update (B.hand A.actor) sB w) p s =
      face D X J (Function.update A.hand A.actor (Function.update (A.hand A.actor) sA z) p (e s)) := by
    by_cases h : A.actor = p
    · rw [if_pos h] at slot
      subst slot
      rw [h,Function.update_self,Function.update_self]
      by_cases hs : s = sB
      · subst s; rw [Function.update_self,Function.update_self]
      · rw [Function.update_of_ne hs,Function.update_of_ne (e.injective.ne hs),R.hand]
    · rw [Function.update_of_ne (Ne.symm h),Function.update_of_ne (Ne.symm h),R.hand]
  have rival' (s : Fin 8) :
      Function.update B.hand A.actor (Function.update (B.hand A.actor) sB w) (!p) s =
      face D X J (Function.update A.hand A.actor (Function.update (A.hand A.actor) sA z) (!p) s) := by
    by_cases h : A.actor = p
    · have : (!p) ≠ A.actor := by rw [h]; cases p <;> decide
      rw [Function.update_of_ne this,Function.update_of_ne this,R.rival]
    · rw [if_neg h] at slot
      have h' : A.actor = !p := by cases p <;> cases ha : A.actor <;> simp [ha] at h ⊢
      subst slot
      rw [h',Function.update_self,Function.update_self]
      by_cases hs : s = sA
      · subst s; rw [Function.update_self,Function.update_self]
      · rw [Function.update_of_ne hs,Function.update_of_ne hs,R.rival]
  have pile' (i : Color) : rest B.pile pl (color a) b src i =
      (rest A.pile pl (color a) a src i).map (face D X J) := by
    have mid (i : Color) :
        (if pl then B.pile else Function.update B.pile (color a) (b :: B.pile (color a))) i =
        ((if pl then A.pile else Function.update A.pile (color a) (a :: A.pile (color a))) i).map
          (face D X J) := by
      cases pl
      · simp only [Bool.false_eq_true,↓reduceIte]
        by_cases h : i = color a
        · subst i; rw [Function.update_self,Function.update_self,R.pile]; rfl
        · rw [Function.update_of_ne h,Function.update_of_ne h,R.pile]
      · exact R.pile i
    cases src with
    | none => exact mid i
    | some j =>
      simp only [rest]
      by_cases h : i = j
      · subst i; rw [Function.update_self,Function.update_self,R.pile,List.map_tail]
      · rw [Function.update_of_ne h,Function.update_of_ne h]; exact mid i
  have dead' (q : Bool) : playable ((if pl then Function.update A.cols A.actor
      (Function.update (A.cols A.actor) (color a) (a :: A.cols A.actor (color a))) else A.cols)
        q (color D)) D = false := by
    cases pl
    · exact R.dead q
    · simp only [↓reduceIte]
      by_cases h : q = A.actor
      · subst q
        rw [Function.update_self]
        by_cases g : color D = color a
        · rw [g,Function.update_self]
          refine dead_push (g ▸ R.dead _) ?_
          have := (Bool.and_eq_true_iff.mp ok).1
          simpa [hcA] using this
        · rw [Function.update_of_ne g]; exact R.dead _
      · rw [Function.update_of_ne h]; exact R.dead _
  have mine' : Function.update B.hand A.actor (Function.update (B.hand A.actor) sB w) p =
      shadow p t₀ D X H (Function.update (A.past p 2) u
        (some (visible p A.actor a ⟨sA,pl,src⟩ z))) (u.val+1) := by
    rw [shadow_next (le_of_lt ht),R.jA,evAB,← R.mine]
    by_cases h : A.actor = p
    · rw [if_pos (show (visible p A.actor a ⟨sA,pl,src⟩ z).actor = p from h)]
      rw [h,Function.update_self]
      funext s
      have cb : B.hand p sB = b := h ▸ card
      simp only [visible,beq_self_eq_true,Bool.true_or,↓reduceIte,Option.getD_some,swapIn]
      by_cases hs : s = sB
      · subst s; rw [Function.update_self,if_pos cb]
      · rw [Function.update_of_ne hs,if_neg (fun g => hs (iB (g.trans cb.symm)))]
    · rw [if_neg (show ¬(visible p A.actor a ⟨sA,pl,src⟩ z).actor = p from h),
        Function.update_of_ne (Ne.symm h)]
  let F : Bool := decide (A.actor = p ∧ z = D)
  have jA' : taken p t₀ D (Function.update (A.past p 2) u
      (some (visible p A.actor a ⟨sA,pl,src⟩ z))) (u.val+1) = (J || F) := by
    rw [taken_next ht,R.jA]
    congr 2
    apply propext
    refine and_congr_right fun h => ?_
    have h : A.actor = p := h
    simp [visible,h]
  have jC' : taken p t₀ X (Function.update (B.past p 2) u
      (some (visible p A.actor b ⟨sB,pl,src⟩ w))) (u.val+1) = (J || F) := by
    rw [taken_next ht,R.jC]
    refine or_flag fun hJ => and_congr_right fun h => ?_
    have h : A.actor = p := h
    simp only [visible,h,beq_self_eq_true,Bool.true_or,↓reduceIte,Option.some.injEq]
    exact hw hJ
  have jB' : taken p t₀ X (Function.update (B.past (!p) 2) u
      (some (visible (!p) A.actor b ⟨sB,pl,src⟩ w))) (u.val+1) = (J || F) := by
    rw [taken_next ht,R.jB]
    refine or_flag fun hJ => and_congr_right fun h => ?_
    have h : A.actor = p := h
    have hp : ((!p) == p) = false := by cases p <;> rfl
    simp only [visible,h,hp,Bool.false_or]
    constructor
    · intro g
      split at g
      · exact (hw hJ).mp (Option.some.inj g)
      · cases g
    · intro g
      rw [if_pos (fromp g),(hw hJ).mpr g]
  have pastB' := shift_write (p := p) (t := t₀) (D := D) (X := X) (T := D) (u := u)
    (e := visible p A.actor a ⟨sA,pl,src⟩ z) (A.past p) (le_of_lt ht)
  rw [R.jA,evAB,← R.pastB] at pastB'
  have pastA' := shift_write (p := p) (t := t₀) (D := D) (X := X) (T := X) (u := u)
    (e := visible (!p) A.actor b ⟨sB,pl,src⟩ w) (B.past (!p)) (le_of_lt ht)
  rw [R.jB,evBA,← R.pastA] at pastA'
  by_cases entry : J = false ∧ A.actor = p ∧ z = D
  · obtain ⟨hJ,act,hz⟩ := entry
    have hF : (J || F) = true := by simp [F,act,hz]
    rw [hF] at jA' jB' jC'
    obtain ⟨⟨i,hi⟩,_⟩ := R.holds hJ
    have hne : i ≠ sA := by rintro rfl; exact kept act hJ hi
    let h' := Function.update A.hand A.actor (Function.update (A.hand A.actor) sA z) p
    have hD : h' sA = D := by simp only [h',act,Function.update_self]; exact hz
    have hX : h' i = X := by
      simp only [h',act,Function.update_self]; rw [Function.update_of_ne hne]; exact hi
    have oD := sg.only (q := p) hD
    have oX := sg.only (q := p) hX
    have inj := sg.inj p
    have idle (c : Card) (h : c ≠ D) (g : c ≠ X) : face D X J c = face D X true c := by
      rw [face_id (.inr ⟨h,g⟩),face_id (.inl rfl)]
    refine ⟨e.trans (Equiv.swap sA i),true,rfl,rfl,rfl,?_,?_,?_,mine',pastB'.symm,pastA'.symm,
      jA',jB',jC',nA,nB,sg,tail D R.outD,tail X R.outX,dead',by simp⟩
    · intro s
      refine (hand' s).trans ?_
      rw [face_id (J := true) (.inl rfl)]
      change face D X J (h' (e s)) = h' (Equiv.swap sA i (e s))
      have fl (c : Card) : face D X J c = Equiv.swap D X c := by simp [face,hJ]
      rw [fl]
      by_cases h1 : e s = sA
      · rw [h1,Equiv.swap_apply_left,hD,hX,Equiv.swap_apply_left]
      by_cases h2 : e s = i
      · rw [h2,Equiv.swap_apply_right,hD,hX,Equiv.swap_apply_right]
      rw [Equiv.swap_apply_of_ne_of_ne h1 h2,Equiv.swap_apply_of_ne_of_ne]
      · intro g; exact h1 (inj (g.trans hD.symm))
      · intro g; exact h2 (inj (g.trans hX.symm))
    · intro s
      refine (rival' s).trans ?_
      exact idle _ (oD.1 s) (oX.1 s)
    · intro j
      refine (pile' j).trans ?_
      apply List.map_congr_left
      intro c hc
      exact idle _ (ne_of_mem_of_not_mem hc (oD.2.2.1 j)) (ne_of_mem_of_not_mem hc (oX.2.2.1 j))
  · have hF : (J || F) = J := by
      cases hJ : J
      · simp only [Bool.false_or,F,decide_eq_false_iff_not]
        exact fun g => entry ⟨hJ,g⟩
      · rfl
    rw [hF] at jA' jB' jC'
    refine ⟨e,J,rfl,rfl,rfl,hand',rival',pile',mine',pastB'.symm,pastA'.symm,
      jA',jB',jC',nA,nB,sg,tail D R.outD,tail X R.outX,dead',fun hJ => ?_⟩
    obtain ⟨⟨i,hi⟩,noD⟩ := R.holds hJ
    change (∃ b, Function.update A.hand A.actor (Function.update (A.hand A.actor) sA z) p b = X) ∧
      ∀ s, Function.update A.hand A.actor (Function.update (A.hand A.actor) sA z) p s ≠ D
    by_cases act : A.actor = p
    · have hne : i ≠ sA := by rintro rfl; exact kept act hJ hi
      simp only [act,Function.update_self]
      refine ⟨⟨i,by rw [Function.update_of_ne hne]; exact hi⟩,fun s => ?_⟩
      by_cases hs : s = sA
      · subst s; rw [Function.update_self]; exact fun g => entry ⟨hJ,act,g⟩
      · rw [Function.update_of_ne hs]; exact noD s
    · simp only [Function.update_of_ne (Ne.symm act)]
      exact ⟨⟨i,hi⟩,noD⟩

end LostCities.Exchange
