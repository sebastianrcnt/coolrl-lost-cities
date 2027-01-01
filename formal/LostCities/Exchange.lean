import LostCities.Relate

/-! Discarding the card that neither seat can play is at least as good as
discarding another card of the same color, against every plan that keeps the
dead card until the other one has been taken back (or one stock card is left).
The translations of the two plans use only the observations of their seats. -/
noncomputable section
open scoped Classical
namespace LostCities.Exchange
open LastTurn Counts Finish Budget

def pick (h : Hand) (c : Card) : Fin 8 := if x : ∃ s, h s = c then Classical.choose x else 0

theorem pick_eq {h : Hand} (inj : Function.Injective h) (s : Fin 8) : pick h (h s) = s := by
  have x : ∃ r, h r = h s := ⟨s,rfl⟩
  rw [pick,dif_pos x]
  exact inj (Classical.choose_spec x)

/-- Seat p, holding X after discarding D, imitates x which holds D. -/
def own (p : Bool) (t : Ply) (D X : Card) (H : Hand) (x : Plan) : Plan := fun v =>
  if (proxy v).stock.length = 1 then select v else
    let h := shadow p t D X H (v.past 2) v.ply.val
    let m := x {v with hand := h, past := shift p t D X D v.past v.ply.val}
    ⟨pick v.hand (face D X (taken p t D (v.past 2) v.ply.val) (h m.slot)),m.place,m.source⟩

/-- The other seat, after X was discarded, imitates y facing the discard of D. -/
def rival (p : Bool) (t : Ply) (D X : Card) (y : Plan) : Plan := fun v =>
  if (proxy v).stock.length = 1 then select v else
    let J := taken p t X (v.past 2) v.ply.val
    let h : Hand := fun s => face D X J (v.hand s)
    let m := y {v with hand := h, past := shift p t D X X v.past v.ply.val}
    if J = false ∧ h m.slot = D ∧ m.place = true then ⟨m.slot,false,none⟩ else m

/-- With two or more stock cards left, x does not discard D after ply t
before it has taken X back. -/
def Keeps (p : Bool) (t : Ply) (D X : Card) (x : Plan) : Prop :=
  ∀ v : Info, v.round = 2 → v.seat = p → t < v.ply → 1 < (proxy v).stock.length →
    taken p t X (v.past 2) v.ply.val = false → v.hand (x v).slot ≠ D

/-- The same condition along one actual continuation only. -/
def Holds (p : Bool) (t : Ply) (D X : Card) (x y : Plan) (s : Bool → Starts) : ℕ → Board → Prop
  | 0, _ => True
  | n+1, b => b.stock ≠ [] →
      (b.actor = p → 1 < b.stock.length → taken p t X (b.past p 2) (turn n).val = false →
        b.hand p (x (view b s n)).slot ≠ D) ∧
      Holds p t D X x y s n (step b 2 (turn n) ((if b.actor = p then x else y) (view b s n)))

theorem own_closes (p : Bool) (t : Ply) (D X : Card) (H : Hand) (x : Plan) :
    Closes (own p t D X H x) := fun _ _ h => if_pos h
theorem rival_closes (p : Bool) (t : Ply) (D X : Card) (y : Plan) :
    Closes (rival p t D X y) := fun _ _ h => if_pos h

variable {p : Bool} {t₀ : Ply} {D X : Card} {H : Hand}

theorem flip_seat (u v : Plan) (s : Bool → Starts) (n : ℕ) (b : Board) (p : Bool) :
    seatPlay (!p) u v s n b = seatPlay p v u s n b := by
  unfold seatPlay; cases p <;> rfl

theorem face_fixed {J : Bool} {a : Card} (h : J = false → a ≠ D ∧ a ≠ X) : face D X J a = a := by
  cases J
  · exact face_id (.inr (h rfl))
  · exact face_id (.inl rfl)

theorem rival_hand {e : Equiv.Perm (Fin 8)} {k : ℕ} {J : Bool} {A B : Board}
    (R : Rel p t₀ D X H e k J A B) (hJ : J = false) (s : Fin 8) : A.hand (!p) s ≠ X := by
  obtain ⟨⟨b,hb⟩,_⟩ := R.holds hJ
  exact (R.single.only hb).1 s

/-- Two requests that resolve to corresponding moves preserve the coupling. -/
theorem Rel.requests {e : Equiv.Perm (Fin 8)} {J : Bool} {A B : Board} {u : Ply}
    (R : Rel p t₀ D X H e u.val J A B) (same : color D = color X) (ht : t₀ < u)
    (live : A.stock ≠ []) (mA mB : Move)
    (slot : mA.slot = if A.actor = p then e mB.slot else mB.slot)
    (agree : mA.place = mB.place ∧ mA.source = mB.source ∧
      (mB.place = true → face D X J (A.hand A.actor mA.slot) = A.hand A.actor mA.slot) ∨
      legal A mA = false ∧ mB = ⟨mB.slot,false,none⟩)
    (kept : A.actor = p → J = false → A.hand p mA.slot ≠ X) :
    ∃ e' J', Rel p t₀ D X H e' (u.val+1) J' (step A 2 u mA) (step B 2 u mB) := by
  have lB : B.stock ≠ [] := by rw [R.stock]; exact live
  have card : B.hand A.actor mB.slot = face D X J (A.hand A.actor mA.slot) := by
    by_cases h : A.actor = p
    · rw [if_pos h] at slot; rw [h,slot]; exact R.hand _
    · rw [if_neg h] at slot
      have : A.actor = !p := by cases p <;> cases ha : A.actor <;> simp [ha] at h ⊢
      rw [this,slot]; exact R.rival _
  have go (pl : Bool) (src : Option Color) (hA : resolve A mA = ⟨mA.slot,pl,src⟩)
      (hB : resolve B mB = ⟨mB.slot,pl,src⟩)
      (fixed : pl = true → face D X J (A.hand A.actor mA.slot) = A.hand A.actor mA.slot) :
      ∃ e' J', Rel p t₀ D X H e' (u.val+1) J' (step A 2 u mA) (step B 2 u mB) := by
    rw [← step_resolve A live 2 u mA,← step_resolve B lB 2 u mB,hA,hB]
    exact R.advance same u rfl ht live _ _ pl src slot (hA ▸ resolve_legal A mA live) fixed kept
  have basic : resolve B ⟨mB.slot,false,none⟩ = ⟨mB.slot,false,none⟩ := by
    unfold resolve; split <;> rfl
  rcases agree with ⟨h1,h2,h3⟩|⟨h1,h2⟩
  · have eq : legal B mB = legal A mA := by
      have := R.legal_eq same mA.slot mB.slot mB.place mB.source card h3
      rw [show (⟨mA.slot,mB.place,mB.source⟩ : Move) = mA by rw [← h1,← h2]] at this
      exact this
    by_cases ok : legal A mA = true
    · refine go mB.place mB.source ?_ (resolve_fixed _ _ (eq.trans ok)) h3
      rw [resolve_fixed _ _ ok,← h1,← h2]
    · refine go false none ?_ ?_ (by simp)
      · rw [resolve,if_neg ok]
      · rw [resolve,if_neg (by rw [eq]; exact ok)]
  · refine go false none ?_ ?_ (by simp)
    · rw [resolve,if_neg (by simp [h1])]
    · rw [h2]; exact basic

theorem coupled (same : color D = color X) (x y : Plan)
    (s : Bool → Starts) (n : ℕ) (hn : t₀.val + n < 400) :
    ∀ (A B : Board) (e : Equiv.Perm (Fin 8)) (J : Bool), Rel p t₀ D X H e (400-n) J A B →
      Holds p t₀ D X x (rival p t₀ D X y) s n B →
      lead p (seatPlay p x (rival p t₀ D X y) s n B) ≤
        lead p (seatPlay p (own p t₀ D X H x) y s n A) := by
  induction n with
  | zero =>
    intro A B e J R hx
    change lead p B ≤ lead p A
    unfold lead points; rw [R.cols]
  | succ n ih =>
    intro A B e J R hx
    by_cases live : A.stock = []
    · unfold seatPlay
      rw [empty_play A live,empty_play B (R.stock.trans live)]
      unfold lead points; rw [R.cols]
    have hu : (turn n).val = 400-(n+1) := by simp only [turn]; omega
    have ht : t₀ < turn n := by change t₀.val < (turn n).val; omega
    rw [← hu] at R
    have lB : B.stock ≠ [] := by rw [R.stock]; exact live
    have playNotD (q : Bool) {c : Card} (h : playable (A.cols q (color c)) c = true) : c ≠ D := by
      rintro rfl; rw [R.dead q] at h; exact Bool.noConfusion h
    by_cases one : A.stock.length = 1
    · by_cases act : A.actor = p
      · have h := close_compare B A s n (by omega) x (rival p t₀ D X y) (own p t₀ D X H x) y
          (rival_closes _ _ _ _ _) (own_closes _ _ _ _ _ _) R.actor R.cols R.cB R.cA
          (by rw [R.stock]; exact one) one (by
            intro i hi
            rw [R.actor,act] at hi ⊢
            rw [R.cols] at hi
            refine ⟨e i,?_⟩
            have nd := playNotD p hi
            rw [R.hand] at nd ⊢
            refine (face_fixed fun hJ => ⟨(R.holds hJ).2 _,fun g => nd ?_⟩).symm
            rw [g,hJ]; simp [face])
        rw [R.actor,act] at h
        exact h
      · have act' : A.actor = !p := by cases p <;> cases ha : A.actor <;> simp [ha] at act ⊢
        have h := close_compare A B s n (by omega) y (own p t₀ D X H x) (rival p t₀ D X y) x
          (own_closes _ _ _ _ _ _) (rival_closes _ _ _ _ _) R.actor.symm R.cols.symm R.cA R.cB one
          (by rw [R.stock]; exact one) (by
            intro i hi
            rw [R.actor]
            rw [act'] at hi ⊢
            refine ⟨i,(R.rival i).trans (face_fixed fun hJ => ⟨playNotD _ hi,rival_hand R hJ i⟩)⟩)
        rw [act',flip_seat,flip_seat,lead_flip,lead_flip] at h
        omega
    have two : 1 < A.stock.length := by
      have := List.length_pos_iff.mpr live; omega
    rw [seat_go _ _ _ _ _ _ live,seat_go _ _ _ _ _ _ lB,R.actor]
    have pA := (Finish.same A s n R.cA).2.2.2.2
    have pB := (Finish.same B s n R.cB).2.2.2.2
    obtain ⟨hk,hx⟩ := hx lB
    rw [R.actor] at hk hx
    have next (mA mB : Move) (hh : Holds p t₀ D X x (rival p t₀ D X y) s n (step B 2 (turn n) mB))
        (h : ∃ e' J', Rel p t₀ D X H e' ((turn n).val+1) J'
        (step A 2 (turn n) mA) (step B 2 (turn n) mB)) :
        lead p (seatPlay p x (rival p t₀ D X y) s n (step B 2 (turn n) mB)) ≤
          lead p (seatPlay p (own p t₀ D X H x) y s n (step A 2 (turn n) mA)) := by
      obtain ⟨e',J',h⟩ := h
      rw [show (turn n).val+1 = 400-n by omega] at h
      exact ih (by omega) _ _ e' J' h hh
    apply next _ _ hx
    by_cases act : A.actor = p
    · rw [if_pos act,if_pos act]
      have bact : B.actor = p := R.actor.trans act
      let m := x (view B s n)
      have nd : J = false → B.hand p m.slot ≠ D := by
        intro hJ
        exact hk act (by rw [R.stock]; exact two) (by rw [R.jC,hJ])
      have hm : own p t₀ D X H x (view A s n) = ⟨e m.slot,m.place,m.source⟩ := by
        unfold own
        rw [if_neg (by rw [pA]; exact one)]
        have eq : ({view A s n with
            hand := shadow p t₀ D X H ((view A s n).past 2) (view A s n).ply.val
            past := shift p t₀ D X D (view A s n).past (view A s n).ply.val} : Info) = view B s n := by
          simp only [view,act,bact,← R.mine,← R.pastB]
        dsimp only
        rw [eq]
        have hs : shadow p t₀ D X H ((view A s n).past 2) (view A s n).ply.val = B.hand p := by
          simp only [view,act,← R.mine]
        have hj : taken p t₀ D ((view A s n).past 2) (view A s n).ply.val = J := by
          simp only [view,act,R.jA]
        have hh : (view A s n).hand = A.hand p := by simp only [view,act]
        rw [hs,hj,hh,R.hand,face_face,pick_eq (R.single.inj p)]
      rw [hm]
      have noX : J = false → A.hand p (e m.slot) ≠ X := by
        intro hJ g
        apply nd hJ
        rw [R.hand,g,hJ]; simp [face]
      refine R.requests same ht live _ _ (by rw [if_pos act]) (.inl ⟨rfl,rfl,fun _ => ?_⟩)
        (fun _ => noX)
      rw [act]
      exact face_fixed fun hJ => ⟨(R.holds hJ).2 _,noX hJ⟩
    · rw [if_neg act,if_neg act]
      have act' : A.actor = !p := by cases p <;> cases ha : A.actor <;> simp [ha] at act ⊢
      have bact : B.actor = !p := R.actor.trans act'
      let m := y (view A s n)
      have hm : rival p t₀ D X y (view B s n) =
          if J = false ∧ A.hand (!p) m.slot = D ∧ m.place = true then ⟨m.slot,false,none⟩ else m := by
        unfold rival
        rw [if_neg (by rw [pB,R.stock]; exact one)]
        have hj : taken p t₀ X ((view B s n).past 2) (view B s n).ply.val = J := by
          simp only [view,bact,R.jB]
        have hh : (fun s' => face D X J ((view B s n).hand s')) = A.hand (!p) := by
          funext i
          simp only [view,bact,R.rival,face_face]
        dsimp only
        rw [hj]
        have eq : ({view B s n with
            hand := fun s' => face D X J ((view B s n).hand s')
            past := shift p t₀ D X X (view B s n).past (view B s n).ply.val} : Info) = view A s n := by
          rw [hh]
          simp only [view,act',bact,← R.pastA]
        rw [eq]
        have pt (i : Fin 8) : face D X J ((view B s n).hand i) = A.hand (!p) i := congrFun hh i
        simp only [pt,m]
      rw [hm]
      by_cases c : J = false ∧ A.hand (!p) m.slot = D ∧ m.place = true
      · rw [if_pos c]
        refine R.requests same ht live _ _ (by rw [if_neg act]) (.inr ⟨?_,rfl⟩)
          (fun h => absurd h act)
        change legal A m = false
        simp [legal,act',c.2.1,c.2.2,R.dead]
      · rw [if_neg c]
        refine R.requests same ht live _ _ (by rw [if_neg act]) (.inl ⟨rfl,rfl,fun pl => ?_⟩)
          (fun h => absurd h act)
        rw [act']
        exact face_fixed fun hJ => ⟨fun g => c ⟨hJ,g,pl⟩,rival_hand R hJ _⟩

theorem shadow_start {k : ℕ} {P : Row} (hk : k ≤ t₀.val) : shadow p t₀ D X H P k = H := by
  cases k with
  | zero => rfl
  | succ k => rw [shadow,if_pos (by omega)]

theorem shift_start (T : Card) (h : History) : shift p t₀ D X T h t₀.val = h := by
  have : shade p t₀ D X T (h 2) t₀.val = h 2 := by
    funext u; unfold shade; rw [if_pos (by omega)]
  rw [shift,this,Function.update_eq_self]

/-- The two worlds right after the discards are coupled. -/
theorem begin (b : Board) (t : Ply) (i j : Fin 8) (src : Option Color)
    (hc : Consistent b t.val) (sg : Single b) (live : b.stock ≠ [])
    (same : color (b.hand b.actor i) = color (b.hand b.actor j)) (ne : i ≠ j)
    (dead : ∀ q, playable (b.cols q (color (b.hand b.actor i))) (b.hand b.actor i) = false)
    (ok : legal b ⟨i,false,src⟩ = true) :
    Rel b.actor t (b.hand b.actor i) (b.hand b.actor j) (b.hand b.actor) (Equiv.swap i j)
      (t.val+1) false (step b 2 t ⟨i,false,src⟩) (step b 2 t ⟨j,false,src⟩) := by
  generalize hD : b.hand b.actor i = D at *
  generalize hX : b.hand b.actor j = X at *
  have inj := sg.inj b.actor
  have dx : D ≠ X := fun h => ne (inj (hD.trans (h.trans hX.symm)))
  have oD := sg.only hD
  have oX := sg.only hX
  have okj : legal b ⟨j,false,src⟩ = true := by
    have : legal b ⟨j,false,src⟩ = legal b ⟨i,false,src⟩ := by
      simp only [legal,hD,hX,same,Bool.not_false,Bool.true_or]
    exact this.trans ok
  let z := (drawFrom b ⟨i,false,src⟩).headD 0
  have hz : z ≠ D ∧ z ≠ X := by
    have ne := draw_available b _ ok
    have mem : z ∈ drawFrom b ⟨i,false,src⟩ := by
      change List.headD _ 0 ∈ _
      cases h : drawFrom b ⟨i,false,src⟩ with
      | nil => exact absurd h ne
      | cons a l => simp
    cases src with
    | none => exact ⟨ne_of_mem_of_not_mem mem oD.2.1,ne_of_mem_of_not_mem mem oX.2.1⟩
    | some k => exact ⟨ne_of_mem_of_not_mem mem (oD.2.2.1 k),ne_of_mem_of_not_mem mem (oX.2.2.1 k)⟩
  have nA := Finish.next b t ⟨i,false,src⟩ hc
  have nB := Finish.next b t ⟨j,false,src⟩ hc
  have sgA := sg.moved 2 t ⟨i,false,src⟩ live
  have eqA : step b 2 t ⟨i,false,src⟩ = after b b t i false src D D z := by
    unfold step after
    simp only [resolve_fixed _ _ ok,hD]
    cases src <;> simp [drawFrom,rest,z]
  have eqB : step b 2 t ⟨j,false,src⟩ = after b b t j false src D X z := by
    unfold step after
    simp only [resolve_fixed _ _ okj,hX,← same]
    cases src <;> simp [drawFrom,rest,z]
  rw [eqA] at nA sgA ⊢
  rw [eqB] at nB ⊢
  have fx : face D X false D = X := by simp [face]
  have fd : face D X false X = D := by simp [face]
  have fz : face D X false z = z := face_id (.inr hz)
  have evAB (q : Bool) : conv D X false (visible q b.actor D ⟨i,false,src⟩ z) =
      visible q b.actor X ⟨j,false,src⟩ z := by
    rw [conv_visible q b.actor false D z i j false src,fx,fz]
  have evBA (q : Bool) : conv D X false (visible q b.actor X ⟨j,false,src⟩ z) =
      visible q b.actor D ⟨i,false,src⟩ z := by
    rw [conv_visible q b.actor false X z j i false src,fd,fz]
  have tk (T : Card) (P : Row) : taken b.actor t T P t.val = false := taken_start (by omega)
  refine ⟨rfl,rfl,rfl,?_,?_,?_,?_,?_,?_,taken_start le_rfl,taken_start le_rfl,taken_start le_rfl,
    nA,nB,sgA,?_,?_,dead,fun _ => ⟨⟨j,?_⟩,fun s => ?_⟩⟩
  · intro s
    change Function.update b.hand b.actor (Function.update (b.hand b.actor) j z) b.actor s =
      face D X false (Function.update b.hand b.actor (Function.update (b.hand b.actor) i z)
        b.actor (Equiv.swap i j s))
    rw [Function.update_self,Function.update_self]
    by_cases h1 : s = j
    · subst s; rw [Equiv.swap_apply_right,Function.update_self,Function.update_self,fz]
    by_cases h2 : s = i
    · subst s
      rw [Equiv.swap_apply_left,Function.update_of_ne h1,Function.update_of_ne (Ne.symm ne),
        hD,hX,fd]
    rw [Equiv.swap_apply_of_ne_of_ne h2 h1,Function.update_of_ne h1,Function.update_of_ne h2]
    exact (face_id (.inr ⟨fun g => h2 (inj (g.trans hD.symm)),
      fun g => h1 (inj (g.trans hX.symm))⟩)).symm
  · intro s
    have h : (!b.actor) ≠ b.actor := by cases b.actor <;> decide
    change Function.update b.hand b.actor _ (!b.actor) s =
      face D X false (Function.update b.hand b.actor _ (!b.actor) s)
    rw [Function.update_of_ne h,Function.update_of_ne h]
    exact (face_id (.inr ⟨oD.1 s,oX.1 s⟩)).symm
  · intro k
    change rest b.pile false (color D) X src k = (rest b.pile false (color D) D src k).map _
    have old (k : Color) : (b.pile k).map (face D X false) = b.pile k := by
      conv_rhs => rw [← List.map_id (b.pile k)]
      exact List.map_congr_left fun c hc => face_id (.inr
        ⟨ne_of_mem_of_not_mem hc (oD.2.2.1 k),ne_of_mem_of_not_mem hc (oX.2.2.1 k)⟩)
    have mid (k : Color) : Function.update b.pile (color D) (X :: b.pile (color D)) k =
        (Function.update b.pile (color D) (D :: b.pile (color D)) k).map (face D X false) := by
      by_cases h : k = color D
      · subst k; rw [Function.update_self,Function.update_self,List.map_cons,old,fx]
      · rw [Function.update_of_ne h,Function.update_of_ne h,old]
    cases src with
    | none => exact mid k
    | some r =>
      simp only [rest,Bool.false_eq_true,↓reduceIte]
      by_cases h : k = r
      · subst k; rw [Function.update_self,Function.update_self,List.map_tail,old]
      · rw [Function.update_of_ne h,Function.update_of_ne h]; exact mid k
  · change Function.update b.hand b.actor (Function.update (b.hand b.actor) j z) b.actor =
      shadow b.actor t D X (b.hand b.actor) (Function.update (b.past b.actor 2) t
        (some (visible b.actor b.actor D ⟨i,false,src⟩ z))) (t.val+1)
    rw [shadow_next le_rfl,tk,evAB,shadow_start le_rfl,
      if_pos (show (visible b.actor b.actor D ⟨i,false,src⟩ z).actor = b.actor from rfl),
      Function.update_self]
    funext s
    simp only [visible,beq_self_eq_true,Bool.true_or,↓reduceIte,Option.getD_some,swapIn]
    by_cases h : s = j
    · subst s; rw [Function.update_self,if_pos hX]
    · rw [Function.update_of_ne h,if_neg fun g => h (inj (g.trans hX.symm))]
  · have h := shift_write (p := b.actor) (t := t) (D := D) (X := X) (T := D) (u := t)
      (e := visible b.actor b.actor D ⟨i,false,src⟩ z) (b.past b.actor) le_rfl
    rw [tk,evAB,shift_start] at h
    exact h.symm
  · have h := shift_write (p := b.actor) (t := t) (D := D) (X := X) (T := X) (u := t)
      (e := visible (!b.actor) b.actor X ⟨j,false,src⟩ z) (b.past (!b.actor)) le_rfl
    rw [tk,evBA,shift_start] at h
    exact h.symm
  · change D ∉ (if src.isSome then b.stock else b.stock.tail)
    split
    · exact oD.2.1
    · exact fun g => oD.2.1 (List.mem_of_mem_tail g)
  · change X ∉ (if src.isSome then b.stock else b.stock.tail)
    split
    · exact oX.2.1
    · exact fun g => oX.2.1 (List.mem_of_mem_tail g)
  · change Function.update b.hand b.actor (Function.update (b.hand b.actor) i z) b.actor j = X
    rw [Function.update_self,Function.update_of_ne (Ne.symm ne),hX]
  · change Function.update b.hand b.actor (Function.update (b.hand b.actor) i z) b.actor s ≠ D
    rw [Function.update_self]
    by_cases h : s = i
    · subst s; rw [Function.update_self]; exact hz.1
    · rw [Function.update_of_ne h]; exact fun g => h (inj (g.trans hD.symm))

theorem Keeps.holds {x y : Plan} (hx : Keeps p t₀ D X x) (s : Bool → Starts) (n : ℕ)
    (hn : t₀.val + n < 400) : ∀ b, Consistent b (400-n) → Holds p t₀ D X x y s n b := by
  induction n with
  | zero => exact fun _ _ => trivial
  | succ n ih =>
    intro b hc live
    have hu : (turn n).val = 400-(n+1) := by simp only [turn]; omega
    rw [← hu] at hc
    refine ⟨fun act two free => ?_,ih (by omega) _ ?_⟩
    · have h := hx (view b s n) rfl act (by change t₀.val < (turn n).val; omega)
        (by rw [(Finish.same b s n hc).2.2.2.2]; exact two)
        (by change taken p t₀ X (b.past b.actor 2) (turn n).val = false; rw [act]; exact free)
      change b.hand b.actor _ ≠ D at h
      rw [act] at h
      exact h
    · rw [show 400-n = (turn n).val+1 by omega]
      exact Finish.next _ _ _ hc

theorem holds_late {x y : Plan} (s : Bool → Starts) (n : ℕ) :
    ∀ b : Board, b.stock.length ≤ 1 → Holds p t₀ D X x y s n b := by
  induction n with
  | zero => exact fun _ _ => trivial
  | succ n ih =>
    intro b h _
    exact ⟨fun _ g => absurd g (by omega),ih _ ((stock_le _ _ _ _).trans h)⟩

theorem payoff_seat (b : Board) (s : Bool → Starts) (c : ℤ) (n : ℕ) (a : Move) (x y : Plan) :
    Signal.payoff b s c n a x y =
      c + lead b.actor (seatPlay b.actor x y s n (step b 2 (turn n) a)) := by
  unfold Signal.payoff finalValue lead seatPlay
  exact add_sub_assoc _ _ _

/-- Same-color exchange at a board. Slot i holds the dead card D, slot j the
card X. The translated plans do not depend on the hidden cards. -/
theorem exchange (b : Board) (s : Bool → Starts) (c : ℤ) (n : ℕ) (hn : n < 400)
    (i j : Fin 8) (src : Option Color) (x y : Plan)
    (hc : Consistent b (turn n).val) (sg : Single b) (live : b.stock ≠ [])
    (same : color (b.hand b.actor i) = color (b.hand b.actor j)) (ne : i ≠ j)
    (dead : ∀ q, playable (b.cols q (color (b.hand b.actor i))) (b.hand b.actor i) = false)
    (ok : legal b ⟨i,false,src⟩ = true) :
    let D := b.hand b.actor i
    let X := b.hand b.actor j
    let y' := rival b.actor (turn n) D X y
    Holds b.actor (turn n) D X x y' s n (step b 2 (turn n) ⟨j,false,src⟩) →
    Signal.payoff b s c n ⟨j,false,src⟩ x y' ≤
      Signal.payoff b s c n ⟨i,false,src⟩ (own b.actor (turn n) D X (b.hand b.actor) x) y := by
  intro D X y' hold
  have R := begin b (turn n) i j src hc sg live same ne dead ok
  have hu : (turn n).val = 399-n := by simp only [turn]; omega
  rw [show (turn n).val+1 = 400-n by omega] at R
  have h := coupled same x y s n (by omega) _ _ _ _ R hold
  rw [payoff_seat,payoff_seat]
  exact Int.add_le_add_left h c

open Absolute

theorem single_prefix {x y : Plan} {ω : Chance} {r : Round} {n : ℕ} {b : Board}
    (h : Prefix x y ω r n b) : Single b := by
  induction h with
  | first => exact Single.dealt _ _ _
  | more _ live ih => exact ih.moved _ _ _ live

variable {i : Info}

theorem world_facts (hr : i.round = 2) (w : World i) :
    w.n < 400 ∧ Consistent w.b (turn w.n).val ∧ turn w.n = i.ply ∧ w.b.actor = i.seat ∧
      w.b.hand w.b.actor = i.hand ∧ Single w.b := by
  have sg := single_prefix w.path
  have path := w.path
  rw [hr] at path
  obtain ⟨hn,hc⟩ := inv path
  have ht : (turn w.n).val = 400-(w.n+1) := by simp only [turn]; omega
  have o := w.obs
  exact ⟨by omega,ht ▸ hc,congrArg Info.ply o,congrArg Info.seat o,congrArg Info.hand o,sg⟩

/-- Conditions visible to the mover: the cards in slots a and z have one
color, and the one in slot a fits neither expedition any more. -/
structure Twin (i : Info) (a z : Fin 8) (src : Option Color) : Prop where
  last : i.round = 2
  ne : a ≠ z
  same : color (i.hand a) = color (i.hand z)
  dead : ∀ q, playable ((proxy i).cols q (color (i.hand a))) (i.hand a) = false
  ok : legal (proxy i) ⟨a,false,src⟩ = true

theorem drawn_any (b : Board) (t : Ply) (m : Move) (h : m.source = none) :
    (step b 2 t m).stock.length = b.stock.length - 1 := by
  have he : (resolve b m).source = none := by unfold resolve; split <;> simp [h]
  simp [step,he,drawFrom]

theorem drawn (b : Board) (t : Ply) (z : Fin 8) :
    (step b 2 t ⟨z,false,none⟩).stock.length = b.stock.length - 1 := drawn_any b t _ rfl

theorem at_world {a z : Fin 8} {src : Option Color} (h : Twin i a z src) (x y : Plan)
    (w : World i)
    (hold : Consistent (step w.b 2 i.ply ⟨z,false,src⟩) (i.ply.val+1) → i.ply.val + w.n = 399 →
      Holds i.seat i.ply (i.hand a) (i.hand z) x (rival i.seat i.ply (i.hand a) (i.hand z) y)
        w.s w.n (step w.b 2 i.ply ⟨z,false,src⟩)) :
    Absolute.value w ⟨z,false,src⟩ x (rival i.seat i.ply (i.hand a) (i.hand z) y) ≤
      Absolute.value w ⟨a,false,src⟩ (own i.seat i.ply (i.hand a) (i.hand z) i.hand x) y := by
  obtain ⟨hn,hc,ht,ha,hh,sg⟩ := world_facts h.last w
  have k := known h.last w
  have e := exchange w.b w.s w.c w.n hn a z src x y hc sg w.live
    (by rw [hh]; exact h.same) h.ne (by rw [hh,← k.cols]; exact h.dead) ((k.ok _).symm.trans h.ok)
  dsimp only at e
  rw [hh,ht,ha] at e
  unfold Absolute.value
  rw [if_pos h.last,if_pos h.last]
  refine e (hold ?_ ?_)
  · rw [← ht]; exact Finish.next w.b (turn w.n) ⟨z,false,src⟩ hc
  · rw [← ht]; simp only [turn]; omega

/-- Exchange at an information set, uniformly in hidden cards, the order of
the stock, and the opponent's plan. F and G are fixed before all of them. -/
theorem twin {a z : Fin 8} {src : Option Color} (h : Twin i a z src) :
    ∃ F G : Plan → Plan, ∀ x, Keeps i.seat i.ply (i.hand a) (i.hand z) x →
      ∀ (w : World i) (y : Plan),
        Absolute.value w ⟨z,false,src⟩ x (G y) ≤ Absolute.value w ⟨a,false,src⟩ (F x) y := by
  refine ⟨own i.seat i.ply (i.hand a) (i.hand z) i.hand,
    rival i.seat i.ply (i.hand a) (i.hand z),fun x hx w y => ?_⟩
  refine at_world h x y w fun hc hn => hx.holds w.s w.n ?_ _ ?_
  · omega
  · rw [show 400-w.n = i.ply.val+1 by omega]; exact hc

/-- If the discard leaves one stock card, no condition on x is needed. -/
theorem twin_two {a z : Fin 8} (h : Twin i a z none) (two : (proxy i).stock.length = 2) :
    ∃ F G : Plan → Plan, ∀ x (w : World i) (y : Plan),
      Absolute.value w ⟨z,false,none⟩ x (G y) ≤ Absolute.value w ⟨a,false,none⟩ (F x) y := by
  refine ⟨own i.seat i.ply (i.hand a) (i.hand z) i.hand,
    rival i.seat i.ply (i.hand a) (i.hand z),fun x w y => ?_⟩
  refine at_world h x y w fun _ _ => holds_late _ _ _ ?_
  rw [drawn,← (known h.last w).stock,two]

/-- Three stock cards: no condition on x is needed if the opponent's next
move draws from the stock. -/
theorem twin_three {a z : Fin 8} (h : Twin i a z none) (three : (proxy i).stock.length = 3) :
    ∃ F G : Plan → Plan, ∀ x (w : World i) (y : Plan),
      (∀ v : Info, v.ply.val = i.ply.val+1 → (y v).source = none) →
      Absolute.value w ⟨z,false,none⟩ x (G y) ≤ Absolute.value w ⟨a,false,none⟩ (F x) y := by
  refine ⟨own i.seat i.ply (i.hand a) (i.hand z) i.hand,
    rival i.seat i.ply (i.hand a) (i.hand z),fun x w y hy => ?_⟩
  refine at_world h x y w fun hc hn => ?_
  have act : w.b.actor = i.seat := (world_facts h.last w).2.2.2.1
  have len := drawn w.b i.ply z
  rw [← (known h.last w).stock,three] at len
  have next : (step w.b 2 i.ply ⟨z,false,none⟩).actor = !i.seat := by rw [← act]; rfl
  generalize step w.b 2 i.ply ⟨z,false,none⟩ = d at *
  obtain ⟨m,hm⟩ : ∃ m, w.n = m := ⟨_,rfl⟩
  rw [hm] at hn ⊢
  cases m with
  | zero => trivial
  | succ m =>
    intro live
    have ne : d.actor ≠ i.seat := by rw [next]; cases i.seat <;> decide
    refine ⟨fun g => absurd g ne,holds_late _ _ _ ?_⟩
    rw [if_neg ne]
    have src : (rival i.seat i.ply (i.hand a) (i.hand z) y (view d w.s m)).source = none := by
      have ht : (turn m).val = i.ply.val+1 := by simp only [turn]; omega
      unfold rival
      split
      · rename_i one
        have hs : (proxy (view d w.s m)).stock ≠ [] := by intro e; simp [e] at one
        unfold select
        rw [dif_pos hs]
        exact (Classical.choose_spec (best_exists _ hs)).2.1
      · dsimp only
        split
        · rfl
        · exact hy _ ht
    generalize rival i.seat i.ply (i.hand a) (i.hand z) y (view d w.s m) = q at *
    have := drawn_any d (turn m) q src
    omega

/-- Whatever a keeping plan guarantees after discarding X, some plan
guarantees after discarding D, on any weighting of the hidden worlds. -/
theorem twin_mean {a z : Fin 8} {src : Option Color} (h : Twin i a z src)
    (x : Plan) (hx : Keeps i.seat i.ply (i.hand a) (i.hand z) x) :
    ∃ x' : Plan, ∀ (S : Finset (World i)) (μ : World i → ℝ), (∀ w, 0 ≤ μ w) →
      ∀ v : ℝ, (∀ y, v ≤ ∑ w ∈ S, μ w * (Absolute.value w ⟨z,false,src⟩ x y : ℝ)) →
        ∀ y, v ≤ ∑ w ∈ S, μ w * (Absolute.value w ⟨a,false,src⟩ x' y : ℝ) := by
  obtain ⟨F,G,H⟩ := twin h
  refine ⟨F x,fun S μ pos v hv y => (hv (G y)).trans (Finset.sum_le_sum fun w _ => ?_)⟩
  exact mul_le_mul_of_nonneg_left (by exact_mod_cast H x hx w y) (pos w)

end LostCities.Exchange
