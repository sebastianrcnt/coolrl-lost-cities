import LostCities.Cut
import LostCities.PublicLoss

/-! A public signal lets an opponent react to a certified mistake
without inferring the player's private cards. The deviation is confined
to one chosen ply and to paths on which the public signal fires. -/
noncomputable section
open scoped Classical
namespace LostCities.Finish.Filter
open LastTurn Counts Budget

def flag (b : Board) (a : Move) :=
  b.stock.length = 2 ∧ (a.source = none ∨ costly b a)

def signal (t : Ply) (h : History) : Option Bool :=
  let w := replay h t.val
  match h 2 t with
  | none => none
  | some e =>
    if w.left = 2 ∧ (e.source = none ∨
      (e.place = true ∧ e.source.isSome = true ∧
        unsafeOpen (w.cols e.actor) e.card (e.seenDraw.getD 0)))
    then some e.actor else none

def act (t : Ply) (x : Plan) : Plan := fun u =>
  if u.ply = t then
    if flag (proxy u) (resolve (proxy u) (x u)) then select u else x u
  else match signal t u.past with
    | none => x u
    | some p => if p = u.seat then stop u else select u

theorem signal_step (b : Board) (t : Ply) (a : Move) (hc : Consistent b t.val)
    (q : Bool) :
    signal t ((step b 2 t a).past q) =
      if flag b (resolve b a) then some b.actor else none := by
  unfold Consistent at hc
  simp only [signal,step,before_write _ t _ _ le_rfl,hc,table,Function.update_self]
  cases hs : (resolve b a).source <;> simp [flag,costly,visible,hs]

theorem stable (b : Board) (t u : Ply) (hu : t.val < u.val) (a : Move) (q : Bool) :
    signal t ((step b 2 u a).past q) = signal t (b.past q) := by
  have ne : t ≠ u := ne_of_apply_ne Fin.val hu.ne
  simp only [signal,step,before_write _ u _ _ hu.le,Function.update_self,
    Function.update_of_ne ne]

theorem observes (b : Board) (s : Bool → Starts) (n : ℕ)
    (hc : Consistent b (turn n).val) (a : Move) :
    flag (proxy (view b s n)) a ↔ flag b a := by
  obtain ⟨ha,hh,hc',hp,hs⟩ := same b s n hc
  rw [ha] at hh
  cases h : a.source <;> simp [flag,costly,drawFrom,h,hs,ha,hh,hc',hp]

def watch (p : Bool) (q : Option Bool) (i : Plan) :=
  match q with
  | none => i
  | some r => if r = p then stop else select

theorem continue_eq (t : Ply) (i j : Plan) (s : Bool → Starts)
    (n : ℕ) (b : Board) (ht : t.val < 400-n) (p : Bool) (q : Option Bool)
    (hs : signal t (b.past p) = q) :
    let a := if p then i else act t i
    let c := if p then act t j else j
    let u := if p then i else watch p q i
    let v := if p then watch p q j else j
    play a c 2 s n b = play u v 2 s n b := by
  induction n generalizing b with
  | zero => rfl
  | succ n ih =>
    dsimp only
    rw [unfold_play,unfold_play]
    split
    · rfl
    have htu : (turn n).val = 399-n := Nat.mod_eq_of_lt (by omega)
    have lt : t.val < (turn n).val := by omega
    have ne : turn n ≠ t := ne_of_apply_ne Fin.val lt.ne'
    have he (x : Plan) (e : b.actor = p) : act t x (view b s n) = watch p q x (view b s n) := by
      unfold act
      rw [if_neg (show (view b s n).ply ≠ t from ne)]
      have st : signal t (view b s n).past = q := by
        change signal t (b.past b.actor) = q
        rwa [e]
      rw [st]
      cases q with
      | none => rfl
      | some r =>
        have eq : (view b s n).seat = p := e
        simp only [watch,eq]
        split <;> rfl
    have eq : go (if p then i else act t i) (if p then act t j else j) s n b =
        go (if p then i else watch p q i) (if p then watch p q j else j) s n b := by
      unfold go chosen
      by_cases e : b.actor = p
      · rw [e]
        split <;> simp_all only [↓reduceIte,he _ e]
      · cases ha : b.actor <;> cases p <;> simp_all
    rw [eq]
    apply ih _ (by omega)
    unfold go
    rw [stable _ _ _ lt,hs]

def result (i j : Plan) (s : Bool → Starts) (n : ℕ) (b : Board) (p : Bool) :=
  play (if p then i else act (turn n) i) (if p then act (turn n) j else j) 2 s (n+1) b

theorem evaluate (i j : Plan) (s : Bool → Starts) (n : ℕ) (hn : n < 400)
    (b : Board) (hc : Consistent b (turn n).val) (live : b.stock ≠ []) (p : Bool) :
    let u := view b s n
    let a := chosen i j s n b
    let m := if b.actor = p ∧ flag b (resolve b a) then select u else a
    let q := if flag b (resolve b m) then some b.actor else none
    result i j s n b p =
      play (if p then i else watch p q i) (if p then watch p q j else j)
        2 s n (step b 2 (turn n) m) := by
  let t := turn n
  let m := if b.actor = p ∧ flag b (resolve b (chosen i j s n b))
           then select (view b s n) else chosen i j s n b
  have read (x : Plan) : act t x (view b s n) =
      if flag b (resolve b (x (view b s n))) then select (view b s n) else x (view b s n) := by
    rw [act,if_pos (show (view b s n).ply = t from rfl),resolve_public _ _ _ hc]
    simp only [observes _ _ _ hc]
  have hm : chosen (if p then i else act t i) (if p then act t j else j) s n b = m := by
    cases p <;> cases ha : b.actor <;> simp [m,chosen,ha,read]
  have ht : t.val = 399-n := Nat.mod_eq_of_lt (by omega)
  unfold result
  rw [unfold_play,if_neg (by simp [live])]
  unfold go
  rw [hm]
  exact continue_eq t i j s n (step b 2 t m) (by omega) p _ (signal_step _ _ _ hc p)

theorem cross (i j : Plan) (s : Bool → Starts) (n : ℕ) (b : Board) :
    Cut.delta (act (turn n)) (act (turn n)) i j s (n+1) b =
      lead b.actor (result i j s n b b.actor) - lead b.actor (result i j s n b (!b.actor)) := by
  cases b.actor <;> simp [Cut.delta,result,lead,diff]; omega

theorem detail (i j : Plan) (s : Bool → Starts) (n : ℕ) (hn : n+1 < 400)
    (b : Board) (hc : Consistent b (turn (n+1)).val) (live : b.stock ≠ []) :
    let a := chosen i j s (n+1) b
    let z := select (view b s (n+1))
    Cut.delta (act (turn (n+1))) (act (turn (n+1))) i j s (n+1+1) b =
      if flag b (resolve b a) then
        duel b s 0 n z stop (if b.actor then i else j) -
        duel b s 0 n (resolve b a) (if b.actor then j else i) select
      else 0 := by
  let a := chosen i j s (n+1) b
  let z := select (view b s (n+1))
  dsimp only
  rw [cross,evaluate _ _ _ _ hn b hc live,evaluate _ _ _ _ hn b hc live]
  by_cases h : flag b (resolve b a)
  · have hz : Best b z := optimal b s _ hc live
    have hgood : flag b (resolve b z) := by
      rw [resolve_fixed b z hz.1]
      exact ⟨h.1,.inl hz.2.1⟩
    have ne : b.actor ≠ !b.actor := by cases b.actor <;> decide
    dsimp only [z,a] at hgood h
    simp only [h,ne,hgood,and_true,↓reduceIte,watch]
    have hr (u : Move) : step b 2 (turn (n+1)) (resolve b u) = step b 2 (turn (n+1)) u := by
      simp only [step,resolve_fixed _ _ (resolve_legal b u live)]
    simp only [duel,finalValue,zero_add,lead,show
      (⟨(399-(n+1))%400,Nat.mod_lt _ (by decide)⟩ : Ply) = turn (n+1) from rfl,hr]
    cases b.actor <;> rfl
  · dsimp only [a] at h
    simp only [h,and_false,↓reduceIte,watch,ite_self,sub_self]

theorem bound (i j : Plan) (s : Bool → Starts) (n : ℕ) (hn : n+1 < 400)
    (b : Board) (hc : Consistent b (turn (n+1)).val) (live : b.stock ≠ []) :
    let a := resolve b (chosen i j s (n+1) b)
    (if b.stock.length = 2 ∧ costly b a then 1 else 0) ≤
      Cut.delta (act (turn (n+1))) (act (turn (n+1))) i j s (n+1+1) b := by
  let a := resolve b (chosen i j s (n+1) b)
  let z := select (view b s (n+1))
  have hz : Best b z := optimal b s _ hc live
  have ha : legal b a = true := resolve_legal b _ live
  rw [detail _ _ _ _ hn b hc live]
  change (if b.stock.length = 2 ∧ costly b a then 1 else 0) ≤
    if flag b a then duel b s 0 n z stop (if b.actor then i else j) -
      duel b s 0 n a (if b.actor then j else i) select else 0
  by_cases h : b.stock.length = 2 ∧ costly b a
  · rw [if_pos h,if_pos (show flag b a from ⟨h.1,.inr h.2⟩)]
    obtain ⟨m,hm⟩ := best_exists (other b) live
    have hi := costly_upper b h.1 s 0 n hn hc a ha h.2 hz hm (if b.actor then j else i)
    have lo := two_lower b h.1 s 0 n z hz.2.1 hm (if b.actor then i else j)
    omega
  rw [if_neg h]
  split
  · rename_i hb
    obtain ⟨hs,hd⟩ := hb
    obtain ⟨m,hm⟩ := best_exists (other b) live
    have stock : a.source = none := hd.resolve_right (fun e => h ⟨hs,e⟩)
    rw [two_upper b hs s 0 n hn hc a stock hm]
    have lo := two_lower b hs s 0 n z hz.2.1 hm (if b.actor then i else j)
    have hi := hz.2.2 a
    omega
  · exact le_rfl

theorem local_rule (n : ℕ) (hn : n+1 < 400) :
    Cut.Local (n+1+1) (act (turn (n+1))) (act (turn (n+1))) := by
  intro i j s b hc live
  have ht : (turn (n+1)).val = 399-(n+1) := Nat.mod_eq_of_lt (by omega)
  rw [show 400-(n+1+1) = (turn (n+1)).val by omega] at hc
  refine le_trans ?_ (bound i j s n hn b hc live)
  dsimp only
  split <;> decide

theorem no_costly {x y : Strategy} (h : IsNash x y) {i j : Plan} (hi : 0 < x.val i)
    (hj : 0 < y.val j) {ω : Chance} {b : Board} {n : ℕ}
    (hv : Visit i j ω (n+1+1) b) (hs : b.stock.length = 2) :
    ¬ costly b (resolve b (chosen i j (setup i j ω) (n+1) b)) := by
  intro bad
  obtain ⟨hn,hc⟩ := visit_inv hv
  have ht : (turn (n+1)).val = 399-(n+1) := Nat.mod_eq_of_lt (by omega)
  rw [show 400-(n+1+1) = (turn (n+1)).val by omega] at hc
  have live : b.stock ≠ [] := by intro e; simp [e] at hs
  have le := bound i j (setup i j ω) n hn b hc live
  dsimp only at le
  rw [if_pos ⟨hs,bad⟩,Cut.equal (local_rule n hn) h hi hj hv] at le
  contradiction

private theorem open_card (b : Board) (m : Move) (t : Ply)
    (ho : opened b b.actor < opened (step b 2 t m) b.actor) :
    (resolve b m).place = true ∧ b.cols b.actor (color (b.hand b.actor (resolve b m).slot)) = [] := by
  have hp : (resolve b m).place = true := by
    by_contra hn
    simp only [opened,step,hn,↓reduceIte,lt_self_iff_false] at ho
  refine ⟨hp,?_⟩
  by_contra hn
  apply ho.ne
  unfold opened
  apply Finset.sum_congr rfl
  intro k _
  simp only [step,hp,↓reduceIte,Function.update_self]
  by_cases he : k = color (b.hand b.actor (resolve b m).slot)
  · subst k; simp [hn]
  · rw [Function.update_of_ne he]

/-- If the penultimate draw is available, equilibrium play can open
only by taking a public card playable on a *different, existing* column.
Its marginal score there must cover the entire startup loss. -/
theorem finances {x y : Strategy} (h : IsNash x y) {i j : Plan} (hi : 0 < x.val i)
    (hj : 0 < y.val j) {ω : Chance} {b : Board} {n : ℕ}
    (hv : Visit i j ω (n+1+1) b) (hs : b.stock.length = 2)
    (ho : opened b b.actor < opened (go i j (setup i j ω) (n+1) b) b.actor) :
    let a := resolve b (chosen i j (setup i j ω) (n+1) b)
    let c := b.hand b.actor a.slot
    let d := (drawFrom b a).headD 0
    let e := b.cols b.actor
    a.source.isSome = true ∧ color d ≠ color c ∧ e (color d) ≠ [] ∧
      playable (e (color d)) d = true ∧ -score [c] ≤ increment e d ∧ 10 ≤ increment e d := by
  let a := resolve b (chosen i j (setup i j ω) (n+1) b)
  let c := b.hand b.actor a.slot
  let d := (drawFrom b a).headD 0
  let e := b.cols b.actor
  obtain ⟨hp,hc⟩ := open_card b _ _ ho
  have src : a.source.isSome = true := by
    cases ha : a.source with
    | some k => rfl
    | none =>
      exact (ho.ne' (Close.no_open (Close.best_two h hi hj hv ⟨hs,ha⟩))).elim
  have ok : ¬ (playable (e (color d)) d = true → score [c] + increment e d < 0) :=
    fun bad => no_costly h hi hj hv hs ⟨hp,src,hc,bad⟩
  push Not at ok
  have cost : score [c] ≤ -10 := by
    have hr : rank c ≤ 10 := by unfold rank; split <;> omega
    by_cases h0 : rank c = 0
    · simp [score,h0]
    · simp [score,h0]; omega
  have val : 10 ≤ increment e d := by omega
  have used : e (color d) ≠ [] := by
    intro empty
    rw [increment,empty,show score [] = 0 from rfl] at val
    have := single_nonpos d
    omega
  exact ⟨src,fun eq => used (eq.symm ▸ (show e (color c) = [] from hc)),used,ok.1,
    show -score [c] ≤ increment e d by omega,val⟩

theorem no_first {x y : Strategy} (h : IsNash x y) {i j : Plan} (hi : 0 < x.val i)
    (hj : 0 < y.val j) {ω : Chance} {b : Board} {n : ℕ}
    (hv : Visit i j ω (n+1+1) b) (hs : b.stock.length = 2) (empty : opened b b.actor = 0) :
    opened (go i j (setup i j ω) (n+1) b) b.actor = 0 := by
  by_contra! h1
  have ho : opened b b.actor < opened (go i j (setup i j ω) (n+1) b) b.actor := by omega
  have req := finances h hi hj hv hs ho
  exact req.2.2.1 (opened_zero b.actor b empty _)

end LostCities.Finish.Filter
