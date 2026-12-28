import LostCities.TwoStock

/-! Pointwise dominance after publicly distinct actions. The opponent
can condition every future response on one remembered event. This works
on the actual observations, including when no future decision is made. -/
noncomputable section
open scoped Classical
namespace LostCities.Finish.Signal
open Counts LastTurn

/-- Number of plies left *after* the given move. -/
def payoff (b : Board) (s : Bool → Starts) (c : ℤ) (n : ℕ) (a : Move) (x y : Plan) :=
  finalValue (if b.actor then y else x) (if b.actor then x else y) s c n b a

/-- Exactly the entry observed by the other seat. -/
def event (b : Board) (a : Move) : Event :=
  let m := resolve b a
  visible (!b.actor) b.actor (b.hand b.actor m.slot) m ((drawFrom b m).headD 0)

def branch (t : Ply) (e : Event) (y v : Plan) : Plan := fun i =>
  if i.past 2 t = some e then y i else v i

private theorem remember (t : Ply) (p : Bool) (e : Event) (u v : Plan)
    (he : ∀ i : Info, i.seat = p → i.past 2 t = some e → u i = v i)
    (x : Plan) (s : Bool → Starts) (n : ℕ) (d : Board)
    (hn : t.val + n < 400) (h : d.past p 2 t = some e) :
    play (if p then x else u) (if p then u else x) 2 s n d =
      play (if p then x else v) (if p then v else x) 2 s n d := by
  induction n generalizing d with
  | zero => rfl
  | succ n ih =>
    rw [unfold_play,unfold_play]
    split
    · rfl
    let i := view d s n
    have eq : chosen (if p then x else u) (if p then u else x) s n d =
        chosen (if p then x else v) (if p then v else x) s n d := by
      by_cases hp : d.actor = p
      · have hi : i.past 2 t = some e := by simp only [i,view,hp,h]
        unfold chosen
        rw [hp]
        cases p <;> exact he _ hp hi
      · unfold chosen
        cases ha : d.actor <;> cases p <;> first | rfl | simp_all
    unfold go
    rw [eq]
    apply ih _ (by omega)
    have ht : t ≠ turn n := by
      intro ht
      rw [ht] at hn
      simp only [turn] at hn
      omega
    simp only [step,Function.update_self,Function.update_of_ne ht,h]

variable (b : Board) (s : Bool → Starts) (c : ℤ) (n : ℕ) (a z : Move)

theorem agree (hn : n < 400) (x u v : Plan)
    (he : ∀ i : Info, i.past 2 (turn n) = some (event b a) → u i = v i) :
    payoff b s c n a x u = payoff b s c n a x v := by
  let d := step b 2 (turn n) a
  have h : d.past (!b.actor) 2 (turn n) = some (event b a) := by
    simp only [d,event,step,Function.update_self]
  have eq := remember (turn n) (!b.actor) _ u v (fun i _ => he i) x s n d
    (by simp only [turn]; omega) h
  have eq' : play (if b.actor then u else x) (if b.actor then x else u) 2 s n d =
      play (if b.actor then v else x) (if b.actor then x else v) 2 s n d := by
    cases ha : b.actor <;> simp only [ha,Bool.not_true,Bool.not_false] at eq ⊢ <;> exact eq
  change c + points (play _ _ _ _ _ d) _ - points (play _ _ _ _ _ d) _ =
    c + points (play _ _ _ _ _ d) _ - points (play _ _ _ _ _ d) _
  rw [eq']

theorem split_reply (hn : n < 400) (hz : event b a ≠ event b z) (u v : Plan) :
    let y := branch (turn n) (event b a) u v
    (∀ x, payoff b s c n a x y = payoff b s c n a x u) ∧
    (∀ w, payoff b s c n z w y = payoff b s c n z w v) := by
  constructor
  · intro x
    apply agree b s c n a hn
    intro i hi
    simp [branch,hi]
  · intro w
    apply agree b s c n z hn
    intro i hi
    simp [branch,hi,Ne.symm hz]

/-- The same opponent in both branches is equivalent to independent
opponents whenever the two visible events differ. -/
theorem separated (hn : n < 400) (hz : event b a ≠ event b z)
    (x w : Plan) (δ : ℤ) :
    (∀ y, payoff b s c n a x y + δ ≤ payoff b s c n z w y) ↔
      ∀ u v, payoff b s c n a x u + δ ≤ payoff b s c n z w v := by
  refine ⟨fun h u v => ?_,fun h y => h y y⟩
  obtain ⟨ha,hz⟩ := split_reply b s c n a z hn hz u v
  rw [← ha x,← hz w]
  exact h _


theorem distinct (ha : legal b a = true) (hz : legal b z = true)
    (h : a.place ≠ z.place ∨ a.source ≠ z.source ∨
      b.hand b.actor a.slot ≠ b.hand b.actor z.slot) :
    event b a ≠ event b z := by
  intro he
  simp only [event,resolve_fixed b _ ha,resolve_fixed b _ hz,visible,Event.mk.injEq] at he
  exact h.elim (fun e => e he.2.2.1)
    (fun g => g.elim (fun e => e he.2.2.2.1) (fun e => e he.2.1))

/-- Cooperative ceiling after choosing a fixed action. -/
def ceiling (b : Board) (s : Bool → Starts) (c : ℤ) (n : ℕ) (a : Move) :=
  Finset.univ.sup' Finset.univ_nonempty (fun q : Plan × Plan => payoff b s c n a q.1 q.2)

/-- Best pure security level after choosing a fixed action. -/
def security (b : Board) (s : Bool → Starts) (c : ℤ) (n : ℕ) (z : Move) :=
  Finset.univ.sup' Finset.univ_nonempty (fun w : Plan =>
    Finset.univ.inf' Finset.univ_nonempty (payoff b s c n z w))

theorem ceiling_attained :
    ∃ x u, payoff b s c n a x u = ceiling b s c n a := by
  obtain ⟨⟨x,u⟩,_,h⟩ := Finset.exists_mem_eq_sup' Finset.univ_nonempty
    (fun q : Plan × Plan => payoff b s c n a q.1 q.2)
  exact ⟨x,u,h.symm⟩

theorem secure_iff (v : ℤ) :
    v ≤ security b s c n z ↔ ∃ w, ∀ y, v ≤ payoff b s c n z w y := by
  simp [security,Finset.le_sup'_iff,Finset.le_inf'_iff]

/-- Exact pure-action criterion. If we may redesign the continuation for
each old plan, one fixed continuation already works for all of them. -/
theorem criterion (hn : n < 400) (hz : event b a ≠ event b z) (δ : ℤ) :
    (∀ x, ∃ w, ∀ y, payoff b s c n a x y + δ ≤ payoff b s c n z w y) ↔
      ceiling b s c n a + δ ≤ security b s c n z := by
  rw [secure_iff]
  constructor
  · intro h
    obtain ⟨x,u,hu⟩ := ceiling_attained b s c n a
    obtain ⟨w,hw⟩ := h x
    rw [← hu]
    exact ⟨w,(separated b s c n a z hn hz x w δ).mp hw u⟩
  · rintro ⟨w,hw⟩ x
    refine ⟨w,fun y => le_trans (add_le_add_left ?_ δ) (hw y)⟩
    exact Finset.le_sup' (f := fun q : Plan × Plan => payoff b s c n a q.1 q.2)
      (Finset.mem_univ (x,y))

theorem uniform (hn : n < 400) (hz : event b a ≠ event b z) (δ : ℤ) :
    (∀ x, ∃ w, ∀ y, payoff b s c n a x y + δ ≤ payoff b s c n z w y) ↔
      ∃ w, ∀ x y, payoff b s c n a x y + δ ≤ payoff b s c n z w y := by
  refine ⟨fun h => ?_,fun ⟨w,hw⟩ x => ⟨w,hw x⟩⟩
  obtain ⟨w,hw⟩ := (secure_iff b s c n z _).mp ((criterion b s c n a z hn hz δ).mp h)
  refine ⟨w,fun x y => le_trans (add_le_add_left ?_ δ) (hw y)⟩
  exact Finset.le_sup' (f := fun q : Plan × Plan => payoff b s c n a q.1 q.2)
    (Finset.mem_univ (x,y))

end LostCities.Finish.Signal
