import LostCities.FirstMove

/-! Stock size alone gives no safe interval from 1 through 43. These
witnesses deliberately use the 400-ply rule of this formal game. -/
noncomputable section
namespace LostCities.First.Clock
open Absolute Finish LastTurn

def pack : Deal := Equiv.swap 16 24
def seed : Chance := fun _ => (pack,false)
def slot (p : Bool) : Fin 8 := if p then 7 else 0
def hue (t : ℕ) : Color := ⟨t%3,by omega⟩
def pickup (p : Bool) (t : ℕ) : Move := ⟨slot p,false,some (hue (t+2))⟩
def plan (k : ℕ) : Plan := fun i =>
  if i.round = 2 ∧ 0 < i.ply.val ∧ i.ply.val < k then pickup i.seat i.ply.val else dump 0

theorem tied (k : ℕ) : (pre (plan k) (plan k) seed).margin = 0 := by
  have cols (r : Round) (hr : r ≠ 2) (s : Bool → Starts) (n : ℕ) (b : Board) :
      (play (plan k) (plan k) r s n b).cols = b.cols := by
    induction n generalizing b with
    | zero => rfl
    | succ n ih =>
      rw [play]
      split
      · rfl
      dsimp only
      rw [ih]
      simp only [ite_self,plan,hr,false_and,↓reduceIte,discard_cols]
  have eq (r : Round) (hr : r ≠ 2) (s : MatchState) :
      (nextRound (plan k) (plan k) seed s r).margin = s.margin := by
    simp [nextRound,points,cols r hr,deal,score]
  unfold pre
  rw [eq 1 (by decide),eq 0 (by decide)]
  rfl

structure Cycle (t : ℕ) (b : Board) : Prop where
  own : color (b.hand b.actor (slot b.actor)) = hue t
  rival : color (b.hand (!b.actor) (slot (!b.actor))) = hue (t+1)
  pile : ∃ d l, b.pile (hue (t+2)) = d::l ∧ color d = hue (t+2)

theorem tick (t : ℕ) (b : Board) (h : Cycle t b) (u : Ply) :
    let d := step b 2 u (pickup b.actor t)
    d.stock = b.stock ∧ d.cols = b.cols ∧ Cycle (t+1) d := by
  obtain ⟨c,l,top,eq⟩ := h.pile
  have ne : hue (t+2) ≠ hue t := by
    intro e
    have := congrArg Fin.val e
    simp only [hue] at this
    omega
  have same : hue (t+1+2) = hue t := Fin.ext (by simp only [hue];omega)
  have ok : legal b (pickup b.actor t) = true := by
    simp [legal,pickup,h.own,top,ne]
  dsimp only
  refine ⟨?_,?_,?_,?_,?_⟩
  · simp only [step,resolve_fixed _ _ ok]; simp [pickup]
  · simp only [step,resolve_fixed _ _ ok]; simp [pickup]
  · simpa only [step,Function.update_of_ne (show (!b.actor) ≠ b.actor by cases b.actor <;> decide)]
      using h.rival
  · simp only [step,resolve_fixed _ _ ok]; simp [pickup,drawFrom,top,eq]
  · refine ⟨b.hand b.actor (slot b.actor),b.pile (hue t),?_,by rw [same,h.own]⟩
    simp only [step,resolve_fixed _ _ ok]; simp [pickup,same,h.own,Ne.symm ne]
    rw [same,Function.update_self]

theorem start_cards (p : Bool) : initialHand pack p (slot p) = (if p then 15 else 0) := by
  let f := fun i : Fin 8 => pack ⟨i.val + (if p then 8 else 0),by split <;> omega⟩
  have sorted : (List.ofFn f).mergeSort = List.ofFn f := by
    apply List.mergeSort_eq_self
    apply List.pairwise_ofFn.mpr
    cases p <;> decide
  change ((List.ofFn f).mergeSort)[(slot p).val]'_ = _
  simp only [sorted,List.getElem_ofFn]
  cases p <;> rfl

def base (k : ℕ) := Absolute.start (plan k) (plan k) seed 2

theorem init (k : ℕ) :
    let b := step (base k) 2 0 (dump 0)
    b.stock.length = 43 ∧ (∀ p j, b.cols p j = []) ∧ Cycle 1 b := by
  let past := (pre (plan k) (plan k) seed).past
  have e : base k = deal pack false past := by
    change beginFinal seed (pre (plan k) (plan k) seed) = _
    rw [beginFinal,tied,if_pos rfl];rfl
  dsimp only
  rw [e]
  generalize past = history
  have hh : initialHand pack false 0 = 0 := start_cards false
  have hh' : initialHand pack true 7 = 15 := start_cards true
  have draw : ((List.ofFn pack).drop 16).headD 0 = 24 := by decide +kernel
  have ok : legal (deal pack false history) (dump 0) = true := by simp [legal,dump,deal,Card]
  refine ⟨?_,?_,?_,?_,⟨0,[],?_,rfl⟩⟩
  · simp only [step,resolve_fixed _ _ ok]; simp [dump,drawFrom,deal,Card]
  · rw [discard_cols]; intros;rfl
  · simp only [step,deal,slot,Bool.not_false,ite_true,Function.update_of_ne
      (show true ≠ false by decide),hh']; rfl
  · simp only [step,resolve_fixed _ _ ok]; simp only [dump,drawFrom,deal,Bool.not_false,Bool.not_true,
      slot,Bool.false_eq_true,↓reduceIte,Function.update_self,draw]; rfl
  · simp only [step,resolve_fixed _ _ ok]; simp only [dump,deal,Bool.false_eq_true,↓reduceIte,hh]
    rw [hh]
    rfl

theorem path (k : ℕ) (lo : 357 ≤ k) (hi : k ≤ 399) (t : ℕ) (ht : t ≤ 398) :
    ∃ b, Absolute.Prefix (plan k) (plan k) seed 2 (399-t) b ∧
      b.stock.length = 43 - (t+1-k) ∧ (∀ p j, b.cols p j = []) ∧
      (t+1 < k → Cycle (t+1) b) := by
  induction t with
  | zero =>
    have v : Absolute.Prefix (plan k) (plan k) seed 2 400 (base k) := .first
    have live : (base k).stock ≠ [] := by
      apply List.length_pos_iff.mp
      simp [base,Absolute.start,deal,Card]
    have m := Absolute.Prefix.more v live
    have eq : ∀ s, (if (base k).actor then plan k else plan k) (see 2 s 399 (base k)) = dump 0 := by
      intro s
      simp [plan,see,turn]
    rw [eq] at m
    exact ⟨_,m,(init k).1.trans (by omega),(init k).2.1,fun _ => (init k).2.2⟩
  | succ t ih =>
    obtain ⟨b,hv,len,cols,cy⟩ := ih (by omega)
    rw [show 399-t = 399-(t+1)+1 by omega] at hv
    have live : b.stock ≠ [] := by rw [← List.length_pos_iff,len]; omega
    have m := Absolute.Prefix.more hv live
    have tm : (turn (399-(t+1))).val = t+1 := by simp only [turn];omega
    simp only [ite_self,plan,see,tm,true_and,Nat.zero_lt_succ] at m
    by_cases lt : t+1 < k
    · rw [if_pos lt] at m
      obtain ⟨e,f,g⟩ := tick _ _ (cy lt) (turn (399-(t+1)))
      refine ⟨_,m,?_,?_,fun _ => g⟩
      · rw [e,len];omega
      rw [f];exact cols
    · rw [if_neg lt] at m
      refine ⟨_,m,?_,?_,by intro;omega⟩
      · rw [Rush.step_stock _ _ _ _ rfl,len];omega
      rw [discard_cols]; exact cols

theorem witness (D : ℕ) (lo : 1 ≤ D) (hi : D ≤ 43) :
    ∃ (i : Info) (w : World i), i.round = 2 ∧ i.ply.val = 399 ∧ w.b.stock.length = D ∧
      ∀ j : Fin 8, Bad i ⟨j,true,none⟩ (-score [i.hand j]) := by
  let k := 356+D
  obtain ⟨b,hv,len,cols,_⟩ := path k (by unfold k;omega) (by unfold k;omega) 398 (by decide)
  have size : b.stock.length = D := by unfold k at len;omega
  have live : b.stock ≠ [] := by rw [← List.length_pos_iff,size];omega
  let i := see 2 (originals (plan k) (plan k) seed 2) 0 b
  let w : World i := ⟨plan k,plan k,seed,b,0,hv,live,rfl⟩
  have pub := known (i := i) rfl w
  have empty (p j) : (proxy i).cols p j = [] := by rw [pub.cols]; exact cols p j
  refine ⟨i,w,rfl,rfl,size,fun j => ?_⟩
  apply Absolute.opening rfl ⟨w⟩ _ (.inl rfl) rfl (empty _ _)
  rw [pub.ok]
  change legal b _ = true
  simp [legal,live,cols,playable]

theorem stock_cap {x y : Plan} {ω : Chance} {r : Round} {n : ℕ} {b : Board}
    (v : Absolute.Prefix x y ω r n b) :
    b.stock.length ≤ 43 ∨ (n = 400 ∧ b.stock.length = 44) := by
  induction v with
  | first => right; simp [Absolute.start,deal,Card]
  | @more m q prev live ih =>
    left
    rcases ih with cap|⟨first,size⟩
    · exact (Rush.step_le _ _ _ _).trans cap
    have start := (start_only prev).2 first
    have dry (j : Color) : q.pile j = [] := by rw [start]; rfl
    have forced (a : Move) : (resolve q a).source = none := by
      have ok := resolve_legal q a live
      cases e : (resolve q a).source with
      | none => rfl
      | some j => simp [legal,e,dry] at ok
    simp only [step,forced,Option.isSome_none,Bool.false_eq_true,↓reduceIte,
      drawFrom,List.length_tail,size]
    decide

/-- Exact projection onto stock size after the first ply of a round.
This is existential over reachable histories, not universal at fixed D. -/
theorem stock_range (D : ℕ) :
    (∃ (i : Info) (w : World i), i.ply.val ≠ 0 ∧ w.b.stock.length = D ∧
      ∃ a : Move, ∃ δ : ℤ, Bad i a δ) ↔ 1 ≤ D ∧ D ≤ 43 := by
  constructor
  · rintro ⟨i,w,ht,he,_⟩
    have pos := List.length_pos_iff.mpr w.live
    rcases stock_cap w.path with le|⟨eq,_⟩
    · omega
    have time : i.ply.val = (turn w.n).val :=
      congrArg (fun u : Info => u.ply.val) w.obs.symm
    rw [show w.n = 399 by omega] at time
    exact (ht time).elim
  · rintro ⟨lo,hi⟩
    obtain ⟨i,w,_,t,h,all⟩ := witness D lo hi
    exact ⟨i,w,by omega,h,_,_,all 0⟩

end LostCities.First.Clock
