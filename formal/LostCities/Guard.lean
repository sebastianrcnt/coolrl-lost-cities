import LostCities.Filter

/-! A single observation-based transformation combining all public
D=2 signals. The policy continues with best stock moves once triggered.
A crossed score difference bounds the cost of the first trigger. -/
noncomputable section
open scoped Classical
namespace LostCities.Finish.Guard
open LastTurn Counts Budget Filter

def seen (h : History) (u : ℕ) : Prop :=
  ∃ t : Ply, t.val < u ∧ signal t h ≠ none

def Fresh (b : Board) (u : ℕ) : Prop := ∀ q, ¬ seen (b.past q) u

def policy (x : Plan) : Plan := fun i =>
  if i.round = 2 ∧ (i.ply = 399 ∨ seen i.past i.ply.val ∨
    flag (proxy i) (resolve (proxy i) (x i))) then select i else x i

def played (x y : Plan) (s : Bool → Starts) (n : ℕ) (b : Board) (p : Bool) :=
  play (if p then x else policy x) (if p then policy y else y) 2 s n b

private theorem seen_more (b : Board) (q : Bool) (t : Ply) (a : Move)
    (hs : seen (b.past q) t.val) : seen ((step b 2 t a).past q) (t.val+1) := by
  obtain ⟨u,hu,h⟩ := hs
  exact ⟨u,by omega,by rw [stable b u t hu]; exact h⟩

private theorem triggered (b : Board) (t : Ply) (a : Move)
    (hc : Consistent b t.val) (h : flag b (resolve b a)) (q : Bool) :
    seen ((step b 2 t a).past q) (t.val+1) :=
  ⟨t,by omega,by rw [signal_step b t a hc,if_pos h]; simp⟩

private theorem fresh_more (b : Board) (t : Ply) (a : Move)
    (hc : Consistent b t.val) (h : ¬flag b (resolve b a)) (hf : Fresh b t.val) :
    Fresh (step b 2 t a) (t.val+1) := by
  rintro q ⟨u,hu,hne⟩
  rcases (Nat.le_of_lt_succ hu).eq_or_lt with e|e
  · have : u = t := Fin.ext e
    subst u
    exact hne ((signal_step b t a hc q).trans (if_neg h))
  · rw [stable b u t e] at hne
    exact hf q ⟨u,e,hne⟩

private theorem after_signal (x y : Plan) (s : Bool → Starts) (n : ℕ)
    (hn : n ≤ 400) (b : Board) (p : Bool) (hs : seen (b.past p) (400-n)) :
    played x y s n b p = play (if p then x else select) (if p then select else y) 2 s n b := by
  induction n generalizing b with
  | zero => rfl
  | succ n ih =>
    have ht : (turn n).val = 400-(n+1) := by simp only [turn]; omega
    rw [← ht] at hs
    have hp (z : Plan) (ha : b.actor = p) : policy z (view b s n) = select (view b s n) := by
      rw [policy,if_pos ⟨rfl,.inr (.inl (show seen (b.past b.actor) (turn n).val by rwa [ha]))⟩]
    unfold played
    rw [unfold_play,unfold_play]
    split
    · rfl
    have e : go (if p then x else policy x) (if p then policy y else y) s n b =
        go (if p then x else select) (if p then select else y) s n b := by
      cases p <;> cases ha : b.actor <;> simp [go,chosen,ha] <;> rw [hp _ ha]
    rw [e]
    apply ih (by omega)
    rw [show 400-n = (turn n).val+1 by omega]
    exact seen_more b p _ _ hs

private theorem advance (x y : Plan) (s : Bool → Starts) (n : ℕ) (hn : n < 400)
    (b : Board) (hc : Consistent b (turn n).val) (live : b.stock ≠ []) (hf : Fresh b (turn n).val)
    (p : Bool) :
    let a := chosen x y s n b
    let m := if b.actor = p ∧ (n = 0 ∨ flag b (resolve b a)) then select (view b s n) else a
    played x y s (n+1) b p = played x y s n (step b 2 (turn n) m) p := by
  have iff : turn n = 399 ↔ n = 0 := by
    rw [Fin.ext_iff]; change (399-n)%400 = 399 ↔ _; omega
  have read (z : Plan) : policy z (view b s n) =
      if n = 0 ∨ flag b (resolve b (z (view b s n)))
      then select (view b s n) else z (view b s n) := by
    rw [policy,resolve_public _ _ _ hc]
    have ne : ¬ seen (view b s n).past (turn n).val := hf _
    simp only [ne,observes _ _ _ hc,false_or,show (view b s n).round = 2 from rfl,
      show (view b s n).ply = turn n from rfl,iff,true_and]
  unfold played
  rw [unfold_play,if_neg (by simp [live])]
  dsimp only
  unfold go
  cases p <;> cases ha : b.actor <;> simp [chosen,ha,read]

theorem select_lower (b : Board) (hs : b.stock.length = 2)
    (s : Bool → Starts) (n : ℕ) (hn : n+1 < 400)
    (hc : Consistent b (turn (n+1)).val) (a : Move) (ha : a.source = none)
    {m : Move} (best : Best (other b) m) (y : Plan) :
    now b 0 a - gain (other b) m ≤ duel b s 0 n a select y := by
  let d := step b 2 (turn (n+1)) a
  let i := if b.actor then y else select
  let j := if b.actor then select else y
  let v := play i j 2 s (n+1) d
  have sel : (if b.actor then j else i) = select := by unfold i j; cases b.actor <;> rfl
  have ht : 400-(n+1) = (turn (n+1)).val + 1 := by simp only [turn]; omega
  have hm : points d b.actor ≤ points v b.actor :=
    select_monotone i j s b.actor sel _ _ hn.le (by rw [ht]; exact next b _ a hc)
  have upper : points v (!b.actor) ≤ points b (!b.actor) + gain (other b) m :=
    one_more i j s _ b hs sel _ a ha best
  have eq : points d (!b.actor) = points b (!b.actor) := by
    unfold points
    rw [show d.cols (!b.actor) = b.cols (!b.actor) from unchanged_other b _ _]
  change points d b.actor - points d (!b.actor) - gain (other b) m ≤
    0 + points v b.actor - points v (!b.actor)
  omega

theorem cross (i j : Plan) (s : Bool → Starts) (n : ℕ) (b : Board) :
    Cut.delta policy policy i j s (n+1) b =
      lead b.actor (played i j s (n+1) b b.actor) -
      lead b.actor (played i j s (n+1) b (!b.actor)) := by
  cases b.actor <;> simp [Cut.delta,played,lead,diff]; omega

def fee (b : Board) (z a : Move) : ℤ :=
  if a.source = none then now b 0 z - now b 0 a else 1

theorem at_signal (x y : Plan) (s : Bool → Starts) (n : ℕ) (hn : n+1 < 400)
    (b : Board) (hc : Consistent b (turn (n+1)).val) (hf : Fresh b (turn (n+1)).val)
    (h : flag b (resolve b (chosen x y s (n+1) b))) :
    fee b (select (view b s (n+1))) (resolve b (chosen x y s (n+1) b)) ≤
      Cut.delta policy policy x y s (n+1+1) b := by
  let t := turn (n+1)
  let a := chosen x y s (n+1) b
  let z := select (view b s (n+1))
  have hs : b.stock.length = 2 := h.1
  have live : b.stock ≠ [] := by intro e; simp [e] at hs
  have hz : Best b z := optimal b s _ hc live
  have hz' : flag b (resolve b z) := by rw [resolve_fixed b z hz.1]; exact ⟨hs,.inl hz.2.1⟩
  let i := if b.actor then y else x
  let j := if b.actor then x else y
  have clock : 400-(n+1) = t.val+1 := by simp only [t,turn]; omega
  have eq (u) (hu : flag b (resolve b u)) (p : Bool) :
      played x y s (n+1) (step b 2 t u) p =
      play (if p then x else select) (if p then select else y) 2 s (n+1) (step b 2 t u) :=
    after_signal _ _ _ _ hn.le _ p (by rw [clock]; exact triggered b t u hc hu p)
  have e : Cut.delta policy policy x y s (n+1+1) b =
      duel b s 0 n z select j - duel b s 0 n (resolve b a) i select := by
    rw [cross,advance x y s _ hn b hc live hf,advance x y s _ hn b hc live hf]
    rw [if_pos ⟨rfl,.inr h⟩,if_neg (fun hh => (show b.actor ≠ !b.actor by cases b.actor <;> decide) hh.1)]
    rw [eq z hz' b.actor,eq a h (!b.actor)]
    have he : step b 2 t (resolve b a) = step b 2 t a := by
      simp only [step,resolve_fixed b _ (resolve_legal b a live)]
    simp only [duel,finalValue,zero_add,lead,show
      (⟨(399-(n+1))%400,Nat.mod_lt _ (by decide)⟩ : Ply) = t from rfl,he,i,j]
    cases b.actor <;> rfl
  rw [e]
  obtain ⟨m,hm⟩ := best_exists (other b) live
  have lo := select_lower b hs s n hn hc z hz.2.1 hm j
  change fee b z (resolve b a) ≤ _
  rw [fee]
  split
  · rename_i hd
    rw [two_upper b hs s 0 n hn hc _ hd hm]
    omega
  · rename_i hp
    have hi := costly_upper b hs s 0 n hn hc _ (resolve_legal b a live)
      (h.2.resolve_left hp) hz hm i
    omega

theorem safe (x y : Plan) (s : Bool → Starts) (n : ℕ) (b : Board) (hn : n ≤ 400)
    (hc : Consistent b (400-n)) (hf : Fresh b (400-n)) :
    0 ≤ Cut.delta policy policy x y s n b := by
  induction n generalizing b with
  | zero => exact le_of_eq (sub_self (diff b)).symm
  | succ n ih =>
    by_cases live : b.stock = []
    · simp only [Cut.delta,empty_play _ live,sub_self,le_refl]
    have ht : (turn n).val = 400-(n+1) := by simp only [turn]; omega
    rw [← ht] at hc hf
    let a := chosen x y s n b
    let z := select (view b s n)
    have best : Best b z := optimal b s n hc live
    have lim : now b 0 (resolve b a) ≤ now b 0 z := best.2.2 _
    by_cases zero : n = 0
    · subst n
      rw [cross,advance _ _ _ _ hn _ hc live hf,advance _ _ _ _ hn _ hc live hf]
      rw [if_pos ⟨rfl,.inl rfl⟩,if_neg (fun hh => (show b.actor ≠ !b.actor by cases b.actor <;> decide) hh.1)]
      exact sub_nonneg.mpr (best.2.2 a)
    by_cases bad : flag b (resolve b a)
    · cases n with
      | zero => contradiction
      | succ m =>
        refine le_trans ?_ (at_signal x y s m hn b hc hf bad)
        change 0 ≤ fee b z (resolve b a)
        rw [fee]; split
        · exact sub_nonneg.mpr lim
        · decide
    have idle (p : Bool) : played x y s (n+1) b p =
        played x y s n (go x y s n b) p := by
      rw [advance x y s n hn b hc live hf,if_neg (fun h => bad (h.2.resolve_left zero))]
      rfl
    have e : Cut.delta policy policy x y s (n+1) b =
        Cut.delta policy policy x y s n (go x y s n b) := by
      change diff (played x y s (n+1) b false) - diff (played x y s (n+1) b true) = _
      rw [idle,idle]; rfl
    rw [e]
    apply ih _ (by omega)
    · rw [show 400-n = (turn n).val+1 by omega]; exact next b _ a hc
    · rw [show 400-n = (turn n).val+1 by omega]; exact fresh_more b _ a hc bad hf

theorem crossed (x y : Plan) (ω : Chance) : margin x (policy y) ω ≤ margin (policy x) y ω := by
  have d : Cut.Local 400 policy policy := by
    intro i j s b hc _
    apply safe i j s 400 b le_rfl hc
    rintro p ⟨t,ht,_⟩; omega
  have eq (u : Plan) : Cut.splice 400 policy u = policy u := by
    funext i
    by_cases hr : i.round = 2
    · simp [Cut.splice,hr]
    · simp [Cut.splice,hr,policy]
  simpa only [eq] using Cut.path 400 le_rfl d x y ω

def cert : Comparison := ⟨policy,policy,crossed⟩

theorem preserves {x y : Strategy} (h : IsNash x y) : IsNash (cert.F x) (cert.G y) :=
  cert.nash h

theorem approximate (x y : Strategy) (ε : ℝ) (h : ∀ a b, value a y - value x b ≤ ε)
    (a b : Strategy) : value a (cert.G y) - value (cert.F x) b ≤ ε :=
  (cert.contracts x y a b).trans (h _ _)

end LostCities.Finish.Guard
