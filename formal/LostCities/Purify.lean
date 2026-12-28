import LostCities.TwoStock
import LostCities.Visit

/-! A two-ply security-preserving transformation. Its comparison changes
who receives the transformation, not the fixed opponent's choice. -/
noncomputable section
open scoped Classical
namespace LostCities.Finish.Close
open LastTurn Counts

def Takes (b : Board) (a : Move) : Prop :=
  b.stock.length = 2 ∧ (resolve b a).source = none

def replace (b : Board) (z a : Move) :=
  if now b 0 a < now b 0 z then z else a

def rule (b : Board) (z a : Move) :=
  if b.stock.length = 1 then z else if Takes b a then replace b z a else a

def close (x : Plan) : Plan := fun u =>
  if u.round = 2 then rule (proxy u) (select u) (x u) else x u

def left (p : Bool) (x : Plan) := if p then x else close x
def right (p : Bool) (y : Plan) := if p then close y else y

def outcome (x y : Plan) (s : Bool → Starts) (n : ℕ) (b : Board) (p : Bool) :=
  play (left p x) (right p y) 2 s n b

def contrast (x y : Plan) (s : Bool → Starts) (n : ℕ) (b : Board) :=
  diff (outcome x y s n b false) - diff (outcome x y s n b true)

theorem switch (x y : Plan) (s : Bool → Starts) (n : ℕ) (b : Board) :
    contrast x y s n b =
    lead b.actor (outcome x y s n b b.actor) - lead b.actor (outcome x y s n b (!b.actor)) := by
  cases b.actor <;> simp [contrast,lead,diff]; omega

theorem read_rule (x y : Plan) (s : Bool → Starts) (n : ℕ) (b : Board)
    (hc : Consistent b (turn n).val) (p : Bool) :
    chosen (left p x) (right p y) s n b =
    if b.actor = p then rule b (select (view b s n)) (chosen x y s n b)
    else chosen x y s n b := by
  have eq (a : Move) : now (proxy (view b s n)) 0 a = now b 0 a := now_public b s n hc a
  have he (i : Plan) : close i (view b s n) =
      rule b (select (view b s n)) (i (view b s n)) := by
    rw [close,if_pos (show (view b s n).round = 2 from rfl)]
    simp only [rule,Takes,replace,(same b s n hc).2.2.2.2,resolve_public _ _ _ hc,eq]
  cases p <;> cases ha : b.actor <;> simp [left,right,chosen,ha,he]

theorem run (x y : Plan) (s : Bool → Starts) (n : ℕ) (b : Board)
    (hc : Consistent b (turn n).val) (hs : b.stock ≠ []) (p : Bool) :
    outcome x y s (n+1) b p = outcome x y s n
      (step b 2 (turn n) (if b.actor = p then rule b (select (view b s n))
        (chosen x y s n b) else chosen x y s n b)) p := by
  unfold outcome
  rw [unfold_play,if_neg (by simp [hs])]
  unfold go
  rw [read_rule x y s n b hc p]

theorem advance (b : Board) (n : ℕ) (hn : n+1 < 400)
    (hc : Consistent b (turn (n+1)).val) (m : Move) :
    Consistent (step b 2 (turn (n+1)) m) (turn n).val := by
  have e : (turn (n+1)).val + 1 = (turn n).val := by simp only [turn]; omega
  rw [← e]; exact next b _ m hc

theorem close_value (x y : Plan) (s : Bool → Starts) (n : ℕ) (b : Board)
    (hc : Consistent b (turn n).val) (hs : b.stock.length = 1) :
    lead b.actor (outcome x y s (n+1) b b.actor) = now b 0 (select (view b s n)) := by
  have live : b.stock ≠ [] := by intro e; simp [e] at hs
  rw [run _ _ _ _ _ hc live,if_pos rfl,rule,if_pos hs]
  obtain ⟨hl,hd,_⟩ := optimal b s n hc live
  exact end_value _ _ _ _ _ _ (.inr ⟨hs,by rw [resolve_fixed _ _ hl,hd]⟩)

theorem close_bound (x y : Plan) (s : Bool → Starts) (n : ℕ) (hn : n < 400) (b : Board)
    (hc : Consistent b (turn n).val) (hs : b.stock.length = 1) :
    lead b.actor (outcome x y s (n+1) b (!b.actor)) ≤ now b 0 (chosen x y s n b) := by
  have live : b.stock ≠ [] := by intro e; simp [e] at hs
  rw [run _ _ _ _ _ hc live,if_neg (show b.actor ≠ !b.actor by cases b.actor <;> decide)]
  let a := chosen x y s n b
  by_cases endHere : EndsHere b n a
  · exact (end_value b a s _ _ n endHere).le
  have hd : (resolve b a).source ≠ none := fun e => endHere (.inr ⟨hs,e⟩)
  cases n with
  | zero => exact (endHere (.inl rfl)).elim
  | succ n =>
    let d := step b 2 (turn (n+1)) a
    have sameStock : d.stock.length = 1 := by
      cases he : (resolve b a).source
      · contradiction
      · simp [d,step,he,hs]
    have hc' : Consistent d (turn n).val := advance b n hn hc a
    have live' : d.stock ≠ [] := by intro e; simp [e] at sameStock
    let z := select (view d s n)
    have best : Best d z := optimal d s n hc' live'
    have nonneg : 0 ≤ gain d z := by
      rw [← discard_zero d z]
      exact sub_le_sub (best.2.2 _) le_rfl
    have he : lead d.actor d = -now b 0 a := by
      change points d (!b.actor) - points d (!!b.actor) =
        -(points d b.actor - points d (!b.actor))
      rw [Bool.not_not]; omega
    have flip (u : Board) : lead b.actor u = -lead d.actor u := by
      change points u b.actor - points u (!b.actor) =
        -(points u (!b.actor) - points u (!!b.actor))
      rw [Bool.not_not]; omega
    change lead b.actor (outcome x y s (n+1) d d.actor) ≤ now b 0 a
    rw [flip,close_value _ _ _ _ _ hc' sameStock]
    unfold gain at nonneg
    rw [he] at nonneg
    dsimp only [z] at nonneg
    omega

def loss (x y : Plan) (s : Bool → Starts) (n : ℕ) (b : Board) :=
  now b 0 (select (view b s n)) - now b 0 (chosen x y s n b)

theorem loss_nonneg (x y : Plan) (s : Bool → Starts) (n : ℕ) (b : Board)
    (hc : Consistent b (turn n).val) (hs : b.stock ≠ []) :
    0 ≤ loss x y s n b := sub_nonneg.mpr ((optimal b s n hc hs).2.2 _)

theorem one (x y : Plan) (s : Bool → Starts) (n : ℕ) (hn : n < 400) (b : Board)
    (hc : Consistent b (turn n).val) (hs : b.stock.length = 1) :
    loss x y s n b ≤ contrast x y s (n+1) b := by
  rw [switch,close_value _ _ _ _ _ hc hs]
  exact sub_le_sub le_rfl (close_bound x y s n hn b hc hs)

private theorem step_resolve (b : Board) (hs : b.stock ≠ []) (a : Move) (t : Ply) :
    step b 2 t (resolve b a) = step b 2 t a := by
  simp only [step,resolve_fixed _ _ (resolve_legal b a hs)]

theorem drops (b : Board) (t : Ply) (a : Move) (h : Takes b a) :
    (step b 2 t a).stock.length = 1 := by
  have live : b.stock ≠ [] := by intro e; have := h.1; simp [e] at this
  rw [← step_resolve b live a t]
  exact source_one b h.1 t _ h.2

private theorem child_gain (b : Board) (t : Ply) (a : Move) (h : Takes b a)
    {m : Move} (best : Best (other b) m) {z : Move} (hz : Best (step b 2 t a) z) :
    now (step b 2 t a) 0 z = gain (other b) m - now b 0 a := by
  have live : b.stock ≠ [] := by intro e; have := h.1; simp [e] at this
  have he : gain (step b 2 t a) z = gain (other b) m := by
    apply le_antisymm
    · rw [← step_resolve b live a t]
      exact gain_cap b h.1 _ _ h.2 best _
    · rw [← same_gain b h.1 t _ h.2 m best.2.1,step_resolve b live]
      exact sub_le_sub (hz.2.2 _) le_rfl
  let d := step b 2 t a
  have e : lead d.actor d = -now b 0 a := by
    change points d (!b.actor) - points d (!!b.actor) =
      -(points d b.actor - points d (!b.actor))
    rw [Bool.not_not]; omega
  change now d 0 z - lead d.actor d = gain (other b) m at he
  rw [e] at he
  change now d 0 z = _
  omega

theorem fix_spec (b : Board) (a z : Move) (h : Takes b a) (hz : Best b z) :
    Takes b (rule b z a) ∧ now b 0 (rule b z a) = now b 0 z ∧
      (now b 0 a = now b 0 z → rule b z a = a) := by
  rw [rule,if_neg (by rw [h.1]; decide),if_pos h,replace]
  split
  · rename_i lt
    exact ⟨⟨h.1,by rw [resolve_fixed _ _ hz.1,hz.2.1]⟩,rfl,fun e => (lt.ne e).elim⟩
  · rename_i ge
    exact ⟨h,le_antisymm (hz.2.2 _) (le_of_not_gt ge),fun _ => rfl⟩

theorem same_action (x y : Plan) (s : Bool → Starts) (n : ℕ) (b : Board)
    (hc : Consistent b (turn n).val) (hs : b.stock ≠ [])
    (hr : rule b (select (view b s n)) (chosen x y s n b) = chosen x y s n b) :
    contrast x y s (n+1) b = contrast x y s n (go x y s n b) := by
  unfold contrast
  rw [run _ _ _ _ _ hc hs,run _ _ _ _ _ hc hs,hr,ite_self,ite_self]
  rfl

theorem two (x y : Plan) (s : Bool → Starts) (n : ℕ) (hn : n < 400) (b : Board)
    (hc : Consistent b (turn n).val) (h : Takes b (chosen x y s n b)) :
    loss x y s n b ≤ contrast x y s (n+1) b := by
  let a := chosen x y s n b
  let z := select (view b s n)
  let r := rule b z a
  have live : b.stock ≠ [] := by intro e; have := h.1; simp [e] at this
  have hz : Best b z := optimal b s n hc live
  obtain ⟨hr,he,_⟩ := fix_spec b a z h hz
  rw [switch,run _ _ _ _ _ hc live,run _ _ _ _ _ hc live,if_pos rfl,
    if_neg (show b.actor ≠ !b.actor by cases b.actor <;> decide)]
  cases n with
  | zero =>
    change now b 0 z - now b 0 a ≤ now b 0 r - now b 0 a
    exact (congrArg (fun v => v - now b 0 a) he).ge
  | succ n =>
    obtain ⟨m,best⟩ := best_exists (other b) live
    let d (u : Move) := step b 2 (turn (n+1)) u
    have hd (u) (hu : Takes b u) : (d u).stock.length = 1 := drops b _ u hu
    have link (u) (hu : Takes b u) : now (d u) 0 (select (view (d u) s n)) =
        gain (other b) m - now b 0 u := by
      have live' : (d u).stock ≠ [] := by
        have h1 := hd u hu; intro e; simp [e] at h1
      exact child_gain b _ u hu best (optimal _ s n (advance b n hn hc u) live')
    have flip (u : Move) (v : Board) : lead b.actor v = -lead (d u).actor v := by
      change points v b.actor - points v (!b.actor) =
        -(points v (!b.actor) - points v (!!b.actor))
      rw [Bool.not_not]; omega
    have e1 := close_value x y s n (d a) (advance b n hn hc a) (hd a h)
    have lim := close_bound x y s n (by omega) (d r) (advance b n hn hc r) (hd r hr)
    have e2 := lim.trans ((optimal (d r) s n (advance b n hn hc r)
      (by have := hd r hr; intro e; simp [e] at this)).2.2 _)
    rw [link a h] at e1
    rw [link r hr,he] at e2
    have flip' : (!(d r).actor) = b.actor := Bool.not_not _
    rw [flip'] at e2
    change now b 0 z - now b 0 a ≤ lead b.actor (outcome x y s (n+1) (d r) b.actor) -
      lead b.actor (outcome x y s (n+1) (d a) (d a).actor)
    rw [flip r,flip a (outcome _ _ _ _ (d a) _),e1]
    omega

theorem idle (b : Board) (a z : Move) (hs : b.stock.length ≠ 1) (h : ¬ Takes b a) :
    rule b z a = a := by rw [rule,if_neg hs,if_neg h]

theorem safe (x y : Plan) (s : Bool → Starts) (n : ℕ) (b : Board)
    (hn : n ≤ 400) (hc : Consistent b (400-n)) : 0 ≤ contrast x y s n b := by
  induction n generalizing b with
  | zero => exact le_of_eq (sub_self (diff b)).symm
  | succ n ih =>
    by_cases live : b.stock = []
    · simp only [contrast,outcome,empty_play _ live,sub_self,le_refl]
    have h : n < 400 := hn
    have ht : (turn n).val = 399-n := Nat.mod_eq_of_lt (by omega)
    rw [show 400-(n+1) = (turn n).val by omega] at hc
    have lo := loss_nonneg x y s n b hc live
    by_cases hs : b.stock.length = 1
    · exact lo.trans (one x y s n h b hc hs)
    by_cases take : Takes b (chosen x y s n b)
    · exact lo.trans (two x y s n h b hc take)
    rw [same_action x y s n b hc live (idle _ _ _ hs take)]
    apply ih _ (by omega)
    rw [show 400-n = (turn n).val+1 by omega]
    exact next b _ _ hc

theorem before (x y : Plan) (p : Bool) (ω : Chance) (s : MatchState) (r : Round)
    (hr : r ≠ 2) :
    nextRound (left p x) (right p y) ω s r = nextRound x y ω s r := by
  have eq (starts : Bool → Starts) (n : ℕ) (b : Board) :
      play (left p x) (right p y) r starts n b = play x y r starts n b := by
    induction n generalizing b with
    | zero => rfl
    | succ n ih =>
      rw [play,play]
      split
      · rfl
      dsimp only
      rw [ih]
      cases p <;> cases b.actor <;> simp [left,right,close,hr]
  simp only [nextRound,eq]

def spread (x y : Plan) (ω : Chance) := margin (close x) y ω - margin x (close y) ω

theorem spread_eq (x y : Plan) (ω : Chance) :
    spread x y ω = contrast x y (setup x y ω) 400 (beginFinal ω (pre x y ω)) := by
  let b := beginFinal ω (pre x y ω)
  have eq (p : Bool) : margin (left p x) (right p y) ω =
      (pre x y ω).margin + diff (outcome x y (setup x y ω) 400 b p) := by
    simp only [margin,List.foldl_cons,List.foldl_nil,before x y p ω _ 0 (by decide),
      before x y p ω _ 1 (by decide)]
    change (pre x y ω).margin + points (outcome x y (setup x y ω) 400 b p) false -
      points (outcome x y (setup x y ω) 400 b p) true = _
    rw [add_sub_assoc]; rfl
  change margin (left false x) (right false y) ω - margin (left true x) (right true y) ω = _
  rw [eq,eq,add_sub_add_left_eq_sub]
  rfl

/-- Whichever player gets the transformation has the better of the two
crossed outcomes. A fixed opponent comparison would be stronger and false. -/
theorem crossed (x y : Plan) (ω : Chance) : margin x (close y) ω ≤ margin (close x) y ω := by
  apply sub_nonneg.mp
  change 0 ≤ spread x y ω
  rw [spread_eq]
  exact safe _ _ _ _ _ le_rfl (initial _ _ _)

theorem at_two {x y : Plan} {ω : Chance} {n : ℕ} {b : Board}
    (h : Visit x y ω n b) (hs : 2 ≤ b.stock.length) :
    spread x y ω = contrast x y (setup x y ω) n b := by
  induction h with
  | first => exact spread_eq _ _ _
  | @more n b visit live _ ih =>
    let a := chosen x y (setup x y ω) n b
    have either : (go x y (setup x y ω) n b).stock.length =
        if (resolve b a).source = none then b.stock.length - 1 else b.stock.length := by
      change (step b 2 (turn n) a).stock.length = _
      cases e : (resolve b a).source <;> simp [step,drawFrom,e]
    rw [either] at hs
    have sized : 2 ≤ b.stock.length := by split at hs <;> omega
    have notake : ¬ Takes b a := by
      rintro ⟨e,hd⟩; rw [if_pos hd,e] at hs; contradiction
    obtain ⟨hn,hc⟩ := visit_inv visit
    have ht : (turn n).val = 399-n := Nat.mod_eq_of_lt (by omega)
    rw [show 400-(n+1) = (turn n).val by omega] at hc
    exact (ih sized).trans (same_action _ _ _ _ _ hc live (idle _ _ _ (by omega) notake))

theorem at_draw {x y : Plan} {ω : Chance} {n : ℕ} {b : Board}
    (h : Visit x y ω (n+1) b) (hd : Takes b (chosen x y (setup x y ω) n b)) :
    loss x y (setup x y ω) n b ≤ spread x y ω := by
  rw [at_two h hd.1.ge]
  obtain ⟨hn,hc⟩ := visit_inv h
  have ht : (turn n).val = 399-n := Nat.mod_eq_of_lt (by omega)
  rw [show 400-(n+1) = (turn n).val by omega] at hc
  exact two _ _ _ _ hn _ hc hd

end LostCities.Finish.Close
