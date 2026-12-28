import LostCities.Cut

/-! A plan can remember its exact earlier decision, including its
private hand. On continuation we re-evaluate the original plan only
on its own earlier observations to recover the slots that were used. -/
noncomputable section
open scoped Classical
namespace LostCities.Finish.Recall
open LastTurn Counts

def trim (h : History) (k : ℕ) : History :=
  Function.update h 2 (fun t => if t.val < k then h 2 t else none)

theorem trim_step (b : Board) (t : Ply) (m : Move) (p : Bool) (k : ℕ) (hk : k ≤ t.val) :
    trim ((step b 2 t m).past p) k = trim (b.past p) k := by
  funext r u
  by_cases h : r = 2
  · subst r
    by_cases e : u = t
    · subst u; simp [trim,hk.not_gt]
    · simp [step,trim,e]
  · simp [step,trim,h]

theorem previous_clean (i j : Plan) (ω : Chance) (p : Bool) :
    (pre i j ω).past p 2 = fun _ => none := by
  have h (s : Bool → Starts) (r : Round) (hr : r ≠ 2) (n : ℕ) (b : Board) :
      (play i j r s n b).past p 2 = b.past p 2 := by
    induction n generalizing b with
    | zero => rfl
    | succ n ih =>
      rw [play]
      split
      · rfl
      dsimp only
      rw [ih]
      simp [step,Ne.symm hr]
  simp only [pre,nextRound,h _ 1 (by decide),h _ 0 (by decide),deal,initialMatch]

theorem tidy {i j : Plan} {ω : Chance} {b : Board} {n : ℕ}
    (v : Visit i j ω n b) (p : Bool) : trim (b.past p) (400-n) = b.past p := by
  induction v with
  | first =>
    funext r u
    by_cases hr : r = 2
    · subst r; simp [trim,beginFinal,deal,previous_clean]
    · simp [trim,hr]
  | @more n b prev live more ih =>
    have hn := (visit_inv prev).1
    have ht : (turn n).val = 400-(n+1) := by simp only [turn]; omega
    funext r u
    by_cases hr : r = 2
    · subst r
      by_cases hu : u.val < 400-n
      · simp [trim,hu]
      have ne : u ≠ turn n := by intro e; subst u; omega
      have h := congrFun (congrFun ih 2) u
      simp only [trim,Function.update_self,if_neg (show ¬u.val < 400-(n+1) by omega)] at h
      simp [trim,hu,go,step,ne,h]
    · simp [trim,hr]

def remembered (p : Bool) (j : Plan) (s : Starts) (h : History) : ℕ → Hand
  | 0 => (s 2).getD (fun _ => 0)
  | k+1 =>
    let t : Ply := ⟨k%400, Nat.mod_lt _ (by decide)⟩
    let g := remembered p j s h k
    match h 2 t with
    | none => g
    | some e =>
      if e.actor = p then
        Function.update g (j ⟨p,2,t,g,s,trim h k⟩).slot (e.seenDraw.getD 0)
      else g

theorem memory_step (p : Bool) (j : Plan) (s : Starts) (b : Board)
    (t : Ply) (m : Move) (k : ℕ) (hk : k ≤ t.val) :
    remembered p j s ((step b 2 t m).past p) k = remembered p j s (b.past p) k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    have ne : (⟨k%400,Nat.mod_lt _ (by decide)⟩ : Ply) ≠ t := by
      intro he
      have : k%400 = t.val := congrArg Fin.val he
      omega
    rw [remembered,remembered,ih (by omega)]
    simp only [trim_step b t m p k (by omega)]
    simp only [step,Function.update_self,Function.update_of_ne ne]

theorem remember {i j : Plan} {ω : Chance} {b : Board} {n : ℕ}
    (v : Visit i j ω n b) (p : Bool) :
    remembered p (if p then j else i) (setup i j ω p) (b.past p) (400-n) = b.hand p := by
  induction v with
  | first =>
    simp [remembered,setup,hands]
  | @more n b prev live more ih =>
    have hn := (visit_inv prev).1
    have ht : (turn n).val = 400-(n+1) := by simp only [turn]; omega
    have eq : (⟨(turn n).val%400,Nat.mod_lt _ (by decide)⟩ : Ply) = turn n :=
      Fin.ext (Nat.mod_eq_of_lt (turn n).isLt)
    rw [show 400-n = (turn n).val+1 by omega,remembered]
    unfold go
    simp only [eq,memory_step _ _ _ _ _ _ _ le_rfl,trim_step _ _ _ _ _ le_rfl]
    rw [← ht] at ih
    have hh := tidy prev p
    rw [← ht] at hh
    simp only [ih,hh]
    have slot (m : Move) : (resolve b m).slot = m.slot := by unfold resolve; split <;> rfl
    by_cases ha : b.actor = p
    · subst p
      simp [step,visible,slot,chosen,view]
    · simp [step,visible,ha,Ne.symm ha]


def key (p : Bool) (j : Plan) (s : Starts) (h : History) (t : Ply) : Info :=
  ⟨p,2,t,remembered p j s h t.val,s,trim h t.val⟩

def fired (j : Plan) (s : Starts) (h : History) (u : Info) : Prop :=
  (h 2 u.ply).map Event.actor = some u.seat ∧ key u.seat j s h u.ply = u

def adapt (u : Info) (z j : Plan) : Plan := fun v =>
  if v.ply = u.ply then (if v = u then z v else j v)
  else if fired j v.starts v.past u then z v else j v

theorem stable (j : Plan) (s : Starts) (b : Board) (t : Ply) (m : Move) (u : Info)
    (ht : u.ply.val < t.val) :
    fired j s ((step b 2 t m).past u.seat) u ↔ fired j s (b.past u.seat) u := by
  have ne : u.ply ≠ t := ne_of_apply_ne Fin.val ht.ne
  simp only [fired,key,memory_step _ _ _ _ _ _ _ ht.le,trim_step _ _ _ _ _ ht.le]
  simp only [step,Function.update_self,Function.update_of_ne ne]

theorem fired_iff {i j : Plan} {ω : Chance} {b : Board} {n : ℕ}
    (v : Visit i j ω (n+1) b) (m : Move) (u : Info) (ht : u.ply = turn n) :
    fired (if u.seat then j else i) (setup i j ω u.seat)
      ((step b 2 (turn n) m).past u.seat) u ↔ view b (setup i j ω) n = u := by
  have hn := (visit_inv v).1
  have time : (turn n).val = 400-(n+1) := by simp only [turn]; omega
  have hand := remember v u.seat
  have clean := tidy v u.seat
  rw [← time] at hand clean
  simp only [fired,key,ht,memory_step _ _ _ _ _ _ _ le_rfl,trim_step _ _ _ _ _ le_rfl,
    hand,clean]
  simp only [step,Function.update_self,Option.map_some,visible,Option.some.injEq]
  constructor
  · rintro ⟨ha,eq⟩
    unfold view; rw [ha]; exact eq
  · intro he
    have ha : b.actor = u.seat := congrArg Info.seat he
    exact ⟨ha,by rw [← ha]; exact he⟩

theorem later (u : Info) (z i j : Plan) (s : Bool → Starts) (n : ℕ) (b : Board)
    (ht : u.ply.val < 400-n) :
    let p := u.seat
    let j₀ := if p then j else i
    let j₁ := if fired j₀ (s p) (b.past p) u then z else j₀
    play (if p then i else adapt u z i) (if p then adapt u z j else j) 2 s n b =
      play (if p then i else j₁) (if p then j₁ else j) 2 s n b := by
  induction n generalizing b with
  | zero => rfl
  | succ n ih =>
    dsimp only
    rw [unfold_play,unfold_play]
    split
    · rfl
    have ht' : u.ply.val < (turn n).val := by simp only [turn]; omega
    have ne : turn n ≠ u.ply := ne_of_apply_ne Fin.val ht'.ne'
    have act (a : Plan) (hp : b.actor = u.seat) : adapt u z a (view b s n) =
        (if fired a (s u.seat) (b.past u.seat) u then z else a) (view b s n) := by
      simp only [adapt,view,ne,hp,↓reduceIte]
      split <;> rfl
    have eq :
        let r := if fired (if u.seat then j else i) (s u.seat) (b.past u.seat) u then z
          else if u.seat then j else i
        go (if u.seat then i else adapt u z i) (if u.seat then adapt u z j else j) s n b =
          go (if u.seat then i else r) (if u.seat then r else j) s n b := by
      dsimp only [go,chosen]
      cases ha : b.actor <;> cases hp : u.seat <;> simp only [↓reduceIte,Bool.false_eq_true]
      · simpa only [hp] using congrArg (step b 2 (turn n)) (act i (ha.trans hp.symm))
      · simpa only [hp] using congrArg (step b 2 (turn n)) (act j (ha.trans hp.symm))
    rw [eq,ih _ (by omega)]
    dsimp only [go]
    simp only [stable _ _ _ _ _ _ ht']


theorem decision {i j : Plan} {ω : Chance} {b : Board} {n : ℕ}
    (v : Visit i j ω (n+1) b) (u : Info) (ht : u.ply = turn n) (z : Plan) :
    let s := setup i j ω
    let p := u.seat
    let r := if view b s n = u then z else if p then j else i
    play (if p then i else adapt u z i) (if p then adapt u z j else j) 2 s (n+1) b =
      play (if p then i else r) (if p then r else j) 2 s (n+1) b := by
  dsimp only
  rw [unfold_play,unfold_play]
  split
  · rfl
  have hn := (visit_inv v).1
  have lt : u.ply.val < 400-n := by rw [ht]; simp only [turn]; omega
  rw [later _ _ _ _ _ _ _ lt]
  let s := setup i j ω
  have eq : let r := if view b s n = u then z else if u.seat then j else i
            go (if u.seat then i else adapt u z i) (if u.seat then adapt u z j else j) s n b =
              go (if u.seat then i else r) (if u.seat then r else j) s n b := by
    have act (a : Plan) : adapt u z a (view b s n) =
        (if view b s n = u then z else a) (view b s n) := by
      rw [adapt,if_pos (show (view b s n).ply = u.ply from ht.symm)]
      split <;> rfl
    dsimp only [go,chosen]
    cases ha : b.actor <;> cases hp : u.seat <;>
      simp only [↓reduceIte,Bool.false_eq_true,act]
  dsimp only [go]
  simp only [fired_iff v _ _ ht]
  rw [show step b 2 (turn n) _ = _ from eq]
  rfl


def left (u : Info) (z : Plan) : Plan → Plan := if u.seat then id else adapt u z
def right (u : Info) (z : Plan) : Plan → Plan := if u.seat then adapt u z else id

def change (u : Info) (z : Plan) (i j : Plan) (ω : Chance) : ℤ :=
  let k := 400-u.ply.val
  margin (Cut.splice k (left u z) i) j ω - margin i (Cut.splice k (right u z) j) ω

theorem on_visit {i j : Plan} {ω : Chance} {b : Board} {n : ℕ}
    (v : Visit i j ω (n+1) b) (u : Info) (ht : u.ply = turn n) (z : Plan) :
    let s := setup i j ω
    change u z i j ω = if view b s n = u then
      lead u.seat (play (if u.seat then i else z) (if u.seat then z else j) 2 s (n+1) b) -
      lead u.seat (play i j 2 s (n+1) b)
    else 0 := by
  have hn := (visit_inv v).1
  have eq : 400-u.ply.val = n+1 := by rw [ht]; simp [turn]; omega
  have he := decision v u ht z
  dsimp only [change]
  rw [eq,Cut.prefix_eq _ _ _ v le_rfl,Cut.at_cut _ hn]
  cases hp : u.seat <;> by_cases h : view b (setup i j ω) n = u <;>
    simp only [Cut.delta,left,right,hp,h,↓reduceIte,id_eq,Bool.false_eq_true] at he ⊢ <;>
    rw [he] <;> simp [diff,lead]
  omega

def Seen (u : Info) (i j : Plan) (ω : Chance) :=
  ∃ n b, Visit i j ω (n+1) b ∧ view b (setup i j ω) n = u

theorem missed (u : Info) (i j : Plan) (ω : Chance) (z : Plan)
    (miss : ¬ Seen u i j ω) : change u z i j ω = 0 := by
  have aux (k : ℕ) (b : Board) (v : Visit i j ω k b) (hk : 400-u.ply.val ≤ k) :
      change u z i j ω = 0 := by
    induction k generalizing b with
    | zero => omega
    | succ n ih =>
      have hn := (visit_inv v).1
      by_cases same : u.ply = turn n
      · rw [on_visit v u same,if_neg (fun h => miss ⟨n,b,v,h⟩)]
      have lt : 400-u.ply.val ≤ n := by
        have ne : u.ply.val ≠ (turn n).val := fun h => same (Fin.ext h)
        simp only [turn] at ne; omega
      by_cases live : b.stock = []
      · dsimp only [change]
        rw [Cut.prefix_eq _ _ _ v hk]
        simp only [Cut.delta,empty_play _ live,sub_self]
      by_cases stop : EndsHere b n (chosen i j (setup i j ω) n b)
      · dsimp only [change]
        rw [Cut.prefix_eq _ _ _ v hk,Cut.pass _ _ _ _ _ _ _ hn lt b live]
        simp only [Cut.delta,go,ends_play _ _ _ _ _ _ stop,sub_self]
      exact ih _ (.more v live stop) lt
  exact aux 400 _ .first (by omega)


open Redundancy

/-- An unnormalised expectation. The denominator is positive even if
the observation itself is off path. -/
def mean (x y : Strategy) (f : Plan → Plan → Chance → ℤ) : ℝ :=
  avg x (fun i => avg y (fun j => (∑ ω, (f i j ω : ℝ)) / Fintype.card Chance))

theorem mean_sub (x y : Strategy) (f g : Plan → Plan → Chance → ℤ) :
    mean x y (fun i j ω => f i j ω - g i j ω) = mean x y f - mean x y g := by
  simp only [mean,avg,Int.cast_sub,Finset.sum_sub_distrib,sub_div,mul_sub]

theorem map_two {S : Type} [Fintype S] (x y : MatrixGame.Mix S) (f g : S → S)
    (m : S → S → ℝ) :
    avg x (fun i => avg y (fun j => m (f i) (g j))) =
      avg (stdSimplex.map f x) (fun i => avg (stdSimplex.map g y) (m i)) := by
  rw [avg_map]
  apply congrArg (avg x)
  funext i
  exact (avg_map g y (m (f i))).symm

theorem mean_margin (x y : Strategy) (f g : Plan → Plan) :
    mean x y (fun i j ω => margin (f i) (g j) ω) =
      value (stdSimplex.map f x) (stdSimplex.map g y) := by
  change avg x (fun i => avg y (fun j => payoff (f i) (g j))) = _
  unfold value
  rw [expected_avg]
  exact map_two x y f g payoff

theorem no_gain (u : Info) (z : Plan) {x y : Strategy} (h : IsNash x y) :
    mean x y (change u z) ≤ 0 := by
  let f := Cut.splice (400-u.ply.val) (left u z)
  let g := Cut.splice (400-u.ply.val) (right u z)
  rw [show change u z = (fun i j ω => margin (f i) (id j) ω - margin (id i) (g j) ω)
      from rfl,mean_sub,mean_margin x y f id,mean_margin x y id g]
  have eid (a : Strategy) : stdSimplex.map id a = a := by
    apply Subtype.ext
    funext i
    simp [stdSimplex.map]
    rfl
  rw [eid,eid]
  exact sub_nonpos.mpr ((h.1 _).trans (h.2 _))

theorem avg_bound {S : Type} [Fintype S] (x : MatrixGame.Mix S)
    {f g : S → ℝ} (h : ∀ i, 0 < x.val i → f i ≤ g i) : avg x f ≤ avg x g := by
  apply Finset.sum_le_sum
  intro i _
  rcases (x.property.1 i).eq_or_lt with e|hi
  · rw [← e,zero_mul,zero_mul]
  exact mul_le_mul_of_nonneg_left (h i hi) hi.le

theorem avg_pos {S : Type} [Fintype S] (x : MatrixGame.Mix S)
    {f : S → ℝ} (h : ∀ i, 0 ≤ f i) {i : S} (hi : 0 < x.val i) (he : 0 < f i) :
    0 < avg x f := by
  simpa [avg] using avg_lt x (f := fun _ => 0) (g := f) h hi he

theorem mean_mono (x y : Strategy) {f g : Plan → Plan → Chance → ℤ}
    (h : ∀ i j ω, 0 < x.val i → 0 < y.val j → f i j ω ≤ g i j ω) :
    mean x y f ≤ mean x y g := by
  apply avg_bound
  intro i hi
  apply avg_bound
  intro j hj
  exact div_le_div_of_nonneg_right
    (Finset.sum_le_sum (fun ω _ => Int.cast_le.mpr (h i j ω hi hj))) (Nat.cast_nonneg _)

theorem sum_pos {S : Type} [Fintype S] (f : S → ℤ)
    (h : ∀ a, 0 ≤ f a) {a : S} (ha : 0 < f a) :
    0 < ∑ i, (f i : ℝ) :=
  Finset.sum_pos' (fun i _ => by exact_mod_cast h i)
    ⟨a,Finset.mem_univ _,by exact_mod_cast ha⟩

theorem mean_pos (x y : Strategy) {f : Plan → Plan → Chance → ℤ}
    (h : ∀ i j ω, 0 ≤ f i j ω) {i j : Plan} {ω : Chance} (hi : 0 < x.val i)
    (hj : 0 < y.val j) (he : 0 < f i j ω) : 0 < mean x y f := by
  have weak (a b : Plan) : 0 ≤ (∑ c, (f a b c : ℝ)) / Fintype.card Chance :=
    div_nonneg (Finset.sum_nonneg (fun c _ => by exact_mod_cast h a b c)) (Nat.cast_nonneg _)
  apply avg_pos x _ hi
  · apply avg_pos y (weak i) hj
    apply div_pos _ (Nat.cast_pos.mpr chance_positive)
    exact sum_pos (f i j) (h i j) he
  · intro a
    have hu : avg y (fun _ => 0) = 0 := by simp [avg]
    exact hu.ge.trans (avg_mono y (weak a))


/-- Change in the acting seat's margin after this observation on actual play.
Zero outside the event, so expectation is weighted by reach probability. -/
def realized (u : Info) (i j : Plan) (ω : Chance) : ℤ :=
  if Seen u i j ω then
    signed u.seat (margin i j ω - (pre i j ω).margin) - lead u.seat (proxy u)
  else 0

theorem realized_at {i j : Plan} {ω : Chance} {b : Board} {n : ℕ} {u : Info}
    (v : Visit i j ω (n+1) b) (eq : view b (setup i j ω) n = u) :
    realized u i j ω =
      lead u.seat (play i j 2 (setup i j ω) (n+1) b) - lead u.seat b := by
  have seen : Seen u i j ω := ⟨n,b,v,eq⟩
  have h := (run_at v false).1
  obtain ⟨hn,hc⟩ := visit_inv v
  rw [show 400-(n+1) = (turn n).val by simp only [turn]; omega] at hc
  have cols := (same b (setup i j ω) n hc).2.2.1
  rw [eq] at cols
  rw [realized,if_pos seen]
  have hp (p : Bool) : points (proxy u) p = points b p := by unfold points; rw [cols]
  cases u.seat <;> simp only [signed,lead,hp,Bool.not_false,Bool.not_true,
    Bool.false_eq_true,↓reduceIte] <;> omega

/-- Any common continuation guarantee valid across the hidden states
of one observation is a lower bound on the equilibrium conditional mean,
written after multiplying by the chance of reaching that observation. -/
theorem conditional (u : Info) (z : Plan) (f : Plan → Plan → Chance → ℤ)
    {x y : Strategy} (h : IsNash x y)
    (zero : ∀ i j ω, ¬ Seen u i j ω → f i j ω = 0)
    (safe : ∀ i j ω n b, 0 < x.val i → 0 < y.val j → Visit i j ω (n+1) b →
       view b (setup i j ω) n = u →
       f i j ω ≤ lead u.seat
         (play (if u.seat then i else z) (if u.seat then z else j) 2 (setup i j ω) (n+1) b)
          - lead u.seat b) :
    mean x y f ≤ mean x y (realized u) := by
  apply sub_nonpos.mp
  rw [← mean_sub]
  refine (mean_mono x y ?_).trans (no_gain u z h)
  intro i j ω hi hj
  by_cases e : Seen u i j ω
  · obtain ⟨n,b,v,eq⟩ := e
    have ht : u.ply = turn n := by rw [← eq]; rfl
    rw [on_visit v u ht z,if_pos eq,realized_at v eq]
    have := safe i j ω n b hi hj v eq
    omega
  · rw [zero _ _ _ e,realized,if_neg e,missed _ _ _ _ _ e,sub_zero]

theorem some_positive {x y : Strategy} {u : Info} (pos : 0 < mean x y (realized u)) :
    ∃ i j ω n b, 0 < x.val i ∧ 0 < y.val j ∧ Visit i j ω (n+1) b ∧
      view b (setup i j ω) n = u ∧
      lead u.seat b < lead u.seat (play i j 2 (setup i j ω) (n+1) b) := by
  by_contra! bad
  have zero : mean x y (fun _ _ _ => 0) = 0 := by
    simp only [mean,avg,Int.cast_zero,Finset.sum_const_zero,zero_div,mul_zero]
  refine (not_lt.mpr ((mean_mono x y ?_).trans zero.le)) pos
  intro i j ω hi hj
  by_cases e : Seen u i j ω
  · obtain ⟨n,b,v,eq⟩ := e
    rw [realized_at v eq]
    exact sub_nonpos.mpr (bad i j ω n b hi hj v eq)
  · rw [realized,if_neg e]

end LostCities.Finish.Recall
