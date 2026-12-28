import LostCities.Crossed

/-! Splice a comparison into the last round at any fixed public clock.
A uniform deviation pair at that clock must give equal outcomes on
every positive-probability pair of equilibrium plans and every shuffle. -/
noncomputable section
open scoped Classical
namespace LostCities.Finish.Cut
open LastTurn Counts

def splice (k : ℕ) (f : Plan → Plan) (x : Plan) : Plan := fun i =>
  if i.round = 2 ∧ 400-k ≤ i.ply.val then f x i else x i

def delta (f g : Plan → Plan) (i j : Plan) (s : Bool → Starts) (n : ℕ) (b : Board) :=
  diff (play (f i) j 2 s n b) - diff (play i (g j) 2 s n b)

def Local (k : ℕ) (f g : Plan → Plan) : Prop :=
  ∀ i j s b, Consistent b (400-k) → b.stock ≠ [] → 0 ≤ delta f g i j s k b

theorem suffix (k : ℕ) (f g : Plan → Plan) (i j : Plan) (s : Bool → Starts)
    (n : ℕ) (hn : n ≤ k) (hk : k ≤ 400) (b : Board) :
    play (splice k f i) (splice k g j) 2 s n b = play (f i) (g j) 2 s n b := by
  induction n generalizing b with
  | zero => rfl
  | succ n ih =>
    rw [unfold_play,unfold_play]
    split
    · rfl
    rw [ih (by omega)]
    have ht : 400-k ≤ (turn n).val := by simp only [turn]; omega
    unfold go chosen
    split <;> simp only [splice,view,ht,true_and,↓reduceIte]

theorem identity (k : ℕ) (i : Plan) : splice k id i = i := by
  funext u; simp [splice]

theorem at_cut (k : ℕ) (hk : k ≤ 400) (f g : Plan → Plan) (i j : Plan)
    (s : Bool → Starts) (b : Board) :
    delta (splice k f) (splice k g) i j s k b = delta f g i j s k b := by
  have l := suffix k f id i j s k le_rfl hk b
  have r := suffix k id g i j s k le_rfl hk b
  rw [identity] at l r
  unfold delta
  rw [l,r]; rfl

theorem before (k : ℕ) (f g : Plan → Plan) (i j : Plan) (ω : Chance)
    (s : MatchState) (r : Round) (hr : r ≠ 2) :
    nextRound (splice k f i) (splice k g j) ω s r = nextRound i j ω s r := by
  have eq (starts : Bool → Starts) (n : ℕ) (b : Board) :
      play (splice k f i) (splice k g j) r starts n b = play i j r starts n b := by
    induction n generalizing b with
    | zero => rfl
    | succ n ih =>
      rw [play,play]
      split
      · rfl
      dsimp only
      rw [ih]
      cases b.actor <;> simp [splice,hr]
  simp only [nextRound,eq]

theorem initial_eq (k : ℕ) (f g : Plan → Plan) (i j : Plan) (ω : Chance) :
    margin (splice k f i) j ω - margin i (splice k g j) ω =
    delta (splice k f) (splice k g) i j (setup i j ω) 400 (beginFinal ω (pre i j ω)) := by
  have eq (u v : Plan → Plan) :
      margin (splice k u i) (splice k v j) ω = (pre i j ω).margin +
        diff (play (splice k u i) (splice k v j) 2 (setup i j ω) 400
          (beginFinal ω (pre i j ω))) := by
    simp only [margin,List.foldl_cons,List.foldl_nil,before k u v i j ω _ 0 (by decide),
      before k u v i j ω _ 1 (by decide)]
    simp only [diff,← add_sub_assoc]
    rfl
  have l := eq f id
  have r := eq id g
  rw [identity] at l r
  rw [l,r,add_sub_add_left_eq_sub]
  rfl

theorem pass (k : ℕ) (f g : Plan → Plan) (i j : Plan) (s : Bool → Starts)
    (n : ℕ) (hn : n < 400) (hl : k ≤ n) (b : Board) (live : b.stock ≠ []) :
    delta (splice k f) (splice k g) i j s (n+1) b =
    delta (splice k f) (splice k g) i j s n (go i j s n b) := by
  have ht : ¬ 400-k ≤ (turn n).val := by simp only [turn]; omega
  have eq (u v : Plan → Plan) :
      go (splice k u i) (splice k v j) s n b = go i j s n b := by
    unfold go chosen
    split <;> simp only [splice,view,ht,and_false,↓reduceIte]
  have l := eq f id
  have r := eq id g
  rw [identity] at l r
  unfold delta
  rw [unfold_play,unfold_play _ _ s n b,if_neg (by simp [live]),if_neg (by simp [live]),l,r]

theorem path (k : ℕ) (hk : k ≤ 400) {f g : Plan → Plan} (d : Local k f g)
    (i j : Plan) (ω : Chance) : margin i (splice k g j) ω ≤ margin (splice k f i) j ω := by
  have h (s : Bool → Starts) (n : ℕ) (hn : n ≤ 400) (hl : k ≤ n) (b : Board)
      (hc : Consistent b (400-n)) : 0 ≤ delta (splice k f) (splice k g) i j s n b := by
    induction n generalizing b with
    | zero => exact le_of_eq (sub_self (diff b)).symm
    | succ n ih =>
      by_cases live : b.stock = []
      · simp only [delta,empty_play _ live,sub_self,le_refl]
      by_cases he : k = n+1
      · rw [← he] at hc ⊢
        rw [at_cut k hk]
        exact d i j s b hc live
      rw [pass _ _ _ _ _ _ _ hn (by omega) _ live]
      apply ih (by omega) (by omega)
      have ht : (turn n).val = 399-n := Nat.mod_eq_of_lt (by omega)
      rw [show 400-n = (turn n).val+1 by omega]
      apply next
      rw [show (turn n).val = 400-(n+1) by omega]
      exact hc
  apply sub_nonneg.mp
  rw [initial_eq]
  exact h _ _ le_rfl hk _ (initial _ _ _)

theorem prefix_eq (k : ℕ) (f g : Plan → Plan) {i j : Plan} {ω : Chance}
    {n : ℕ} {b : Board} (hv : Visit i j ω n b) (hl : k ≤ n) :
    margin (splice k f i) j ω - margin i (splice k g j) ω =
      delta (splice k f) (splice k g) i j (setup i j ω) n b := by
  induction hv with
  | first => exact initial_eq _ _ _ _ _ _
  | @more n b v live _ ih => exact (ih (by omega)).trans (pass _ _ _ _ _ _ _ (visit_inv v).1 hl _ live)

theorem equal {k : ℕ} {f g : Plan → Plan} (d : Local k f g)
    {x y : Strategy} (h : IsNash x y) {i j : Plan} (hi : 0 < x.val i) (hj : 0 < y.val j)
    {ω : Chance} {b : Board} (hv : Visit i j ω k b) :
    delta f g i j (setup i j ω) k b = 0 := by
  have hk := (visit_inv hv).1
  let c : Comparison := ⟨splice k f,splice k g,path k hk d⟩
  rw [← at_cut k hk,← prefix_eq k f g hv le_rfl]
  exact sub_eq_zero.mpr (c.equal h hi hj ω).symm

/-- Even after any number of consecutive pile draws, a player facing
one stock card must maximize the immediate score at equilibrium. -/
theorem best_one {x y : Strategy} (h : IsNash x y) {i j : Plan}
    (hi : 0 < x.val i) (hj : 0 < y.val j) {ω : Chance} {b : Board} {n : ℕ}
    (hv : Visit i j ω (n+1) b) (hs : b.stock.length = 1) (m : Move) :
    now b 0 m ≤ now b 0 (chosen i j (setup i j ω) n b) := by
  obtain ⟨hn,hc⟩ := visit_inv hv
  have d : Local (n+1) Close.close Close.close :=
    fun u v s z hc' _ => Close.safe u v s _ z hn hc'
  have eq : Close.contrast i j (setup i j ω) (n+1) b = 0 := equal d h hi hj hv
  have ht : (turn n).val = 399-n := Nat.mod_eq_of_lt (by omega)
  rw [show 400-(n+1) = (turn n).val by omega] at hc
  have bound := Close.one i j (setup i j ω) n hn b hc hs
  rw [Close.loss,eq] at bound
  have live : b.stock ≠ [] := by intro e; simp [e] at hs
  exact ((optimal b _ _ hc live).2.2 m).trans (sub_nonpos.mp bound)

/-- At equilibrium, refusing the last draw is possible only if the
other player's hand contains no immediate scoring opportunity. This
condition concerns the actual deal, not a disclosed opponent hand. -/
theorem no_gift {x y : Strategy} (h : IsNash x y) {i j : Plan}
    (hi : 0 < x.val i) (hj : 0 < y.val j) {ω : Chance} {b : Board} {n : ℕ}
    (hv : Visit i j ω (n+1+1) b) (hs : b.stock.length = 1)
    (pile : (resolve b (chosen i j (setup i j ω) (n+1) b)).source ≠ none) (m : Move) :
    gain (go i j (setup i j ω) (n+1) b) m ≤ 0 := by
  let s := setup i j ω
  let a := chosen i j s (n+1) b
  let d := go i j s (n+1) b
  obtain ⟨hn,hc⟩ := visit_inv hv
  have ht : (turn (n+1)).val = 399-(n+1) := Nat.mod_eq_of_lt (by omega)
  rw [show 400-(n+1+1) = (turn (n+1)).val by omega] at hc
  have localRule : Local (n+1+1) Close.close Close.close :=
    fun u v starts z hc' _ => Close.safe u v starts _ z hn hc'
  have eq : Close.contrast i j s (n+1+1) b = 0 := equal localRule h hi hj hv
  have live : b.stock ≠ [] := by intro e; simp [e] at hs
  have hd1 : d.stock.length = 1 := by
    change (step b 2 (turn (n+1)) a).stock.length = 1
    cases he : (resolve b a).source with
    | none => exact (pile he).elim
    | some k => simp [step,he,hs]
  have live' : d.stock ≠ [] := by intro e; simp [e] at hd1
  have hc' : Consistent d (turn n).val := Close.advance b n (by omega) hc a
  have ge := (optimal d s n hc' live').2.2 m
  have mine := (optimal b s (n+1) hc live).2.2 a
  have flip (u : Board) : lead b.actor u = -lead d.actor u := by
    change points u b.actor - points u (!b.actor) =
      -(points u (!b.actor) - points u (!!b.actor))
    rw [Bool.not_not]; omega
  have initial : lead d.actor d = -now b 0 a := by
    change points d (!b.actor) - points d (!!b.actor) =
      -(points d b.actor - points d (!b.actor))
    rw [Bool.not_not]; omega
  rw [Close.switch,Close.close_value _ _ _ _ _ hc hs,Close.run _ _ _ _ _ hc live,
    if_neg (show b.actor ≠ !b.actor by cases b.actor <;> decide)] at eq
  change now b 0 (select (view b s (n+1))) -
    lead b.actor (Close.outcome i j s (n+1) d d.actor) = 0 at eq
  rw [flip,Close.close_value i j s n d hc' hd1] at eq
  change now d 0 m - lead d.actor d ≤ 0
  omega

end LostCities.Finish.Cut
