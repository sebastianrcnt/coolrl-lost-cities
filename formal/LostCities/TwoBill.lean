import LostCities.LastBill

/-! Exact D=2 and D=1 decomposition for the Close comparison. The second
charge is at the reply to the *corrected* action, because that action may
change the public observation. Only one counterfactual reply must be queried. -/
noncomputable section
open scoped Classical
namespace LostCities.Finish.TwoBill
open LastTurn Counts Close

def corrected (x y : Plan) (s : Bool → Starts) (n : ℕ) (b : Board) :=
  step b 2 (turn n) (rule b (select (view b s n)) (chosen x y s n b))

/-- An optimal reply to either stock draw earns the same *increment*. -/
private theorem reply (b : Board) (t : Ply) (a : Move) (h : Takes b a)
    {m : Move} (best : Best (other b) m) {z : Move} (hz : Best (step b 2 t a) z) :
    now (step b 2 t a) 0 z = gain (other b) m - now b 0 a := by
  have live : b.stock ≠ [] := by intro e; have := h.1; simp [e] at this
  have sim : step b 2 t (resolve b a) = step b 2 t a := by
    simp only [step,resolve_fixed _ _ (resolve_legal b a live)]
  have he : gain (step b 2 t a) z = gain (other b) m := by
    exact le_antisymm (by rw [← sim]; exact gain_cap b h.1 _ _ h.2 best _)
      (by rw [← same_gain b h.1 t _ h.2 m best.2.1,sim]; exact sub_le_sub (hz.2.2 _) le_rfl)
  let d := step b 2 t a
  have e : lead d.actor d = -now b 0 a := by
    change points d (!b.actor) - points d (!!b.actor) =
      -(points d b.actor - points d (!b.actor))
    rw [Bool.not_not]; omega
  change now d 0 z - lead d.actor d = gain (other b) m at he
  rw [e] at he
  change now d 0 z = _
  omega

theorem split_two (x y : Plan) (s : Bool → Starts) (n : ℕ) (hn : n+1 < 400)
    (b : Board) (hc : Consistent b (turn (n+1)).val)
    (h : Takes b (chosen x y s (n+1) b)) :
    contrast x y s (n+1+1) b = loss x y s (n+1) b +
      contrast x y s (n+1) (corrected x y s (n+1) b) := by
  let a := chosen x y s (n+1) b
  let z := select (view b s (n+1))
  let r := rule b z a
  have live : b.stock ≠ [] := by intro e; have := h.1; simp [e] at this
  have hz : Best b z := optimal b s _ hc live
  obtain ⟨hr,he,_⟩ := fix_spec b a z h hz
  obtain ⟨m,best⟩ := best_exists (other b) live
  let d (u : Move) := step b 2 (turn (n+1)) u
  have link (u) (hu : Takes b u) :
      lead b.actor (outcome x y s (n+1) (d u) (!b.actor)) =
        now b 0 u - gain (other b) m := by
    have hd : (d u).stock.length = 1 := drops b _ u hu
    have live' : (d u).stock ≠ [] := by intro e; simp [e] at hd
    have hc' := Close.advance b n hn hc u
    have e := close_value x y s n (d u) hc' hd
    rw [reply b _ u hu best (optimal _ _ _ hc' live')] at e
    have flip (v : Board) : lead b.actor v = -lead (d u).actor v := by
      change points v b.actor - points v (!b.actor) =
        -(points v (!b.actor) - points v (!!b.actor))
      rw [Bool.not_not]; omega
    change lead b.actor (outcome x y s (n+1) (d u) (d u).actor) = _
    rw [flip,e,neg_sub]
  have switch' : contrast x y s (n+1) (d r) =
      lead b.actor (outcome x y s (n+1) (d r) b.actor) -
      lead b.actor (outcome x y s (n+1) (d r) (!b.actor)) := by
    cases b.actor <;> simp [contrast,lead,diff]; omega
  rw [switch,run _ _ _ _ _ hc live,run _ _ _ _ _ hc live,if_pos rfl,
    if_neg (show b.actor ≠ !b.actor by cases b.actor <;> decide)]
  change lead b.actor (outcome x y s (n+1) (d r) b.actor) -
      lead b.actor (outcome x y s (n+1) (d a) (!b.actor)) =
      now b 0 z - now b 0 a + contrast x y s (n+1) (d r)
  rw [switch',link a h,link r hr,he]
  omega

/-- Exact charge for a visited penultimate stock draw. On a tie at D=2,
the correction leaves the public action and the entire next board intact. -/
theorem at_draw {i j : Plan} {ω : Chance} {n : ℕ} {b : Board}
    (v : Visit i j ω (n+1+1) b) (h : Takes b (chosen i j (setup i j ω) (n+1) b)) :
    let s := setup i j ω
    let d := corrected i j s (n+1) b
    spread i j ω = loss i j s (n+1) b + loss i j s n d + LastBill.gift i j s n d := by
  let s := setup i j ω
  obtain ⟨hn,hc⟩ := visit_inv v
  rw [show 400-(n+1+1) = (turn (n+1)).val by simp only [turn]; omega] at hc
  have live : b.stock ≠ [] := by intro e; have := h.1; simp [e] at this
  have hs : (corrected i j s (n+1) b).stock.length = 1 :=
    drops _ _ _ (fix_spec _ _ _ h (optimal b s _ hc live)).1
  dsimp only
  rw [at_two v h.1.ge,split_two i j s n hn b hc h,
    LastBill.charge i j s n (corrected i j s (n+1) b) (by omega) (Close.advance b n hn hc _) hs,
    add_assoc]

def bill (i j : Plan) (s : Bool → Starts) : ℕ → Board → ℤ
  | 0, _ => 0
  | n+1, b =>
    if b.stock.isEmpty then 0
    else if b.stock.length = 1 then LastBill.bill i j s (n+1) b
    else if Takes b (chosen i j s n b) then
      loss i j s n b + LastBill.bill i j s n (corrected i j s n b)
    else bill i j s n (go i j s n b)

theorem tail_one (i j : Plan) (s : Bool → Starts) (n : ℕ) (b : Board)
    (hn : n ≤ 400) (hc : Consistent b (400-n)) (hs : b.stock.length = 1) :
    contrast i j s n b = LastBill.bill i j s n b := by
  cases n with
  | zero => exact sub_self _
  | succ n =>
    rw [show 400-(n+1) = (turn n).val by simp only [turn]; omega] at hc
    have live : b.stock ≠ [] := by intro e; simp [e] at hs
    rw [LastBill.bill,if_neg (by simp [live]),if_pos hs]
    exact LastBill.charge i j s n b hn hc hs

theorem equality (i j : Plan) (s : Bool → Starts) (n : ℕ) (b : Board)
    (hn : n ≤ 400) (hc : Consistent b (400-n)) :
    contrast i j s n b = bill i j s n b := by
  induction n generalizing b with
  | zero => exact sub_self _
  | succ n ih =>
    rw [bill]
    by_cases live : b.stock = []
    · simp only [contrast,outcome,empty_play _ live,sub_self,live,List.isEmpty_nil,↓reduceIte]
    rw [if_neg (by simp [live])]
    by_cases hs : b.stock.length = 1
    · rw [if_pos hs]; exact tail_one _ _ _ _ _ hn hc hs
    rw [if_neg hs]
    have ht : 400-(n+1) = (turn n).val := by simp only [turn]; omega
    rw [ht] at hc
    by_cases h : Takes b (chosen i j s n b)
    · rw [if_pos h]
      cases n with
      | zero =>
        have hz := optimal b s 0 hc live
        have he := (fix_spec _ _ _ h hz).2.1
        rw [switch,run _ _ _ _ _ hc live,run _ _ _ _ _ hc live,if_pos rfl,
          if_neg (show b.actor ≠ !b.actor by cases b.actor <;> decide), LastBill.bill, add_zero]
        exact congrArg (fun v => v - now b 0 (chosen i j s 0 b)) he
      | succ n =>
        have hd : (corrected i j s (n+1) b).stock.length = 1 :=
          drops _ _ _ (fix_spec _ _ _ h (optimal b s _ hc live)).1
        rw [split_two i j s n hn b hc h]
        apply congrArg (loss i j s (n+1) b + ·)
        apply tail_one _ _ _ _ _ (by omega) _ hd
        rw [show 400-(n+1) = (turn (n+1)).val+1 by omega]
        exact next b _ _ hc
    rw [if_neg h,same_action _ _ _ _ _ hc live (idle _ _ _ hs h)]
    apply ih _ (by omega)
    rw [show 400-n = (turn n).val+1 by omega]
    exact next b _ _ hc

def audit (i j : Plan) (ω : Chance) :=
  bill i j (setup i j ω) 400 (beginFinal ω (pre i j ω))

theorem exact_charge (i j : Plan) (ω : Chance) :
    margin (close i) j ω - margin i (close j) ω = audit i j ω ∧ 0 ≤ audit i j ω := by
  have h : spread i j ω = audit i j ω := (spread_eq i j ω).trans
    (equality _ _ _ _ _ le_rfl (initial _ _ _))
  exact ⟨h,h ▸ (show 0 ≤ spread i j ω from sub_nonneg.mpr (crossed i j ω))⟩

theorem expected (x y : Strategy) :
    Recall.mean x y audit = value (cert.F x) y - value x (cert.G y) := by
  have eq : audit = fun i j ω => margin (close i) (id j) ω - margin (id i) (close j) ω :=
    funext fun i => funext fun j => funext fun ω => (exact_charge i j ω).1.symm
  rw [eq, Recall.mean_sub,Recall.mean_margin x y close id,Recall.mean_margin x y id close]
  have eid (a : Strategy) : stdSimplex.map id a = a := by
    apply Subtype.ext
    funext i; simp [stdSimplex.map]; rfl
  rw [eid,eid]; rfl

theorem bound (x y : Strategy) (ε : ℝ) (h : ∀ a b, value a y - value x b ≤ ε) :
    0 ≤ Recall.mean x y audit ∧ Recall.mean x y audit ≤ ε := by
  rw [expected]
  exact ⟨sub_nonneg.mpr (cert.ordered x y),h _ _⟩

end LostCities.Finish.TwoBill
