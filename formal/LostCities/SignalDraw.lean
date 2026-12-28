import LostCities.SignalStock

/-! Classifying all action pairs leaving zero or one stock card.
When the rival gets an opportunity they can force any immediate gain.
The old user's stop-on-return plan also prevents any outcome outside
that range, even if the rival chooses a pile draw. -/
noncomputable section
open scoped Classical
namespace LostCities.Finish.Signal
open Counts LastTurn

variable (b : Board) (s : Bool → Starts) (c : ℤ) (n : ℕ) (a z : Move)

def fee (b : Board) (n : ℕ) (a m : Move) :=
  let d := step b 2 (turn (n+1)) a
  if d.stock.isEmpty then (0 : ℤ) else gain d (cash m)

def limit (b : Board) (n : ℕ) (a : Move) :=
  (step b 2 (turn (n+1)) a).stock.length ≤ 1

theorem limit_one (hs : b.stock.length = 1) : limit b n a := by
  unfold limit
  simp only [step]
  cases h : (resolve b a).source <;> simp [drawFrom,h,hs]

private theorem empty (hs : (step b 2 (turn (n+1)) a).stock = []) (x y : Plan) :
    duel b s c n a x y = c + now b 0 a := by
  simp only [duel,finalValue]
  unfold turn at hs
  rw [empty_play _ hs,add_sub_assoc]
  rfl

theorem offer (hs : limit b n a) (x : Plan) (m : Move) :
    duel b s c n a x (fun _ => cash m) = c + now b 0 a - fee b n a m := by
  let t := turn (n+1)
  let d := step b 2 t a
  by_cases he : d.stock = []
  · rw [empty b s c n a he]
    simp [fee,show (step b 2 (turn (n+1)) a).stock = [] from he]
  have hd : d.stock.length = 1 := by
    have hv := List.length_pos_iff.mpr he
    exact le_antisymm hs hv
  rw [next_value b s c n a hd,immediate d hd (cash m) rfl]
  change c - (0 + now d 0 (cash m)) = _
  rw [delta b c a t]
  exact congrArg (fun i => c + now b 0 a - i) (if_neg (show ¬d.stock.isEmpty = true by
    simp [he])).symm

theorem restrict (hs : limit b n a) (y : Plan) :
    ∃ m, duel b s c n a stop y = c + now b 0 a - fee b n a m := by
  let t := turn (n+1)
  let d := step b 2 t a
  let q := y (view d s n)
  by_cases he : d.stock = []
  · refine ⟨default,?_⟩
    rw [empty b s c n a he]
    simp [fee,show (step b 2 (turn (n+1)) a).stock = [] from he]
  have hd : d.stock.length = 1 := le_antisymm hs (List.length_pos_iff.mpr he)
  have pair : (if b.actor then y else stop,if b.actor then stop else y) = reply d y y := by
    have actor : d.actor = !b.actor := rfl
    unfold reply; rw [actor]; cases b.actor <;> rfl
  have p1 : (if b.actor then y else stop) = (reply d y y).1 := congrArg Prod.fst pair
  have p2 : (if b.actor then stop else y) = (reply d y y).2 := congrArg Prod.snd pair
  have eq : gain d (cash (resolve d q)) = gain d q := by
    unfold gain
    rw [(cash_any d he _ (resolve_legal d q he)).2]
    simp only [now,points,step,resolve_fixed _ _ (resolve_legal d q he)]
  refine ⟨resolve d q,?_⟩
  rw [next_value b s c n a hd,p1,p2,answer d hd q y y s 0 n]
  change c - (0 + now d 0 q) = _
  rw [delta b c a t,← eq]
  exact congrArg (fun i => c + now b 0 a - i) (if_neg (show ¬d.stock.isEmpty = true by
    simp [he])).symm

/-- Necessary for every pair of continuations, whether they stop or not. -/
theorem necessary (hn : n+1 < 400) (ha : limit b n a) (hz : limit b n z)
    (ne : event b a ≠ event b z) (δ : ℤ) (x w : Plan)
    (h : ∀ y, duel b s c n a x y + δ ≤ duel b s c n z w y) :
    ∀ m j, gain b a - fee b n a m + δ ≤ gain b z - fee b n z j := by
  intro m j
  have e : duel b s c n a x (fun _ => cash m) + δ ≤
      duel b s c n z w (fun _ => cash j) :=
    (separated b s c (n+1) a z hn ne x w δ).mp h _ _
  rw [offer b s c n a ha,offer b s c n z hz] at e
  unfold gain
  omega

/-- This criterion covers every D=1 comparison with a visibly different
action, including stock versus pile and two different pile draws. -/
theorem stop_iff (hn : n+1 < 400) (ha : limit b n a) (hz : limit b n z)
    (ne : event b a ≠ event b z) (δ : ℤ) :
    (∃ w, ∀ y, duel b s c n a stop y + δ ≤ duel b s c n z w y) ↔
      ∀ m j, gain b a - fee b n a m + δ ≤ gain b z - fee b n z j := by
  refine ⟨fun ⟨w,h⟩ => necessary b s c n a z hn ha hz ne δ stop w h,fun h => ⟨stop,?_⟩⟩
  intro y
  obtain ⟨m,hm⟩ := restrict b s c n a ha y
  obtain ⟨j,hj⟩ := restrict b s c n z hz y
  rw [hm,hj]
  have e := h m j
  unfold gain at e
  omega

/-- Against every opponent and regardless of the original continuation:
the cooperative ceiling must fit below every forced immediate outcome
for the new move. Applies even to an old D=2 pile draw. -/
theorem full_iff (hn : n+1 < 400) (hz : limit b n z)
    (ne : event b a ≠ event b z) (δ : ℤ) :
    (∀ x, ∃ w, ∀ y, duel b s c n a x y + δ ≤ duel b s c n z w y) ↔
      ∀ j, ceiling b s c (n+1) a + δ ≤ c + now b 0 z - fee b n z j := by
  change (∀ x, ∃ w, ∀ y, payoff b s c (n+1) a x y + δ ≤ payoff b s c (n+1) z w y) ↔ _
  rw [criterion b s c _ a z hn ne δ,secure_iff]
  constructor
  · rintro ⟨w,hw⟩ j
    rw [← offer b s c n z hz w j]
    exact hw _
  · intro h
    refine ⟨stop,fun y => ?_⟩
    obtain ⟨m,hm⟩ := restrict b s c n z hz y
    exact (h m).trans_eq hm.symm


theorem cash_zero (hs : b.stock.length = 1) (ha : a.source = none) (m : Move) :
    fee b n a m = 0 := by
  simp [fee,stock_empty b hs.le a ha]

theorem dump_zero (m : Move) :
    fee b n a (discard m) = 0 := by
  simp only [fee,show cash (discard m) = discard m from rfl,discard_zero,ite_self]

/-- An opponent can reward one visible action by taking a chosen immediate
loss after it and just ending without a score change on all other signals. -/
theorem reward (hs : b.stock.length = 1) (hn : n+1 < 400) (m : Move) :
    ∃ y, (∀ x, duel b s c n a x y = c + now b 0 a - fee b n a m) ∧
      ∀ z, event b a ≠ event b z → ∀ w, duel b s c n z w y = c + now b 0 z := by
  let y := branch (turn (n+1)) (event b a) (fun _ => cash m) (fun _ => cash (discard m))
  refine ⟨y,fun x => ?_,fun z ne w => ?_⟩
  · have e : duel b s c n a x y = duel b s c n a x (fun _ => cash m) :=
      agree b s c _ a hn x _ _ (fun i hi => by simp [y,branch,hi])
    rw [e,offer b s c n a (limit_one b n a hs)]
  · have e : duel b s c n z w y = duel b s c n z w (fun _ => cash (discard m)) :=
      (split_reply b s c _ a z hn ne _ _).2 w
    rw [e,offer b s c n z (limit_one b n z hs),dump_zero,sub_zero]

end LostCities.Finish.Signal
