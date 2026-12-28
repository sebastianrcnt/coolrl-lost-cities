import LostCities.FirstSignal

/-! No absolute mistake on the first action of a full three-round match.
No equilibrium or rationality assumption on the rival is used. -/
noncomputable section
open scoped Classical
namespace LostCities.First
open Absolute Counts LastTurn Finish OpenChoice

theorem inject (d : Deal) (p : Bool) : Function.Injective (initialHand d p) := by
  have nd : (raw d p).Nodup := by
    apply List.nodup_ofFn.mpr
    intro i j h
    have q := congrArg Fin.val (d.injective h)
    apply Fin.ext
    simp at q
    exact q
  have sorted := (List.mergeSort_perm (raw d p) (fun a b => decide (a ≤ b))).nodup_iff.mpr nd
  intro i j eq
  let l := (raw d p).mergeSort
  let k : Fin 8 → Fin l.length := fun u => ⟨u.val,by simp [l,raw]⟩
  have same : l.get (k i) = l.get (k j) := eq
  exact Fin.ext (congrArg (@Fin.val l.length) (sorted.get_inj_iff.mp same))

theorem signal {p : Bool} {d : Deal} {a z : Move} (same : notice p d a = notice p d z) :
    a = z := by
  have h : a.slot = z.slot := inject d p (congrArg Event.card same)
  have e : a.place = z.place := congrArg Event.place same
  have f : a.source = z.source := congrArg Event.source same
  cases a;cases z;congr

theorem frozen (p : Bool) (x y : Plan) (r : Round) (s : Bool → Starts) (n : ℕ) (b : Board)
    (hx : (if p then y else x) = stop) : (play x y r s n b).cols p = b.cols p := by
  induction n generalizing b with
  | zero => rfl
  | succ n ih =>
    rw [play]
    split
    · rfl
    dsimp only
    rw [ih]
    by_cases h : b.actor = p
    · rw [h,hx]
      exact congrFun (discard_cols b 0 r _) p
    cases e : b.actor <;> cases p <;> simp [e] at h
    all_goals simp only [step,e,↓reduceIte,Bool.false_eq_true];split <;> rfl

theorem floor (p : Bool) (ω : Chance) (a : Move) :
    -40 ≤ signed p (after p ω a stop stop).margin := by
  let b := firstBoard p ω
  let d := step b 0 0 a
  have same (q : Bool) : (play (L p stop stop) (R p stop stop) 0 (starts p ω) 399 d).cols q =
      d.cols q := frozen _ _ _ _ _ _ _ (by simp [L,R])
  have none : points d (!p) = 0 := by
    simp only [points,d,step]
    split <;> cases p <;> simp [b,firstBoard,deal,score]
  have low : -40 ≤ points d p := by
    let c := b.hand p (resolve b a).slot
    let k := color c
    have actor : b.actor = p := rfl
    simp only [points,d,step,actor]
    split
    · rw [Finset.sum_eq_single k]
      · rw [Function.update_self,Function.update_self]
        exact (by decide : ∀ c : Card, -40 ≤ score [c]) c
      · intro j _ ne
        rw [Function.update_self,Function.update_of_ne ne];rfl
      · simp
    · simp [b,firstBoard,deal,score]
  change -40 ≤ signed p (points (play _ _ _ _ _ d) false - points (play _ _ _ _ _ d) true)
  simp only [points,same]
  unfold points at none low
  cases p <;> simp [signed] at none low ⊢ <;> omega

theorem win (p : Bool) (ω : Chance) (s : MatchState) (r : Round)
    (h : initialHand (ω r).1 (!p) = gift) :
    signed p (advance p stop give ω s r).margin = signed p s.margin + 234 := by
  have e : points (endAt p stop give ω s r) (!p) = -234 :=
    give_score _ _ _ _ _ _ (by cases p <;> rfl) h
  have z : points (endAt p stop give ω s r) p = 0 := by
    unfold points endAt roundEnd
    dsimp only
    rw [frozen p _ _ _ _ _ _ (by cases p <;> rfl)]
    simp [deal,score]
  rw [add,lead,e,z];omega

/-- A single rival conditions only on the public first event and round.
Both branches use the very same complete chance stream. -/
theorem counter (p : Bool) (d : Deal) (a : Move) (u : Plan)
    (ne : a ≠ u (opening p d)) :
    ∃ (w : World (opening p d)) (y : Plan),
      legal w.b a = true → legal w.b (u (opening p d)) = true →
      Absolute.value w (u (opening p d)) u y + 60 ≤ Absolute.value w a stop y := by
  obtain ⟨v,ω,hand,coin,g1,g2,bound⟩ := adverse p d u
  rw [← identical p _ _ hand] at ne ⊢
  let z := u (opening p (ω 0).1)
  let e := notice p (ω 0).1 a
  let y : Plan := fun i =>
    if i.past 0 0 = some e then (if i.round = 0 then stop else give) i
    else (if i.round = 0 then v else guardPlan p) i
  refine ⟨firstWorld p ω coin,y,fun ha hz => ?_⟩
  have alt : notice p (ω 0).1 z ≠ e := fun h => ne (signal h.symm)
  rw [switch p ω coin u y v (guardPlan p) hz
    (fun i hi => if_neg (by rw [hi];exact fun h => alt (Option.some.inj h))),
    switch p ω coin stop y stop give ha (fun i hi => if_pos hi)]
  have better : 428 ≤ rest p ω (after p ω a stop stop) stop give := by
    unfold rest
    rw [win _ _ _ 2 g2,win _ _ _ 1 g1]
    have := floor p ω a
    omega
  unfold path at bound
  rw [first_step p ω coin] at bound
  exact le_trans (add_le_add_left bound 60) better

theorem opening_safe (p : Bool) (d : Deal) (a : Move) (δ : ℤ) :
    ¬ Bad (opening p d) a δ := by
  rintro ⟨_,pos,z,u,eq,good⟩
  subst z
  by_cases h : a = u (opening p d)
  · have w := firstWorld p (fun _ => (d,p)) rfl
    have h0 := (good w).2.2 u u
    rw [h] at h0
    omega
  obtain ⟨w,y,hc⟩ := counter p d a u h
  obtain ⟨ha,hz,le⟩ := good w
  have := hc ha hz
  specialize le stop y
  omega

theorem start_only {x y : Plan} {ω : Chance} {k : ℕ} {b : Board} {j : Round}
      (h : Prefix x y ω j k b) : k ≤ 400 ∧ (k = 400 → b = start x y ω j) := by
    induction h with
    | first => exact ⟨le_rfl,fun _ => rfl⟩
    | more _ _ ih => exact ⟨by omega,by intro;omega⟩

theorem no_first (i : Info) (r : i.round = 0) (t : i.ply = 0) (a : Move) (δ : ℤ) :
    ¬ Bad i a δ := by
  intro bad
  obtain ⟨w⟩ := bad.1
  obtain ⟨hn,hb⟩ := start_only w.path
  have time : (turn w.n).val = 0 := congrArg (fun z : Info => z.ply.val) w.obs |>.trans (congrArg Fin.val t)
  have n : w.n = 399 := by simp [turn] at time;omega
  specialize hb (by omega)
  have obs := w.obs
  rw [hb,r,n] at obs
  have e : opening (w.chance 0).2 (w.chance 0).1 = i := obs
  exact opening_safe _ _ a δ (e.symm ▸ bad)

theorem legal_iff (p : Bool) (d : Deal) (a : Move) :
    legal (deal d p initialMatch.past) a = true ↔ a.source = none := by
  cases h : a.source <;> simp [legal,deal,playable,h,Card]

/-- Every physical initial hand for either seat gives a real information set.
There are eight slots times two placements, all drawing stock. -/
def legalMoves (d : Deal) (p : Bool) := {a : Move // legal (deal d p initialMatch.past) a = true}

def actions (d : Deal) (p : Bool) : legalMoves d p ≃ (Fin 8 × Bool) where
  toFun a := (a.val.slot,a.val.place)
  invFun q := ⟨⟨q.1,q.2,none⟩,(legal_iff _ _ _).mpr rfl⟩
  left_inv := by
    rintro ⟨⟨i,b,k⟩,h⟩
    have e : k = none := (legal_iff _ _ _).mp h
    subst k; rfl
  right_inv _ := rfl

theorem sixteen (p : Bool) (d : Deal) :
    Nonempty (World (opening p d)) ∧ Nat.card (legalMoves d p) = 16 ∧
      ∀ a : legalMoves d p, ¬ Bad (opening p d) a.val 1 := by
  refine ⟨⟨firstWorld p (fun _ => (d,p)) rfl⟩,?_,fun a => opening_safe p d a.val 1⟩
  rw [Nat.card_congr (actions d p),Nat.card_eq_fintype_card]
  simp

/-- The 60-point counterexample stated directly for two legal choices. -/
theorem reversal (p : Bool) (d : Deal) (a : legalMoves d p) (u : Plan)
    (ok : legal (deal d p initialMatch.past) (u (opening p d)) = true)
    (ne : a.val ≠ u (opening p d)) :
    ∃ (w : World (opening p d)) (y : Plan),
      Absolute.value w (u (opening p d)) u y + 60 ≤ Absolute.value w a.val stop y := by
  have src := (legal_iff _ _ _).mp ok
  have orig := (legal_iff _ _ _).mp a.property
  obtain ⟨w,y,h⟩ := counter p d a.val u ne
  obtain ⟨hn,hb⟩ := start_only w.path
  have time : (turn w.n).val = 0 := congrArg (fun z : Info => z.ply.val) w.obs
  have n : w.n = 399 := by simp [turn] at time;omega
  have first_legal (m : Move) (e : m.source = none) : legal w.b m = true := by
    rw [hb (by omega)]
    exact (legal_iff (w.chance 0).2 (w.chance 0).1 m).mpr e
  exact ⟨w,y,h (first_legal _ orig) (first_legal _ src)⟩

end LostCities.First
