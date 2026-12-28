import LostCities.TwoEmpty
import LostCities.PublicLossDef

/-! If the proposed move opens a color and draws a discard, charging the
new card's possible gain on an old column against the opening cost is
enough to certify many mistakes from the public transcript alone. -/
noncomputable section
open scoped Classical
namespace LostCities.Budget
open LastTurn Counts Finish

theorem best_nonneg {b : Board} {z : Move} (hz : Best b z) : 0 ≤ gain b z := by
  rw [← discard_zero b z]
  exact sub_le_sub (hz.2.2 _) le_rfl

theorem gain_play {b : Board} {a : Move} (ha : legal b a = true) (hp : a.place = true) :
    gain b a = increment (b.cols b.actor) (b.hand b.actor a.slot) := by
  rw [gain_eq b _ 0]
  simp only [points,step,resolve_fixed b a ha,hp,↓reduceIte,Function.update_self]
  rw [← Finset.sum_sub_distrib,Finset.sum_eq_single (color (b.hand b.actor a.slot))]
  · rw [Function.update_self]; rfl
  · intro k _ h; rw [Function.update_of_ne h,sub_self]
  · simp

theorem gain_dump {b : Board} {a : Move} (ha : legal b a = true) (hp : a.place ≠ true) :
    gain b a = 0 := by
  rw [gain_eq b _ 0]
  simp only [points,step,resolve_fixed b a ha,hp,Bool.false_eq_true,↓reduceIte,sub_self]

theorem best_hand {b : Board} {z : Move} (hs : b.stock ≠ []) (hz : Best b z)
    (i : Fin 8) (hp : playable (b.cols b.actor (color (b.hand b.actor i)))
      (b.hand b.actor i) = true) :
    increment (b.cols b.actor) (b.hand b.actor i) ≤ gain b z := by
  let a : Move := ⟨i,true,none⟩
  have hl : legal b a = true := by simp [a,legal,hp,hs]
  have hh : gain b a ≤ gain b z := sub_le_sub (hz.2.2 _) le_rfl
  rw [gain_play hl rfl] at hh
  exact hh

/-- A reply cannot create a second own turn after the next placement.
Evaluate the follow-up before the opponent plays, using the hand including
the public pickup. The opposing move does not touch these columns or hand. -/
theorem costly_pair (b : Board) (live : b.stock ≠ []) (a : Move) (ha : legal b a = true)
    (bad : costly b a) {z : Move} (hz : Best b z) (t : Ply) (v : Move)
    (hv : legal (other (step b 2 t a)) v = true) :
    gain b a + gain (other (step b 2 t a)) v < gain b z := by
  let d := other (step b 2 t a)
  let e := b.cols b.actor
  let c := b.hand b.actor a.slot
  let w := (drawFrom b a).headD 0
  obtain ⟨place,_,empty,limit⟩ := bad
  change e (color c) = [] at empty
  change playable (e (color w)) w = true → score [c] + increment e w < 0 at limit
  have ga : gain b a = score [c] := by
    rw [gain_play ha place]
    change increment e c = _
    rw [increment,empty,show score [] = 0 from rfl,sub_zero]
  have ce : score [c] ≤ -10 := column_ceiling (l := [c]) ⟨rfl,trivial⟩ (by simp)
  have pos := best_nonneg hz
  rw [ga]
  by_cases put : v.place = true
  · rw [gain_play hv put]
    have hc : d.cols d.actor = Function.update e (color c) [c] := by
      simp only [d,other,step,resolve_fixed b a ha,place,↓reduceIte,Bool.not_not,
        Function.update_self]
      change Function.update e (color c) (c :: e (color c)) = _
      rw [empty]
    have hh : d.hand d.actor = Function.update (b.hand b.actor) a.slot w := by
      simp only [d,other,step,resolve_fixed b a ha,Bool.not_not,Function.update_self]
      rfl
    let f := d.hand d.actor v.slot
    have pl : playable (d.cols d.actor (color f)) f = true := by
      have h := (Bool.and_eq_true_iff.mp hv).1
      simp only [put,Bool.not_true,Bool.false_or] at h
      exact h
    change score [c] + increment (d.cols d.actor) f < _
    rw [hc] at pl ⊢
    by_cases same : color f = color c
    · rw [same,Function.update_self] at pl
      have loss : score [f,c] ≤ -1 :=
        column_ceiling (l := [f,c]) ⟨pl,rfl,trivial⟩ (by simp)
      rw [increment,same,Function.update_self]
      omega
    · rw [Function.update_of_ne same] at pl
      have inc : increment (Function.update e (color c) [c]) f = increment e f := by
        simp only [increment,Function.update_of_ne same]
      rw [inc]
      by_cases slot : v.slot = a.slot
      · have hw : f = w := by unfold f; rw [hh,slot,Function.update_self]
        rw [hw] at pl ⊢
        exact (limit pl).trans_le pos
      · have he : f = b.hand b.actor v.slot := by
          unfold f; rw [hh,Function.update_of_ne slot]
        rw [he] at pl ⊢
        have hu : increment e (b.hand b.actor v.slot) ≤ gain b z :=
          best_hand live hz _ pl
        omega
  · rw [gain_dump hv put]
    omega

private theorem close_other (x y : Plan) (s : Bool → Starts) (p : Bool) (n : ℕ)
    (b : Board) (ha : b.actor ≠ p) (hs : b.stock.length ≤ 1)
    (sel : (if b.actor then y else x) = select) :
    points (play x y 2 s n b) p = points b p := by
  cases n with
  | zero => rfl
  | succ n =>
    rw [unfold_play]
    split
    · rfl
    unfold go chosen
    rw [sel,empty_play _ (stock_empty b hs _ (select_stock _) _)]
    simp only [points,step]
    split <;> simp [Function.update_of_ne (Ne.symm ha)]

/-- If the opponent draws from two stock cards and continues selecting stock,
the actor can gain at most their best immediate score on their next turn. -/
theorem one_more (x y : Plan) (s : Bool → Starts) (n : ℕ) (d : Board)
    (hs : d.stock.length = 2) (sel : (if d.actor then y else x) = select)
    (t : Ply) (a : Move) (ha : a.source = none) {v : Move} (hv : Best (other d) v) :
    points (play x y 2 s n (step d 2 t a)) (!d.actor) ≤
      points d (!d.actor) + gain (other d) v := by
  let e := step d 2 t a
  have act : e.actor = !d.actor := rfl
  have base : points e e.actor = points d (!d.actor) := by
    rw [act]; unfold points
    rw [show e.cols (!d.actor) = d.cols (!d.actor) from unchanged_other d _ _]
  have hm : (resolve d a).source = none := by unfold resolve; split <;> simp [ha]
  have he : e.stock.length = 1 := by simp [e,step,hm,drawFrom,hs]
  have nn := best_nonneg hv
  change points (play x y 2 s n e) e.actor ≤ _
  cases n with
  | zero => rw [play,base]; omega
  | succ n =>
    rw [unfold_play]
    split
    · rw [base]; omega
    let z := chosen x y s n e
    let f := step e 2 (turn n) z
    have turn2 : f.actor = d.actor := by change (!!d.actor) = _; simp
    have ne : f.actor ≠ e.actor := by change (!e.actor) ≠ e.actor; cases e.actor <;> decide
    have hs' : f.stock.length ≤ 1 := by
      simp only [f,step]
      cases h : (resolve e z).source <;> simp [drawFrom,h,he]
    have cap : gain e z ≤ gain (other d) v := gain_cap d hs _ a ha hv z
    rw [gain_eq e z (turn n)] at cap
    change points (play x y 2 s n f) e.actor ≤ _
    rw [close_other x y s e.actor n f ne hs' (by rw [turn2]; exact sel)]
    change points f e.actor - points e e.actor ≤ _ at cap
    omega

private theorem pile_ready {b : Board} {a : Move} (hs : b.stock.length = 2)
    (ha : legal b a = true) (pile : a.source.isSome = true) (t : Ply) :
    (step b 2 t a).stock.length = 2 := by
  simp only [step,resolve_fixed b a ha,pile,↓reduceIte,hs]

theorem pile_cap (b : Board) (hs : b.stock.length = 2)
    (s : Bool → Starts) (c : ℤ) (n : ℕ) (hn : n+1 < 400)
    (hc : Consistent b (turn (n+1)).val)
    (a : Move) (ha : legal b a = true) (pile : a.source.isSome = true)
    {v m : Move} (hv : Best (other (step b 2 (turn (n+1)) a)) v) (hm : Best (other b) m)
    (x : Plan) :
    let d := step b 2 (turn (n+1)) a
    duel b s c n a x select ≤
      c + now b 0 a + gain (other d) v - gain (other b) m := by
  let d := step b 2 (turn (n+1)) a
  let i := if b.actor then select else x
  let j := if b.actor then x else select
  let f := play i j 2 s (n+1) d
  have sel : (if d.actor then j else i) = select := by
    rw [show d.actor = !b.actor from rfl]; unfold i j; cases b.actor <;> rfl
  have he : d.stock.length = 2 := pile_ready hs ha pile _
  have live : d.stock ≠ [] := List.length_pos_iff.mp (by omega)
  have lower : points b (!b.actor) + gain (other b) m ≤ points f (!b.actor) :=
    first_gain b hs n hn hc s i j sel a m hm.2.1
  have own : points f b.actor ≤ points d b.actor + gain (other d) v := by
    have eq : (!d.actor) = b.actor := Bool.not_not _
    rw [← eq]
    unfold f
    rw [unfold_play,if_neg (by simp [live]),go,chosen,sel]
    exact one_more i j s n d he sel _ _ (select_stock _) hv
  have opp : points d (!b.actor) = points b (!b.actor) := by
    unfold points
    rw [show d.cols (!b.actor) = b.cols (!b.actor) from unchanged_other b _ _]
  change c + points f b.actor - points f (!b.actor) ≤
    c + (points d b.actor - points d (!b.actor)) + gain (other d) v - gain (other b) m
  omega

/-- An opening flagged by the public test loses at least one point of
guarantee, even when it takes a pile card. This holds for any number of
existing expeditions and any hidden deal consistent with the state. -/
theorem costly_upper (b : Board) (hs : b.stock.length = 2)
    (s : Bool → Starts) (c : ℤ) (n : ℕ) (hn : n+1 < 400)
    (hc : Consistent b (turn (n+1)).val)
    (a : Move) (ha : legal b a = true) (bad : costly b a)
    {z m : Move} (hz : Best b z) (hm : Best (other b) m)
    (x : Plan) :
    duel b s c n a x select + 1 ≤ c + now b 0 z - gain (other b) m := by
  let d := step b 2 (turn (n+1)) a
  have live : b.stock ≠ [] := List.length_pos_iff.mp (by omega)
  have he : d.stock.length = 2 := pile_ready hs ha bad.2.1 _
  have hd : d.stock ≠ [] := List.length_pos_iff.mp (by omega)
  obtain ⟨v,hv⟩ := best_exists (other d) hd
  have cap := pile_cap b hs s c n hn hc a ha bad.2.1 hv hm x
  have loss := costly_pair b live a ha bad hz (turn (n+1)) v hv.1
  have net : now b 0 a + gain (other d) v < now b 0 z := by
    change gain b a + gain (other d) v < gain b z at loss
    unfold gain at loss ⊢
    omega
  change duel b s c n a x select ≤
    c + now b 0 a + gain (other d) v - gain (other b) m at cap
  omega

end LostCities.Budget
