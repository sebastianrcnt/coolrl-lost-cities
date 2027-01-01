import LostCities.Exchange
import LostCities.PublicLoss

/-! Three stock cards. Opening a color that cannot pay back with one more
card is worse than discarding the same card, if no single play of the
opponent can gain more than ten points. Hidden cards are arbitrary. -/
noncomputable section
open scoped Classical
namespace LostCities.Exchange
open LastTurn Counts Finish Budget

/-- The gain from playing c, or zero when it is unplayable or costs points. -/
def worthOf (e : Color → List Card) (c : Card) : ℤ :=
  if playable (e (color c)) c = true then max 0 (increment e c) else 0

def top (h : Hand) (e : Color → List Card) : ℤ :=
  Finset.univ.sup' Finset.univ_nonempty fun s => worthOf e (h s)

theorem worthOf_nonneg (e : Color → List Card) (c : Card) : 0 ≤ worthOf e c := by
  unfold worthOf; split
  · exact le_max_left _ _
  · exact le_rfl

theorem le_top (h : Hand) (e : Color → List Card) (s : Fin 8) : worthOf e (h s) ≤ top h e :=
  Finset.le_sup' (fun s => worthOf e (h s)) (Finset.mem_univ s)

theorem top_nonneg (h : Hand) (e : Color → List Card) : 0 ≤ top h e :=
  (worthOf_nonneg e (h 0)).trans (le_top h e 0)

theorem top_le {h : Hand} {e : Color → List Card} {v : ℤ} (H : ∀ c, worthOf e c ≤ v) :
    top h e ≤ v := Finset.sup'_le _ _ fun _ _ => H _

theorem gain_resolve (b : Board) (live : b.stock ≠ []) (m : Move) :
    gain b (resolve b m) = gain b m := by
  simp only [gain,now,points,step,resolve_twice b live]

/-- Every move either places a playable card or gains nothing. -/
theorem gain_cases (b : Board) (live : b.stock ≠ []) (m : Move) :
    (∃ s, playable (b.cols b.actor (color (b.hand b.actor s))) (b.hand b.actor s) = true ∧
      gain b m = increment (b.cols b.actor) (b.hand b.actor s) ∧
      ∀ t, (step b 2 t m).cols b.actor = Function.update (b.cols b.actor)
        (color (b.hand b.actor s)) (b.hand b.actor s ::
          b.cols b.actor (color (b.hand b.actor s)))) ∨
    gain b m = 0 ∧ ∀ t, (step b 2 t m).cols b.actor = b.cols b.actor := by
  have ok := resolve_legal b m live
  rw [← gain_resolve b live m]
  by_cases pl : (resolve b m).place = true
  · refine .inl ⟨(resolve b m).slot,?_,gain_play ok pl,fun t => ?_⟩
    · have := (Bool.and_eq_true_iff.mp ok).1
      simpa [pl] using this
    · simp only [step,pl,↓reduceIte,Function.update_self]
  · exact .inr ⟨gain_dump ok pl,fun t => by simp [step,pl]⟩

theorem gain_top (b : Board) (live : b.stock ≠ []) (m : Move) :
    gain b m ≤ top (b.hand b.actor) (b.cols b.actor) := by
  rcases gain_cases b live m with ⟨s,pl,g,_⟩|⟨g,_⟩
  · rw [g]
    refine le_trans ?_ (le_top _ _ s)
    rw [worthOf,if_pos pl]; exact le_max_right _ _
  · rw [g]; exact top_nonneg _ _

theorem best_top {b : Board} (live : b.stock ≠ []) {m : Move} (h : Best b m) :
    gain b m = top (b.hand b.actor) (b.cols b.actor) := by
  refine le_antisymm (gain_top b live m) (Finset.sup'_le _ _ fun s _ => ?_)
  unfold worthOf
  split
  · rename_i pl
    exact max_le (best_nonneg h) (best_hand live h s pl)
  · exact best_nonneg h

/-- No investment cards and at most five cards in every expedition. -/
def Calm (e : Color → List Card) : Prop := ∀ k, bets (e k) = 0 ∧ (e k).length ≤ 5

theorem rank_ten (c : Card) : rank c ≤ 10 := by unfold rank; split <;> omega

theorem score_plain {l : List Card} (ne : l ≠ []) (h : bets l = 0) (len : l.length ≤ 7) :
    score l = (((l.map rank).sum : ℕ) : ℤ) - 20 := by
  have he : l.isEmpty = false := by simp [ne]
  unfold bets at h
  simp only [score,he,h]
  simp; omega

/-- On a column without wagers a single card gains at most ten points. -/
theorem plain_gain {l : List Card} {c : Card} (h : bets l = 0) (len : l.length ≤ 6)
    (pl : playable l c = true) : score (c::l) - score l ≤ 10 := by
  have r := rank_ten c
  by_cases ne : l = []
  · subst l
    have := single_nonpos c
    change score [c] - 0 ≤ 10; omega
  have pos : rank c ≠ 0 := by
    cases l with
    | nil => exact absurd rfl ne
    | cons a l =>
      intro z
      simp [playable,z] at pl
      simp [bets,pl] at h
  have hb : bets (c::l) = 0 := by
    unfold bets at h ⊢; rw [List.filter_cons_of_neg (by simpa using pos)]; exact h
  rw [score_plain ne h (by omega),score_plain (by simp) hb (by simp; omega)]
  simp; omega

/-- On a single wager a single card gains at most twenty points. -/
theorem wager_gain {w c : Card} (hw : rank w = 0) : score [c,w] - score [w] ≤ 20 := by
  have r := rank_ten c
  by_cases z : rank c = 0 <;> simp [score,hw,z]
  omega

/-- Two plays in a row gain at most ten more than the better single play. -/
theorem two_plays (b : Board) (live : b.stock ≠ []) (calm : Calm (b.cols b.actor))
    (m : Move) (t : Ply) (h : Hand) :
    gain b m + top h ((step b 2 t m).cols b.actor) ≤
      top (b.hand b.actor) (b.cols b.actor) + 10 := by
  have up := gain_top b live m
  rcases gain_cases b live m with ⟨s,pl,g,cols⟩|⟨g,cols⟩
  · rw [cols t]
    generalize b.hand b.actor s = c at *
    generalize he : b.cols b.actor = e at *
    have pos := top_nonneg (b.hand b.actor) e
    by_cases special : e (color c) = [] ∧ rank c = 0
    · have g' : gain b m = -40 := by
        rw [g,increment,special.1]; simp [score,special.2]
      have : top h (Function.update e (color c) (c :: e (color c))) ≤ 20 := by
        refine top_le fun d => ?_
        unfold worthOf; split
        · rename_i ok
          refine max_le (by omega) ?_
          unfold increment
          by_cases k : color d = color c
          · rw [k,Function.update_self,special.1]
            exact wager_gain special.2
          · rw [Function.update_of_ne k] at ok ⊢
            exact (plain_gain (calm _).1 (by have := (calm (color d)).2; omega) ok).trans (by omega)
        · omega
      omega
    · have : top h (Function.update e (color c) (c :: e (color c))) ≤ 10 := by
        refine top_le fun d => ?_
        unfold worthOf; split
        · rename_i ok
          refine max_le (by omega) ?_
          unfold increment
          by_cases k : color d = color c
          · rw [k,Function.update_self] at ok ⊢
            refine plain_gain ?_ ?_ ok
            · have z : rank c ≠ 0 := by
                intro z
                cases hl : e (color c) with
                | nil => exact special ⟨hl,z⟩
                | cons a l =>
                  have hb := (calm (color c)).1
                  rw [hl] at pl hb
                  simp [playable,z] at pl
                  simp [bets,pl] at hb
              have hb := (calm (color c)).1
              unfold bets at hb ⊢
              rw [List.filter_cons_of_neg (by simpa using z)]; exact hb
            · have := (calm (color c)).2; simp; omega
          · rw [Function.update_of_ne k] at ok ⊢
            exact plain_gain (calm _).1 (by have := (calm (color d)).2; omega) ok
        · omega
      omega
  · rw [g,cols t]
    have : top h (b.cols b.actor) ≤ 10 := by
      refine top_le fun d => ?_
      unfold worthOf; split
      · rename_i ok
        exact max_le (by omega) (plain_gain (calm _).1 (by have := (calm (color d)).2; omega) ok)
      · omega
    have := top_nonneg (b.hand b.actor) (b.cols b.actor)
    omega

theorem lead_step (b : Board) (t : Ply) (m : Move) :
    lead b.actor (step b 2 t m) = lead b.actor b + gain b m := by
  have : lead b.actor (step b 2 t m) = now b 0 m := rfl
  rw [this]; unfold gain; omega

theorem lead_other (b : Board) (t : Ply) (m : Move) :
    lead (!b.actor) (step b 2 t m) = lead (!b.actor) b - gain b m := by
  rw [lead_flip,lead_flip,lead_step]; omega

theorem idle_side (b : Board) (t : Ply) (m : Move) :
    (step b 2 t m).cols (!b.actor) = b.cols (!b.actor) ∧
    (step b 2 t m).hand (!b.actor) = b.hand (!b.actor) := by
  refine ⟨unchanged_other b t m,?_⟩
  have h : (!b.actor) ≠ b.actor := by cases b.actor <;> decide
  simp only [step]
  rw [Function.update_of_ne h]

/-- Against an opponent who takes the best play and then closes, opening a
color with c leaves at most this lead. -/
theorem open_cap (d : Board) (s : Bool → Starts) (n : ℕ) (hn : n+1 < 400) (x : Plan)
    (hc : Consistent d (turn (n+1)).val) (two : d.stock.length = 2) (v : ℤ)
    (cap : ∀ m, (gain (step d 2 (turn (n+1)) (select (view d s (n+1)))) m) ≤ v) :
    lead (!d.actor) (seatPlay (!d.actor) x select s (n+2) d) ≤
      lead (!d.actor) d - top (d.hand d.actor) (d.cols d.actor) + v := by
  have live : d.stock ≠ [] := by intro e; simp [e] at two
  have ne : d.actor ≠ !d.actor := by cases d.actor <;> decide
  rw [seat_go _ _ _ _ _ _ live,if_neg ne]
  have best := optimal d s _ hc live
  have hg := best_top live best
  have hl := lead_other d (turn (n+1)) (select (view d s (n+1)))
  have hc' := consistent_next hn hc (select (view d s (n+1)))
  have one := drawn_any d (turn (n+1)) _ best.2.1
  have ha : (step d 2 (turn (n+1)) (select (view d s (n+1)))).actor = !d.actor := rfl
  generalize select (view d s (n+1)) = m at *
  generalize step d 2 (turn (n+1)) m = e at *
  have h := answered x select closes_select s n e (by omega) hc' (by omega)
  have hm := cap (x (view e s n))
  unfold gain at hm
  rw [ha] at h hm
  omega

/-- Taking the best play and then closing keeps at least this lead. -/
theorem wait_floor (d : Board) (s : Bool → Starts) (n : ℕ) (hn : n+1 < 400) (y : Plan)
    (hc : Consistent d (turn (n+1)).val) (two : d.stock.length = 2)
    (calm : Calm (d.cols d.actor)) :
    lead (!d.actor) d - top (d.hand d.actor) (d.cols d.actor) - 10 +
        top (d.hand (!d.actor)) (d.cols (!d.actor)) ≤
      lead (!d.actor) (seatPlay (!d.actor) select y s (n+2) d) := by
  have live : d.stock ≠ [] := by intro e; simp [e] at two
  have ne : d.actor ≠ !d.actor := by cases d.actor <;> decide
  rw [seat_go _ _ _ _ _ _ live,if_neg ne]
  generalize y (view d s (n+1)) = m
  have hl := lead_other d (turn (n+1)) m
  have hc' := consistent_next hn hc m
  have pair := two_plays d live calm m (turn (n+1))
  have idle := idle_side d (turn (n+1)) m
  have stock : 1 ≤ (step d 2 (turn (n+1)) m).stock.length := by
    simp only [step]
    cases h : (resolve d m).source <;> simp [drawFrom,h,two]
  have top2 := stock_le d 2 (turn (n+1)) m
  have ha : (step d 2 (turn (n+1)) m).actor = !d.actor := rfl
  generalize step d 2 (turn (n+1)) m = e at *
  have live' : e.stock ≠ [] := by intro h; simp [h] at stock
  have best := optimal e s n hc' live'
  rw [seat_go _ _ _ _ _ _ live',if_pos ha]
  have hg := best_top live' best
  have hl' := lead_step e (turn n) (select (view e s n))
  have drop := drawn_any e (turn n) _ best.2.1
  have idle' := idle_side e (turn n) (select (view e s n))
  have hb : (step e 2 (turn n) (select (view e s n))).actor = d.actor := by
    change (!e.actor) = d.actor; rw [ha,Bool.not_not]
  have hcn : ∀ k, n = k+1 →
      Consistent (step e 2 (turn n) (select (view e s n))) (turn k).val := by
    rintro k rfl; exact consistent_next (by omega) hc' _
  generalize select (view e s n) = u at *
  generalize step e 2 (turn n) u = f at *
  rw [ha,idle.1,idle.2] at hg
  rw [ha] at hl'
  rw [ha,Bool.not_not] at idle'
  have done : lead (!d.actor) f - top (f.hand d.actor) (f.cols d.actor) ≤
      lead (!d.actor) (seatPlay (!d.actor) select y s n f) := by
    have pos := top_nonneg (f.hand d.actor) (f.cols d.actor)
    by_cases over : f.stock = []
    · unfold seatPlay; rw [empty_play f over]; omega
    cases n with
    | zero => change _ ≤ lead (!d.actor) f; omega
    | succ k =>
      have l1 : f.stock.length = 1 := by
        have := List.length_pos_iff.mpr over; omega
      have h := answered y select closes_select s k f (by omega) (hcn k rfl) l1
      have g := gain_top f over (y (view f s k))
      unfold gain at g
      rw [hb] at h g
      rw [flip_seat,lead_flip]
      rw [lead_flip]
      omega
  rw [idle'.1] at done
  have p2 := pair (f.hand d.actor)
  omega

/-- Opening versus discarding the same card with three stock cards left. -/
theorem late_open (b : Board) (s : Bool → Starts) (c : ℤ) (n : ℕ) (hn : n < 400)
    (j : Fin 8) (x y : Plan) (hc : Consistent b (turn n).val) (sg : Single b)
    (three : b.stock.length = 3)
    (fresh : b.cols b.actor (color (b.hand b.actor j)) = [])
    (calm : Calm (b.cols (!b.actor))) (L : ℤ)
    (single : score [b.hand b.actor j] ≤ -L)
    (double : ∀ d, color d = color (b.hand b.actor j) → playable [b.hand b.actor j] d = true →
      d ≠ b.hand b.actor j → d ∉ b.cols (!b.actor) (color (b.hand b.actor j)) →
      score [d,b.hand b.actor j] ≤ -L) :
    Signal.payoff b s c n ⟨j,true,none⟩ x select + (L-10) ≤
      Signal.payoff b s c n ⟨j,false,none⟩ select y := by
  have live : b.stock ≠ [] := by intro e; simp [e] at three
  have okA : legal b ⟨j,false,none⟩ = true := by simp [legal,live]
  have okB : legal b ⟨j,true,none⟩ = true := by simp [legal,live,fresh,playable]
  rw [payoff_seat,payoff_seat]
  have lA := lead_step b (turn n) ⟨j,false,none⟩
  have lB := lead_step b (turn n) ⟨j,true,none⟩
  rw [gain_dump okA (by simp)] at lA
  rw [gain_play okB rfl] at lB
  have inc : increment (b.cols b.actor) (b.hand b.actor j) = score [b.hand b.actor j] := by
    unfold increment; rw [fresh]; simp [score]
  dsimp only at lB
  rw [inc] at lB
  have iA := idle_side b (turn n) ⟨j,false,none⟩
  have iB := idle_side b (turn n) ⟨j,true,none⟩
  have sA := drawn_any b (turn n) ⟨j,false,none⟩ rfl
  have sB := drawn_any b (turn n) ⟨j,true,none⟩ rfl
  have hA : (step b 2 (turn n) ⟨j,false,none⟩).hand b.actor =
      Function.update (b.hand b.actor) j (b.stock.headD 0) := by
    simp only [step,resolve_fixed _ _ okA,drawFrom,Function.update_self]
  have hB : (step b 2 (turn n) ⟨j,true,none⟩).hand b.actor =
      Function.update (b.hand b.actor) j (b.stock.headD 0) := by
    simp only [step,resolve_fixed _ _ okB,drawFrom,Function.update_self]
  have cA : (step b 2 (turn n) ⟨j,false,none⟩).cols b.actor = b.cols b.actor := by
    simp [step,resolve_fixed _ _ okA]
  have cB : (step b 2 (turn n) ⟨j,true,none⟩).cols b.actor = Function.update (b.cols b.actor)
      (color (b.hand b.actor j)) [b.hand b.actor j] := by
    simp [step,resolve_fixed _ _ okB,fresh]
  have aA : (step b 2 (turn n) ⟨j,false,none⟩).actor = !b.actor := rfl
  have aB : (step b 2 (turn n) ⟨j,true,none⟩).actor = !b.actor := rfl
  have nA : ∀ m, n = m+1 →
      Consistent (step b 2 (turn n) ⟨j,false,none⟩) (turn m).val := by
    rintro m rfl; exact consistent_next hn hc _
  have nB : ∀ m, n = m+1 →
      Consistent (step b 2 (turn n) ⟨j,true,none⟩) (turn m).val := by
    rintro m rfl; exact consistent_next hn hc _
  generalize step b 2 (turn n) ⟨j,false,none⟩ = A at *
  generalize step b 2 (turn n) ⟨j,true,none⟩ = B at *
  have liveA : A.stock ≠ [] := by intro e; simp [e] at sA; omega
  have liveB : B.stock ≠ [] := by intro e; simp [e] at sB; omega
  have neg : b.actor ≠ !b.actor := by cases b.actor <;> decide
  match n with
  | 0 =>
    change c + lead b.actor B + (L-10) ≤ c + lead b.actor A
    omega
  | 1 =>
    rw [seat_go _ _ _ _ _ _ liveA,seat_go _ _ _ _ _ _ liveB,if_neg (by rw [aB]; exact neg.symm),
      if_neg (by rw [aA]; exact neg.symm)]
    change c + lead b.actor (step B 2 _ _) + (L-10) ≤ c + lead b.actor (step A 2 _ _)
    have o1 := lead_other A (turn 0) (y (view A s 0))
    have o2 := lead_other B (turn 0) (select (view B s 0))
    have g1 := gain_top A liveA (y (view A s 0))
    have g2 := best_top liveB (optimal B s 0 (nB 0 rfl) liveB)
    rw [aA,Bool.not_not] at o1
    rw [aB,Bool.not_not] at o2
    rw [aA,iA.1,iA.2] at g1
    rw [aB,iB.1,iB.2] at g2
    omega
  | m+2 =>
    have low := wait_floor A s m (by omega) y (nA _ rfl) (by omega)
      (by rw [aA,iA.1]; exact calm)
    have high := open_cap B s m (by omega) x (nB _ rfl) (by omega)
      (top (A.hand b.actor) (A.cols b.actor) - L - score [b.hand b.actor j]) ?_
    · rw [aA,Bool.not_not,iA.1,iA.2] at low
      rw [aB,Bool.not_not,iB.1,iB.2] at high
      omega
    · intro u
      have iC := idle_side B (turn (m+1)) (select (view B s (m+1)))
      have sC := drawn_any B (turn (m+1)) _ (optimal B s _ (nB _ rfl) liveB).2.1
      have aC : (step B 2 (turn (m+1)) (select (view B s (m+1)))).actor = b.actor := by
        change (!B.actor) = _; rw [aB,Bool.not_not]
      rw [aB,Bool.not_not] at iC
      generalize step B 2 (turn (m+1)) (select (view B s (m+1))) = C at *
      have liveC : C.stock ≠ [] := by intro e; simp [e] at sC; omega
      have pos := top_nonneg (A.hand b.actor) (A.cols b.actor)
      rcases gain_cases C liveC u with ⟨r,pl,g,_⟩|⟨g,_⟩
      · rw [g]
        rw [aC,iC.1,iC.2,cB] at pl ⊢
        have le := le_top (A.hand b.actor) (A.cols b.actor) r
        have card : ∀ k, Function.update (b.hand b.actor) j (b.stock.headD 0) r ∉
            b.cols (!b.actor) k := by
          intro k mem
          by_cases h : r = j
          · subst r
            rw [Function.update_self] at mem
            have one := sg (b.stock.headD 0)
            rw [parts b _ b.actor] at one
            have h1 : 1 ≤ OpenChoice.worth (ind (b.stock.headD 0)) b.stock := by
              apply worth_mem
              cases hs : b.stock with
              | nil => exact absurd hs live
              | cons a l => simp
            have h2 := (row_has mem).trans (Finset.single_le_sum
              (f := fun q => OpenChoice.rowsWorth (ind (b.stock.headD 0)) (b.cols q))
              (fun _ _ => Nat.zero_le _) (Finset.mem_univ (!b.actor)))
            change 1 ≤ OpenChoice.tableWorth _ _ at h2
            omega
          · rw [Function.update_of_ne h] at mem
            exact (sg.only (q := b.actor) (i := r) rfl).2.2.2 _ _ mem
        have other : Function.update (b.hand b.actor) j (b.stock.headD 0) r ≠ b.hand b.actor j := by
          by_cases h : r = j
          · subst r
            rw [Function.update_self]
            intro e
            apply (sg.only (q := b.actor) (i := j) rfl).2.1
            rw [← e]
            cases hs : b.stock with
            | nil => exact absurd hs live
            | cons a l => simp
          · rw [Function.update_of_ne h]; exact fun e => h (sg.inj _ e)
        rw [hB] at pl ⊢
        rw [hA,cA] at le
        rw [hA,cA]
        rw [hA,cA] at pos
        generalize Function.update (b.hand b.actor) j (b.stock.headD 0) r = d at *
        unfold increment
        by_cases k : color d = color (b.hand b.actor j)
        · rw [k,Function.update_self] at pl ⊢
          have := double d k pl other (card _)
          omega
        · rw [Function.update_of_ne k] at pl ⊢
          rw [worthOf,if_pos pl] at le
          have := (le_max_right _ _).trans le
          unfold increment at this
          omega
      · rw [g]; omega

open Absolute
variable {i : Info}

/-- Public test at an information set. The opponent's reply `select` and the
mover's plan `select` are fixed, so the bound holds for all hidden cards. -/
theorem late_open_info (hr : i.round = 2) (three : (proxy i).stock.length = 3) (j : Fin 8)
    (fresh : (proxy i).cols i.seat (color (i.hand j)) = [])
    (calm : Calm ((proxy i).cols (!i.seat))) (L : ℤ)
    (single : score [i.hand j] ≤ -L)
    (double : ∀ d, color d = color (i.hand j) → playable [i.hand j] d = true →
      d ≠ i.hand j → d ∉ (proxy i).cols (!i.seat) (color (i.hand j)) →
      score [d,i.hand j] ≤ -L) (w : World i) (x y : Plan) :
    Absolute.value w ⟨j,true,none⟩ x select + (L-10) ≤
      Absolute.value w ⟨j,false,none⟩ select y := by
  obtain ⟨hn,hc,_,ha,hh,sg⟩ := world_facts hr w
  have k := known hr w
  unfold Absolute.value
  rw [if_pos hr,if_pos hr]
  exact late_open w.b w.s w.c w.n hn j x y hc sg (by rw [← k.stock]; exact three)
    (by rw [hh,← k.cols,ha]; exact fresh) (by rw [← k.cols,ha]; exact calm) L
    (by rw [hh]; exact single) (by rw [hh,← k.cols,ha]; exact double)

end LostCities.Exchange
