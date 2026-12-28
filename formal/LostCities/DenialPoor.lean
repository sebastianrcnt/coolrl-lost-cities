import LostCities.DenialSwap

/-! When both high cards remain in stock, a rival who draws one
cannot place it before the row player exhausts the remaining stock. -/
noncomputable section
namespace LostCities.Denial.Hidden
open LastTurn Finish Sequence Counts Budget
open OpenChoice (Extend)

private def weight (c : Card) : ℕ := (if c = 22 then 1 else 0) + (if c = 23 then 1 else 0)
private def blocked (b : Board) : Prop := ∀ i, weight (b.hand true i) = 0

private theorem physical (b : Board) (stock : b.stock = [22,23])
    (total : OpenChoice.total weight b = 2) : blocked b := by
  have pile : OpenChoice.worth weight b.stock = 2 := by rw [stock]; rfl
  unfold OpenChoice.total OpenChoice.handsWorth at total
  rw [Fintype.sum_bool,pile] at total
  intro i
  have le : weight (b.hand true i) ≤ OpenChoice.handWorth weight (b.hand true) :=
    Finset.single_le_sum (f := fun j => weight (b.hand true j)) (fun _ _ => Nat.zero_le _)
      (Finset.mem_univ i)
  omega

private theorem frozen (b : Board) (t : Ply) (m : Move) (actor : b.actor = true)
    (live : b.stock ≠ []) (held : blocked b) (col : b.cols true 1 = [21,12]) :
    (step b 2 t m).cols true 1 = [21,12] := by
  have ok := (Bool.and_eq_true_iff.mp (resolve_legal b m live)).1
  simp only [step,actor]
  split
  · rename_i place
    have impossible : ∀ c : Card, color c = 1 → playable [21,12] c = true → weight c ≠ 0 :=
      by decide
    by_cases eq : color (b.hand true (resolve b m).slot) = 1
    · simp [actor,place,eq,col] at ok
      exact (impossible _ eq ok (held _)).elim
    · rw [Function.update_self,Function.update_of_ne (Ne.symm eq),col]
  · exact col

private theorem keep_pair (b : Board) (t : Ply) (m : Move) (hd : b.stock.length ≤ 2)
    (two : (step b 2 t m).stock.length = 2) :
    (step b 2 t m).stock = b.stock := by
  simp only [step] at two ⊢
  split
  · rfl
  · rename_i source
    cases e : (resolve b m).source with
    | some _ => simp [e] at source
    | none => simp [e,drawFrom] at two; omega

private theorem actor_preserves (b : Board) (t : Ply) (m : Move) (ha : b.actor = false) :
    (step b 2 t m).hand true = b.hand true ∧ (step b 2 t m).cols true = b.cols true := by
  refine ⟨by simp [step,ha],?_⟩
  have eq := unchanged_other b t m
  rw [ha] at eq
  exact eq

private def Clears (x : Plan) : Prop := ∀ i : Info, 44 ≤ i.ply.val → (x i).source = none

private theorem fast_clears : Clears fast := by
  intro i hi
  simp [fast,line,show i.ply.val ≠ 42 by omega,dump]

private theorem slow_clears : Clears slow := by
  intro i hi
  simp [slow,line,show i.ply.val ≠ 42 by omega,dump,put,draw]
  split <;> rfl

private theorem last (x y : Plan) (n : ℕ) (d : Board) (ht : 44 ≤ (turn n).val)
    (actor : d.actor = false) (hx : Clears x) (deck : d.stock.length ≤ 1) :
    (play x y 2 sp (n+1) d).cols true = d.cols true := by
  rw [unfold_play]
  split
  · rfl
  · have source : (chosen x y sp n d).source = none := by
      rw [chosen,if_neg (by simp [actor])]
      exact hx _ ht
    have empty : (go x y sp n d).stock = [] := stock_empty _ deck _ source _
    rw [empty_play _ empty]
    exact (actor_preserves _ _ _ actor).2


theorem alter_cols (b : Board) : (alter b).cols = b.cols := rfl
theorem alter_piles (b : Board) : piles (alter b) = piles b := rfl
theorem alter_actor (b : Board) : (alter b).actor = b.actor := rfl
theorem poor_actor : poor.actor = false := (alter_actor rich).trans rich_ok.actor
theorem poor_cols : poor.cols true = theirs := by rw [poor,alter_cols,rich_ok.col]
theorem poor_deck : poor.stock.length = 2 := by rw [stock_pair.2]; rfl
theorem poor_hc : Consistent poor 42 := (visit_inv poor_seen).2
theorem poor_supply : 4 ≤ supply poor := by
  have good := rich_ok.plenty
  unfold supply at *
  rw [poor_deck,poor,alter_piles]
  rw [rich_ok.deck] at good
  exact good

private theorem poor_total : OpenChoice.total weight poor = 2 := by
  rw [OpenChoice.visit_total weight poor_seen]
  simp [weight,Finset.sum_add_distrib]

private theorem keep_column (x y : Plan) (hx : Clears x) :
    (play x y 2 sp 358 poor).cols true 1 = [21,12] := by
  let d := go x y sp 357 poor
  let e := go x y sp 356 d
  let f := go x y sp 355 e
  let g := go x y sp 354 f
  have hp : poor.stock ≠ [] := by rw [stock_pair.2]; simp
  have da : d.actor = true := by simp [d,go,step,poor_actor]
  have ea : e.actor = false := by simp [e,go,step,da]
  have fa : f.actor = true := by simp [f,go,step,ea]
  have ga : g.actor = false := by simp [g,go,step,fa]
  have drow := actor_preserves poor (turn 357) (chosen x y sp 357 poor) poor_actor
  have bd : blocked d := by
    intro j
    unfold d go; rw [drow.1]; exact physical _ stock_pair.2 poor_total _
  have dc : d.cols true 1 = [21,12] := by unfold d go; rw [drow.2,poor_cols]; rfl
  have dl : d.stock.length = 1 ∨ d.stock.length = 2 := by
    unfold d go
    cases hs : (resolve poor (chosen x y sp 357 poor)).source <;>
      simp [step,hs,drawFrom,poor_deck]
  have live : d.stock ≠ [] := by intro h; simp [h] at dl
  have ec : e.cols true 1 = [21,12] := frozen d _ _ da live bd dc
  have el : e.stock.length ≤ 2 := by
    unfold e go
    cases hs : (resolve d (chosen x y sp 356 d)).source <;>
      simp [step,hs,drawFrom] <;> omega
  rw [unfold_play,if_neg (by simp [hp])]
  change (play x y 2 sp 357 d).cols true 1 = _
  rw [unfold_play,if_neg (by simp [live])]
  change (play x y 2 sp 356 e).cols true 1 = _
  by_cases small : e.stock.length ≤ 1
  · rw [last _ _ 355 _ (by decide) ea hx small,ec]
  have two : e.stock.length = 2 := by omega
  have ep := keep_pair d (turn 356) (chosen x y sp 356 d) (by omega) two
  change e.stock = d.stock at ep
  have dTwo : d.stock.length = 2 := by rw [← ep]; exact two
  have dp : d.stock = poor.stock :=
    keep_pair poor (turn 357) (chosen x y sp 357 poor) poor_deck.le dTwo
  have total : OpenChoice.total weight e = 2 :=
    (OpenChoice.step_total weight d _ _ _ live).trans
      ((OpenChoice.step_total weight poor _ _ _ hp).trans poor_total)
  have be : blocked e := physical e (ep.trans (dp.trans stock_pair.2)) total
  have frow := actor_preserves e (turn 355) (chosen x y sp 355 e) ea
  have bf : blocked f := by
    intro j; unfold f go; rw [frow.1]; exact be _
  have fc : f.cols true 1 = [21,12] := by unfold f go; rw [frow.2,ec]
  have src : (chosen x y sp 355 e).source = none := by
    rw [chosen,if_neg (by simp [ea])]
    exact hx _ (show 44 ≤ (turn 355).val by decide)
  have stock : f.stock.length = 1 := by
    have hr : (resolve e (chosen x y sp 355 e)).source = none := by
      unfold resolve; split <;> simp [src]
    simp [f,go,step,hr,drawFrom,two]
  have fe : f.stock ≠ [] := by intro h; simp [h] at stock
  have gc : g.cols true 1 = [21,12] := frozen f _ _ fa fe bf fc
  have gl : g.stock.length ≤ 1 := by
    unfold g go
    cases hs : (resolve f (chosen x y sp 354 f)).source <;> simp [step,hs,drawFrom,stock]
  have ne : e.stock ≠ [] := by intro h; simp [h] at two
  rw [unfold_play,if_neg (by simp [ne])]
  change (play x y 2 sp 355 f).cols true 1 = _
  rw [unfold_play,if_neg (by simp [fe])]
  change (play x y 2 sp 354 g).cols true 1 = _
  rw [last _ _ 353 _ (by decide) ga hx gl,gc]


theorem poor_visible : Visible poor := by
  have sameHand (b : Board) : (alter b).hand false = b.hand false := by
    funext i; simp [alter,alterHand]
  refine ⟨poor_actor,poor_deck,poor_supply,poor_hc,?_,poor_cols,?_,?_⟩
  · rw [poor,alter_cols,rich_ok.row]
  · rw [poor,sameHand,rich_ok.r9]
  · rw [poor,sameHand,rich_ok.r10]

private theorem no_growth (x y : Plan) (hx : Clears x)
    (ht : plays x y 2 sp true 358 poor ≤ 2) :
    points (play x y 2 sp 358 poor) true ≤ -24 := by
  have term (i : Color) :
      score ((play x y 2 sp 358 poor).cols true i) ≤ if i = 1 then -24 else 0 := by
    by_cases eq : i = 1
    · subst i; rw [keep_column _ _ hx]; decide
    · rw [if_neg eq]
      have e := FourStock.extension x y sp true 358 poor i
      rw [poor_cols,theirs,if_neg eq] at e
      exact (show ∀ l, Extend 2 [] l → score l ≤ 0 from
        fun _ he => OpenChoice.two_bound (fun _ _ => rfl) he) _ (e.mono ht)
  have le := Finset.sum_le_sum (s := Finset.univ) (fun i _ => term i)
  simpa [points] using le

theorem poor_lower (y : Plan) : 22 ≤ diff poor sp fast y ∧ 31 ≤ diff poor sp slow y := by
  have fastN := replies false fast y sp 358 poor (by decide) poor_hc [(7,11)]
    (by rw [if_pos poor_actor]; exact follows _ _ _ (fun _ _ => rfl))
  have slowN := replies false slow y sp 358 poor (by decide) poor_hc [(6,10),(7,11)]
    (by rw [if_pos poor_actor]; exact follows _ _ _ (fun _ _ => rfl))
  simp [poor_actor,poor_deck] at fastN slowN
  have fg := no_growth fast y fast_clears (by omega)
  have sg := no_growth slow y slow_clears slowN
  have fo := (fast_visible poor poor_visible sp y).1
  have so := (slow_visible poor poor_visible sp y).1
  unfold diff own
  omega

private theorem stopped (x : Plan) (s : Bool → Starts) (n : ℕ) (b : Board) :
    (play x stop 2 s n b).cols true = b.cols true := by
  induction n generalizing b with
  | zero => rfl
  | succ n ih =>
    rw [unfold_play]
    split
    · rfl
    rw [ih]
    unfold go
    cases e : b.actor with
    | false => exact (actor_preserves b _ _ e).2
    | true =>
      have eq : chosen x stop s n b = dump 0 := by simp [chosen,e,stop,dump]
      rw [eq,discard_cols]

theorem poor_stop (x : Plan) : points (play x stop 2 sp 358 poor) true = -24 := by
  rw [points,stopped,poor_cols]; simp only [Color,Fin.sum_univ_succ]; decide

private theorem stop_races (x : Plan) : Racing false x stop := by
  intro i hi
  cases e : i.seat <;> simp [e,stop] at hi ⊢

theorem same_delay (x : Plan) : delay poor sp x ↔ delay rich sr x := by
  rw [delay_visible _ poor_visible,delay_iff _ rich_ok,← same_view]
  have eq := (resolve_public poor sp 357 poor_hc (x (view rich sr 357))).symm
  rw [← same_view,resolve_public rich sr 357 rich_ok.history] at eq
  rw [eq]

theorem poor_upper (x : Plan) : diff poor sp x stop ≤ if delay rich sr x then 31 else 22 := by
  rw [diff,poor_stop]
  split
  · have := (racing_limit poor poor_visible sp x stop (stop_races x)).1
    omega
  rename_i no
  have deny := mt (same_delay x).mp no
  have len : (after poor sp x).stock.length = 1 := by
    by_cases src : (resolve poor (x (view poor sp 357))).source = none
    · simp [after,step,src,drawFrom,poor_deck]
    · exact (deny ((delay_visible poor poor_visible sp x).mpr src)).elim
  have act : (after poor sp x).actor = true := by simp [after,step,poor_actor]
  have cap := race_clock x stop 2 sp false 357 (after poor sp x) (stop_races x)
    (by intro e; simp [e] at len)
  rw [len,if_neg (by simp [act])] at cap
  have total : plays x stop 2 sp false 358 poor ≤ 1 := by
    rw [plays,if_neg (by simp [stock_pair.2])]
    change (if poor.actor = false then 1 else 0) +
      plays x stop 2 sp false 357 (go x stop sp 357 poor) ≤ 1
    have eq : go x stop sp 357 poor = after poor sp x := by simp [go,chosen,poor_actor,after]
    rw [eq,if_pos poor_actor]
    omega
  have := row_short _ _ _ _ _ poor_visible.row total
  unfold own; omega

end LostCities.Denial.Hidden
