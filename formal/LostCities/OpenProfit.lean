import LostCities.OpenDefense

/-! A profitable line which works regardless of opponent play, including
all legal combinations of pile pickups and stock draws. -/
namespace LostCities.OpenChoice
open LastTurn Counts

/-- A sufficient endgame pattern. In the concrete examples all eleven
cards across the opponent hand and stock are wagers, in arbitrary order.
The theorem needs only the weaker stock condition below. -/
structure Window (b : Board) : Prop where
  mover : b.actor = true
  stock : b.stock.length = 3
  openable : b.cols true 0 = []
  eight : b.hand true 1 = 9
  nine : b.hand true 2 = 10
  ten : b.hand true 3 = 11
  deck : ∀ c ∈ b.stock, small c ∧ mild c
  empty : ∀ k, b.cols false k = []
  hand : ∀ j, rank (b.hand false j) = 0
  reserve : 3 ≤ (b.pile 0).length
  safe : ∀ k c, c ∈ b.pile k → mild c
  target : ∀ c ∈ b.pile 0, small c
  top : ∀ k, k ≠ 0 → small ((b.pile k).headD 0)

theorem Window.limited {b : Board} (w : Window b) : Limited b :=
  ⟨fun j => wager_mild (w.hand j),w.safe,fun c hc => (w.deck c hc).2⟩

def takeZero (i : Fin 8) : Move := ⟨i,true,some 0⟩
def cashTen : Move := ⟨3,true,none⟩

theorem pickup (b : Board) (t : Ply) (i : Fin 8) (c : Card)
    (ha : b.actor = true) (hc : b.hand true i = c) (hz : color c = 0)
    (hv : playable (b.cols true 0) c = true) (hp : 0 < (b.pile 0).length)
    (lim : Limited b) (hs : b.stock ≠ []) :
    let d := step b 2 t (takeZero i)
    d.actor = false ∧ d.stock = b.stock ∧ d.pile = Function.update b.pile 0 (b.pile 0).tail ∧
    d.cols true = Function.update (b.cols true) 0 (c :: b.cols true 0) ∧
    (∀ j, j ≠ i → d.hand true j = b.hand true j) ∧
    d.cols false = b.cols false ∧ d.hand false = b.hand false ∧ Limited d := by
  have hl : legal b (takeZero i) = true := by
    simp [legal,takeZero,ha,hc,hz,hv,List.length_pos_iff.mp hp]
  have h := limited_step b (takeZero i) t lim hs
    (by rw [resolve_fixed _ _ hl]; simp [takeZero])
  refine ⟨?_,?_,?_,?_,?_,?_,?_,h⟩ <;> simp only [step,resolve_fixed _ _ hl] <;>
    simp [takeZero,ha,hc,hz,drawFrom]
  · rw [ha,Function.update_self]
  intro j hj
  exact Function.update_of_ne hj _ _

theorem opponent (b : Board) (m : Move) (t : Ply) (ha : b.actor = false)
    (lim : Limited b) (hs : b.stock ≠ []) :
    let d := step b 2 t m
    d.actor = true ∧ d.stock.length ≤ b.stock.length ∧ b.stock.length ≤ d.stock.length + 1 ∧
      (b.pile 0).length ≤ (d.pile 0).length + 1 ∧
      d.cols true = b.cols true ∧ d.hand true = b.hand true ∧ Limited d := by
  obtain ⟨lo,hi,piles⟩ := stock_and_pile b t m
  have h := limited_step b m t lim hs (by intro _; rw [ha]; exact lim.hand _)
  refine ⟨?_,lo,hi,piles,?_,?_,h⟩ <;> simp [step,ha]
  split <;> simp

theorem final_card (b : Board) (t : Ply)
    (ha : b.actor = true) (hc : b.hand true 3 = 11) (hv : b.cols true 0 = [10,9])
    (lim : Limited b) (hs : b.stock ≠ []) (le : b.stock.length ≤ 3) (g : Guard 2 b) :
    let d := step b 2 t cashTen
    d.cols true = Function.update (b.cols true) 0 [11,10,9] ∧
    Limited d ∧ mild (d.hand true 3) ∧ Guard (room d) d := by
  have hz : color 11 = 0 := rfl
  have p : playable [10,9] 11 = true := rfl
  have hl : legal b cashTen = true := by simp [legal,cashTen,ha,hc,hz,hv,p,hs]
  have h := limited_step b cashTen t lim hs (by rw [resolve_fixed _ _ hl]; simp [cashTen])
  refine ⟨?_,h,?_,?_⟩
  · simp only [step,resolve_fixed _ _ hl]
    simp [cashTen,ha,hc,hz,hv]
    rw [ha,Function.update_self]
  · have hd := draw_mild lim hl
    simp only [step,resolve_fixed _ _ hl]
    simpa [cashTen,ha] using hd
  · have he := unchanged_other b t cashTen
    rw [ha] at he
    have hle : room (step b 2 t cashTen) ≤ 2 := by
      simp only [room,step,resolve_fixed _ _ hl]
      simp [cashTen,ha,drawFrom]
      omega
    intro k
    rw [show (!true) = false from rfl] at he
    rw [he]
    exact relax g hle k

theorem first_draw {b : Board} (w : Window b) {d : Board}
    (deck : d.stock = b.stock) (piles : d.pile = Function.update b.pile 0 (b.pile 0).tail)
    (m : Move) : small ((drawFrom d m).headD 0) := by
  cases h : m.source with
  | none =>
    simp only [drawFrom,h,deck]
    apply (w.deck _ _).1
    have hw := w.stock
    cases he : b.stock with
    | nil => simp [he] at hw
    | cons c cs => simp
  | some i =>
    simp only [drawFrom,h,piles]
    by_cases hi : i = 0
    · subst i
      rw [Function.update_self]
      apply w.target
      apply List.mem_of_mem_tail
      have hp := w.reserve
      cases he : (b.pile 0).tail with
      | nil =>
        have := congrArg List.length he
        rw [List.length_tail,List.length_nil] at this
        omega
      | cons c cs => simp
    · rw [Function.update_of_ne hi]
      exact w.top _ hi

def runFive (n : ℕ) (b : Board) (a c : Move) :=
  let d := step b 2 (turn (n+4)) (takeZero 1)
  let e := step d 2 (turn (n+3)) a
  let f := step e 2 (turn (n+2)) (takeZero 2)
  let g := step f 2 (turn (n+1)) c
  step g 2 (turn n) cashTen

theorem five_safe (n : ℕ) (b : Board) (w : Window b) (a c : Move) :
    let d := step b 2 (turn (n+4)) (takeZero 1)
    let e := step d 2 (turn (n+3)) a
    let f := step e 2 (turn (n+2)) (takeZero 2)
    let g := step f 2 (turn (n+1)) c
    let z := runFive n b a c
    d.stock ≠ [] ∧ e.stock ≠ [] ∧ f.stock ≠ [] ∧ g.stock ≠ [] ∧
    z.cols true = Function.update (b.cols true) 0 [11,10,9] ∧
      Limited z ∧ mild (z.hand true 3) ∧ Guard (room z) z := by
  let d := step b 2 (turn (n+4)) (takeZero 1)
  let e := step d 2 (turn (n+3)) a
  let f := step e 2 (turn (n+2)) (takeZero 2)
  let g := step f 2 (turn (n+1)) c
  have reserve := w.reserve
  have hb := w.stock
  obtain ⟨da,ds,dp,dc,dh,dr,dw,dl⟩ := pickup b (turn (n+4)) 1 9 w.mover w.eight rfl
    (by rw [w.openable]; rfl) (by omega) w.limited (by intro h; simp [h] at hb)
  have ld : d.stock ≠ [] := by rw [show d.stock = b.stock from ds]; intro h; simp [h] at hb
  obtain ⟨tiny,hand⟩ := first_reply d a (turn (n+3)) da
    (by intro k; rw [dr,w.empty]) (by intro j; rw [dw,w.hand]) (first_draw w ds dp _)
  obtain ⟨ea,es,et,ep,ec,eh,el⟩ := opponent d a (turn (n+3)) da dl ld
  have stocke : 2 ≤ e.stock.length ∧ e.stock.length ≤ 3 := by
    change d.stock = b.stock at ds
    change d.stock.length ≤ e.stock.length + 1 at et
    change e.stock.length ≤ d.stock.length at es
    rw [ds,hb] at es et
    omega
  have pile : 0 < (e.pile 0).length := by
    change (d.pile 0).length ≤ (e.pile 0).length + 1 at ep
    rw [dp,Function.update_self,List.length_tail] at ep
    omega
  have live : e.stock ≠ [] := List.length_pos_iff.mp (by omega)
  have col : e.cols true 0 = [9] := by rw [ec,dc,Function.update_self,w.openable]
  have have9 : e.hand true 2 = 10 := by rw [eh,dh 2 (by decide),w.nine]
  obtain ⟨fa,fs,_,fc,fh,fr,fw,fl⟩ := pickup e (turn (n+2)) 2 10 ea have9 rfl
    (by rw [col]; rfl) pile el live
  have livef : f.stock ≠ [] := by rw [fs]; exact live
  have guard := second_reply f c (turn (n+1)) fa fl
    (by intro k; rw [fr]; exact tiny k) (by intro j; rw [fw]; exact hand j)
  obtain ⟨ga,gs,gt,_,gc,gh,gl⟩ := opponent f c (turn (n+1)) fa fl livef
  change f.stock.length ≤ g.stock.length + 1 at gt
  change g.stock.length ≤ f.stock.length at gs
  rw [fs] at gt gs
  have have10 : g.hand true 3 = 11 := by
    rw [gh,fh 3 (by decide),eh,dh 3 (by decide),w.ten]
  have done : g.cols true 0 = [10,9] := by rw [gc,fc,Function.update_self,col]
  obtain ⟨eq,rest⟩ := final_card g (turn n) ga have10 done gl
    (List.length_pos_iff.mp (by omega)) (by omega) guard
  have hg : g.stock ≠ [] := List.length_pos_iff.mp (by omega)
  refine ⟨ld,live,livef,hg,eq.trans ?_,rest⟩
  rw [gc,fc,ec,dc,Function.update_idem,Function.update_idem]

theorem five_play (n : ℕ) (hn : n+4 < 400) (s : Bool → Starts) (y : Plan)
    (b : Board) (w : Window b) :
    ∃ a c, play y (build n) 2 s (n+5) b = play y (build n) 2 s n (runFive n b a c) := by
  let d := step b 2 (turn (n+4)) (takeZero 1)
  let a := chosen y (build n) s (n+3) d
  let e := step d 2 (turn (n+3)) a
  let f := step e 2 (turn (n+2)) (takeZero 2)
  let c := chosen y (build n) s (n+1) f
  let g := step f 2 (turn (n+1)) c
  have act : e.actor = true := by change (!!b.actor) = true; rw [w.mover]; rfl
  have act' : g.actor = true := by change (!!e.actor) = true; rw [act]; rfl
  obtain ⟨hd,he,hf,hg,_⟩ := five_safe n b w a c
  have hb : b.stock ≠ [] := by intro e; have h := w.stock; simp [e] at h
  have nonempty {l : List Card} (h : l ≠ []) : l.isEmpty ≠ true := by simp [h]
  have first : go y (build n) s (n+4) b = d := by
    unfold go chosen
    rw [if_pos w.mover]
    simp only [build,view,↓reduceIte]
    rfl
  have second : go y (build n) s (n+2) e = f := by
    unfold go chosen
    rw [if_pos act]
    simp only [build,view,turn_ne (show n+2 < n+4 by omega) hn,↓reduceIte]
    rfl
  have third : go y (build n) s n g = runFive n b a c := by
    unfold go chosen
    rw [if_pos act']
    simp only [build,view,turn_ne (show n < n+4 by omega) hn,
      turn_ne (show n < n+2 by omega) (by omega),↓reduceIte]
    rfl
  refine ⟨a,c,?_⟩
  rw [unfold_play,if_neg (nonempty hb),first,unfold_play,if_neg (nonempty hd)]
  change play _ _ _ _ (n+3) e = _
  rw [unfold_play,if_neg (nonempty he),second,unfold_play,if_neg (nonempty hf)]
  change play _ _ _ _ (n+1) g = _
  rw [unfold_play,if_neg (nonempty hg),third]

/-- Uniform lower bound against every plan, including arbitrary prolongation
attempts. The same fixed script works in every state matching the pattern. -/
theorem profitable (n : ℕ) (hn : n+4 < 400) (s : Bool → Starts) (y : Plan)
    (b : Board) (w : Window b) :
    lead b + 7 ≤ result s (n+5) b (build n) y ∧
    opened (play y (build n) 2 s (n+5) b) true = opened b true + 1 := by
  obtain ⟨a,c,eq⟩ := five_play n hn s y b w
  obtain ⟨_,_,_,_,hz,lim,own,guard⟩ := five_safe n b w a c
  let z := runFive n b a c
  obtain ⟨other,columns⟩ := cleanup n hn s y z n le_rfl lim own guard
  let endBoard := play y (build n) 2 s n z
  have hc : endBoard.cols true = Function.update (b.cols true) 0 [11,10,9] := columns.trans hz
  have his : points b false = 0 := by simp [points,w.empty,score]
  have mine : points endBoard true - points b true = 7 := by
    unfold points
    rw [← Finset.sum_sub_distrib,Finset.sum_eq_single (0 : Color),hc,Function.update_self,w.openable]
    · rfl
    · intro k _ hk
      rw [hc,Function.update_of_ne hk,sub_self]
    · simp
  unfold result
  rw [eq]
  constructor
  · change points b true - points b false + 7 ≤ points endBoard true - points endBoard false
    change points endBoard false ≤ 0 at other
    omega
  · have one : 1 = ∑ k : Color, (if k = 0 then 1 else 0 : ℕ) := by simp
    change opened endBoard true = _
    rw [opened,opened,one,← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro k _
    rw [hc]
    by_cases hk : k = 0
    · subst k; simp [w.openable]
    · simp [hk]

/-- Pure saddle of the continuation. The lower-bound strategy uses only
the clock. The reply witnessing the upper bound only discards. -/
theorem saddle (n : ℕ) (hn : n+4 < 400) (s : Bool → Starts) (b : Board) (w : Window b)
    (hl : ∀ i, locked (b.cols true i)) :
    (∀ y, lead b + 7 ≤ result s (n+5) b (build n) y) ∧
    (∀ x, result s (n+5) b x stop ≤ lead b + 7) ∧
    result s (n+5) b (build n) stop = lead b + 7 := by
  have lo (y : Plan) := (profitable n hn s y b w).1
  have hi (x : Plan) : result s (n+5) b x stop ≤ lead b + 7 :=
    (stock_upper b s x (n+4) w.mover w.stock hl).trans
      (add_le_add_right (allowance_bounds b _).2 _)
  exact ⟨lo,hi,le_antisymm (hi _) (lo _)⟩

end LostCities.OpenChoice
