import LostCities.TwoStock
import LostCities.Visit

/-! A reachable exception to forcing stock at two cards. On the 43rd
ply, take a pile while placing the 4. Even against adversarial play this
secures four points more than any stock draw can guarantee. -/
noncomputable section
open scoped Classical
namespace LostCities.Finish.Pile
open LastTurn Counts

private theorem small (l : List Card) (h : l.length ≤ 2) : score l ≤ 0 := by
  have bound (xs : List Card) : (xs.map rank).sum ≤ 10 * xs.length := by
    induction xs with
    | nil => simp
    | cons c xs ih =>
      have : rank c ≤ 10 := by unfold rank; split <;> omega
      simp only [List.map_cons,List.sum_cons,List.length_cons]
      omega
  have h0 := bound l
  rw [score]
  split
  · exact le_rfl
  dsimp only
  rw [if_neg (show ¬ l.length ≥ 8 by omega),add_zero]
  exact mul_nonpos_of_nonpos_of_nonneg (by omega) (by omega)

private def Few (b : Board) (n : ℕ) := ∀ k, (b.cols true k).length ≤ n

private theorem points_le (b : Board) (n : ℕ) (h : Few b n) (hn : n ≤ 2) :
    points b true ≤ 0 :=
  Finset.sum_nonpos (fun k _ => small _ ((h k).trans hn))

private theorem pass (b : Board) (t : Ply) (a : Move) (ha : b.actor = true)
    (n : ℕ) (hc : Few b n) :
    (step b 2 t a).actor = false ∧ (step b 2 t a).hand false = b.hand false ∧
    (step b 2 t a).cols false = b.cols false ∧ Few (step b 2 t a) (n+1) ∧
    (step b 2 t a).stock.length ≤ b.stock.length ∧
    b.stock.length ≤ (step b 2 t a).stock.length + 1 := by
  refine ⟨by simp [step,ha],by simp [step,ha],?_,?_,?_⟩
  · simp only [step,ha]; split <;> simp
  · intro k
    simp only [step,ha]
    split
    · rw [Function.update_self,Function.update_apply]
      split
      · rename_i he
        rw [← he,List.length_cons]
        exact Nat.succ_le_succ (hc k)
      · exact (hc k).trans (Nat.le_succ _)
    · exact (hc k).trans (Nat.le_succ _)
  · simp only [step,drawFrom]
    cases (resolve b a).source <;> simp; omega

def follow : Plan := fun i => if i.ply = 44 then ⟨6,true,none⟩ else dump 0

private theorem after_second (b : Board) (ha : b.actor = true)
    (hs : b.stock.length ≤ 1) (hc : Few b 1) (s : Bool → Starts) (y : Plan) :
    let e := play follow y 2 s 355 b
    points b false ≤ points e false - points e true := by
  have done (q : Board) (h : Few q 2) (eq : q.cols false = b.cols false) :
      points b false ≤ points q false - points q true := by
    have he : points q false = points b false := by unfold points; rw [eq]
    have := points_le q 2 h le_rfl
    omega
  change points b false ≤ diff (play follow y 2 s (354+1) b)
  rw [unfold_play]
  split
  · have := points_le b 1 hc (by decide)
    unfold diff; omega
  let d := go follow y s 354 b
  obtain ⟨da,_,dc,hf,le,_⟩ := pass b (turn 354) (chosen follow y s 354 b) ha 1 hc
  change points b false ≤ diff (play follow y 2 s (353+1) d)
  rw [unfold_play]
  split
  · exact done d hf dc
  have hd : d.actor = false := da
  have hm : chosen follow y s 353 d = dump 0 := by
    simp [chosen,hd,follow,view,show turn 353 = 46 from rfl]
  unfold go
  rw [hm,empty_play _ (stock_empty d (le.trans hs) _ rfl _)]
  apply done
  · intro k
    rw [discard_cols]
    exact hf k
  · rw [discard_cols]; exact dc

def line : Plan := fun i =>
  if i.round = 2 ∧ i.ply = 0 then ⟨3,true,none⟩ else dump 7

def shuffle : Chance := fun _ => (Equiv.refl _,false)

private theorem tied : (pre line line shuffle).margin = 0 := by
  have frozen (r : Round) (hr : r ≠ 2) (s : Bool → Starts) (n : ℕ) (b : Board) :
      (play line line r s n b).cols = b.cols := by
    induction n generalizing b with
    | zero => rfl
    | succ n ih =>
      rw [play]
      split
      · rfl
      dsimp only
      rw [ih]
      simp only [ite_self,line,hr,false_and,↓reduceIte]
      exact discard_cols _ _ _ _
  have eq (q : MatchState) (r : Round) (hr : r ≠ 2) :
      (nextRound line line shuffle q r).margin = q.margin := by
    simp [nextRound,frozen r hr,deal,points,score]
  unfold pre
  rw [eq _ 1 (by decide),eq _ 0 (by decide)]
  rfl

private def cardOfSlot (j : Fin 8) : Card := ⟨j.val, by omega⟩

def base (k : Color) : List Card := if k = 0 then [3] else []

/-- Can be recognized by the player. Ranks 4 and 5 are still in hand.
The two other draw slots contain no card of this color. -/
def Position (b : Board) : Prop :=
  b.actor = false ∧ b.stock.length = 2 ∧ b.cols false = base ∧
  (∀ k, b.cols true k = []) ∧ (∃ k, b.pile k ≠ []) ∧
  (∀ i : Fin 8, i ≠ 3 → i ≠ 7 → b.hand false i = ⟨i.val,by omega⟩) ∧
  color (b.hand false 3) ≠ 0 ∧ color (b.hand false 7) ≠ 0

private def Inv (n : ℕ) (b : Board) : Prop :=
  Visit line line shuffle (400-n) b ∧
  b.actor = decide (n % 2 = 1) ∧ b.stock.length = 44-n ∧
  (∀ c ∈ b.stock, color c ≠ 0) ∧ b.cols false = base ∧
  (∀ k, b.cols true k = []) ∧
  (∀ i : Fin 8, i ≠ 3 → i ≠ 7 → b.hand false i = ⟨i.val,by omega⟩) ∧
  color (b.hand false 3) ≠ 0 ∧ (n ≥ 3 → color (b.hand false 7) ≠ 0) ∧
  (n ≥ 2 → ∃ k, b.pile k ≠ [])

private theorem stock_first (l : List Card) (hs : l ≠ []) (h : ∀ c ∈ l, color c ≠ 0) :
    color (l.headD 0) ≠ 0 ∧ ∀ c ∈ l.tail, color c ≠ 0 := by
  cases l with
  | nil => contradiction
  | cons a l => exact ⟨h a (List.mem_cons_self ..),fun c hc => h c (List.mem_cons_of_mem a hc)⟩

private theorem first : ∃ b, Inv 1 b := by
  let d : Deal := Equiv.refl _
  let b := deal d false (pre line line shuffle).past
  have hv : Visit line line shuffle (399+1) b := by
    have eq : beginFinal shuffle (pre line line shuffle) = b := by
      rw [beginFinal,tied,if_pos rfl]; rfl
    rw [← eq]; exact .first
  have hs : b.stock.length = 44 := by simp [b,deal,Card]
  have hstock : ∀ c ∈ b.stock, color c ≠ 0 := by
    intro c hc
    obtain ⟨j,hj,hc'⟩ := List.getElem_of_mem hc
    subst c
    simp only [b,deal,List.getElem_drop,List.getElem_ofFn,d,Equiv.refl_apply]
    intro eq
    have h := congrArg Fin.val eq
    simp only [color] at h
    omega
  have live : b.stock ≠ [] := by intro e; simp [e] at hs
  have hh (i : Fin 8) : b.hand false i = ⟨i.val,by omega⟩ := by
    let f : Fin 8 → Card := fun i => ⟨i.val,by omega⟩
    have sorted : (List.ofFn f).mergeSort = List.ofFn f := by
      apply List.mergeSort_eq_self
      exact List.pairwise_ofFn.mpr (by decide : ∀ i j, i < j → f i ≤ f j)
    change ((List.ofFn f).mergeSort)[i.val]'(by simp) = _
    simp only [sorted,List.getElem_ofFn]; rfl
  let m : Move := ⟨3,true,none⟩
  have more := hv.more live (by intro e; unfold EndsHere at e; omega)
  have hm : chosen line line (setup line line shuffle) 399 b = m := by
    simp only [chosen,ite_self,line,view,show turn 399 = 0 from rfl,m,true_and,↓reduceIte]
  unfold go at more
  rw [hm] at more
  have hb : b.actor = false := rfl
  have hc : b.cols = fun _ _ => [] := rfl
  have hl : legal b m = true := by simp [legal,m,hc,playable,live]
  obtain ⟨h3,ht⟩ := stock_first b.stock live hstock
  refine ⟨_,more,rfl,?_,?_,?_,?_,?_,?_,by omega,by omega⟩
  · simp [step,resolve_fixed _ _ hl,m,drawFrom,hs]
  · simpa only [step,resolve_fixed _ _ hl,m,drawFrom] using ht
  · funext k
    simp only [step,resolve_fixed _ _ hl,hb,m,hh,hc,↓reduceIte,
      Function.update_self,Function.update_apply,base]
    rfl
  · intro k
    simp [step,resolve_fixed _ _ hl,hb,m,hc]
  · intro i hi _
    simp [step,resolve_fixed _ _ hl,hb,m,hi,hh]
  · simpa only [step,resolve_fixed _ _ hl,hb,m,Function.update_self,drawFrom] using h3

private theorem advance (n : ℕ) (hn : 1 ≤ n) (hl : n < 42) (b : Board) (h : Inv n b) :
    ∃ d, Inv (n+1) d := by
  obtain ⟨hv,ha,hs,hstock,hb,hc,hh,h3,h7,_⟩ := h
  have live : b.stock ≠ [] := by intro e; simp [e] at hs; omega
  have ht : (turn (400-(n+1))).val = n := by simp only [turn]; omega
  have ne : turn (400-(n+1)) ≠ 0 := by
    intro e; rw [e] at ht; change 0 = n at ht; omega
  rw [show 400-n = 400-(n+1)+1 by omega] at hv
  have more := hv.more live (by intro e; unfold EndsHere at e; omega)
  let t := turn (400-(n+1))
  have hm : chosen line line (setup line line shuffle) (400-(n+1)) b = dump 7 := by
    simp only [chosen,ite_self,line,view,ne,and_false,↓reduceIte]
  unfold go at more
  rw [hm] at more
  have ok : legal b (dump 7) = true := by simp [legal,dump,live]
  have draw : (step b 2 t (dump 7)).hand false =
      if b.actor then b.hand false else Function.update (b.hand false) 7 (b.stock.headD 0) := by
    simp only [step,resolve_fixed _ _ ok,drawFrom]
    cases b.actor <;> simp [dump]
  obtain ⟨head,tail⟩ := stock_first b.stock live hstock
  refine ⟨_,more,?_,?_,?_,?_,?_,?_,?_,?_,?_⟩
  · change (!b.actor) = _
    rw [ha]; apply Bool.eq_iff_iff.mpr; simp; omega
  · simp only [step,resolve_fixed _ _ ok]
    simp [dump,drawFrom,hs]; omega
  · simp only [step,resolve_fixed _ _ ok]
    exact tail
  · rw [discard_cols,hb]
  · rw [discard_cols]; exact hc
  · intro i hi hj
    rw [draw]
    split <;> simp [hj,hh i hi hj]
  · rw [draw]
    split <;> simp [h3]
  · intro hge
    rw [draw]
    split
    · rename_i actor
      rw [ha,decide_eq_true_eq] at actor
      exact h7 (by omega)
    · simpa using head
  · intro _
    refine ⟨color (b.hand b.actor 7),?_⟩
    simp only [step,resolve_fixed _ _ ok]
    simp [dump]

theorem reachable : ∃ b, Visit line line shuffle 358 b ∧ Position b := by
  have inv (n : ℕ) (h : n ≤ 41) : ∃ b, Inv (n+1) b := by
    induction n with
    | zero => exact first
    | succ n ih =>
      obtain ⟨b,hb⟩ := ih (by omega)
      exact advance _ (by omega) (by omega) _ hb
  obtain ⟨b,hv,ha,hs,_,hb,hc,hh,h3,h7,hp⟩ := inv 41 le_rfl
  exact ⟨b,hv,ha,hs,hb,hc,hp (by decide),hh,h3,h7 (by decide)⟩

def liftFour (k : Color) : Move := ⟨5,true,some k⟩
def mid (k : Color) : List Card := if k = 0 then [5,3] else []
def closed (k : Color) : List Card := if k = 0 then [6,5,3] else []

private theorem score_closed : ∑ k, score (closed k) = -9 := by
  rw [Finset.sum_eq_single (0 : Color)]
  · decide
  · intro j _ hj; simp [closed,hj,score]
  · simp

private theorem two_plays (d : Board) (ha : d.actor = false) (hs : d.stock ≠ [])
    (hh : d.hand false 6 = 6) (hc : d.cols false = mid) :
    let e := step d 2 (turn 355) ⟨6,true,none⟩
    e.actor = true ∧ e.cols false = closed ∧ e.cols true = d.cols true ∧
    e.stock = d.stock.tail := by
  let m : Move := ⟨6,true,none⟩
  have hl : legal d m = true := by
    simp only [legal,m,ha,hh,hc]
    simp only [show playable (mid (color 6)) 6 = true from by decide]
    simp [hs]
  have eq : Function.update mid (color 6) (6 :: mid (color 6)) = closed := by
    funext i
    exact (by decide : ∀ j, Function.update mid (color 6) (6 :: mid (color 6)) j = closed j) i
  change (step d 2 (turn 355) m).actor = _ ∧ _
  simp only [step,show (⟨6,true,none⟩ : Move) = m from rfl,resolve_fixed d m hl,ha,hc]
  simp [m,drawFrom,hh,eq]

private theorem respond (d : Board) (ha : d.actor = true) (hs : d.stock.length = 2)
    (hc : d.cols false = mid) (hf : Few d 0) (hh : d.hand false 6 = 6)
    (s : Bool → Starts) (y : Plan) : -9 ≤ diff (play follow y 2 s 357 d) := by
  have live : d.stock ≠ [] := by intro e; simp [e] at hs
  rw [unfold_play,if_neg (by simp [live])]
  let q := go follow y s 356 d
  obtain ⟨ha',hh',hc',hf',le,ge⟩ :=
    pass d (turn 356) (chosen follow y s 356 d) ha 0 hf
  have live' : q.stock ≠ [] := by
    change d.stock.length ≤ q.stock.length + 1 at ge
    intro e; simp [e,hs] at ge
  have hq : q.actor = false := ha'
  have hm : chosen follow y s 355 q = ⟨6,true,none⟩ := by
    simp [chosen,hq,follow,view,show turn 355 = 44 from rfl]
  change -9 ≤ diff (play follow y 2 s (355+1) q)
  rw [unfold_play,if_neg (by simp [live'])]
  let e := go follow y s 355 q
  have e1 : e.actor = true ∧ e.cols false = closed ∧ e.cols true = q.cols true ∧
      e.stock = q.stock.tail := by
    unfold e go
    rw [hm]
    exact two_plays q hq live' (by rw [show q.hand false = d.hand false from hh',hh])
      (hc'.trans hc)
  obtain ⟨ea,ec,ef,es⟩ := e1
  have small_e : e.stock.length ≤ 1 := by
    change q.stock.length ≤ d.stock.length at le
    rw [es,List.length_tail]; omega
  have few : Few e 1 := by intro k; rw [ef]; exact hf' k
  have val : points e false = -9 := by unfold points; rw [ec,score_closed]
  exact val.ge.trans (after_second e ea small_e few s y)

theorem pile_guarantee (b : Board) (h : Position b) (k : Color) (hk : b.pile k ≠ [])
    (s : Bool → Starts) :
    legal b (liftFour k) = true ∧ ∀ y, -9 ≤ finalValue follow y s 0 357 b (liftFour k) := by
  obtain ⟨ha,hs,hc,hf,_,hh,_,_⟩ := h
  have h5 : b.hand false 5 = 5 := hh _ (by decide) (by decide)
  have h6 : b.hand false 6 = 6 := hh _ (by decide) (by decide)
  have hl : legal b (liftFour k) = true := by
    simp only [legal,liftFour,ha,h5,hc]
    simp only [show playable (base (color 5)) 5 = true from by decide]
    simp [hk]
  refine ⟨hl,fun y => ?_⟩
  let d := step b 2 (turn 357) (liftFour k)
  have ed : d.actor = true := by simp [d,step,ha]
  have es : d.stock.length = 2 := by
    simp only [d,step,resolve_fixed _ _ hl]; exact hs
  have ec : d.cols false = mid := by
    simp only [d,step,resolve_fixed _ _ hl,ha,hc]
    simp only [liftFour,↓reduceIte,Function.update_self,h5]
    funext i
    exact (by decide : ∀ j, Function.update base (color 5) (5 :: base (color 5)) j = mid j) i
  have ef : Few d 0 := by
    intro i
    simp only [d,step,resolve_fixed _ _ hl,ha]
    simp [liftFour,hf]
  have eh : d.hand false 6 = 6 := by
    simp only [d,step,resolve_fixed _ _ hl,ha]
    simp [liftFour,h6]
  unfold finalValue
  simp only [ha,zero_add]
  exact respond d ed es ec ef eh s y

private theorem ceiling (b : Board) (h : Position b) (a : Move) :
    now b 0 a ≤ -13 := by
  obtain ⟨ha,_,hc,hf,_,hh,h3,h7⟩ := h
  let d := step b 2 (time 0) a
  have zero : points d true = 0 := by
    have e : d.cols true = b.cols true := by
      simpa only [ha,Bool.not_false] using unchanged_other b (time 0) a
    simp [points,e,hf,score]
  have at0 : score (d.cols false 0) ≤ -13 := by
    have keep : score (base 0) ≤ -13 := by decide
    simp only [d,step,ha,hc]
    split
    · rw [Function.update_self,Function.update_apply]
      split
      · rename_i he
        let i := (resolve b a).slot
        have ne3 : i ≠ 3 := by intro e; exact h3 ((congrArg (fun j => color (b.hand false j)) e.symm).trans he.symm)
        have ne7 : i ≠ 7 := by intro e; exact h7 ((congrArg (fun j => color (b.hand false j)) e.symm).trans he.symm)
        rw [← he,hh i ne3 ne7]
        exact (by decide : ∀ j : Fin 8, j ≠ 7 → score (cardOfSlot j :: base 0) ≤ -13) i ne7
      · exact keep
    · rw [hc]; exact keep
  have other (k : Color) (hk : k ≠ 0) : score (d.cols false k) ≤ 0 := by
    apply small
    simp only [d,step,ha,hc]
    split
    · rw [Function.update_self,Function.update_apply]
      split
      · rename_i e; rw [← e]; simp [base,hk]
      · simp [base,hk]
    · simp [hc,base,hk]
  have le : points d false ≤ -13 := by
    calc
      _ ≤ ∑ k : Color, if k = 0 then (-13 : ℤ) else 0 := by
        apply Finset.sum_le_sum
        intro k _
        split
        · subst k; exact at0
        · exact other k (by assumption)
      _ = _ := by simp
  change points d b.actor - points d (!b.actor) ≤ _
  rw [ha,Bool.not_false,zero,sub_zero]
  exact le

private theorem deck (b : Board) (h : Position b) (a : Move) (hd : a.source = none)
    (x : Plan) (s : Bool → Starts) : finalValue x stop s 0 357 b a ≤ -13 := by
  let d := step b 2 (turn 357) a
  have ha := h.1
  have hd1 : d.stock.length = 1 := by
    have he : (resolve b a).source = none := by unfold resolve; split <;> simp [hd]
    simp [d,step,he,drawFrom,h.2.1]
  have actor : d.actor = true := by simp [d,step,ha]
  have cols : (play x stop 2 s 357 d).cols = d.cols := by
    rw [unfold_play]
    split
    · rfl
    have move : chosen x stop s 356 d = dump 0 := by simp [chosen,actor,stop,dump]
    unfold go
    rw [move,empty_play _ (stock_empty d hd1.le _ rfl _),discard_cols]
  change 0 + points (play x stop 2 s 357 d) b.actor -
    points (play x stop 2 s 357 d) (!b.actor) ≤ _
  simp only [points,cols,zero_add]
  exact ceiling b h a

/-- A single pile move and continuation beats the guarantee of every
stock move, even if the latter is followed by an arbitrary plan.
All comparisons use final score difference, in a real reachable position. -/
theorem strict_pile :
    ∃ b, Visit line line shuffle 358 b ∧ Position b ∧
    ∃ m, legal b m = true ∧ m.source ≠ none ∧
    ∀ a : Move, a.source = none → ∀ x y s,
      finalValue x stop s 0 357 b a + 4 ≤ finalValue follow y s 0 357 b m := by
  obtain ⟨b,hv,h⟩ := reachable
  obtain ⟨k,hk⟩ := h.2.2.2.2.1
  refine ⟨b,hv,h,liftFour k,(pile_guarantee b h k hk (setup line line shuffle)).1,by simp [liftFour],?_⟩
  intro a hd x y s
  have le := deck b h a hd x s
  have ge := (pile_guarantee b h k hk s).2 y
  omega

end LostCities.Finish.Pile
