import LostCities.Budget
import LostCities.Visit

/-! A single physical shuffle supports the five break-even witnesses.
The two seats alternate stock draws. The row player reserves seven cards,
then plays a legal sequence beginning with exactly 2t cards in the stock.
The first two rounds are scoreless. -/
namespace LostCities.Budget.Examples
open LastTurn Counts Finish

/-- Sorted first hand 0,1,8,9,10,11,23,24. At 10,9,7,5 turns before
the end the row player will draw 59,47,35,22 respectively. -/
def layout : Deal :=
  (Equiv.swap 2 8).trans ((Equiv.swap 3 9).trans ((Equiv.swap 4 10).trans
  ((Equiv.swap 5 11).trans ((Equiv.swap 6 23).trans ((Equiv.swap 7 24).trans
  ((Equiv.swap 40 59).trans ((Equiv.swap 42 47).trans
  ((Equiv.swap 46 35).trans (Equiv.swap 50 22)))))))))

def shuffle : Chance := fun _ => (layout,false)
def stock (q : ℕ) := (List.ofFn layout).drop (60 - 2*q)
def pocket : Hand := ![0,1,8,9,10,11,23,24]

abbrev Row := Fin 8 × Card

/-- List of (slot, expected card), in chronological order. -/
def script (j : Fin 6) : List Row :=
  match j.val with
  | 1 => [(3,9),(4,10),(5,11)]
  | 2 => [(3,9),(4,10),(5,11),(3,22),(6,23)]
  | 3 => [(0,0),(2,8),(3,9),(4,10),(5,11),(6,23),(0,35)]
  | 4 => [(0,0),(1,1),(2,8),(3,9),(4,10),(5,11),(6,23),(0,47),(2,35)]
  | 5 => [(0,0),(1,1),(2,8),(3,9),(4,10),(5,11),(6,23),(0,59),(1,47),(3,35)]
  | _ => []

def finishScore (j : Fin 6) : ℤ := ![0,7,6,8,12,2] j
abbrev Columns := Color → List Card
def blank : Columns := fun _ => []
def add (e : Columns) (c : Card) := Function.update e (color c) (c :: e (color c))

def check : List Row → Hand → Columns → Bool
  | [], _, _ => true
  | (i,c)::l, h, e =>
    i != 7 && h i == c && playable (e (color c)) c &&
      check l (Function.update h i ((stock (l.length+1)).headD 0)) (add e c)

def build : List Row → Columns → Columns
  | [], e => e
  | (_,c)::l, e => build l (add e c)

def count (e : Columns) := ∑ k, if e k = [] then 0 else 1
def total (e : Columns) := ∑ k, score (e k)

theorem schedule (j : Fin 6) :
    (script j).length = required j.val ∧ (script j).length ≤ 10 ∧
    (0 < j.val → 0 < (script j).length ∧ 0 < finishScore j) := by
  fin_cases j <;> decide

set_option maxRecDepth 4000 in
set_option maxHeartbeats 800000 in
private theorem verified (j : Fin 6) : check (script j) pocket blank = true := by
  fin_cases j <;> decide

set_option maxRecDepth 4000 in
private theorem scores (j : Fin 6) :
    count (build (script j) blank) = j.val ∧
    total (build (script j) blank) = finishScore j := by
  simp only [count,total,Color,Fin.sum_univ_succ]
  fin_cases j <;> decide

private theorem deal_hand : initialHand layout false = pocket := by
  let f := fun i : Fin 8 => layout ⟨i.val+0,by omega⟩
  have hf : (List.ofFn f).mergeSort = List.ofFn f := by
    apply List.mergeSort_eq_self
    apply List.pairwise_ofFn.mpr
    exact (by decide : ∀ i j : Fin 8, i < j → f i ≤ f j)
  funext i
  change ((List.ofFn f).mergeSort)[i.val]'(by simp) = _
  simp only [hf,List.getElem_ofFn]
  exact (by decide : ∀ j : Fin 8, f j = pocket j) i

theorem stock_length (q : ℕ) (h : q ≤ 22) : (stock q).length = 2*q := by
  simp [stock,Card]; omega

private theorem stock_tail (q : ℕ) (h : q+1 ≤ 22) :
    (stock (q+1)).tail.tail = stock q := by
  have tail (l : List Card) : l.tail = l.drop 1 := by cases l <;> rfl
  simp only [stock,tail,List.drop_drop]
  rw [show 60 - 2*(q+1) + 1 + 1 = 60 - 2*q by omega]

def move (j : Fin 6) (q : ℕ) : Move :=
  match (script j).reverse[q]? with
  | some a => ⟨a.1,true,none⟩
  | none => dump 7

def act (j : Fin 6) : Plan := fun i =>
  if i.round = 2 then move j ((42 - i.ply.val)/2) else dump 7

def rival : Plan := fun _ => dump 7
def clock (q : ℕ) := 356 + 2*q
def s (j : Fin 6) := setup (act j) rival shuffle

def mid (j : Fin 6) (q : ℕ) (b : Board) :=
  step b 2 (turn (clock q+1)) (move j q)

def later (j : Fin 6) (q : ℕ) (b : Board) :=
  step (mid j q b) 2 (turn (clock q)) (dump 7)

private theorem stock_move (j : Fin 6) (q : ℕ) : (move j q).source = none := by
  unfold move; split <;> rfl

private theorem earlier (j : Fin 6) : (pre (act j) rival shuffle).margin = 0 := by
  have unchanged (r : Round) (hr : r ≠ 2) (start : Bool → Starts)
      (n : ℕ) (b : Board) : (play (act j) rival r start n b).cols = b.cols := by
    induction n generalizing b with
    | zero => rfl
    | succ n ih =>
      rw [play]
      split
      · rfl
      dsimp only
      rw [ih]
      cases b.actor <;> simp [act,rival,hr,discard_cols]
  have eq (st : MatchState) (r : Round) (hr : r ≠ 2) :
      (nextRound (act j) rival shuffle st r).margin = st.margin := by
    simp [nextRound,points,unchanged r hr,deal,score]
  rw [pre,eq _ 1 (by decide),eq _ 0 (by decide)]
  rfl

/-- No constraint on the private card that replaced the discard in
slot seven. None of the five scripts uses that slot. -/
structure Slice (b : Board) (q : ℕ) (h : Hand) (e : Columns) : Prop where
  size : q ≤ 22
  deck : b.stock = stock q
  actor : b.actor = false
  own : ∀ i, i ≠ 7 → b.hand false i = h i
  cols : b.cols false = e

private theorem begin (j : Fin 6) :
    ∃ b, Visit (act j) rival shuffle (clock 22) b ∧ Slice b 22 pocket blank := by
  let b := beginFinal shuffle (pre (act j) rival shuffle)
  refine ⟨b,.first,by decide,rfl,?_,?_,rfl⟩
  · simp [b,beginFinal,earlier,deal,shuffle]
  · intro i _
    exact congrFun deal_hand i

variable {j : Fin 6} {q : ℕ} {b : Board} {h : Hand} {e : Columns}

private theorem first_eq (j : Fin 6) (z : Slice b (q+1) h e) (u : Bool → Starts) :
    chosen (act j) rival u (clock q + 1) b = move j q := by
  have hq := z.size
  have ht : (42 - (turn (clock q + 1)).val)/2 = q := by simp only [turn,clock]; omega
  simp only [chosen,z.actor,act,view,Bool.false_eq_true,↓reduceIte,ht]

private theorem midway (j : Fin 6) (z : Slice b (q+1) h e) :
    let a := mid j q b
    b.stock ≠ [] ∧ a.actor = true ∧ a.stock = b.stock.tail ∧ a.stock.length = 2*q+1 := by
  have he : b.stock.length = 2*(q+1) := z.deck ▸ stock_length _ z.size
  have m : (resolve b (move j q)).source = none := by
    unfold resolve; split
    · exact stock_move j q
    · rfl
  have ha : (mid j q b).actor = true := by change (!b.actor) = true; rw [z.actor]; rfl
  have hs : (mid j q b).stock = b.stock.tail := by simp [mid,step,m,drawFrom]
  refine ⟨List.length_pos_iff.mp (by omega),ha,hs,?_⟩
  rw [hs,List.length_tail,he]; omega

private theorem after_rival {h' : Hand} {e' : Columns} (z : Slice b (q+1) h e)
    (hh : ∀ i, i ≠ 7 → (mid j q b).hand false i = h' i)
    (hc : (mid j q b).cols false = e') :
    Slice (later j q b) q h' e' := by
  obtain ⟨_,ha,hs,hl⟩ := midway j z
  have live : (mid j q b).stock ≠ [] := List.length_pos_iff.mp (by omega)
  have hm : legal (mid j q b) (dump 7) = true := by simp [legal,dump,live]
  have hq := z.size
  refine ⟨by omega,?_,?_,?_,?_⟩
  · simp only [later,step,resolve_fixed _ _ hm,hs,z.deck,drawFrom]
    exact stock_tail q hq
  · change (!(mid j q b).actor) = false; rw [ha]; rfl
  · intro i hi
    simpa only [later,step,ha,Function.update_of_ne (by decide : false ≠ true)] using hh i hi
  · rw [later,discard_cols]; exact hc

private theorem paused (j : Fin 6) (z : Slice b (q+1) h e)
    (skip : (script j).length ≤ q) : Slice (later j q b) q h e := by
  have eq : move j q = dump 7 := by
    simp [move,List.getElem?_eq_none (show (script j).reverse.length ≤ q by simpa)]
  have live := (midway j z).1
  have hm : legal b (dump 7) = true := by simp [legal,dump,live]
  apply after_rival z
  · intro i hi
    simp only [mid,eq,step,resolve_fixed _ _ hm,z.actor,Function.update_self]
    rw [Function.update_of_ne (show i ≠ (dump 7).slot from hi)]
    exact z.own i hi
  · rw [mid,eq,discard_cols]; exact z.cols

private theorem reachable (j : Fin 6) (m : ℕ) (hm : 0 < m) (hmax : m ≤ 22)
    (skip : (script j).length ≤ m) :
    ∃ b, Visit (act j) rival shuffle (clock m) b ∧ Slice b m pocket blank := by
  induction hmax using Nat.decreasingInduction with
  | self => exact begin j
  | of_succ q hq ih =>
    obtain ⟨b,hv,z⟩ := ih (by omega) (by omega)
    obtain ⟨live,ha,hs,hl⟩ := midway j z
    have hb : b.stock.length = 2*(q+1) := z.deck ▸ stock_length _ z.size
    have hm' : (mid j q b).stock ≠ [] := List.length_pos_iff.mp (by omega)
    rw [show clock (q+1) = (clock q+1)+1 by unfold clock; omega] at hv
    have w := hv.more live (by unfold EndsHere; omega)
    unfold go at w
    rw [first_eq j z] at w
    change Visit _ _ _ _ (mid j q b) at w
    have v := w.more hm' (by unfold EndsHere clock; omega)
    have move_eq : chosen (act j) rival (s j) (clock q) (mid j q b) = dump 7 := by
      simp [chosen,ha,rival]
    unfold go at v
    unfold s at move_eq
    rw [move_eq] at v
    exact ⟨_,v,paused j z skip⟩

private theorem played {i : Fin 8} {c : Card} (z : Slice b (q+1) h e)
    (m : move j q = ⟨i,true,none⟩) (hi : i ≠ 7) (hh : h i = c)
    (hp : playable (e (color c)) c = true) :
    Slice (later j q b) q (Function.update h i ((stock (q+1)).headD 0)) (add e c) := by
  have hand : b.hand false i = c := (z.own i hi).trans hh
  have live := (midway j z).1
  have hm : legal b (move j q) = true := by
    simp [m,legal,z.actor,hand,z.cols,hp,live]
  apply after_rival z
  · intro u hu
    simp only [mid,step,resolve_fixed _ _ hm,z.actor,Function.update_self]
    simp only [m,drawFrom,z.deck,Function.update_apply]
    split
    · rfl
    · exact z.own u hu
  · simp only [mid,step,resolve_fixed _ _ hm,z.actor]
    simp only [m,hand,z.cols,↓reduceIte,Function.update_self,add]

private theorem advance (j : Fin 6) (z : Slice b (q+1) h e) :
    let f := play (act j) rival 2 (s j)
    let t := plays (act j) rival 2 (s j) false
    f (clock (q+1)) b = f (clock q) (later j q b) ∧
    t (clock (q+1)) b = t (clock q) (later j q b) + 1 := by
  obtain ⟨live,ha,_,hl⟩ := midway j z
  have hm : (mid j q b).stock ≠ [] := List.length_pos_iff.mp (by omega)
  have eq : go (act j) rival (s j) (clock q+1) b = mid j q b := by
    rw [go,first_eq j z]; rfl
  have eq' : go (act j) rival (s j) (clock q) (mid j q b) = later j q b := by
    rw [go,chosen,ha]; rfl
  have unfold_t (n : ℕ) (g : Board) (hn : g.stock ≠ []) :
      plays (act j) rival 2 (s j) false (n+1) g = (if g.actor = false then 1 else 0) +
        plays (act j) rival 2 (s j) false n (go (act j) rival (s j) n g) := by
    rw [plays,if_neg (by simp [hn])]; rfl
  dsimp only
  rw [show clock (q+1) = (clock q+1)+1 by unfold clock; omega]
  rw [unfold_play,if_neg (by simp [live]),eq,
    unfold_play,if_neg (by simp [hm]),eq',unfold_t _ _ live,eq,unfold_t _ _ hm,eq']
  simp [ha,z.actor,add_comm]

private theorem execute (j : Fin 6) (l : List Row)
    (z : Slice b l.length h e) (suffix : ∃ w, script j = w ++ l)
    (ok : check l h e = true) :
    (play (act j) rival 2 (s j) (clock l.length) b).cols false = build l e ∧
    plays (act j) rival 2 (s j) false (clock l.length) b = l.length := by
  induction l generalizing b h e with
  | nil =>
    have he : b.stock = [] := z.deck.trans
      (List.length_eq_zero_iff.mp (stock_length 0 (by decide)))
    unfold clock
    simp only [List.length_nil,Nat.mul_zero,Nat.add_zero]
    rw [play,plays,if_pos (by simp [he]),if_pos (by simp [he])]
    exact ⟨z.cols,rfl⟩
  | cons u l ih =>
    obtain ⟨i,c⟩ := u
    obtain ⟨w,hw⟩ := suffix
    have m : move j l.length = ⟨i,true,none⟩ := by
      have e : (script j).reverse[l.length]? = some (i,c) := by
        rw [hw,List.reverse_append,List.reverse_cons,List.append_assoc,
          List.getElem?_append_right (by simp)]
        simp
      rw [move,e]
    simp only [check,Bool.and_eq_true_iff,bne_iff_ne,beq_iff_eq] at ok
    obtain ⟨⟨⟨hi,hh⟩,hp⟩,rest⟩ := ok
    have z' := played z m hi hh hp
    have rem : ∃ v, script j = v ++ l := ⟨w ++ [(i,c)],by simp [hw]⟩
    obtain ⟨hc,ht⟩ := ih z' rem rest
    have hstep := advance j z
    dsimp only [List.length_cons] at hstep
    rw [List.length_cons,hstep.1,hstep.2,hc,ht]
    exact ⟨rfl,rfl⟩

/-- For every j = 1,...,5 the threshold is attained during a real
third round, with all draws from stock and positive net score. -/
theorem sharp (j : Fin 6) (hj : 0 < j.val) :
    ∃ b : Board, Visit (act j) rival shuffle (clock (required j.val)) b ∧
      b.actor = false ∧ b.stock.length = 2 * required j.val ∧ opened b false = 0 ∧
      plays (act j) rival 2 (s j) false (clock (required j.val)) b = required j.val ∧
      let d := play (act j) rival 2 (s j) (clock (required j.val)) b
      opened d false = j.val ∧ net b d false = finishScore j ∧ 0 < net b d false := by
  obtain ⟨hs,hmax,hpos⟩ := schedule j
  obtain ⟨hp,positive⟩ := hpos hj
  obtain ⟨b,hv,z⟩ := reachable j (script j).length hp (by omega) le_rfl
  obtain ⟨hc,ht⟩ := execute j (script j) z ⟨[],rfl⟩ (verified j)
  rw [← hs]
  refine ⟨b,hv,z.actor,by rw [z.deck,stock_length _ z.size],?_,ht,?_⟩
  · simp [opened,z.cols,blank]
  · dsimp only
    have he : ∀ k, b.cols false k = [] := by simp [z.cols,blank]
    simp only [opened,net,fresh,he,↓reduceIte,hc]
    have hz := scores j
    exact ⟨hz.1,hz.2,positive.trans_eq hz.2.symm⟩

end LostCities.Budget.Examples
