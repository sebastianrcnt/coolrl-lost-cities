import LostCities.WagerStock
import LostCities.Visit

/-! Physical deals reaching every pair of stock size 5..8 and old
expedition count 0..4 in the final round. The first four moves by the
row player use the tens of colors 1..4. Exactly the first k are placed.
The last stock draw by that player supplies the missing ten in color 0. -/
noncomputable section
namespace LostCities.WagerStock.Example
open LastTurn Counts Finish
open OpenChoice (locked)

def layout (D : ℕ) : Deal :=
  (Equiv.swap 3 7).trans ((Equiv.swap 3 59).trans ((Equiv.swap 4 23).trans
  ((Equiv.swap 5 35).trans ((Equiv.swap 6 47).trans
  ((Equiv.swap 8 ⟨16+D%2,by omega⟩).trans ((Equiv.swap 9 ⟨18+D%2,by omega⟩).trans
  ((Equiv.swap 10 ⟨20+D%2,by omega⟩).trans (Equiv.swap 11 ⟨58-D,by omega⟩))))))))

def initial : Hand := ![0,1,2,7,23,35,47,59]
def reserved : Hand := ![0,1,2,7,8,9,10,11]

private theorem deal_hand (D : ℕ) (lo : 5 ≤ D) (hi : D ≤ 8) :
    initialHand (layout D) false = initial := by
  let f := fun i : Fin 8 => layout D ⟨i.val+0,by omega⟩
  have eq : f = initial := by
    funext i
    change layout D ⟨i.val+0,by omega⟩ = initial i
    interval_cases D <;> fin_cases i <;> rfl
  have sort : (List.ofFn f).mergeSort = List.ofFn f := by
    rw [eq]
    apply List.mergeSort_eq_self
    apply List.pairwise_ofFn.mpr
    decide
  funext i
  change ((List.ofFn f).mergeSort)[i.val]'(by simp) = _
  simp only [sort,List.getElem_ofFn]
  exact congrFun eq i

def sample (D : ℕ) : Chance := fun _ => (layout D,decide (D%2=1))

def slot (t : ℕ) (ht : t < 8) : Fin 8 := ⟨4+t/2,by omega⟩
def move (D k t : ℕ) : Move :=
  if h : t%2 = D%2 ∧ t < 8 then ⟨slot t h.2,decide (t/2 < k),none⟩ else dump 7

def plan (D k : ℕ) : Plan := fun u =>
  if u.round = 2 then move D k u.ply.val else dump 7

def earlier (D k : ℕ) := pre (plan D k) (plan D k) (sample D)

private theorem tied (D k : ℕ) : (earlier D k).margin = 0 := by
  have cols (r : Round) (hr : r ≠ 2) (s : Bool → Starts) (n : ℕ) (b : Board) :
      (play (plan D k) (plan D k) r s n b).cols = b.cols := by
    induction n generalizing b with
    | zero => rfl
    | succ n ih =>
      rw [play]
      split
      · rfl
      · dsimp only
        rw [ih]
        simp only [ite_self,plan,hr,↓reduceIte,discard_cols]
  have eq (r : Round) (hr : r ≠ 2) (s : MatchState) :
      (nextRound (plan D k) (plan D k) (sample D) s r).margin = s.margin := by
    simp [nextRound,points,cols r hr,deal,score]
  unfold earlier pre
  rw [eq 1 (by decide),eq 0 (by decide)]
  rfl

def board (D k : ℕ) : ℕ → Board
  | 0 => deal (layout D) (decide (D%2=1)) (earlier D k).past
  | t+1 => step (board D k t) 2 ⟨t%400,Nat.mod_lt _ (by decide)⟩ (move D k t)

private theorem source (D k t : ℕ) :
    (resolve (board D k t) (move D k t)).source = none := by
  unfold resolve move
  split <;> split <;> rfl

theorem clock (D k t : ℕ) :
    (board D k t).actor = decide (t%2 ≠ D%2) ∧
    (board D k t).stock = (List.ofFn (layout D)).drop (16+t) := by
  induction t with
  | zero =>
    refine ⟨?_,rfl⟩
    change decide (D%2=1) = decide (0%2 ≠ D%2)
    apply Bool.eq_iff_iff.mpr
    simp; omega
  | succ t ih =>
    simp only [board,step,ih.1,source,drawFrom,ih.2,Option.isSome_none,Bool.false_eq_true,
      ↓reduceIte,List.tail_drop,Nat.add_assoc]
    apply And.intro _ trivial
    apply Bool.eq_iff_iff.mpr
    simp
    omega

theorem deck_length (D k t : ℕ) : (board D k t).stock.length = 44-t := by
  rw [(clock D k t).2,List.length_drop,List.length_ofFn]
  omega

theorem live (D k t : ℕ) (h : t < 44) : (board D k t).stock ≠ [] := by
  apply List.length_pos_iff.mp
  rw [deck_length]; omega

theorem drawn (D k t : ℕ) (h : t < 44) :
    (board D k t).stock.headD 0 = layout D ⟨16+t,by omega⟩ := by
  rw [(clock D k t).2]
  have e : 16+t < (List.ofFn (layout D)).length := by rw [List.length_ofFn]; omega
  rw [List.headD_eq_head?_getD,List.head?_drop,List.getElem?_eq_getElem e,List.getElem_ofFn]
  rfl


private theorem untouched (D k t u : ℕ) (j : Fin 8) (start : u ≤ t)
    (avoid : ∀ v, u ≤ v → v < t → v%2 = D%2 → (move D k v).slot ≠ j) :
    (board D k t).hand false j = (board D k u).hand false j := by
  induction t with
  | zero => rw [show u = 0 by omega]
  | succ t ih =>
    by_cases last : u = t+1
    · rw [last]
    have hj : (board D k (t+1)).hand false j = (board D k t).hand false j := by
      have slot : (resolve (board D k t) (move D k t)).slot = (move D k t).slot :=
        by unfold resolve; split <;> rfl
      simp only [board,step,slot,(clock D k t).1]
      by_cases h : t%2 = D%2
      · simp [h,Function.update_of_ne (Ne.symm (avoid t (by omega) (by omega) h))]
      · simp [h]
    exact hj.trans (ih (by omega) (fun v hv h => avoid v hv (by omega)))

private theorem take (D k t : ℕ) (j : Fin 8) (act : t%2 = D%2)
    (ht : t < 44) (hs : (move D k t).slot = j) :
    (board D k (t+1)).hand false j = layout D ⟨16+t,by omega⟩ := by
  have act' : (board D k t).actor = false := by simp [(clock D k t).1,act]
  have eq : (resolve (board D k t) (move D k t)).slot = j := by
    unfold resolve; split <;> exact hs
  rw [board]
  simp only [step,eq,source,act',drawFrom,Function.update_self,drawn D k t ht]

private theorem table1 : ∀ i : Fin 9, 5 ≤ i.val → ∀ u : Fin 8, 3 < u.val → u.val < 7 →
      layout i.val ⟨16 + (i.val%2 + 2*(u.val-4)),by omega⟩ = reserved u := by decide

private theorem table2 : ∀ i : Fin 9, 5 ≤ i.val →
    layout i.val ⟨16 + (42-i.val),by omega⟩ = reserved 7 := by decide

private theorem layoutDraw (D : ℕ) (lo : 5 ≤ D) (_hi : D ≤ 8)
    (j : Fin 8) (small : ¬ j.val ≤ 3) (last : j ≠ 7) :
    layout D ⟨16 + (D%2 + 2*(j.val-4)), by omega⟩ = reserved j := by
  exact table1 ⟨D,by omega⟩ lo j (by omega) (by omega)

theorem pocket (D k : ℕ) (lo : 5 ≤ D) (hi : D ≤ 8) :
    (board D k (44-D)).hand false = reserved := by
  funext j
  by_cases small : j.val ≤ 3
  · have eq : (board D k (44-D)).hand false j = initialHand (layout D) false j := by
      apply untouched D k (44-D) 0 j (by omega)
      intro v _ _ _ e
      have bad := congrArg Fin.val e
      unfold move at bad
      split at bad <;> simp only [slot,dump] at bad <;> omega
    exact eq.trans ((congrFun (deal_hand D lo hi) j).trans
      ((by decide : ∀ i : Fin 8, i.val ≤ 3 → initial i = reserved i) j small))
  by_cases last : j = 7
  · subst j
    let t := 42-D
    have time : t%2 = D%2 := by unfold t; omega
    have hs : (move D k t).slot = 7 := by
      rw [move,dif_neg (by unfold t; omega)]; rfl
    have eq := untouched D k (44-D) (t+1) 7 (by unfold t; omega)
      (by intro v h1 h2 h3; unfold t at h1; omega)
    refine eq.trans ((take D k t 7 time (by unfold t; omega) hs).trans ?_)
    exact table2 ⟨D,by omega⟩ lo
  · let t := D%2 + 2*(j.val-4)
    have time : t%2 = D%2 := by unfold t; omega
    have ht : t < 8 := by unfold t; omega
    have hs : (move D k t).slot = j := by
      rw [move,dif_pos ⟨time,ht⟩]; apply Fin.ext; simp only [slot]; unfold t; omega
    have eq : (board D k (44-D)).hand false j = (board D k (t+1)).hand false j := by
      apply untouched D k (44-D) (t+1) j (by omega)
      intro v h1 h2 h3 e
      have bad := congrArg Fin.val e
      unfold move at bad
      unfold t at h1
      split at bad <;> simp only [slot,dump] at bad <;> omega
    refine eq.trans ((take D k t j time (by omega) hs).trans ?_)
    unfold t
    exact layoutDraw D lo hi j small last


def ten (i : Color) : Card := ⟨12*i.val+11,by omega⟩

def cols (D k t : ℕ) (i : Color) : List Card :=
  if 0 < i.val ∧ i.val ≤ k ∧ i.val ≤ (t+1-D%2)/2 then [ten i] else []

private theorem picked (D k t : ℕ) (lo : 5 ≤ D) (hi : D ≤ 8)
    (ht : t < 8) (act : t%2 = D%2) :
    (board D k t).hand false (slot t ht) = ten ⟨t/2 + 1, by omega⟩ := by
  have eq : (board D k t).hand false (slot t ht) = initialHand (layout D) false (slot t ht) := by
    apply untouched D k t 0 _ (by omega)
    intro v _ hv h e
    rw [move,dif_pos ⟨h,by omega⟩] at e
    have bad := congrArg Fin.val e
    simp only [slot] at bad; omega
  have table : initial (slot t ht) = ten ⟨t/2+1,by omega⟩ := by
    interval_cases t <;> rfl
  exact eq.trans ((congrFun (deal_hand D lo hi) _).trans table)

private theorem ten_info (i : Color) : color (ten i) = i ∧ rank (ten i) = 10 := by
  exact (by decide : ∀ j : Color, color (ten j) = j ∧ rank (ten j) = 10) i

private theorem places (D k t : ℕ) :
    (move D k t).place = true ↔ t%2 = D%2 ∧ t < 8 ∧ t/2 < k := by
  rw [move]; split <;> simp [dump] <;> omega

theorem row (D k t : ℕ) (lo : 5 ≤ D) (hi : D ≤ 8) (ht : t ≤ 40) :
    (board D k t).cols false = cols D k t ∧ (board D k t).cols true = fun _ => [] := by
  induction t with
  | zero =>
    refine ⟨?_,rfl⟩
    funext i
    change [] = cols D k 0 i
    unfold cols
    split <;> first | rfl | omega
  | succ t ih =>
    obtain ⟨mine,other⟩ := ih (by omega)
    rw [board]
    by_cases put : (move D k t).place = true
    · obtain ⟨act,early,lt⟩ := (places D k t).mp put
      let i : Color := ⟨t/2+1,by omega⟩
      have eq : (board D k t).actor = false := by simp [(clock D k t).1,act]
      have card : (board D k t).hand false (move D k t).slot = ten i := by
        rw [move,dif_pos ⟨act,early⟩]
        exact picked D k t lo hi early act
      have old : cols D k t i = [] := by unfold cols i; simp only; split <;> first | rfl | omega
      have src : (move D k t).source = none := by unfold move; split <;> rfl
      have ok : legal (board D k t) (move D k t) = true := by
        simp [legal,eq,mine,src,card,(ten_info i).1,old,playable,live D k t (by omega)]
      simp only [step,resolve_fixed _ _ ok,eq,put,card,(ten_info i).1,↓reduceIte,
        Function.update_self,Function.update_of_ne (by decide : true ≠ false),mine,other,
        old,and_true]
      funext j
      rw [Function.update_apply]
      by_cases e : j = i
      · subst j
        rw [if_pos rfl]
        unfold cols i
        simp only
        split <;> first | rfl | omega
      · have ne : j.val ≠ t/2+1 := Fin.val_ne_of_ne e
        rw [if_neg e]
        unfold cols
        split_ifs <;> first | rfl | omega
    · have dump : (resolve (board D k t) (move D k t)).place = false := by
        unfold resolve; split <;> simp [put]
      simp only [step,dump,Bool.false_eq_true,↓reduceIte,mine,other,and_true]
      rw [places] at put
      funext j
      unfold cols
      split_ifs <;> first | rfl | omega

theorem reachable (D k t : ℕ) (ht : t ≤ 41) :
    Visit (plan D k) (plan D k) (sample D) (400-t) (board D k t) := by
  induction t with
  | zero =>
    have eq : beginFinal (sample D) (pre (plan D k) (plan D k) (sample D)) = board D k 0 := by
      change beginFinal (sample D) (earlier D k) = _
      rw [beginFinal,tied,if_pos rfl]
      rfl
    rw [← eq]
    exact .first
  | succ t ih =>
    have h := ih (by omega)
    rw [show 400-t = (400-(t+1))+1 by omega] at h
    have len := deck_length D k t
    have more := h.more (live D k t (by omega)) (by intro e;unfold EndsHere at e;omega)
    have time : turn (400 - (t+1)) = (⟨t % 400,Nat.mod_lt _ (by decide)⟩ : Ply) := by
      unfold turn; congr 2;omega
    have he : (turn (400 - (t+1))).val = t := by
      rw [time]; exact Nat.mod_eq_of_lt (by omega)
    have choice : ∀ s, chosen (plan D k) (plan D k) s (400-(t+1)) (board D k t) =
        move D k t := by intro s; simp only [chosen,view,plan,he,ite_self,↓reduceIte]
    unfold go at more
    rw [choice,time] at more
    exact more


theorem pile_count (D k t : ℕ) : t ≤ Sequence.piles (board D k t) + 8 := by
  induction t with
  | zero => omega
  | succ t ih =>
    by_cases early : t < 8
    · omega
    have act : move D k t = dump 7 := by rw [move,dif_neg (by omega)]
    let b := board D k t
    let i := color (b.hand b.actor 7)
    have eq : (board D k (t+1)).pile =
        Function.update b.pile i (b.hand b.actor 7 :: b.pile i) := by
      rw [board,act]
      have fixed : resolve b (dump 7) = dump 7 := by unfold resolve; split <;> rfl
      change (step b 2 _ (dump 7)).pile = _
      simp only [step,fixed]
      rfl
    have ht (j : Color) : ((board D k (t+1)).pile j).length =
        (b.pile j).length + (if j = i then 1 else 0) := by
      rw [eq]
      by_cases e : j = i
      · subst j; simp
      · simp [e]
    have delta : Sequence.piles (board D k (t+1)) = Sequence.piles b + 1 := by
      simp only [Sequence.piles,ht,Finset.sum_add_distrib]
      simp
    rw [delta]
    unfold b; omega

theorem terminal (D k : ℕ) (lo : 5 ≤ D) (hi : D ≤ 8) (hk : k ≤ 4) :
    let b := board D k (44-D)
    b.actor = false ∧ b.stock.length = D ∧ D-1 ≤ Sequence.piles b ∧
    b.cols false 0 = [] ∧ opened b false = k ∧
    (∀ j, locked (b.cols false j)) ∧ (∀ j, locked (b.cols true j)) := by
  obtain ⟨mine,other⟩ := row D k (44-D) lo hi (by omega)
  dsimp only
  refine ⟨?_,?_,?_,?_,?_,?_,?_⟩
  · rw [(clock D k _).1]; simp; omega
  · rw [deck_length]; omega
  · have := pile_count D k (44-D); omega
  · rw [mine]; simp [cols]
  · unfold opened
    rw [mine]
    have card (j : Color) : (if cols D k (44-D) j = [] then 0 else 1 : ℕ) =
        if 0 < j.val ∧ j.val ≤ k then 1 else 0 := by
      have all : j.val ≤ (44-D+1-D%2)/2 := by omega
      unfold cols
      split_ifs <;> first | rfl | contradiction | omega
    simp_rw [card]
    simp only [Color,Fin.sum_univ_succ]
    interval_cases k <;> decide
  · intro j
    rw [mine,cols]
    split
    · exact OpenChoice.ten_locked _ _ (ten_info j).2
    · exact fun _ _ => rfl
  · rw [other]; exact fun _ _ _ => rfl


open Sequence
open FourStock (Guarantees)

def script : ℕ → Script
  | 5 => [(0,0),(4,8),(5,9),(6,10),(7,11)]
  | 6 => [(0,0),(1,1),(4,8),(5,9),(6,10),(7,11)]
  | 7 => [(0,0),(1,1),(3,7),(4,8),(5,9),(6,10),(7,11)]
  | 8 => [(0,0),(1,1),(2,2),(3,7),(4,8),(5,9),(6,10),(7,11)]
  | _ => []

private theorem pack (D : ℕ) (lo : 5 ≤ D) (hi : D ≤ 8) :
    ((script D).map Prod.fst).Nodup ∧
    (∀ e ∈ script D, reserved e.1 = e.2) ∧
    (∀ e ∈ script D, color e.2 = 0) ∧
    ((script D).map Prod.snd).map rank = schedule D := by
  interval_cases D <;> simp [script] <;> decide

theorem reserve (D k : ℕ) (lo : 5 ≤ D) (hi : D ≤ 8) (hk : k ≤ 4) :
    Reserved (board D k (44-D)) false 0 D (script D) := by
  obtain ⟨distinct,hand,col,ranks⟩ := pack D lo hi
  refine ⟨(terminal D k lo hi hk).2.2.2.1,distinct,?_,col,ranks⟩
  rw [pocket D k lo hi]
  exact hand

/-- All twenty combinations occur in legal play. For the row player's
own score, every optimal guarantee opens another expedition with a wager.
The conclusion concerns the continuation, not its probability in equilibrium. -/
theorem reachable_optimum (D k : ℕ) (lo : 5 ≤ D) (hi : D ≤ 8) (hk : k ≤ 4) :
    ∃ (π : Plan) (ω : Chance) (n : ℕ) (b : Board),
      Visit π π ω (n+1) b ∧ 350 ≤ n ∧ b.actor = false ∧
      b.stock.length = D ∧ opened b false = k ∧
      (let s := setup π π ω
       IsGreatest {v : ℤ | ∃ σ, Guarantees false σ s (n+1) b v} (Budget.ceiling D) ∧
       ∀ σ : Plan, Guarantees false σ s (n+1) b (Budget.ceiling D) →
         let m := σ (view b s n)
         let a := b.hand false m.slot
         legal b m = true ∧ m.place = true ∧ m.source ≠ none ∧
         b.cols false (color a) = [] ∧ rank a = 0) := by
  let b := board D k (44-D)
  let π := plan D k
  let s := setup π π (sample D)
  let n := 355+D
  have reached : Visit π π (sample D) (n+1) b := by
    rw [show n+1 = 400-(44-D) by unfold n; omega]
    exact reachable D k _ (by omega)
  obtain ⟨hn,hc⟩ := visit_inv reached
  obtain ⟨ha,hd,ht,_,count,frozen,_⟩ := terminal D k lo hi hk
  have gain := exact_gain false s (n+1) b D lo hi hn ha hc hd ht
    (by unfold n; omega) frozen 0 (script D) (reserve D k lo hi hk)
  refine ⟨π,sample D,n,b,reached,by unfold n; omega,ha,hd,count,gain.1,?_⟩
  intro σ hv
  exact WagerStock.first false σ s n b D lo hi ha hd frozen _ hv (threshold_bounds lo hi).2

end LostCities.WagerStock.Example
