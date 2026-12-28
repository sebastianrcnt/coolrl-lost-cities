import LostCities.OpenProfit
import LostCities.Visit

/-! One actual shuffle works for every k. Before the third-round decision
there are exactly 41 stock draws. Nothing depends on hitting the ply limit. -/
noncomputable section
namespace LostCities.OpenChoice.Example
open LastTurn Counts Finish

def order : List Card :=
  [0,1,2,12,13,24,25,56,8,9,10,11,
   21,33,45,57,6,22,7,23,15,16,17,34,
   18,35,19,20,27,46,28,47,29,30,31,58,
   32,59,39,40,41,42,43,44,51,52,53,54,
   3,4,5,14,26,36,48,55,37,38,49,50]

theorem order_length : order.length = 60 := rfl
theorem distinct : order.Nodup := by decide

def shuffle : Deal := by
  let f : Card → Card := fun i => order.get (Fin.cast order_length.symm i)
  have h : Function.Injective f := by
    intro i j he
    exact Fin.ext (congrArg (@Fin.val order.length) (distinct.get_inj_iff.mp he))
  exact Equiv.ofBijective f ((Fintype.bijective_iff_injective_and_card f).mpr ⟨h,rfl⟩)

theorem stock_order : List.ofFn shuffle = order := by
  apply List.ext_getElem
  · rw [List.length_ofFn,order_length]
  intro i hi hi'
  rw [List.getElem_ofFn]
  rfl

theorem sorted (p : Bool) (i : Fin 8) :
    initialHand shuffle p i = shuffle ⟨i.val + (if p then 8 else 0),by split <;> omega⟩ := by
  let f := fun j : Fin 8 => shuffle ⟨j.val + (if p then 8 else 0),by split <;> omega⟩
  have eq : (List.ofFn f).mergeSort = List.ofFn f := by
    apply List.mergeSort_eq_self
    apply List.pairwise_ofFn.mpr
    cases p <;> decide
  change ((List.ofFn f).mergeSort)[i.val]'_ = _
  simp only [eq,List.getElem_ofFn]; rfl

def sample : Chance := fun _ => (shuffle,false)

def spot (i : Color) : Fin 8 := ⟨3+i.val,by omega⟩

def high (i : Color) : Card := ⟨12*i.val+11,by omega⟩

theorem high_properties (i : Color) : color (high i) = i ∧ rank (high i) = 10 := by
  exact (by decide : ∀ j : Color, color (high j) = j ∧ rank (high j) = 10) i

def mid (i : Color) : Card := ⟨12*i.val+10,by omega⟩
def low (i : Color) : Card := ⟨12*i.val+9,by omega⟩

theorem first_low (i : Color) (hi : 0 < i.val) :
    initialHand shuffle true (spot i) = low i := by
  rw [sorted]
  fin_cases i <;> first | rfl | simp at hi

theorem stock_mild (i : Card) (h : 16 ≤ i.val) : mild (shuffle i) := by
  unfold mild ceiling
  exact (by decide : ∀ j : Card, 16 ≤ j.val →
    rank (shuffle j) ≤ if color (shuffle j) = 0 then 6 else 10) i h

/-- On the first 3k turns seat true builds 8-9-10 in each successive
color 1..k. A stock draw refills the same hand slot. All other moves
discard slot 7 and take stock. Color 0 is left untouched. -/
def prefixMove (k t : ℕ) : Move :=
  if h : t%2 = 1 ∧ t/6 < k ∧ t/6 < 4 then
    ⟨spot ⟨t/6+1,by omega⟩,true,none⟩ else dump 7

def prefixPlan (k : ℕ) : Plan := fun u =>
  if u.round = 2 then prefixMove k u.ply.val else dump 7

def earlier (k : ℕ) := pre (prefixPlan k) (prefixPlan k) sample

theorem tied (k : ℕ) : (earlier k).margin = 0 := by
  have cols (r : Round) (hr : r ≠ 2) (s : Bool → Starts) (n : ℕ) (b : Board) :
      (play (prefixPlan k) (prefixPlan k) r s n b).cols = b.cols := by
    induction n generalizing b with
    | zero => rfl
    | succ n ih =>
      rw [play]
      split
      · rfl
      · dsimp only
        rw [ih]
        simp only [ite_self,prefixPlan,hr,↓reduceIte,discard_cols]
  have eq (r : Round) (hr : r ≠ 2) (s : MatchState) :
      (nextRound (prefixPlan k) (prefixPlan k) sample s r).margin = s.margin := by
    simp [nextRound,points,cols r hr,deal,score]
  unfold earlier pre
  rw [eq 1 (by decide),eq 0 (by decide)]
  rfl

def board (k : ℕ) : ℕ → Board
  | 0 => deal shuffle false (earlier k).past
  | t+1 => step (board k t) 2 ⟨t%400,Nat.mod_lt _ (by decide)⟩ (prefixMove k t)

theorem clock (k t : ℕ) :
    (board k t).actor = decide (t%2 = 1) ∧
    (board k t).stock = order.drop (16+t) := by
  induction t with
  | zero => simp only [board,deal,stock_order]; exact ⟨rfl,trivial⟩
  | succ t ih =>
    have hd : (resolve (board k t) (prefixMove k t)).source = none := by
      unfold resolve prefixMove
      split <;> split <;> rfl
    simp only [board,step,ih.1,hd,drawFrom,ih.2,Option.isSome_none,Bool.false_eq_true,
      ↓reduceIte,List.tail_drop,Nat.add_assoc]
    apply And.intro _ trivial
    apply Bool.eq_iff_iff.mpr
    simp
    omega

theorem deck_length (k t : ℕ) : (board k t).stock.length = 44-t := by
  rw [(clock k t).2,List.length_drop,order_length]
  omega

theorem live (k t : ℕ) (h : t < 44) : (board k t).stock ≠ [] := by
  apply List.length_pos_iff.mp
  rw [deck_length]; omega

theorem drawn (k t : ℕ) (h : t < 44) :
    (board k t).stock.headD 0 = shuffle ⟨16+t,by omega⟩ := by
  rw [(clock k t).2]
  have e : 16+t < order.length := by rw [order_length]; omega
  rw [List.headD_eq_head?_getD,List.head?_drop,List.getElem?_eq_getElem e]
  rfl

theorem hand_eq (k t : ℕ) (p : Bool) (j : Fin 8)
    (avoid : ∀ u < t, decide (u % 2 = 1) = p → (prefixMove k u).slot ≠ j) :
    (board k t).hand p j = initialHand shuffle p j := by
  induction t with
  | zero => rfl
  | succ t ih =>
    have hj : (board k (t+1)).hand p j = (board k t).hand p j := by
      have slot : (resolve (board k t) (prefixMove k t)).slot = (prefixMove k t).slot :=
        by unfold resolve; split <;> rfl
      simp only [board,step,slot,(clock k t).1]
      by_cases h : decide (t%2=1) = p
      · rw [h,Function.update_self,Function.update_of_ne (Ne.symm (avoid t (by omega) h))]
      · rw [Function.update_of_ne (Ne.symm h)]
    exact hj.trans (ih (fun u hu => avoid u (by omega)))

theorem kept (k t : ℕ) (j : Fin 8) (hj : j.val ≤ 3) :
    (board k t).hand true j = initialHand shuffle true j := by
  apply hand_eq
  intro u _ _ e
  have eq := congrArg Fin.val e
  unfold prefixMove at eq
  split at eq <;> simp only [spot,dump] at eq <;> omega
theorem next_high (k t : ℕ) (j : Fin 8) (hs : (prefixMove k t).slot = j)
    (odd : t%2 = 1) (ht : t < 44) :
    (board k (t+2)).hand true j = shuffle ⟨16+t,by omega⟩ := by
  have act : (board k t).actor = true := by simp [(clock k t).1,odd]
  have slot : (resolve (board k t) (prefixMove k t)).slot = j := by
    unfold resolve; split <;> exact hs
  have deck : (resolve (board k t) (prefixMove k t)).source = none := by
    unfold resolve prefixMove;split <;> split <;>rfl
  rw [board]
  have ne : true ≠ (board k (t+1)).actor := by simp [board,step,act]
  simp only [step,Function.update_of_ne ne]
  rw [board]
  simp only [step,slot,deck,act,drawFrom,Function.update_self,drawn k t ht]

theorem before_low (k t : ℕ) (i : Color) (hi : i.val = t/6+1) (hk : t/6 < k)
    (first : t%6 = 1) :
    (board k t).hand true (spot i) = low i := by
  rw [← first_low i (by omega)]
  apply hand_eq
  intro u hu odd e
  have ho := of_decide_eq_true odd
  have eq := congrArg Fin.val e
  unfold prefixMove at eq
  split at eq <;> simp only [spot,dump] at eq <;> omega

def cols (k t : ℕ) (i : Color) : List Card :=
  if 0 < i.val ∧ i.val ≤ k then
    if 3*i.val ≤ t/2 then [high i,mid i,low i]
    else if 3*i.val = t/2+1 then [mid i,low i]
    else if 3*i.val = t/2+2 then [low i] else []
  else []

theorem put (k t : ℕ) (i : Color) (hi : i.val = t/6+1) (hk : t/6 < k)
    (odd : t%2 = 1) :
    let c := (board k t).hand true (spot i)
    color c = i ∧ playable (cols k t i) c = true ∧ cols k (t+1) i = c :: cols k t i := by
  have first : 0 < i.val ∧ i.val ≤ k := by omega
  have parts : t%6 = 1 ∨ t%6 = 3 ∨ t%6 = 5 := by omega
  have h0 : color (low i) = i ∧ playable [low i] (mid i) = true ∧
      color (mid i) = i ∧ playable [mid i,low i] (high i) = true := by
    fin_cases i <;> decide
  have prev (gt : 3 ≤ t%6) :
      (board k t).hand true (spot i) = shuffle ⟨14+t,by omega⟩ := by
    have hs : (prefixMove k (t-2)).slot = spot i := by
      rw [prefixMove,dif_pos (by omega)]
      exact congrArg spot (Fin.ext (by simp;omega))
    have h := next_high k (t-2) _ hs (by omega) (by omega)
    have eq : (board k (t-2+2)).hand true (spot i) = shuffle ⟨14+t,by omega⟩ :=
      h.trans (congrArg shuffle (Fin.ext (by simp;omega)))
    rwa [Nat.sub_add_cancel (show 2 ≤ t by omega)] at eq
  dsimp only
  rcases parts with p|p|p
  · rw [before_low k t i hi hk p]
    simp only [cols,if_pos first,if_neg (show ¬3*i.val ≤ t/2 by omega),
      if_neg (show 3*i.val ≠ t/2+1 by omega),if_neg (show 3*i.val ≠ t/2+2 by omega),
      if_neg (show ¬3*i.val ≤ (t+1)/2 by omega),if_neg (show 3*i.val ≠ (t+1)/2+1 by omega),
      if_pos (show 3*i.val = (t+1)/2+2 by omega)]
    exact ⟨h0.1,rfl,trivial⟩
  · have eq : shuffle ⟨14+t,by omega⟩ = mid i := by
      have next : shuffle ⟨11+6*i.val,by omega⟩ = mid i := by
        fin_cases i <;> first | rfl | simp at first
      exact (congrArg shuffle (Fin.ext (by simp;omega))).trans next
    rw [prev (by omega),eq]
    simp only [cols,if_pos first,if_neg (show ¬3*i.val ≤ t/2 by omega),
      if_neg (show 3*i.val ≠ t/2+1 by omega),if_pos (show 3*i.val = t/2+2 by omega),
      if_neg (show ¬3*i.val ≤ (t+1)/2 by omega),if_pos (show 3*i.val = (t+1)/2+1 by omega)]
    exact ⟨h0.2.2.1,h0.2.1,trivial⟩
  · have eq : shuffle ⟨14+t,by omega⟩ = high i := by
      have next : shuffle ⟨13+6*i.val,by omega⟩ = high i := by
        fin_cases i <;> first | rfl | simp at first
      exact (congrArg shuffle (Fin.ext (by simp;omega))).trans next
    rw [prev (by omega),eq]
    simp only [cols,if_pos first,if_neg (show ¬3*i.val ≤ t/2 by omega),
      if_pos (show 3*i.val = t/2+1 by omega),if_pos (show 3*i.val ≤ (t+1)/2 by omega)]
    exact ⟨(high_properties i).1,h0.2.2.2,trivial⟩

theorem row (k t : ℕ) (_hk : k ≤ 4) (ht : t ≤ 41) :
    (board k t).cols true = cols k t ∧ (board k t).cols false = fun _ => [] := by
  induction t with
  | zero =>
    refine ⟨?_,rfl⟩
    funext i
    change [] = cols k 0 i
    unfold cols
    split_ifs <;> first | rfl | omega
  | succ t ih =>
    obtain ⟨mine,his⟩ := ih (by omega)
    have atime := (clock k t).1
    rw [board,prefixMove]
    split
    · rename_i h
      let i : Color := ⟨t/6+1,by omega⟩
      let m : Move := ⟨spot i,true,none⟩
      have good : (board k t).actor = true := by simp [atime,h.1]
      obtain ⟨colorE,ok,next⟩ := put k t i rfl h.2.1 h.1
      have hl : legal (board k t) m = true := by
        simp [m,legal,good,mine,colorE,ok,live k t (by omega)]
      change (step (board k t) 2 _ m).cols true = _ ∧ (step (board k t) 2 _ m).cols false = _
      simp only [step,resolve_fixed _ _ hl,good,show m.place = true from rfl,
        show m.slot = spot i from rfl,colorE,↓reduceIte,Function.update_self,
        Function.update_of_ne (by decide : false ≠ true),mine,his,and_true]
      funext j
      rw [Function.update_apply]
      by_cases eq : j = i
      · subst j
        rw [if_pos rfl,next]
      · have ne : j.val ≠ t/6+1 := Fin.val_ne_of_ne eq
        rw [if_neg eq]
        unfold cols
        split_ifs <;> first | rfl | omega
    · rename_i h
      rw [discard_cols,mine,his]
      refine ⟨?_,rfl⟩
      funext j
      unfold cols
      split_ifs <;> first | rfl | omega

theorem legal_prefix (k t : ℕ) (hk : k ≤ 4) (ht : t < 41) :
    legal (board k t) (prefixMove k t) = true := by
  unfold prefixMove
  split
  · rename_i h
    let i : Color := ⟨t/6+1,by omega⟩
    have ha : (board k t).actor = true := by simp [(clock k t).1,h.1]
    obtain ⟨hc,ok,_⟩ := put k t i rfl h.2.1 h.1
    change legal _ ⟨spot i,true,none⟩ = true
    simp [legal,ha,(row k t hk ht.le).1,hc,ok,live k t (by omega)]
  · simp [legal,dump,live k t (by omega)]

theorem reachable (k t : ℕ) (ht : t ≤ 41) :
    Visit (prefixPlan k) (prefixPlan k) sample (400-t) (board k t) := by
  induction t with
  | zero =>
    have eq : beginFinal sample (pre (prefixPlan k) (prefixPlan k) sample) = board k 0 := by
      change beginFinal sample (earlier k) = _
      rw [beginFinal,tied,if_pos rfl]
      rfl
    rw [← eq]
    exact .first
  | succ t ih =>
    have h := ih (by omega)
    rw [show 400-t = (400-(t+1))+1 by omega] at h
    have len := deck_length k t
    have more := h.more (live k t (by omega)) (by intro e;unfold EndsHere at e;omega)
    have time : turn (400 - (t+1)) = (⟨t % 400,Nat.mod_lt _ (by decide)⟩ : Ply) := by
      unfold turn; congr 2;omega
    have he : (turn (400 - (t+1))).val = t := by
      rw [time]; exact Nat.mod_eq_of_lt (by omega)
    have choice : ∀ s, chosen (prefixPlan k) (prefixPlan k) s (400-(t+1)) (board k t) =
        prefixMove k t := by intro s; simp only [chosen,view,prefixPlan,he,ite_self,↓reduceIte]
    unfold go at more
    rw [choice,time] at more
    exact more

theorem slot_seven (k t : ℕ) (hk : k ≤ 4) (ht : t ≤ 41) :
    (∀ p, mild ((board k t).hand p 7)) ∧
    (∀ i c, c ∈ (board k t).pile i → mild c ∧ color c = i) := by
  induction t with
  | zero =>
    constructor
    · intro p
      change mild (initialHand shuffle p 7)
      rw [sorted]
      cases p <;> unfold mild ceiling <;> decide
    · simp [board,deal]
  | succ t ih =>
    obtain ⟨hh,hp⟩ := ih (by omega)
    have hl := resolve_fixed _ _ (legal_prefix k t hk ht)
    have stock : (prefixMove k t).source = none := by unfold prefixMove; split <;> rfl
    have hot : mild ((board k t).stock.headD 0) := by
      rw [drawn k t (by omega)]
      exact stock_mild _ (by simp)
    constructor
    · intro p
      simp only [board,step,hl,drawFrom,stock]
      rw [Function.update_apply]
      split
      · rename_i h
        rw [Function.update_apply]
        split
        · exact hot
        · exact hh _
      · exact hh _
    · intro i c h
      simp only [board,step,hl,stock] at h
      by_cases place : (prefixMove k t).place = true
      · rw [if_pos place] at h
        exact hp i c h
      · have seven : (prefixMove k t).slot = 7 := by
          unfold prefixMove at place ⊢
          split
          · rename_i cond; exact False.elim (place (by rw [dif_pos cond]))
          · rfl
        rw [if_neg place,seven,Function.update_apply] at h
        split at h
        · rename_i e
          rcases List.mem_cons.mp h with rfl | h
          · exact ⟨hh _,e.symm⟩
          · rw [e]; exact hp _ _ h
        · exact hp _ _ h

theorem discard_phase (k t : ℕ) (ht : 24 ≤ t) : prefixMove k t = dump 7 := by
  rw [prefixMove,dif_neg (by omega)]

theorem recent (k t : ℕ) (hk : k ≤ 4) (lo : 24 ≤ t) (hi : t+2 ≤ 41) :
    (board k (t+2)).hand (board k (t+2)).actor 7 = shuffle ⟨16+t,by omega⟩ := by
  have h0 := resolve_fixed _ _ (legal_prefix k t hk (by omega))
  have h1 := resolve_fixed _ _ (legal_prefix k (t+1) hk (by omega))
  have h0' := discard_phase k t lo
  have hd := drawn k t (by omega)
  rw [List.headD_eq_head?_getD] at hd
  rw [board]
  simp only [step,h1]
  rw [board]
  simp only [step,h0,Bool.not_not]
  cases ha : (board k t).actor <;> simp [h0',drawFrom,dump,hd]

theorem push (k t : ℕ) (hk : k ≤ 4) (lo : 26 ≤ t) (hi : t < 41) :
    let c := shuffle ⟨14+t,by omega⟩
    (board k (t+1)).pile = Function.update (board k t).pile (color c)
      (c :: (board k t).pile (color c)) := by
  have last : (board k t).hand (board k t).actor 7 = shuffle ⟨14+t,by omega⟩ := by
    have h := recent k (t-2) hk (by omega) (by omega)
    have eq : (board k (t-2+2)).hand (board k (t-2+2)).actor 7 =
        shuffle ⟨14+t,by omega⟩ :=
      h.trans (congrArg shuffle (Fin.ext (by simp;omega)))
    rwa [Nat.sub_add_cancel (show 2 ≤ t by omega)] at eq
  rw [board]
  simp only [step,resolve_fixed _ _ (legal_prefix k t hk hi)]
  simp [discard_phase k t (by omega),dump,last]

theorem piles (k : ℕ) (hk : k ≤ 4) :
    3 ≤ ((board k 41).pile 0).length ∧
    ∀ i, i ≠ 0 → small (((board k 41).pile i).headD 0) := by
  have card (t : ℕ) (i : Color) (c : Card) (lo : 26 ≤ t) (hi : t < 41)
      (hc : shuffle ⟨14+t,by omega⟩ = c) (he : color c = i) :
      (board k (t+1)).pile = Function.update (board k t).pile i (c :: (board k t).pile i) := by
    rw [push k t hk lo hi,hc,he]
  rw [card 40 4 48 (by decide) (by decide) rfl rfl,
    card 39 3 36 (by decide) (by decide) rfl rfl,
    card 38 2 26 (by decide) (by decide) rfl rfl,
    card 37 1 14 (by decide) (by decide) rfl rfl,
    card 36 0 5 (by decide) (by decide) rfl rfl,
    card 35 0 4 (by decide) (by decide) rfl rfl,
    card 34 0 3 (by decide) (by decide) rfl rfl]
  constructor
  · simp
  · intro i hi
    fin_cases i
    · contradiction
    all_goals left; simp; rfl

theorem opponent_wagers (k : ℕ) (hk : k ≤ 4) (j : Fin 8) :
    rank ((board k 41).hand false j) = 0 := by
  by_cases e : j = 7
  · subst j
    -- The preceding seat's slot 7 was replaced by stock card 56.
    have turn40 : (board k 40).actor = false := (clock k 40).1
    have hl := resolve_fixed _ _ (legal_prefix k 40 hk (by decide))
    have ht := drawn k 40 (by decide)
    change rank ((board k (40+1)).hand false 7) = 0
    rw [board]
    simp only [step,hl,turn40]
    simp only [discard_phase k 40 (by decide),dump,Function.update_self,
      drawFrom,ht]
    rfl
  · have ne (u : ℕ) (_hu : u < 41) (hp : decide (u%2 = 1) = false) :
        (prefixMove k u).slot ≠ j := by
      have h := of_decide_eq_false hp
      simp [prefixMove,h,dump,Ne.symm e]
    rw [hand_eq k 41 false j ne,sorted]
    fin_cases j <;> first | rfl | contradiction

theorem hidden_wagers (k : ℕ) : ∀ c ∈ (board k 41).stock, rank c = 0 := by
  rw [(clock k 41).2]
  exact (by decide : ∀ c ∈ order.drop 57, rank c = 0)

theorem window (k : ℕ) (hk : k ≤ 4) : Window (board k 41) := by
  obtain ⟨reserve,top⟩ := piles k hk
  obtain ⟨mine,his⟩ := row k 41 hk le_rfl
  obtain ⟨_,hp⟩ := slot_seven k 41 hk le_rfl
  refine ⟨(clock k 41).1,deck_length k 41,?_,?_,?_,?_,?_,?_,opponent_wagers k hk,
    reserve,fun i c h => (hp i c h).1,fun c h => .inr (hp 0 c h).2,top⟩
  · rw [mine]; rfl
  · rw [kept _ _ 1 (by decide),sorted]; rfl
  · rw [kept _ _ 2 (by decide),sorted]; rfl
  · rw [kept _ _ 3 (by decide),sorted]; rfl
  · intro c h
    have e := hidden_wagers k c h
    exact ⟨.inl e,wager_mild e⟩
  · intro i; rw [his]

theorem frozen (k : ℕ) (hk : k ≤ 4) : ∀ i, locked ((board k 41).cols true i) := by
  intro i
  rw [(row k 41 hk le_rfl).1,cols]
  split
  · rw [if_pos (show 3*i.val ≤ 41/2 by omega)]
    exact ten_locked _ _ (high_properties i).2
  · exact fun _ _ => rfl

theorem count (k : ℕ) (hk : k ≤ 4) : opened (board k 41) true = k := by
  have h : ∀ j : Fin 5, (∑ i : Color, if cols j.val 41 i = [] then 0 else 1 : ℕ) = j.val := by
    simp only [Color,Fin.sum_univ_succ]
    decide
  rw [opened,(row k 41 hk le_rfl).1]
  exact h ⟨k,by omega⟩

theorem colors_profit (k : ℕ) (hk : k ≤ 4) (i : Color) :
    score ((board k 41).cols true i) =
      if (board k 41).cols true i = [] then 0 else 7 := by
  rw [(row k 41 hk le_rfl).1,cols]
  split
  · rw [if_pos (show 3*i.val ≤ 41/2 by omega)]
    fin_cases i <;> rfl
  · rfl

theorem ahead (k : ℕ) (hk : k ≤ 4) :
    OpenChoice.lead (board k 41) = 7 * (k : ℤ) := by
  have other : points (board k 41) false = 0 := by
    simp [points,(row k 41 hk le_rfl).2,score]
  rw [OpenChoice.lead,other,sub_zero,points]
  have eq : (k : ℤ) = ↑(opened (board k 41) true) := by rw [count k hk]
  rw [eq,opened,Nat.cast_sum,Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  rw [colors_profit k hk]
  split <;> norm_num

end LostCities.OpenChoice.Example
