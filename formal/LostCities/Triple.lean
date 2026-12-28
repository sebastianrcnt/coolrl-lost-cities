import LostCities.TripleLayout

/-! Lifting the two independent three-slot schedules in TripleLayout to
legal three-round histories, without making assumptions on private draws. -/
namespace LostCities.Budget.Triple
open LastTurn Counts Finish

variable (D : Kit)

def origins (j k : Fin 6) := setup (plan j) (plan k) (deals D)

def half (j : Fin 6) (q : ℕ) (b : Board) :=
  step b 2 (turn (clock q+1)) (move j q)

def pair (j k : Fin 6) (q : ℕ) (b : Board) :=
  step (half j q b) 2 (turn (clock q)) (move k q)

structure At (b : Board) (q : ℕ) : Prop where
  size : q ≤ 22
  deck : b.stock = stock D q
  actor : b.actor = false

private theorem earlier (j k : Fin 6) : (pre (plan j) (plan k) (deals D)).margin = 0 := by
  have eq (r : Round) (hr : r ≠ 2) (s : Bool → Starts)
      (n : ℕ) (b : Board) : (play (plan j) (plan k) r s n b).cols = b.cols := by
    induction n generalizing b with
    | zero => rfl
    | succ n ih =>
      rw [play]
      split
      · rfl
      dsimp only
      rw [ih]
      cases b.actor <;> simp [plan,hr,discard_cols]
  have step_eq (st : MatchState) (r : Round) (hr : r ≠ 2) :
      (nextRound (plan j) (plan k) (deals D) st r).margin = st.margin := by
    simp [nextRound,points,eq r hr,deal,score]
  rw [pre,step_eq _ 1 (by decide),step_eq _ 0 (by decide)]
  rfl

def first (j k : Fin 6) := beginFinal (deals D) (pre (plan j) (plan k) (deals D))

private theorem start (j k : Fin 6) :
    At D (first D j k) 22 ∧ ∀ p, atSeat (first D j k) p = initial D p := by
  refine ⟨⟨by decide,rfl,?_⟩,fun p => ?_⟩
  · simp [first,beginFinal,earlier,deal,deals]
  · exact congrArg (fun h => Position.mk h (fun _ => [])) (funext (D.hand p))

private theorem stock_step (x : Fin 6) (b : Board) (t : Ply) (q : ℕ) :
    (step b 2 t (move x q)).stock = b.stock.tail := by
  have h : (resolve b (move x q)).source = none := by
    unfold resolve move; split_ifs <;> rfl
  simp [step,h,drawFrom]

variable {b : Board} {q : ℕ} (j k : Fin 6)

theorem turns (z : At D b (q+1)) :
    At D (pair j k q b) q ∧
    ∀ p, atSeat (pair j k q b) p =
      update D p q (if p then k else j) (atSeat b p) := by
  have deck := z.deck.trans (stock_cons D q z.size)
  have ha : (half j q b).actor = true := by change (!b.actor) = true; rw [z.actor]; rfl
  have hs : (half j q b).stock = cardAt D true q :: stock D q := by
    rw [half,stock_step,deck]; rfl
  refine ⟨⟨Nat.le_of_succ_le z.size,?_,?_⟩,fun p => ?_⟩
  · rw [pair,stock_step,hs]; rfl
  · change (!(half j q b).actor) = false; rw [ha]; rfl
  cases p
  · rw [pair,unchanged _ _ _ false (by simp [ha])]
    exact acted D b false z.actor q j _ _ deck
  · rw [pair,acted D _ true ha q k _ _ hs,half,unchanged _ _ _ true (by simp [z.actor])]
    rfl

private theorem moves (z : At D b (q+1)) (s : Bool → Starts) :
    go (plan j) (plan k) s (clock q+1) b = half j q b ∧
    go (plan j) (plan k) s (clock q) (half j q b) = pair j k q b := by
  have h := z.size
  have ht : (43 - (turn (clock q + 1)).val)/2 = q := by simp only [turn,clock]; omega
  have ht' : (43 - (turn (clock q)).val)/2 = q := by simp only [turn,clock]; omega
  have ha : (half j q b).actor = true := by change (!b.actor) = true; rw [z.actor]; rfl
  constructor
  · simp only [go,chosen,z.actor,Bool.false_eq_true,↓reduceIte,plan,view,ht,half]
  · simp only [go,chosen,ha,↓reduceIte,plan,view,ht',pair]

private theorem live (j : Fin 6) (z : At D b (q+1)) :
    b.stock.length = 2*(q+1) ∧ (half j q b).stock.length = 2*q+1 := by
  rw [half,stock_step,z.deck,List.length_tail,stock_length D _ z.size]
  omega

private theorem stay (z : At D b (q+1))
    (hv : Visit (plan j) (plan k) (deals D) (clock (q+1)) b) (hq : 0 < q) :
    Visit (plan j) (plan k) (deals D) (clock q) (pair j k q b) := by
  obtain ⟨hs,hl⟩ := live D j z
  obtain ⟨he,he'⟩ := moves D j k z (origins D j k)
  unfold origins at he he'
  rw [show clock (q+1) = clock q + 1 + 1 by unfold clock; omega] at hv
  have w := hv.more (List.length_pos_iff.mp (by omega)) (by unfold EndsHere; omega)
  rw [he] at w
  have v := w.more (List.length_pos_iff.mp (by omega)) (by unfold EndsHere clock; omega)
  rw [he'] at v; exact v

private theorem advance (z : At D b (q+1)) (s : Bool → Starts) (p : Bool) :
    let f := play (plan j) (plan k) 2 s
    let t := plays (plan j) (plan k) 2 s p
    f (clock (q+1)) b = f (clock q) (pair j k q b) ∧
    t (clock (q+1)) b = t (clock q) (pair j k q b) + 1 := by
  obtain ⟨hs,hl⟩ := live D j z
  have h := List.length_pos_iff.mp (show 0 < b.stock.length by omega)
  have h' := List.length_pos_iff.mp (show 0 < (half j q b).stock.length by omega)
  have ha : (half j q b).actor = true := by change (!b.actor) = true; rw [z.actor]; rfl
  obtain ⟨he,he'⟩ := moves D j k z s
  have unfold_t (n : ℕ) (g : Board) (hn : g.stock ≠ []) :
      plays (plan j) (plan k) 2 s p (n+1) g = (if g.actor = p then 1 else 0) +
        plays (plan j) (plan k) 2 s p n (go (plan j) (plan k) s n g) := by
    rw [plays,if_neg (by simp [hn])]; rfl
  dsimp only
  rw [show clock (q+1) = clock q+1+1 by unfold clock; omega]
  rw [unfold_play,if_neg (by simp [h]),he,
    unfold_play,if_neg (by simp [h']),he',unfold_t _ _ h,he,unfold_t _ _ h',he']
  cases p <;> simp [ha,z.actor,add_comm]

def target (p : Bool) := if p then k else j
def outcome : Board := play (plan j) (plan k) 2 (origins D j k) 400 (first D j k)

theorem realized : roundEnd (plan j) (plan k) (deals D) (pre (plan j) (plan k) (deals D)) 2 =
    outcome D j k := rfl

/-- The shared board when 2q stock cards remain. Before their own scoring
schedule begins each player has preserved the three reserved hand slots. -/
theorem prefix_at (m : ℕ) (hmax : m ≤ 22) :
    ∃ u : Board, At D u m ∧ (0 < m → Visit (plan j) (plan k) (deals D) (clock m) u) ∧
      play (plan j) (plan k) 2 (origins D j k) (clock m) u = outcome D j k ∧
      ∀ p, 3 * (target j k p).val ≤ m → atSeat u p = initial D p := by
  induction hmax using Nat.decreasingInduction with
  | self => exact ⟨_,(start D j k).1,fun _ => .first,rfl,fun p _ => (start D j k).2 p⟩
  | of_succ q hq ih =>
    obtain ⟨u,z,v,he,init⟩ := ih
    obtain ⟨z',h⟩ := turns D j k z
    refine ⟨pair j k q u,z',fun qpos => stay D j k z (v (by omega)) qpos,
      ((advance D j k z (origins D j k) false).1.symm.trans he),fun p hp => ?_⟩
    rw [h,init p (by omega),show (if p then k else j) = target j k p from rfl,update,if_neg (Nat.not_lt.mpr hp)]

theorem remaining (z : At D b q) (p : Bool) (h : q ≤ 3*(target j k p).val) :
    let s := origins D j k
    let d := play (plan j) (plan k) 2 s (clock q) b
    plays (plan j) (plan k) 2 s p (clock q) b = q ∧
    atSeat d p = simulate D p q (atSeat b p) := by
  induction q generalizing b with
  | zero =>
    have he : b.stock = [] := z.deck.trans
      (List.length_eq_zero_iff.mp (stock_length D 0 (by decide)))
    dsimp only
    rw [show clock 0 = 355+1 from rfl,play,plays,
      if_pos (by simp [he]),if_pos (by simp [he])]
    exact ⟨rfl,rfl⟩
  | succ q ih =>
    obtain ⟨next,hm⟩ := turns D j k z
    obtain ⟨he,ht⟩ := advance D j k z (origins D j k) p
    obtain ⟨lt,le⟩ := ih next (by omega)
    dsimp only at he ht le lt ⊢
    rw [he,ht,lt,le,hm,show (if p then k else j) = target j k p from rfl,update,if_pos (show q < 3*(target j k p).val from h)]
    exact ⟨rfl,rfl⟩

theorem complete_clock (p : Bool) :
    plays (plan j) (plan k) 2 (origins D j k) p 400 (first D j k) = 22 := by
  have count (m : ℕ) (u : Board) (z : At D u m) :
      plays (plan j) (plan k) 2 (origins D j k) p (clock m) u = m := by
    induction m generalizing u with
    | zero =>
      have he : u.stock = [] := z.deck.trans
        (List.length_eq_zero_iff.mp (stock_length D 0 (by decide)))
      rw [show clock 0 = 355+1 from rfl,plays,if_pos (by simp [he])]
    | succ m ih =>
      exact (advance D j k z (origins D j k) p).2.trans
        (congrArg (· + 1) (ih _ (turns D j k z).1))
  exact count 22 _ (start D j k).1

theorem outcome_board (p : Bool) : (outcome D j k).cols p = result D p (target j k p) := by
  let m := 3*(target j k p).val
  obtain ⟨u,z,_,he,h⟩ := prefix_at D j k m (by unfold m; omega)
  have eq := (remaining D j k z p le_rfl).2
  rw [he,h p le_rfl] at eq
  have eq' := congrArg Position.cols eq
  simp only [atSeat] at eq'
  unfold result
  exact eq'


abbrev starts (j k : Fin 6) := origins common j k
abbrev last (j k : Fin 6) := outcome common j k

theorem actual : roundEnd (plan j) (plan k) shuffle (pre (plan j) (plan k) shuffle) 2 =
    last j k := realized common j k

theorem full_clock (p : Bool) :
    plays (plan j) (plan k) 2 (starts j k) p 400 (first common j k) = 22 :=
  complete_clock common j k p

theorem board (p : Bool) : (last j k).cols p = result common p (target j k p) := by
  unfold last; exact outcome_board common j k p

def reward (p : Bool) (i : Color) : ℤ :=
  if p == (i.val = 2 ∨ i.val = 3) then 2 else 3

theorem colors (p : Bool) (i : Color) :
    if i.val < (target j k p).val then
      ((last j k).cols p i).length = 3 ∧ score ((last j k).cols p i) = reward p i
    else (last j k).cols p i = [] := by
  rw [board j k p]
  exact record p _ i

/-- All 36 combinations arise on a common deal, with one independent
choice of target per seat. Each opened color scores either two or three. -/
theorem simultaneous (p : Bool) :
    opened (last j k) p = (target j k p).val ∧
    ∀ i, (last j k).cols p i ≠ [] →
      ((last j k).cols p i).length = 3 ∧
      2 ≤ score ((last j k).cols p i) ∧ score ((last j k).cols p i) ≤ 3 := by
  constructor
  · have cnt : ∀ t : Fin 6, (∑ i : Color, if i.val < t.val then 1 else 0 : ℕ) = t.val := by
      simp only [Color,Fin.sum_univ_succ]; decide
    unfold opened
    apply Eq.trans _ (cnt (target j k p))
    apply Finset.sum_congr rfl
    intro i _
    have he := colors j k p i
    split at he
    · rename_i hl
      have ne : (last j k).cols p i ≠ [] := List.length_pos_iff.mp (by omega)
      rw [if_neg ne,if_pos hl]
    · rename_i hn
      rw [if_pos he,if_neg hn]
  · intro i ne
    have he := colors j k p i
    split at he
    · rw [he.2]
      exact ⟨he.1,by unfold reward; split <;> decide⟩
    · contradiction

theorem perfect_split : points (last 5 5) false = 12 ∧ points (last 5 5) true = 13 := by
  have total (p : Bool) : points (last 5 5) p = ∑ i, reward p i := by
    apply Finset.sum_congr rfl
    intro i _
    have h := colors 5 5 p i
    rw [if_pos (by cases p <;> exact i.isLt)] at h
    exact h.2
  rw [total,total]
  simp only [Color,Fin.sum_univ_succ]
  decide

private theorem clean (p : Bool) (u : Board) :
    tally red u (last j k) p = 0 := by
  unfold tally
  apply Finset.sum_eq_zero
  intro i _
  have pos : 0 ≤ score ((last j k).cols p i) := by
    by_cases he : (last j k).cols p i = []
    · rw [he]; exact le_rfl
    exact (show (0:ℤ) ≤ 2 by decide).trans (((simultaneous j k p).2 i he).2.1)
  unfold fresh
  split
  · exact if_neg (not_lt.mpr pos)
  · rfl

/-- Once a player begins placing, the remaining 3k turns are exactly the
minimum required. The other player may independently choose any target. -/
theorem schedule (p : Bool) (hp : 0 < (target j k p).val) :
    let m := 3 * (target j k p).val
    ∃ u, Visit (plan j) (plan k) shuffle (clock m) u ∧
      u.stock.length = 2*m ∧ opened u p = 0 ∧
      plays (plan j) (plan k) 2 (starts j k) p (clock m) u = m ∧
      let d := play (plan j) (plan k) 2 (starts j k) (clock m) u
      opened d p = (target j k p).val ∧ tally red u d p = 0 := by
  let m := 3 * (target j k p).val
  obtain ⟨u,z,v,he,h⟩ := prefix_at common j k m (by unfold m; omega)
  refine ⟨u,v (by unfold m;omega),by rw [z.deck,stock_length common _ z.size],?_,
    (remaining common j k z p le_rfl).1,?_⟩
  · have hc := congrArg Position.cols (h p le_rfl)
    change u.cols p = fun _ => [] at hc
    simp [opened,hc]
  · dsimp only
    rw [he]
    exact ⟨(simultaneous j k p).1,clean j k p u⟩

/-- For k = 0 we use the live state just after seat zero discarded for
the last time. Seat one is about to take the last stock card. -/
private theorem zero_turns :
    ∃ u, Visit (plan 0) (plan k) shuffle 357 u ∧ opened u false = 0 ∧
      plays (plan 0) (plan k) 2 (starts 0 k) false 357 u = 0 ∧
      play (plan 0) (plan k) 2 (starts 0 k) 357 u = last 0 k := by
  obtain ⟨b,z,v,he,h⟩ := prefix_at common 0 k 1 (by decide)
  have v₀ : Visit (plan 0) (plan k) shuffle (357+1) b := v (by decide)
  obtain ⟨hs,hl⟩ := live common 0 z
  have hb : b.stock ≠ [] := List.length_pos_iff.mp (by omega)
  have u := v₀.more hb (by unfold EndsHere; omega)
  let d := half 0 0 b
  have hd : d.stock.length = 1 := hl
  have live' : d.stock ≠ [] := List.length_pos_iff.mp (by omega)
  have eq : go (plan 0) (plan k) (starts 0 k) 357 b = d := (moves common 0 k z _).1
  unfold starts origins at eq
  rw [eq] at u
  have ha : d.actor = true := by change (!b.actor) = true; rw [z.actor]; rfl
  refine ⟨d,u,?_,?_,?_⟩
  · have hc := congrArg Position.cols (h false (by simp [target]))
    change b.cols false = fun _ => [] at hc
    change opened (step b 2 (turn 357) (dump 7)) false = 0
    simp [opened,discard_cols,hc]
  · rw [plays,if_neg (by simp [live'])]
    have empty : (go (plan 0) (plan k) (starts 0 k) 356 d).stock = [] := by
      apply stock_empty d hd.le
      simp [chosen,ha,stock_only]
    change (if d.actor = false then 1 else 0) +
      plays _ _ _ _ _ 356 (go (plan 0) (plan k) (starts 0 k) 356 d) = _
    rw [if_neg (by simp [ha]),show 356 = 355+1 from rfl,plays]
    simp [empty]
  · change play (plan 0) (plan k) 2 (starts 0 k) (357+1) b = last 0 k at he
    unfold starts origins at he
    rw [unfold_play,if_neg (by simp [hb]),eq] at he
    exact he

/-- Equality in no_red is attainable at an actual decision in round three
for every k from zero to five. Each opened expedition earns a profit. -/
theorem sharp :
    ∃ n u, Visit (plan j) (plan k) shuffle n u ∧ opened u false = 0 ∧
      plays (plan j) (plan k) 2 (starts j k) false n u = 3*j.val ∧
      let d := play (plan j) (plan k) 2 (starts j k) n u
      opened d false = j.val ∧ tally red u d false = 0 := by
  by_cases hj : j = 0
  · subst j
    obtain ⟨u,v,h,t,f⟩ := zero_turns k
    refine ⟨357,u,v,h,t,?_⟩
    dsimp only
    rw [f]
    exact ⟨(simultaneous 0 k false).1,clean 0 k false u⟩
  · have pos : 0 < j.val := by omega
    obtain ⟨u,v,_,h,t,f⟩ := schedule j k false pos
    exact ⟨_,u,v,h,t,f⟩

end LostCities.Budget.Triple
