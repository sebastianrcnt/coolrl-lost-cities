import LostCities.Counts

/-! For each k from zero to five a legal prefix of the third round leaves
the actor with k expeditions and one stock card. -/
namespace LostCities.Counts

private def layout : Deal :=
  (Equiv.swap 9 20).trans ((Equiv.swap 10 24).trans ((Equiv.swap 11 36).trans
    ((Equiv.swap 12 48).trans ((Equiv.swap 13 49).trans ((Equiv.swap 14 50).trans
      (Equiv.swap 15 51))))))

private def slot (i : Color) : Fin 8 := ⟨i.val,by omega⟩

private theorem layout_hand (i : Color) : color (initialHand layout true (slot i)) = i := by
  unfold initialHand
  let f : Fin 8 → Card := fun j => layout ⟨j.val + 8,by omega⟩
  have hf : (List.ofFn f).mergeSort = List.ofFn f := by
    apply List.mergeSort_eq_self
    apply List.pairwise_ofFn.mpr
    exact (by decide : ∀ a b : Fin 8, a < b → f a ≤ f b)
  change color (((List.ofFn f).mergeSort)[(slot i).val]'_) = i
  simp only [hf,List.getElem_ofFn]
  exact (by decide : ∀ j : Color, color (f (slot j)) = j) i

def drawOnly : Move := ⟨7,false,none⟩

/-- On seat one's first k turns, open a new color. Always draw from stock. -/
def request (k n : ℕ) : Move :=
  if h : n % 2 = 1 ∧ n / 2 < k ∧ n / 2 < 5 then
    ⟨⟨n/2,by omega⟩,true,none⟩ else drawOnly

def policy (k : ℕ) : Plan := fun i =>
  if i.round = 2 then request k i.ply.val else drawOnly

def sample : Chance := fun _ => (layout,false)

def beforeFinal (k : ℕ) : MatchState :=
  let init : MatchState := ⟨0,fun _ _ => none,fun _ _ _ => none⟩
  nextRound (policy k) (policy k) sample (nextRound (policy k) (policy k) sample init 0) 1

theorem tied (k : ℕ) : (beforeFinal k).margin = 0 := by
  have hc (r : Round) (hr : r ≠ 2) (s : Bool → Starts) (n : ℕ) (b : Board) :
      (play (policy k) (policy k) r s n b).cols = b.cols := by
    induction n generalizing b with
    | zero => rfl
    | succ n ih =>
      rw [play]
      split
      · rfl
      · dsimp only
        rw [ih]
        simp only [ite_self,policy,hr,↓reduceIte,step,resolve,drawOnly]
        split <;> simp_all
  have h (s : MatchState) (r : Round) (hr : r ≠ 2) :
      (nextRound (policy k) (policy k) sample s r).margin = s.margin := by
    simp [nextRound,points,hc r hr,deal,score]
  unfold beforeFinal
  rw [h _ 1 (by decide), h _ 0 (by decide)]

def trace (k : ℕ) : ℕ → Board
  | 0 => deal layout false (beforeFinal k).past
  | n+1 => step (trace k n) 2 ⟨n % 400, Nat.mod_lt _ (by decide)⟩ (request k n)

private def Inv (k n : ℕ) (b : Board) : Prop :=
  b.actor = decide (n % 2 = 1) ∧ b.stock.length = 44 - n ∧
  (∀ j : Color, b.cols true j = [] ↔ min k (n/2) ≤ j.val) ∧
  (∀ j : Color, min k (n/2) ≤ j.val → color (b.hand true (slot j)) = j)

private theorem inv_zero (k : ℕ) : Inv k 0 (trace k 0) := by
  simp [Inv,trace,deal,Card,layout_hand]

private theorem extend {k n : ℕ} {b : Board} (hl : n < 44) (hb : Inv k n b) (t : Ply) :
    legal b (request k n) = true ∧ Inv k (n+1) (step b 2 t (request k n)) := by
  obtain ⟨ha,hs,hc,hh⟩ := hb
  have hstock : b.stock ≠ [] := by intro eq; rw [eq] at hs; simp at hs; omega
  have hn : (!b.actor) = decide ((n+1) % 2 = 1) := by
    rw [ha]; apply Bool.eq_iff_iff.mpr; simp; omega
  unfold request
  split
  next h =>
    let j : Color := ⟨n/2,h.2.2⟩
    have hj : j.val = n/2 := rfl
    have hcol := hh j (by omega)
    have hp : b.actor = true := by simp [ha,h.1]
    let m : Move := ⟨slot j,true,none⟩
    have ok : legal b m = true := by
      simp [legal,m,hp,hcol,hstock,(hc j).mpr (by omega),playable]
    refine ⟨ok,hn,?_,?_,?_⟩
    · change (step b 2 t m).stock.length = _
      simp [step,resolve_fixed b m ok,m,drawFrom,hs]; omega
    · intro i
      change (step b 2 t m).cols true i = [] ↔ _
      simp only [step,resolve_fixed b m ok,hp,m,hcol,↓reduceIte,Function.update_self]
      by_cases hi : i = j
      · subst i; simp; omega
      · rw [Function.update_of_ne hi,hc]; have := Fin.val_ne_of_ne hi; omega
    · intro i hi
      change color ((step b 2 t m).hand true (slot i)) = i
      have hne : slot i ≠ slot j := by
        intro e; have : i.val = j.val := congrArg (Fin.val (n := 8)) e; omega
      simp only [step,resolve_fixed b m ok,hp,Function.update_self,m,
        Function.update_of_ne hne]
      exact hh i (by omega)
  next h =>
    have ok : legal b drawOnly = true := by simp [legal,drawOnly,hstock]
    refine ⟨ok,hn,?_,?_,?_⟩
    · simp only [step,resolve_fixed b _ ok]; simp [drawOnly,drawFrom,hs]; omega
    · intro i
      simp only [step,resolve_fixed b _ ok]; simp only [drawOnly,Bool.false_eq_true,↓reduceIte,hc]
      omega
    · intro i hi
      have hne : slot i ≠ 7 := by
        intro e; have : i.val = 7 := congrArg (Fin.val (n := 8)) e; omega
      simp only [step,resolve_fixed b _ ok]; simp only [drawOnly]
      cases b.actor <;> simp [hne,hh i (by omega)]

private theorem inv (k n : ℕ) (h : n ≤ 44) : Inv k n (trace k n) := by
  induction n with
  | zero => exact inv_zero k
  | succ n ih => exact (extend h (ih (by omega)) _).2

theorem trace_legal (k n : ℕ) (h : n < 44) :
    legal (trace k n) (request k n) = true :=
  (extend h (inv k n h.le) 0).1

theorem trace_clock (k n : ℕ) (h : n ≤ 44) :
    (trace k n).stock.length = 44 - n ∧ (trace k n).actor = decide (n % 2 = 1) :=
  ⟨(inv k n h).2.1, (inv k n h).1⟩

def starts (k : ℕ) (p : Bool) :=
  Function.update ((beforeFinal k).starts p) 2 (some ((trace k 0).hand p))

theorem reached (k : ℕ) :
    nextRound (policy k) (policy k) sample (beforeFinal k) 2 =
      let b := play (policy k) (policy k) 2 (starts k) 357 (trace k 43)
      (⟨0 + points b false - points b true,starts k,b.past⟩ : MatchState) := by
  have eq (n : ℕ) (hn : n ≤ 43) :
      play (policy k) (policy k) 2 (starts k) 400 (trace k 0) =
      play (policy k) (policy k) 2 (starts k) (400-n) (trace k n) := by
    induction n with
    | zero => rfl
    | succ n ih =>
      rw [ih (by omega),show 400 - n = (399 - n)+1 by omega,play]
      have hs := (inv k n (by omega)).2.1
      have hne : (trace k n).stock ≠ [] := by intro e; rw [e] at hs; simp at hs; omega
      rw [if_neg (by simp [hne])]
      have he : 399 - (399 - n) = n := by omega
      simp only [ite_self,policy,↓reduceIte,he,Nat.mod_eq_of_lt (show n < 400 by omega)]
      simp only [trace,show 400 - (n+1) = 399 - n by omega,
        Nat.mod_eq_of_lt (show n < 400 by omega)]
  simp only [nextRound, tied, ↓reduceIte]
  erw [eq 43 le_rfl]
  rfl

private theorem count_sum (k : ℕ) (hk : k ≤ 5) :
    (∑ i : Color, if k ≤ i.val then 0 else 1 : ℕ) = k := by
  have h : ∀ j : Fin 6, (∑ i : Color, if j.val ≤ i.val then 0 else 1 : ℕ) = j.val := by
    simp only [Color,Fin.sum_univ_succ]
    decide
  exact h ⟨k,by omega⟩

/-- Every k in 0..5 occurs for the mover just before the last stock draw. -/
theorem last_stock_counts (k : ℕ) (hk : k ≤ 5) :
    (trace k 43).stock.length = 1 ∧
      opened (trace k 43) (trace k 43).actor = k ∧
      opened (trace k 44) (trace k 43).actor = k ∧
      (trace k 44).stock = [] := by
  obtain ⟨ha,hs,hc,_⟩ := inv k 43 (by decide)
  obtain ⟨_,hs',hc',_⟩ := inv k 44 (by decide)
  have hp : (trace k 43).actor = true := ha
  refine ⟨hs,?_,?_,List.length_eq_zero_iff.mp hs'⟩
  · simp only [opened,hp,hc,min_eq_left (show k ≤ 43/2 by omega)]
    exact count_sum k hk
  · simp only [opened,hp,hc',min_eq_left (show k ≤ 44/2 by omega)]
    exact count_sum k hk

/-- For k < 5 there is even a legal opening available now. Taking it with
the last stock draw loses at least 10 points versus the same card discarded. -/
theorem losing_open_reachable (k : ℕ) (hk : k < 5) :
    let b := trace k 43
    ∃ m : Move, legal b m = true ∧ m.source = none ∧
      opened (step b 2 43 m) b.actor = k+1 ∧
      ∀ x y : Plan, finalValue x y (starts k) 0 356 b m + 10 ≤
        finalValue x y (starts k) 0 356 b (discard m) := by
  let b := trace k 43
  let i : Color := ⟨k,hk⟩
  let m : Move := ⟨slot i,true,none⟩
  obtain ⟨ha,hs,hc,hh⟩ := inv k 43 (by decide)
  have hp : b.actor = true := ha
  have hs' : b.stock ≠ [] := by
    change b.stock.length = 1 at hs
    intro e
    simp [e] at hs
  have hh' : color (b.hand true m.slot) = i := hh i (by simp [i])
  have he : b.cols true i = [] := (hc i).mpr (by simp [i])
  have hl : legal b m = true := by
    simp only [legal,hp,hh',he]; simp [m,playable,hs']
  have inc : opened (step b 2 43 m) b.actor = k+1 := by
    rw [hp,opened,← count_sum (k+1) hk]
    apply Finset.sum_congr rfl
    intro j _
    have hplace : m.place = true := rfl
    simp only [step,resolve_fixed b m hl,hp,hplace,↓reduceIte,Function.update_self,hh']
    by_cases hj : j = i
    · subst j; simp [i]
    · rw [Function.update_of_ne hj]
      have hne : j.val ≠ k := Fin.val_ne_of_ne hj
      have eq : b.cols true j = [] ↔ k+1 ≤ j.val := (hc j).trans (by omega)
      simp only [eq]
  refine ⟨m,hl,rfl,inc,?_⟩
  intro x y
  apply last_stock_open_loss x y (starts k) 0 356 b hs m rfl
  change opened b b.actor < opened (step b 2 43 m) b.actor
  rw [inc]
  exact Nat.lt_succ_of_le (last_stock_counts k hk.le).2.1.le

end LostCities.Counts
