import LostCities.Guard
import LostCities.TwoBill

/-! A conditional lower bound on NashConv. Each seat may choose a different
continuation for every cell of its own observation partition. Candidate gains
are weighted by the ORIGINAL distribution before taking a maximum.
This never takes a per-deal maximum over hidden states. -/
noncomputable section
open scoped Classical
namespace LostCities.Finish.Envelope
open LastTurn Counts Recall Redundancy

abbrev Attack := Plan → Plan

/-- May inspect the seat's own sampled plan, its initial hands, and its
visible history truncated at the chosen cut in round three. -/
abbrev Group (K : Type) := Plan → Starts → History → K

variable {K : Type}

def atTime (t : ℕ) (f : Attack) : Attack := Cut.splice (400-t) f

def chooseBy (t : ℕ) (key : Group K) (a : K → Attack) : Attack :=
  atTime t (fun x u => a (key x u.starts (trim u.past t)) x u)

def record (t : ℕ) (i j : Plan) (ω : Chance) (p : Bool) :=
  trim ((roundEnd i j ω (pre i j ω) 2).past p) t

def rowKey (t : ℕ) (key : Group K) (i j : Plan) (ω : Chance) :=
  key i (setup i j ω false) (record t i j ω false)

def colKey (t : ℕ) (key : Group K) (i j : Plan) (ω : Chance) :=
  key j (setup i j ω true) (record t i j ω true)

/-- All subsequent actions leave the first t events unchanged. -/
theorem frozen (i j : Plan) (s : Bool → Starts) (n : ℕ) (b : Board)
    (t : ℕ) (ht : t ≤ 400-n) (p : Bool) :
    trim ((play i j 2 s n b).past p) t = trim (b.past p) t := by
  induction n generalizing b with
  | zero => rfl
  | succ n ih =>
    rw [unfold_play]
    split
    · rfl
    rw [ih _ (by omega)]
    exact trim_step _ _ _ _ _ (by simp only [turn]; omega)

def keyAt (t : ℕ) (key : Group K) (s : Bool → Starts) (x : Plan) (b : Board) (p : Bool) :=
  key x (s p) (trim (b.past p) t)

theorem after (t : ℕ) (key : Group K) (a c : K → Attack)
    (i j : Plan) (s : Bool → Starts) (n : ℕ) (b : Board) (hn : t ≤ 400-n) :
    play (chooseBy t key a i) (chooseBy t key c j) 2 s n b =
      play (atTime t (a (keyAt t key s i b false)) i)
        (atTime t (c (keyAt t key s j b true)) j) 2 s n b := by
  induction n generalizing b with
  | zero => rfl
  | succ n ih =>
    rw [unfold_play,unfold_play]
    split
    · rfl
    have hcut : t ≤ (turn n).val := by simp only [turn]; omega
    have he :
        go (chooseBy t key a i) (chooseBy t key c j) s n b =
        go (atTime t (a (keyAt t key s i b false)) i)
          (atTime t (c (keyAt t key s j b true)) j) s n b := by
      cases ha : b.actor <;> simp [go,chosen,chooseBy,atTime,keyAt,Cut.splice,view,ha]
    rw [ih _ (by omega)]
    have stable (x : Plan) (p : Bool) :
        keyAt t key s x (go (chooseBy t key a i) (chooseBy t key c j) s n b) p =
        keyAt t key s x b p := by
      unfold keyAt go
      rw [trim_step _ _ _ _ _ hcut]
    rw [stable,stable,he]

theorem branch (t : ℕ) (ht : t ≤ 400) (key : Group K) (a c : K → Attack)
    (i j : Plan) (s : Bool → Starts) (n : ℕ) (b : Board) :
    let last := play i j 2 s n b
    play (chooseBy t key a i) (chooseBy t key c j) 2 s n b =
      play (atTime t (a (keyAt t key s i last false)) i)
        (atTime t (c (keyAt t key s j last true)) j) 2 s n b := by
  induction n generalizing b with
  | zero => rfl
  | succ n ih =>
    dsimp only
    by_cases hc : t ≤ 400-(n+1)
    · simp only [keyAt,frozen _ _ _ _ _ _ hc]
      exact after t key a c i j s (n+1) b hc
    have early : ¬400-(400-t) ≤ (turn n).val := by simp only [turn]; omega
    have orig (f g : Attack) :
        go (atTime t f i) (atTime t g j) s n b = go i j s n b := by
      unfold go chosen
      split <;> simp [atTime,Cut.splice,view,early]
    have orig' : go (chooseBy t key a i) (chooseBy t key c j) s n b = go i j s n b :=
      orig _ _
    rw [unfold_play,unfold_play i j s n b,unfold_play _ _ s n b]
    split
    · rfl
    simp only [orig',orig]
    exact ih _

theorem conditional (t : ℕ) (ht : t ≤ 400) (key : Group K) (a c : K → Attack)
    (i j : Plan) (ω : Chance) :
    margin (chooseBy t key a i) (chooseBy t key c j) ω =
      margin (atTime t (a (rowKey t key i j ω)) i) (atTime t (c (colKey t key i j ω)) j) ω := by
  have init (f g : Attack) :
      margin (atTime t f i) (atTime t g j) ω =
      (pre i j ω).margin + diff (play (atTime t f i) (atTime t g j) 2 (setup i j ω) 400
        (beginFinal ω (pre i j ω))) := by
    simp only [atTime,margin,List.foldl_cons,List.foldl_nil,
      Cut.before _ f g i j ω _ 0 (by decide),Cut.before _ f g i j ω _ 1 (by decide)]
    simp only [diff, ← add_sub_assoc]
    rfl
  unfold chooseBy
  rw [init,init]
  exact congrArg (fun b => (pre i j ω).margin + diff b)
    (branch t ht key a c i j (setup i j ω) 400 (beginFinal ω (pre i j ω)))

variable [Fintype K]

theorem sum_mean (x y : Strategy) (f : K → Plan → Plan → Chance → ℤ) :
    (∑ k, mean x y (f k)) = mean x y (fun i j ω => ∑ k, f k i j ω) := by
  have avg_sum {S : Type} [Fintype S] (z : MatrixGame.Mix S) (g : K → S → ℝ) :
      (∑ k, avg z (g k)) = avg z (fun i => ∑ k, g k i) := by
    simp only [avg,Finset.mul_sum]
    rw [Finset.sum_comm]
  unfold mean
  rw [avg_sum]
  apply congrArg (avg x)
  funext i
  rw [avg_sum]
  apply congrArg (avg y)
  funext j
  simp only [div_eq_mul_inv, ← Finset.sum_mul]
  rw [Finset.sum_comm]
  simp only [Int.cast_sum]

def row (t : ℕ) (key : Group K) (x y : Strategy) (k : K) (f : Attack) : ℝ :=
  mean x y (fun i j ω => if rowKey t key i j ω = k then
    margin (atTime t f i) j ω - margin i j ω else 0)

def col (t : ℕ) (key : Group K) (x y : Strategy) (k : K) (f : Attack) : ℝ :=
  mean x y (fun i j ω => if colKey t key i j ω = k then
    margin i j ω - margin i (atTime t f j) ω else 0)

theorem noop (t : ℕ) : atTime t id = id := funext (Cut.identity _)

omit [Fintype K] in
theorem idle (t : ℕ) (key : Group K) : chooseBy t key (fun _ => id) = id := noop t

theorem map_id (s : Strategy) : stdSimplex.map id s = s := by
  apply Subtype.ext
  funext i
  simp [stdSimplex.map]
  rfl

theorem row_sum (t : ℕ) (ht : t ≤ 400) (key : Group K) (x y : Strategy) (a : K → Attack) :
    (∑ k, row t key x y k (a k)) =
      value (stdSimplex.map (chooseBy t key a) x) y - value x y := by
  have eq (i j : Plan) (ω : Chance) :
      margin (atTime t (a (rowKey t key i j ω)) i) j ω =
      margin (chooseBy t key a i) j ω := by
    simpa only [idle,noop,id_eq] using (conditional t ht key a (fun _ => id) i j ω).symm
  unfold row
  rw [sum_mean]
  simp only [Finset.sum_ite_eq,Finset.mem_univ,↓reduceIte,eq]
  rw [mean_sub]
  simpa only [map_id] using congrArg₂ (· - ·)
    (mean_margin x y (chooseBy t key a) id) (mean_margin x y id id)

theorem col_sum (t : ℕ) (ht : t ≤ 400) (key : Group K) (x y : Strategy) (c : K → Attack) :
    (∑ k, col t key x y k (c k)) =
      value x y - value x (stdSimplex.map (chooseBy t key c) y) := by
  have eq (i j : Plan) (ω : Chance) :
      margin i (atTime t (c (colKey t key i j ω)) j) ω =
      margin i (chooseBy t key c j) ω := by
    simpa only [idle,noop,id_eq] using (conditional t ht key (fun _ => id) c i j ω).symm
  unfold col
  rw [sum_mean]
  simp only [Finset.sum_ite_eq,Finset.mem_univ,↓reduceIte,eq]
  rw [mean_sub]
  simpa only [map_id] using congrArg₂ (· - ·)
    (mean_margin x y id id) (mean_margin x y id (chooseBy t key c))

variable {A : Type} [Fintype A] [Nonempty A]

/-- The highest individual *expected contribution* in each cell, with
separate choices for the two seats. -/
def best (menu : A → Attack) (g : Attack → ℝ) : ℝ :=
  Finset.univ.sup' Finset.univ_nonempty (fun a => g (menu a))

def bound (t : ℕ) (key : Group K) (menu : A → Attack) (x y : Strategy) : ℝ :=
  (∑ k, best menu (row t key x y k)) + ∑ k, best menu (col t key x y k)

omit [Fintype K] in
theorem best_learned (menu : A → Attack) (g : K → Attack → ℝ) :
    ∃ a : K → A, ∀ k, best menu (g k) = g k (menu (a k)) := by
  have h (k : K) : ∃ i : A, best menu (g k) = g k (menu i) := by
    obtain ⟨i,_,hi⟩ := Finset.exists_mem_eq_sup' Finset.univ_nonempty
      (fun j => g k (menu j))
    exact ⟨i,hi⟩
  exact ⟨fun k => (h k).choose, fun k => (h k).choose_spec⟩

theorem attained (t : ℕ) (ht : t ≤ 400) (key : Group K) (menu : A → Attack) (x y : Strategy) :
    ∃ a c : K → A, bound t key menu x y =
      value (stdSimplex.map (chooseBy t key (menu ∘ a)) x) y -
      value x (stdSimplex.map (chooseBy t key (menu ∘ c)) y) := by
  obtain ⟨a,ha⟩ := best_learned menu (row t key x y)
  obtain ⟨c,hc⟩ := best_learned menu (col t key x y)
  refine ⟨a,c,?_⟩
  simp only [bound,ha,hc]
  rw [row_sum t ht key x y (fun k => menu (a k)),col_sum t ht key x y (fun k => menu (c k))]
  simp only [Function.comp_def]
  ring

theorem certified (t : ℕ) (ht : t ≤ 400) (key : Group K) (menu : A → Attack)
    (x y : Strategy) (ε : ℝ) (h : ∀ a b, value a y - value x b ≤ ε) :
    bound t key menu x y ≤ ε := by
  obtain ⟨a,c,eq⟩ := attained t ht key menu x y
  exact eq.le.trans (h _ _)

theorem le_best (menu : A → Attack) (g : Attack → ℝ) (a : A) :
    g (menu a) ≤ best menu g :=
  Finset.le_sup' (fun i => g (menu i)) (Finset.mem_univ a)

/-- No assignment of menu entries to cells attains a larger crossed gain. -/
theorem optimal (t : ℕ) (ht : t ≤ 400) (key : Group K) (menu : A → Attack)
    (x y : Strategy) (a c : K → A) :
    value (stdSimplex.map (chooseBy t key (menu ∘ a)) x) y -
    value x (stdSimplex.map (chooseBy t key (menu ∘ c)) y) ≤ bound t key menu x y := by
  have h : (∑ k, row t key x y k ((menu ∘ a) k)) +
      (∑ k, col t key x y k ((menu ∘ c) k)) ≤ bound t key menu x y :=
    add_le_add (Finset.sum_le_sum fun k _ => le_best menu _ (a k))
      (Finset.sum_le_sum fun k _ => le_best menu _ (c k))
  rw [row_sum t ht key x y (menu ∘ a),col_sum t ht key x y (menu ∘ c)] at h
  rwa [sub_add_sub_cancel] at h

/-- Splitting cells by additional available information never lowers the bound. -/
theorem refinement {L : Type} [Fintype L] (t : ℕ) (ht : t ≤ 400)
    (key : Group K) (fine : Group L) (project : L → K)
    (h : ∀ i s v, key i s v = project (fine i s v)) (menu : A → Attack)
    (x y : Strategy) : bound t key menu x y ≤ bound t fine menu x y := by
  obtain ⟨a,c,eq⟩ := attained t ht key menu x y
  have he (f : K → A) : chooseBy t key (menu ∘ f) =
      chooseBy t fine (menu ∘ f ∘ project) := by
    simp only [chooseBy,h,Function.comp_def]
  rw [eq,he,he]
  exact optimal t ht fine menu x y _ _

/-- Adding candidate continuations does not weaken the certificate. -/
theorem extend {B : Type} [Fintype B] [Nonempty B] (t : ℕ) (ht : t ≤ 400)
    (key : Group K) (m : A → Attack) (m' : B → Attack) (embed : A → B)
    (h : ∀ a, m a = m' (embed a)) (x y : Strategy) :
    bound t key m x y ≤ bound t key m' x y := by
  obtain ⟨a,c,eq⟩ := attained t ht key m x y
  rw [eq,show m = m' ∘ embed from funext h]
  exact optimal t ht key m' x y (embed ∘ a) (embed ∘ c)

theorem fixed (t : ℕ) (ht : t ≤ 400) (key : Group K) (x y : Strategy) (f g : Attack) :
    (∑ k, row t key x y k f) + (∑ k, col t key x y k g) =
      value (stdSimplex.map (atTime t f) x) y - value x (stdSimplex.map (atTime t g) y) := by
  rw [row_sum t ht key x y (fun _ => f),col_sum t ht key x y (fun _ => g)]
  change value (stdSimplex.map (atTime t f) x) y - value x y +
    (value x y - value x (stdSimplex.map (atTime t g) y)) = _
  ring

theorem dominates (t : ℕ) (ht : t ≤ 400) (key : Group K) (menu : A → Attack)
    (x y : Strategy) (a c : A) :
    value (stdSimplex.map (atTime t (menu a)) x) y -
    value x (stdSimplex.map (atTime t (menu c)) y) ≤ bound t key menu x y := by
  rw [← fixed t ht key]
  exact add_le_add (Finset.sum_le_sum fun _ _ => le_best menu _ a)
    (Finset.sum_le_sum fun _ _ => le_best menu _ c)

/-- If in even one cell either seat has a strictly better continuation,
pooling improves strictly over the specified fixed deviation pair. -/
theorem strict (t : ℕ) (ht : t ≤ 400) (key : Group K) (menu : A → Attack)
    (x y : Strategy) (a c d : A) (k : K)
    (h : row t key x y k (menu a) < row t key x y k (menu d) ∨
         col t key x y k (menu c) < col t key x y k (menu d)) :
    value (stdSimplex.map (atTime t (menu a)) x) y -
    value x (stdSimplex.map (atTime t (menu c)) y) < bound t key menu x y := by
  rw [← fixed t ht key]
  rcases h with h|h
  · exact add_lt_add_of_lt_of_le (Finset.sum_lt_sum (fun _ _ => le_best menu _ a)
      ⟨k,Finset.mem_univ _,h.trans_le (le_best menu _ d)⟩)
      (Finset.sum_le_sum fun _ _ => le_best menu _ c)
  · exact add_lt_add_of_le_of_lt (Finset.sum_le_sum fun _ _ => le_best menu _ a)
      (Finset.sum_lt_sum (fun _ _ => le_best menu _ c)
      ⟨k,Finset.mem_univ _,h.trans_le (le_best menu _ d)⟩)

theorem stock_floor (h : History) (n : ℕ) : 44 ≤ (replay h n).left + n := by
  induction n with
  | zero => exact le_rfl
  | succ n ih =>
    rw [replay]
    split
    · omega
    · unfold advance
      split <;> split <;> dsimp only <;> omega

theorem guard_early (i : Info) (x : Plan) (ht : i.ply.val < 42) :
    Guard.policy x i = x i := by
  rw [Guard.policy,if_neg]
  rintro ⟨_,endPly|⟨u,hu,sig⟩|flag⟩
  · rw [endPly] at ht; contradiction
  · have h := stock_floor i.past u.val
    have left : (replay i.past u.val).left ≠ 2 := by omega
    apply sig
    unfold Filter.signal
    split <;> simp [left]
  · have h := stock_floor i.past i.ply.val
    have e := flag.1
    simp only [proxy,List.length_replicate] at e
    omega

theorem guard_atTime (t : ℕ) (ht : t ≤ 42) : atTime t Guard.policy = Guard.policy := by
  funext x i
  by_cases hr : i.round = 2
  · by_cases he : t ≤ i.ply.val
    · simp [atTime,Cut.splice,hr,show 400-(400-t) ≤ i.ply.val by omega]
    · rw [atTime,Cut.splice,if_neg (by omega),guard_early _ _ (by omega)]
  · simp [atTime,Cut.splice,hr,Guard.policy]

theorem bill_atTime (t : ℕ) (ht : t ≤ 42) : atTime t LastBill.policy = LastBill.policy := by
  funext x i
  by_cases hr : i.round = 2
  · by_cases he : t ≤ i.ply.val
    · simp [atTime,Cut.splice,hr,show 400-(400-t) ≤ i.ply.val by omega]
    · have h := stock_floor i.past i.ply.val
      have ne : (proxy i).stock.length ≠ 1 := by
        simp only [proxy,List.length_replicate]
        omega
      rw [atTime,Cut.splice,if_neg (by omega)]
      simp [LastBill.policy,Cut.splice,hr,LastBill.close,ne]
  · simp [atTime,Cut.splice,hr,LastBill.policy]

theorem pair_atTime (t : ℕ) (ht : t ≤ 42) : atTime t Close.close = Close.close := by
  funext x i
  by_cases hr : i.round = 2
  · by_cases he : t ≤ i.ply.val
    · simp [atTime,Cut.splice,hr,show 400-(400-t) ≤ i.ply.val by omega]
    · have h := stock_floor i.past i.ply.val
      have ne : 2 < (proxy i).stock.length := by
        simp only [proxy,List.length_replicate]
        omega
      rw [atTime,Cut.splice,if_neg (by omega)]
      rw [Close.close,if_pos hr,Close.idle _ _ _ (by omega) (fun h => ne.ne h.1.symm)]
  · simp [atTime,Cut.splice,hr,Close.close]

inductive OptionSet where
  | stay | guard | bill | pair
  deriving Fintype, Inhabited

def menu : OptionSet → Attack
  | .stay => id
  | .guard => Guard.policy
  | .bill => LastBill.policy
  | .pair => Close.close

theorem lower (t : ℕ) (ht : t ≤ 42) (key : Group K) (x y : Strategy) :
    max (value (Guard.cert.F x) y - value x (Guard.cert.G y))
      (mean x y LastBill.audit) ≤ bound t key menu x y := by
  apply max_le
  · have h := dominates t (by omega) key menu x y .guard .guard
    simp only [menu,guard_atTime t ht] at h
    exact h
  · rw [LastBill.expected]
    have h := dominates t (by omega) key menu x y .bill .bill
    simp only [menu,bill_atTime t ht] at h
    exact h

theorem two_lower (t : ℕ) (ht : t ≤ 42) (key : Group K) (x y : Strategy) :
    mean x y TwoBill.audit ≤ bound t key menu x y := by
  rw [TwoBill.expected]
  have h := dominates t (by omega) key menu x y .pair .pair
  simp only [menu,pair_atTime t ht] at h
  exact h

theorem sandwich (t : ℕ) (ht : t ≤ 42) (key : Group K) (x y : Strategy)
    (ε : ℝ) (h : ∀ a b, value a y - value x b ≤ ε) :
    max (max (value (Guard.cert.F x) y - value x (Guard.cert.G y))
      (mean x y LastBill.audit)) (mean x y TwoBill.audit) ≤ bound t key menu x y ∧
      bound t key menu x y ≤ ε :=
  ⟨max_le (lower t ht key x y) (two_lower t ht key x y), certified t (by omega) key menu x y ε h⟩

end LostCities.Finish.Envelope
