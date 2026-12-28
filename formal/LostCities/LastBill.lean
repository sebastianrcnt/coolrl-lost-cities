import LostCities.Recall

/-! Exact expected exploitability certificate from the first decision
at one stock card in the third round, including any gifted reply. -/
noncomputable section
open scoped Classical
namespace LostCities.Finish.LastBill
open LastTurn Counts

def close (x : Plan) : Plan := fun u =>
  if (proxy u).stock.length = 1 then Close.close x u else x u

def policy := Cut.splice 400 close

def gift (x y : Plan) (s : Bool → Starts) (n : ℕ) (b : Board) : ℤ :=
  if EndsHere b n (chosen x y s n b) then 0 else
    let d := go x y s n b
    gain d (select (view d s (n-1)))

/-- Count only the first such visit. A stock draw can be declined several
times in the same game. Stacking those charges would double count. -/
def bill (x y : Plan) (s : Bool → Starts) : ℕ → Board → ℤ
  | 0, _ => 0
  | n+1, b =>
    if b.stock.isEmpty then 0 else if b.stock.length = 1 then
      Close.loss x y s n b + gift x y s n b
    else bill x y s n (go x y s n b)

def audit (x y : Plan) (ω : Chance) :=
  bill x y (setup x y ω) 400 (beginFinal ω (pre x y ω))

theorem agree (x y : Plan) (s : Bool → Starts) (n : ℕ) (b : Board) (p : Bool)
    (hn : n ≤ 400) (hc : Consistent b (400-n)) (hs : b.stock.length ≤ 1) :
    play (if p then x else close x) (if p then close y else y) 2 s n b =
      Close.outcome x y s n b p := by
  induction n generalizing b with
  | zero => rfl
  | succ n ih =>
    have ht : (turn n).val = 400-(n+1) := by simp only [turn]; omega
    rw [← ht] at hc
    unfold Close.outcome
    rw [unfold_play,unfold_play]
    split
    · rfl
    rename_i live
    have hd : b.stock.length = 1 := by
      have hb : b.stock ≠ [] := by simpa using live
      have := List.length_pos_iff.mpr hb; omega
    have eq (a : Plan) : close a (view b s n) = Close.close a (view b s n) := by
      simp only [close,(same b s n hc).2.2.2.2,hd,↓reduceIte]
    have move : go (if p then x else close x) (if p then close y else y) s n b =
        go (Close.left p x) (Close.right p y) s n b := by
      cases p <;> cases h : b.actor <;> simp [Close.left,Close.right,go,chosen,h,eq]
    rw [move]
    refine ih _ (by omega) ?_ ?_
    · rw [show 400-n = (turn n).val+1 by omega]
      exact next b _ _ hc
    · unfold go
      generalize chosen _ _ _ _ _ = a
      cases h : (resolve b a).source <;> simp [step,h,drawFrom,hd]

theorem charge (x y : Plan) (s : Bool → Starts) (n : ℕ) (b : Board)
    (hn : n < 400) (hc : Consistent b (turn n).val) (hs : b.stock.length = 1) :
    Close.contrast x y s (n+1) b = Close.loss x y s n b + gift x y s n b := by
  let a := chosen x y s n b
  have live : b.stock ≠ [] := by intro e; simp [e] at hs
  rw [Close.switch,Close.close_value _ _ _ _ _ hc hs,Close.run _ _ _ _ _ hc live,
    if_neg (show b.actor ≠ !b.actor by cases b.actor <;> decide)]
  by_cases ends : EndsHere b n a
  · rw [Close.outcome,end_value _ _ _ _ _ _ ends,gift,if_pos ends,add_zero]; rfl
  cases n with
  | zero => exact (ends (.inl rfl)).elim
  | succ n =>
    let d := step b 2 (turn (n+1)) a
    have hd : d.stock.length = 1 := by
      cases e : (resolve b a).source with
      | none => exact (ends (.inr ⟨hs,e⟩)).elim
      | some k => simp [d,step,e,hs]
    have he : lead d.actor d = -now b 0 a := by
      change points d (!b.actor) - points d (!!b.actor) =
        -(points d b.actor - points d (!b.actor))
      rw [Bool.not_not]; omega
    have flip (u : Board) : lead b.actor u = -lead d.actor u := by
      change points u b.actor - points u (!b.actor) =
        -(points u (!b.actor) - points u (!!b.actor))
      rw [Bool.not_not]; omega
    rw [gift,if_neg ends]
    change now b 0 (select (view b s (n+1))) -
      lead b.actor (Close.outcome x y s (n+1) d d.actor) = _ + gain d (select (view d s n))
    rw [flip,Close.close_value x y s n d (Close.advance b n hn hc a) hd,gain,he,Close.loss]
    unfold a
    omega


theorem equality (x y : Plan) (s : Bool → Starts) (n : ℕ) (b : Board)
    (hn : n ≤ 400) (hc : Consistent b (400-n)) :
    Cut.delta close close x y s n b = bill x y s n b ∧ 0 ≤ bill x y s n b := by
  induction n generalizing b with
  | zero => exact ⟨sub_self _,le_rfl⟩
  | succ n ih =>
    have ht : (turn n).val = 400-(n+1) := by simp only [turn]; omega
    rw [bill]
    by_cases live : b.stock.isEmpty = true
    · simp only [Cut.delta,unfold_play,live,↓reduceIte,sub_self,le_refl,and_self]
    rw [if_neg live]
    have hs : b.stock ≠ [] := by simpa using live
    by_cases hd : b.stock.length = 1
    · rw [if_pos hd]
      have l := agree x y s (n+1) b false hn hc hd.le
      have r := agree x y s (n+1) b true hn hc hd.le
      have eq : Cut.delta close close x y s (n+1) b = Close.contrast x y s (n+1) b := by
        simp only [Bool.false_eq_true,↓reduceIte] at l r
        rw [Cut.delta,l,r]; rfl
      rw [← ht] at hc
      rw [eq,← charge x y s n b hn hc hd]
      exact ⟨rfl,(Close.loss_nonneg x y s n b hc hs).trans (Close.one x y s n hn b hc hd)⟩
    rw [if_neg hd]
    rw [← ht] at hc
    have move (a : Plan) : close a (view b s n) = a (view b s n) := by
      simp [close,(same b s n hc).2.2.2.2,hd]
    have l : go (close x) y s n b = go x y s n b := by
      unfold go chosen; split <;> simp only [move]
    have r : go x (close y) s n b = go x y s n b := by
      unfold go chosen; split <;> simp only [move]
    have eq : Cut.delta close close x y s (n+1) b =
        Cut.delta close close x y s n (go x y s n b) := by
      simp only [Cut.delta,unfold_play,if_neg live,l,r]
    rw [eq]
    apply ih _ (by omega)
    rw [show 400-n = (turn n).val+1 by omega]
    exact next b _ _ hc

theorem spread (x y : Plan) (ω : Chance) :
    margin (policy x) y ω - margin x (policy y) ω = audit x y ω ∧ 0 ≤ audit x y ω := by
  rw [policy,Cut.initial_eq,Cut.at_cut 400 le_rfl]
  exact equality x y _ 400 _ le_rfl (initial _ _ _)

def cert : Comparison :=
  ⟨policy,policy,fun i j ω => sub_nonneg.mp ((spread i j ω).1.symm ▸ (spread i j ω).2)⟩

theorem expected (x y : Strategy) :
    Recall.mean x y audit = value (cert.F x) y - value x (cert.G y) := by
  rw [show audit = (fun i j ω => margin (policy i) (id j) ω - margin (id i) (policy j) ω)
       from funext (fun i => funext (fun j => funext (fun ω => (spread i j ω).1.symm))),
    Recall.mean_sub,Recall.mean_margin x y policy id,Recall.mean_margin x y id policy]
  have eid (a : Strategy) : stdSimplex.map id a = a := by
    apply Subtype.ext
    funext i; simp [stdSimplex.map]; rfl
  rw [eid,eid]; rfl

theorem bound (x y : Strategy) (ε : ℝ) (h : ∀ a b, value a y - value x b ≤ ε) :
    0 ≤ Recall.mean x y audit ∧ Recall.mean x y audit ≤ ε := by
  rw [expected]
  exact ⟨sub_nonneg.mpr (cert.ordered x y),h _ _⟩

end LostCities.Finish.LastBill
