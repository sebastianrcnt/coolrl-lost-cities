import LostCities.TreeCount

/-! A lower bound using only discards. After 43 stock draws at least
four piles are nonempty. A missing color forces cards into the active hand. -/
noncomputable section
open scoped Classical
namespace LostCities.Tree
open Sequence OpenChoice LastTurn

def indicator (k : Color) (c : Card) : ℕ := if color c = k then 1 else 0

theorem twelve (k : Color) : ∑ c, indicator k c = 12 := by
  revert k
  decide +kernel

structure Clean (b : Board) : Prop where
  conserved : ∀ k, total (indicator k) b = 12
  sorted : ∀ k c, c ∈ b.pile k → color c = k
  bare : ∀ p k, b.cols p k = []
  size : supply b = 44

theorem initial (d : Deal) (p : Bool) (past : Bool → History) : Clean (deal d p past) := by
  constructor
  · intro k; rw [deal_total,twelve]
  · simp [deal]
  · intros; rfl
  · simp [deal,supply,piles,Card]

theorem preserve {b : Board} (ok : Clean b) (r : Round) (t : Ply)
    (live : b.stock ≠ []) (m : Move) (leg : legal b m = true) (discard : m.place = false) :
    Clean (step b r t m) := by
  constructor
  · intro k; rw [step_total _ _ _ _ _ live,ok.conserved]
  · let a := b.hand b.actor m.slot
    let u := Function.update b.pile (color a) (a :: b.pile (color a))
    have good (k c) (h : c ∈ u k) : color c = k := by
      by_cases e : k = color a
      · subst k
        simp [u] at h
        rcases h with rfl|h
        · rfl
        exact ok.sorted _ _ h
      exact ok.sorted _ _ (by simpa [u,e] using h)
    intro k c h
    cases he : m.source with
    | none =>
      have e : (step b r t m).pile = u := by simp only [step,resolve_fixed b m leg,discard,he]; rfl
      rw [e] at h
      exact good k c h
    | some j =>
      have e : (step b r t m).pile = Function.update u j (b.pile j).tail := by
        simp only [step,resolve_fixed b m leg,discard,he,drawFrom]; rfl
      rw [e] at h
      by_cases z : k = j
      · subst k; rw [Function.update_self] at h
        exact ok.sorted _ _ (List.mem_of_mem_tail h)
      exact good _ _ (by simpa [z] using h)
  · intro p k
    simp [step,resolve_fixed b m leg,discard,ok.bare]
  · have e := (resources_exact b r t m leg).2
    simpa [discard,ok.size] using e

private theorem count_pile {b : Board} (ok : Clean b) (k : Color) :
    rowsWorth (indicator k) b.pile = (b.pile k).length := by
  have each (j : Color) (l : List Card) (h : ∀ c ∈ l, color c = j) :
      worth (indicator k) l = if j = k then l.length else 0 := by
    induction l with
    | nil => simp [worth]
    | cons a l ih =>
      have h1 := h a (by simp)
      have h2 := ih (fun c hc => h c (by simp [hc]))
      change indicator k a + worth (indicator k) l = _
      simp only [h2,indicator,h1,List.length_cons]
      split <;> omega
  unfold rowsWorth
  simp_rw [fun j => each j (b.pile j) (ok.sorted j)]
  simp

theorem cap {b : Board} (ok : Clean b) (k : Color) : (b.pile k).length ≤ 12 := by
  have e := ok.conserved k
  unfold total at e
  rw [count_pile ok] at e
  omega

theorem missing {b : Board} (ok : Clean b) (one : b.stock.length = 1)
    (k : Color) (empty : b.pile k = []) :
    3 ≤ handWorth (indicator k) (b.hand b.actor) := by
  have e := ok.conserved k
  have small (p) : handWorth (indicator k) (b.hand p) ≤ 8 := by
    calc
      _ ≤ ∑ _ : Fin 8, (1:ℕ) := Finset.sum_le_sum fun i _ => by unfold indicator; split <;> decide
      _ = _ := by simp
  have hs : worth (indicator k) b.stock ≤ 1 := by
    obtain ⟨c,hc⟩ := List.length_eq_one_iff.mp one
    rw [hc]; simp [worth,indicator]; split <;> decide
  have zero : tableWorth (indicator k) b.cols = 0 := by simp [tableWorth,rowsWorth,ok.bare,worth]
  unfold total handsWorth at e
  rw [count_pile ok,empty,zero,Fintype.sum_bool,List.length_nil] at e
  have a := small true
  have d := small false
  cases b.actor <;> omega

theorem exceptional {b : Board} (ok : Clean b) (one : b.stock.length = 1) :
    ∃ k : Color, ∀ j, j ≠ k → 2 ≤ (b.pile j).length := by
  obtain ⟨k,_,least⟩ := Finset.univ.exists_min_image (fun k => (b.pile k).length) Finset.univ_nonempty
  refine ⟨k,?_⟩
  intro j ne
  by_contra! bad
  have small := least j (Finset.mem_univ j)
  have eq (i : Color) : (b.pile i).length + (if i = k then 11 else 0) +
      (if i = j then 11 else 0) ≤ 12 := by
    have h := cap ok i
    split_ifs <;> subst_vars <;> first | contradiction | omega
  have a := Finset.sum_le_sum (s := Finset.univ) (fun i _ => eq i)
  simp only [Finset.sum_add_distrib] at a
  have z := ok.size
  unfold supply piles at z
  simp [Color] at a z
  omega

def full (b : Board) := ∀ k, b.pile k ≠ []

def credit (b : Board) : ℕ := if full b then 5 else 4

def fee (b : Board) (r : Round) (t : Ply) (i : Fin 8) (j : Color) : ℕ :=
  edge b r t credit ⟨i,false,some j⟩

theorem refill (b : Board) (r : Round) (t : Ply) (i : Fin 8) (j : Color)
    (hj : 2 ≤ (b.pile j).length) (ne : j ≠ color (b.hand b.actor i))
    (all : ∀ c, c ≠ color (b.hand b.actor i) → b.pile c ≠ []) :
    fee b r t i j = 5 := by
  have live : b.pile j ≠ [] := by intro e; simp [e] at hj
  let m : Move := ⟨i,false,some j⟩
  have leg : legal b m = true := by simp [legal,m,live,ne]
  have f : full (step b r t m) := by
    intro c
    simp only [step,resolve_fixed b m leg,m,drawFrom,Bool.false_eq_true,↓reduceIte]
    by_cases e : c = j
    · subst c
      rw [Function.update_self]
      intro h
      have q := List.length_tail (l := b.pile j)
      rw [h,List.length_nil] at q
      omega
    rw [Function.update_of_ne e]
    by_cases a : c = color (b.hand b.actor i)
    · rw [a,Function.update_self]; simp
    rw [Function.update_of_ne a]
    exact all _ a
  change edge b r t credit m = 5
  rw [edge,if_pos leg,credit,if_pos f]

theorem min_fee (b : Board) (r : Round) (t : Ply) (i : Fin 8) (j : Color)
    (live : b.pile j ≠ []) (ne : j ≠ color (b.hand b.actor i)) :
    4 ≤ fee b r t i j := by
  have leg : legal b ⟨i,false,some j⟩ = true := by simp [legal,live,ne]
  rw [fee,edge,if_pos leg,credit]
  split <;> decide

theorem flow {b : Board} (ok : Clean b) (one : b.stock.length = 1) (r : Round) (t : Ply) :
    30 * credit b ≤ ∑ i, ∑ j, fee b r t i j := by
  obtain ⟨k,big⟩ := exceptional ok one
  have live (j) (ne : j ≠ k) : b.pile j ≠ [] := by
    have a := big j ne
    intro e; simp [e] at a
  let c := fun i => color (b.hand b.actor i)
  have sum (i) (a d : ℕ)
      (h : ∀ j, a ≤ fee b r t i j + (if j = c i then a else 0) + (if j = k then d else 0)) :
      5*a ≤ (∑ j, fee b r t i j) + a + d := by
    have g := Finset.sum_le_sum (s := Finset.univ) (fun j _ => h j)
    simpa [Finset.sum_add_distrib,Color] using g
  by_cases hf : full b
  · have each (i) : 19 ≤ ∑ j, fee b r t i j := by
      have e := sum i 5 1 (by
        intro j
        by_cases ne : j = c i
        · rw [if_pos ne]; omega
        rw [if_neg ne]
        by_cases jk : j = k
        · rw [if_pos jk]
          have q := min_fee b r t i j (hf j) ne
          omega
        rw [refill b r t i j (big j jk) ne (fun a _ => hf a)]
        omega)
      omega
    have h := Finset.sum_le_sum (s := Finset.univ) (fun i _ => each i)
    rw [credit,if_pos hf]
    simp only [Finset.sum_const,Finset.card_univ,Fintype.card_fin,smul_eq_mul] at h
    omega
  · have miss : b.pile k = [] := by
      by_contra ne
      exact hf fun j => if e : j = k then e.symm ▸ ne else live j e
    have each (i) : 12 + 8 * indicator k (b.hand b.actor i) ≤ ∑ j, fee b r t i j := by
      by_cases e : c i = k
      · have q := sum i 5 0 (by
          intro j
          split
          · omega
          rename_i ne
          have jk : j ≠ k := by rw [← e]; exact ne
          rw [refill b r t i j (big j jk) ne (fun a ha => live a (by rw [← e]; exact ha))]
          omega)
        rw [indicator,if_pos e]
        omega
      · have q := sum i 4 4 (by
          intro j
          split
          · omega
          rename_i ne
          split
          · omega
          rename_i jk
          have a := min_fee b r t i j (live j jk) ne
          omega)
        rw [indicator,if_neg e]
        omega
    have h := Finset.sum_le_sum (s := Finset.univ) (fun i _ => each i)
    simp only [Finset.sum_add_distrib,Finset.sum_const,Finset.card_univ,Fintype.card_fin,
      smul_eq_mul,← Finset.mul_sum] at h
    have a := missing ok one k miss
    unfold handWorth at a
    rw [credit,if_neg hf]
    omega

end LostCities.Tree
