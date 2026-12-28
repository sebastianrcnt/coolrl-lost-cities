import LostCities.Visit

/-! A conservation law for every card-weight function. In particular, if
the hidden rank sum is zero in one history, it is zero in all histories
with the same information. -/
namespace LostCities.OpenChoice
open LastTurn Counts Finish

def worth (w : Card → ℕ) (l : List Card) := (l.map w).sum
def handWorth (w : Card → ℕ) (h : Hand) := ∑ i, w (h i)
def rowsWorth (w : Card → ℕ) (v : Color → List Card) := ∑ i, worth w (v i)
def handsWorth (w : Card → ℕ) (h : Bool → Hand) := ∑ p, handWorth w (h p)
def tableWorth (w : Card → ℕ) (cols : Bool → Color → List Card) :=
  ∑ p, rowsWorth w (cols p)
def total (w : Card → ℕ) (b : Board) :=
  handsWorth w b.hand + worth w b.stock + rowsWorth w b.pile + tableWorth w b.cols

theorem swap_sum {ι α : Type} [Fintype ι] [DecidableEq ι] (w : α → ℕ)
    (v : ι → α) (j : ι) (a : α) :
    (∑ i, w (Function.update v j a i)) + w (v j) = (∑ i, w (v i)) + w a := by
  have eq : ∑ i ∈ Finset.univ.erase j, w (Function.update v j a i) =
      ∑ i ∈ Finset.univ.erase j, w (v i) := by
    exact Finset.sum_congr rfl fun i h => by rw [Function.update_of_ne (Finset.mem_erase.mp h).1]
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ j),eq,Function.update_self,
    ← Finset.add_sum_erase _ (fun i => w (v i)) (Finset.mem_univ j)]
  omega

theorem swap_hand (w : Card → ℕ) (b : Board) (j : Fin 8) (c : Card) :
    handsWorth w (Function.update b.hand b.actor (Function.update (b.hand b.actor) j c)) +
      w (b.hand b.actor j) = handsWorth w b.hand + w c := by
  have h := swap_sum (handWorth w) b.hand b.actor (Function.update (b.hand b.actor) j c)
  have e := swap_sum w (b.hand b.actor) j c
  unfold handsWorth handWorth at *
  omega

theorem push_card (w : Card → ℕ) (u : Color → List Card) (c : Card) :
    rowsWorth w (Function.update u (color c) (c :: u (color c))) = rowsWorth w u + w c := by
  have h := swap_sum (worth w) u (color c) (c :: u (color c))
  have eq : worth w (c :: u (color c)) = w c + worth w (u (color c)) := rfl
  unfold rowsWorth
  omega

theorem push_board (w : Card → ℕ) (b : Board) (c : Card) :
    tableWorth w (Function.update b.cols b.actor
      (Function.update (b.cols b.actor) (color c) (c :: b.cols b.actor (color c)))) =
      tableWorth w b.cols + w c := by
  have h := swap_sum (rowsWorth w) b.cols b.actor
    (Function.update (b.cols b.actor) (color c) (c :: b.cols b.actor (color c)))
  have e := push_card w (b.cols b.actor) c
  unfold tableWorth
  omega

theorem take_one (w : Card → ℕ) (l : List Card) (hs : l ≠ []) :
    worth w l.tail + w (l.headD 0) = worth w l := by
  cases l with
  | nil => contradiction
  | cons c cs => simp [worth,add_comm]

theorem take_pile (w : Card → ℕ) (u : Color → List Card) (i : Color)
    (v : List Card) (hv : v ≠ []) (he : u i = v) :
    rowsWorth w (Function.update u i v.tail) + w (v.headD 0) = rowsWorth w u := by
  have h := swap_sum (worth w) u i v.tail
  rw [he] at h
  have e := take_one w v hv
  unfold rowsWorth
  omega

theorem step_total (w : Card → ℕ) (b : Board) (r : Round) (t : Ply) (a : Move)
    (live : b.stock ≠ []) : total w (step b r t a) = total w b := by
  let m := resolve b a
  let c := b.hand b.actor m.slot
  let u := if m.place then b.pile else Function.update b.pile (color c) (c :: b.pile (color c))
  let v := if m.place then
    Function.update b.cols b.actor
      (Function.update (b.cols b.actor) (color c) (c :: b.cols b.actor (color c))) else b.cols
  let src := drawFrom b m
  have hp : rowsWorth w u + tableWorth w v = rowsWorth w b.pile + tableWorth w b.cols + w c := by
    unfold u v
    split
    · rw [push_board]; omega
    · rw [push_card]; omega
  have hl : legal b m = true := resolve_legal b a live
  have hh := swap_hand w b m.slot (src.headD 0)
  change _ + w c = _ at hh
  change handsWorth w (Function.update b.hand b.actor (Function.update (b.hand b.actor)
    m.slot (src.headD 0))) + worth w (if m.source.isSome then b.stock else src.tail) +
    rowsWorth w (match m.source with | none => u | some k => Function.update u k src.tail) +
    tableWorth w v = _
  unfold total
  have hs : src ≠ [] := draw_available b m hl
  cases he : m.source with
  | none =>
    have eq : src = b.stock := by simp [src,drawFrom,he]
    have hand := take_one w src hs
    rw [eq] at hand hh ⊢
    simp only [Option.isSome_none,Bool.false_eq_true,↓reduceIte]
    omega
  | some k =>
    have eq : u k = src := by
      simp only [u,src,drawFrom,he]
      split
      · rfl
      · rename_i bad
        have h : k ≠ color c := by
          have hh := (Bool.and_eq_true_iff.mp hl).2
          simp [he,bad] at hh
          exact hh.2
        rw [Function.update_of_ne h]
    have pile := take_pile w u k src hs eq
    simp only [Option.isSome_some,↓reduceIte]
    omega

def raw (d : Deal) (p : Bool) : List Card :=
  List.ofFn fun i : Fin 8 => d ⟨i.val + (if p then 8 else 0),by split <;> omega⟩

theorem raw_hand (w : Card → ℕ) (d : Deal) (p : Bool) :
    handWorth w (initialHand d p) = worth w (raw d p) := by
  have eq : List.ofFn (initialHand d p) = (raw d p).mergeSort := by
    apply List.ext_getElem
    · simp [raw]
    intro i hi hj
    rw [List.getElem_ofFn]
    rfl
  have perm := ((List.mergeSort_perm (raw d p) (· ≤ ·)).map w).sum_eq
  rw [← eq,List.map_ofFn,List.sum_ofFn] at perm
  exact perm

theorem decompose (d : Deal) :
    raw d false ++ raw d true = (List.ofFn d).take 16 := by
  apply List.ext_getElem
  · simp [raw]
  intro j hj hk
  rw [List.getElem_take,List.getElem_ofFn]
  by_cases h : j < 8
  · rw [List.getElem_append_left (by simpa [raw] using h)]
    simp only [raw,List.getElem_ofFn,Bool.false_eq_true,↓reduceIte,Nat.add_zero]
  · rw [List.getElem_append_right (by simp [raw]; omega)]
    simp only [raw,List.getElem_ofFn,List.length_ofFn,↓reduceIte]
    exact congrArg d (Fin.ext (Nat.sub_add_cancel (by omega)))

theorem deal_total (w : Card → ℕ) (d : Deal) (p : Bool) (past : Bool → History) :
    total w (deal d p past) = ∑ i, w i := by
  have eq := List.take_append_drop 16 (List.ofFn d)
  rw [← decompose] at eq
  have weight := congrArg (worth w) eq
  simp only [worth,List.map_append,List.sum_append] at weight
  conv_rhs at weight => rw [List.map_ofFn,List.sum_ofFn]
  change _ = ∑ i, w (d i) at weight
  rw [Equiv.sum_comp d w] at weight
  simp only [total,deal,handsWorth,Fintype.sum_bool,raw_hand,tableWorth,rowsWorth]
  simp only [worth,List.map_nil,List.sum_nil,Finset.sum_const_zero]
  omega

theorem visit_total {i j : Plan} {ω : Chance} {n : ℕ} {b : Board}
    (w : Card → ℕ) (h : Visit i j ω n b) : total w b = ∑ c, w c := by
  induction h with
  | first => exact deal_total _ _ _ _
  | more _ live _ ih => exact (step_total w _ _ _ _ live).trans ih

/-- Identical observations for the mover determine the combined multiset of
stock and opposing hand, expressed here via arbitrary weights. -/
theorem hidden_sum {i j x y : Plan} {ω ν : Chance} {n : ℕ} {a b : Board}
    (w : Card → ℕ) (ha : Visit i j ω (n+1) a) (hb : Visit x y ν (n+1) b)
    (sameView : view a (setup i j ω) n = view b (setup x y ν) n)
    (actor : a.actor = true) :
    handWorth w (a.hand false) + worth w a.stock =
      handWorth w (b.hand false) + worth w b.stock := by
  have ht : b.actor = true := (congrArg Info.seat sameView).symm.trans actor
  have hand : a.hand true = b.hand true := by
    rw [← actor] -- avoid unfolding the transcript
    have he : a.hand a.actor = b.hand b.actor := congrArg Info.hand sameView
    rw [he,ht,actor]
  have ca := (visit_inv ha).2
  have cb := (visit_inv hb).2
  have he : a.past a.actor = b.past b.actor := congrArg Info.past sameView
  have eq : table a = table b := by rw [← ca a.actor,← cb b.actor,he]
  have pile : a.pile = b.pile := congrArg Table.piles eq
  have cols : a.cols = b.cols := congrArg Table.cols eq
  have sum := (visit_total w ha).trans (visit_total w hb).symm
  simp only [total,handsWorth,Fintype.sum_bool,pile,cols,hand] at sum
  omega

theorem zero_hidden (b : Board) :
    handWorth rank (b.hand false) + worth rank b.stock = 0 ↔
      (∀ j, rank (b.hand false j) = 0) ∧ (∀ c ∈ b.stock, rank c = 0) := by
  rw [Nat.add_eq_zero_iff,handWorth,worth,
    Finset.sum_eq_zero_iff_of_nonneg (by intros;omega),List.sum_eq_zero_iff]
  simp

end LostCities.OpenChoice
