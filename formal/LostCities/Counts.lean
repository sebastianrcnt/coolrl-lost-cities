import LostCities.Results

/-! Forced last ply versus voluntarily ending the last round by taking the
last card. The payoff comparisons use the acting player's perspective. -/
namespace LostCities.Counts

def opened (b : Board) (p : Bool) : ℕ :=
  ∑ k : Color, if b.cols p k = [] then 0 else 1

theorem opened_le_five (b : Board) (p : Bool) : opened b p ≤ 5 := by
  unfold opened
  calc
    _ ≤ ∑ _ : Color, (1 : ℕ) := Finset.sum_le_sum fun k _ => by split <;> simp
    _ = 5 := by simp [Color]

def discard (m : Move) : Move := ⟨m.slot,false,none⟩

theorem legal_discard (b : Board) (hs : b.stock ≠ []) (m : Move) :
    legal b (discard m) = true := by simp [discard,legal,hs]

private theorem single_loss (c : Card) : score [c] ≤ -10 := by
  have hr : rank c ≤ 10 := by unfold rank; split <;> omega
  by_cases e : rank c = 0
  · simp [score,e]
  · simp [score,e]; omega

theorem unchanged_other (b : Board) (t : Ply) (m : Move) :
    (step b 2 t m).cols (!b.actor) = b.cols (!b.actor) := by
  simp only [step]
  split
  · cases b.actor <;> simp
  · rfl

theorem unchanged_discard (b : Board) (t : Ply) (m : Move) :
    (step b 2 t (discard m)).cols = b.cols := by
  simp only [step,resolve,discard]
  split <;> rfl

theorem count_mono (b : Board) (t : Ply) (m : Move) :
    opened b b.actor ≤ opened (step b 2 t m) b.actor := by
  apply Finset.sum_le_sum
  intro k _
  by_cases hp : (resolve b m).place = true
  · simp only [step,hp,↓reduceIte,Function.update_self]
    by_cases h : k = color (b.hand b.actor (resolve b m).slot)
    · subst k; simp; split <;> simp
    · rw [Function.update_of_ne h]
  · simp [step,hp]

private theorem new_column (b : Board) (t : Ply) (m : Move)
    (h : opened b b.actor < opened (step b 2 t m) b.actor) :
    ∃ (k : Color) (c : Card), b.cols b.actor k = [] ∧
      (step b 2 t m).cols b.actor = Function.update (b.cols b.actor) k [c] := by
  let c := b.hand b.actor (resolve b m).slot
  let k := color c
  have hh : (resolve b m).place = true := by
    by_contra hn
    simp only [opened,step,hn,↓reduceIte,lt_self_iff_false] at h
  have hc : (step b 2 t m).cols b.actor =
      Function.update (b.cols b.actor) k (c :: b.cols b.actor k) := by
    simp only [step,hh,↓reduceIte,Function.update_self]
    rfl
  have he : b.cols b.actor k = [] := by
    by_contra hn
    apply h.ne
    unfold opened
    rw [hc]
    apply Finset.sum_congr rfl
    intro j _
    by_cases hj : j = k
    · subst j; simp [hn]
    · rw [Function.update_of_ne hj]
  exact ⟨k,c,he,by rw [hc,he]⟩

theorem opening_cost (b : Board) (t : Ply) (m : Move)
    (h : opened b b.actor < opened (step b 2 t m) b.actor) :
    points (step b 2 t m) b.actor + 10 ≤ points b b.actor := by
  obtain ⟨k,c,he,hc⟩ := new_column b t m h
  have diff : points (step b 2 t m) b.actor - points b b.actor = score [c] := by
    unfold points
    rw [hc, ← Finset.sum_sub_distrib, Finset.sum_eq_single k]
    · simp [he,score]
    · intro j _ hj; rw [Function.update_of_ne hj, sub_self]
    · simp
  have := single_loss c
  omega

/-- Actual continuation with n plies remaining *after* the chosen move.
The carry is the score difference for the acting seat on entering round 3. -/
def finalValue (x y : Plan) (s : Bool → Starts) (carry : ℤ)
    (n : ℕ) (b : Board) (m : Move) : ℤ :=
  let t : Ply := ⟨(399 - n) % 400, Nat.mod_lt _ (by decide)⟩
  let last := play x y 2 s n (step b 2 t m)
  carry + points last b.actor - points last (!b.actor)

def Ends (n : ℕ) (b : Board) (m : Move) : Prop :=
  n = 0 ∨ (b.stock.length = 1 ∧ m.source = none)

private theorem finished (x y : Plan) (s : Bool → Starts) (n : ℕ)
    (b : Board) (m : Move) (t : Ply) (he : Ends n b m) :
    play x y 2 s n (step b 2 t m) = step b 2 t m := by
  cases n with
  | zero => rfl
  | succ n =>
    obtain ⟨hs,hd⟩ := he.resolve_left (Nat.succ_ne_zero _)
    have hr : (resolve b m).source = none := by unfold resolve; split <;> simp [hd]
    have ht : b.stock.tail = [] := by simp [← List.length_eq_zero_iff,hs]
    have hh : (step b 2 t m).stock = [] := by simp [step,drawFrom,hr,ht]
    rw [play,hh]; rfl

theorem terminal_open_loss (x y : Plan) (s : Bool → Starts) (carry : ℤ)
    (n : ℕ) (b : Board) (m : Move) (he : Ends n b m)
    (h : opened b b.actor < opened
      (step b 2 ⟨(399-n)%400, Nat.mod_lt _ (by decide)⟩ m) b.actor) :
    finalValue x y s carry n b m + 10 ≤ finalValue x y s carry n b (discard m) := by
  have hd : Ends n b (discard m) := he.imp_right fun h => ⟨h.1,rfl⟩
  have cost := opening_cost _ _ _ h
  simp only [finalValue,finished x y s n b m _ he,finished x y s n b (discard m) _ hd]
  have hp (a : Move) (t : Ply) :
      points (step b 2 t a) (!b.actor) = points b (!b.actor) := by
    unfold points; rw [unchanged_other]
  have hq (t : Ply) : points (step b 2 t (discard m)) b.actor = points b b.actor := by
    unfold points; rw [unchanged_discard]
  rw [hp, hp, hq]
  omega

/-- On ply 400 every score-maximizing legal move preserves the count, for
each current count from zero through five. No policy assumption is needed. -/
theorem optimal_last_ply_count (x y : Plan) (s : Bool → Starts) (carry : ℤ)
    (b : Board) (hs : b.stock ≠ []) (m : Move)
    (best : ∀ a, legal b a = true →
      finalValue x y s carry 0 b a ≤ finalValue x y s carry 0 b m) :
    opened (step b 2 399 m) b.actor = opened b b.actor := by
  apply le_antisymm _ (count_mono b 399 m)
  by_contra! h
  have loss := terminal_open_loss x y s carry 0 b m (.inl rfl) h
  have := best _ (legal_discard b hs m)
  omega

/-- Drawing from stock with one card remaining ends the game.
The statement does not presume that drawing from stock is optimal. -/
theorem last_stock_open_loss (x y : Plan) (s : Bool → Starts) (carry : ℤ)
    (n : ℕ) (b : Board) (hs : b.stock.length = 1) (m : Move) (hd : m.source = none)
    (h : opened b b.actor < opened
      (step b 2 ⟨(399-n)%400, Nat.mod_lt _ (by decide)⟩ m) b.actor) :
    finalValue x y s carry n b m + 10 ≤ finalValue x y s carry n b (discard m) :=
  terminal_open_loss x y s carry n b m (.inr ⟨hs,hd⟩) h

end LostCities.Counts
