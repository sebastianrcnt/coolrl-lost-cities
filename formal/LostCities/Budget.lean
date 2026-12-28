import LostCities.Counts

/-! Turn budgets for newly opened expeditions.
Every bound concerns the columns that were empty at the beginning of the
continuation. Old columns may still score, and the opponent may still lose.
The clock counts actual moves by the specified seat, including discards. -/
namespace LostCities.Budget
open Counts

/-- Newest card first. Positive ranks decrease strictly. -/
def Ordered : List Card → Prop
  | [] => True
  | a :: l => playable l a = true ∧ Ordered l

private theorem rank_le (a : Card) : rank a ≤ 10 := by unfold rank; split <;> omega

private theorem pair_value (a b : Card) (h : playable [b] a = true) :
    rank a + rank b ≤ 19 := by
  simp [playable] at h
  have := rank_le a
  omega

private theorem short_value {l : List Card} (h : Ordered l) (hl : l.length ≤ 2) :
    score l ≤ 0 ∧ (l ≠ [] → score l ≤ -1) ∧
    (l.length = 1 → score l ≤ -10) := by
  match l with
  | [] => simp [score]
  | [a] =>
    have := rank_le a
    by_cases ha : rank a = 0 <;> simp [score,ha]
    omega
  | [a,b] =>
    have := pair_value a b h.1
    by_cases ha : rank a = 0 <;> by_cases hb : rank b = 0 <;> simp [score,ha,hb] <;> omega
  | _::_::_::_ => simp at hl

def active (l : List Card) : ℕ := if l = [] then 0 else 1
def red (l : List Card) : ℕ := if score l < 0 then 1 else 0
def deficit (l : List Card) : ℕ := (-score l).toNat

private theorem loss_bound {l : List Card} (h : Ordered l) :
    3 * active l ≤ l.length + 2 * red l ∧
    3 * active l ≤ l.length + deficit l ∧
    19 * active l ≤ 9 * l.length + deficit l := by
  by_cases he : l = []
  · subst l; simp [active]
  simp only [active,if_neg he,red,deficit]
  by_cases hl : l.length ≤ 2
  · obtain ⟨_,hn,hs⟩ := short_value h hl
    have := hn he
    have : 0 < l.length := List.length_pos_iff.mpr he
    split <;> omega
  · split <;> omega

/-- A column change is recorded only for colors empty at the starting board. -/
def fresh (b d : Board) (p : Bool) (k : Color) : List Card :=
  if b.cols p k = [] then d.cols p k else []

def tally (f : List Card → ℕ) (b d : Board) (p : Bool) : ℕ :=
  ∑ k, f (fresh b d p k)

def net (b d : Board) (p : Bool) : ℤ := ∑ k, score (fresh b d p k)

def plays (x y : Plan) (r : Round) (s : Bool → Starts) (p : Bool) : ℕ → Board → ℕ
  | 0, _ => 0
  | n+1, b =>
    if b.stock.isEmpty then 0 else
    let t : Ply := ⟨(399-n) % 400,Nat.mod_lt _ (by decide)⟩
    let m := (if b.actor then y else x)
      ⟨b.actor,r,t,b.hand b.actor,s b.actor,b.past b.actor⟩
    (if b.actor = p then 1 else 0) + plays x y r s p n (step b r t m)

def depth (b : Board) (p : Bool) := ∑ k, (b.cols p k).length

private theorem step_bound (b : Board) (p : Bool) (r : Round) (t : Ply) (m : Move) :
    depth (step b r t m) p ≤ depth b p + (if b.actor = p then 1 else 0) := by
  by_cases hp : b.actor = p
  · subst p
    simp only [depth,step,↓reduceIte]
    split
    · simp only [Function.update_self,Function.update_apply]
      let k := color (b.hand b.actor (resolve b m).slot)
      have h (j : Color) :
          (if j = k then b.hand b.actor (resolve b m).slot :: b.cols b.actor k
            else b.cols b.actor j).length =
          (b.cols b.actor j).length + (if j = k then 1 else 0) := by
        by_cases he : j = k <;> simp [he]
      unfold k at h
      simp only [h,Finset.sum_add_distrib]
      simp
    · omega
  · simp only [depth,step,hp,↓reduceIte]
    split <;> simp [Function.update_of_ne (Ne.symm hp)]

private theorem step_preserves (b : Board) (r : Round) (t : Ply) (m : Move)
    (live : b.stock ≠ []) (p : Bool) (k : Color) :
    let l := b.cols p k
    let u := (step b r t m).cols p k
    l.length ≤ u.length ∧ (Ordered l → Ordered u) := by
  have hm := (Bool.and_eq_true_iff.mp (resolve_legal b m live)).1
  simp only [step]
  split
  · rename_i place
    by_cases hp : p = b.actor
    · subst p
      rw [Function.update_self]
      by_cases hk : k = color (b.hand b.actor (resolve b m).slot)
      · subst k
        simp [Ordered,place] at hm ⊢
        exact fun h => ⟨hm,h⟩
      · rw [Function.update_of_ne hk]; simp
    · rw [Function.update_of_ne hp]; simp
  · simp

variable (x y : Plan) (r : Round) (s : Bool → Starts) (p : Bool) (n : ℕ) (b : Board)

private theorem preserve :
    let d := play x y r s n b
    depth d p ≤ depth b p + plays x y r s p n b ∧
    ∀ k, (b.cols p k).length ≤ (d.cols p k).length ∧
      (Ordered (b.cols p k) → Ordered (d.cols p k)) := by
  induction n generalizing b with
  | zero => simp [play,plays]
  | succ n ih =>
    dsimp only
    rw [play,plays]
    split
    · simp
    rename_i live
    have hs : b.stock ≠ [] := by simpa using live
    let t : Ply := ⟨(399-n) % 400,Nat.mod_lt _ (by decide)⟩
    let m := (if b.actor then y else x)
      ⟨b.actor,r,t,b.hand b.actor,s b.actor,b.past b.actor⟩
    let a := step b r t m
    obtain ⟨bound,mono⟩ := ih a
    refine ⟨?_,fun k => ?_⟩
    · have mid : depth a p ≤ _ := step_bound b p r t m
      change depth (play x y r s n a) p ≤
        depth b p + ((if b.actor = p then 1 else 0) + plays x y r s p n a)
      omega
    obtain ⟨le,ordered⟩ := step_preserves b r t m hs p k
    exact ⟨le.trans (mono k).1,(mono k).2 ∘ ordered⟩

theorem count_difference :
    let d := play x y r s n b
    tally active b d p + opened b p = opened d p := by
  dsimp only
  unfold tally opened
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro k _
  have le := ((preserve x y r s p n b).2 k).1
  by_cases h : b.cols p k = []
  · simp [active,fresh,h]
  have e : (play x y r s n b).cols p k ≠ [] :=
    List.length_pos_iff.mp ((List.length_pos_iff.mpr h).trans_le le)
  simp [active,fresh,h,e]

theorem card_budget :
    let d := play x y r s n b
    tally List.length b d p ≤ plays x y r s p n b := by
  let d := play x y r s n b
  have hc : tally List.length b d p + depth b p ≤ depth d p := by
    unfold depth tally
    rw [← Finset.sum_add_distrib]
    apply Finset.sum_le_sum
    intro k _
    by_cases h : b.cols p k = []
    · simp [fresh,h]
    simp only [fresh,if_neg h,List.length_nil,zero_add]
    exact ((preserve x y r s p n b).2 k).1
  have bound : depth d p ≤ _ := (preserve x y r s p n b).1
  change tally List.length b d p ≤ _
  omega

theorem fresh_ordered (k : Color) : Ordered (fresh b (play x y r s n b) p k) := by
  unfold fresh
  split
  · rename_i eq
    apply ((preserve x y r s p n b).2 k).2
    rw [eq]; trivial
  · trivial

/-- At least ⌈(3j-t)/2⌉ new expeditions run losses. Their total deficit
before offset by gains elsewhere is at least max(0,3j-t,19j-9t). -/
theorem deficit_bounds :
    let d := play x y r s n b
    let j := opened d p - opened b p
    let t := plays x y r s p n b
    j ≤ t ∧ opened b p + j ≤ 5 ∧
    3*j ≤ t + 2*tally red b d p ∧
    3*j ≤ t + tally deficit b d p ∧
    19*j ≤ 9*t + tally deficit b d p := by
  let d := play x y r s n b
  have h (k : Color) := loss_bound (fresh_ordered x y r s p n b k)
  have active_le (k : Color) : active (fresh b d p k) ≤ (fresh b d p k).length := by
    unfold active
    split
    · omega
    · rename_i ne; exact List.length_pos_iff.mpr ne
  have h₀ : tally active b d p ≤ tally List.length b d p :=
    Finset.sum_le_sum fun k _ => active_le k
  have h₁ : 3*tally active b d p ≤ tally List.length b d p + 2*tally red b d p := by
    simp only [tally,Finset.mul_sum,← Finset.sum_add_distrib]
    exact Finset.sum_le_sum fun k _ => (h k).1
  have h₂ : 3*tally active b d p ≤ tally List.length b d p + tally deficit b d p := by
    simp only [tally,Finset.mul_sum,← Finset.sum_add_distrib]
    exact Finset.sum_le_sum fun k _ => (h k).2.1
  have h₃ : 19*tally active b d p ≤ 9*tally List.length b d p + tally deficit b d p := by
    simp only [tally,Finset.mul_sum,← Finset.sum_add_distrib]
    exact Finset.sum_le_sum fun k _ => (h k).2.2
  have eq : tally active b d p + opened b p = opened d p := count_difference x y r s p n b
  have bound : tally List.length b d p ≤ _ := card_budget x y r s p n b
  have := opened_le_five d p
  dsimp only [d] at *
  omega

/-- The largest possible sum of n decreasing positive ranks bounded by c. -/
def staircase : ℕ → ℕ → ℕ
  | 0, _ => 0
  | n+1, c => c + staircase n (c-1)

def bets (l : List Card) := (l.filter (fun c => rank c == 0)).length
def limit : List Card → ℕ
  | [] => 0
  | a::_ => rank a

private theorem steps {l : List Card} (h : Ordered l) (c : ℕ) (hc : limit l ≤ c) :
    (l.map rank).sum ≤ staircase (l.length-bets l) c := by
  induction l generalizing c with
  | nil => simp
  | cons a l ih =>
    obtain ⟨hp,hl⟩ := h
    change rank a ≤ c at hc
    by_cases hz : rank a = 0
    · have ht : limit l ≤ c := by
        cases l with
        | nil => simp [limit]
        | cons d l =>
          simp [playable,hz] at hp
          simp [limit,hp]
      have he : bets (a::l) = bets l + 1 := by simp [bets,hz]
      simpa only [List.map_cons,List.sum_cons,hz,zero_add,List.length_cons,he,
        Nat.add_sub_add_right] using ih hl c ht
    have ht : limit l ≤ c-1 := by
      cases l with
      | nil => simp [limit]
      | cons d l =>
        simp [playable] at hp
        change rank d ≤ _
        omega
    have he : bets (a::l) = bets l := by simp [bets,hz]
    have hn : bets l ≤ l.length := List.length_filter_le _ _
    rw [List.map_cons,List.sum_cons,List.length_cons,he,
      show l.length + 1 - bets l = (l.length-bets l) + 1 by omega,staircase]
    exact Nat.add_le_add hc (ih hl _ ht)

/-- Best possible score for lengths up through nine. For larger lengths
this function is unused. Up through nine, the optimal number of wagers
never exceeds three, even if we relax the supply constraint. -/
def ceiling : ℕ → ℤ
  | 0 => 0
  | 1 => -10
  | 2 => -1
  | 3 => 7
  | 4 => 14
  | 5 => 28
  | 6 => 42
  | 7 => 60
  | 8 => 100
  | 9 => 120
  | _ => 0

private theorem ceiling_table : ∀ i w : Fin 10, 0 < i.val → w.val ≤ i.val →
    ((staircase (i.val - w.val) 10 : ℤ) - 20) * (1 + (w.val : ℤ)) +
      (if i.val ≥ 8 then 20 else 0) ≤ ceiling i.val := by decide

theorem column_ceiling {l : List Card} (h : Ordered l) (hl : l.length ≤ 9) :
    score l ≤ ceiling l.length := by
  by_cases he : l = []
  · subst l; exact le_rfl
  have hp : 0 < l.length := List.length_pos_iff.mpr he
  have hb : bets l ≤ l.length := List.length_filter_le _ _
  have hr : limit l ≤ 10 := by
    cases l with
    | nil => simp [limit]
    | cons a _ => exact rank_le a
  have hs := steps h 10 hr
  apply le_trans _ (ceiling_table ⟨l.length,by omega⟩ ⟨bets l,by omega⟩ hp hb)
  have hn : l.isEmpty = false := by simp [he]
  simp only [score,hn,Bool.false_eq_true,↓reduceIte]
  exact add_le_add_left (mul_le_mul_of_nonneg_right
    (sub_le_sub (Int.ofNat_le.mpr hs) le_rfl)
    (by change 0 ≤ 1 + (bets l : ℤ); omega)) _


def extra (l : List Card) := l.length - active l

private theorem split_budget (d : Board) :
    tally extra b d p + tally active b d p = tally List.length b d p := by
  unfold tally
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro k _
  apply Nat.sub_add_cancel
  unfold active
  split
  · omega
  · rename_i h; exact List.length_pos_iff.mpr h

/-- A linear upper bound on per-column scores yields a bound on the
whole portfolio. q counts extra turns available after one per opening. -/
theorem linear_bound (q : ℕ) (A B C : ℤ) (hA : 0 ≤ A) (hB : 0 ≤ B)
    (hq : q ≤ 8)
    (ht : plays x y r s p n b ≤ tally active b (play x y r s n b) p + q)
    (line : ∀ i : Fin 10, 1 ≤ i.val → i.val ≤ q+1 →
      A * ceiling i.val + C ≤ B * (i.val - 1 : ℤ)) :
    let d := play x y r s n b
    A * net b d p + C * (tally active b d p : ℤ) ≤ B * (q : ℤ) := by
  let d := play x y r s n b
  have room : tally extra b d p ≤ q := by
    have lim : tally List.length b d p ≤ _ := card_budget x y r s p n b
    have := split_budget p b d
    change _ ≤ tally active b d p + q at ht
    omega
  have per (k : Color) :
      let l := fresh b d p k
      A * score l + C * (active l : ℤ) ≤ B * (extra l : ℤ) := by
    let l := fresh b d p k
    have e : extra l ≤ q :=
      le_trans (Finset.single_le_sum (f := fun j => extra (fresh b d p j))
        (fun _ _ => Nat.zero_le _) (Finset.mem_univ k)) room
    change A * score l + C * (active l : ℤ) ≤ B * (extra l : ℤ)
    by_cases he : l = []
    · simp [he,extra,active,score]
    have hl : 0 < l.length := List.length_pos_iff.mpr he
    have heq : active l = 1 := if_neg he
    have hz : extra l + 1 = l.length := by unfold extra; omega
    have ho : Ordered l := fresh_ordered x y r s p n b k
    have hc := mul_le_mul_of_nonneg_left (column_ceiling ho (by omega)) hA
    have hu : (extra l : ℤ) = (l.length : ℤ) - 1 := by omega
    rw [heq,Nat.cast_one,mul_one,hu]
    exact le_trans (add_le_add_left hc C)
      (line ⟨l.length,by omega⟩ hl (by simp; omega))
  apply le_trans _ (mul_le_mul_of_nonneg_left (Int.ofNat_le.mpr room) hB)
  simp only [net,tally,Nat.cast_sum,Finset.mul_sum,← Finset.sum_add_distrib]
  exact Finset.sum_le_sum fun k _ => per k

/-- Sharp score limit for an allocation of q spare placements among j
newly opened columns, for j > 0 and q ≤ 8. -/
def allowance (j q : ℕ) : ℤ :=
  if q ≤ 3 then
    min (9*(q : ℤ)) (min (8*(q : ℤ) + (j : ℤ)) (7*(q : ℤ) + 3*(j : ℤ))) - 10*(j : ℤ)
  else ceiling (q+1) + 10 - 10*(j : ℤ)

private theorem low_table :
    ∀ i : Fin 10, 1 ≤ i.val → i.val ≤ 4 →
      1 * ceiling i.val + 10 ≤ 9 * (i.val - 1 : ℤ) ∧
      1 * ceiling i.val + 9 ≤ 8 * (i.val - 1 : ℤ) ∧
      1 * ceiling i.val + 7 ≤ 7 * (i.val - 1 : ℤ) := by decide

private theorem high_table :
    ∀ q : Fin 9, 4 ≤ q.val →
      0 ≤ ceiling (q.val+1) + 10 ∧
      ∀ i : Fin 10, 1 ≤ i.val → i.val ≤ q.val+1 →
      (q.val : ℤ) * ceiling i.val + (q.val : ℤ)*10 ≤
        (ceiling (q.val+1)+10) * (i.val - 1 : ℤ) := by decide

theorem total_ceiling (q : ℕ) (hq : q ≤ 8)
    (ht : plays x y r s p n b ≤ opened (play x y r s n b) p - opened b p + q) :
    let d := play x y r s n b
    net b d p ≤ allowance (opened d p - opened b p) q := by
  have eq : opened (play x y r s n b) p - opened b p =
      tally active b (play x y r s n b) p := by
    have := count_difference x y r s p n b
    dsimp only at this
    omega
  dsimp only
  rw [eq] at ht ⊢
  have use (a b' c : ℤ) (ha : 0 ≤ a) (hb : 0 ≤ b') :=
    linear_bound x y r s p n b q a b' c ha hb hq ht
  unfold allowance
  split
  · rename_i h
    have cert (i : Fin 10) (l : 1 ≤ i.val) (u : i.val ≤ q+1) := low_table i l (by omega)
    have z₁ := use 1 9 10 (by decide) (by decide) (fun i l u => (cert i l u).1)
    have z₂ := use 1 8 9 (by decide) (by decide) (fun i l u => (cert i l u).2.1)
    have z₃ := use 1 7 7 (by decide) (by decide) (fun i l u => (cert i l u).2.2)
    dsimp only at z₁ z₂ z₃
    omega
  · rename_i h
    have pos : 0 < (q : ℤ) := by omega
    obtain ⟨hn,hu⟩ := high_table ⟨q,by omega⟩ (by simp; omega)
    have hz := use q (ceiling (q+1)+10) ((q : ℤ)*10) pos.le hn hu
    dsimp only at hz
    apply le_of_mul_le_mul_left _ pos
    linarith only [hz]

/-- 0, 3, 5, 7, 9, 10 own turns for 0, 1, 2, 3, 4, 5 openings. -/
def required (j : ℕ) := if j = 0 then 0 else j + min (j+1) 5

private theorem thresholds :
    ∀ j : Fin 6, 0 < j.val → allowance j.val (min j.val 4) < 0 := by decide

/-- Even if profitable new columns are allowed to offset losing new
columns, the net cannot break even below this turn count. -/
theorem break_even
    (h : 0 ≤ net b (play x y r s n b) p) :
    required (opened (play x y r s n b) p - opened b p) ≤ plays x y r s p n b := by
  let j := opened (play x y r s n b) p - opened b p
  have hj : j ≤ 5 := by
    have := opened_le_five (play x y r s n b) p
    unfold j; omega
  change required j ≤ _
  by_contra! bad
  unfold required at bad
  have pos : 0 < j := by split at bad <;> omega
  have neg : allowance j (min j 4) < 0 := thresholds ⟨j,by omega⟩ pos
  have ht : plays x y r s p n b ≤ j + min j 4 := by rw [if_neg pos.ne'] at bad; omega
  exact (not_lt.mpr h) ((total_ceiling x y r s p n b (min j 4) (by omega) ht).trans_lt neg)

theorem no_red
    (h : tally red b (play x y r s n b) p = 0) :
    3 * (opened (play x y r s n b) p - opened b p) ≤ plays x y r s p n b := by
  simpa only [h,mul_zero,add_zero] using (deficit_bounds x y r s p n b).2.2.1

/-- At the ply cap at most ⌈n/2⌉ more decisions are available to the
current player and at most ⌊n/2⌋ to the other player. -/
theorem clock_bound :
    2 * plays x y r s p n b ≤ n + (if b.actor = p then 1 else 0) := by
  induction n generalizing b with
  | zero => simp [plays]
  | succ n ih =>
    rw [plays]
    split
    · simp
    let t : Ply := ⟨(399-n) % 400,Nat.mod_lt _ (by decide)⟩
    let a := (if b.actor then y else x)
      ⟨b.actor,r,t,b.hand b.actor,s b.actor,b.past b.actor⟩
    let d := step b r t a
    change 2 * ((if b.actor = p then 1 else 0) + plays x y r s p n d) ≤ _
    have h := ih d
    rw [show d.actor = !b.actor from rfl] at h
    cases p <;> cases ha : b.actor <;> simp [ha] at h ⊢ <;> omega

/-- The other seat always draws stock, even when a pile pickup is possible.
The condition is only on that seat, and their placement is unrestricted. -/
def Racing (p : Bool) (x y : Plan) : Prop :=
  ∀ i : Info, i.seat ≠ p → ((if i.seat then y else x) i).source = none

theorem race_bound (h : Racing p x y) :
    plays x y r s p n b + (if b.actor = p then 0 else 1) ≤
      b.stock.length + (if b.stock.isEmpty then (if b.actor = p then 0 else 1) else 0) := by
  induction n generalizing b with
  | zero =>
    rw [plays]
    by_cases hs : b.stock = []
    · simp [hs]
    have := List.length_pos_iff.mpr hs
    simp [hs]; split <;> omega
  | succ n ih =>
    rw [plays]
    split
    · simp
    rename_i live
    have hs : b.stock ≠ [] := by simpa using live
    have hp := List.length_pos_iff.mpr hs
    let t : Ply := ⟨(399-n) % 400,Nat.mod_lt _ (by decide)⟩
    let i : Info := ⟨b.actor,r,t,b.hand b.actor,s b.actor,b.past b.actor⟩
    let a := (if b.actor then y else x) i
    let d := step b r t a
    change (if b.actor = p then 1 else 0) + plays x y r s p n d + _ ≤ _
    have hc := ih d
    have hd : d.actor = !b.actor := rfl
    by_cases he : b.actor = p
    · have ne : d.actor ≠ p := by rw [hd,he]; cases p <;> decide
      rw [if_pos he,if_pos he]
      by_cases hd0 : d.stock = []
      · have ez : plays x y r s p n d = 0 := by cases n <;> simp [plays,hd0]
        rw [ez]; omega
      have le : d.stock.length ≤ b.stock.length := by
        simp only [d,step]
        cases hq : (resolve b a).source <;> simp [drawFrom,hq]
      simp [ne,hd0] at hc
      omega
    · have hm : a.source = none := h i he
      have hm' : (resolve b a).source = none := by unfold resolve; split <;> simp [hm]
      have eq : d.stock.length = b.stock.length - 1 := by
        simp only [d,step,hm',drawFrom,Option.isSome_none,Bool.false_eq_true,
          ↓reduceIte,List.length_tail]
      have same : d.actor = p := by rw [hd]; cases p <;> cases ha : b.actor <;> simp [ha] at he ⊢
      simp [same] at hc
      simp [he]; omega

theorem race_clock (h : Racing p x y) (live : b.stock ≠ []) :
    plays x y r s p n b + (if b.actor = p then 0 else 1) ≤ b.stock.length := by
  simpa [live] using race_bound x y r s p n b h

theorem racing_net_negative (h : Racing p x y) (live : b.stock ≠ [])
    (late : b.stock.length <
      required (opened (play x y r s n b) p - opened b p) +
        (if b.actor = p then 0 else 1)) :
    net b (play x y r s n b) p < 0 := by
  by_contra! nonneg
  have := break_even x y r s p n b nonneg
  have := race_clock x y r s p n b h live
  omega

theorem five_nine_loss (t : plays x y r s p n b ≤ 9)
    (five : opened (play x y r s n b) p - opened b p = 5) :
    net b (play x y r s n b) p ≤ -12 := by
  have h := total_ceiling x y r s p n b 4 (by omega) (by omega)
  dsimp only at h
  rw [five] at h
  exact h

def Proper (b : Board) (p : Bool) := ∀ k, Ordered (b.cols p k)

theorem proper_after (h : Proper b p) : Proper (play x y r s n b) p :=
  fun k => ((preserve x y r s p n b).2 k).2 (h k)

theorem growth : depth (play x y r s n b) p ≤ depth b p + plays x y r s p n b :=
  (preserve x y r s p n b).1

theorem monotone : depth b p ≤ depth (play x y r s n b) p :=
  Finset.sum_le_sum fun k _ => ((preserve x y r s p n b).2 k).1

theorem tiny_score (h : Proper b p) (hd : depth b p ≤ 2) :
    points b p + (opened b p : ℤ) ≤ 0 := by
  unfold points opened
  rw [Nat.cast_sum,← Finset.sum_add_distrib]
  apply Finset.sum_nonpos
  intro k _
  have hl : (b.cols p k).length ≤ 2 :=
    le_trans (Finset.single_le_sum (f := fun j => (b.cols p j).length)
      (fun _ _ => Nat.zero_le _) (Finset.mem_univ k)) hd
  have hm := short_value (h k) hl
  split
  · simp; exact hm.1
  · rename_i ne; have := hm.2.1 ne; omega

theorem opened_zero (h : opened b p = 0) :
    ∀ k, b.cols p k = [] := by
  intro k
  have hc : (if b.cols p k = [] then 0 else 1) ≤ opened b p :=
    Finset.single_le_sum (f := fun j => if b.cols p j = [] then 0 else 1)
      (fun _ _ => Nat.zero_le _) (Finset.mem_univ k)
  rw [h] at hc
  split at hc <;> simp_all

theorem depth_zero (h : opened b p = 0) : depth b p = 0 := by
  simp [depth,opened_zero p b h]

theorem points_zero (h : opened b p = 0) : points b p = 0 := by
  simp [points,opened_zero p b h,score]

theorem step_depth (r : Round) (t : Ply) (m : Move) :
    depth (step b r t m) p ≤ depth b p + 1 :=
  (step_bound b p r t m).trans (by split <;> omega)

theorem step_proper (r : Round) (t : Ply) (m : Move) (hs : b.stock ≠ []) (h : Proper b p) :
    Proper (step b r t m) p := fun k => (step_preserves b r t m hs p k).2 (h k)

end LostCities.Budget
