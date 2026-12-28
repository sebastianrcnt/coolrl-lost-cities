import LostCities.Counts
import LostCities.Profit

/-! An observation-based policy can force k openings whenever every
29-card set contains eligible cards from at least k colors. It opens a new
color whenever eligible and below the target, discards otherwise, and always
draws from stock. The proof counts seen cards. The policy itself needs only
the hand and its public columns. -/
noncomputable section
open scoped Classical
namespace LostCities.Selection
open Counts

def colors (b : Board) (p : Bool) : Finset Color :=
  Finset.univ.filter (fun k => b.cols p k ≠ [])

theorem colors_card (b : Board) (p : Bool) : (colors b p).card = opened b p := by
  rw [colors,Finset.card_filter]
  simp [opened]

def scan (p : Bool) (r : Round) (h : History) : ℕ → Finset Color
  | 0 => ∅
  | n+1 =>
    let old := scan p r h n
    match h r ⟨n % 400,Nat.mod_lt _ (by decide)⟩ with
    | none => old
    | some e => if e.actor = p ∧ e.place then insert (color e.card) old else old

private theorem before (p : Bool) (r : Round) (h : History) (t : Ply) (e : Event)
    (n : ℕ) (hn : n ≤ t.val) :
    scan p r (Function.update h r (Function.update (h r) t (some e))) n =
      scan p r h n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    have ne : (⟨n%400,Nat.mod_lt _ (by decide)⟩ : Ply) ≠ t := by
      intro eq
      have : n % 400 = t.val := congrArg Fin.val eq
      omega
    rw [scan,scan,ih (by omega)]
    simp only [Function.update_self,Function.update_of_ne ne]

private theorem write (p : Bool) (r : Round) (h : History) (t : Ply) (e : Event) :
    scan p r (Function.update h r (Function.update (h r) t (some e))) (t.val+1) =
    let old := scan p r h t.val
    if e.actor = p ∧ e.place then insert (color e.card) old else old := by
  have eq : (⟨t.val%400,Nat.mod_lt _ (by decide)⟩ : Ply) = t :=
    Fin.ext (Nat.mod_eq_of_lt t.isLt)
  rw [scan,before _ _ _ _ _ _ le_rfl]
  simp only [eq,Function.update_self]

theorem colors_step (b : Board) (r : Round) (t : Ply) (a : Move) (p : Bool) :
    colors (step b r t a) p =
    if b.actor = p ∧ (resolve b a).place then
      insert (color (b.hand b.actor (resolve b a).slot)) (colors b p)
    else colors b p := by
  ext k
  by_cases he : b.actor = p
  · subst p
    by_cases hs : (resolve b a).place = true
    · by_cases hk : k = color (b.hand b.actor (resolve b a).slot)
      · subst k; simp [colors,step,hs]
      · simp [colors,step,hs,hk]
    · simp [colors,step,hs]
  · simp only [colors,step,he,false_and,↓reduceIte]
    split <;> simp [Ne.symm he]

theorem scan_step (b : Board) (r : Round) (t : Ply) (a : Move) (p : Bool)
    (h : scan p r (b.past p) t.val = colors b p) :
    scan p r ((step b r t a).past p) (t.val+1) = colors (step b r t a) p := by
  rw [colors_step]
  simp only [step,write,h,visible]

variable (E : Card → Prop)

def NewSlot (k : ℕ) (S : Finset Color) (hand : Hand) (i : Fin 8) : Prop :=
  S.card < k ∧ color (hand i) ∉ S ∧ E (hand i)

def pick (k : ℕ) (S : Finset Color) (hand : Hand) : Move :=
  if h : ∃ i, NewSlot E k S hand i then ⟨Classical.choose h,true,none⟩
  else ⟨0,false,none⟩

def plan (k : ℕ) : Plan := fun i => pick E k (scan i.seat i.round i.past i.ply.val) i.hand

theorem pick_stock (k : ℕ) (S : Finset Color) (hand : Hand) :
    (pick E k S hand).source = none := by
  unfold pick; split <;> rfl

theorem pick_legal (k : ℕ) (b : Board) (hs : b.stock ≠ []) :
    legal b (pick E k (colors b b.actor) (b.hand b.actor)) = true := by
  unfold pick
  split
  · rename_i h
    have none (c : Card) (he : color c ∉ colors b b.actor) :
        b.cols b.actor (color c) = [] := by simpa [colors] using he
    have he := none _ (Classical.choose_spec h).2.1
    simp [legal,he,playable,hs]
  · simp [legal,hs]

/-- Before meeting the target, every eligible card seen in a still-unopened
color is in hand. Once we ever discard, there is at most one such card
left (the newest draw). -/
structure Progress (k : ℕ) (S : Finset Color) (hand : Hand) (seen : Finset Card) : Prop where
  cap : S.card ≤ k
  hand_in : ∀ i, hand i ∈ seen
  held : S.card < k → ∀ c ∈ seen, E c → color c ∉ S → ∃ i, hand i = c
  pending : S.card < k → 8 + S.card < seen.card →
    ∃ c : Card, ∀ d ∈ seen, E d → color d ∉ S → d = c

def after (S : Finset Color) (hand : Hand) (a : Move) : Finset Color :=
  if a.place then insert (color (hand a.slot)) S else S

theorem progress {k : ℕ} {S : Finset Color} {hand : Hand} {seen : Finset Card}
    (h : Progress E k S hand seen) (d : Card) :
    let a := pick E k S hand
    Progress E k (after S hand a) (Function.update hand a.slot d) (insert d seen) := by
  have next_in (j : Fin 8) (q : Fin 8) : Function.update hand j d q ∈ insert d seen := by
    rw [Function.update_apply]
    split
    · exact Finset.mem_insert_self _ _
    · exact Finset.mem_insert_of_mem (h.hand_in _)
  dsimp only
  unfold pick
  split
  · rename_i hnew
    let i := Classical.choose hnew
    let c := hand i
    have hi : S.card < k ∧ color c ∉ S ∧ E c := Classical.choose_spec hnew
    change Progress E k (insert (color c) S) (Function.update hand i d) (insert d seen)
    have card : (insert (color c) S).card = S.card + 1 := Finset.card_insert_of_notMem hi.2.1
    refine ⟨by omega,next_in i,?_,?_⟩
    · intro _ z hz valid hcol
      simp only [Finset.mem_insert,not_or] at hcol
      rcases Finset.mem_insert.mp hz with rfl|hold
      · exact ⟨i,Function.update_self _ _ _⟩
      obtain ⟨j,hj⟩ := h.held hi.1 z hold valid hcol.2
      have hji : j ≠ i := by
        intro e
        subst j
        exact hcol.1 (congrArg color hj.symm)
      exact ⟨j,by rw [Function.update_of_ne hji,hj]⟩
    · intro _ size
      have le : (insert d seen).card ≤ seen.card + 1 := Finset.card_insert_le _ _
      obtain ⟨v,hv⟩ := h.pending hi.1 (by omega)
      refine ⟨d,fun z hz valid hcol => ?_⟩
      rcases Finset.mem_insert.mp hz with eq|hold
      · exact eq
      simp only [Finset.mem_insert,not_or] at hcol
      have hc : c ∈ seen := by
        -- This follows when all hand cards are included in the sample.
        exact h.hand_in i
      exact False.elim (hcol.1 (congrArg color ((hv z hold valid hcol.2).trans (hv c hc hi.2.2 hi.2.1).symm)))
  · rename_i hnone
    change Progress E k S (Function.update hand 0 d) (insert d seen)
    have all (lt : S.card < k) (z : Card) (hz : z ∈ insert d seen) (valid : E z) (hc : color z ∉ S) :
        z = d := by
      rcases Finset.mem_insert.mp hz with eq|hold
      · exact eq
      obtain ⟨i,hi⟩ := h.held lt z hold valid hc
      exact False.elim (hnone ⟨i,lt,by rwa [hi],by rwa [hi]⟩)
    refine ⟨h.cap,next_in 0,?_,fun lt _ => ⟨d,all lt⟩⟩
    intro lt z hz valid hc
    exact ⟨0,by rw [all lt z hz valid hc,Function.update_self]⟩

/-- Every subset of 29 cards contains eligible cards from k colors. -/
def Coverage (k : ℕ) := ∀ A : Finset Card, A.card = 29 → k ≤ ((A.filter E).image color).card

private theorem progress_bound {k : ℕ} {S : Finset Color} {hand : Hand} {seen : Finset Card}
    (h : Progress E k S hand seen) (hk : Coverage E k) (lt : S.card < k) :
    seen.card ≤ 29 := by
  by_contra! too
  have five : S.card ≤ 5 := by simpa [Color] using Finset.card_le_univ S
  obtain ⟨c,hc⟩ := h.pending lt (by omega)
  have size : 29 ≤ (seen.erase c).card := by
    by_cases mem : c ∈ seen
    · rw [Finset.card_erase_of_mem mem]; omega
    · rw [Finset.erase_eq_of_notMem mem]; omega
  obtain ⟨A,hA,ha⟩ := Finset.exists_subset_card_eq size
  have sub : (A.filter E).image color ⊆ S := by
    intro k h
    obtain ⟨d,hd,rfl⟩ := Finset.mem_image.mp h
    obtain ⟨mem,good⟩ := Finset.mem_filter.mp hd
    obtain ⟨ne,old⟩ := Finset.mem_erase.mp (hA mem)
    exact of_not_not fun hn => ne (hc d old good hn)
  exact lt.not_ge ((hk A ha).trans (Finset.card_le_card sub))

/-- A draw from stock contributes one new card to the collector's seen set.
At least half of all consumed plies belong to this seat, up to one ply.
min also handles the 400-ply cap without an extra termination argument. -/
structure Tracked (p : Bool) (r : Round) (k n : ℕ) (b : Board) (seen : Finset Card) : Prop where
  single : ∀ j, (b.cols p j).length ≤ 1 ∧ ∀ c ∈ b.cols p j, E c
  clock : n ≤ 400
  columns : scan p r (b.past p) (400-n) = colors b p
  prog : Progress E k (colors b p) (b.hand p) seen
  stock : b.stock.Nodup
  unseen : ∀ c ∈ b.stock, c ∉ seen
  size : 60 ≤ 2 * seen.card + min b.stock.length n + (if b.actor = p then 1 else 0)

private theorem start (p : Bool) (r : Round) (k : ℕ) (d : Deal) (first : Bool)
    (past : Bool → History) :
    ∃ seen, Tracked E p r k 400 (deal d first past) seen := by
  let raw := List.ofFn (fun i : Fin 8 => d ⟨i.val + (if p then 8 else 0), by split <;> omega⟩)
  let seen := raw.toFinset
  have nodup : raw.Nodup := by
    apply List.nodup_ofFn.mpr
    intro i j eq
    have he := congrArg Fin.val (d.injective eq)
    apply Fin.ext
    simp at he
    exact he
  have card : seen.card = 8 := by rw [List.toFinset_card_of_nodup nodup,List.length_ofFn]
  have old (i : Fin 8) : initialHand d p i ∈ seen := by
    have mem : initialHand d p i ∈ raw.mergeSort := List.getElem_mem _
    rw [List.mem_mergeSort] at mem
    exact List.mem_toFinset.mpr mem
  have blank : colors (deal d first past) p = ∅ := by simp [colors,deal]
  refine ⟨seen,fun _ => by simp [deal],le_rfl,?_,?_,(List.nodup_ofFn.mpr d.injective).drop,?_,?_⟩
  · rw [blank]; rfl
  · rw [blank]
    refine ⟨by simp,old,?_,by simp [card]⟩
    intro _ c hc _ _
    have mem : c ∈ raw.mergeSort := List.mem_mergeSort.mpr (List.mem_toFinset.mp hc)
    obtain ⟨i,hi,eq⟩ := List.mem_iff_getElem.mp mem
    refine ⟨⟨i,by simpa [raw] using hi⟩,eq⟩
  · intro c hc hm
    obtain ⟨i,hi,eq⟩ := List.mem_iff_getElem.mp hc
    obtain ⟨j,hj⟩ := List.mem_ofFn.mp (List.mem_toFinset.mp hm)
    simp only [deal,List.getElem_drop,List.getElem_ofFn] at eq
    have h := congrArg Fin.val (d.injective (eq.trans hj.symm))
    simp only at h
    split at h <;> omega
  · simp [card,deal,Card]

variable {p : Bool} {r : Round} {k n : ℕ} {b : Board} {seen : Finset Card}

private def turn (n : ℕ) : Ply := ⟨(399-n)%400,Nat.mod_lt _ (by decide)⟩

private theorem clock (hn : n+1 ≤ 400) :
    (turn n).val = 400-(n+1) ∧ (turn n).val + 1 = 400 - n := by
  simp only [turn]; omega

private theorem other (h : Tracked E p r k (n+1) b seen) (ha : b.actor ≠ p) (m : Move) :
    Tracked E p r k n (step b r (turn n) m) seen := by
  obtain ⟨ht,ht'⟩ := clock h.clock
  have cols : colors (step b r (turn n) m) p = colors b p := by simp [colors_step,ha]
  have hand : (step b r (turn n) m).hand p = b.hand p := by simp [step,Ne.symm ha]
  have stock : (step b r (turn n) m).stock = b.stock ∨
      (step b r (turn n) m).stock = b.stock.tail := by
    cases e : (resolve b m).source <;> simp [step,drawFrom,e]
  refine ⟨?_,by have := h.clock; omega,?_,?_,?_,?_,?_⟩
  · intro j
    simp only [step]
    split <;> simpa only [Function.update_of_ne (Ne.symm ha)] using h.single j
  · rw [← ht']
    exact scan_step b r _ m p (by rw [ht]; exact h.columns)
  · rw [hand,cols]; exact h.prog
  · rcases stock with e|e <;> rw [e]
    · exact h.stock
    · exact h.stock.tail
  · intro c hc
    apply h.unseen
    rcases stock with e|e <;> rw [e] at hc
    · exact hc
    · exact List.mem_of_mem_tail hc
  · have act : (step b r (turn n) m).actor = p := by
      change (!b.actor) = p
      cases e : b.actor <;> cases p <;> simp [e] at ha ⊢
    have q := h.size
    rw [if_neg ha] at q
    rw [if_pos act]
    rcases stock with e|e <;> rw [e] <;> (try simp only [List.length_tail]) <;> omega

private theorem own (h : Tracked E p r k (n+1) b seen) (ha : b.actor = p) (hs : b.stock ≠ [])
    (starts : Starts) :
    let i : Info := ⟨p,r,turn n,b.hand p,starts,b.past p⟩
    ∃ seen', Tracked E p r k n (step b r (turn n) (plan E k i)) seen' := by
  obtain ⟨ht,ht'⟩ := clock h.clock
  let a := pick E k (colors b p) (b.hand p)
  have eq : legal b a = true := by simpa only [a,ha] using pick_legal E k b hs
  have src : a.source = none := pick_stock E _ _ _
  dsimp only [plan]
  rw [ht,h.columns]
  obtain ⟨d,w,hd⟩ := List.exists_cons_of_ne_nil hs
  have st : (step b r (turn n) a).stock = w := by
    simp [step,resolve_fixed _ _ eq,src,drawFrom,hd]
  have hand : (step b r (turn n) a).hand p = Function.update (b.hand p) a.slot d := by
    simp [step,resolve_fixed _ _ eq,src,drawFrom,hd,ha]
  have nd := h.stock
  rw [hd,List.nodup_cons] at nd
  have fresh : d ∉ seen := h.unseen d (by simp [hd])
  have col : colors (step b r (turn n) a) p = after (colors b p) (b.hand p) a := by
    simp only [colors_step,resolve_fixed _ _ eq,ha,true_and,after]
  change ∃ seen', Tracked E p r k n (step b r (turn n) a) seen'
  refine ⟨insert d seen,?_,by have := h.clock; omega,?_,?_,?_,?_,?_⟩
  · intro j
    have blank : a.place = true → b.cols p (color (b.hand p a.slot)) = [] := by
      have none (c : Card) (he : color c ∉ colors b p) : b.cols p (color c) = [] := by
        simpa [colors] using he
      unfold a pick
      split
      · rename_i hn
        exact fun _ => none _ (Classical.choose_spec hn).2.1
      · simp
    have good : a.place = true → E (b.hand p a.slot) := by
      unfold a pick
      split
      · rename_i hn
        exact fun _ => (Classical.choose_spec hn).2.2
      · simp
    simp only [step,resolve_fixed _ _ eq,ha]
    split
    · rename_i hp
      rw [Function.update_self,Function.update_apply]
      split
      · simp [blank hp,good hp]
      · exact h.single j
    · exact h.single j
  · rw [← ht']
    exact scan_step b r _ a p (by rw [ht]; exact h.columns)
  · rw [hand,col]
    exact progress E h.prog d
  · rw [st]; exact nd.2
  · intro c hc
    rw [st] at hc
    simp only [Finset.mem_insert,not_or]
    exact ⟨fun e => nd.1 (e ▸ hc),h.unseen _ (by rw [hd];exact List.mem_cons_of_mem _ hc)⟩
  · have q := h.size
    rw [hd,List.length_cons,if_pos ha] at q
    rw [st,Finset.card_insert_of_notMem fresh]
    split <;> omega

private theorem finished (h : Tracked E p r k n b seen) (hk : Coverage E k)
    (he : n = 0 ∨ b.stock = []) : opened b p = k := by
  rw [← colors_card]
  apply le_antisymm h.prog.cap
  by_contra! lt
  have bound := progress_bound E h.prog hk lt
  have q := h.size
  rcases he with e|e
  · rw [e] at q; split at q <;> omega
  · rw [e,List.length_nil] at q; split at q <;> omega

private theorem play_target (x y : Plan) (s : Bool → Starts)
    (hx : (if p then y else x) = plan E k)
    (h : Tracked E p r k n b seen) :
    (Coverage E k → opened (play x y r s n b) p = k) ∧
      ∀ j, ((play x y r s n b).cols p j).length ≤ 1 ∧
        ∀ c ∈ (play x y r s n b).cols p j, E c := by
  induction n generalizing b seen with
  | zero => exact ⟨fun hk => finished E h hk (.inl rfl),h.single⟩
  | succ n ih =>
    by_cases hs : b.stock = []
    · rw [play,if_pos (by simp [hs])]
      exact ⟨fun hk => finished E h hk (.inr hs),h.single⟩
    rw [play,if_neg (by simp [hs])]
    dsimp only
    by_cases ha : b.actor = p
    · rw [ha,hx]
      obtain ⟨u,hu⟩ := own E h ha hs (s p)
      exact ih hu
    · exact ih (other E h ha _)

/-- Every round, every pair of earlier score and history, every shuffle
and either seat. The rival may take arbitrarily many pile draws. -/
theorem round_result (p : Bool) {k : ℕ} (x y : Plan)
    (hx : (if p then y else x) = plan E k) (ω : Chance) (s : MatchState) (r : Round) :
    (Coverage E k → opened (roundEnd x y ω s r) p = k) ∧
      ∀ j, ((roundEnd x y ω s r).cols p j).length ≤ 1 ∧
        ∀ c ∈ (roundEnd x y ω s r).cols p j, E c := by
  let first := if s.margin = 0 then (ω r).2 else decide (s.margin < 0)
  let b := deal (ω r).1 first s.past
  let starts := fun i => Function.update (s.starts i) r (some (b.hand i))
  obtain ⟨_,h⟩ := start E p r k (ω r).1 first s.past
  exact play_target E x y starts hx h

theorem force_count (p : Bool) {k : ℕ} (hk : Coverage E k) (x y : Plan)
    (hx : (if p then y else x) = plan E k) (ω : Chance) (s : MatchState) (r : Round) :
    opened (roundEnd x y ω s r) p = k :=
  (round_result E p x y hx ω s r).1 hk

private theorem empty_or_one (l : List Card) (h : l.length ≤ 1) :
    -(40 : ℤ) * (if l = [] then 0 else 1) ≤ score l ∧
    score l ≤ -(10 : ℤ) * (if l = [] then 0 else 1) := by
  cases l with
  | nil => simp [score]
  | cons c l =>
    have he : l = [] := by simp at h; exact h
    have hr : rank c ≤ 10 := by unfold rank; split <;> omega
    subst l
    by_cases hw : rank c = 0
    · simp [score,hw]
    · simp [score,hw]; omega

/-- A count guarantee alone can coexist with a loss on every expedition.
The collector's expeditions always contain a single card. -/
theorem round_bounds (p : Bool) {k : ℕ} (x y : Plan)
    (hx : (if p then y else x) = plan E k) (ω : Chance) (s : MatchState) (r : Round) :
    let b := roundEnd x y ω s r;
    (-(40 : ℤ) * opened b p ≤ points b p ∧ points b p ≤ -(10 : ℤ) * opened b p) := by
  have h := (round_result E p x y hx ω s r).2
  dsimp only
  simp only [opened,points,Nat.cast_sum,Nat.cast_ite,Nat.cast_one,Nat.cast_zero,Finset.mul_sum]
  exact ⟨Finset.sum_le_sum (fun j _ => (empty_or_one _ (h j).1).1),
    Finset.sum_le_sum (fun j _ => (empty_or_one _ (h j).1).2)⟩

theorem earned_bounds (p : Bool) {k : ℕ} (hk : Coverage E k) (x y : Plan)
    (hx : (if p then y else x) = plan E k) (ω : Chance) :
    -(120 : ℤ) * k ≤ earned x y ω p ∧ earned x y ω p ≤ -(30 : ℤ) * k := by
  have h (s : MatchState) (r : Round) := round_bounds E p x y hx ω s r
  simp only [force_count E p hk x y hx ω] at h
  let a := nextRound x y ω initialMatch 0
  let b := nextRound x y ω a 1
  have h0 := h initialMatch 0
  have h1 := h a 1
  have h2 := h b 2
  unfold earned
  dsimp only [a,b] at *
  omega

end LostCities.Selection
