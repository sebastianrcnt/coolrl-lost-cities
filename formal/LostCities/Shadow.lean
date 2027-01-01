import LostCities.Close

/-! Two plays that differ only by which of two same-colored cards D, X was
discarded. Each seat translates its own observations into the other world.
Once both cards have been in the first seat's hand the worlds coincide. -/
noncomputable section
open scoped Classical
namespace LostCities.Exchange
open LastTurn Counts Finish Budget

abbrev Row := Ply → Option Event

def rename (D X : Card) (e : Event) : Event :=
  {e with card := Equiv.swap D X e.card, seenDraw := e.seenDraw.map (Equiv.swap D X)}
def conv (D X : Card) (J : Bool) (e : Event) : Event := if J then e else rename D X e
def face (D X : Card) (J : Bool) (c : Card) : Card := if J then c else Equiv.swap D X c

/-- Since ply t, seat p has taken the card T. -/
def taken (p : Bool) (t : Ply) (T : Card) (P : Row) (k : ℕ) : Bool :=
  decide (∃ u : Ply, t < u ∧ u.val < k ∧ ∃ e, P u = some e ∧ e.actor = p ∧ e.seenDraw = some T)

def shade (p : Bool) (t : Ply) (D X T : Card) (P : Row) (k : ℕ) : Row := fun u =>
  if u.val < t.val ∨ k ≤ u.val then P u else (P u).map (conv D X (taken p t T P u.val))

def shift (p : Bool) (t : Ply) (D X T : Card) (h : History) (k : ℕ) : History :=
  Function.update h 2 (shade p t D X T (h 2) k)

def swapIn (H : Hand) (c z : Card) : Hand := fun s => if H s = c then z else H s

/-- The hand of seat p in the world where X was discarded instead of D. -/
def shadow (p : Bool) (t : Ply) (D X : Card) (H : Hand) (P : Row) : ℕ → Hand
  | 0 => H
  | k+1 =>
    if k < t.val then H else
    match P ⟨k%400,Nat.mod_lt _ (by decide)⟩ with
    | none => shadow p t D X H P k
    | some e => if e.actor = p then
        let e' := conv D X (taken p t D P k) e
        swapIn (shadow p t D X H P k) e'.card (e'.seenDraw.getD 0)
      else shadow p t D X H P k

variable {p : Bool} {t : Ply} {D X T : Card} {H : Hand} {P : Row} {u : Ply} {e : Event}

theorem taken_write {k : ℕ} (hk : k ≤ u.val) :
    taken p t T (Function.update P u (some e)) k = taken p t T P k := by
  unfold taken
  congr 1
  apply propext
  refine exists_congr fun v => and_congr_right fun _ => and_congr_right fun hv => ?_
  rw [Function.update_of_ne (by rintro rfl; omega)]

theorem taken_next (ht : t < u) :
    taken p t T (Function.update P u (some e)) (u.val+1) =
      (taken p t T P u.val || decide (e.actor = p ∧ e.seenDraw = some T)) := by
  rw [Bool.eq_iff_iff,Bool.or_eq_true,decide_eq_true_iff,taken,taken,decide_eq_true_iff,
    decide_eq_true_iff]
  constructor
  · rintro ⟨v,h1,h2,f,h3,h4⟩
    by_cases h : v = u
    · subst v
      rw [Function.update_self,Option.some.injEq] at h3
      exact .inr (h3 ▸ h4)
    · rw [Function.update_of_ne h] at h3
      have : v.val ≠ u.val := fun e => h (Fin.ext e)
      exact .inl ⟨v,h1,by omega,f,h3,h4⟩
  · rintro (⟨v,h1,h2,f,h3,h4⟩|h)
    · exact ⟨v,h1,by omega,f,by rwa [Function.update_of_ne (by rintro rfl; omega)],h4⟩
    · exact ⟨u,ht,by omega,e,by rw [Function.update_self],h⟩

theorem taken_start {k : ℕ} (hk : k ≤ t.val+1) : taken p t T P k = false := by
  unfold taken
  rw [decide_eq_false_iff_not]
  rintro ⟨v,h1,h2,_⟩
  have : t.val < v.val := h1
  omega

theorem shade_write (ht : t ≤ u) :
    shade p t D X T (Function.update P u (some e)) (u.val+1) =
      Function.update (shade p t D X T P u.val) u (some (conv D X (taken p t T P u.val) e)) := by
  have ht' : t.val ≤ u.val := ht
  funext v
  by_cases h : v = u
  · subst v
    rw [Function.update_self]
    unfold shade
    rw [if_neg (by omega),Function.update_self,taken_write le_rfl]
    rfl
  rw [Function.update_of_ne h]
  have hv : v.val ≠ u.val := fun e => h (Fin.ext e)
  unfold shade
  rw [Function.update_of_ne h]
  by_cases c : v.val < t.val ∨ u.val ≤ v.val
  · rw [if_pos c,if_pos (by omega)]
  · rw [if_neg c,if_neg (by omega),taken_write (by omega)]

theorem shift_write (h : History) (ht : t ≤ u) :
    shift p t D X T (Function.update h 2 (Function.update (h 2) u (some e))) (u.val+1) =
      let g := shift p t D X T h u.val
      Function.update g 2 (Function.update (g 2) u (some (conv D X (taken p t T (h 2) u.val) e))) := by
  simp only [shift,Function.update_self,shade_write ht,Function.update_idem]

theorem shadow_write {k : ℕ} (hk : k ≤ u.val) :
    shadow p t D X H (Function.update P u (some e)) k = shadow p t D X H P k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    have ne : (⟨k%400,Nat.mod_lt _ (by decide)⟩ : Ply) ≠ u := by
      intro h
      have : k%400 = u.val := congrArg Fin.val h
      omega
    rw [shadow,shadow,ih (by omega),Function.update_of_ne ne,taken_write (by omega)]

theorem shadow_next (ht : t ≤ u) :
    shadow p t D X H (Function.update P u (some e)) (u.val+1) =
      if e.actor = p then
        let e' := conv D X (taken p t D P u.val) e
        swapIn (shadow p t D X H P u.val) e'.card (e'.seenDraw.getD 0)
      else shadow p t D X H P u.val := by
  have ht' : t.val ≤ u.val := ht
  have eq : (⟨u.val%400,Nat.mod_lt _ (by decide)⟩ : Ply) = u :=
    Fin.ext (Nat.mod_eq_of_lt u.isLt)
  rw [shadow,if_neg (by omega),eq,Function.update_self,shadow_write le_rfl,taken_write le_rfl]

theorem face_face (J : Bool) (c : Card) : face D X J (face D X J c) = c := by
  unfold face; split <;> simp

theorem face_id {J : Bool} {c : Card} (h : J = true ∨ c ≠ D ∧ c ≠ X) : face D X J c = c := by
  unfold face
  rcases h with h|⟨h,g⟩
  · simp [h]
  · split
    · rfl
    · exact Equiv.swap_apply_of_ne_of_ne h g

theorem face_color (same : color D = color X) (J : Bool) (c : Card) :
    color (face D X J c) = color c := by
  unfold face
  split
  · rfl
  by_cases h : c = D
  · subst c; simp [same]
  by_cases g : c = X
  · subst c; simp [same]
  · rw [Equiv.swap_apply_of_ne_of_ne h g]

/-! Uniqueness of cards. -/
open OpenChoice in
theorem worth_mem {c : Card} {l : List Card} (h : c ∈ l) : 1 ≤ worth (ind c) l := by
  induction l with
  | nil => simp at h
  | cons a l ih =>
    have e : worth (ind c) (a::l) = ind c a + worth (ind c) l := by simp [worth]
    rw [e]
    rcases List.mem_cons.mp h with rfl|h
    · simp [ind]
    · have := ih h; omega

open OpenChoice in
theorem parts (b : Board) (c : Card) (q : Bool) : total (ind c) b =
    handWorth (ind c) (b.hand q) + handWorth (ind c) (b.hand (!q)) + worth (ind c) b.stock +
      rowsWorth (ind c) b.pile + tableWorth (ind c) b.cols := by
  unfold total handsWorth
  cases q
  · simp only [Fintype.sum_bool,Bool.not_false]; omega
  · simp only [Fintype.sum_bool,Bool.not_true]

open OpenChoice in
theorem hand_has {h : Hand} {c : Card} {i : Fin 8} (e : h i = c) : 1 ≤ handWorth (ind c) h := by
  have : ind c (h i) ≤ handWorth (ind c) h :=
    Finset.single_le_sum (f := fun j => ind c (h j)) (fun _ _ => Nat.zero_le _) (Finset.mem_univ i)
  simpa [e,ind] using this

open OpenChoice in
theorem row_has {v : Color → List Card} {c : Card} {k : Color} (e : c ∈ v k) :
    1 ≤ rowsWorth (ind c) v :=
  (worth_mem e).trans (Finset.single_le_sum (f := fun j => worth (ind c) (v j))
    (fun _ _ => Nat.zero_le _) (Finset.mem_univ k))

theorem Single.inj {b : Board} (h : Single b) (q : Bool) : Function.Injective (b.hand q) := by
  intro i j e
  by_contra ne
  have := h (b.hand q i)
  rw [parts b _ q] at this
  have two : 2 ≤ OpenChoice.handWorth (ind (b.hand q i)) (b.hand q) := by
    have sub : ∑ s ∈ ({i,j} : Finset (Fin 8)), ind (b.hand q i) (b.hand q s) ≤
        ∑ s, ind (b.hand q i) (b.hand q s) :=
      Finset.sum_le_sum_of_subset (Finset.subset_univ _)
    rw [Finset.sum_pair ne] at sub
    simp only [ind,← e,↓reduceIte] at sub
    exact sub
  omega

theorem Single.only {b : Board} (h : Single b) {q : Bool} {i : Fin 8} {c : Card}
    (e : b.hand q i = c) :
    (∀ j, b.hand (!q) j ≠ c) ∧ c ∉ b.stock ∧ (∀ k, c ∉ b.pile k) ∧ ∀ r k, c ∉ b.cols r k := by
  have t := h c
  rw [parts b _ q] at t
  have a := hand_has e
  refine ⟨fun j g => ?_,fun g => ?_,fun k g => ?_,fun r k g => ?_⟩
  · have := hand_has g; omega
  · have := worth_mem g; omega
  · have := row_has g; omega
  · have := (row_has g).trans (Finset.single_le_sum
      (f := fun q => OpenChoice.rowsWorth (ind c) (b.cols q)) (fun _ _ => Nat.zero_le _)
      (Finset.mem_univ r))
    change 1 ≤ OpenChoice.tableWorth _ _ at this
    omega

theorem step_resolve (b : Board) (live : b.stock ≠ []) (r : Round) (t : Ply) (m : Move) :
    step b r t (resolve b m) = step b r t m := by
  simp only [step,resolve_twice b live]

end LostCities.Exchange
