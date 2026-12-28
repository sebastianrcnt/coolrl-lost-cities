import LostCities.OpenBounds

/-! A small score certificate for the other seat while the mover cashes
out. The test bounds unseen draws without inspecting their order. -/
namespace LostCities.OpenChoice
open LastTurn Counts

def ceiling (k : Color) := if k = 0 then 6 else 10
def mild (c : Card) := rank c ≤ ceiling (color c)

theorem wager_mild {c : Card} (h : rank c = 0) : mild c := by
  simp [mild,h]

structure Access (P : Card → Prop) (b : Board) : Prop where
  hand : ∀ j, P (b.hand false j)
  piles : ∀ k c, c ∈ b.pile k → P c
  stock : ∀ c, c ∈ b.stock → P c

theorem draw_ok {P : Card → Prop} {b : Board} (h : Access P b) {m : Move} (hm : legal b m = true) :
    P ((drawFrom b m).headD 0) := by
  have mem : (drawFrom b m).headD 0 ∈ drawFrom b m := by
    have he := draw_available b m hm
    cases e : drawFrom b m with
    | nil => contradiction
    | cons c cs => simp
  cases e : m.source with
  | none =>
    rw [drawFrom,e] at mem ⊢
    exact h.stock _ mem
  | some k =>
    rw [drawFrom,e] at mem ⊢
    exact h.piles k _ mem

theorem access_step {P : Card → Prop} (b : Board) (m : Move) (t : Ply) (h : Access P b)
    (hs : b.stock ≠ [])
    (hd : (resolve b m).place = false → P (b.hand b.actor (resolve b m).slot)) :
    Access P (step b 2 t m) := by
  let a := resolve b m
  have hm := draw_ok h (resolve_legal b m hs)
  let c := b.hand b.actor a.slot
  let piles := if a.place then b.pile else Function.update b.pile (color c) (c :: b.pile (color c))
  have hp : ∀ k d, d ∈ piles k → P d := by
    intro k d he
    by_cases hv : a.place = true
    · simp only [piles,hv,↓reduceIte] at he
      exact h.piles k _ he
    · simp only [piles,if_neg hv,Function.update_apply] at he
      split at he
      · rcases List.mem_cons.mp he with rfl|ht
        · exact hd (Bool.eq_false_iff.mpr hv)
        · exact h.piles _ _ ht
      · exact h.piles _ _ he
  constructor
  · intro j
    simp only [step,Function.update_apply]
    split
    · rename_i he
      rw [← he,Function.update_apply]
      split
      · exact hm
      · exact h.hand _
    · exact h.hand _
  · intro k d he
    simp only [step] at he
    cases eq : (resolve b m).source with
    | none =>
      rw [eq] at he
      exact hp k d he
    | some i =>
      simp only [eq,drawFrom,Function.update_apply] at he
      split at he
      · exact h.piles i d (List.mem_of_mem_tail he)
      · exact hp k d he
  · intro d he
    simp only [step] at he
    cases eq : (resolve b m).source with
    | none =>
      simp only [eq,drawFrom,Option.isSome_none,Bool.false_eq_true,↓reduceIte] at he
      exact h.stock d (List.mem_of_mem_tail he)
    | some i =>
      simp only [eq,Option.isSome_some,↓reduceIte] at he
      exact h.stock d he

abbrev Limited := Access mild
theorem draw_mild {b : Board} (h : Limited b) {m : Move} (hm : legal b m = true) :
    mild ((drawFrom b m).headD 0) := draw_ok h hm

theorem limited_step (b : Board) (m : Move) (t : Ply) (h : Limited b)
    (hs : b.stock ≠ [])
    (hd : (resolve b m).place = false → mild (b.hand b.actor (resolve b m).slot)) :
    Limited (step b 2 t m) := access_step b m t h hs hd

def Guard (q : ℕ) (b : Board) : Prop :=
  ∀ k, (b.cols false k).length + q ≤ 4 ∧
    ((b.cols false k).map rank).sum + q * ceiling k ≤ 20

theorem relax {b : Board} {a d : ℕ} (h : Guard d b) (le : a ≤ d) : Guard a b := by
  intro k
  have hk := h k
  have mul := Nat.mul_le_mul_right (ceiling k) le
  omega

theorem guard_score {q : ℕ} {b : Board} (h : Guard q b) : points b false ≤ 0 := by
  apply Finset.sum_nonpos
  intro k _
  have hk := h k
  have hn : (b.cols false k).length < 8 := by omega
  have ht : ((((b.cols false k).map rank).sum : ℕ) : ℤ) ≤ 20 := by omega
  unfold score
  split
  · exact le_rfl
  simp only [if_neg hn.not_ge,add_zero]
  exact mul_nonpos_of_nonpos_of_nonneg (by omega) (by positivity)

def room (b : Board) := b.stock.length - (if b.actor then 1 else 0)

theorem guard_step (b : Board) (m : Move) (t : Ply) (ha : b.actor = false)
    (lim : Limited b) (h : Guard (room b) b) (hs : b.stock ≠ []) :
    Guard (room (step b 2 t m)) (step b 2 t m) := by
  let d := step b 2 t m
  have hle : d.stock.length ≤ b.stock.length := by
    simp only [d,step,drawFrom]
    cases (resolve b m).source <;> simp
  have hb : room d + 1 ≤ room b := by
    have := List.length_pos_iff.mpr hs
    have hd : d.actor = true := by change (!b.actor) = true; rw [ha]; rfl
    simp [room,ha,hd]
    omega
  have hi := relax h hb
  have lower := relax h (show room d ≤ room b by omega)
  intro k
  let c := b.hand false (resolve b m).slot
  by_cases hp : (resolve b m).place = true
  · by_cases eq : k = color c
    · subst k
      have hc : d.cols false (color c) = c :: b.cols false (color c) := by
        simp only [d,step,hp,ha,c,↓reduceIte,Function.update_self]
      change (d.cols false _).length + room d ≤ 4 ∧ _ + room d * _ ≤ 20
      rw [hc]
      have mid := hi (color c)
      rw [Nat.succ_mul] at mid
      have hw : rank c ≤ ceiling (color c) := lim.hand _
      simp only [List.length_cons,List.map_cons,List.sum_cons]
      omega
    · have hc : d.cols false k = b.cols false k := by
        have ne : k ≠ color (b.hand false (resolve b m).slot) := eq
        simp only [d,step,ha,hp,↓reduceIte,Function.update_self,Function.update_of_ne ne]
      specialize lower k
      rw [← hc] at lower
      exact lower
  · have hc : d.cols false k = b.cols false k := by simp [d,step,hp]
    specialize lower k
    rw [← hc] at lower
    exact lower

/-- Three plays to open and complete a profitable expedition. Use the
third slot again on any subsequent turns, discarding and taking stock. -/
def build (n : ℕ) : Plan := fun u =>
  if u.ply = turn (n+4) then ⟨1,true,some 0⟩
  else if u.ply = turn (n+2) then ⟨2,true,some 0⟩
  else if u.ply = turn n then ⟨3,true,none⟩
  else dump 3

theorem turn_ne {j n : ℕ} (hjn : j < n) (hn : n < 400) : turn j ≠ turn n := by
  intro e
  have := congrArg Fin.val e
  simp only [turn] at this
  omega

/-- Sufficient evidence that the opponent cannot score during the
stock-only tail of a continuation. -/
structure Defense (P : Card → Prop) (G : ℕ → Board → Prop) : Prop where
  final : ∀ {b q}, G q b → points b false ≤ 0
  answer : ∀ b m t, b.actor = false → Access P b → G (room b) b →
    b.stock ≠ [] → G (room (step b 2 t m)) (step b 2 t m)
  same : ∀ {b d q}, G q b → d.cols false = b.cols false → G q d

theorem cleanup_with {P : Card → Prop} {G : ℕ → Board → Prop} (defense : Defense P G)
    (n : ℕ) (hn : n+4 < 400) (s : Bool → Starts) (y : Plan)
    (b : Board) (t : ℕ) (ht : t ≤ n)
    (lim : Access P b) (own : P (b.hand true 3)) (guard : G (room b) b) :
    points (play y (build n) 2 s t b) false ≤ 0 ∧
    (play y (build n) 2 s t b).cols true = b.cols true := by
  induction t generalizing b with
  | zero => exact ⟨defense.final guard,rfl⟩
  | succ t ih =>
    rw [unfold_play]
    split
    · exact ⟨defense.final guard,rfl⟩
    rename_i h
    have live : b.stock ≠ [] := by simpa using h
    let m := chosen y (build n) s t b
    let d := step b 2 (turn t) m
    have aux : Access P d ∧ P (d.hand true 3) ∧ G (room d) d ∧
        d.cols true = b.cols true := by
      cases ha : b.actor with
      | false =>
        have hother := unchanged_other b (turn t) m
        rw [ha] at hother
        refine ⟨access_step b m _ lim live ?_,?_,defense.answer b m _ ha lim guard live,hother⟩
        · intro _
          rw [ha]
          exact lim.hand _
        · simpa [d,step,ha] using own
      | true =>
        have hm : m = dump 3 := by
          simp only [m,chosen,ha,↓reduceIte,build,view,turn_ne (show t < n+4 by omega) hn,
            turn_ne (show t < n+2 by omega) (by omega),
            turn_ne (show t < n by omega) (by omega)]
        have hl : legal b m = true := by simp [hm,legal,live,dump]
        have eq : resolve b m = dump 3 := (resolve_fixed b m hl).trans hm
        have he : d.cols = b.cols := by unfold d; rw [hm,discard_cols]
        have hb : room d = room b := by simp [room,d,ha,step,eq,dump,drawFrom]
        refine ⟨access_step b m _ lim live ?_,?_,?_,congrFun he true⟩
        · intro _
          rw [eq,ha]
          exact own
        · have hd := draw_ok lim hl
          simp only [d,step,resolve_fixed _ _ hl,ha,Function.update_self]
          rw [hm] at hd ⊢
          simpa [dump] using hd
        · rw [hb]
          exact defense.same guard (congrFun he false)
    obtain ⟨lim',own',guard',he⟩ := aux
    obtain ⟨p,q⟩ := ih d (by omega) lim' own' guard'
    exact ⟨p,q.trans he⟩

theorem original : Defense mild Guard := by
  refine ⟨fun h => guard_score h,guard_step,?_⟩
  intro b d q h e i
  rw [e]
  exact h i

theorem cleanup (n : ℕ) (hn : n+4 < 400) (s : Bool → Starts) (y : Plan)
    (b : Board) (t : ℕ) (ht : t ≤ n)
    (lim : Limited b) (own : mild (b.hand true 3)) (guard : Guard (room b) b) :
    points (play y (build n) 2 s t b) false ≤ 0 ∧
    (play y (build n) 2 s t b).cols true = b.cols true :=
  cleanup_with original n hn s y b t ht lim own guard

def small (c : Card) : Prop := rank c = 0 ∨ color c = 0

/-- Combined restrictions on column lengths and totals after the first
response. That response can only discard or place a wager. -/
def Tiny (b : Board) : Prop :=
  ∀ k, (b.cols false k).length ≤ 1 ∧ ((b.cols false k).map rank).sum = 0

theorem first_reply (b : Board) (m : Move) (t : Ply) (ha : b.actor = false)
    (empty : ∀ k, b.cols false k = [])
    (wager : ∀ j, rank (b.hand false j) = 0)
    (pick : small ((drawFrom b (resolve b m)).headD 0)) :
    let d := step b 2 t m
    Tiny d ∧ ∀ j, small (d.hand false j) := by
  constructor
  · intro k
    simp only [step,ha]
    split
    · rw [Function.update_self,Function.update_apply]
      split <;> simp [empty,wager]
    · simp [empty]
  · intro j
    simp only [step,ha,Function.update_self]
    rw [Function.update_apply]
    split
    · exact pick
    · exact .inl (wager j)

theorem second_reply (b : Board) (m : Move) (t : Ply) (ha : b.actor = false)
    (lim : Limited b) (tiny : Tiny b) (hand : ∀ j, small (b.hand false j)) :
    Guard 2 (step b 2 t m) := by
  intro k
  let c := b.hand false (resolve b m).slot
  have cap : ceiling k ≤ 10 := by unfold ceiling; split <;> decide
  have hc : color c = k → rank c + 2 * ceiling k ≤ 20 := by
    intro he
    have h : small c := hand _
    have hr : rank c ≤ ceiling (color c) := lim.hand _
    rcases h with h|h
    · omega
    · rw [h] at he hr
      rw [← he]
      change rank c ≤ 6 at hr
      change rank c + 2 * 6 ≤ 20
      omega
  obtain ⟨len,sum⟩ := tiny k
  simp only [step,ha]
  split
  · rw [Function.update_self,Function.update_apply]
    split
    · rename_i eq
      have e : color c = k := eq.symm
      change (c :: b.cols false (color c)).length + _ ≤ _ ∧
        ((c :: b.cols false (color c)).map rank).sum + _ ≤ _
      rw [e,List.length_cons,List.map_cons,List.sum_cons]
      exact ⟨by omega,by have := hc e; omega⟩
    · omega
  · omega

theorem stock_and_pile (b : Board) (t : Ply) (m : Move) :
    let d := step b 2 t m
    d.stock.length ≤ b.stock.length ∧ b.stock.length ≤ d.stock.length + 1 ∧
    (b.pile 0).length ≤ (d.pile 0).length + 1 := by
  simp only [step,drawFrom]
  cases (resolve b m).source with
  | none =>
    simp only [Option.isSome_none,Bool.false_eq_true,↓reduceIte,List.length_tail]
    split
    · omega
    · rw [Function.update_apply]
      split
      · rename_i e
        rw [← e,List.length_cons]
        omega
      · omega
  | some k =>
    simp only [Option.isSome_some,↓reduceIte]
    rw [Function.update_apply]
    split
    · rename_i eq
      subst k
      simp
      omega
    · split
      · simp
      · rw [Function.update_apply]
        split
        · rename_i e
          rw [← e,List.length_cons]
          omega
        · omega

end LostCities.OpenChoice
