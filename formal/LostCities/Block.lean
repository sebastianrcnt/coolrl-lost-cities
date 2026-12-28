import LostCities.HiddenStock

/-! A stock arrangement in which the second seat can only deploy cards
from a designated pool A. If the final draw leaves a card outside A in hand,
the round is already over. A plan cannot observe unconsumed stock. -/
namespace LostCities.Isolation
open Denial
variable (A : Finset Card)

def Contained (cols : Color → List Card) :=
  ∀ j, ∀ c ∈ cols j, c ∈ A ∧ color c = j

def block : Plan := fun i => ⟨0,decide (i.hand 0 ∉ A),none⟩
def Clean (l : List Card) := ∀ c ∈ l, c ∈ A

def Ready (cols : Color → List Card) (c : Card) : List Card → Prop
  | [] => c ∉ A → playable (cols (color c)) c = true
  | d :: ds =>
    c ∉ A ∧ playable (cols (color c)) c = true ∧
    Ready (Function.update cols (color c) (c :: cols (color c))) d ds

structure Lock (b : Board) (bad safe : List Card) : Prop where
  missing : Contained A (b.cols true)
  hand : ∀ i, b.hand true i ∈ A
  piles : ∀ k, Clean A (b.pile k)
  draws : Clean A safe
  seq : Ready A (b.cols false) (b.hand false 0) bad
  room : bad.length ≤ safe.length + (if b.actor then 1 else 2)

variable {b : Board} {bad safe : List Card}

theorem lock_restock (h : Lock A b bad safe) (l : List Card) :
    Lock A (restock b l) bad safe :=
  ⟨h.missing,h.hand,h.piles,h.draws,h.seq,h.room⟩

theorem clean_tail {l : List Card} (h : Clean A l) : Clean A l.tail :=
  fun c hc => h c (List.mem_of_mem_tail hc)

theorem clean_head {l : List Card} (h : Clean A l) (he : l ≠ []) :
    l.headD 0 ∈ A := by
  cases l with
  | nil => contradiction
  | cons c cs => exact h c (by simp)

variable {r : Round}

theorem victim (r : Round) (h : Lock A b bad safe) (ha : b.actor = true)
    (hs : b.stock = safe ++ bad) (he : b.stock ≠ []) (t : Ply) (m : Move) :
    Contained A ((step b r t m).cols true) ∧
    ((step b r t m).stock ≠ [] → ∃ safe', Lock A (step b r t m) bad safe' ∧
      (step b r t m).stock.Perm (bad ++ safe')) := by
  have room := h.room
  simp only [ha,ite_true] at room
  let a := resolve b m
  let l := drawFrom b a
  have hl : l ≠ [] := draw_available b _ (resolve_legal b m he)
  have hc : b.hand true a.slot ∈ A := h.hand _
  have miss : Contained A ((step b r t m).cols true) := by
    intro j
    simp only [step,ha,show resolve b m = a from rfl]
    split
    · rw [Function.update_self,Function.update_apply]
      split
      · rename_i eq
        intro c he'
        rcases List.mem_cons.mp he' with rfl|h'
        · exact ⟨hc,eq.symm⟩
        · rw [eq]; exact h.missing _ c h'
      · exact h.missing j
    · exact h.missing j
  refine ⟨miss,fun live => ?_⟩
  -- With no safe card left, drawing stock here would end the round.
  have hn (eq : a.source = none) : safe ≠ [] := by
    intro e
    have hb : bad.length ≤ 1 := by rw [e,List.length_nil] at room; omega
    apply live
    simp only [step,show resolve b m = a from rfl,eq,drawFrom,hs,e,List.nil_append]
    change bad.tail = []
    rw [← List.length_eq_zero_iff,List.length_tail]
    omega
  have hd : l.headD 0 ∈ A := by
    unfold l drawFrom
    cases eq : a.source with
    | none =>
      rw [hs]
      obtain ⟨c,u,hu⟩ := List.exists_cons_of_ne_nil (hn eq)
      rw [hu]
      exact h.draws c (by simp [hu])
    | some k =>
      apply clean_head A (h.piles k)
      simpa only [l,drawFrom,eq] using hl
  have hp : ∀ k, Clean A ((step b r t m).pile k) := by
    let p := if a.place then b.pile else Function.update b.pile (color (b.hand true a.slot))
      (b.hand true a.slot :: b.pile (color (b.hand true a.slot)))
    have ph (k) : Clean A (p k) := by
      unfold p
      split
      · exact h.piles k
      · rw [Function.update_apply]
        split
        · intro c he'
          rcases List.mem_cons.mp he' with rfl|h'
          · exact hc
          · exact h.piles _ c h'
        · exact h.piles k
    intro k
    simp only [step,ha,show resolve b m = a from rfl]
    change Clean A ((match a.source with | none => p | some j => Function.update p j (drawFrom b a).tail) k)
    cases eq : a.source with
    | none => exact ph k
    | some j =>
      simp only [Function.update_apply,drawFrom,eq]
      split
      · exact clean_tail A (h.piles _)
      · exact ph k
  have seq : Ready A ((step b r t m).cols false) ((step b r t m).hand false 0) bad := by
    simp only [step,ha]; split <;> simpa using h.seq
  have hand (i) : (step b r t m).hand true i ∈ A := by
    simp only [step,ha,Function.update_self,Function.update_apply]
    split
    · exact hd
    · exact h.hand _
  cases eq : a.source with
  | none =>
    refine ⟨safe.tail,⟨miss,hand,hp,clean_tail A h.draws,seq,?_⟩,?_⟩
    · change bad.length ≤ safe.tail.length + (if (!b.actor) then 1 else 2)
      simp [ha]; omega
    · obtain ⟨c,u,hu⟩ := List.exists_cons_of_ne_nil (hn eq)
      simp only [step,show resolve b m = a from rfl,eq,drawFrom,hs,hu]
      exact List.perm_append_comm
  | some j =>
    refine ⟨safe,⟨miss,hand,hp,h.draws,seq,?_⟩,?_⟩
    · change bad.length ≤ safe.length + (if (!b.actor) then 1 else 2)
      simp [ha]; omega
    · simp only [step,show resolve b m = a from rfl,eq,hs]
      exact List.perm_append_comm

theorem blocker_tail (r : Round) (h : Lock A b bad safe) (ha : b.actor = false)
    (hs : b.stock = bad ++ safe) (he : b.stock ≠ []) (t : Ply) :
    let m : Move := ⟨0,decide (b.hand false 0 ∉ A),none⟩
    ∃ safe', Lock A (step b r t m) bad.tail safe' ∧
      (step b r t m).stock.Perm (bad.tail ++ safe') := by
  intro m
  have hh : b.hand false 0 ∉ A → playable (b.cols false (color (b.hand false 0))) (b.hand false 0) = true := by
    have hq := h.seq
    cases bad with
    | nil => exact hq
    | cons c cs => exact fun _ => hq.2.1
  have hm : legal b m = true := by
    by_cases hz : b.hand false 0 ∉ A <;> simp [legal,m,ha,he,hz,hh]
  have hp (k) : Clean A ((step b r t m).pile k) := by
    simp only [step,resolve_fixed b m hm,ha,m]
    split
    · exact h.piles _
    · rename_i hn
      rw [Function.update_apply]
      split
      · intro c hc
        rcases List.mem_cons.mp hc with rfl|hc
        · exact by_contra fun h0 => hn (decide_eq_true h0)
        · exact h.piles _ c hc
      · exact h.piles _
  have missing : Contained A ((step b r t m).cols true) := by
    simp only [step,ha]; split <;> simpa using h.missing
  have hand (i) : (step b r t m).hand true i ∈ A := by
    simpa [step,ha] using h.hand i
  have hc : (step b r t m).hand false 0 = b.stock.headD 0 := by
    simp only [step,resolve_fixed b m hm,m,ha,Function.update_self,drawFrom]
  have st : (step b r t m).stock = b.stock.tail := by
    simp only [step,resolve_fixed b m hm,m,drawFrom];rfl
  have room := h.room
  simp only [ha,Bool.false_eq_true,↓reduceIte] at room
  have act : (step b r t m).actor = true := by simp [step,ha]
  have seq := h.seq
  cases bad with
  | nil =>
    simp only [List.tail_nil]
    rw [List.nil_append] at hs
    refine ⟨safe.tail,⟨missing,hand,hp,clean_tail A h.draws,?_,by simp⟩,?_⟩
    · rw [hc,hs,Ready]
      exact fun h0 => (h0 (clean_head A h.draws (hs ▸ he))).elim
    · rw [st,hs,List.nil_append]
  | cons c cs =>
    simp only [List.tail_cons]
    rw [Ready] at seq
    refine ⟨safe,⟨missing,hand,hp,h.draws,?_,?_⟩,?_⟩
    · rw [hc,hs]
      simp only [step,resolve_fixed b m hm]
      simp only [m,ha,seq.1,
        List.cons_append,List.headD_cons]
      exact seq.2.2
    · simp only [act,ite_true]
      rw [List.length_cons] at room
      omega
    · rw [st,hs,List.cons_append,List.tail_cons]

theorem blocker (r : Round) (h : Lock A b bad safe) (ha : b.actor = false)
    (hs : b.stock = bad ++ safe) (he : b.stock ≠ []) (t : Ply) :
    let m : Move := ⟨0,decide (b.hand false 0 ∉ A),none⟩
    ∃ bad' safe', Lock A (step b r t m) bad' safe' ∧
      (step b r t m).stock.Perm (bad' ++ safe') :=
  ⟨bad.tail,blocker_tail A r h ha hs he t⟩

theorem deny (y : Plan) (s : Bool → Starts) (n : ℕ) (h : Lock A b bad safe)
    (hp : b.stock.Perm (bad ++ safe)) : Ordering.Denied (Contained A) r (block A) y s n b := by
  induction n generalizing b bad safe with
  | zero => exact ⟨_,List.Perm.refl _,h.missing⟩
  | succ n ih =>
    by_cases he : b.stock = []
    · refine ⟨_,List.Perm.refl _,?_⟩
      rw [play,if_pos (by simp [restock,he])]
      exact h.missing
    have hn : bad ++ safe ≠ [] := fun e => he ((e ▸ hp : b.stock.Perm []).eq_nil)
    cases ha : b.actor with
    | false =>
      let d := restock b (bad ++ safe)
      have hd : d.actor = false := ha
      apply Ordering.permute (Contained A) hp.symm
      apply Ordering.back (Contained A) hn
      have eq : choose r (block A) y s n d = ⟨0,decide (d.hand false 0 ∉ A),none⟩ := by
        simp [choose,hd,block]
      rw [eq]
      obtain ⟨_,_,h',hp'⟩ := blocker A r (lock_restock A h _) hd rfl hn (t n)
      exact ih h' hp'
    | true =>
      have hn' : safe ++ bad ≠ [] := by simpa [and_comm] using hn
      apply Ordering.permute (Contained A) (List.perm_append_comm.trans hp.symm)
      apply Ordering.back (Contained A) hn'
      let d := restock b (safe ++ bad)
      let a := choose r (block A) y s n d
      obtain ⟨miss,go⟩ := victim A r (lock_restock A h (safe ++ bad)) ha rfl hn' (t n) a
      by_cases live : (step d r (t n) a).stock = []
      · refine ⟨_,List.Perm.refl _,?_⟩
        cases n with
        | zero => exact miss
        | succ n =>
          rw [play,if_pos (by
            change (step d r (t (n+1)) a).stock.isEmpty = true
            rw [live]; rfl)]
          exact miss
      obtain ⟨_,h',hp'⟩ := go live
      exact ih h' hp'

end LostCities.Isolation
