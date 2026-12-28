import LostCities.HandBook
import LostCities.RankBudget
import LostCities.Rush

/-! A refinement of stock isolation which accounts for the blocker's score.
The stock is selected once for a given pair of plans. -/
namespace LostCities.First
open Denial Isolation OpenChoice

def Numeric (e : Color → List Card) : Prop :=
  ∀ j c, c ∈ e j → 0 < rank c

def Strong (A : Finset Card) (c : Card) := c ∉ A → 6 ≤ rank c

structure Track (A : Finset Card) (b : Board) (bad : List Card) : Prop where
  nums : Numeric (b.cols false)
  supply : Strong A (b.hand false 0)
  rest : ∀ c ∈ bad, Strong A c
  mass : 132 ≤ rowsWorth rank (b.cols false) + 6 * bad.length

variable {A : Finset Card} {b : Board} {bad safe : List Card} {r : Round}

theorem next (h : Lock A b bad safe) (tr : Track A b bad) (ha : b.actor = false)
    (hs : b.stock = bad ++ safe) (he : b.stock ≠ []) (t : Ply) :
    Track A (step b r t ⟨0,decide (b.hand false 0 ∉ A),none⟩) bad.tail := by
  let c := b.hand false 0
  let m : Move := ⟨0,decide (c ∉ A),none⟩
  have hh : c ∉ A → playable (b.cols false (color c)) c = true := by
    have seq := h.seq
    cases bad with
    | nil => exact seq
    | cons => exact fun _ => seq.2.1
  have ok : legal b m = true := by
    by_cases e : c ∉ A <;> simp [m,legal,ha,he,e,hh,c] at *
  have eq : (step b r t m).hand false 0 = b.stock.headD 0 := by
    simp only [step,resolve_fixed _ _ ok,m,ha,Function.update_self,drawFrom]
  change Track A (step b r t m) _
  have strong : Strong A ((step b r t m).hand false 0) := by
    rw [eq]
    intro out
    have mem : b.stock.headD 0 ∈ b.stock := by
      cases e : b.stock with
      | nil => contradiction
      | cons => simp
    rw [hs,List.mem_append] at mem
    rw [hs] at out ⊢
    exact mem.elim (fun q => tr.rest _ q out) (fun q => (out (h.draws _ q)).elim)
  refine ⟨?_,strong,fun d hd => tr.rest _ (List.mem_of_mem_tail hd),?_⟩
  · intro j d hd
    simp only [step,resolve_fixed _ _ ok,m,ha,decide_eq_true_eq] at hd
    split at hd
    · rename_i out
      rw [Function.update_self,Function.update_apply] at hd
      split at hd
      · rcases List.mem_cons.mp hd with rfl|old
        · exact lt_of_lt_of_le (by decide : 0 < 6) (tr.supply out)
        exact tr.nums _ _ old
      exact tr.nums _ _ hd
    exact tr.nums _ _ hd
  · have mass := tr.mass
    simp only [step,resolve_fixed _ _ ok,m,ha,decide_eq_true_eq]
    split
    · rename_i out
      rw [Function.update_self,push_card,List.length_tail]
      have := tr.supply out
      omega
    · rename_i inside
      have seq := h.seq
      cases bad with
      | nil => exact mass
      | cons => exact (inside seq.1).elim

def done (A : Finset Card) (d : Board) :=
  Contained A (d.cols true) ∧ Numeric (d.cols false) ∧ 126 ≤ rowsWorth rank (d.cols false)

def clock (b : Board) (n : ℕ) := 2*b.stock.length ≤ n + if b.actor then 0 else 1

theorem deny (y : Plan) (s : Bool → Starts) (n : ℕ) (h : Lock A b bad safe)
    (hp : b.stock.Perm (bad ++ safe)) (tr : Track A b bad) (tick : clock b n) :
    Ordering.Realized (done A) r (block A) y s n b := by
  induction n generalizing b bad safe with
  | zero =>
    have len := hp.length_eq
    simp only [List.length_append] at len
    unfold clock at tick
    have emp : bad.length = 0 := by split at tick <;> omega
    have := tr.mass
    exact ⟨_,List.Perm.refl _,h.missing,tr.nums,by rw [emp] at this; simpa using
      (show 126 ≤ rowsWorth rank (b.cols false) by omega)⟩
  | succ n ih =>
    by_cases he : b.stock = []
    · have em := (he ▸ hp : ([] : List Card).Perm _).symm.eq_nil
      have := tr.mass
      rw [(List.append_eq_nil_iff.mp em).1,List.length_nil] at this
      refine ⟨_,List.Perm.refl _,?_⟩
      rw [play,if_pos (by simp [restock,he])]
      exact ⟨h.missing,tr.nums,by change 126 ≤ rowsWorth rank (b.cols false);omega⟩
    have hn : bad ++ safe ≠ [] := fun e => he ((e ▸ hp : b.stock.Perm []).eq_nil)
    unfold clock at tick
    cases ha : b.actor with
    | false =>
      let d := restock b (bad ++ safe)
      have hd : d.actor = false := ha
      apply Ordering.permuteBoard _ hp.symm
      apply Ordering.backBoard _ hn
      have eq : choose r (block A) y s n d = ⟨0,decide (d.hand false 0 ∉ A),none⟩ := by
        simp [choose,hd,Isolation.block]
      rw [eq]
      obtain ⟨_,h',hp'⟩ := blocker_tail A r (lock_restock A h _) hd rfl hn (t n)
      apply ih h' hp' (next (lock_restock A h (bad ++ safe)) ⟨tr.nums,tr.supply,tr.rest,tr.mass⟩ hd rfl hn _)
      unfold clock
      rw [Rush.step_stock _ _ _ _ rfl]
      have len : d.stock.length = b.stock.length := hp.length_eq.symm
      rw [len]
      simp [ha] at tick
      split <;> omega
    | true =>
      have hn' : safe ++ bad ≠ [] := by simpa [and_comm] using hn
      apply Ordering.permuteBoard _ (List.perm_append_comm.trans hp.symm)
      apply Ordering.backBoard _ hn'
      let d := restock b (safe ++ bad)
      let a := choose r (block A) y s n d
      let e := step d r (t n) a
      have hd : d.actor = true := ha
      have act : e.actor = false := by simp [e,step,hd]
      have cols : e.cols false = b.cols false := by unfold e; simp only [step,hd]; split <;> simp [d,restock,ha]
      have hand : e.hand false = b.hand false := by simp [e,step,d,restock,ha]
      obtain ⟨miss,go⟩ := victim A r (lock_restock A h (safe ++ bad)) hd rfl hn' (t n) a
      by_cases live : e.stock = []
      · refine ⟨_,List.Perm.refl _,?_⟩
        have eq : play (block A) y r s n (restock e e.stock) = e := by
          change play _ _ _ _ n e = _
          cases n <;> simp [play,live]
        change done A (play _ _ _ _ n (restock e e.stock))
        rw [eq]
        have len : bad.length ≤ 1 := by
          have z : e.stock.length = 0 := by rw [live];rfl
          have le : d.stock.length ≤ e.stock.length + 1 := by
            simp only [e,step,drawFrom]
            cases (resolve d a).source <;> simp
            omega
          simp only [d,restock,List.length_append] at le
          omega
        refine ⟨miss,?_,?_⟩ <;> rw [cols]
        · exact tr.nums
        have := tr.mass
        omega
      obtain ⟨_,h',hp'⟩ := go live
      apply ih h' hp'
      · change Track A e bad
        exact ⟨cols.symm ▸ tr.nums, by rw [hand];exact tr.supply,tr.rest,by rw [cols];exact tr.mass⟩
      · change clock e n
        simp [clock,act]
        have len : d.stock.length = b.stock.length :=
          (List.perm_append_comm.trans hp.symm).length_eq
        have le : e.stock.length ≤ d.stock.length := Rush.step_le _ _ _ _
        simp [ha] at tick
        omega
end LostCities.First
