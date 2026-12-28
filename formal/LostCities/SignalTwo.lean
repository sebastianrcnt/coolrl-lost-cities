import LostCities.SignalWitness

/-! At two stock cards a move losing under the best closing response
can still be strictly best against another single opponent, including
against alternative actions that take a pile and prolong play. -/

noncomputable section
open scoped Classical
namespace LostCities.Finish.Signal
open Counts LastTurn Budget

theorem equal_signal {b : Board} {a z : Move}
    (ha : legal b a = true) (hz : legal b z = true) (he : event b a = event b z) :
    z.source = a.source ∧ gain b z = gain b a := by
  have h : ¬(a.place ≠ z.place ∨ a.source ≠ z.source ∨
      b.hand b.actor a.slot ≠ b.hand b.actor z.slot) :=
    fun h => distinct b a z ha hz h he
  push Not at h
  refine ⟨h.2.1.symm,?_⟩
  by_cases hp : a.place = true
  · rw [gain_play ha hp,gain_play hz (h.1.symm.trans hp),h.2.2]
  · rw [gain_dump ha hp,gain_dump hz (by rw [← h.1]; exact hp)]

/-- The opponent may give away their own points only after the target
move. Closing efficiently elsewhere keeps even pile alternatives in check. -/
theorem two_reward (b : Board) (s : Bool → Starts) (c : ℤ) (n : ℕ)
    (hs : b.stock.length = 2) (hn : n+1 < 400)
    (hc : Consistent b (turn (n+1)).val) (he : opened b b.actor = 0)
    (a : Move) (ha : legal b a = true) (hd : a.source = none) (m : Move) :
    ∃ y, ∀ z, legal b z = true → ∀ w,
      (event b a = event b z →
        duel b s c n z w y = c + now b 0 a - gain (other b) (cash m)) ∧
      (event b a ≠ event b z → duel b s c n z w y ≤ c + lead b.actor b) := by
  let y := branch (turn (n+1)) (event b a) (fun _ => cash m) select
  refine ⟨y,fun z hz w => ⟨fun same => ?_,fun ne => ?_⟩⟩
  · obtain ⟨src,g⟩ := equal_signal ha hz same
    have e : duel b s c n z w y = duel b s c n z w (fun _ => cash m) :=
      agree b s c _ z hn w _ _ (fun i hi => by simp [y,branch,hi,same])
    rw [e,force b s c n z hs (src.trans hd)]
    unfold gain at *
    omega
  · have e : duel b s c n z w y = duel b s c n z w select :=
      (split_reply b s c _ a z hn ne _ _).2 w
    have cap := empty_upper b hs s c n hn hc he z w (Counts.discard z) rfl
    dsimp only at cap
    rw [discard_zero] at cap
    rw [e]; omega

theorem no_strict (b : Board) (s : Bool → Starts) (c : ℤ) (n : ℕ)
    (hs : b.stock.length = 2) (hn : n+1 < 400)
    (hc : Consistent b (turn (n+1)).val) (he : opened b b.actor = 0)
    (a : Move) (ha : legal b a = true) (hd : a.source = none) (m : Move)
    (low : gain (other b) (cash m) ≤ gain b a) :
    ∃ y, ∀ x z, legal b z = true → ∀ w,
      duel b s c n z w y ≤ duel b s c n a x y := by
  obtain ⟨y,hy⟩ := two_reward b s c n hs hn hc he a ha hd m
  refine ⟨y,fun x z hz w => ?_⟩
  rw [(hy a ha x).1 rfl]
  by_cases e : event b a = event b z
  · exact ((hy z hz w).1 e).le
  · have h := (hy z hz w).2 e
    unfold gain at *
    omega


namespace TwoWitness

def b := trace 0 42
def a : Move := ⟨6,true,none⟩
def m : Move := ⟨2,true,none⟩

theorem reached : Visit (policy 0) (late 0 a) sample 358 b :=
  visit_before 0 a 42 (by decide)
theorem stock : b.stock.length = 2 := (trace_clock 0 42 (by decide)).1
theorem live : b.stock ≠ [] := by intro e; have h := stock; simp [e] at h
theorem actor : b.actor = false := (trace_clock 0 42 (by decide)).2
theorem columns (p : Bool) (j : Color) : b.cols p j = [] := (Witness.same 42 p).2 j
theorem empty : opened b b.actor = 0 := by simp [opened,columns]
theorem hc : Consistent b (turn (356+1)).val := (visit_inv reached).2

theorem legal_a : legal b a = true := by simp [legal,a,columns,playable,live]

theorem cost : gain b a = -15 := by
  have card : b.hand false 6 = 6 := (Witness.two_slots 42).1
  rw [gain_play legal_a rfl,actor,show a.slot = 6 from rfl,card,increment,columns]
  rfl

theorem rebate : gain (other b) (cash m) = -40 := by
  have ok : legal (other b) (cash m) = true := by
    simp [legal,other,columns,live,playable,cash,m]
  have card : b.hand true 2 = 24 := (Witness.two_slots 42).2
  rw [gain_play ok rfl]
  simp only [other,actor,Bool.not_false,cash,m,card,increment,columns]
  rfl

theorem reversal (s : Bool → Starts) :
    (∃ y, (∀ x, duel b s 0 356 a x y = 25) ∧
      (∀ z, legal b z = true → event b a ≠ event b z →
        ∀ w, duel b s 0 356 z w y ≤ 0) ∧
      ∀ z, legal b z = true → ∀ w, duel b s 0 356 z w y ≤ 25) ∧
      (∀ x, duel b s 0 356 a x stop = -15) ∧
      ∀ v, 0 ≤ duel b s 0 356 (Counts.discard a) stop v := by
  have lead0 : lead b.actor b = 0 := by simp [lead,points,columns]
  have price : now b 0 a = -15 := by simpa [gain,lead0] using cost
  obtain ⟨y,hy⟩ := two_reward b s 0 356 stock (by decide) hc empty a legal_a rfl m
  simp only [lead0,price,rebate] at hy
  refine ⟨⟨y,fun x => ?_,fun z hz ne w => ?_,fun z hz w => ?_⟩,fun x => ?_,fun v => ?_⟩
  · rw [(hy a legal_a x).1 rfl]; norm_num
  · exact (hy z hz w).2 ne
  · by_cases h : event b a = event b z
    · rw [(hy z hz w).1 h]; norm_num
    · exact ((hy z hz w).2 h).trans (by decide)
  · have eq := force b s 0 356 a stock rfl x (Counts.discard ⟨0,false,none⟩)
    rw [show cash (Counts.discard ⟨0,false,none⟩) = Counts.discard ⟨0,false,none⟩ from rfl,
      discard_zero,price,zero_add,sub_zero] at eq
    exact eq
  · obtain ⟨q,hq⟩ := best_exists (other b) (by simp only [other]; exact live)
    have cap : gain (other b) q ≤ 0 := by
      by_cases h : q.place = true
      · rw [gain_play hq.1 h,increment]
        simp only [other,columns,show score [] = 0 from rfl,sub_zero]
        apply single_nonpos
      · exact (gain_dump hq.1 h).le
    have free : now b 0 (Counts.discard a) = 0 := by simpa [gain,lead0] using discard_zero b a
    have lower := two_lower b stock s 0 356 (Counts.discard a) rfl hq v
    rw [free] at lower
    omega

end TwoWitness

end LostCities.Finish.Signal
