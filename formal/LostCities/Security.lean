import LostCities.CountPaths

/-! With one card left, the opponent can immediately stop if offered a turn.
Hence the best immediate ending is a maximin move, even allowing pile draws. -/
noncomputable section
open scoped Classical
namespace LostCities.Counts

def stop : Plan := fun _ => ⟨0,false,none⟩
def cash (a : Move) : Move := {a with source := none}
def time (n : ℕ) : Ply := ⟨(399-n)%400,Nat.mod_lt _ (by decide)⟩

def now (b : Board) (n : ℕ) (m : Move) : ℤ :=
  let a := step b 2 (time n) m
  points a b.actor - points a (!b.actor)

theorem cash_legal (b : Board) (hs : b.stock.length = 1) (m : Move) (hl : legal b m = true) :
    legal b (cash m) = true := by
  have he : b.stock ≠ [] := by intro e; simp [e] at hs
  exact Bool.and_eq_true_iff.mpr ⟨(Bool.and_eq_true_iff.mp hl).1,by simp [cash,he]⟩

theorem cash_eq (b : Board) (hs : b.stock.length = 1) (n : ℕ) (m : Move) (hl : legal b m = true) :
    now b n (cash m) = now b n m := by
  simp only [now,points,step,resolve_fixed b m hl,resolve_fixed b _ (cash_legal b hs m hl)]
  rfl

theorem stock_empty (b : Board) (hs : b.stock.length ≤ 1) (m : Move) (hd : m.source = none)
    (t : Ply) : (step b 2 t m).stock = [] := by
  have hr : (resolve b m).source = none := by unfold resolve; split <;> simp [hd]
  have hh : b.stock.tail = [] := by rw [← List.length_eq_zero_iff,List.length_tail]; omega
  simp [step,hr,drawFrom,hh]

theorem empty_play (b : Board) (h : b.stock = []) (x y : Plan) (s : Bool → Starts) (n : ℕ) :
    play x y 2 s n b = b := by
  cases n with
  | zero => rfl
  | succ n => rw [play,h]; rfl

theorem immediate (b : Board) (hs : b.stock.length = 1) (m : Move) (hd : m.source = none)
    (x y : Plan) (s : Bool → Starts) (c : ℤ) (n : ℕ) :
    finalValue x y s c n b m = c + now b n m := by
  simp only [finalValue]
  rw [empty_play _ (stock_empty b hs.le m hd _),add_sub_assoc]
  rfl

-- The seat that did not play m can always force the same payoff as cash m.
def reply (b : Board) (x y : Plan) : Plan × Plan :=
  if b.actor then (stop,y) else (x,stop)

theorem answer (b : Board) (hs : b.stock.length = 1) (m : Move)
    (x y : Plan) (s : Bool → Starts) (c : ℤ) (n : ℕ) :
    finalValue (reply b x y).1 (reply b x y).2 s c n b m = c + now b n m := by
  let d := step b 2 (time n) m
  have ha : d.actor = !b.actor := rfl
  have hl : d.stock.length ≤ 1 := by
    simp only [d,step]
    split
    · exact hs.le
    · rename_i h
      cases he : (resolve b m).source with
      | none => simp [drawFrom,he,hs]
      | some k => simp [he] at h
  have hc : (play (reply b x y).1 (reply b x y).2 2 s n d).cols = d.cols := by
    cases n with
    | zero => rfl
    | succ n =>
      rw [play]
      split
      · rfl
      have eq : (if d.actor then (reply b x y).2 else (reply b x y).1) = stop := by
        rw [ha]; unfold reply; cases b.actor <;> rfl
      dsimp only
      rw [eq]
      unfold stop
      rw [empty_play _ (stock_empty d hl _ rfl _)]
      simp only [step,resolve]
      split <;> rfl
  change c + points (play _ _ _ _ _ d) _ - points (play _ _ _ _ _ d) _ = c + (points d _ - points d _)
  simp only [points,hc,add_sub_assoc]

/-- Uniform security certificate. The chosen move secures v against every
reply. The same stopping response limits every alternative to at most v. -/
def Secure (b : Board) (s : Bool → Starts) (c : ℤ) (n : ℕ) (m : Move) (v : ℤ) : Prop :=
  legal b m = true ∧
  (∀ x y, finalValue x y s c n b m = v) ∧
  (∀ a, legal b a = true → ∀ x y, finalValue (reply b x y).1 (reply b x y).2 s c n b a ≤ v)

theorem secure_end (b : Board) (hs : b.stock.length = 1) (s : Bool → Starts) (c : ℤ) (n : ℕ) :
    ∃ m v, Secure b s c n m v ∧ m.source = none ∧
      opened (step b 2 (time n) m) b.actor = opened b b.actor := by
  let opts := Finset.univ.filter (fun a => legal b a = true)
  have he : b.stock ≠ [] := by intro h; simp [h] at hs
  have mem (a : Move) : a ∈ opts ↔ legal b a = true := by simp [opts]
  have hn : opts.Nonempty := ⟨_,(mem _).mpr (legal_discard b he default)⟩
  obtain ⟨a,ha,hmax⟩ := Finset.exists_max_image opts (now b n) hn
  have h := (mem a).mp ha
  have hc := cash_legal b hs a h
  have best : ∀ z, legal b z = true → ∀ x y,
      finalValue (reply b x y).1 (reply b x y).2 s c n b z ≤ c + now b n (cash a) := by
    intro z hz x y
    rw [answer b hs,cash_eq b hs n a h]
    exact add_le_add_right (hmax z ((mem _).mpr hz)) _
  refine ⟨cash a,_,⟨hc,fun x y => immediate b hs _ rfl x y s c n,best⟩,rfl,?_⟩
  apply le_antisymm _ (count_mono b _ _)
  by_contra! ho
  have loss := last_stock_open_loss (reply b stop stop).1 (reply b stop stop).2 s c n b hs
    (cash a) rfl ho
  rw [answer b hs] at loss
  have := best _ (legal_discard b he (cash a)) stop stop
  omega

/-- Against the stopping reply, ANY opening (even with a pile pickup)
loses at least ten points compared with the guaranteed value. -/
theorem opening_risk {b : Board} {s : Bool → Starts} {c : ℤ} {n : ℕ}
    {m : Move} {v : ℤ} (h : Secure b s c n m v) (hs : b.stock.length = 1)
    (a : Move) (ho : opened b b.actor < opened (step b 2 (time n) a) b.actor)
    (x y : Plan) :
    finalValue (reply b x y).1 (reply b x y).2 s c n b a + 10 ≤ v := by
  have he : b.stock ≠ [] := by intro e; simp [e] at hs
  have hcost := opening_cost b (time n) a ho
  have other (u : Move) :
      points (step b 2 (time n) u) (!b.actor) = points b (!b.actor) := by
    unfold points
    simp only [step]
    split
    · cases b.actor <;> simp
    · rfl
  have same : points (step b 2 (time n) (discard a)) b.actor = points b b.actor := by
    unfold points
    simp only [step,resolve,discard]
    split <;> rfl
  have hstop := h.2.2 _ (legal_discard b he a) x y
  rw [answer b hs] at hstop ⊢
  simp only [now,other,same] at hstop ⊢
  omega

theorem all_six (k : ℕ) (hk : k ≤ 5) :
    let b := trace k 43
    ∃ m v, Secure b (starts k) 0 356 m v ∧ m.source = none ∧
      opened (step b 2 43 m) b.actor = k := by
  obtain ⟨hs,hk',_⟩ := last_stock_counts k hk
  obtain ⟨m,v,h,hd,ho⟩ := secure_end _ hs (starts k) 0 356
  exact ⟨m,v,h,hd,ho.trans hk'⟩
end LostCities.Counts
