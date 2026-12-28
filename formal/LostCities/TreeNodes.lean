import LostCities.TreeDeal

/-! Total nodes without transposition merging. A round begins with one
chance node for both the deal and (if tied) the choice of starter. -/
noncomputable section
open scoped Classical
namespace LostCities.Tree
open LastTurn

def nodes (r : Round) (f : Board → ℕ) : ℕ → Board → ℕ
  | 0, b => f b
  | n+1, b => if b.stock.isEmpty then f b else
      1 + fan (edge b r (turn n) (nodes r f n))

structure Bounds (k a b : ℕ) : Prop where
  pos : 0 < a
  low : a ≤ b
  high : b ≤ k*a

private theorem root {k a b : ℕ} (h : Bounds k a b) : Bounds (k+1) a (1+b) := by
  refine ⟨h.pos,h.low.trans (Nat.le_add_left _ _),?_⟩
  rw [Nat.add_mul,one_mul]
  have := h.high
  have := h.pos
  omega

private theorem sums {D : Type} [Fintype D] [Nonempty D] {k : ℕ} {a b : D → ℕ}
    (h : ∀ d, Bounds k (a d) (b d)) : Bounds k (∑ d, a d) (∑ d, b d) := by
  refine ⟨Finset.sum_pos (fun d _ => (h d).pos) Finset.univ_nonempty,
    Finset.sum_le_sum (fun d _ => (h d).low),?_⟩
  rw [Finset.mul_sum]
  exact Finset.sum_le_sum fun d _ => (h d).high

private theorem fan_scale (k : ℕ) (g : Move → ℕ) :
    k * fan g = fan (fun m => k * g m) := by simp only [fan,Finset.mul_sum,mul_add]

private theorem at_step (r : Round) (b : Board) (live : b.stock ≠ []) (t : Ply)
    {k : ℕ} {f g : Board → ℕ} (h : ∀ v, Bounds k (f v) (g v)) :
    Bounds k (fan (edge b r t f)) (fan (edge b r t g)) := by
  constructor
  · unfold fan
    apply Finset.sum_pos _ Finset.univ_nonempty
    intro i _
    have ok : legal b ⟨i,false,none⟩ = true := by simp [legal,live]
    have p : 0 < edge b r t f ⟨i,false,none⟩ := by rw [edge,if_pos ok]; exact (h _).pos
    omega
  · apply fan_le
    intro m
    unfold edge
    split
    · exact (h _).low
    · exact le_rfl
  · rw [fan_scale]
    apply fan_le
    intro m
    unfold edge
    split
    · exact (h _).high
    · simp

theorem one_round (r : Round) {k : ℕ} {f g : Board → ℕ}
    (h : ∀ v, Bounds k (f v) (g v)) (n : ℕ) (b : Board) :
    Bounds (k+n) (leaves r f n b) (nodes r g n b) := by
  induction n generalizing b with
  | zero => exact h b
  | succ n ih =>
    rw [leaves,nodes]
    split
    · exact ⟨(h b).pos,(h b).low,(h b).high.trans (Nat.mul_le_mul_right _ (by omega))⟩
    · rename_i live
      exact root (at_step r b (by simpa using live) _ ih)

def allNodes : List Round → ℤ → (Bool → History) → ℕ
  | [], _, _ => 1
  | r :: rs, m, past =>
    1 + ∑ d : Pack, startCount m fun p =>
      nodes r (fun b => allNodes rs (m + points b false - points b true) b.past)
        400 (deal (canonical d) p past)

private theorem starts (m : ℤ) {k : ℕ} {f g : Bool → ℕ} (h : ∀ p, Bounds k (f p) (g p)) :
    Bounds k (startCount m f) (startCount m g) := by
  unfold startCount
  split
  · rw [add_comm (f false),add_comm (g false)]
    simpa only [Fintype.sum_bool] using sums h
  · exact h _

theorem series_nodes (rs : List Round) (m : ℤ) (past : Bool → History) :
    Bounds (1+401*rs.length) (series canonical rs m past) (allNodes rs m past) := by
  induction rs generalizing m past with
  | nil => simp only [series,allNodes,List.length_nil,mul_zero,add_zero]; exact ⟨by decide,le_rfl,le_rfl⟩
  | cons r rs ih =>
    haveI : Nonempty Pack := Fintype.card_pos_iff.mp (by rw [pack_count]; decide)
    rw [series,allNodes,List.length_cons,
      show 1 + 401 * (rs.length+1) = 1 + 401*rs.length + 400 + 1 by omega]
    apply root
    apply sums
    intro d
    apply starts
    intro p
    exact one_round r (fun b => ih _ _) 400 _

def nodeCount := allNodes [0,1,2] 0 (fun _ _ _ => none)

private theorem extract {a b : ℕ} (h : Bounds 1204 a b) : a ≤ b ∧ b ≤ 1204 * a :=
  ⟨h.low,h.high⟩
theorem node_ratio : count ≤ nodeCount ∧ nodeCount ≤ 1204 * count := by
  have h := series_nodes [0,1,2] 0 (fun _ _ _ => none)
  rw [show 1+401*([0,1,2] : List Round).length = 1204 by decide] at h
  exact extract h

set_option exponentiation.threshold 4000 in
theorem node_digits : 429708 * 10^1911 ≤ nodeCount ∧ nodeCount ≤ 606600 * 10^2316 := by
  refine ⟨match_digits.1.trans node_ratio.1,node_ratio.2.trans ?_⟩
  exact (Nat.mul_le_mul_left 1204 match_digits.2).trans (by decide +kernel)

end LostCities.Tree
