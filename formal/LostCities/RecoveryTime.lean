import LostCities.Recovery

/-! A public lower bound on the remaining time required by a color.
Take the largest ranks that are still playable and have not been committed
by the opponent. These ranks need not actually reach the player's hand. -/
namespace LostCities.Recovery
open Budget OpenChoice Finish

def highFirst : List ℕ := [10,9,8,7,6,5,4,3,2]

def available (own opp : List Card) : List ℕ :=
  (highFirst.filter (fun v => v ∉ opp.map rank)).filter (fun v => limit own < v)

private theorem ordered (own opp : List Card) : (available own opp).Pairwise (· ≥ ·) :=
  ((show highFirst.Pairwise (· ≥ ·) by decide).filter _).filter _

/-- Removing a number from the inventory costs at most its own weight. -/
private theorem remove (f : ℕ → ℕ) (c : ℕ) (l : List ℕ) (h : l.Nodup) :
    (l.map f).sum ≤ f c + ((l.filter (fun a => a ≠ c)).map f).sum := by
  induction l with
  | nil => simp
  | cons a l ih =>
    obtain ⟨ne,hl⟩ := List.nodup_cons.mp h
    by_cases he : a = c
    · subst a
      have keep : l.filter (fun a => a ≠ c) = l := by
        rw [List.filter_eq_self]
        exact fun a ha => by simp; intro e; exact ne (e ▸ ha)
      rw [List.filter_cons_of_neg (by simp),keep,List.map_cons,List.sum_cons]
    · have := ih hl
      rw [List.filter_cons_of_pos (by simpa using he),List.map_cons,List.map_cons,
        List.sum_cons,List.sum_cons]
      omega

private theorem cover (f : ℕ → ℕ) (spent l : List ℕ) (h : l.Nodup) :
    (l.map f).sum ≤ (spent.map f).sum +
      ((l.filter (fun a => a ∉ spent)).map f).sum := by
  induction spent generalizing l with
  | nil => simp
  | cons c spent ih =>
    have cut := remove f c l h
    have remainder := ih _ (h.filter (fun a => a ≠ c))
    have eq : (l.filter (fun a => a ≠ c)).filter (fun a => a ∉ spent) =
        l.filter (fun a => a ∉ c::spent) := by
      rw [List.filter_filter]
      congr 1
      funext i
      simp [Bool.and_comm]
    rw [eq] at remainder
    rw [List.map_cons,List.sum_cons]
    omega

private theorem filter_small (l : List ℕ) (h c : ℕ) :
    (l.map (excess h c)).sum = ((l.filter (fun a => h < a)).map (· - c)).sum := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    rw [List.map_cons,List.sum_cons,ih]
    by_cases ok : h < a <;> simp [ok,excess]

theorem left_over (own opp : List Card) (c : ℕ) :
    let f := excess (limit own) c
    supply f - worth (f ∘ rank) opp ≤ ((available own opp).map (· - c)).sum := by
  let f := excess (limit own) c
  have inventory : supply f = (highFirst.map f).sum := by
    have he : f 0 = 0 := by simp [f,excess]
    simp only [supply,ranks,highFirst,List.map_cons,List.map_nil,
      List.sum_cons,List.sum_nil,he]
    omega
  have cov := cover f (opp.map rank) highFirst (by decide)
  rw [← inventory,List.map_map] at cov
  change supply f - worth (f ∘ rank) opp ≤ _
  unfold f at cov
  rw [filter_small] at cov
  unfold available worth f
  omega

/-- At most t numbers can be gained. The (t+1)-st value, or zero if
exhausted, is a unit price attaining the sum of the top t entries. -/
private theorem price (l : List ℕ) (ordered : l.Pairwise (· ≥ ·)) (t : ℕ) :
    let c := l[t]?.getD 0
    t*c + (l.map (·-c)).sum = (l.take t).sum := by
  induction l generalizing t with
  | nil => simp
  | cons a l ih =>
    obtain ⟨high,tail⟩ := List.pairwise_cons.mp ordered
    cases t with
    | zero =>
      have eq : (l.map (· - a)).sum = 0 := by
        rw [List.sum_eq_zero_iff]
        intro v hv
        obtain ⟨i,hi,rfl⟩ := List.mem_map.mp hv
        exact Nat.sub_eq_zero_of_le (high i hi)
      simp [eq]
    | succ t =>
      have cap : l[t]?.getD 0 ≤ a := by
        by_cases h : t < l.length
        · rw [List.getElem?_eq_getElem h]
          exact high _ (List.getElem_mem h)
        · simp [List.getElem?_eq_none (Nat.le_of_not_lt h)]
      have ht := ih tail t
      simp only [List.getElem?_cons_succ,Nat.add_mul,one_mul,List.map_cons,List.sum_cons,
        List.take_succ_cons] at ht ⊢
      omega

theorem price_exact (own opp : List Card) (t : ℕ) :
    let l := available own opp
    let c := l[t]?.getD 0
    t*c + (l.map (·-c)).sum = (l.take t).sum :=
  price _ (ordered own opp) t

variable (x y : Plan) (r : Round) (s : Bool → Starts) (n : ℕ) (b : Board)
  (p : Bool) (i : Color)

theorem top_bound (sound : Sound b) (t : ℕ)
    (room : ((play x y r s n b).cols p i).length ≤ (b.cols p i).length + t) :
    let l := available (b.cols p i) (b.cols (!p) i)
    amount ((play x y r s n b).cols p i) ≤ amount (b.cols p i) + (l.take t).sum := by
  let l := available (b.cols p i) (b.cols (!p) i)
  let c := l[t]?.getD 0
  have cut := left_over (b.cols p i) (b.cols (!p) i) c
  have eq : t*c + (l.map (·-c)).sum = (l.take t).sum :=
    price_exact (b.cols p i) (b.cols (!p) i) t
  have h := rank_cap_cards x y r s n b p i sound t c room
  change amount _ ≤ amount _ + (l.take t).sum
  unfold ceilingAt at h
  dsimp only at cut h
  unfold l at *
  omega

def cost : ℕ → List ℕ → ℕ
  | 0, _ => 0
  | _+1, [] => 0
  | n+1, a::l => cost (n+1-a) l + 1

private theorem cost_iff (l : List ℕ) (n t : ℕ) :
    n ≤ (l.take t).sum ↔ n ≤ l.sum ∧ cost n l ≤ t := by
  induction l generalizing n t with
  | nil => cases n <;> simp [cost]
  | cons a l ih =>
    cases n with
    | zero => simp [cost]
    | succ n =>
      cases t with
      | zero => simp [cost]
      | succ t =>
        have h := ih (n+1-a) t
        rw [List.take_succ_cons,List.sum_cons,List.sum_cons,cost]
        omega

/-- The number of placements in the optimistic relaxation. Always test
feasibility with possible before using this cost. -/
def needed (own opp : List Card) := cost (20-amount own) (available own opp)
def possible (own opp : List Card) := decide (20 ≤ amount own + (available own opp).sum)

theorem needed_iff (own opp : List Card) (t : ℕ) :
    20 ≤ amount own + ((available own opp).take t).sum ↔
      possible own opp = true ∧ needed own opp ≤ t := by
  rw [possible,decide_eq_true_eq,needed]
  have := cost_iff (available own opp) (20-amount own) t
  omega

def funded (l : List Card) : Prop := l ≠ [] ∧ 0 ≤ score l
instance (l : List Card) : Decidable (funded l) := by unfold funded; infer_instance

theorem time_needed (sound : Sound b)
    (ok : funded ((play x y r s n b).cols p i)) :
    possible (b.cols p i) (b.cols (!p) i) = true ∧
      needed (b.cols p i) (b.cols (!p) i) ≤
        ((play x y r s n b).cols p i).length - (b.cols p i).length := by
  rw [← needed_iff]
  have low := (break_even_iff (sound.continue_play x y r s n) p i ok.1).mp ok.2
  exact low.trans (top_bound x y r s n b p i sound _ (by omega))

/-- The test uses only public columns. S may be all colors or just the
ones that are still unopened. There are at most 32 subsets to check. -/
def affordable (b : Board) (p : Bool) (t : ℕ) (S : Finset Color) : Prop :=
  (∀ i ∈ S, possible (b.cols p i) (b.cols (!p) i) = true) ∧
  (∑ i ∈ S, needed (b.cols p i) (b.cols (!p) i)) ≤ t

instance (b : Board) (p : Bool) (t : ℕ) (S : Finset Color) :
    Decidable (affordable b p t S) := by unfold affordable; infer_instance

def capacity (b : Board) (p : Bool) (t : ℕ) (S : Finset Color) :=
  (S.powerset.filter (affordable b p t)).sup Finset.card

theorem portfolio (sound : Sound b) (S : Finset Color) (t : ℕ)
    (room : plays x y r s p n b ≤ t)
    (ok : ∀ j ∈ S, funded ((play x y r s n b).cols p j)) :
    affordable b p t S := by
  let d := play x y r s n b
  let used (j : Color) := (d.cols p j).length - (b.cols p j).length
  have eq : (∑ j, used j) + depth b p = depth d p := by
    rw [depth,depth,← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun j _ => Nat.sub_add_cancel (extension x y r s n b p j).size
  have cap : depth d p ≤ depth b p + plays x y r s p n b := growth x y r s p n b
  refine ⟨fun j hj => (time_needed x y r s n b p j sound (ok _ hj)).1,?_⟩
  calc
    _ ≤ ∑ j ∈ S, used j :=
      Finset.sum_le_sum fun j hj => (time_needed x y r s n b p j sound (ok _ hj)).2
    _ ≤ ∑ j, used j := Finset.sum_le_univ_sum_of_nonneg fun _ => Nat.zero_le _
    _ ≤ t := by omega

theorem capacity_bound (sound : Sound b) (S : Finset Color) (t : ℕ)
    (room : plays x y r s p n b ≤ t) :
    (S.filter (fun i => funded ((play x y r s n b).cols p i))).card ≤ capacity b p t S := by
  apply Finset.le_sup (f := Finset.card)
  apply Finset.mem_filter.mpr
  exact ⟨Finset.mem_powerset.mpr (Finset.filter_subset _ _),
    portfolio x y r s n b p sound _ t room (fun _ hj => (Finset.mem_filter.mp hj).2)⟩

theorem count_public (n : ℕ) (h : Consistent b (LastTurn.turn n).val)
    (t : ℕ) (S : Finset Color) :
    let a := proxy (LastTurn.view b s n)
    capacity a p t S = capacity b p t S := by
  let a := proxy (LastTurn.view b s n)
  have cols : a.cols = b.cols := (same b s n h).2.2.1
  have he : S.powerset.filter (affordable a p t) =
      S.powerset.filter (affordable b p t) := by
    ext v; simp only [Finset.mem_filter,affordable,cols]
  change capacity a p t S = _
  rw [capacity,he]
  rfl

end LostCities.Recovery
