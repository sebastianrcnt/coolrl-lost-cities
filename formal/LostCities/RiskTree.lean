import LostCities.RaceAction
import LostCities.FourStock

/-! Enumerate final scores of one expedition in a relaxation where any
still legal rank can be supplied. Chronology, remaining placements, the
three-investment limit and the eight-card bonus are all retained. -/
namespace LostCities.OpenRisk
open Budget OpenChoice Recovery

def investments (l : List ℕ) := (l.filter (· == 0)).length

def payout (l : List ℕ) : ℤ :=
  if l.isEmpty then 0 else
  ((l.sum : ℤ) - 20) * (1 + (investments l : ℤ)) + (if 8 ≤ l.length then 20 else 0)

theorem investments_eq (l : List Card) : investments (l.map rank) = bets l := by
  simp [investments,bets,List.filter_map,Function.comp_def]

theorem payout_eq (l : List Card) : payout (l.map rank) = score l := by
  simp [payout,score,investments_eq,bets]

def choices (l : List ℕ) : List ℕ :=
  let top := l.headD 0
  (if top = 0 ∧ investments l < 3 then [0] else []) ++
    highFirst.filter (fun v => top < v)

/-- A branch can end immediately, including when all later turns are
spent in other colors. Entries can repeat, so this list is not a prior. -/
def outcomes : ℕ → List ℕ → List ℤ
  | 0, l => [payout l]
  | t+1, l => payout l :: (choices l).flatMap (fun v => outcomes t (v::l))

theorem stopped (t : ℕ) (l : List ℕ) : payout l ∈ outcomes t l := by
  cases t <;> simp [outcomes]

theorem future {l z : List Card} {n : ℕ} (h : Extend n l z) :
    (∃ a, z = a ++ l) ∧ bets l ≤ bets z := by
  induction h with
  | same => exact ⟨⟨[],rfl⟩,le_rfl⟩
  | @grow _ _ a _ ok _ ih =>
    obtain ⟨⟨t,rfl⟩,more⟩ := ih
    exact ⟨⟨t ++ [a],by simp⟩,(Extension.push ok).wagers.trans more⟩

theorem listed {l z : List Card} {n : ℕ} (h : Extend n l z) (cap : bets z ≤ 3) :
    score z ∈ outcomes n (l.map rank) := by
  induction h with
  | same => rw [← payout_eq];exact stopped _ _
  | @grow t l a z ok e ih =>
    have legalRank : (l.map rank).headD 0 = 0 ∨ (l.map rank).headD 0 < rank a := by
      cases l with
      | nil => simp
      | cons c l => simpa [playable] using ok
    have cand : rank a ∈ choices (l.map rank) := by
      unfold choices
      apply List.mem_append.mpr
      by_cases hz : rank a = 0
      · have bound := (future e).2.trans cap
        have inc : bets (a :: l) = bets l + 1 := by simp [bets,hz]
        left
        rw [if_pos ⟨by omega,by rw [investments_eq];omega⟩,hz]
        simp
      · right
        apply List.mem_filter.mpr
        exact ⟨(by decide : ∀ c : Card, rank c ≠ 0 → rank c ∈ highFirst) a hz,
          decide_eq_true (by omega)⟩
    rw [outcomes]
    exact List.mem_cons_of_mem _ (List.mem_flatMap.mpr ⟨rank a,cand,ih cap⟩)

theorem max_bets {b : Board} (sound : Sound b) (p : Bool) (k : Color) :
    bets (b.cols p k) ≤ 3 := by
  let cost := fun v : ℕ => if v = 0 then 1 else 0
  have eq (l : List Card) : worth (cost ∘ rank) l = bets l := by
    induction l with
    | nil => rfl
    | cons a l ih =>
      by_cases hz : rank a = 0 <;> simp [worth,cost,bets,hz] at ih ⊢ <;> omega
  have bal := shared sound p k cost
  rw [eq,show supply cost = 3 from rfl] at bal
  omega

/-- Extending a single column uses at most one placement on each own turn,
for either seat and in every round. -/
theorem trajectory (x y : Plan) (r : Round) (s : Bool → Starts) (p : Bool)
    (n : ℕ) (b : Board) (i : Color) :
    Extend (plays x y r s p n b) (b.cols p i) ((play x y r s n b).cols p i) := by
  induction n generalizing b with
  | zero => rw [play];exact .same
  | succ n ih =>
    rw [play,plays]
    split
    · exact .same
    rename_i live
    let t : Ply := ⟨(399-n)%400,Nat.mod_lt _ (by decide)⟩
    let m := (if b.actor then y else x)
      ⟨b.actor,r,t,b.hand b.actor,s b.actor,b.past b.actor⟩
    let d := step b r t m
    let q := plays x y r s p n d
    change Extend ((if b.actor = p then 1 else 0) + q) (b.cols p i) ((play x y r s n d).cols p i)
    have e := ih d
    have skip (eq : d.cols p i = b.cols p i) :
        Extend ((if b.actor = p then 1 else 0) + q) (b.cols p i)
          ((play x y r s n d).cols p i) := by
      rw [eq] at e
      exact e.mono (Nat.le_add_left _ _)
    by_cases actor : p = b.actor
    · subst p
      by_cases place : (resolve b m).place = true
      · by_cases clr : i = color (b.hand b.actor (resolve b m).slot)
        · subst i
          have ok := (Bool.and_eq_true_iff.mp (resolve_legal b m (by simpa using live))).1
          simp [place] at ok
          rw [if_pos rfl,Nat.add_comm]
          refine .grow ok ?_
          simpa only [q,d,step,place,↓reduceIte,Function.update_self] using e
        · apply skip;simp [d,step,place,clr]
      · apply skip;simp [d,step,place]
    · apply skip
      simp only [d,step]
      split <;> simp [actor]

theorem listed_play (x y : Plan) (r : Round) (s : Bool → Starts) (p : Bool)
    (n : ℕ) (b : Board) (i : Color) (sound : Sound b)
    {t : ℕ} (time : plays x y r s p n b ≤ t) :
    score ((play x y r s n b).cols p i) ∈ outcomes t ((b.cols p i).map rank) :=
  listed ((trajectory x y r s p n b i).mono time) (max_bets (sound.continue_play x y r s n) p i)

end LostCities.OpenRisk
