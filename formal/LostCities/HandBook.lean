import LostCities.HandLimits

/-! A safe baseline using only the original eight cards of each round.
Select a subset for each color maximizing its final score. Visit the slots in
ascending order, drawing stock each turn. All later turns discard. This
policy does not need to see any future draw or any opposing card. -/
noncomputable section
open scoped Classical
namespace LostCities.SafeStart
open OpeningTarget

abbrev Mask := Fin 8 → Bool
abbrev Cols := Color → List Card

def takeIt (h : Hand) (m : Mask) (v : Cols) (i : Fin 8) : Bool :=
  m i && playable (v (color (h i))) (h i)

def put (h : Hand) (m : Mask) (v : Cols) (i : Fin 8) : Cols :=
  if takeIt h m v i then Function.update v (color (h i)) (h i :: v (color (h i))) else v

def schedule (h : Hand) (m : Mask) : ℕ → Cols
  | 0 => fun _ => []
  | n+1 =>
    let v := schedule h m n
    if hn : n < 8 then put h m v ⟨n,hn⟩ else v

theorem schedule_stable (h : Hand) (m : Mask) (n : ℕ) (hn : 8 ≤ n) :
    schedule h m n = schedule h m 8 := by
  induction n,hn using Nat.le_induction with
  | base => rfl
  | succ n hn ih => rw [schedule,dif_neg (not_lt_of_ge hn),ih]

theorem same_color (h : Hand) (m u : Mask) (j : Color) (n : ℕ)
    (same : ∀ i, color (h i) = j → m i = u i) :
    schedule h m n j = schedule h u n j := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [schedule,schedule]
    split
    · rename_i hn
      let i : Fin 8 := ⟨n,hn⟩
      change put h m (schedule h m n) i j = put h u (schedule h u n) i j
      by_cases eq : color (h i) = j
      · subst j
        simp [put,takeIt,same i rfl,ih]
        split <;> simp [ih]
      · unfold put;split_ifs <;> simp [Ne.symm eq,ih]
    · exact ih

def valuation (h : Hand) (j : Color) (m : Mask) := score (schedule h m 8 j)

private theorem exists_max (h : Hand) (j : Color) :
    ∃ m, ∀ u, valuation h j u ≤ valuation h j m := by
  obtain ⟨m,_,le⟩ := Finset.exists_max_image Finset.univ (valuation h j) Finset.univ_nonempty
  exact ⟨m,fun u => le u (Finset.mem_univ _)⟩

def choose (h : Hand) (j : Color) : Mask := Classical.choose (exists_max h j)
def book (h : Hand) : Mask := fun i => choose h (color (h i)) i

/-- Each color can maximize independently, and the union of the five
selected masks simultaneously attains all five individual maxima. -/
theorem optimal_book (h : Hand) (j : Color) (u : Mask) :
    valuation h j u ≤ valuation h j (book h) := by
  have le := Classical.choose_spec (exists_max h j) u
  have eq := same_color h (book h) (choose h j) j 8 (by intro i hi; simp [book,hi])
  unfold valuation
  rw [eq]
  exact le

theorem safe_book (h : Hand) (j : Color) : 0 ≤ valuation h j (book h) := by
  let m : Mask := fun _ => false
  have eq (n : ℕ) : schedule h m n = (fun _ => []) := by
    induction n with
    | zero => rfl
    | succ n ih =>
      rw [schedule,ih]
      split <;> simp [put,takeIt,m]
  have zero : valuation h j m = 0 := by rw [valuation,eq];rfl
  exact zero.symm.trans_le (optimal_book h j m)

section
variable (pick : Hand → Mask)

def requestBy (h : Hand) (n : ℕ) : Move :=
  if hn : n < 8 then ⟨⟨n,hn⟩,takeIt h (pick h) (schedule h (pick h) n) ⟨n,hn⟩,none⟩
  else ⟨0,false,none⟩

def byHand : Plan := fun i =>
  match i.starts i.round with
  | none => ⟨0,false,none⟩
  | some h => requestBy pick h (i.ply.val / 2)

private def elapsed (p : Bool) (n : ℕ) (b : Board) :=
  (400 - n + if b.actor = p then 0 else 1) / 2

private def turn (n : ℕ) : Ply := ⟨(399-n)%400,Nat.mod_lt _ (by decide)⟩

private structure Ready (p : Bool) (h : Hand) (n : ℕ) (b : Board) : Prop where
  clock : n ≤ 400
  stock : n ≤ 356 + b.stock.length
  slots : ∀ i : Fin 8, elapsed p n b ≤ i.val → b.hand p i = h i
  fields : b.cols p = schedule h (pick h) (elapsed p n b)

variable {p : Bool} {h : Hand} {n : ℕ} {b : Board}

private theorem ticking (r : Round) (a : Move) (h : n+1 ≤ 356 + b.stock.length) :
    n ≤ 356 + (step b r (turn n) a).stock.length := by
  cases e : (resolve b a).source <;> simp [step,e,drawFrom] <;> omega

private theorem rival (r : Round) (a : Move) (z : Ready pick p h (n+1) b) (ne : b.actor ≠ p) :
    Ready pick p h n (step b r (turn n) a) := by
  have alt : (!b.actor) = p := by cases e : b.actor <;> cases p <;> simp [e] at ne ⊢
  have eq : elapsed p n (step b r (turn n) a) = elapsed p (n+1) b := by
    have := z.clock
    simp only [elapsed,step,alt,ne,↓reduceIte];omega
  refine ⟨by have := z.clock;omega,ticking _ _ z.stock,?_,?_⟩
  · intro i hi
    rw [eq] at hi
    simpa only [step,Function.update_of_ne (Ne.symm ne)] using z.slots i hi
  · rw [eq,← z.fields]
    simp only [step];split <;> simp [Ne.symm ne]

private theorem own (r : Round) (z : Ready pick p h (n+1) b)
    (act : b.actor = p) (live : b.stock ≠ []) :
    let a := requestBy pick h ((turn n).val / 2)
    legal b a = true ∧ Ready pick p h n (step b r (turn n) a) := by
  intro a
  let t := elapsed p (n+1) b
  have hn := z.clock
  have eq : (turn n).val / 2 = t := by
    simp only [t,elapsed,turn,act,↓reduceIte]
    omega
  have next : elapsed p n (step b r (turn n) a) = t+1 := by
    simp only [t,elapsed,step,act,↓reduceIte]
    cases p <;> simp <;> omega
  have valid : legal b a = true := by
    unfold a requestBy
    rw [eq]
    split
    · rename_i lt
      let i : Fin 8 := ⟨t,lt⟩
      have old : b.hand p i = h i := z.slots _ le_rfl
      change legal b ⟨i,takeIt h (pick h) (schedule h (pick h) t) i,none⟩ = true
      have cols : b.cols p = schedule h (pick h) t := z.fields
      simp [legal,takeIt,act,cols,old,live]
      cases playable (schedule h (pick h) t (color (h i))) (h i) <;> simp
    · simp [legal,live]
  refine ⟨valid,by omega,ticking _ _ z.stock,?_,?_⟩
  · intro i hi
    rw [next] at hi
    have ne : i ≠ a.slot := by
      intro he
      have v := congrArg Fin.val he
      unfold a requestBy at v
      rw [eq] at v
      split at v <;> simp only at v <;> omega
    simp only [step,resolve_fixed _ _ valid,act,Function.update_self,Function.update_of_ne ne]
    exact z.slots i (Nat.le_of_succ_le hi)
  · rw [next,schedule]
    have cols : b.cols p = schedule h (pick h) t := z.fields
    simp only [step,resolve_fixed _ _ valid,act]
    unfold a requestBy
    rw [eq]
    split
    · rename_i lt
      have old : b.hand p ⟨t,lt⟩ = h ⟨t,lt⟩ := z.slots _ le_rfl
      simp only [old,put,cols]
      split <;> simp [cols]
    · exact cols

private theorem finished (z : Ready pick p h n b) (he : n = 0 ∨ b.stock = []) :
    b.cols p = schedule h (pick h) 8 := by
  rw [z.fields]
  apply schedule_stable
  have clock := z.stock
  unfold elapsed
  rcases he with hn|hs
  · omega
  · rw [hs,List.length_nil] at clock;omega

private theorem run (x y : Plan) (r : Round) (s : Bool → Starts)
    (hx : (if p then y else x) = byHand pick) (hs : s p r = some h)
    (z : Ready pick p h n b) : (play x y r s n b).cols p = schedule h (pick h) 8 := by
  induction n generalizing b with
  | zero => exact finished pick z (.inl rfl)
  | succ n ih =>
    by_cases live : b.stock = []
    · rw [play,if_pos (by simp [live])]
      exact finished pick z (.inr live)
    rw [play,if_neg (by simp [live])]
    dsimp only
    by_cases act : b.actor = p
    · rw [act,hx]
      simp only [byHand,hs]
      exact ih (own pick r z act live).2
    · exact ih (rival pick r _ z act)

theorem executeBy (p : Bool) (x y : Plan) (r : Round) (s : MatchState) (ω : Chance)
    (hx : (if p then y else x) = byHand pick) :
    let h := initialHand (ω r).1 p
    (roundEnd x y ω s r).cols p = schedule h (pick h) 8 := by
  let first := if s.margin = 0 then (ω r).2 else decide (s.margin < 0)
  let b := deal (ω r).1 first s.past
  let starts := fun i => Function.update (s.starts i) r (some (b.hand i))
  have init : Ready pick p (b.hand p) 400 b := by
    refine ⟨le_rfl,by simp [b,deal,Card],fun _ _ => rfl,?_⟩
    rw [show elapsed p 400 b = 0 by unfold elapsed;split <;> decide]
    rfl
  exact run pick x y r starts hx (Function.update_self _ _ _) init

end

abbrev request := requestBy book
abbrev baseline := byHand book

theorem execute (p : Bool) (x y : Plan) (r : Round) (s : MatchState) (ω : Chance)
    (hx : (if p then y else x) = baseline) :
    let h := initialHand (ω r).1 p
    (roundEnd x y ω s r).cols p = schedule h (book h) 8 := by
  exact executeBy book p x y r s ω hx

theorem every_round (p : Bool) (x y : Plan) (r : Round) (s : MatchState) (ω : Chance)
    (hx : (if p then y else x) = baseline) (j : Color) :
    0 ≤ score ((roundEnd x y ω s r).cols p j) := by
  rw [execute p x y r s ω hx]
  exact safe_book _ _

end LostCities.SafeStart
