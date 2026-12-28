import LostCities.RankBudget

/-! Upper bounds on a column under all future legal moves. Count the
ranks too small to place as well as those permanently committed by the
opponent, taking care not to count the same rank twice. -/
namespace LostCities.Recovery
open Budget Finish OpenChoice

structure Extension (l u : List Card) : Prop where
  higher : limit l ≤ limit u
  cards : ∃ a : List Card, u = a ++ l ∧ ∀ c ∈ a, rank c = 0 ∨ limit l < rank c

theorem Extension.refl (l : List Card) : Extension l l :=
  ⟨le_rfl,[],rfl,by simp⟩

theorem Extension.push {l : List Card} {c : Card} (h : playable l c = true) :
    Extension l (c::l) := by
  have ok : limit l = 0 ∨ limit l < rank c := by
    cases l with
    | nil => exact .inl rfl
    | cons a l => simpa [limit,playable] using h
  refine ⟨show limit l ≤ rank c by omega,[c],rfl,?_⟩
  intro a ha
  rw [List.mem_singleton.mp ha]; omega

theorem Extension.trans {l v u : List Card} (h : Extension l v) (g : Extension v u) :
    Extension l u := by
  obtain ⟨a,ha,oa⟩ := h.cards
  obtain ⟨b,hb,ob⟩ := g.cards
  refine ⟨h.higher.trans g.higher,b ++ a,by rw [hb,ha,List.append_assoc],?_⟩
  intro c hc
  rcases List.mem_append.mp hc with m|m
  · exact (ob _ m).imp_right (fun ht => h.higher.trans_lt ht)
  · exact oa _ m

theorem Extension.weight {l u : List Card} (h : Extension l u) (w : Card → ℕ) :
    worth w l ≤ worth w u := by
  obtain ⟨a,rfl,_⟩ := h.cards
  simp [worth]

theorem Extension.size {l u : List Card} (h : Extension l u) : l.length ≤ u.length := by
  obtain ⟨a,rfl,_⟩ := h.cards
  simp

theorem Extension.wagers {l u : List Card} (h : Extension l u) : bets l ≤ bets u := by
  obtain ⟨a,rfl,_⟩ := h.cards
  simp [bets]

theorem moved (b : Board) (p : Bool) (i : Color) (r : Round)
    (t : Ply) (a : Move) (live : b.stock ≠ []) :
    Extension (b.cols p i) ((step b r t a).cols p i) := by
  have ok := (Bool.and_eq_true_iff.mp (resolve_legal b a live)).1
  simp only [step]
  split
  · rename_i place
    by_cases hp : p = b.actor
    · subst p
      rw [Function.update_self]
      by_cases hi : i = color (b.hand b.actor (resolve b a).slot)
      · subst i
        rw [Function.update_self]
        apply Extension.push
        simpa [place] using ok
      · rw [Function.update_of_ne hi]; exact .refl _
    · rw [Function.update_of_ne hp]; exact .refl _
  · exact .refl _

variable (x y : Plan) (r : Round) (s : Bool → Starts) (n : ℕ) (b : Board)
  (p : Bool) (i : Color)

theorem extension :
    Extension (b.cols p i) ((play x y r s n b).cols p i) := by
  induction n generalizing b with
  | zero => exact .refl _
  | succ n ih =>
    rw [play]
    split
    · exact .refl _
    rename_i live
    exact (moved b p i _ _ _ (by simpa using live)).trans (ih _)

theorem length_cap :
    ((play x y r s n b).cols p i).length ≤
      (b.cols p i).length + plays x y r s p n b := by
  let d := play x y r s n b
  let gap (j : Color) := (d.cols p j).length - (b.cols p j).length
  have he : (∑ j, gap j) + depth b p = depth d p := by
    rw [depth,depth,← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun j _ => Nat.sub_add_cancel (extension x y r s n b p j).size
  have h₁ : gap i ≤ ∑ j, gap j := Finset.single_le_sum
    (f := gap) (fun _ _ => Nat.zero_le _) (Finset.mem_univ i)
  have h₂ : depth d p ≤ _ := growth x y r s p n b
  change (d.cols p i).length ≤ _
  unfold gap at *
  omega

/-- c is the price of a future placement. c=0 ignores the clock. -/
def excess (top c v : ℕ) : ℕ := if top < v then v - c else 0

def ceilingAt (own opp : List Card) (t c : ℕ) : ℕ :=
  let f := excess (limit own) c
  amount own + t*c + (supply f - worth (f ∘ rank) opp)

def ceiling (own opp : List Card) : ℕ := ceilingAt own opp 0 0

private theorem price_bound {l u : List Card} (e : Extension l u) (t c : ℕ)
    (time : u.length ≤ l.length + t) :
    amount u ≤ amount l + t*c + worth (excess (limit l) c ∘ rank) u := by
  let w := excess (limit l) c ∘ rank
  have price (a : List Card) (ok : ∀ k ∈ a, rank k = 0 ∨ limit l < rank k) :
      amount a ≤ a.length*c + worth w a := by
    induction a with
    | nil => exact Nat.zero_le _
    | cons k a ih =>
      have hk := ok k (by simp)
      have hp : rank k ≤ c + w k := by simp only [w,Function.comp_apply,excess]; split <;> omega
      have hl := ih (fun j h => ok j (by simp [h]))
      simp only [worth,amount,List.map_cons,List.sum_cons,List.length_cons,Nat.add_mul,one_mul] at hl ⊢
      omega
  obtain ⟨a,rfl,ok⟩ := e.cards
  have ht : a.length ≤ t := by rw [List.length_append] at time; omega
  have ha := price a ok
  have hc := Nat.mul_le_mul_right c ht
  change amount _ ≤ _ + worth w _
  simp only [amount,worth,List.map_append,List.sum_append] at ha ⊢
  omega

/-- Each unit price gives a valid optimistic bound. Taking the minimum
over prices 0..10 permits at most the t largest available numbers. -/
theorem rank_cap_cards (sound : Sound b) (t c : ℕ)
    (time : ((play x y r s n b).cols p i).length ≤ (b.cols p i).length + t) :
    let d := play x y r s n b
    amount (d.cols p i) ≤ ceilingAt (b.cols p i) (b.cols (!p) i) t c := by
  let d := play x y r s n b
  let f := excess (limit (b.cols p i)) c
  let w := f ∘ rank
  have spent : worth w (b.cols (!p) i) ≤ worth w (d.cols (!p) i) :=
    (extension x y r s n b (!p) i).weight w
  have all : worth w (d.cols p i) + worth w (d.cols (!p) i) ≤ supply f :=
    shared (sound.continue_play x y r s n) p i f
  have cost : amount (d.cols p i) ≤ amount (b.cols p i) + t*c + worth w (d.cols p i) :=
    price_bound (extension x y r s n b p i) t c time
  change amount (d.cols p i) ≤
    amount (b.cols p i) + t*c + (supply f - worth w (b.cols (!p) i))
  omega

theorem rank_cap (sound : Sound b) (t c : ℕ) (time : plays x y r s p n b ≤ t) :
    let d := play x y r s n b
    amount (d.cols p i) ≤ ceilingAt (b.cols p i) (b.cols (!p) i) t c :=
  rank_cap_cards x y r s n b p i sound t c
    ((length_cap x y r s n b p i).trans (Nat.add_le_add_left time _))

theorem unlimited (sound : Sound b) :
    amount ((play x y r s n b).cols p i) ≤ ceiling (b.cols p i) (b.cols (!p) i) := by
  simpa only [ceiling,ceilingAt,mul_zero] using
    rank_cap x y r s n b p i sound _ 0 le_rfl

/-- Only visible columns enter the bound. -/
theorem public_test (n : ℕ) (h : Consistent b (LastTurn.turn n).val) (t c : ℕ) :
    let a := proxy (LastTurn.view b s n)
    ceilingAt (a.cols p i) (a.cols (!p) i) t c =
      ceilingAt (b.cols p i) (b.cols (!p) i) t c := by
  have cols := (same b s n h).2.2.1
  dsimp only
  rw [cols]

/-- This upper bound is already negative. Any added wagers only increase
the loss. The expedition must be open by the end of the round. -/
theorem loss_bound (sound : Sound b) (u : ℕ) (low : u < 20)
    (cap : amount ((play x y r s n b).cols p i) ≤ u)
    (ne : (play x y r s n b).cols p i ≠ []) :
    score ((play x y r s n b).cols p i) ≤ ((u : ℤ)-20) * (1 + (bets (b.cols p i) : ℤ)) := by
  have he := (extension x y r s n b p i).wagers
  rw [negative_identity (sound.continue_play x y r s n) p i ne (cap.trans_lt low)]
  exact (mul_le_mul_of_nonneg_right (show (amount ((play x y r s n b).cols p i) : ℤ) - 20 ≤
    (u : ℤ) - 20 by omega) (by omega)).trans
      (mul_le_mul_of_nonpos_left (by omega) (by omega))

theorem cannot_recover (sound : Sound b)
    (blocked : ceiling (b.cols p i) (b.cols (!p) i) < 20)
    (ne : (play x y r s n b).cols p i ≠ []) :
    score ((play x y r s n b).cols p i) < 0 := by
  have bad := (unlimited x y r s n b p i sound).trans_lt blocked
  exact lt_of_not_ge fun ok =>
    bad.not_ge ((break_even_iff (sound.continue_play x y r s n) p i ne).mp ok)

/-- A color with at least 35 numbered points committed by the opponent
cannot break even, even if the round is extended to the full ply cap. -/
theorem denied (sound : Sound b) (spent : 35 ≤ amount (b.cols (!p) i))
    (ne : (play x y r s n b).cols p i ≠ []) :
    score ((play x y r s n b).cols p i) < 0 := by
  have bigger : amount (b.cols (!p) i) ≤ amount ((play x y r s n b).cols (!p) i) :=
    (extension x y r s n b (!p) i).weight rank
  have both := joint_ranks (sound.continue_play x y r s n) p i
  have eq := break_even_iff (sound.continue_play x y r s n) p i ne
  omega

theorem ceiling_empty (opp : List Card) : ceiling [] opp = 54 - amount opp := by
  have eq : excess 0 0 ∘ rank = rank := by
    funext c; simp only [Function.comp_apply,excess]; split <;> omega
  unfold ceiling ceilingAt
  simp only [limit,eq,show amount [] = 0 from rfl,mul_zero,zero_add]
  rfl

/-- The generic certificate can be applied after a proposed play, before
choosing a draw source. It also detects an irreversible jump on an old color. -/
theorem placement_loss (sound : Sound b) (live : b.stock ≠ []) (t : Ply)
    (a : Move) (legalMove : legal b a = true) (placed : a.place = true) :
    let c := b.hand b.actor a.slot
    let k := color c
    let mine := c :: b.cols b.actor k
    let upper := ceiling mine (b.cols (!b.actor) k)
    upper < 20 →
      score ((play x y r s n (step b r t a)).cols b.actor k) ≤
        ((upper : ℤ)-20) * (1 + (bets mine : ℤ)) := by
  let c := b.hand b.actor a.slot
  let k := color c
  let d := step b r t a
  have mine : d.cols b.actor k = c :: b.cols b.actor k := by
    simp only [d,step,resolve_fixed b a legalMove,placed,↓reduceIte,Function.update_self]
    simp only [k,c,Function.update_self]
  have theirs : d.cols (!b.actor) k = b.cols (!b.actor) k := by
    simp only [d,step]
    split <;> cases b.actor <;> simp
  have hd := sound.moved r t a live
  have cap := unlimited x y r s n d b.actor k hd
  rw [mine,theirs] at cap
  have nonempty : (play x y r s n d).cols b.actor k ≠ [] := by
    have more := (extension x y r s n d b.actor k).size
    rw [mine,List.length_cons] at more
    exact List.length_pos_iff.mp (by omega)
  dsimp only
  intro low
  have cert := loss_bound x y r s n d b.actor k hd _ low cap nonempty
  rw [mine] at cert
  exact cert

def dead (b : Board) (p : Bool) :=
  ∑ i, if ceiling (b.cols p i) (b.cols (!p) i) < 20 then 1 else 0

def losses (d : Board) (p : Bool) := ∑ i, red (d.cols p i)

/-- Counting both open and unopened colors whose upper bound is below 20
limits the number of non-losing expeditions, independently of the opponent. -/
theorem count_limit (sound : Sound b) :
    let d := play x y r s n b
    Counts.opened d p + dead b p ≤ 5 + losses d p := by
  dsimp only
  unfold Counts.opened dead losses
  conv_rhs =>
    lhs
    rw [← show (∑ _ : Color, (1 : ℕ)) = 5 by simp [Color]]
  rw [← Finset.sum_add_distrib,← Finset.sum_add_distrib]
  apply Finset.sum_le_sum
  intro k _
  have loss := cannot_recover x y r s n b p k sound
  unfold red
  by_cases ne : (play x y r s n b).cols p k = []
  · rw [if_pos ne]; split_ifs <;> omega
  by_cases hl : ceiling (b.cols p k) (b.cols (!p) k) < 20
  · rw [if_neg ne,if_pos hl,if_pos (loss hl ne)]
  · rw [if_neg ne,if_neg hl]; omega

end LostCities.Recovery
