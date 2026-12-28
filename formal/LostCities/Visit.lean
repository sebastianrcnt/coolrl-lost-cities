import LostCities.Support

/-! When the *equilibrium path itself* ends, no higher-scoring terminal
placement is available. This does not assert optimal play at off-path nodes. -/
noncomputable section
namespace LostCities.Finish
open LastTurn Counts

def pre (x y : Plan) (ω : Chance) :=
  nextRound x y ω (nextRound x y ω initialMatch 0) 1

def beginFinal (ω : Chance) (s : MatchState) : Board :=
  deal (ω 2).1 (if s.margin = 0 then (ω 2).2 else decide (s.margin < 0)) s.past

def hands (ω : Chance) (s : MatchState) : Bool → Starts :=
  fun q => Function.update (s.starts q) 2 (some ((beginFinal ω s).hand q))

def setup (x y : Plan) (ω : Chance) := hands ω (pre x y ω)

inductive Visit (x y : Plan) (ω : Chance) : ℕ → Board → Prop
  | first : Visit x y ω 400 (beginFinal ω (pre x y ω))
  | more {n : ℕ} {b : Board} (h : Visit x y ω (n+1) b)
      (live : b.stock ≠ []) (cont : ¬ EndsHere b n (chosen x y (setup x y ω) n b)) :
      Visit x y ω n (go x y (setup x y ω) n b)

variable {i j : Plan} {ω : Chance} {n : ℕ} {b : Board}

theorem visit_inv (h : Visit i j ω n b) : n ≤ 400 ∧ Consistent b (400 - n) := by
  induction h with
  | first => exact ⟨le_rfl, initial _ _ _⟩
  | @more n b _ _ _ ih =>
    have ht : (turn n).val = 399 - n := Nat.mod_eq_of_lt (by omega)
    refine ⟨by omega,?_⟩
    rw [show 400-n = (turn n).val + 1 by omega]
    apply next
    rw [show (turn n).val = 400-(n+1) by omega]
    exact ih.2

theorem run_at (h : Visit i j ω n b) (p : Bool) :
    let s := pre i j ω
    let a := setup i j ω
    let u := play i j 2 a n b
    let v := play (row p i) (col p j) 2 a n b
    margin i j ω = s.margin + points u false - points u true ∧
    margin (row p i) (col p j) ω = s.margin + points v false - points v true := by
  induction h with
  | first =>
    simp only [margin,List.foldl_cons,List.foldl_nil,previous i j p ω _ 0 (by decide),
      previous i j p ω _ 1 (by decide)]
    exact ⟨rfl,rfl⟩
  | @more n b h hs he ih =>
    obtain ⟨hn,hc⟩ := visit_inv h
    have ht : (turn n).val = 399 - n := Nat.mod_eq_of_lt (by omega)
    rw [show 400-(n+1) = (turn n).val by omega] at hc
    have hg : go (row p i) (col p j) (setup i j ω) n b = go i j (setup i j ω) n b := by
      unfold go
      rw [move_eq _ _ _ _ _ _ hn hc, if_neg (fun hh => he hh.2)]
    dsimp only at ih
    rw [unfold_play,unfold_play _ _ _ n b,if_neg (by simp [hs]),if_neg (by simp [hs]),hg] at ih
    exact ih

theorem terminal_difference (h : Visit i j ω (n+1) b) (hs : b.stock ≠ [])
    (he : EndsHere b n (chosen i j (setup i j ω) n b)) :
    let p := b.actor
    signed p (margin (row p i) (col p j) ω) - signed p (margin i j ω) =
      now b 0 (select (view b (setup i j ω) n)) - now b 0 (chosen i j (setup i j ω) n b) := by
  let s := setup i j ω
  obtain ⟨hn,hc⟩ := visit_inv h
  have ht : (turn n).val = 399 - n := Nat.mod_eq_of_lt (by omega)
  rw [show 400-(n+1) = (turn n).val by omega] at hc
  obtain ⟨hl,hd,_⟩ := optimal b s n hc hs
  have he' : EndsHere b n (select (view b s n)) :=
    he.imp_right fun hh => ⟨hh.1,by rw [resolve_fixed _ _ hl,hd]⟩
  have orig : lead b.actor (play i j 2 s (n+1) b) = now b 0 (chosen i j s n b) := by
    rw [unfold_play,if_neg (by simp [hs])]
    exact end_value _ _ _ _ _ _ he
  have fixed : lead b.actor (play (row b.actor i) (col b.actor j) 2 s (n+1) b) =
      now b 0 (select (view b s n)) := by
    rw [unfold_play,if_neg (by simp [hs])]
    unfold go
    rw [move_eq _ _ _ _ _ _ hn hc,if_pos ⟨rfl,he⟩]
    exact end_value _ _ _ _ _ _ he'
  have lin (p : Bool) (a d : Board) (k : ℤ) :
      signed p (k + points d false - points d true) - signed p (k + points a false - points a true) =
      lead p d - lead p a := by
    cases p <;> simp [signed,lead] <;> omega
  obtain ⟨l,r⟩ := run_at h b.actor
  dsimp only
  rw [l,r,lin,← orig,← fixed]

theorem best_on_support {x y : Strategy} (hnash : IsNash x y)
    (hi : 0 < x.val i) (hj : 0 < y.val j) (h : Visit i j ω (n+1) b) (hs : b.stock ≠ [])
    (he : EndsHere b n (chosen i j (setup i j ω) n b)) (m : Move) :
    now b 0 m ≤ now b 0 (chosen i j (setup i j ω) n b) := by
  have eq := terminal_difference h hs he
  dsimp only at eq
  rw [support_equal hnash hi hj ω b.actor,sub_self] at eq
  have sameScore := sub_eq_zero.mp eq.symm
  obtain ⟨hn,hc⟩ := visit_inv h
  have ht : (turn n).val = 399 - n := Nat.mod_eq_of_lt (by omega)
  rw [show 400-(n+1) = (turn n).val by omega] at hc
  exact ((optimal b (setup i j ω) n hc hs).2.2 m).trans sameScore.le

theorem no_final_open {x y : Strategy} (hnash : IsNash x y)
    (hi : 0 < x.val i) (hj : 0 < y.val j) (h : Visit i j ω (n+1) b) (hs : b.stock ≠ [])
    (he : EndsHere b n (chosen i j (setup i j ω) n b)) :
    opened (go i j (setup i j ω) n b) b.actor = opened b b.actor := by
  let a := chosen i j (setup i j ω) n b
  have hb := best_on_support hnash hi hj h hs he
  have hv : ∀ m, legal b m = true →
      finalValue i j (setup i j ω) 0 0 b m ≤ finalValue i j (setup i j ω) 0 0 b a := by
    intro m _
    simpa only [finalValue,play,zero_add,now] using hb m
  exact optimal_last_ply_count i j (setup i j ω) 0 b hs a hv

end LostCities.Finish
