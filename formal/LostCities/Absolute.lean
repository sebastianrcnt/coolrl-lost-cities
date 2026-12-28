import LostCities.Signal
import LostCities.PublicLoss
import LostCities.Visit

/-! Strict pointwise improvement at an information set. The alternative
action AND its continuation precede every hidden-world quantifier. -/
noncomputable section
namespace LostCities.Absolute
open LastTurn Counts Finish Finish.Signal Budget

def before (x y : Plan) (ω : Chance) (r : Round) : MatchState :=
  if r = 0 then initialMatch else if r = 1 then nextRound x y ω initialMatch 0 else pre x y ω

def start (x y : Plan) (ω : Chance) (r : Round) : Board :=
  let s := before x y ω r
  deal (ω r).1 (if s.margin = 0 then (ω r).2 else decide (s.margin < 0)) s.past

def originals (x y : Plan) (ω : Chance) (r : Round) : Bool → Starts :=
  fun p => Function.update ((before x y ω r).starts p) r (some ((start x y ω r).hand p))

def see (r : Round) (s : Bool → Starts) (n : ℕ) (b : Board) : Info :=
  ⟨b.actor,r,turn n,b.hand b.actor,s b.actor,b.past b.actor⟩

inductive Prefix (x y : Plan) (ω : Chance) (r : Round) : ℕ → Board → Prop
  | first : Prefix x y ω r 400 (start x y ω r)
  | more {n b} (h : Prefix x y ω r (n+1) b) (live : b.stock ≠ []) :
      Prefix x y ω r n (step b r (turn n)
        ((if b.actor then y else x) (see r (originals x y ω r) n b)))

/-- A physically reachable live decision, including private histories,
the complete shuffle and the plans used to reach it. -/
structure World (i : Info) where
  left : Plan
  right : Plan
  chance : Chance
  b : Board
  n : ℕ
  path : Prefix left right chance i.round (n+1) b
  live : b.stock ≠ []
  obs : see i.round (originals left right chance i.round) n b = i

variable {i : Info}

def World.s (w : World i) := originals w.left w.right w.chance i.round
def World.c (w : World i) := signed w.b.actor (before w.left w.right w.chance i.round).margin

/-- All remaining rounds use the same deal and coin streams in both branches. -/
def value (w : World i) (a : Move) (x y : Plan) : ℤ :=
  if i.round = 2 then Finish.Signal.payoff w.b w.s w.c w.n a x y else
  let l := if w.b.actor then y else x
  let r := if w.b.actor then x else y
  let d := play l r i.round w.s w.n (step w.b i.round (turn w.n) a)
  let m := (before w.left w.right w.chance i.round).margin + points d false - points d true
  let later : List Round := if i.round = 0 then [1,2] else [2]
  signed w.b.actor (later.foldl (nextRound l r w.chance) ⟨m,w.s,d.past⟩).margin

/-- Nonvacuous, legal and strict. A fixed alternative plan must win even
against the most fortunate continuation of the proposed action. -/
def Bad (i : Info) (a : Move) (δ : ℤ := 1) : Prop :=
  Nonempty (World i) ∧ 0 < δ ∧ ∃ (z : Move) (u : Plan), u i = z ∧ ∀ w : World i,
    legal w.b a = true ∧ legal w.b z = true ∧
    ∀ x y : Plan, value w a x y + δ ≤ value w z u y

theorem distinct {a : Move} {δ : ℤ} (h : Bad i a δ) :
    ∃ z : Move, z ≠ a ∧ ∃ u : Plan, ∀ w : World i, ∀ x y : Plan,
      value w a x y + δ ≤ value w z u y := by
  obtain ⟨⟨w⟩,pos,z,u,_,H⟩ := h
  refine ⟨z,?_,u,fun v => (H v).2.2⟩
  rintro rfl
  have := (H w).2.2 u u
  omega

theorem inv {x y : Plan} {ω : Chance} {n : ℕ} {b : Board}
    (h : Prefix x y ω 2 n b) : n ≤ 400 ∧ Consistent b (400-n) := by
  induction h with
  | first => exact ⟨le_rfl,initial _ _ _⟩
  | @more n b _ _ ih =>
    have ht : (turn n).val = 399 - n := Nat.mod_eq_of_lt (by omega)
    rw [show 400-n = (turn n).val + 1 by omega]
    refine ⟨by omega,next _ _ _ ?_⟩
    rw [show (turn n).val = 400-(n+1) by omega]
    exact ih.2

structure Public (i : Info) (w : World i) : Prop where
  clock : w.n = 399-i.ply.val
  stock : (proxy i).stock.length = w.b.stock.length
  piles : (proxy i).pile = w.b.pile
  cols : (proxy i).cols = w.b.cols
  actor : (proxy i).actor = w.b.actor
  ok : ∀ m, legal (proxy i) m = legal w.b m
  score : ∀ m, now (proxy i) 0 m = now w.b 0 m

theorem known (hr : i.round = 2) (w : World i) : Public i w := by
  have path := w.path
  rw [hr] at path
  obtain ⟨hn,hc⟩ := inv path
  have ht : (turn w.n).val = 400-(w.n+1) := by
    change (399 - w.n) % 400 = _
    rw [Nat.mod_eq_of_lt (by omega)]
    omega
  rw [← ht] at hc
  have obs : view w.b w.s w.n = i := by
    change see 2 w.s w.n w.b = i
    exact (congrArg (fun r => see r w.s w.n w.b) hr.symm).trans w.obs
  obtain ⟨ha,_,hcol,hp,hs⟩ := same w.b w.s w.n hc
  have he := legal_public w.b w.s w.n hc
  have hg := now_public w.b w.s w.n hc
  have ht' : i.ply.val = (turn w.n).val := congrArg (fun u : Info => u.ply.val) obs.symm
  rw [obs] at ha hcol hp hs he hg
  exact ⟨by omega,hs,hp,hcol,ha,he,hg⟩

def ends (i : Info) (m : Move) : Prop :=
  i.ply.val = 399 ∨ (proxy i).stock.length = 1 ∧ m.source = none

theorem closed (hr : i.round = 2) (w : World i) {m : Move}
    (ok : legal (proxy i) m = true) (h : ends i m) (x y : Plan) :
    value w m x y = w.c + now (proxy i) 0 m := by
  have k := known hr w
  have hl := (k.ok m).symm.trans ok
  have he : EndsHere w.b w.n m := by
    rw [EndsHere,resolve_fixed _ _ hl,← k.stock,k.clock]
    rcases h with h|h
    · left; omega
    · exact .inr h
  rw [value,if_pos hr,k.score]
  unfold Finish.Signal.payoff finalValue
  have e := ends_play w.b m w.s (if w.b.actor then y else x)
    (if w.b.actor then x else y) w.n he
  unfold turn at e
  dsimp only
  rw [e]
  exact add_sub_assoc _ _ _

theorem terminal (hr : i.round = 2) (live : Nonempty (World i))
    {a z : Move} {δ : ℤ} (pos : 0 < δ)
    (ha : legal (proxy i) a = true) (hz : legal (proxy i) z = true)
    (ea : ends i a) (ez : ends i z)
    (gap : gain (proxy i) a + δ ≤ gain (proxy i) z) : Bad i a δ := by
  refine ⟨live,pos,z,(fun _ => z),rfl,fun w => ⟨((known hr w).ok a).symm.trans ha,
    ((known hr w).ok z).symm.trans hz,fun x y => ?_⟩⟩
  rw [closed hr w ha ea,closed hr w hz ez]
  unfold gain at gap
  omega

theorem stock_live (hr : i.round = 2) (live : Nonempty (World i)) : (proxy i).stock ≠ [] := by
  obtain ⟨w⟩ := live
  rw [← List.length_pos_iff,(known hr w).stock]
  exact List.length_pos_iff.mpr w.live

/-- Exact test for every move ending the match, against all alternatives
including plans that first take a discard and extend the game. -/
theorem terminal_iff (hr : i.round = 2) (live : Nonempty (World i))
    {a : Move} {δ : ℤ} (pos : 0 < δ) (ha : legal (proxy i) a = true) (ea : ends i a) :
    Bad i a δ ↔ ∃ z, legal (proxy i) z = true ∧ z.source = none ∧
      gain (proxy i) a + δ ≤ gain (proxy i) z := by
  constructor
  · rintro ⟨⟨w⟩,_,z,u,_,H⟩
    have k := known hr w
    have hz := (k.ok z).trans (H w).2.1
    obtain ⟨ok,eq⟩ := cash_any _ (stock_live hr live) z hz
    have h := (H w).2.2 stop stop
    rw [closed hr w ha ea] at h
    have e : value w z u stop = w.c + now (proxy i) 0 z := by
      rcases ea with ht | ⟨hs,_⟩
      · exact closed hr w hz (.inl ht) _ _
      rw [k.stock] at hs
      rw [value,if_pos hr,k.score]
      unfold Finish.Signal.payoff
      have pair : (if w.b.actor then stop else u,if w.b.actor then u else stop) =
          reply w.b u u := by unfold reply; cases w.b.actor <;> rfl
      rw [show (if w.b.actor then stop else u) = _ from congrArg Prod.fst pair,
          show (if w.b.actor then u else stop) = _ from congrArg Prod.snd pair]
      exact answer w.b hs z u u w.s w.c w.n
    refine ⟨cash z,ok,rfl,?_⟩
    unfold gain
    rw [eq]
    omega
  · rintro ⟨z,hz,src,g⟩
    exact terminal hr live pos ha hz (by exact ea)
      (ea.imp_right fun s => ⟨s.1,src⟩) g

theorem opening (hr : i.round = 2) (live : Nonempty (World i))
    {a : Move} (ha : legal (proxy i) a = true) (ea : ends i a) (place : a.place = true)
    (fresh : (proxy i).cols i.seat (color (i.hand a.slot)) = []) :
    Bad i a (-score [i.hand a.slot]) := by
  have neg : ∀ c : Card, score [c] < 0 := by decide
  apply terminal hr live (neg_pos.mpr (neg _)) ha
    (z := discard a) (by simp [legal,Counts.discard,stock_live hr live]) ea
    (ea.imp_right fun s => ⟨s.1,rfl⟩)
  rw [gain_play ha place,discard_zero]
  change score (i.hand a.slot :: (proxy i).cols i.seat (color (i.hand a.slot))) -
    score ((proxy i).cols i.seat (color (i.hand a.slot))) + _ ≤ _
  rw [fresh,show score [] = 0 from rfl]
  omega

end LostCities.Absolute
