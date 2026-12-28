import Mathlib.Data.Fintype.Perm
import Mathlib.Data.Fintype.Prod
import Mathlib.Data.Fintype.Sigma
import Mathlib.Data.Fintype.Option
import Mathlib.Data.Fintype.Pi
import Mathlib.Tactic.DeriveFintype
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic

/-! Three rounds with perfect recall and a 400-ply limit per round.
The two players are false (maximizer) and true (minimizer). -/
namespace LostCities
abbrev Card := Fin 60
abbrev Color := Fin 5
abbrev Hand := Fin 8 → Card
abbrev Round := Fin 3
abbrev Ply := Fin 400
abbrev Deal := Equiv.Perm Card
abbrev Chance := Round → Deal × Bool

def color (c : Card) : Color := ⟨c.val / 12, by omega⟩

/-- Slots 0,1,2 are wagers. Slots 3 through 11 are numbers 2 through 10. -/
def rank (c : Card) : Nat := if c.val % 12 < 3 then 0 else c.val % 12 - 1

/-- Latest card first. -/
def score (col : List Card) : ℤ :=
  if col.isEmpty then 0 else
    let total : ℤ := ((col.map rank).sum : Nat)
    let wagers : ℤ := (col.filter (fun c => rank c == 0)).length
    (total - 20) * (1 + wagers) + (if col.length ≥ 8 then 20 else 0)

structure Move where
  slot : Fin 8
  place : Bool
  source : Option Color -- none means stock
  deriving Fintype, Inhabited

structure Event where
  actor : Bool
  card : Card
  place : Bool
  source : Option Color
  seenDraw : Option Card
  deriving Fintype

abbrev History := Round → Ply → Option Event
abbrev Starts := Round → Option Hand

set_option synthInstance.maxSize 2000 in
/-- Current private hand, all own original hands, and the visible transcript.
No opponent's private draw or future deal is passed to the policy. -/
structure Info where
  seat : Bool
  round : Round
  ply : Ply
  hand : Hand
  starts : Starts
  past : History
  deriving Fintype

abbrev Plan := Info → Move

structure Board where
  hand : Bool → Hand
  stock : List Card
  pile : Color → List Card
  cols : Bool → Color → List Card
  actor : Bool
  past : Bool → History

-- Canonical order prevents the initial hand from revealing shuffle positions.
def initialHand (d : Deal) (p : Bool) : Hand :=
  let raw := List.ofFn (fun i : Fin 8 =>
    d ⟨i.val + (if p then 8 else 0), by split <;> omega⟩)
  fun i => raw.mergeSort[i.val]'(by simp [raw])

def deal (d : Deal) (first : Bool) (past : Bool → History) : Board where
  hand := initialHand d
  stock := (List.ofFn d).drop 16
  pile := fun _ => []
  cols := fun _ _ => []
  actor := first
  past := past

def playable (col : List Card) (c : Card) : Bool :=
  match col with
  | [] => true
  | top :: _ => rank top == 0 || decide (rank top < rank c)

def legal (b : Board) (m : Move) : Bool :=
  let c := b.hand b.actor m.slot
  (!m.place || playable (b.cols b.actor (color c)) c) &&
    match m.source with
    | none => !b.stock.isEmpty
    | some k => !(b.pile k).isEmpty && (m.place || k != color c)

/-- Totalize plans. An invalid code aliases discarding the same card and
drawing stock. This is only used at nodes with stock remaining. -/
def resolve (b : Board) (m : Move) : Move :=
  if legal b m then m else ⟨m.slot, false, none⟩

theorem resolve_legal (b : Board) (m : Move) (h : b.stock ≠ []) :
    legal b (resolve b m) = true := by
  unfold resolve
  split
  · assumption
  · simp [legal,h]

theorem resolve_fixed (b : Board) (m : Move) (h : legal b m = true) :
    resolve b m = m := by simp [resolve,h]

def drawFrom (b : Board) (m : Move) : List Card :=
  match m.source with
  | none => b.stock
  | some k => b.pile k

theorem draw_available (b : Board) (m : Move) (h : legal b m = true) :
    drawFrom b m ≠ [] := by
  intro empty
  cases hs : m.source <;> simp [drawFrom, hs] at empty <;> simp [legal, hs, empty] at h

def visible (p actor : Bool) (c : Card) (m : Move) (draw : Card) : Event :=
  ⟨actor,c,m.place,m.source,if p == actor || m.source.isSome then some draw else none⟩

theorem private_draw (p : Bool) (c x y : Card) (s : Fin 8) (a : Bool) :
    visible (!p) p c ⟨s,a,none⟩ x = visible (!p) p c ⟨s,a,none⟩ y := by
  cases p <;> rfl

def step (b : Board) (r : Round) (t : Ply) (request : Move) : Board :=
  let m := resolve b request
  let p := b.actor
  let c := b.hand p m.slot
  let k := color c
  let cols := if m.place then
      Function.update b.cols p (Function.update (b.cols p) k (c :: b.cols p k))
    else b.cols
  let piles := if m.place then b.pile else Function.update b.pile k (c :: b.pile k)
  -- A legal discard cannot draw its own pile, so the source is unchanged.
  let src := drawFrom b m
  -- Nonempty by draw_available and resolve_legal at reachable decisions.
  let draw := src.headD 0
  let rest := match m.source with
    | none => piles
    | some j => Function.update piles j src.tail
  { hand := Function.update b.hand p (Function.update (b.hand p) m.slot draw)
    stock := if m.source.isSome then b.stock else src.tail
    pile := rest
    cols := cols
    actor := !p
    past := fun q => Function.update (b.past q) r
      (Function.update (b.past q r) t (some (visible q p c m draw))) }

/-- Each recursive call consumes one ply even when players recycle discards. -/
def play (x y : Plan) (r : Round) (starts : Bool → Starts) : Nat → Board → Board
  | 0, b => b
  | n+1, b =>
    if b.stock.isEmpty then b else
      let t : Ply := ⟨(399 - n) % 400, Nat.mod_lt _ (by decide)⟩
      let p := b.actor
      let m := (if p then y else x) ⟨p,r,t,b.hand p,starts p,b.past p⟩
      play x y r starts n (step b r t m)

def points (b : Board) (p : Bool) : ℤ := ∑ k : Color, score (b.cols p k)

structure MatchState where
  margin : ℤ
  starts : Bool → Starts
  past : Bool → History

def nextRound (x y : Plan) (ω : Chance) (s : MatchState) (r : Round) : MatchState :=
  let first := if s.margin = 0 then (ω r).2 else decide (s.margin < 0)
  let b := deal (ω r).1 first s.past
  let starts := fun p => Function.update (s.starts p) r (some (b.hand p))
  let last := play x y r starts 400 b
  ⟨s.margin + points last false - points last true, starts, last.past⟩

def margin (x y : Plan) (ω : Chance) : ℤ :=
  let init : MatchState := ⟨0,fun _ _ => none,fun _ _ _ => none⟩
  ([0,1,2].foldl (nextRound x y ω) init).margin

end LostCities
