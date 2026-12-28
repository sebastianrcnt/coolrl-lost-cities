import LostCities.LastTurn
import LostCities.Security

/-! Recover the public part of a board from a seat's observation history.
No test of card identities in the stock or opponent's private hand is used. -/
namespace LostCities.Finish
open LastTurn

structure Table where
  left : ℕ
  piles : Color → List Card
  cols : Bool → Color → List Card

def table (b : Board) : Table := ⟨b.stock.length,b.pile,b.cols⟩
def fresh : Table := ⟨44,fun _ => [],fun _ _ => []⟩

def advance (w : Table) (e : Event) : Table :=
  let c := color e.card
  let p := if e.place then w.piles else Function.update w.piles c (e.card :: w.piles c)
  let cols := if e.place then
      Function.update w.cols e.actor
        (Function.update (w.cols e.actor) c (e.card :: w.cols e.actor c))
    else w.cols
  match e.source with
  | none => ⟨w.left - 1,p,cols⟩
  | some j => ⟨w.left,Function.update p j (w.piles j).tail,cols⟩

def replay (h : History) : ℕ → Table
  | 0 => fresh
  | n+1 =>
    let w := replay h n
    match h 2 ⟨n%400, Nat.mod_lt _ (by decide)⟩ with
    | none => w
    | some e => advance w e

def Consistent (b : Board) (n : ℕ) : Prop :=
  ∀ p, replay (b.past p) n = table b

theorem initial (d : Deal) (p : Bool) (past : Bool → History) :
    Consistent (deal d p past) 0 := by
  intro q
  simp only [replay,fresh,table,deal,List.length_drop,List.length_ofFn]

theorem before_write (h : History) (u : Ply) (e : Event) (n : ℕ) (hu : n ≤ u.val) :
    replay (Function.update h 2 (Function.update (h 2) u (some e))) n = replay h n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    have ne : (⟨n%400,Nat.mod_lt _ (by decide)⟩ : Ply) ≠ u := by
      intro eq
      have : n % 400 = u.val := congrArg Fin.val eq
      omega
    rw [replay,replay,ih (by omega)]
    simp only [Function.update_self,Function.update_of_ne ne]

theorem after_write (h : History) (u : Ply) (e : Event) :
    replay (Function.update h 2 (Function.update (h 2) u (some e))) (u.val+1) =
    advance (replay h u.val) e := by
  have eq : (⟨u.val%400,Nat.mod_lt _ (by decide)⟩ : Ply) = u :=
    Fin.ext (Nat.mod_eq_of_lt u.isLt)
  rw [replay,before_write _ _ _ _ le_rfl]
  simp only [eq,Function.update_self]

theorem next (b : Board) (u : Ply) (m : Move) (h : Consistent b u.val) :
    Consistent (step b 2 u m) (u.val+1) := by
  intro p
  unfold Consistent at h
  simp only [step,after_write,h,table,advance,visible]
  cases eq : (resolve b m).source <;> simp [drawFrom,eq]

/-- A synthetic representative matching the public piles and columns.
The placeholder opponent hand and stock IDs never enter the decision. -/
def proxy (i : Info) : Board :=
  let w := replay i.past i.ply.val
  ⟨fun _ => i.hand,List.replicate w.left 0,w.piles,w.cols,i.seat,fun _ => i.past⟩

theorem same (b : Board) (s : Bool → Starts) (n : ℕ)
    (h : Consistent b (turn n).val) :
    let a := proxy (view b s n)
    a.actor = b.actor ∧ a.hand a.actor = b.hand b.actor ∧ a.cols = b.cols ∧
    a.pile = b.pile ∧ a.stock.length = b.stock.length := by
  unfold Consistent at h
  simp [proxy,view,h,table]

theorem legal_public (b : Board) (s : Bool → Starts) (n : ℕ)
    (h : Consistent b (turn n).val) (m : Move) :
    legal (proxy (view b s n)) m = legal b m := by
  obtain ⟨a,bh,c,d,e⟩ := same b s n h
  have he : (proxy (view b s n)).stock.isEmpty = b.stock.isEmpty := by
    apply Bool.eq_iff_iff.mpr
    rw [List.isEmpty_iff_length_eq_zero,List.isEmpty_iff_length_eq_zero,e]
  rw [a] at bh
  unfold legal
  simp only [bh,a,c,d,he]

theorem resolve_public (b : Board) (s : Bool → Starts) (n : ℕ)
    (h : Consistent b (turn n).val) (m : Move) :
    resolve (proxy (view b s n)) m = resolve b m := by
  simp only [resolve,legal_public b s n h]

theorem now_public (b : Board) (s : Bool → Starts) (n : ℕ)
    (h : Consistent b (turn n).val) (m : Move) :
    Counts.now (proxy (view b s n)) n m = Counts.now b n m := by
  obtain ⟨a,bh,c,_,_⟩ := same b s n h
  rw [a] at bh
  simp only [Counts.now,points,step,resolve_public b s n h,bh,c,a]
end LostCities.Finish
