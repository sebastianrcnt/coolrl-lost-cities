import LostCities.AbsoluteDeal
import LostCities.AbsoluteNash

noncomputable section
namespace LostCities.Absolute.Example
open LastTurn Counts Finish Budget
set_option maxRecDepth 4000
set_option maxHeartbeats 500000

def info (t : ℕ) := see 2 (originals plan plan sample 2) (399-t) (board t)

def actual (t : ℕ) (ht : t ≤ 43) : World (info t) where
  left := plan
  right := plan
  chance := sample
  b := board t
  n := 399-t
  path := by
    have h := reachable t ht
    rw [show 400-t = 399-t+1 by omega] at h
    exact h
  live := live t (by omega)
  obs := rfl

def place (j : Fin 8) : Move := ⟨j,true,none⟩
def loss : Fin 8 → ℤ := ![8,0,32,31,31,40,14,11]

theorem fields (t : ℕ) (ht : t ≤ 43) :
    (proxy (info t)).stock.length = (snap t).stock.length ∧
    (proxy (info t)).pile = (snap t).pile ∧
    (proxy (info t)).cols = (snap t).cols ∧
    (proxy (info t)).actor = (snap t).actor ∧
    (info t).hand = (snap t).hand (snap t).actor := by
  have h := known (i := info t) rfl (actual t ht)
  have eq : (actual t ht).b = {snap t with past := (board t).past} := replayed t ht
  refine ⟨h.stock.trans ?_,h.piles.trans ?_,h.cols.trans ?_,h.actor.trans ?_,?_⟩
  · rw [eq]
  · rw [eq]
  · rw [eq]
  · rw [eq]
  · change (board t).hand (board t).actor = _
    rw [replayed t ht]

structure Situation (i : Info) : Prop where
  final : i.round = 2
  existsWorld : Nonempty (World i)
  clock : 399-i.ply.val = 356+1
  stock : (proxy i).stock.length = 2
  empty : ∀ k, (proxy i).pile k = []
  hand : i.hand = pocket
  row : (proxy i).cols i.seat = mine
  col : (proxy i).cols (!i.seat) = theirs

theorem here : Situation (info 42) := by
  obtain ⟨hs,he,hc,hp,hh⟩ := fields 42 (by decide)
  have e : (snap 42).cols false = mine := by funext k; fin_cases k <;> decide +kernel
  have f : (snap 42).hand false = pocket := by funext k; fin_cases k <;> decide +kernel
  have g : (snap 42).cols true = theirs := by funext k; fin_cases k <;> decide +kernel
  change (info 42).seat = (snap 42).actor at hp
  refine ⟨rfl,⟨actual 42 (by decide)⟩,rfl,hs.trans (by decide +kernel),
    fun k => congrFun he k,hh.trans f,?_,?_⟩
  · rw [hc,hp]; exact e
  · rw [hc,hp]; exact g

variable {i : Info}

theorem table (s : Situation i) (j : Fin 8) :
    legal (proxy i) (place j) = true ∧
    gain (proxy i) (place j) = (if j = 1 then 60 else 20 - loss j) := by
  have live := stock_live s.final s.existsWorld
  have ok : legal (proxy i) (place j) = true := by
    have h : ∀ k, playable (mine (color (pocket k))) (pocket k) = true := by decide
    change ((!true || playable ((proxy i).cols i.seat (color (i.hand j))) (i.hand j)) &&
      (!(proxy i).stock.isEmpty)) = true
    rw [s.row,s.hand,h]
    simp [live]
  refine ⟨ok,?_⟩
  rw [gain_play ok rfl]
  change increment ((proxy i).cols i.seat) (i.hand j) = _
  rw [s.hand,s.row]
  fin_cases j <;> decide +kernel

theorem seven_at (s : Situation i) (j : Fin 8) (ne : j ≠ 1) : Bad i (place j) (loss j) := by
  have rng : Range ((proxy i).cols (!i.seat)) (-40) 0 := by
    rw [s.col]
    unfold Range
    decide +kernel
  have pos : ∀ j : Fin 8, j ≠ 1 → 0 < loss j := by decide
  apply reply_gap s.final s.existsWorld s.clock (pos j ne)
    (table s j).1 (table s 1).1 (dry s.final s.stock s.empty (table s j).1 rfl rfl)
    (dry s.final s.stock s.empty (table s 1).1 rfl rfl) rng
  rw [(table s j).2,(table s 1).2,if_neg ne,if_pos rfl]
  omega

theorem seven (j : Fin 8) (ne : j ≠ 1) : Bad (info 42) (place j) (loss j) :=
  seven_at here j ne

theorem all_open (hr : i.round = 2) (live : Nonempty (World i))
    (len : (proxy i).stock.length = 1) (j : Fin 8)
    (e : (proxy i).cols i.seat (color (i.hand j)) = []) :
    Bad i (place j) (-score [i.hand j]) := by
  apply opening hr live _ (.inr ⟨len,rfl⟩) rfl e
  change ((!true || playable ((proxy i).cols i.seat (color (i.hand j))) (i.hand j)) &&
    (!(proxy i).stock.isEmpty)) = true
  rw [e]
  simp [playable,stock_live hr live]

theorem eight (j : Fin 8) :
    Bad (info 43) (place j) (-score [(info 43).hand j]) := by
  obtain ⟨hs,_,hc,hp,hh⟩ := fields 43 (by decide)
  change (info 43).seat = (snap 43).actor at hp
  apply all_open rfl ⟨actual 43 (by decide)⟩ (hs.trans (by decide +kernel))
  rw [hc,hp,hh]
  fin_cases j <;> decide +kernel


/-- The crossed equilibrium comparison also excludes discarding. This
conclusion does not rely on the rival being forced to end after a discard. -/
theorem unique_best (s : Situation i) {a : Move}
    (ha : legal (proxy i) a = true)
    (best : gain (proxy i) (place 1) ≤ gain (proxy i) a) : a = place 1 := by
  have src : a.source = none := by
    cases e : a.source with
    | none => rfl
    | some k => simp [legal,e,s.empty] at ha
  rw [(table s 1).2,if_pos rfl] at best
  by_cases hp : a.place = true
  · have eq : a = place a.slot := by cases a; simp_all [place]
    have h := (table s a.slot).2
    rw [← eq] at h
    by_cases e : a.slot = 1
    · exact eq.trans (congrArg place e)
    have pos : ∀ j : Fin 8, j ≠ 1 → 0 < loss j := by decide
    have := pos a.slot e
    rw [if_neg e] at h
    omega
  · rw [gain_dump ha hp] at best
    omega

theorem only_ten {x y : Strategy} (h : IsNash x y)
    {l r : Plan} (hl : 0 < x.val l) (hr : 0 < y.val r)
    {ω : Chance} {n : ℕ} {b : Board} (v : Visit l r ω (n+1) b)
    (s : Situation (atView l r ω n b)) :
    resolve b (chosen l r (setup l r ω) n b) = place 1 := by
  let a := chosen l r (setup l r ω) n b
  let q := atView l r ω n b
  have len : b.stock.length = 2 := by
    obtain ⟨hn,hc⟩ := visit_inv v
    rw [show 400-(n+1) = (turn n).val by simp [turn]; omega] at hc
    exact (same b (setup l r ω) n hc).2.2.2.2.symm.trans s.stock
  have live : b.stock ≠ [] := by intro e; simp [e] at len
  have k := known s.final (world v live)
  have ok : legal (proxy q) (resolve b a) = true := (k.ok _).trans (resolve_legal _ _ live)
  have hd : (resolve b a).source = none := by
    cases e : (resolve b a).source with
    | none => rfl
    | some c =>
      have empty : (proxy q).pile c = [] := s.empty c
      simp [legal,e,empty] at ok
  have best := Close.best_two h hl hr v ⟨len,hd⟩ (place 1)
  apply unique_best s ok
  unfold gain
  rw [k.score,k.score]
  have e : now b 0 (resolve b a) = now b 0 a := by
    simp only [now,points,step,resolve_fixed _ _ (resolve_legal _ _ live)]
  exact sub_le_sub (best.trans e.ge) le_rfl
end LostCities.Absolute.Example
