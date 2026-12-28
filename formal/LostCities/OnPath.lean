import LostCities.Recall
import LostCities.ThreeStock
import LostCities.OpenChoice

/-! Implications for the full three-round equilibrium. One may condition
on a private observation, but not on a hidden board or a rival plan. -/
noncomputable section
open scoped Classical
namespace LostCities.OnPath
open LastTurn Finish Finish.Recall Counts

theorem same_time {i j : Plan} {ω : Chance} {n : ℕ} {b : Board}
    (v : Visit i j ω (n+1) b) {u : Info} (he : view b (setup i j ω) n = u) :
    n+1 = 400-u.ply.val := by
  have := (visit_inv v).1
  rw [← he]
  change n+1 = 400-(turn n).val
  simp only [turn]
  omega

def paid (u : Info) (v : ℤ) (i j : Plan) (ω : Chance) : ℤ :=
  if Seen u i j ω then v else 0

/-- For each count 0..4, the observations exhibited by OpenChoice give a
conditional lower bound in the full Nash game. At positive reach the
equilibrium's conditional expected margin must rise by at least seven.
The proof does not assume that local and full equilibrium coincide. -/
theorem five_means (k : ℕ) (hk : k ≤ 4) :
    ∃ u : Info, (∃ i j ω, Seen u i j ω) ∧
      (∀ i j ω n b, Visit i j ω (n+1) b → view b (setup i j ω) n = u →
        opened b true = k ∧ b.stock.length = 3 ∧ b.actor = true) ∧
      ∀ x y, IsNash x y → mean x y (paid u 7) ≤ mean x y (realized u) := by
  obtain ⟨u,⟨a,c,ν,d,hv,eq⟩,all⟩ := OpenChoice.information_set k hk
  have tm : 400-u.ply.val = 359 := (same_time (n := 358) hv eq).symm
  have seat : u.seat = true := by
    have e : d.actor = u.seat := congrArg Info.seat eq
    exact e.symm.trans (all a c ν d hv eq).1.mover
  refine ⟨u,⟨a,c,ν,358,d,hv,eq⟩,?_,?_⟩
  · intro i j ω n b v he
    have e := (same_time v he).trans tm
    have en : n = 358 := by omega
    subst n
    obtain ⟨w,_,count,_⟩ := all i j ω b v he
    exact ⟨count,w.stock,w.mover⟩
  · intro x y h
    apply conditional u (OpenChoice.build 354) _ h
    · intro i j ω miss; exact if_neg miss
    intro i j ω n b _ _ v he
    have e := (same_time v he).trans tm
    have en : n = 358 := by omega
    subst n
    have hit : Seen u i j ω := ⟨358,b,v,he⟩
    rw [paid,if_pos hit,seat]
    have lo := (OpenChoice.profitable 354 (by decide) (setup i j ω) i b (all i j ω b v he).1).1
    exact le_sub_iff_add_le'.mpr lo

def absent (u : Info) (i j : Plan) (ω : Chance) : ℤ :=
  if ∃ n b, Visit i j ω (n+1) b ∧ view b (setup i j ω) n = u ∧
     (∀ r, rank (b.hand false r) ≠ 8) then 1 else 0

theorem unique {i j : Plan} {ω : Chance} {n : ℕ} {b c : Board}
    (v : Visit i j ω n b) (w : Visit i j ω n c) : b = c := by
  induction v generalizing c with
  | first =>
    cases w with
    | first => rfl
    | more h _ _ => have := (visit_inv h).1; omega
  | @more n b v _ _ ih =>
    cases w with
    | first => have := (visit_inv v).1; omega
    | more w _ _ => rw [ih w]

/-- Public conditions plus the mover's private hand. -/
structure Triple (u : Info) (a d c : Card) (i j k : Fin 8) : Prop where
  seat : u.seat = true
  time : 5 ≤ 400-u.ply.val
  stock : (proxy u).stock.length = 3
  supply : 2 ≤ Sequence.piles (proxy u)
  locked : ∀ q, OpenChoice.locked ((proxy u).cols false q)
  empty : (proxy u).cols true (color a) = []
  eight : u.hand i = a
  nine : u.hand j = d
  ten : u.hand k = c
  ra : rank a = 8
  rd : rank d = 9
  rc : rank c = 10
  cd : color d = color a
  cc : color c = color a


theorem three_mean {x y : Strategy} (h : IsNash x y) {u : Info} {a d c : Card}
    {r t l : Fin 8} (pattern : Triple u a d c r t l) :
    mean x y (absent u) ≤ mean x y (realized u) := by
  obtain ⟨z,hz⟩ := ThreeStock.safe_triple (400-u.ply.val) r t l a d c
    pattern.ra pattern.rd pattern.rc pattern.cd pattern.cc
  apply conditional u z _ h
  · intro i j ω miss
    apply if_neg
    rintro ⟨n,b,v,e,_⟩
    exact miss ⟨n,b,v,e⟩
  intro i j ω n b _ _ v e
  have time := same_time v e
  have ha : b.actor = true := (congrArg Info.seat e).trans pattern.seat
  have hh : b.hand true = u.hand := by
    have eq : b.hand b.actor = u.hand := congrArg Info.hand e
    rwa [ha] at eq
  have hc := (visit_inv v).2
  have hc' : Consistent b (turn n).val := by
    rw [show (turn n).val = 400-(n+1) by simp only [turn]; omega]
    exact hc
  have pub := same b (setup i j ω) n hc'
  dsimp only at pub
  rw [e] at pub
  obtain ⟨_,_,col,pile,stock⟩ := pub
  have hp : Sequence.piles (proxy u) = Sequence.piles b := by unfold Sequence.piles; rw [pile]
  have hq := hz b (setup i j ω) i (by omega) ha (by rw [← time]; exact hc)
    (hh ▸ pattern.eight) (hh ▸ pattern.nine) (hh ▸ pattern.ten)
    (by rw [← col]; exact pattern.empty) (stock.symm.trans pattern.stock)
    (pattern.supply.trans_eq hp) pattern.time (by rw [← col]; exact pattern.locked)
  rw [← time] at hq
  rw [pattern.seat]
  obtain ⟨_,_,base,extra⟩ := hq
  unfold absent
  split
  · rename_i ex
    obtain ⟨m,d,v',e',lack⟩ := ex
    have hm := same_time v' e'
    have mn : m = n := by omega
    subst m
    have bd := unique v v'
    subst d
    exact le_sub_iff_add_le'.mpr (extra lack)
  · exact sub_nonneg.mpr base

/-- Even one supported hidden deal without an eight forces positive
conditional improvement. This does not identify which deal earns it. -/
theorem some_gain {x y : Strategy} (h : IsNash x y) {u : Info} {a d c : Card}
    {r t l : Fin 8} (pattern : Triple u a d c r t l)
    {i j : Plan} {ω : Chance} {n : ℕ} {b : Board}
    (hi : 0 < x.val i) (hj : 0 < y.val j) (v : Visit i j ω (n+1) b)
    (e : view b (setup i j ω) n = u) (lack : ∀ q, rank (b.hand false q) ≠ 8) :
    ∃ i' j' ω' m b', 0 < x.val i' ∧ 0 < y.val j' ∧ Visit i' j' ω' (m+1) b' ∧
      view b' (setup i' j' ω') m = u ∧
      lead u.seat b' < lead u.seat (play i' j' 2 (setup i' j' ω') (m+1) b') := by
  apply some_positive
  refine lt_of_lt_of_le ?_ (three_mean h pattern)
  apply mean_pos x y _ hi hj (ω := ω)
  · rw [absent,if_pos ⟨n,b,v,e,lack⟩]; decide
  · intro x y ν; unfold absent; split <;> decide


theorem unchanged (i j : Plan) (s : Bool → Starts) (p : Bool) (n : ℕ) (b : Board)
    (hl : ∀ k, OpenChoice.locked (b.cols p k))
    (limit : opened (play i j 2 s n b) p ≤ opened b p) :
    points (play i j 2 s n b) p = points b p := by
  apply sub_eq_zero.mp
  rw [FourStock.locked_net _ _ _ _ _ _ hl]
  apply FourStock.zero_net
  have h := Budget.count_difference i j 2 s p n b
  dsimp only at h
  omega

theorem gain_opens (i j : Plan) (s : Bool → Starts) (n : ℕ) (b : Board)
    (hl : ∀ p k, OpenChoice.locked (b.cols p k)) (p : Bool)
    (gain : lead p b < lead p (play i j 2 s n b)) :
    ∃ q, opened b q < opened (play i j 2 s n b) q := by
  by_contra! bad
  have eq (q : Bool) := unchanged i j s q n b (hl q) (bad q)
  unfold lead at gain
  rw [eq,eq] at gain
  exact (lt_irrefl _ gain)

/-- A reached four-versus-zero witness in the full game forces some
new opening on a supported continuation. In particular, if the opponent
never opens after it, the actor must reach five with positive probability. -/
theorem five_or_rival_opens {x y : Strategy} (h : IsNash x y)
    {i j : Plan} {ω : Chance} {b : Board}
    (hi : 0 < x.val i) (hj : 0 < y.val j) (v : Visit i j ω 359 b)
    (e : view b (setup i j ω) 358 = OpenChoice.observed) :
    ∃ i' j' ω' b', 0 < x.val i' ∧ 0 < y.val j' ∧ Visit i' j' ω' 359 b' ∧
      view b' (setup i' j' ω') 358 = OpenChoice.observed ∧
      let d := play i' j' 2 (setup i' j' ω') 359 b'
      (opened d true = 5 ∨ 0 < opened d false) := by
  let u := OpenChoice.observed
  have tm : 400-u.ply.val = 359 := (same_time (n := 358) v e).symm
  have info : ∀ a c ν d, Visit a c ν 359 d → view d (setup a c ν) 358 = u →
      OpenChoice.Visible 4 d := by
    intro a c ν d vd ed
    exact OpenChoice.same_window (n := 358) OpenChoice.actual_four vd ed.symm
      ⟨OpenChoice.Example.window 4 (by decide),OpenChoice.Example.frozen 4 (by decide),
        OpenChoice.Example.count 4 (by decide),OpenChoice.Example.hidden_wagers 4⟩
  have pos : 0 < mean x y (realized u) := by
    have gt : 0 < mean x y (paid u 7) := by
      apply mean_pos x y _ hi hj (ω := ω)
      · rw [paid,if_pos (show Seen u i j ω from ⟨358,b,v,e⟩)]; decide
      · intro a c ν; unfold paid; split <;> decide
    refine gt.trans_le (conditional u (OpenChoice.build 354) _ h ?_ ?_)
    · intro a c ν miss; exact if_neg miss
    intro a c ν n d _ _ vd ed
    have hn := (same_time vd ed).trans tm
    have en : n = 358 := by omega
    subst n
    have w := (info a c ν d vd ed).1
    have seat : u.seat = true := (congrArg Info.seat ed).symm.trans w.mover
    rw [paid,if_pos (show Seen u a c ν from ⟨358,d,vd,ed⟩),seat]
    exact le_sub_iff_add_le'.mpr (OpenChoice.profitable 354 (by decide) (setup a c ν) a d w).1
  obtain ⟨a,c,ν,n,d,ha,hc,vd,ed,gain⟩ := some_positive pos
  have hn := (same_time vd ed).trans tm
  have en : n = 358 := by omega
  subst n
  obtain ⟨w,locked,count,_⟩ := info a c ν d vd ed
  have frozen (p : Bool) (q : Color) : OpenChoice.locked (d.cols p q) := by
    cases p
    · exact fun _ _ => w.empty q
    · exact locked q
  obtain ⟨q,hq⟩ := gain_opens a c (setup a c ν) _ d frozen _ gain
  refine ⟨a,c,ν,d,ha,hc,vd,ed,?_⟩
  cases q with
  | false => exact Or.inr (lt_of_le_of_lt (Nat.zero_le _) hq)
  | true =>
    refine Or.inl (le_antisymm (opened_le_five _ _) ?_)
    rw [count] at hq
    exact hq

end LostCities.OnPath
