import LostCities.WagerLoss

/-! The choice *after* placing three wagers. These are local guarantees
at the current decision. Previous draws and opponent behavior are unrestricted. -/
noncomputable section
namespace LostCities.WagerStock.Turn
open LastTurn Counts Budget
open OpenChoice (locked Extend)
open FourStock (Guarantees)

/-- At the time of the decision only one old column can be extended. -/
structure Window (b : Board) (p : Bool) (k : Color) : Prop where
  actor : b.actor = p
  deck : b.stock.length = 5
  other : ∀ j, j ≠ k → locked (b.cols p j)
  triple : ∃ u v w : Card, b.cols p k = [w,v,u] ∧ rank u = 0 ∧ rank v = 0 ∧ rank w = 0

private theorem extend_facts {n : ℕ} {l z : List Card} (e : Extend n l z) :
    (∃ t, z = t ++ l) ∧ z.length ≤ l.length + n ∧ (Ordered l → Ordered z) := by
  induction e with
  | same => exact ⟨⟨[],rfl⟩,by omega,id⟩
  | @grow _ _ a _ ok _ ih =>
    obtain ⟨⟨t,rfl⟩,len,proper⟩ := ih
    exact ⟨⟨t ++ [a],by simp⟩,by simp only [List.length_cons] at len; omega,
      fun h => proper ⟨ok,h⟩⟩

private theorem linear {n : ℕ} {l z : List Card} (e : Extend n l z) (ht : n ≤ 5)
    (h : locked l) :
    score z ≤ score l + 6 * ((z.length : ℤ) - (l.length : ℤ)) := by
  by_cases empty : l = []
  · subst l
    obtain ⟨_,len,ordered⟩ := extend_facts e
    rw [List.length_nil] at len
    have cap := column_ceiling (ordered trivial) (by omega)
    have table : ∀ i : Fin 6, ceiling i.val ≤ 6 * (i.val : ℤ) := by decide
    have := table ⟨z.length,by omega⟩
    dsimp only at this
    rw [show score [] = 0 from rfl,List.length_nil]
    omega
  · cases e with
    | same => simp
    | grow ok _ => exact (empty (h _ ok)).elim

/-- Other columns score at most six points per extra placement. If the
three-wager column falls short of the length bonus, the total gain over
its neutral (zero) value cannot exceed 66. -/
theorem focus (x y : Plan) (s : Bool → Starts) (p : Bool) (n : ℕ)
    (b : Board) (k : Color) (hw : Window b p k) (ht : plays x y 2 s p n b ≤ 5) :
    let z := play x y 2 s n b
    let a := z.cols p k
    Ordered a ∧ a.length ≤ 8 ∧
    points z p - points b p - 80 ≤ score a + 6*(8-(a.length : ℤ)) ∧
    (a.length < 8 → points z p - points b p - 80 ≤ 66) := by
  let z := play x y 2 s n b
  let a := z.cols p k
  let cost := score a - score (b.cols p k) - 6*((a.length : ℤ) - ((b.cols p k).length : ℤ))
  have term (j : Color) : score (z.cols p j) ≤
      score (b.cols p j) + 6*(((z.cols p j).length : ℤ) - ((b.cols p j).length : ℤ)) +
      (if j = k then cost else 0) := by
    by_cases eq : j = k
    · subst j; rw [if_pos rfl]; unfold cost a; omega
    · rw [if_neg eq,add_zero]
      exact linear (FourStock.extension x y s p n b j) ht (hw.other j eq)
  have total : points z p ≤ points b p + 6*((depth z p : ℤ) - (depth b p : ℤ)) + cost := by
    have le := Finset.sum_le_sum (s := Finset.univ) fun j _ => term j
    simpa [points,depth,Finset.sum_add_distrib,← Finset.mul_sum,Finset.sum_sub_distrib] using le
  have sum : depth z p ≤ depth b p + 5 := (growth x y 2 s p n b).trans (by omega)
  obtain ⟨u,v,w,col,hu,hv,hw'⟩ := hw.triple
  have old : score (b.cols p k) = -80 := by simp [col,score,hu,hv,hw']
  have oldLen : (b.cols p k).length = 3 := by simp [col]
  have valid : Ordered (b.cols p k) := by simp [col,Ordered,playable,hu,hv]
  obtain ⟨_,len,ordered⟩ := extend_facts (FourStock.extension x y s p n b k)
  have ok : Ordered a := ordered valid
  have lim : a.length ≤ 8 := by unfold a z; omega
  have gain : points z p - points b p - 80 ≤ score a + 6*(8-(a.length : ℤ)) := by
    unfold cost at total
    omega
  refine ⟨ok,lim,gain,?_⟩
  change a.length < 8 → points z p - points b p - 80 ≤ 66
  intro short
  have tab : ∀ i : Fin 8, ceiling i.val + 6*(8-(i.val : ℤ)) ≤ 66 := by decide
  have cap := column_ceiling ok (by omega)
  have := tab ⟨a.length,short⟩
  dsimp only at this
  omega

/-- Above +146 from the current −80 position, every move must be
devoted to the wagered expedition. The first draw must conserve the stock. -/
theorem must (x y : Plan) (s : Bool → Starts) (p : Bool) (n : ℕ)
    (b : Board) (k : Color) (hw : Window b p k) (race : Racing p x y)
    (high : points b p + 146 < points (play x y 2 s (n+1) b) p) :
    let z := play x y 2 s (n+1) b
    let m := chosen x y s n b
    let r := b.hand p m.slot
    legal b m = true ∧ m.place = true ∧ m.source ≠ none ∧ color r = k ∧
    Ordered (z.cols p k) ∧
    (∃ l : List Card, l.length = 4 ∧ z.cols p k = l ++ r :: b.cols p k) ∧
    points z p ≤ points b p + 80 + score (z.cols p k) := by
  have ha := hw.actor
  have hd := hw.deck
  have live : b.stock ≠ [] := by intro e; simp [e] at hd
  have clock := race_clock x y 2 s p (n+1) b race live
  rw [hd,if_pos ha,Nat.add_zero] at clock
  obtain ⟨ok,lim,gain,low⟩ := focus x y s p (n+1) b k hw clock
  have full : ((play x y 2 s (n+1) b).cols p k).length = 8 := by omega
  rw [full] at gain
  have upper : points (play x y 2 s (n+1) b) p ≤
      points b p + 80 + score ((play x y 2 s (n+1) b).cols p k) := by omega
  let m := chosen x y s n b
  let d := go x y s n b
  let z := play x y 2 s n d
  have final : play x y 2 s (n+1) b = z := by rw [unfold_play,if_neg (by simp [live])]
  rw [final] at full
  rw [plays,if_neg (by simp [live])] at clock
  change (if b.actor = p then 1 else 0) + plays x y 2 s p n d ≤ 5 at clock
  rw [if_pos ha] at clock
  obtain ⟨⟨l,eq⟩,len,_⟩ := extend_facts (FourStock.extension x y s p n d k)
  change z.cols p k = l ++ d.cols p k at eq
  change (z.cols p k).length ≤ (d.cols p k).length + plays x y 2 s p n d at len
  obtain ⟨u,v,w,col,_,_,_⟩ := hw.triple
  have old : (b.cols p k).length = 3 := by simp [col]
  have ne : d.cols p k ≠ b.cols p k := by intro same; rw [same] at len; omega
  have changed : (resolve b m).place = true ∧
      color (b.hand p (resolve b m).slot) = k := by
    change (step b 2 (turn n) m).cols p k ≠ b.cols p k at ne
    simp only [step,ha] at ne
    split at ne
    · rename_i place
      refine ⟨place,?_⟩
      by_contra bad
      simp [Function.update_of_ne (Ne.symm bad)] at ne
    · contradiction
  have legalMove : legal b m = true := by
    by_contra bad
    simp [resolve,bad] at changed
  have res := resolve_fixed b m legalMove
  rw [res] at changed
  obtain ⟨place,clr⟩ := changed
  have put : d.cols p k = b.hand p m.slot :: b.cols p k := by
    change (step b 2 (turn n) m).cols p k = _
    simp [step,res,place,ha,clr]
  rw [put] at eq len
  rw [List.length_cons,old] at len
  have pile : m.source ≠ none := by
    intro e
    have stock : d.stock.length = 4 := by
      change (step b 2 (turn n) m).stock.length = _
      simp [step,res,e,drawFrom,hd]
    have race' := race_clock x y 2 s p n d race (by intro e'; simp [e'] at stock)
    have opp : d.actor ≠ p := by simp [d,go,step,ha]
    rw [if_neg opp,stock] at race'
    omega
  refine ⟨legalMove,place,pile,clr,ok,⟨l,?_,by rw [final]; exact eq⟩,upper⟩
  rw [eq,List.length_append,List.length_cons,old] at full
  omega

theorem racing_upper (x y : Plan) (s : Bool → Starts) (p : Bool) (n : ℕ)
    (b : Board) (k : Color) (hw : Window b p k) (race : Racing p x y) :
    let z := play x y 2 s (n+1) b
    let m := chosen x y s n b
    let r := b.hand p m.slot
    points z p ≤ points b p + 180 ∧
    (points b p + 180 ≤ points z p →
      legal b m = true ∧ m.place = true ∧ m.source ≠ none ∧ color r = k ∧ rank r = 6) ∧
    (2 ≤ rank r → rank r ≤ 6 → points z p ≤ points b p + 80 + fourthCap (rank r)) := by
  let z := play x y 2 s (n+1) b
  let m := chosen x y s n b
  let r := b.hand p m.slot
  dsimp only
  by_cases high : points b p + 146 < points z p
  · obtain ⟨legalMove,place,pile,clr,ok,⟨l,len,eq⟩,le⟩ := must x y s p n b k hw race high
    obtain ⟨u,v,w,col,hu,hv,hw'⟩ := hw.triple
    rw [col] at eq
    change z.cols p k = l ++ [r,w,v,u] at eq
    change Ordered (z.cols p k) at ok
    change points z p ≤ points b p + 80 + score (z.cols p k) at le
    have size : (z.cols p k).length = 8 := by simp [eq,len]
    have cap := column_ceiling ok (by omega)
    rw [size,show ceiling 8 = 100 by decide] at cap
    refine ⟨show points z p ≤ points b p + 180 by omega,fun top =>
      ⟨legalMove,place,pile,clr,?_⟩,?_⟩
    · change points b p + 180 ≤ points z p at top
      have tight := (forced_column (D := 8) (by decide) le_rfl ok size.le
        (by rw [show ceiling 8 = 100 by decide]; omega)).2
      rw [eq,List.map_append] at tight
      have kth := congrArg (fun a : List ℕ => a[4]?) tight
      simp [len,schedule] at kth
      exact kth
    · change 2 ≤ rank r → rank r ≤ 6 → points z p ≤ points b p + 80 + fourthCap (rank r)
      intro lo hi
      rw [eq] at ok le
      have := (fourth_column hu hv hw' lo hi ok len.le).1
      omega
  · unfold fourthCap
    unfold z at high
    omega

open Finish Sequence

/-- Candidate slot i followed by four slots holding 7 through 10. The
opening wagers are already in the expedition, so five numbers suffice. -/
structure Packet (b : Board) (p : Bool) (k : Color) (i j m o t : Fin 8) : Prop where
  lo : 2 ≤ rank (b.hand p i)
  hi : rank (b.hand p i) ≤ 6
  r7 : rank (b.hand p j) = 7
  r8 : rank (b.hand p m) = 8
  r9 : rank (b.hand p o) = 9
  r10 : rank (b.hand p t) = 10
  ci : color (b.hand p i) = k
  cj : color (b.hand p j) = k
  cm : color (b.hand p m) = k
  co : color (b.hand p o) = k
  ct : color (b.hand p t) = k

def order (b : Board) (p : Bool) (i j m o t : Fin 8) : Script :=
  [(i,b.hand p i),(j,b.hand p j),(m,b.hand p m),(o,b.hand p o),(t,b.hand p t)]

theorem earn (x y : Plan) (s : Bool → Starts) (p : Bool) (n : ℕ) (b : Board)
    (k : Color) (hw : Window b p k)
    (hn : n ≤ 400) (time : 9 ≤ n) (hc : Consistent b (400-n)) (supply' : 4 ≤ piles b)
    (i j m o t : Fin 8) (h : Packet b p k i j m o t)
    (he : (if p then y else x) = line (400-n) (order b p i j m o t)) :
    points (play x y 2 s n b) p = points b p + 80 + fourthCap (rank (b.hand p i)) := by
  obtain ⟨u,v,w,col,hu,hv,hw'⟩ := hw.triple
  obtain ⟨lo,hi,r7,r8,r9,r10,ci,cj,cm,co,ct⟩ := h
  have ji : j ≠ i := by rintro rfl; omega
  have mi : m ≠ i := by rintro rfl; omega
  have oi : o ≠ i := by rintro rfl; omega
  have ti : t ≠ i := by rintro rfl; omega
  have mj : m ≠ j := by rintro rfl; omega
  have oj : o ≠ j := by rintro rfl; omega
  have tj : t ≠ j := by rintro rfl; omega
  have om : o ≠ m := by rintro rfl; omega
  have tm : t ≠ m := by rintro rfl; omega
  have to' : t ≠ o := by rintro rfl; omega
  let e := Profit.addCard (Profit.addCard (Profit.addCard (Profit.addCard
    (Profit.addCard (b.cols p) (b.hand p i)) (b.hand p j)) (b.hand p m)) (b.hand p o))
    (b.hand p t)
  have ready : Ready (b.hand p) (b.cols p) (order b p i j m o t) e := by
    refine .cons rfl (by simp [ci,col,playable,hw']) (by simp [ji,mi,oi,ti]) ?_
    refine .cons rfl ?_ (by simp [mj,oj,tj]) ?_
    · unfold Profit.addCard; rw [ci,cj]; simp [playable,r7]; omega
    refine .cons rfl (by unfold Profit.addCard; rw [cj,cm]; simp [playable,r7,r8]) (by simp [om,tm]) ?_
    refine .cons rfl (by unfold Profit.addCard; rw [cm,co]; simp [playable,r8,r9]) (by simp [to']) ?_
    exact .cons rfl (by unfold Profit.addCard; rw [co,ct]; simp [playable,r9,r10]) (by simp) (.nil _ _)
  have hd := hw.deck
  have eq := finish_script p x y s _ n b e hn hw.actor hc ready
    (by rw [he]; exact follows _ _ _ (fun _ _ => rfl))
    (by simp [order,hd]) (by simp [order,supply,hd]; omega) (by simp [order]; omega)
  unfold points
  rw [eq]
  have term (q : Color) :
      score (e q) = score (b.cols p q) +
        (if q = k then 80 + fourthCap (rank (b.hand p i)) else 0) := by
    by_cases hq : q = k
    · subst q
      have ne : rank (b.hand p i) ≠ 0 := by omega
      unfold e Profit.addCard
      rw [ci,cj,cm,co,ct]
      simp [col,hu,hv,hw',score,ne,r7,r8,r9,r10,fourthCap]
      omega
    · simp [e,Profit.addCard,ci,cj,cm,co,ct,hq]
  simp_rw [term]
  simp [Finset.sum_add_distrib,add_assoc]

/-- A legal placement of the specified hand slot on this turn. -/
def StartsWith (π : Plan) (b : Board) (s : Bool → Starts) (n : ℕ) (i : Fin 8) : Prop :=
  let m := π (view b s n)
  legal b m = true ∧ m.place = true ∧ m.slot = i

/-- The best guarantee, conditional on which number is placed first.
The original column is at −80, so the changes 164,168,172,176,180
correspond to terminal column scores 84,88,92,96,100. -/
theorem exact_slot (s : Bool → Starts) (p : Bool) (n : ℕ) (b : Board)
    (k : Color) (hw : Window b p k)
    (hn : n+1 ≤ 400) (time : 9 ≤ n+1) (hc : Consistent b (400-(n+1))) (supply' : 4 ≤ piles b)
    (i j m o t : Fin 8) (h : Packet b p k i j m o t) :
    IsGreatest {v : ℤ | ∃ π, StartsWith π b s n i ∧ Guarantees p π s (n+1) b v}
      (80 + fourthCap (rank (b.hand p i))) := by
  constructor
  · let π := line (400-(n+1)) (order b p i j m o t)
    have get (x y : Plan) (he : (if p then y else x) = π) :=
      earn x y s p (n+1) b k hw hn time hc supply' i j m o t h he
    refine ⟨π,?_,?_⟩
    · obtain ⟨x,y,he,race⟩ := stock_opponent p π
      have eq : chosen x y s n b = π (view b s n) := by rw [chosen,hw.actor,he]
      have high : points b p + 146 < points (play x y 2 s (n+1) b) p := by
        rw [get x y he]
        unfold fourthCap
        omega
      obtain ⟨legalMove,place,_⟩ := must x y s p n b k hw race high
      rw [eq] at legalMove place
      refine ⟨legalMove,place,?_⟩
      have now : (turn n).val = 400-(n+1) := by unfold turn; simp only; omega
      simp [π,order,line,view,now,put]
    · intro x y he
      rw [get x y he,add_assoc]
  · rintro v ⟨π,starts,hv⟩
    obtain ⟨x,y,he,race⟩ := stock_opponent p π
    have eq : chosen x y s n b = π (view b s n) := by rw [chosen,hw.actor,he]
    have bound := (racing_upper x y s p n b k hw race).2.2
    rw [eq,starts.2.2] at bound
    have := bound h.lo h.hi
    have := hv x y he
    omega

/-- With 6 through 10 available, the unconstrained optimum requires
playing 6 and taking a pile. No assumption is made on the preceding play. -/
theorem exact_six (s : Bool → Starts) (p : Bool) (n : ℕ) (b : Board)
    (k : Color) (hw : Window b p k)
    (hn : n+1 ≤ 400) (time : 9 ≤ n+1) (hc : Consistent b (400-(n+1))) (supply' : 4 ≤ piles b)
    (i j m o t : Fin 8) (h : Packet b p k i j m o t) (six : rank (b.hand p i) = 6) :
    IsGreatest {v : ℤ | ∃ π, Guarantees p π s (n+1) b v} 180 ∧
    ∀ π, Guarantees p π s (n+1) b 180 →
      let a := π (view b s n)
      legal b a = true ∧ a.place = true ∧ a.source ≠ none ∧
        color (b.hand p a.slot) = k ∧ rank (b.hand p a.slot) = 6 := by
  obtain ⟨π,_,hv⟩ := (exact_slot s p n b k hw hn time hc supply' i j m o t h).1
  rw [six,show 80 + fourthCap 6 = 180 by decide] at hv
  refine ⟨⟨⟨π,hv⟩,?_⟩,?_⟩
  · rintro v ⟨σ,secure⟩
    obtain ⟨x,y,he,race⟩ := stock_opponent p σ
    have := (racing_upper x y s p n b k hw race).1
    have := secure x y he
    omega
  · intro σ secure
    obtain ⟨x,y,he,race⟩ := stock_opponent p σ
    have eq : chosen x y s n b = σ (view b s n) := by rw [chosen,hw.actor,he]
    have bound := (racing_upper x y s p n b k hw race).2.1 (secure x y he)
    rw [eq] at bound
    exact bound

end LostCities.WagerStock.Turn
