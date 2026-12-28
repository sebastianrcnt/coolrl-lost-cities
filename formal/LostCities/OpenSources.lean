import LostCities.OpenWitness
import LostCities.OpenConservation

/-! In the four-completed-expeditions example every 8, 9 or 10 is
already in our hand or in our columns. This makes all five initial
pile draws viable. -/
noncomputable section
namespace LostCities.OpenChoice
open LastTurn Counts

def low (c : Card) := rank c ≤ 7

def shield (q : ℕ) (l : List Card) :=
  l.length + q ≤ 4 ∧
    ((l.map rank).sum + 7*q ≤ 20 ∨
      ((l.map rank).sum ≤ 20 ∧ ∀ c, low c → playable l c ≠ true))

def Shield (q : ℕ) (b : Board) := ∀ k, shield q (b.cols false k)

theorem shield_mono {a b : ℕ} {l : List Card} (h : shield b l) (le : a ≤ b) :
    shield a l := by
  rcases h with ⟨len,h|h⟩
  · exact ⟨by omega,.inl (by omega)⟩
  · exact ⟨by omega,.inr h⟩

theorem seal_column (q : ℕ) (l : List Card) (hl : l.length + q + 1 ≤ 4)
    (hs : (l.map rank).sum ≤ 13) (c : Card) (hc : rank c = 7) : shield q (c :: l) := by
  simp only [shield,List.length_cons,List.map_cons,List.sum_cons,hc]
  refine ⟨by omega,.inr ⟨by omega,?_⟩⟩
  intro d hd
  unfold low at hd
  simp [playable,hc,hd.not_gt]

theorem extend_shield {q : ℕ} {l : List Card} (h : shield (q+1) l) (c : Card)
    (hc : low c) (hp : playable l c = true) : shield q (c::l) := by
  rcases h with ⟨len,hs|⟨_,bad⟩⟩
  · unfold low at hc
    simp only [shield,List.length_cons,List.map_cons,List.sum_cons]
    exact ⟨by omega,.inl (by omega)⟩
  · exact (bad c hc hp).elim

theorem shield_defense : Defense low Shield := by
  constructor
  · intro b q h
    apply Finset.sum_nonpos
    intro k _
    have hk := h k
    unfold shield at hk
    have hn : (b.cols false k).length < 8 := by omega
    have ht : ((((b.cols false k).map rank).sum : ℕ) : ℤ) ≤ 20 := by omega
    unfold score
    split
    · exact le_rfl
    simp only [if_neg hn.not_ge,add_zero]
    exact mul_nonpos_of_nonpos_of_nonneg (by omega) (by positivity)
  · intro b m t ha lim h live
    let d := step b 2 t m
    have hle : d.stock.length ≤ b.stock.length := (stock_and_pile b t m).1
    have hb : room d + 1 ≤ room b := by
      have := List.length_pos_iff.mpr live
      have hd : d.actor = true := by change (!b.actor) = true;rw [ha];rfl
      simp [room,ha,hd]
      omega
    intro k
    change shield (room d) _
    simp only [step,ha]
    split
    · rename_i hp
      rw [Function.update_self,Function.update_apply]
      split
      · rename_i he
        have valid := (Bool.and_eq_true_iff.mp (resolve_legal b m live)).1
        simp only [hp,ha,Bool.not_true,Bool.false_or] at valid
        exact extend_shield (shield_mono (h _) hb) _ (lim.hand _) valid
      · exact shield_mono (h _) (by omega)
    · exact shield_mono (h _) (by omega)
  · intro b d q g eq k
    rw [eq]; exact g k

theorem second_shield (b : Board) (m : Move) (t : Ply) (ha : b.actor = false)
    (lim : Access low b) (tiny : Tiny b) : Shield 2 (step b 2 t m) := by
  intro k
  obtain ⟨len,sum⟩ := tiny k
  simp only [step,ha]
  split
  · rw [Function.update_self,Function.update_apply]
    split
    · rename_i he
      rw [he] at len sum
      let c := b.hand false (resolve b m).slot
      have hc : rank c ≤ 7 := lim.hand _
      by_cases h : rank c = 7
      · exact seal_column _ _ (by omega) (by omega) _ h
      · change shield 2 (c :: b.cols false (color c))
        change (b.cols false (color c)).length ≤ 1 at len
        change ((b.cols false (color c)).map rank).sum = 0 at sum
        simp only [shield,List.length_cons,List.map_cons,List.sum_cons]
        exact ⟨by omega,.inl (by omega)⟩
    · exact ⟨by omega,.inl (by omega)⟩
  · exact ⟨by omega,.inl (by omega)⟩

def big (c : Card) : ℕ := if 7 < rank c then 1 else 0
def four := Example.board 4 41

theorem big_cards : ∑ c : Card, big c = 15 := by
  simp only [Card,Fin.sum_univ_succ]
  decide

theorem big_played : tableWorth big four.cols = 12 := by
  rw [tableWorth,Fintype.sum_bool,show four = Example.board 4 41 from rfl,
    (Example.row 4 41 le_rfl le_rfl).1,(Example.row 4 41 le_rfl le_rfl).2]
  simp only [rowsWorth,Color,Fin.sum_univ_succ]
  decide

theorem low_access : Access low four := by
  have w : Window four := Example.window 4 le_rfl
  have hh : 3 ≤ handsWorth big four.hand := by
    have h1 : big (four.hand true 1) = 1 := by rw [w.eight]; rfl
    have h2 : big (four.hand true 2) = 1 := by rw [w.nine]; rfl
    have h3 : big (four.hand true 3) = 1 := by rw [w.ten]; rfl
    rw [handsWorth,Fintype.sum_bool]
    have own : 3 ≤ handWorth big (four.hand true) := by
      simp only [handWorth,Fin.sum_univ_succ]
      norm_num
      have h3' : big (four.hand true (Fin.succ 2)) = 1 := h3
      omega
    omega
  have all : total big four = 15 :=
    (visit_total big (Example.reachable 4 41 le_rfl)).trans big_cards
  rw [total,big_played] at all
  have zero : rowsWorth big four.pile = 0 := by omega
  refine ⟨?_,?_,?_⟩
  · intro j
    simp [low,w.hand]
  · intro k c hc
    have z := (Finset.sum_eq_zero_iff_of_nonneg (fun i _ => Nat.zero_le (worth big (four.pile i)))).mp
      zero k (Finset.mem_univ _)
    have hz := List.sum_eq_zero_iff.mp z (big c) (List.mem_map_of_mem hc)
    simpa [big,low] using hz
  · intro c h
    exact (Example.hidden_wagers 4 c h).le.trans (Nat.zero_le _)

theorem all_piles (i : Color) : four.pile i ≠ [] := by
  have put (t : ℕ) (i : Color) (c : Card) (lo : 26 ≤ t) (hi : t < 41)
      (hc : Example.shuffle ⟨14+t,by omega⟩ = c) (he : color c = i) :
      (Example.board 4 (t+1)).pile = Function.update (Example.board 4 t).pile i
        (c :: (Example.board 4 t).pile i) := by
    rw [Example.push 4 t le_rfl lo hi,hc,he]
  unfold four
  rw [put 40 4 48 (by decide) (by decide) rfl rfl,
    put 39 3 36 (by decide) (by decide) rfl rfl,
    put 38 2 26 (by decide) (by decide) rfl rfl,
    put 37 1 14 (by decide) (by decide) rfl rfl,
    put 36 0 5 (by decide) (by decide) rfl rfl]
  fin_cases i <;> simp

def firstEight (j : Color) : Move := ⟨1,true,some j⟩

theorem legal_eight {b : Board} (w : Window b) {j : Color} (available : b.pile j ≠ []) :
    legal b (firstEight j) = true := by
  simp [legal,firstEight,w.mover,w.eight,show color 9 = 0 from rfl,
    w.openable,playable,available]

theorem wager_turn (b : Board) (m : Move) (t : Ply) (ha : b.actor = false)
    (empty : ∀ k, b.cols false k = []) (wager : ∀ j, rank (b.hand false j) = 0) :
    Tiny (step b 2 t m) := by
  intro k
  simp only [step,ha]
  split
  · rw [Function.update_self,Function.update_apply]
    split <;> simp [empty,wager]
  · simp [empty]

theorem place_last (b : Board) (ha : b.actor = true) (hc : b.hand true 3 = 11)
    (hv : b.cols true 0 = [10,9]) (lim : Access low b)
    (hs : b.stock ≠ []) (le : b.stock.length ≤ 3) (g : Shield 2 b) :
    let d := step b 2 45 cashTen
    d.cols true = Function.update (b.cols true) 0 [11,10,9] ∧
    Access low d ∧ low (d.hand true 3) ∧ Shield (room d) d := by
  have hz : color 11 = 0 := rfl
  have p : playable [10,9] 11 = true := rfl
  have hl : legal b cashTen = true := by simp [legal,cashTen,ha,hc,hz,hv,p,hs]
  have h := access_step b cashTen 45 lim hs (by rw [resolve_fixed _ _ hl]; simp [cashTen])
  refine ⟨?_,h,?_,?_⟩
  · simp only [step,resolve_fixed _ _ hl]
    simp [cashTen,ha,hc,hz,hv]
    rw [ha,Function.update_self]
  · have hd := draw_ok lim hl
    simp only [step,resolve_fixed _ _ hl]
    simpa [cashTen,ha] using hd
  · have he := unchanged_other b 45 cashTen
    rw [ha] at he
    have hle : room (step b 2 45 cashTen) ≤ 2 := by
      simp only [room,step,resolve_fixed _ _ hl]
      simp [cashTen,ha,drawFrom]
      omega
    intro k
    rw [show (!true) = false from rfl] at he
    rw [he]
    exact shield_mono (g k) hle

/-- Against any response to opening with an eight and taking any available
pile, use the target pile on the next turn and then draw stock throughout. -/
theorem after_eight (b : Board) (w : Window b) (src : Color) (available : b.pile src ≠ [])
    (lim : Access low b) (s : Bool → Starts) (y : Plan) :
    lead b + 7 ≤ lead (play y (build 354) 2 s 358 (step b 2 41 (firstEight src))) := by
  let d := step b 2 41 (firstEight src)
  let a := chosen y (build 354) s 357 d
  let e := step d 2 42 a
  let f := step e 2 43 (takeZero 2)
  let r := chosen y (build 354) s 355 f
  let g := step f 2 44 r
  let z := step g 2 45 cashTen
  have reserve := w.reserve
  have hb := w.stock
  have live : b.stock ≠ [] := by intro h; simp [h] at hb
  have hl := legal_eight w available
  have place : (resolve b (firstEight src)).place = true := by rw [resolve_fixed _ _ hl]; rfl
  have dl : Limited d := limited_step _ _ _ w.limited live (by simp [place])
  have lowd : Access low d := access_step _ _ _ lim live (by simp [place])
  have da : d.actor = false := by simp [d,step,w.mover]
  have ds : d.stock.length = 3 := by simp only [d,step,resolve_fixed _ _ hl];exact hb
  have ld : d.stock ≠ [] := by intro h; simp [h] at ds
  have dc : d.cols true = Function.update (b.cols true) 0 [9] := by
    simp only [d,step,resolve_fixed _ _ hl]; simp only [w.mover,firstEight,w.eight,show color 9 = 0 from rfl,
      w.openable,↓reduceIte]
    rw [w.mover,Function.update_self]
  have dh (i : Fin 8) (h : i ≠ 1) : d.hand true i = b.hand true i := by
    simp only [d,step,resolve_fixed _ _ hl]; simp only [w.mover,firstEight,Function.update_self,
      Function.update_of_ne h]
  have tiny : Tiny e := wager_turn d a 42 da
    (by intro k; simp only [d,step,resolve_fixed _ _ hl]; simp only [w.mover,firstEight,↓reduceIte,
      Function.update_of_ne (by decide : false ≠ true),w.empty])
    (by intro j; simp only [d,step,w.mover,Function.update_of_ne (by decide : false ≠ true),w.hand])
  obtain ⟨ea,es,et,ep,ec,eh,el⟩ := opponent d a 42 da dl ld
  have lowe : Access low e := access_step d a 42 lowd ld (by intro _;rw [da];exact lowd.hand _)
  have stocke : 2 ≤ e.stock.length ∧ e.stock.length ≤ 3 := by
    change d.stock.length ≤ e.stock.length + 1 at et
    change e.stock.length ≤ d.stock.length at es
    omega
  have pile : 0 < (e.pile 0).length := by
    have dp : (b.pile 0).length ≤ (d.pile 0).length + 1 :=
      (stock_and_pile b 41 (firstEight src)).2.2
    change (d.pile 0).length ≤ (e.pile 0).length + 1 at ep
    omega
  have livee : e.stock ≠ [] := List.length_pos_iff.mp (by omega)
  have col : e.cols true 0 = [9] := by rw [ec,dc,Function.update_self]
  have have9 : e.hand true 2 = 10 := by rw [eh,dh 2 (by decide),w.nine]
  obtain ⟨fa,fs,_,fc,fh,_,_,fl⟩ := pickup e 43 2 10 ea have9 rfl
    (by rw [col]; rfl) pile el livee
  have livef : f.stock ≠ [] := by rw [fs];exact livee
  change e.actor = true at ea
  have lowf : Access low f := by
    have ok : legal e (takeZero 2) = true := by
      simp [legal,takeZero,ea,have9,show color 10 = 0 from rfl,col,
        show playable [9] 10 = true from rfl,List.length_pos_iff.mp pile]
    exact access_step e (takeZero 2) 43 lowe livee
      (by rw [resolve_fixed _ _ ok]; simp [takeZero])
  have gtiny : Tiny f := by
    intro k
    have he := unchanged_other e 43 (takeZero 2)
    rw [ea] at he
    have eq : f.cols false = e.cols false := he
    rw [eq]
    exact tiny k
  have guard : Shield 2 g := second_shield f r 44 fa lowf gtiny
  obtain ⟨ga,gs,gt,_,gc,gh,_⟩ := opponent f r 44 fa fl livef
  have lowg : Access low g := access_step f r 44 lowf livef (by intro _;rw [fa];exact lowf.hand _)
  change f.stock.length ≤ g.stock.length + 1 at gt
  change g.stock.length ≤ f.stock.length at gs
  rw [fs] at gt gs
  have liveg : g.stock ≠ [] := List.length_pos_iff.mp (by omega)
  have have10 : g.hand true 3 = 11 := by rw [gh,fh 3 (by decide),eh,dh 3 (by decide),w.ten]
  have done : g.cols true 0 = [10,9] := by rw [gc,fc,Function.update_self,col]
  obtain ⟨eq,limit,own,bound⟩ := place_last g ga have10 done lowg liveg (by omega) guard
  have gain : z.cols true = Function.update (b.cols true) 0 [11,10,9] := by
    refine eq.trans ?_
    rw [gc,fc,ec,dc,Function.update_idem,Function.update_idem]
  obtain ⟨other,columns⟩ := cleanup_with shield_defense 354 (by decide) s y z 354 le_rfl
    limit own bound
  have end_eq : play y (build 354) 2 s 358 d = play y (build 354) 2 s 354 z := by
    have ne {l : List Card} (h : l ≠ []) : l.isEmpty ≠ true := by simp [h]
    have second : go y (build 354) s 356 e = f := by
      unfold go chosen;rw [if_pos ea];rfl
    have third : go y (build 354) s 354 g = z := by
      unfold go chosen;rw [if_pos ga];rfl
    rw [unfold_play,if_neg (ne ld)]
    change play _ _ _ _ 357 e = _
    rw [unfold_play,if_neg (ne livee),second,unfold_play,if_neg (ne livef)]
    change play _ _ _ _ 355 g = _
    rw [unfold_play,if_neg (ne liveg),third]
  rw [end_eq]
  have his : points b false = 0 := by simp [points,w.empty,score]
  have mine : points (play y (build 354) 2 s 354 z) true - points b true = 7 := by
    unfold points
    rw [columns,gain,← Finset.sum_sub_distrib,Finset.sum_eq_single (0 : Color),
      Function.update_self,w.openable]
    · rfl
    · intro k _ hk;rw [Function.update_of_ne hk,sub_self]
    · simp
  unfold lead
  omega

def startEight (src : Color) : Plan := fun u =>
  if u.ply = 41 then firstEight src else build 354 u

theorem tail_agrees (src : Color) (s : Bool → Starts) (y : Plan) (b : Board)
    (n : ℕ) (hn : n ≤ 358) :
    play y (startEight src) 2 s n b = play y (build 354) 2 s n b := by
  induction n generalizing b with
  | zero => rfl
  | succ n ih =>
    rw [unfold_play,unfold_play]
    split
    · rfl
    rw [ih _ (by omega)]
    have ht : turn n ≠ 41 := turn_ne (show n < 358 by omega) (by decide)
    have h : chosen y (startEight src) s n b = chosen y (build 354) s n b := by
      unfold chosen
      split
      · simp only [startEight,view,if_neg ht]
      · rfl
    unfold go
    rw [h]

theorem start_guarantee (b : Board) (w : Window b) (src : Color)
    (available : b.pile src ≠ []) (lim : Access low b) (s : Bool → Starts) (y : Plan) :
    lead b + 7 ≤ result s 359 b (startEight src) y := by
  have hs : b.stock ≠ [] := by intro e;have h := w.stock;simp [e] at h
  have h : go y (startEight src) s 358 b = step b 2 41 (firstEight src) := by
    unfold go chosen
    rw [if_pos w.mover]
    rfl
  unfold result
  rw [unfold_play,if_neg (by simp [hs]),h,tail_agrees _ _ _ _ 358 le_rfl]
  exact after_eight b w src available lim s y

theorem held_once {i j : Plan} {ω : Chance} {n : ℕ} {b : Board}
    (h : Finish.Visit i j ω n b) {a d : Fin 8} (same : b.hand true a = b.hand true d) :
    a = d := by
  by_contra ne
  let w := fun c : Card => if c = b.hand true d then 1 else 0
  have hv : total w b = 1 := (visit_total w h).trans (by simp [w])
  have hle : handWorth w (b.hand true) ≤ 1 := by
    rw [total,handsWorth,Fintype.sum_bool] at hv
    omega
  have hs : ({a,d} : Finset (Fin 8)) ⊆ Finset.univ := Finset.subset_univ _
  have le : ∑ t ∈ ({a,d} : Finset (Fin 8)), w (b.hand true t) ≤ handWorth w (b.hand true) :=
    Finset.sum_le_sum_of_subset_of_nonneg hs (by intros; omega)
  rw [Finset.sum_pair ne] at le
  have ha : w (b.hand true a) = 1 := by simp [w,same]
  have hd : w (b.hand true d) = 1 := by simp [w]
  omega

theorem first_spec (m : Move) (h : legal four m = true ∧ m.source ≠ none ∧ m.place = true ∧
    rank (four.hand true m.slot) = 8) : ∃ j, m = firstEight j := by
  obtain ⟨legalM,source,place,rankM⟩ := h
  have w : Window four := Example.window 4 le_rfl
  have legalP := (Bool.and_eq_true_iff.mp legalM).1
  simp only [place,w.mover,Bool.not_true,Bool.false_or] at legalP
  have empty := Example.frozen 4 le_rfl _ _ legalP
  let c := four.hand true m.slot
  have color0 : color c = 0 := by
    have e : Example.cols 4 41 (color c) = [] := by
      rw [← (Example.row 4 41 le_rfl le_rfl).1]
      exact empty
    exact (by decide : ∀ k : Color, Example.cols 4 41 k = [] → k = 0) _ e
  have eq : c = 9 := by
    change rank c = 8 at rankM
    have cv := congrArg Fin.val color0
    change c.val/12 = 0 at cv
    apply Fin.ext
    change c.val = 9
    unfold rank at rankM
    split at rankM <;> omega
  have slot : m.slot = 1 := held_once (Example.reachable 4 41 le_rfl)
    (eq.trans w.eight.symm)
  obtain ⟨j,src⟩ := Option.ne_none_iff_exists'.mp source
  refine ⟨j,?_⟩
  cases m with
  | mk i p d =>
    change i = 1 at slot
    change p = true at place
    change d = some j at src
    rw [slot,place,src]
    rfl

end LostCities.OpenChoice
