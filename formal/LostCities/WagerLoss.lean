import LostCities.WagerStock

/-! The cost of playing a small pickup after three wagers in the eight-stock
endgame. All score comparisons are to the board before the first wager.
Lists in a column store the most recent card first. -/
noncomputable section
namespace LostCities.WagerStock
open LastTurn Counts Budget
open OpenChoice (locked)

/-- Conditional ceiling for the fourth placement following three wagers. -/
def fourthCap (r : ℕ) : ℤ := 76 + 4 * (r : ℤ)

theorem fourth_table : [2,3,4,5,6].map fourthCap = [84,88,92,96,100] ∧
    ∀ r : ℕ, fourthCap r = 100 - 4 * (6 - (r : ℤ)) := by
  exact ⟨by decide,by intro r; unfold fourthCap; omega⟩

private theorem four_cards {l : List Card} (h : l.length = 4) :
    ∃ a b c d, l = [d,c,b,a] := by
  match l with
  | [d,c,b,a] => exact ⟨a,b,c,d,rfl⟩
  | [] | [_] | [_,_] | [_,_,_] | _::_::_::_::_::_ => simp at h

/-- A column with fewer than eight cards scores at most 60. Reaching the
conditional ceiling requires the four highest remaining ranks. -/
theorem fourth_column {u v w r : Card} {l : List Card}
    (hu : rank u = 0) (hv : rank v = 0) (hw : rank w = 0)
    (lo : 2 ≤ rank r) (hi : rank r ≤ 6) (h : Ordered (l ++ [r,w,v,u]))
    (len : l.length ≤ 4) :
    let z := l ++ [r,w,v,u]
    score z ≤ fourthCap (rank r) ∧
    (score z = fourthCap (rank r) ↔ l.map rank = [10,9,8,7]) ∧
    (l.length < 4 → score z ≤ 60) := by
  dsimp only
  by_cases small : l.length < 4
  · have short : (l ++ [r,w,v,u]).length ≤ 7 := by simp; omega
    have le := column_ceiling h (by omega)
    have tab : ∀ i : Fin 8, ceiling i.val ≤ 60 := by decide
    have top : score (l ++ [r,w,v,u]) ≤ 60 := le.trans (tab ⟨_,by omega⟩)
    have bad : l.map rank ≠ [10,9,8,7] := by
      intro eq
      have := congrArg List.length eq
      simp at this
      omega
    unfold fourthCap
    exact ⟨by omega,iff_of_false (by omega) bad,fun _ => top⟩
  obtain ⟨a,b,c,d,rfl⟩ := four_cards (show l.length = 4 by omega)
  have hd := OpenChoice.rank_le d
  simp only [List.cons_append,List.nil_append] at h ⊢
  have ha := h.2.2.2.1
  have hb := h.2.2.1
  have hc := h.2.1
  have he := h.1
  simp only [playable,Bool.or_eq_true,beq_iff_eq,decide_eq_true_eq] at ha hb hc he
  have a0 : rank a ≠ 0 := by omega
  have b0 : rank b ≠ 0 := by omega
  have c0 : rank c ≠ 0 := by omega
  have d0 : rank d ≠ 0 := by omega
  have r0 : rank r ≠ 0 := by omega
  simp [score,fourthCap,a0,b0,c0,d0,r0,hu,hv,hw]
  omega

/-- With eight turns and blocked old columns, splitting play over at
least two new colors scores at most 50, even with arbitrary card draws. -/
theorem split_eight (x y : Plan) (s : Bool → Starts) (p : Bool) (n : ℕ) (b : Board)
    (h : ∀ k, locked (b.cols p k)) (ht : plays x y 2 s p n b ≤ 8)
    (split : opened b p + 2 ≤ opened (play x y 2 s n b) p) :
    points (play x y 2 s n b) p ≤ points b p + 50 := by
  have bound := total_ceiling x y 2 s p n b 6 (by decide) (by omega)
  have eq := FourStock.locked_net x y s p n b h
  dsimp only at bound eq
  have cap : ∀ i : Fin 6, 2 ≤ i.val → allowance i.val 6 ≤ 50 := by decide
  have five := opened_le_five (play x y 2 s n b) p
  have le := cap ⟨opened (play x y 2 s n b) p - opened b p,by omega⟩ (by dsimp; omega)
  dsimp only at le
  omega

/-- Score cap for an entire play with the specified four-card start.
In case of equality, no other expedition was opened and the four
subsequent placements were exactly 7, 8, 9 and 10 in this color. -/
theorem fourth_gain (x y : Plan) (s : Bool → Starts) (p : Bool) (n : ℕ) (b : Board)
    (h : ∀ k, locked (b.cols p k)) (ht : plays x y 2 s p n b ≤ 8)
    (k : Color) (empty : b.cols p k = []) (u v w r : Card) (l : List Card)
    (hu : rank u = 0) (hv : rank v = 0) (hw : rank w = 0)
    (lo : 2 ≤ rank r) (hi : rank r ≤ 6)
    (start : (play x y 2 s n b).cols p k = l ++ [r,w,v,u]) :
    let z := play x y 2 s n b
    points z p ≤ points b p + fourthCap (rank r) ∧
    (points z p = points b p + fourthCap (rank r) ↔
      opened z p = opened b p + 1 ∧ l.map rank = [10,9,8,7]) := by
  let z := play x y 2 s n b
  have count := count_difference x y 2 s p n b
  have budget := card_budget x y 2 s p n b
  have gain := FourStock.locked_net x y s p n b h
  dsimp only at count budget gain ⊢
  by_cases split : opened b p + 2 ≤ opened (play x y 2 s n b) p
  · have le := split_eight x y s p n b h ht split
    unfold fourthCap
    omega
  have nonempty : z.cols p k ≠ [] := by unfold z; rw [start]; simp
  have held : fresh b z p k = l ++ [r,w,v,u] := by simp [fresh,empty,z,start]
  have pos : active (fresh b z p k) ≤ tally active b z p :=
    Finset.single_le_sum (f := fun i => active (fresh b z p i))
      (fun _ _ => Nat.zero_le _) (Finset.mem_univ k)
  rw [held] at pos
  have activeOne : active (l ++ [r,w,v,u]) = 1 := by simp [active]
  rw [activeOne] at pos
  have len : (fresh b z p k).length ≤ tally List.length b z p :=
    Finset.single_le_sum (f := fun i => (fresh b z p i).length)
      (fun _ _ => Nat.zero_le _) (Finset.mem_univ k)
  rw [held,List.length_append] at len
  have ordered := fresh_ordered x y 2 s p n b k
  unfold z at *
  rw [held] at ordered
  rw [single_fresh_score b _ p k empty nonempty (by omega),start] at gain
  obtain ⟨upper',eq,_⟩ := fourth_column hu hv hw lo hi ordered
    (by simp only [List.length_cons,List.length_nil] at len; omega)
  rw [← eq]
  omega

/-- A prefix of the same play, counting down the remaining plies. -/
inductive During (x y : Plan) (s : Bool → Starts) (n : ℕ) (b : Board) : ℕ → Board → Prop
  | initial : During x y s n b n b
  | next {t : ℕ} {d : Board} (prior : During x y s n b (t+1) d) (live : d.stock ≠ []) :
      During x y s n b t (go x y s t d)

theorem During.finish {x y : Plan} {s : Bool → Starts} {n t : ℕ} {b d : Board}
    (run : During x y s n b t d) : play x y 2 s n b = play x y 2 s t d := by
  induction run with
  | initial => rfl
  | next _ live ih => rw [ih,unfold_play,if_neg (by simp [live])]

/-- If a player reaches the specified fourth card against a stock-drawing
opponent, no continuation within this play can recover the missing points.
The bound concerns total own points relative to the original board. -/
theorem racing_fourth (x y : Plan) (s : Bool → Starts) (p : Bool) (n : ℕ) (b : Board)
    (hd : b.stock.length = 8) (h : ∀ k, locked (b.cols p k)) (race : Racing p x y)
    (k : Color) (empty : b.cols p k = []) (t : ℕ) (d : Board)
    (run : During x y s n b t d) (u v w r : Card)
    (hu : rank u = 0) (hv : rank v = 0) (hw : rank w = 0)
    (lo : 2 ≤ rank r) (hi : rank r ≤ 6) (atFour : d.cols p k = [r,w,v,u]) :
    let z := play x y 2 s n b
    points z p ≤ points b p + 100 - 4 * (6 - (rank r : ℤ)) ∧
    (points z p = points b p + 100 - 4 * (6 - (rank r : ℤ)) →
      opened z p = opened b p + 1 ∧
      (z.cols p k).map rank = [10,9,8,7,rank r,0,0,0]) := by
  have clock := race_clock x y 2 s p n b race (by intro e; simp [e] at hd)
  obtain ⟨l,eq⟩ := extension_suffix (FourStock.extension x y s p t d k)
  rw [← run.finish,atFour] at eq
  obtain ⟨le,tight⟩ := fourth_gain x y s p n b h (by omega) k empty u v w r l hu hv hw lo hi eq
  dsimp only
  rw [fourth_table.2] at le tight
  refine ⟨by omega,fun same => ?_⟩
  obtain ⟨one,after⟩ := tight.mp (by omega)
  exact ⟨one,by simp [eq,after,hu,hv,hw]⟩

end LostCities.WagerStock
