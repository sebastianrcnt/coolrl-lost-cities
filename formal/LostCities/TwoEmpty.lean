import LostCities.Budget
import LostCities.TwoStock

/-! At stock size two, no current expedition means no recovery in time
against an opponent who always takes stock. The same replying plan closes
efficiently when offered stock size one. This permits a maximin result with
arbitrary draw sources, rather than just the stock-drawing branch. -/
noncomputable section
open scoped Classical
namespace LostCities.Budget
open LastTurn Counts Finish

theorem select_stock (i : Info) : (select i).source = none := by
  rw [select]
  split
  · rename_i h
    exact (Classical.choose_spec (best_exists _ h)).2.1
  · rfl

theorem select_races {p : Bool} {x y : Plan} (opp : (if !p then y else x) = select) :
    Racing p x y := by
  intro i ne
  have hi : i.seat = !p := by cases p <;> cases h : i.seat <;> simp [h] at ne ⊢
  rw [hi,opp]
  exact select_stock _

private theorem other_points (b : Board) (r : Round) (t : Ply) (a : Move) (p : Bool)
    (hp : b.actor ≠ p) : points (step b r t a) p = points b p := by
  simp only [step,points]
  split <;> simp [Function.update_of_ne (Ne.symm hp)]

theorem select_monotone (x y : Plan) (s : Bool → Starts) (p : Bool)
    (sel : (if p then y else x) = select) (n : ℕ) (b : Board) (hn : n ≤ 400)
    (hc : Consistent b (400-n)) :
    points b p ≤ points (play x y 2 s n b) p := by
  induction n generalizing b with
  | zero => exact le_rfl
  | succ n ih =>
    rw [unfold_play]
    split
    · exact le_rfl
    rename_i active
    have live : b.stock ≠ [] := by simpa using active
    have ht : (turn n).val = 400 - (n+1) := by simp only [turn]; omega
    rw [←ht] at hc
    apply le_trans _ (ih _ (by omega) ?_)
    · unfold go
      by_cases hp : b.actor = p
      · subst p
        have hm := (optimal b s n hc live).2.2 (discard default)
        have he := discard_zero b default
        have hh := gain_eq b (select (view b s n)) (turn n)
        unfold gain at he hh
        unfold chosen; rw [sel]
        omega
      · exact (other_points b _ _ _ _ hp).ge
    · rw [show 400 - n = (turn n).val + 1 by omega]
      exact next b _ _ hc

private theorem stock_ready (b : Board) (hs : b.stock.length = 2)
    (t : Ply) (a : Move) :
    (step b 2 t a).stock ≠ [] ∧ (step b 2 t a).stock.length ≤ 2 := by
  suffices h : (step b 2 t a).stock.length ∈ ([1,2] : List ℕ) by
    simp at h
    exact ⟨List.length_pos_iff.mp (by omega),by omega⟩
  simp only [step]
  cases hm : (resolve b a).source <;> simp [hm,drawFrom,hs]

/-- The actor cannot disturb the next seat's stock-draw score opportunities
by choosing a different discard pile. -/
private theorem preserve_gain (b : Board) (hs : b.stock.length = 2) (t : Ply)
    (a m : Move) (hm : m.source = none) :
    gain (step b 2 t a) m = gain (other b) m := by
  let d := step b 2 t a
  have hd : d.stock ≠ [] := (stock_ready b hs t a).1
  have hb : b.stock ≠ [] := by intro he; simp [he] at hs
  have ha : d.actor = !b.actor := rfl
  have hc : d.cols (!b.actor) = b.cols (!b.actor) := unchanged_other b t a
  have hh : d.hand (!b.actor) = b.hand (!b.actor) := by
    simp only [d,step]; cases b.actor <;> simp
  have hr : resolve d m = resolve (other b) m := by
    simp [resolve,legal,other,ha,hh,hc,hm,hd,hb]
  change gain d m = _
  rw [gain_eq d m 0,gain_eq (other b) m 0]
  have eq : (step d 2 0 m).cols d.actor = (step (other b) 2 0 m).cols (other b).actor := by
    simp only [step,hr,ha]
    split <;> simp only [Function.update_self,hh,hc,other]
  simp only [points,eq]
  rw [ha,hc]
  rfl

theorem first_gain (b : Board) (hs : b.stock.length = 2) (n : ℕ)
    (hn : n+1 < 400) (hc : Consistent b (turn (n+1)).val)
    (s : Bool → Starts) (x y : Plan) (sel : (if !b.actor then y else x) = select)
    (a m : Move) (hm : m.source = none) :
    let d := step b 2 (turn (n+1)) a
    points b (!b.actor) + gain (other b) m ≤ points (play x y 2 s (n+1) d) (!b.actor) := by
  let d := step b 2 (turn (n+1)) a
  have ha : d.actor = !b.actor := rfl
  have eq : points d d.actor = points b (!b.actor) := by
    rw [ha]; unfold points; rw [show d.cols (!b.actor) = b.cols (!b.actor)
      from unchanged_other b _ _]
  have live : d.stock ≠ [] := (stock_ready b hs _ a).1
  have ht : (turn (n+1)).val + 1 = (turn n).val := by simp only [turn]; omega
  have con : Consistent d (turn n).val := ht ▸ next b _ a hc
  have bot : (if d.actor then y else x) = select := sel
  have hbest := (optimal d s n con live).2.2 m
  have hz := gain_eq d (select (view d s n)) (turn n)
  have two : gain d m = gain (other b) m := preserve_gain b hs _ a m hm
  unfold gain at hz two
  change points b (!b.actor) + gain (other b) m ≤ points (play x y 2 s (n+1) d) d.actor
  rw [unfold_play,if_neg (by simp [live])]
  apply le_trans _ (select_monotone x y s d.actor bot n _ (by omega) ?_)
  · unfold go chosen
    rw [bot]
    unfold gain
    omega
  · rw [show 400 - n = (turn n).val + 1 by simp only [turn]; omega]
    exact next d _ _ con

theorem no_time (b : Board) (hs : b.stock.length = 2) (s : Bool → Starts)
    (x y : Plan) (sel : (if !b.actor then y else x) = select)
    (n : ℕ) (a : Move) (empty : opened b b.actor = 0) :
    let d := step b 2 (turn (n+1)) a
    let f := play x y 2 s (n+1) d
    points f b.actor + (opened f b.actor : ℤ) ≤ 0 := by
  let d := step b 2 (turn (n+1)) a
  obtain ⟨live,h2⟩ := stock_ready b hs (turn (n+1)) a
  have h₀ : Proper b b.actor := by
    intro k; rw [opened_zero b.actor b empty]; trivial
  have hb : b.stock ≠ [] := by intro he; simp [he] at hs
  have hd : Proper d b.actor := step_proper _ _ _ _ a hb h₀
  have hr := race_clock x y 2 s b.actor (n+1) d (select_races sel) live
  have ne : d.actor ≠ b.actor := by
    change (!b.actor) ≠ b.actor
    cases b.actor <;> decide
  rw [if_neg ne] at hr
  have h₁ : depth d b.actor ≤ depth b b.actor + 1 := step_depth b.actor b _ _ _
  have h₃ := growth x y 2 s b.actor (n+1) d
  have h₄ := depth_zero b.actor b empty
  apply tiny_score _ _ (proper_after x y 2 s b.actor (n+1) d hd)
  change d.stock.length ≤ 2 at h2
  omega

/-- The stock-closing defense limits every action. The loss is at least
one point per expedition opened, including any later openings. -/
theorem empty_upper (b : Board) (hs : b.stock.length = 2)
    (s : Bool → Starts) (c : ℤ) (n : ℕ) (hn : n+1 < 400)
    (hc : Consistent b (turn (n+1)).val) (empty : opened b b.actor = 0)
    (a : Move) (x : Plan) (m : Move) (hm : m.source = none) :
    let d := step b 2 (turn (n+1)) a
    duel b s c n a x select + (opened d b.actor : ℤ) ≤
      c + lead b.actor b - gain (other b) m := by
  let i := if b.actor then select else x
  let j := if b.actor then x else select
  let d := step b 2 (turn (n+1)) a
  let f := play i j 2 s (n+1) d
  have sel : (if !b.actor then j else i) = select := by
    unfold i j; cases b.actor <;> rfl
  have h₁ : points b (!b.actor) + gain (other b) m ≤ points f (!b.actor) :=
    first_gain b hs n hn hc s i j sel a m hm
  have h₂ : points f b.actor + (opened f b.actor : ℤ) ≤ 0 :=
    no_time b hs s i j sel n a empty
  have h₃ : tally active d f b.actor + opened d b.actor = opened f b.actor :=
    count_difference i j 2 s b.actor (n+1) d
  have := points_zero b.actor b empty
  change c + points f b.actor - points f (!b.actor) + (opened d b.actor : ℤ) ≤ _
  unfold lead
  omega

/-- Full branch, including arbitrary pile choices by either player.
Discard + draw stock secures v. A single public response caps every
continuation at v, or v minus at least one if the actor opens now. -/
theorem two_empty_certificate (b : Board) (hs : b.stock.length = 2)
    (s : Bool → Starts) (c : ℤ) (n : ℕ) (hn : n+1 < 400)
    (hc : Consistent b (turn (n+1)).val) (empty : opened b b.actor = 0) :
    ∃ v : ℤ, (∀ a, legal b (discard a) = true ∧
      ∀ y, v ≤ duel b s c n (discard a) stop y) ∧
      (∀ a x, duel b s c n a x select ≤ v) ∧
      ∀ a, opened b b.actor < opened (step b 2 (turn (n+1)) a) b.actor →
        ∀ x, duel b s c n a x select + 1 ≤ v := by
  have live : b.stock ≠ [] := by intro he; simp [he] at hs
  obtain ⟨m,hm⟩ := best_exists (other b) live
  refine ⟨c + lead b.actor b - gain (other b) m,?_,?_,?_⟩
  · intro a
    refine ⟨legal_discard b live a,fun y => ?_⟩
    have hd := discard_zero b a
    unfold gain at hd
    rw [←sub_eq_zero.mp hd]
    exact two_lower b hs s c n _ rfl hm y
  · intro a x
    have h := empty_upper b hs s c n hn hc empty a x m hm.2.1
    dsimp only at h; omega
  · intro a ho x
    have h := empty_upper b hs s c n hn hc empty a x m hm.2.1
    dsimp only at h; omega

end LostCities.Budget
