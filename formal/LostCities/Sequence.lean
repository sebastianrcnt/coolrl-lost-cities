import LostCities.Public
import LostCities.Budget
import LostCities.Profit

/-! How many placements of cards already in hand are safe to plan for?
A sufficient condition uses only the stock length, total pile size and
remaining clock. The opponent may deplete any pile on any turn. -/
noncomputable section
open scoped Classical
namespace LostCities.Sequence
open LastTurn Finish

def piles (b : Board) := ∑ k, (b.pile k).length
def supply (b : Board) := b.stock.length + piles b

private theorem tail_bound (P Q : Color → List Card) (k : Color)
    (q : ∀ j, (P j).length ≤ (Q j).length) :
    ∑ j, (P j).length ≤ (∑ j, (Function.update Q k (P k).tail j).length) + 1 := by
  have e : ∑ j : Color, (if j = k then 1 else 0 : ℕ) = 1 := by simp
  rw [← e,← Finset.sum_add_distrib]
  apply Finset.sum_le_sum
  intro j _
  by_cases hj : j = k
  · subst j; simp; omega
  · simpa [hj] using q j

theorem resources (b : Board) (t : Ply) (m : Move) :
    b.stock.length ≤ (step b 2 t m).stock.length + 1 ∧
    supply b ≤ supply (step b 2 t m) + 1 := by
  let a := resolve b m
  let k := color (b.hand b.actor a.slot)
  let p := if a.place then b.pile else
    Function.update b.pile k (b.hand b.actor a.slot :: b.pile k)
  have bigger (j : Color) : (b.pile j).length ≤ (p j).length := by
    unfold p
    split
    · exact le_rfl
    by_cases hj : j = k
    · subst j; simp
    · simp [hj]
  have hp : piles b ≤ ∑ j, (p j).length := Finset.sum_le_sum (fun j _ => bigger j)
  cases h : (resolve b m).source with
  | none =>
    have d : (step b 2 t m).stock = b.stock.tail := by simp [step,h,drawFrom]
    have u : (step b 2 t m).pile = p := by simp only [step,h]; rfl
    unfold supply
    have pe : piles (step b 2 t m) = ∑ j, (p j).length := by unfold piles; rw [u]
    rw [d,pe,List.length_tail]
    omega
  | some j =>
    have d : (step b 2 t m).stock = b.stock := by simp [step,h]
    have u : (step b 2 t m).pile = Function.update p j (b.pile j).tail := by
      simp only [step,h,drawFrom]; rfl
    have pe : piles b ≤ piles (step b 2 t m) + 1 := by
      unfold piles
      rw [u]
      exact tail_bound _ _ j bigger
    unfold supply
    rw [d]
    omega

def pickup (b : Board) : Option Color :=
  if h : ∃ j, b.pile j ≠ [] then some (Classical.choose h) else none

def draw (b : Board) (r : ℕ) : Option Color :=
  if b.stock.length ≤ r+1 ∧ 0 < r then pickup b else none

def put (i : Info) (j : Fin 8) (r : ℕ) : Move := ⟨j,true,draw (proxy i) r⟩

private theorem pickup_spec (b : Board) (s : Bool → Starts) (n : ℕ)
    (hc : Consistent b (turn n).val) :
    match pickup (proxy (view b s n)) with
    | some k => b.pile k ≠ []
    | none => piles b = 0 := by
  have h := (same b s n hc).2.2.2.1
  unfold pickup
  by_cases hp : ∃ j, (proxy (view b s n)).pile j ≠ []
  · rw [dif_pos hp]
    rw [← h]
    exact Classical.choose_spec hp
  · rw [dif_neg hp]
    push Not at hp
    unfold piles
    rw [← h]
    simp [hp]

abbrev Script := List (Fin 8 × Card)

/-- Each slot must be reserved until used. The score calculation uses
the entire pre-existing column, including wagers and length bonuses. -/
inductive Ready : Hand → (Color → List Card) → Script → (Color → List Card) → Prop
  | nil (h : Hand) (e : Color → List Card) : Ready h e [] e
  | cons {h e i c tail final}
    (inHand : h i = c) (ok : playable (e (color c)) c = true)
    (unused : ∀ a ∈ tail, a.1 ≠ i)
    (next : Ready h (Profit.addCard e c) tail final) :
    Ready h e ((i,c)::tail) final

theorem transfer {h e l z} (r : Ready h e l z) (g : Hand)
    (eq : ∀ a ∈ l, g a.1 = h a.1) : Ready g e l z := by
  induction r with
  | nil => exact .nil _ _
  | @cons e i c tail final inHand ok unused next ih =>
    exact .cons ((eq (i,c) (by simp)).trans inHand) ok unused
      (ih (fun a ha => eq a (List.mem_cons_of_mem _ ha)))

def line : ℕ → Script → Plan
  | _, [] => fun _ => dump 0
  | t, (i,_)::tail => fun u =>
    if u.ply.val = t then put u i tail.length else line (t+2) tail u

def Follows (x : Plan) : ℕ → Script → Prop
  | t, [] => ∀ u, t ≤ u.ply.val → x u = dump 0
  | t, (i,_)::tail =>
    (∀ u, u.ply.val = t → x u = put u i tail.length) ∧ Follows x (t+2) tail

theorem follows (x : Plan) (t : ℕ) (l : Script)
    (h : ∀ u, t ≤ u.ply.val → x u = line t l u) : Follows x t l := by
  induction l generalizing t with
  | nil => exact h
  | cons a l ih =>
    obtain ⟨i,c⟩ := a
    constructor
    · intro u hu
      rw [h _ hu.ge]
      simp only [line,hu,↓reduceIte]
    · apply ih
      intro u hu
      rw [h _ (by omega)]
      simp only [line,if_neg (show u.ply.val ≠ t by omega)]

private theorem quiet (p : Bool) (x y : Plan) (s : Bool → Starts) (n : ℕ) (b : Board)
    (hn : n ≤ 400) (h : Follows (if p then y else x) (400-n) []) :
    (play x y 2 s n b).cols p = b.cols p := by
  induction n generalizing b with
  | zero => rfl
  | succ n ih =>
    rw [unfold_play]
    split
    · rfl
    rw [ih _ (by omega) (fun u hu => h u (by omega))]
    unfold go chosen
    by_cases ha : b.actor = p
    · rw [ha,h _ (by change 400-(n+1) ≤ (turn n).val; simp only [turn]; omega),discard_cols]
    · have e : p = !b.actor := by cases a : b.actor <;> cases p <;> simp_all
      rw [e,Counts.unchanged_other]

private theorem move (b : Board) (s : Bool → Starts) (n : ℕ)
    (hc : Consistent b (turn n).val) (p : Bool) (ha : b.actor = p)
    (i : Fin 8) (c : Card) (hh : b.hand p i = c)
    (hp : playable (b.cols p (color c)) c = true)
    (r : ℕ) (stock : r+1 ≤ b.stock.length) (total : 2*r+1 ≤ supply b) :
    let m := put (view b s n) i r
    let d := step b 2 (turn n) m
    legal b m = true ∧ d.actor ≠ p ∧ d.cols p = Profit.addCard (b.cols p) c ∧
    (∀ j, j ≠ i → d.hand p j = b.hand p j) ∧ (r > 0 → r+1 ≤ d.stock.length) := by
  let m := put (view b s n) i r
  have live : b.stock ≠ [] := List.length_pos_iff.mp (by omega)
  have spec := pickup_spec b s n hc
  have eq := (same b s n hc).2.2.2.2
  have draw_spec : match draw (proxy (view b s n)) r with
    | some k => b.pile k ≠ []
    | none => piles b = 0 ∨ r+1 < b.stock.length ∨ r = 0 := by
    unfold draw
    by_cases hit : (proxy (view b s n)).stock.length ≤ r+1 ∧ 0 < r
    · rw [if_pos hit]
      cases h : pickup (proxy (view b s n)) <;> rw [h] at spec
      · exact .inl spec
      · exact spec
    · rw [if_neg hit]; simp only; omega
  have ok : legal b m = true := by
    unfold legal
    simp only [ha,m,put,hh,hp]
    cases he : draw (proxy (view b s n)) r with
    | some k => rw [he] at draw_spec; simp [show b.pile k ≠ [] from draw_spec]
    | none => simp [live]
  dsimp only
  have ok' : legal b (put (view b s n) i r) = true := ok
  refine ⟨ok,?_,?_,?_,?_⟩
  · simp [step,ha]
  · simp only [step,resolve_fixed b _ ok',ha]
    simp only [put,hh,Profit.addCard,↓reduceIte,Function.update_self]
  · intro j hj
    simp only [step,resolve_fixed b _ ok',ha,Function.update_self]
    simp [put,hj]
  · intro hr
    simp only [step,resolve_fixed b _ ok']
    simp only [put,drawFrom]
    cases he : draw (proxy (view b s n)) r with
    | some k => exact stock
    | none =>
      rw [he] at draw_spec
      change piles b = 0 ∨ r+1 < b.stock.length ∨ r = 0 at draw_spec
      rw [supply] at total
      simp; omega

private theorem reply (d : Board) (p : Bool) (ha : d.actor ≠ p) (m : Move) (t : Ply) :
    (step d 2 t m).actor = p ∧ (step d 2 t m).cols p = d.cols p ∧
      (step d 2 t m).hand p = d.hand p := by
  refine ⟨?_,?_,?_⟩
  · change (!d.actor) = p; cases h : d.actor <;> cases p <;> simp_all
  · simp only [step]; split <;> simp [Function.update_of_ne (Ne.symm ha)]
  · simp only [step,Function.update_of_ne (Ne.symm ha)]

theorem finish_script (p : Bool) (x y : Plan) (s : Bool → Starts) (l : Script) (n : ℕ)
    (b : Board) (z : Color → List Card) (hn : n ≤ 400) (ha : b.actor = p)
    (hc : Consistent b (400-n)) (ready : Ready (b.hand p) (b.cols p) l z)
    (intent : Follows (if p then y else x) (400-n) l)
    (deck : l.length ≤ b.stock.length) (total : 2*l.length ≤ supply b + 1)
    (clock : 2*l.length ≤ n+1) : (play x y 2 s n b).cols p = z := by
  induction l generalizing n b with
  | nil =>
    cases ready
    exact quiet p x y s n b hn intent
  | cons a l ih =>
    obtain ⟨i,c⟩ := a
    cases ready with
    | cons hh hp fresh tail =>
      simp only [List.length_cons] at deck total clock
      obtain ⟨use,later⟩ := intent
      cases n with
      | zero => omega
      | succ n =>
        have ht : (turn n).val = 400-(n+1) := by simp only [turn]; omega
        rw [← ht] at hc
        have live : b.stock ≠ [] := List.length_pos_iff.mp (by omega)
        have hm : chosen x y s n b = put (view b s n) i l.length := by
          unfold chosen; rw [ha]; exact use _ ht
        let m := put (view b s n) i l.length
        let d := step b 2 (turn n) m
        obtain ⟨_,da,dc,dh,ds⟩ := move b s n hc p ha i c hh hp l.length deck (by omega)
        have hr : Ready (d.hand p) (d.cols p) l z := by
          rw [show d.cols p = _ from dc]
          exact transfer tail _ (fun a ha => dh _ (fresh a ha))
        rw [unfold_play,if_neg (by simp [live]),go,hm]
        change (play x y 2 s n d).cols p = z
        have ended (e : l.length = 0) : d.cols p = z := by
          have he := List.length_eq_zero_iff.mp e
          subst l; cases hr; rfl
        cases n with
        | zero => exact ended (by omega)
        | succ n =>
          have hstock (h : 0 < l.length) : l.length + 1 ≤ d.stock.length := ds h
          rw [unfold_play]
          split
          · rename_i dead
            have he : d.stock.length = 0 := List.isEmpty_iff_length_eq_zero.mp dead
            exact ended (by by_contra! bad; have := hstock (by omega); omega)
          let e := go x y s n d
          obtain ⟨ea,ec,eh⟩ := reply d p da (chosen x y s n d) (turn n)
          have he : Ready (e.hand p) (e.cols p) l z := by
            rw [show e.hand p = _ from eh,show e.cols p = _ from ec]
            exact hr
          have supply1 : supply b ≤ supply d + 1 := (resources b _ m).2
          have supply2 : d.stock.length ≤ e.stock.length + 1 ∧ supply d ≤ supply e + 1 :=
            resources d _ _
          refine ih n e (by omega) ea ?_ he ?_ ?_ (by omega) (by omega)
          · have hd : Consistent d (turn n).val := by
              rw [show (turn n).val = (turn (n+1)).val+1 by simp only [turn]; omega]
              exact next b _ _ hc
            rw [show 400-n = (turn n).val+1 by simp only [turn]; omega]
            exact next d _ _ hd
          · rw [show 400-n = 400-(n+1+1)+2 by omega]; exact later
          · by_cases pos : 0 < l.length
            · have := hstock pos; omega
            · omega


theorem guarantee (p : Bool) (l : Script) (n : ℕ) :
    ∃ strategy : Plan, ∀ (x y : Plan) (s : Bool → Starts) (b : Board)
    (z : Color → List Card), (if p then y else x) = strategy →
    n ≤ 400 → b.actor = p → Consistent b (400-n) →
    Ready (b.hand p) (b.cols p) l z → l.length ≤ b.stock.length →
    2*l.length ≤ supply b + 1 → 2*l.length ≤ n+1 →
    (play x y 2 s n b).cols p = z := by
  refine ⟨line (400-n) l, ?_⟩
  intro x y s b z he hn ha hc hr hd ht hk
  apply finish_script p x y s l n b z hn ha hc hr _ hd ht hk
  rw [he]
  exact follows _ _ _ (fun _ _ => rfl)

/-- A general sufficient condition for six or seven extra points. The cards need
not come from any particular deal. This is own score, not score margin. -/
theorem three_score (p : Bool) (n : ℕ) (i j k : Fin 8) (a b c : Card)
    (ra : rank a = 7 ∨ rank a = 8) (rb : rank b = 9) (rc : rank c = 10)
    (cb : color b = color a) (cc : color c = color a) :
    ∃ strategy : Plan, Follows strategy (400-n) [(i,a),(j,b),(k,c)] ∧ ∀ (x y : Plan) (s : Bool → Starts) (d : Board),
    (if p then y else x) = strategy → n ≤ 400 → d.actor = p →
    Consistent d (400-n) → d.hand p i = a → d.hand p j = b → d.hand p k = c →
    d.cols p (color a) = [] → 3 ≤ d.stock.length → 5 ≤ supply d → 5 ≤ n →
    points (play x y 2 s n d) p = points d p + (if rank a = 8 then 7 else 6) := by
  let l : Script := [(i,a),(j,b),(k,c)]
  let plan := line (400-n) l
  have followsPlan : Follows plan (400-n) l := follows _ _ _ (fun _ _ => rfl)
  refine ⟨plan,followsPlan,?_⟩
  intro x y s d he hn ha hc hi hj hk empty hd ht hn'
  have ji : j ≠ i := by rintro rfl; rw [← hi] at ra; rw [← hj] at rb; omega
  have ki : k ≠ i := by rintro rfl; rw [← hi] at ra; rw [← hk] at rc; omega
  have kj : k ≠ j := by rintro rfl; rw [← hj] at rb; rw [← hk] at rc; omega
  let z := Profit.addCard (Profit.addCard (Profit.addCard (d.cols p) a) b) c
  have ready : Ready (d.hand p) (d.cols p) [(i,a),(j,b),(k,c)] z := by
    refine .cons hi (by simp [empty,playable]) (by simp [ji,ki]) ?_
    refine .cons hj (by unfold Profit.addCard; rw [cb]; rcases ra with ra|ra <;> simp [empty,playable,ra,rb]) (by simp [kj]) ?_
    exact .cons hk (by unfold Profit.addCard; rw [cc,cb]; simp [playable,rb,rc]) (by simp) (.nil _ _)
  have eq := finish_script p x y s _ n d z hn ha hc ready (by rw [he]; exact followsPlan) hd (by simp; omega) (by simp; omega)
  unfold points
  rw [eq]
  have term (u : Color) :
      score (z u) = score (d.cols p u) + (if u = color a then (if rank a = 8 then 7 else 6) else 0) := by
    by_cases hu : u = color a
    · subst u; unfold z Profit.addCard; rw [cc,cb]; rcases ra with ra|ra <;> simp [empty,score,ra,rb,rc]
    · unfold z Profit.addCard; rw [cc,cb]; simp [hu]
  simp_rw [term]
  simp [Finset.sum_add_distrib]

theorem three (p : Bool) (n : ℕ) (i j k : Fin 8) (a b c : Card)
    (ra : rank a = 8) (rb : rank b = 9) (rc : rank c = 10)
    (cb : color b = color a) (cc : color c = color a) :
    ∃ strategy : Plan, Follows strategy (400-n) [(i,a),(j,b),(k,c)] ∧ ∀ (x y : Plan) (s : Bool → Starts) (d : Board),
    (if p then y else x) = strategy → n ≤ 400 → d.actor = p →
    Consistent d (400-n) → d.hand p i = a → d.hand p j = b → d.hand p k = c →
    d.cols p (color a) = [] → 3 ≤ d.stock.length → 5 ≤ supply d → 5 ≤ n →
    points (play x y 2 s n d) p = points d p + 7 := by
  simpa only [ra,↓reduceIte] using three_score p n i j k a b c (.inr ra) rb rc cb cc

private theorem shrink (b : Board) (s : Bool → Starts) (n : ℕ) (a : Move)
    (hc : Consistent b (turn n).val) (l : Script) (x : Plan)
    (h : Follows x (turn n).val l) (hx : x (view b s n) = a) :
    (step b 2 (turn n) a).stock.length ≤ max l.length (b.stock.length - 1) ∧
    Follows x ((turn n).val+2) l.tail := by
  have deck (ha : a.source = none) :
      (step b 2 (turn n) a).stock.length = b.stock.length - 1 := by
    simp only [step,resolve]
    split <;> simp [ha,drawFrom]
  subst a
  cases l with
  | nil =>
    have h0 : x (view b s n) = dump 0 := h _ le_rfl
    exact ⟨(deck (by rw [h0]; rfl)).le.trans (le_max_right _ _),
      fun u hu => h u (by omega)⟩
  | cons v l =>
    obtain ⟨i,c⟩ := v
    refine ⟨?_,h.2⟩
    by_cases big : b.stock.length ≤ l.length + 1
    · simp only [step,drawFrom,List.length_cons]
      cases (resolve b (x (view b s n))).source <;> simp; omega
    · have eq := (same b s n hc).2.2.2.2
      refine (deck ?_).le.trans (le_max_right _ _)
      rw [h.1 _ rfl]
      simp [put,draw,eq,big]

theorem replies (p : Bool) (x y : Plan) (s : Bool → Starts)
    (n : ℕ) (b : Board) (hn : n ≤ 400) (hc : Consistent b (400-n)) (l : Script)
    (h : Follows (if p then y else x) (400-n + if b.actor = p then 0 else 1) l) :
    Budget.plays x y 2 s (!p) n b ≤
      if b.actor = p then max l.length (b.stock.length-1)
      else max (l.length+1) b.stock.length := by
  induction n generalizing b l with
  | zero => simp [Budget.plays]
  | succ n ih =>
    rw [Budget.plays]
    by_cases dead : b.stock.isEmpty = true
    · rw [if_pos dead]; exact Nat.zero_le _
    rw [if_neg dead]
    let m := chosen x y s n b
    let d := step b 2 (turn n) m
    change (if b.actor = !p then 1 else 0) + Budget.plays x y 2 s (!p) n d ≤ _
    have ht : (turn n).val = 400-(n+1) := by simp only [turn]; omega
    rw [← ht] at hc h
    have hd : Consistent d (400-n) := by
      rw [show 400-n = (turn n).val+1 by omega]
      exact next b _ _ hc
    have act : d.actor = !b.actor := rfl
    by_cases ha : b.actor = p
    · have da : d.actor ≠ p := by rw [act,ha]; simp
      rw [if_pos ha,Nat.add_zero] at h
      obtain ⟨bd,tail⟩ := shrink b s n m hc l _ h (by unfold m chosen; rw [ha])
      have rest := ih d (by omega) hd l.tail (by
        rw [if_neg da,show 400-n+1 = (turn n).val+2 by omega]; exact tail)
      rw [if_neg da,List.length_tail] at rest
      rw [if_pos ha,if_neg (show b.actor ≠ !p by rw [ha]; simp),zero_add]
      by_cases alive : d.stock.isEmpty = true
      · cases n <;> simp [Budget.plays,alive]
      have live : d.stock ≠ [] := by simpa using alive
      have pos := List.length_pos_iff.mpr live
      change d.stock.length ≤ _ at bd
      omega
    · have da : d.actor = p := by rw [act]; cases p <;> simp_all
      rw [if_neg ha] at h
      have rest := ih d (by omega) hd l (by
        rw [if_pos da,Nat.add_zero,show 400-n = (turn n).val+1 by omega]; exact h)
      rw [if_pos da] at rest
      rw [if_neg ha]
      have le : d.stock.length ≤ b.stock.length := by
        simp only [d,step,drawFrom]
        cases (resolve b m).source <;> simp
      have live : b.stock ≠ [] := by simpa using dead
      have pos := List.length_pos_iff.mpr live
      split <;> omega

end LostCities.Sequence
