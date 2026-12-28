import LostCities.Block
import Mathlib.Data.Finset.Sort

/-! Given any pool of 29 cards, there is an opponent and a first-round
shuffle under which all opposing expedition cards belong to that pool.
The same construction works in every round for pools of 30 to 52 cards,
with either player starting. -/
namespace LostCities.Isolation
open Denial

private theorem playable_up (c d : Card) (lt : c < d) (same : color c = color d) :
    rank c = 0 ∨ rank c < rank d := by
  have q : c.val / 12 = d.val / 12 := congrArg Fin.val same
  change c.val < d.val at lt
  have lt' : c.val % 12 < d.val % 12 := by omega
  unfold rank
  split_ifs <;> omega

private theorem order_ready (A : Finset Card) (cols : Color → List Card)
    (c : Card) (l : List Card) (seq : (c::l).Pairwise (· < ·)) (bad : ∀ d ∈ c::l, d ∉ A)
    (col : ∀ j, ∀ z ∈ cols j, z < c ∧ color z = j) :
    Ready A cols c l := by
  induction l generalizing cols c with
  | nil =>
    rw [Ready]
    intro _
    cases eq : cols (color c) with
    | nil => rfl
    | cons z zs =>
      obtain ⟨lt,same⟩ := col (color c) z (by simp [eq])
      simpa [playable] using playable_up z c lt same
  | cons d ds ih =>
    obtain ⟨smaller,tail⟩ := List.pairwise_cons.mp seq
    rw [Ready]
    have lt := smaller d (by simp)
    refine ⟨bad c (by simp),?_,ih _ d tail (fun x hx => bad x (List.mem_cons_of_mem _ hx)) ?_⟩
    · cases eq : cols (color c) with
      | nil => rfl
      | cons z zs =>
        obtain ⟨lt',same⟩ := col (color c) z (by simp [eq])
        simpa [playable] using playable_up z c lt' same
    · intro j z hz
      rw [Function.update_apply] at hz
      split at hz
      · rename_i e
        subst j
        rcases List.mem_cons.mp hz with rfl|hz
        · exact ⟨lt,rfl⟩
        · obtain ⟨le,eq⟩ := col _ _ hz
          exact ⟨le.trans lt,eq⟩
      · obtain ⟨le,eq⟩ := col _ _ hz
        exact ⟨le.trans lt,eq⟩

private theorem arrange (u v w z : List Card) :
    ((u ++ v) ++ (w ++ z)).Perm ((u ++ w) ++ (v ++ z)) := by
  have eq : ((v ++ w) ++ z).Perm ((w ++ v) ++ z) :=
    List.perm_append_comm.append_right _
  simpa only [List.append_assoc] using eq.append_left u

private theorem hand_mem (d : Deal) (u v w : List Card)
    (h : List.ofFn d = (u ++ v) ++ w) (hu : u.length = 8) (hv : v.length = 8)
    (p : Bool) (i : Fin 8) : initialHand d p i ∈ (if p then v else u) := by
  let f := fun j : Fin 8 => d ⟨j.val + (if p then 8 else 0),by split <;> omega⟩
  have mem : initialHand d p i ∈ (List.ofFn f).mergeSort := List.getElem_mem _
  rw [List.mem_mergeSort,List.mem_ofFn] at mem
  obtain ⟨j,hj⟩ := mem
  have hj' : j.val + (if p then 8 else 0) < (u ++ v).length := by
    simp only [List.length_append,hu,hv]
    split <;> omega
  have eq : f j = (u ++ v)[j.val + (if p then 8 else 0)] := by
    have hidx : j.val + (if p then 8 else 0) < (List.ofFn d).length := by
      rw [List.length_ofFn]; split <;> omega
    have x : f j = (List.ofFn d)[j.val + (if p then 8 else 0)] := by
      rw [List.getElem_ofFn]
    rw [x]
    simp only [h,List.getElem_append_left hj']
  rw [← hj,eq]
  cases p
  · rw [List.getElem_append_left (by simp [hu])]
    exact List.getElem_mem _
  · rw [List.getElem_append_right (by simp [hu])]
    exact List.getElem_mem _

private def high (A : Finset Card) := Aᶜ.sort (· ≤ ·)
private def low (A : Finset Card) := A.sort (· ≤ ·)

private theorem layout (A : Finset Card) :
    ∃ d : Deal,
    List.ofFn d = ((high A).take 8 ++ (low A).take 8) ++ ((high A).drop 8 ++ (low A).drop 8) := by
  have nd : (high A ++ low A).Nodup := by
    apply List.Nodup.append (Finset.sort_nodup _ _) (Finset.sort_nodup _ _)
    rw [List.disjoint_left]
    simp
  have pr := arrange ((high A).take 8) ((low A).take 8) ((high A).drop 8) ((low A).drop 8)
  rw [List.take_append_drop,List.take_append_drop] at pr
  apply as_deal _ (pr.symm.nodup nd)
  rw [pr.length_eq]
  simp [high,low,Card]

private theorem prepared (A : Finset Card) (first : Bool) (past : Bool → History)
    (hlo : 29 ≤ A.card) (hhi : A.card ≤ 52) (hstart : first = true → 30 ≤ A.card) :
    ∃ d : Deal, Lock A (deal d first past) ((high A).drop 8) ((low A).drop 8) ∧
      (deal d first past).stock = (high A).drop 8 ++ (low A).drop 8 := by
  obtain ⟨d,h⟩ := layout A
  have n : (high A).length = 60 - A.card := by simp [high,Finset.card_compl,Card]
  have m : (low A).length = A.card := by simp [low]
  have h1 : ((high A).take 8).length = 8 := by simp [n]; omega
  have h2 : ((low A).take 8).length = 8 := by simp [m]; omega
  have h3 : ((high A).take 8 ++ (low A).take 8).length = 16 := by rw [List.length_append,h1,h2]
  have mem := hand_mem d _ _ _ h h1 h2
  refine ⟨d,⟨?_,?_,?_,?_,?_,?_⟩,?_⟩
  · intro j c hc; exact False.elim (List.not_mem_nil hc)
  · intro i
    exact (Finset.mem_sort _).mp (List.take_subset 8 (low A) (mem true i))
  · intro j c hc; exact False.elim (List.not_mem_nil hc)
  · intro c hc
    exact (Finset.mem_sort _).mp (List.drop_subset 8 (low A) hc)
  · let c := initialHand d false 0
    have mc : c ∈ (high A).take 8 := mem false 0
    have lt : (high A).Pairwise (· < ·) := (Finset.sortedLT_sort _).pairwise
    have seq : ((high A).take 8 ++ (high A).drop 8).Pairwise (· < ·) := by
      rw [List.take_append_drop]; exact lt
    obtain ⟨_,tail,before⟩ := List.pairwise_append.mp seq
    apply order_ready A _ c _ (List.pairwise_cons.mpr ⟨before c mc,tail⟩)
    · intro z hz
      have old : z ∈ high A := by
        rcases List.mem_cons.mp hz with rfl|hz
        · exact List.take_subset 8 _ mc
        · exact List.drop_subset 8 _ hz
      exact Finset.mem_compl.mp ((Finset.mem_sort _).mp old)
    · intro j z hz; exact False.elim (List.not_mem_nil hz)
  · simp only [List.length_drop,n,m,deal]
    split
    · rename_i hfirst
      have := hstart hfirst
      omega
    · omega
  · change (List.ofFn d).drop 16 = _
    rw [h,← h3,List.drop_left]

/-- The pool may contain any subset of cards of the indicated size.
For a 29-card pool, the blocker must lead. For 30 or more either seat can lead. -/
theorem restrict (A : Finset Card) (y : Plan) (s : MatchState) (r : Round)
    (hlo : 29 ≤ A.card) (hhi : A.card ≤ 52)
    (hstart : s.margin < 0 → 30 ≤ A.card) :
    ∃ d : Deal, ∀ ω : Chance, ω r = (d,false) →
      Contained A ((roundEnd (block A) y ω s r).cols true) := by
  let p := if s.margin = 0 then false else decide (s.margin < 0)
  have lead : p = true → 30 ≤ A.card := by
    unfold p
    split
    · simp
    · exact fun hp => hstart (of_decide_eq_true hp)
  obtain ⟨e,lock,stock⟩ := prepared A p s.past hlo hhi lead
  let starts := fun q => Function.update (s.starts q) r (some ((deal e p s.past).hand q))
  obtain ⟨l,hp,miss⟩ := deny A (r := r) y starts 400 lock (by rw [stock])
  obtain ⟨d,hd⟩ := real_deal e l hp
  refine ⟨d,fun ω h => ?_⟩
  simp only [roundEnd,h,hd]
  exact miss

end LostCities.Isolation
