import LostCities.OpenConservation
import LostCities.ScoreRisk

/-! Fix the entire initial hand, then constrain the colors the player can
score on by changing only the opposing hand, opener and stock. The blocker
and the adverse shuffle use the same mechanism as Isolation.restrict. -/
namespace LostCities.SafeStart
open Denial Isolation OpenChoice

def group (A : Finset Card) (j : Color) := A.filter (fun c => color c = j)

theorem group_size (A : Finset Card) : A.card = ∑ j, (group A j).card :=
  Finset.card_eq_sum_card_fiberwise (fun _ _ => Finset.mem_univ _)

theorem group_full : ∀ j, (group Finset.univ j).card = 12 := by decide

theorem heavy_pair (H : Finset Card) (size : H.card = 8) :
    ∃ S : Finset Color, S.card = 2 ∧ ∀ j ∉ S, (group H j).card ≤ 2 := by
  let G := Finset.univ.filter (fun j => 3 ≤ (group H j).card)
  have bound : G.card ≤ 2 := by
    have h : ∑ j ∈ G, (3 : ℕ) ≤ ∑ j ∈ G, (group H j).card :=
      Finset.sum_le_sum (fun j hj => (Finset.mem_filter.mp hj).2)
    have u : ∑ j ∈ G, (group H j).card ≤ ∑ j, (group H j).card :=
      Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) (by intros;omega)
    rw [← group_size,size] at u
    rw [Finset.sum_const,smul_eq_mul] at h
    omega
  obtain ⟨S,sub,sz⟩ := Finset.exists_superset_card_eq bound (by decide)
  refine ⟨S,sz,fun j hj => ?_⟩
  by_contra! gt
  exact hj (sub (Finset.mem_filter.mpr ⟨Finset.mem_univ _,gt⟩))

theorem fill (H : Finset Card) (size : H.card = 8) (B : Color → Finset Card)
    (enough : 30 ≤ ∑ j, (B j).card) (hB : ∀ j, group H j ⊆ B j)
    (hU : ∀ j, B j ⊆ group Finset.univ j) :
    ∃ A : Finset Card, H ⊆ A ∧ A.card = 30 ∧ ∀ j, group A j ⊆ B j := by
  let A := Finset.univ.filter (fun c => c ∈ B (color c))
  have eq (j) : group A j = B j := by
    ext c
    simp only [group,A,Finset.mem_filter,Finset.mem_univ,true_and]
    constructor
    · rintro ⟨h,rfl⟩; exact h
    · intro h
      have he := (Finset.mem_filter.mp (hU j h)).2
      exact ⟨by rw [he]; exact h,he⟩
  have large : 30 ≤ A.card := by simpa only [group_size A,eq] using enough
  have inc : H ⊆ A := by
    intro c hc
    exact Finset.mem_filter.mpr ⟨Finset.mem_univ _,hB _ (Finset.mem_filter.mpr ⟨hc,rfl⟩)⟩
  obtain ⟨C,hc,cu,cs⟩ := Finset.exists_subsuperset_card_eq inc (by omega) large
  refine ⟨C,hc,cs,fun j => ?_⟩
  have sub : group C j ⊆ group A j := Finset.filter_subset_filter _ cu
  rw [eq] at sub
  exact sub

theorem spread (H : Finset Card) (size : H.card = 8) (N : Color → ℕ) (enough : 30 ≤ ∑ j, N j)
    (each : ∀ j, ∃ B, group H j ⊆ B ∧ B ⊆ group Finset.univ j ∧ B.card = N j) :
    ∃ A : Finset Card, H ⊆ A ∧ A.card = 30 ∧ ∀ j, (group A j).card ≤ N j := by
  choose B hB hU hC using each
  obtain ⟨A,hi,hs,sub⟩ := fill H size B (by simp only [hC]; exact enough) hB hU
  exact ⟨A,hi,hs,fun j => (Finset.card_le_card (sub j)).trans (hC j).le⟩

/-- Enlarge any eight cards to 30 cards, with at most eight per color. -/
theorem one_cap (H : Finset Card) (size : H.card = 8) :
    ∃ A : Finset Card, H ⊆ A ∧ A.card = 30 ∧ ∀ j, (group A j).card ≤ 8 := by
  apply spread H size (fun _ => 8) (by simp [Color])
  intro j
  apply Finset.exists_subsuperset_card_eq
  · exact Finset.filter_subset_filter _ (Finset.subset_univ H)
  · exact (Finset.card_le_card (Finset.filter_subset _ H)).trans size.le
  · rw [group_full];decide

/-- Two unrestricted colors. Each other color has at most two available
cards, so a third positive expedition is impossible. -/
theorem two_colors (H : Finset Card) (size : H.card = 8) :
    ∃ (A : Finset Card) (S : Finset Color), H ⊆ A ∧ A.card = 30 ∧ S.card = 2 ∧
      ∀ j ∉ S, (group A j).card ≤ 2 := by
  obtain ⟨S,sz,light⟩ := heavy_pair H size
  let N := fun j => if j ∈ S then 12 else 2
  have budget : 30 ≤ ∑ j, N j := by
    have cost (j : Color) : N j = 2 + (if j ∈ S then 10 else 0) := by
      unfold N; split <;> decide
    simp only [cost,Finset.sum_add_distrib,Finset.sum_const,smul_eq_mul]
    rw [← Finset.sum_filter]
    simp [Color,sz]
  have each (j : Color) :
      ∃ B, group H j ⊆ B ∧ B ⊆ group Finset.univ j ∧ B.card = N j := by
    have incl : group H j ⊆ group Finset.univ j := Finset.filter_subset_filter _
      (Finset.subset_univ H)
    by_cases hs : j ∈ S
    · exact ⟨_,incl,Finset.Subset.refl _,by simp [group_full,N,hs]⟩
    · unfold N; rw [if_neg hs]
      exact Finset.exists_subsuperset_card_eq incl (light j hs) (by rw [group_full]; decide)
  obtain ⟨A,ha,hs,hc⟩ := spread H size N budget each
  exact ⟨A,S,ha,hs,sz,fun j hj => by simpa only [N,if_neg hj] using hc j⟩

theorem raw_size (d : Deal) (p : Bool) : (raw d p).toFinset.card = 8 := by
  have h : (raw d p).Nodup := by
    apply List.nodup_ofFn.mpr
    intro i j h
    have e := congrArg Fin.val (d.injective h)
    apply Fin.ext
    simp at e
    exact e
  rw [List.toFinset_card_of_nodup h,raw,List.length_ofFn]

private theorem series (A : Finset Card) (cs : Color → List Card) (c : Card) (l : List Card)
    (lt : (c::l).Pairwise (· < ·)) (outside : ∀ d ∈ c::l, d ∉ A)
    (earlier : ∀ j, ∀ z ∈ cs j, z < c ∧ color z = j) :
    Ready A cs c l := by
  have ready (cs : Color → List Card) (c : Card)
      (earlier : ∀ j, ∀ z ∈ cs j, z < c ∧ color z = j) : playable (cs (color c)) c = true := by
      cases top : cs (color c) with
      | nil => rfl
      | cons a as =>
        obtain ⟨low,eq⟩ := earlier (color c) a (by simp [top])
        have q : a.val / 12 = c.val / 12 := congrArg Fin.val eq
        change a.val < c.val at low
        have r : a.val % 12 < c.val % 12 := by omega
        simp [playable,rank]; split_ifs <;> omega
  induction l generalizing c cs with
  | nil => exact fun _ => ready _ _ earlier
  | cons d ds ih =>
    have ok := ready _ _ earlier
    obtain ⟨front,tail⟩ := List.pairwise_cons.mp lt
    refine ⟨outside c (by simp),ok,ih _ d tail (fun x hx => outside _ (List.mem_cons_of_mem _ hx)) ?_⟩
    intro j z hz
    have cd := front d (by simp)
    rw [Function.update_apply] at hz
    split at hz
    · rename_i e
      subst j
      rcases List.mem_cons.mp hz with rfl|hz
      · exact ⟨cd,rfl⟩
      · obtain ⟨le,eq⟩ := earlier _ _ hz
        exact ⟨le.trans cd,eq⟩
    · obtain ⟨le,eq⟩ := earlier _ _ hz
      exact ⟨le.trans cd,eq⟩

private theorem arrange (d : Deal) (p : Bool) (A : Finset Card)
    (h : (raw d p).toFinset ⊆ A) (size : A.card = 30) :
    ∃ (e : Deal) (bad safe : List Card), initialHand e true = initialHand d p ∧
      ∀ first past, Lock A (deal e first past) bad safe ∧
        (deal e first past).stock = bad ++ safe := by
  let v := raw d p
  let R := Aᶜ.sort (· ≤ ·)
  let u := R.take 8
  let w := R.drop 8
  let z := (A \ v.toFinset).toList
  have hR : R.length = 30 := by simp [R,Finset.card_compl,Card,size]
  have hu : u.length = 8 := by simp [u,hR]
  have hv : v.length = 8 := by simp [v,raw]
  have hw : w.length = 22 := by simp [w,hR]
  have hz : z.length = 22 := by simp [z,Finset.card_sdiff_of_subset h,raw_size,v,size]
  have allowed (c : Card) : c ∈ v ++ z ↔ c ∈ A := by
    have hi : c ∈ v → c ∈ A := fun hc => h (List.mem_toFinset.mpr hc)
    simp only [List.mem_append,z,Finset.mem_toList,Finset.mem_sdiff,List.mem_toFinset]
    tauto
  have vid : v.Nodup := by
    apply List.nodup_ofFn.mpr
    intro i j he
    have q := congrArg Fin.val (d.injective he)
    apply Fin.ext
    simp at q
    exact q
  have nd : (R ++ (v ++ z)).Nodup := by
    apply List.Nodup.append (Finset.sort_nodup _ _)
    · apply List.Nodup.append vid (Finset.nodup_toList _)
      rw [List.disjoint_left]; simp; exact fun _ hx _ => hx
    · rw [List.disjoint_left]
      intro c hc mem
      exact Finset.mem_compl.mp ((Finset.mem_sort _).mp hc) ((allowed c).mp mem)
  have len : ((u ++ v) ++ (w ++ z)).length = 60 := by simp [hu,hv,hw,hz]
  have hp : ((u ++ v) ++ (w ++ z)).Perm (R ++ (v ++ z)) := by
    have mid : ((v ++ w) ++ z).Perm ((w ++ v) ++ z) := List.perm_append_comm.append_right z
    have take : u ++ w = R := List.take_append_drop _ _
    rw [← take]
    simpa only [List.append_assoc] using mid.append_left u
  obtain ⟨e,he⟩ := as_deal _ (hp.symm.nodup nd) len
  have front : (u ++ v).length = 16 := by rw [List.length_append,hu,hv]
  have past : raw e false ++ raw e true = u ++ v := by
    rw [decompose,he,← front,List.take_left]
  obtain ⟨el,er⟩ := List.append_inj past (by simp [raw,hu])
  have hand : initialHand e true = initialHand d p := by
    funext i
    change (raw e true).mergeSort[i.val]'(by simp [raw]) =
      v.mergeSort[i.val]'(by simp [hv])
    simp only [er]
  refine ⟨e,w,z,hand,fun first hist => ⟨⟨?_,?_,?_,?_,?_,?_⟩,?_⟩⟩
  · intro _ _ hs; exact False.elim (List.not_mem_nil hs)
  · intro i
    have mem : initialHand e true i ∈ (raw e true).mergeSort := List.getElem_mem _
    rw [List.mem_mergeSort,er] at mem
    exact h (List.mem_toFinset.mpr mem)
  · intro _ _ hs; exact False.elim (List.not_mem_nil hs)
  · intro c hc
    exact (allowed c).mp (List.mem_append_right _ hc)
  · let c := initialHand e false 0
    have mc : c ∈ (raw e false).mergeSort := List.getElem_mem _
    rw [List.mem_mergeSort,el] at mc
    have seq : (u ++ w).Pairwise (· < ·) := by
      rw [show u ++ w = R from List.take_append_drop _ _]
      exact (Finset.sortedLT_sort _).pairwise
    obtain ⟨_,tail,before⟩ := List.pairwise_append.mp seq
    apply series A _ c _ (List.pairwise_cons.mpr ⟨before c mc,tail⟩)
    · intro a ha
      have old : a ∈ R := by
        rcases List.mem_cons.mp ha with rfl|ha
        · exact List.take_subset 8 _ mc
        · exact List.drop_subset 8 _ ha
      exact Finset.mem_compl.mp ((Finset.mem_sort _).mp old)
    · intro _ _ hs; exact False.elim (List.not_mem_nil hs)
  · rw [hw,hz]; omega
  · change (List.ofFn e).drop 16 = _
    rw [he,← front,List.drop_left]

theorem constrained (d : Deal) (p : Bool) (A : Finset Card)
    (h : (raw d p).toFinset ⊆ A) (size : A.card = 30)
    (s : MatchState) (r : Round) (y : Plan) (tie : Bool) :
    ∃ e : Deal, initialHand e true = initialHand d p ∧
      ∀ ω : Chance, ω r = (e,tie) →
        Contained A ((roundEnd (block A) y ω s r).cols true) := by
  obtain ⟨e,bad,safe,hand,start⟩ := arrange d p A h size
  let first := if s.margin = 0 then tie else decide (s.margin < 0)
  let starts := fun q => Function.update (s.starts q) r (some ((deal e first s.past).hand q))
  obtain ⟨lock,stock⟩ := start first s.past
  obtain ⟨l,hp,miss⟩ := deny A (r := r) y starts 400 lock (by rw [stock])
  obtain ⟨f,hf⟩ := real_deal e l hp
  refine ⟨f,?_,fun ω he => ?_⟩
  · have eq := congrArg (fun b : Board => b.hand true) (hf first s.past)
    exact eq.trans hand
  · simp only [roundEnd,he,hf]
    exact miss

private def soft (H : Finset Card) (j : Color) :=
  (group Finset.univ j).filter (fun c => c ∈ H ∨ rank c ≤ 3)

private theorem heavy_max (H : Finset Card) (size : H.card = 8) :
    ∃ j, ∀ z ≠ j, (group H z).card ≤ 4 := by
  obtain ⟨j,_,h⟩ := Finset.exists_max_image Finset.univ
    (fun t => (group H t).card) Finset.univ_nonempty
  refine ⟨j,fun z ne => ?_⟩
  have le := h z (Finset.mem_univ _)
  have pair : ∑ t ∈ ({z,j} : Finset Color), (group H t).card ≤
      ∑ t, (group H t).card :=
    Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) (by intros;omega)
  rw [← group_size,size,Finset.sum_pair ne] at pair
  omega

def highs (A : Finset Card) (j : Color) := (group A j).filter (fun c => 3 < rank c)

/-- A second color has either at most four cards, or at most five
of which at most two are higher than three. -/
theorem second_cap (H : Finset Card) (size : H.card = 8) :
    ∃ (A : Finset Card) (i : Color), H ⊆ A ∧ A.card = 30 ∧
      ∀ j ≠ i, (group A j).card ≤ 4 ∨ ((group A j).card ≤ 5 ∧ (highs A j).card ≤ 2) := by
  obtain ⟨S,sz,light⟩ := heavy_pair H size
  obtain ⟨i,big⟩ := heavy_max H size
  let N := fun j => if j = i then 12 else if j ∈ S then 4 else 5
  have budget : 30 ≤ ∑ j, N j := by
    have bound (j : Color) : 5 + (if j = i then 7 else 0) ≤
        N j + (if j ∈ S then 1 else 0) := by unfold N;split_ifs <;> decide
    have sum := Finset.sum_le_sum (s := Finset.univ) (fun j _ => bound j)
    rw [Finset.sum_add_distrib,Finset.sum_add_distrib] at sum
    simp only [Finset.sum_ite_eq',Finset.mem_univ,↓reduceIte] at sum
    rw [← Finset.sum_filter] at sum
    simp [Color,sz] at sum
    omega
  have each (j : Color) : ∃ B, group H j ⊆ B ∧ B ⊆ group Finset.univ j ∧
      B.card = N j ∧ (j ≠ i → j ∉ S → B ⊆ soft H j) := by
    have sub : group H j ⊆ group Finset.univ j := Finset.filter_subset_filter _
      (Finset.subset_univ H)
    by_cases eq : j = i
    · exact ⟨_,sub,Finset.Subset.refl _,by simp [N,eq,group_full],fun ne => (ne eq).elim⟩
    by_cases inS : j ∈ S
    · obtain ⟨B,h1,h2,h3⟩ := Finset.exists_subsuperset_card_eq sub (big j eq)
        (by rw [group_full];decide)
      exact ⟨_,h1,h2,by simp [h3,N,eq,inS],fun _ ne => (ne inS).elim⟩
    have inside : group H j ⊆ soft H j := by
      intro c hc
      exact Finset.mem_filter.mpr ⟨sub hc,Or.inl (Finset.mem_filter.mp hc).1⟩
    have pad : 5 ≤ (soft H j).card := by
      have exact5 : ∀ z, ((group Finset.univ z).filter (fun c => rank c ≤ 3)).card = 5 := by decide
      rw [← exact5 j]
      exact Finset.card_le_card (fun c hc => Finset.mem_filter.mpr
        ⟨(Finset.mem_filter.mp hc).1,Or.inr (Finset.mem_filter.mp hc).2⟩)
    obtain ⟨B,h1,h2,h3⟩ := Finset.exists_subsuperset_card_eq inside
      ((light j inS).trans (by decide : 2 ≤ 5)) pad
    exact ⟨_,h1,h2.trans (Finset.filter_subset _ _),by simp [h3,N,eq,inS],fun _ _ => h2⟩
  choose B hB hU hN hx using each
  obtain ⟨A,inc,card,h⟩ := fill H size B (by simp only [hN];exact budget) hB hU
  refine ⟨A,i,inc,card,fun j ne => ?_⟩
  have bound := (Finset.card_le_card (h j)).trans (hN j).le
  by_cases inS : j ∈ S
  · exact Or.inl (by simpa [N,ne,inS] using bound)
  refine Or.inr ⟨by simpa [N,ne,inS] using bound,?_⟩
  have sub : highs A j ⊆ group H j := by
    intro c hc
    obtain ⟨old,large⟩ := Finset.mem_filter.mp hc
    have mem := (Finset.mem_filter.mp (hx j ne inS (h j old))).2
    exact Finset.mem_filter.mpr ⟨mem.resolve_right large.not_ge,(Finset.mem_filter.mp old).2⟩
  exact (Finset.card_le_card sub).trans (light j inS)

end LostCities.SafeStart
