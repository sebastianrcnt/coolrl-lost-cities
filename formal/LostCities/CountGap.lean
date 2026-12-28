import LostCities.CountInterval

/-! A strict equilibrium bound is equivalent to uniform exploitability
by a single finite menu of deviations throughout the excluded region. -/
noncomputable section
open scoped Classical
namespace LostCities.Range

private theorem cont {S : Type} [Fintype S] (M : S → S → ℝ) :
    Continuous (fun q : MatrixGame.Mix S × MatrixGame.Mix S =>
      MatrixGame.expected M q.1 q.2) := by
  unfold MatrixGame.expected
  refine continuous_finset_sum _ fun i _ => Continuous.mul ?_ ?_
  · exact (continuous_apply i).comp (continuous_subtype_val.comp continuous_fst)
  refine continuous_finset_sum _ fun j _ => Continuous.mul ?_ continuous_const
  exact (continuous_apply j).comp (continuous_subtype_val.comp continuous_snd)

private theorem popen {S : Type} [Fintype S] (M : S → S → ℝ) (u v : MatrixGame.Mix S) (r : ℝ) :
    IsOpen {q : MatrixGame.Mix S × MatrixGame.Mix S |
      r < MatrixGame.expected M u q.2 - MatrixGame.expected M q.1 v} := by
  apply isOpen_lt continuous_const
  apply Continuous.sub
  · exact (cont M).comp (show Continuous (fun q : MatrixGame.Mix S × MatrixGame.Mix S =>
      (u,q.2)) from continuous_const.prodMk continuous_snd)
  · exact (cont M).comp (show Continuous (fun q : MatrixGame.Mix S × MatrixGame.Mix S =>
      (q.1,v)) from continuous_fst.prodMk continuous_const)

theorem uniform_gap (M : Plan → Plan → ℝ) (b : ℝ) :
    (∀ x y, IsNash x y → metric M x y < b) ↔
    ∃ ε : ℝ, 0 < ε ∧ ∃ menu : Finset (Strategy × Strategy),
      ∀ x y, b ≤ metric M x y → ∃ z ∈ menu, ε ≤ value z.1 y - value x z.2 := by
  constructor
  · intro h
    letI : CompactSpace Strategy := isCompact_iff_compactSpace.mp (isCompact_stdSimplex ℝ Plan)
    let region : Set (Strategy × Strategy) := {q | b ≤ metric M q.1 q.2}
    have hc : IsCompact region := by
      apply IsClosed.isCompact
      exact isClosed_le continuous_const (cont M)
    let I := (Strategy × Strategy) × {r : ℝ // 0 < r}
    let U : I → Set (Strategy × Strategy) :=
      fun z => {q | z.2.val < value z.1.1 q.2 - value q.1 z.1.2}
    have ho (z : I) : IsOpen (U z) := popen payoff z.1.1 z.1.2 z.2.val
    have cover : region ⊆ ⋃ i, U i := by
      rintro ⟨x,y⟩ hb
      have bad : ¬ IsNash x y := fun hn => (h x y hn).not_ge hb
      have win : ∃ u v, value x v < value u y := by
        by_contra! hn
        exact bad ⟨fun u => hn u y, fun v => hn x v⟩
      obtain ⟨u,v,hwin⟩ := win
      obtain ⟨r,hr,hr'⟩ := exists_between (sub_pos.mpr hwin)
      exact Set.mem_iUnion.mpr ⟨((u,v),⟨r,hr⟩),hr'⟩
    obtain ⟨s,hs⟩ := hc.elim_finite_subcover U ho cover
    let prices := insert 1 (s.image (fun z => z.2.val))
    obtain ⟨ε,he,small⟩ := prices.exists_min_image id ⟨1,Finset.mem_insert_self ..⟩
    refine ⟨ε,?_,s.image Prod.fst,?_⟩
    · rcases Finset.mem_insert.mp he with rfl | he
      · exact zero_lt_one
      obtain ⟨z,_,rfl⟩ := Finset.mem_image.mp he
      exact z.2.property
    · intro x y hb
      obtain ⟨z,hz,hw⟩ := Set.mem_iUnion₂.mp (hs (show (x,y) ∈ region from hb))
      refine ⟨z.1,Finset.mem_image_of_mem _ hz,le_trans ?_ (le_of_lt hw)⟩
      exact small _ (Finset.mem_insert_of_mem (Finset.mem_image_of_mem _ hz))
  · rintro ⟨ε,hε,s,hs⟩ x y hn
    by_contra! hb
    obtain ⟨z,_,hz⟩ := hs x y hb
    exact (sub_pos.mp (hε.trans_le hz)).not_ge ((hn.1 z.1).trans (hn.2 z.2))

end LostCities.Range
