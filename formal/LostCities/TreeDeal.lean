import LostCities.TreeMatch

/-! Fix one enumeration for each dealt hand. The undealt stock retains
its full order. Cards with distinct identifiers stay distinct. -/
noncomputable section
open scoped Classical
namespace LostCities.Tree

section
variable {α : Type} {n : ℕ}

abbrev Outside (s : Eight α) := {c : α // c ∉ s.val}

def chosen (s : Eight α) : Fin 8 ≃ {c : α // c ∈ s.val} :=
  (Fintype.equivFinOfCardEq (by rw [Fintype.card_coe,s.property])).symm

def packHand (s : Eight α) (tail : Fin n ≃ Outside s) : Fin (8+n) ≃ α :=
  finSumFinEquiv.symm.trans
    ((Equiv.sumCongr (chosen s) tail).trans (Equiv.sumCompl (fun c => c ∈ s.val)))

theorem block (s : Eight α) (tail : Fin n ≃ Outside s) (c : α) :
    c ∈ s.val ↔ ∃ i : Fin 8, packHand s tail (finSumFinEquiv (Sum.inl i)) = c := by
  constructor
  · intro h
    exact ⟨(chosen s).symm ⟨c,h⟩,by simp [packHand]⟩
  · rintro ⟨i,rfl⟩
    simp [packHand]

theorem hands_equal {s u : Eight α} {tail : Fin n ≃ Outside s} {rest : Fin n ≃ Outside u}
    (e : packHand s tail = packHand u rest) : s = u := by
  apply Subtype.ext
  ext c
  rw [block s tail,block u rest,e]

theorem tails_equal {s : Eight α} {tail rest : Fin n ≃ Outside s}
    (e : packHand s tail = packHand s rest) : tail = rest := by
  ext i
  have a := DFunLike.congr_fun e (finSumFinEquiv (Sum.inr i))
  simpa [packHand] using a

end

def stockOrder (a : Eight Card) (b : Eight (Outside a)) : Fin 44 ≃ Outside b :=
  (Fintype.equivFinOfCardEq (by
    unfold Outside
    rw [Fintype.card_subtype_compl,Fintype.card_coe,b.property,
        Fintype.card_subtype_compl,Fintype.card_coe,a.property,Fintype.card_fin])).symm

def canonical (d : Pack) : Deal :=
  packHand d.1 (packHand d.2.1 (d.2.2.trans (stockOrder d.1 d.2.1)))

theorem canonical_injective : Function.Injective canonical := by
  rintro ⟨a,b,d⟩ ⟨a',b',d'⟩ e
  change packHand a (packHand b (d.trans (stockOrder a b))) =
    packHand a' (packHand b' (d'.trans (stockOrder a' b'))) at e
  have ha := hands_equal e
  subst a'
  have h := tails_equal e
  have hb := hands_equal h
  subst b'
  have hd := tails_equal h
  have same : d = d' := by
    apply Equiv.ext
    intro i
    exact (stockOrder a b).injective (DFunLike.congr_fun hd i)
  subst d'
  rfl

def count := games canonical

set_option exponentiation.threshold 4000 in
theorem per_deal (r : Round) (d : Deal) (p : Bool) (past : Bool → History) :
    117016 * 10^561 ≤ leaves r (fun _ => 1) 400 (deal d p past) ∧
    leaves r (fun _ => 1) 400 (deal d p past) ≤ 777311 * 10^694 := by
  obtain ⟨a,b⟩ := round_bounds r d p past (fun _ => 1) 1 1 (fun _ => ⟨le_rfl,le_rfl⟩)
  exact ⟨le_trans (by decide +kernel : 117016 * 10^561 ≤ L*1) a,
    le_trans b (by decide +kernel : U*1 ≤ 777311 * 10^694)⟩

set_option exponentiation.threshold 4000 in
theorem match_digits :
    429708 * 10^1911 ≤ count ∧ count ≤ 503820 * 10^2313 := by
  obtain ⟨a,b⟩ := standard canonical
  exact ⟨le_trans (by decide +kernel : 429708 * 10^1911 ≤ 2*(deals*L)^3) a,
    le_trans b (by decide +kernel : (2*deals*U)^3 ≤ 503820 * 10^2313)⟩

end LostCities.Tree
