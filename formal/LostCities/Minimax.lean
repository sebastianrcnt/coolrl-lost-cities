import Mathlib.Analysis.LocallyConvex.Separation
import Mathlib.Analysis.Convex.StdSimplex
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Finite two-player zero-sum minimax via strict separation. -/
noncomputable section
open Set
namespace MatrixGame
variable {S : Type} [Fintype S]

abbrev Mix (S : Type) [Fintype S] := ↥(stdSimplex ℝ S)

def expected (M : S → S → ℝ) (x y : Mix S) : ℝ :=
  ∑ i, x.val i * ∑ j, y.val j * M i j

def Nash (M : S → S → ℝ) (x y : Mix S) : Prop :=
  (∀ x' : Mix S, expected M x' y ≤ expected M x y) ∧
  (∀ y' : Mix S, expected M x y ≤ expected M x y')

-- A coordinate compares the two pure deviations i and j.
private def gap (M : S → S → ℝ) (p : (S → ℝ) × (S → ℝ)) (ij : S × S) : ℝ :=
  (∑ k, p.1 k * M k ij.2) - ∑ k, p.2 k * M ij.1 k

private theorem feasible [Nonempty S] (M : S → S → ℝ) :
    ∃ x y : Mix S, ∀ i j, (∑ k, y.val k * M i k) ≤ ∑ k, x.val k * M k j := by
  classical
  let P := (stdSimplex ℝ S) ×ˢ (stdSimplex ℝ S)
  have hc : Convex ℝ P := (convex_stdSimplex ℝ S).prod (convex_stdSimplex ℝ S)
  have hk : IsCompact P := (isCompact_stdSimplex ℝ S).prod (isCompact_stdSimplex ℝ S)
  have gc : Convex ℝ (gap M '' P) := by
    rintro _ ⟨p,hp,rfl⟩ _ ⟨q,hq,rfl⟩ a b ha hb hab
    refine ⟨_, hc hp hq ha hb hab, ?_⟩
    funext ij
    simp only [gap, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd,
      Pi.add_apply, Pi.smul_apply, smul_eq_mul, add_mul, mul_assoc, Finset.sum_add_distrib,
      ← Finset.mul_sum]
    ring
  have cont : Continuous (gap M) := by
    unfold gap
    fun_prop
  suffices h : ¬ Disjoint (gap M '' P) (Ici 0) by
    obtain ⟨_, ⟨p,hp,rfl⟩, h0⟩ := Set.not_disjoint_iff.mp h
    exact ⟨⟨p.1,hp.1⟩, ⟨p.2,hp.2⟩, fun i j => sub_nonneg.mp (h0 (i,j))⟩
  intro hd
  obtain ⟨f,u,v,hu,huv,hv⟩ :=
    geometric_hahn_banach_compact_closed gc (hk.image cont) (convex_Ici 0) isClosed_Ici hd
  have vn : v < 0 := by simpa using hv 0 (Set.mem_Ici.mpr le_rfl)
  let e (i : S × S) : S × S → ℝ := Pi.single i 1
  let w (i : S × S) := f (e i)
  have wn (i) : 0 ≤ w i := by
    by_contra! hn
    have ht : 0 ≤ v / w i := div_nonneg_of_nonpos vn.le hn.le
    have he : 0 ≤ e i := by
      intro j
      simp [e, Pi.single_apply]
      split <;> simp
    have h := hv ((v / w i) • e i) (smul_nonneg ht he)
    rw [map_smul, smul_eq_mul, show f (e i) = w i from rfl, div_mul_cancel₀ _ hn.ne] at h
    exact lt_irrefl _ h
  have expand (z : S × S → ℝ) : f z = ∑ i, z i * w i := by
    have hz : ∑ i, z i • e i = z := by
      funext j
      simp [Finset.sum_apply, e, Pi.single_apply]
    calc
      f z = f (∑ i, z i • e i) := congrArg f hz.symm
      _ = _ := by simp [map_sum, w]
  let A (i j : S × S) := M i.1 j.2 - M j.1 i.2
  have neg (i : S × S) : (∑ j, A i j * w j) < 0 := by
    let p : (S → ℝ) × (S → ℝ) := (Pi.single i.1 1, Pi.single i.2 1)
    have hp : p ∈ P := ⟨single_mem_stdSimplex ℝ _, single_mem_stdSimplex ℝ _⟩
    have eq : gap M p = A i := by
      funext j
      simp [gap, A, p, Pi.single_apply]
    rw [← expand]
    exact (hu _ ⟨p,hp,eq⟩).trans (huv.trans vn)
  obtain ⟨i,hi⟩ : ∃ i, 0 < w i := by
    by_contra! h
    have hw : ∀ i, w i = 0 := fun i => le_antisymm (h i) (wn i)
    obtain ⟨s⟩ := ‹Nonempty S›
    simpa [hw] using neg (s,s)
  have bad : (∑ k, w k * ∑ j, A k j * w j) < 0 :=
    Finset.sum_neg' (fun k _ => mul_nonpos_of_nonneg_of_nonpos (wn k) (neg k).le)
      ⟨i,Finset.mem_univ _,mul_neg_of_pos_of_neg hi (neg i)⟩
  simp_rw [Finset.mul_sum] at bad
  have anti : (∑ k, ∑ j, w k * (A k j * w j)) = -(∑ k, ∑ j, w k * (A k j * w j)) := by
    conv_lhs => rw [Finset.sum_comm]
    simp_rw [← Finset.sum_neg_distrib]
    apply Finset.sum_congr rfl
    intro j _
    apply Finset.sum_congr rfl
    intro k _
    unfold A
    ring
  linarith

theorem exists_nash [Nonempty S] (M : S → S → ℝ) : ∃ x y, Nash M x y := by
  obtain ⟨x,y,h⟩ := feasible M
  have bound (a b : Mix S) : expected M a y ≤ expected M x b := by
    have swap : expected M x b = ∑ j, b.val j * ∑ k, x.val k * M k j := by
      unfold expected
      simp_rw [Finset.mul_sum]
      rw [Finset.sum_comm]
      apply Finset.sum_congr rfl
      intro j _
      apply Finset.sum_congr rfl
      intro k _
      ring
    rw [swap]
    calc
      expected M a y ≤ ∑ i, a.val i * (∑ j, b.val j * ∑ k, x.val k * M k j) := by
        apply Finset.sum_le_sum
        intro i _
        apply mul_le_mul_of_nonneg_left _ (a.property.1 i)
        calc
          _ = ∑ j, b.val j * (∑ k, y.val k * M i k) := by
            rw [← Finset.sum_mul, b.property.2, one_mul]
          _ ≤ _ := Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (h i j) (b.property.1 j)
      _ = _ := by rw [← Finset.sum_mul, a.property.2, one_mul]
  exact ⟨x,y,fun a => bound a y,fun b => bound x b⟩
end MatrixGame
