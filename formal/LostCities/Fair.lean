import LostCities.Game

/-! Zero value under an involutive exchange of the seats. -/
noncomputable section
namespace MatrixGame
variable {S : Type} [Fintype S]

/-- Relabel every pure plan, preserving its probability. -/
def relabel (e : S ≃ S) (x : Mix S) : Mix S :=
  ⟨fun i => x.val (e.symm i), fun i => x.property.1 (e.symm i),
    (e.symm.sum_comp x.val).trans x.property.2⟩

theorem relabel_twice (e : S ≃ S) (he : ∀ i, e (e i) = i) (x : Mix S) :
    relabel e (relabel e x) = x := by
  apply Subtype.ext
  funext i
  change x.val (e.symm (e.symm i)) = x.val i
  apply congrArg x.val
  apply e.injective
  apply e.injective
  simp only [Equiv.apply_symm_apply, he]

theorem expected_relabel (M : S → S → ℝ) (e : S ≃ S)
    (h : ∀ i j, M (e j) (e i) = -M i j) (x y : Mix S) :
    expected M (relabel e y) (relabel e x) = -expected M x y := by
  unfold expected
  calc
    _ = ∑ j, y.val j * ∑ i, x.val i * (-M i j) := by
      rw [← e.sum_comp (fun j => (relabel e y).val j * ∑ i, (relabel e x).val i * M j i)]
      apply Finset.sum_congr rfl
      intro j _
      rw [← e.sum_comp (fun i => (relabel e x).val i * M (e j) i)]
      simp only [relabel, Equiv.symm_apply_apply, h]
    _ = _ := by
      simp_rw [Finset.mul_sum]
      conv_lhs => rw [Finset.sum_comm]
      simp_rw [← Finset.sum_neg_distrib]
      apply Finset.sum_congr rfl
      intro i _
      apply Finset.sum_congr rfl
      intro j _
      ring

/-- Either player can copy the other's distribution in the opposite seat.
At equilibrium neither player gains from doing so. -/
theorem fair_value (M : S → S → ℝ) (e : S ≃ S) (he : ∀ i, e (e i) = i)
    (h : ∀ i j, M (e j) (e i) = -M i j) {x y : Mix S} (hn : Nash M x y) :
    expected M x y = 0 := by
  have lo := expected_relabel M e h (relabel e y) y
  have hi := expected_relabel M e h x (relabel e x)
  rw [relabel_twice e he] at lo hi
  linarith [hn.1 (relabel e y), hn.2 (relabel e x)]

/-- In every zero-sum game all saddle points have the same payoff. -/
theorem nash_value_unique {M : S → S → ℝ} {x y u v : Mix S}
    (h : Nash M x y) (k : Nash M u v) : expected M x y = expected M u v :=
  le_antisymm ((h.2 v).trans (k.1 x)) ((k.2 y).trans (h.1 u))

end MatrixGame
