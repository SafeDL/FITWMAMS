/- Each objective is divided by the better of the two positive-or-zero
   measured yields, so one action has zero relative loss per objective.
   Here losses are fixed throughout the budget. -/
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Analysis.SpecialFunctions.Log.Basic

namespace SearchBudget

noncomputable def share (a b : ℝ) : ℝ := if a + b = 0 then 1 else b / (a + b)

noncomputable def loss {ι : Type} (f l : ι → ℝ) (x : ℝ) (i : ι) :=
  x * f i + (1 - x) * l i

/-- A balanced split equalizes the two worst normalized losses.
    Equal actions receive the declared tie break. -/
theorem balance {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) :
    let x := share a b
    0 ≤ x ∧ x ≤ 1 ∧ x * a = (1 - x) * b := by
  unfold share
  split
  · rename_i h
    simp [show a = 0 by linarith]
  · rename_i h
    have pos : 0 < a + b := lt_of_le_of_ne (add_nonneg ha hb) (Ne.symm h)
    refine ⟨div_nonneg hb pos.le, (div_le_one pos).mpr (by linarith), ?_⟩
    field_simp
    ring

/-- For every alternative share there is a bottleneck objective whose loss
    bounds every loss at our split. No forecast of future yields is assumed. -/
theorem minimax {ι : Type} (f l : ι → ℝ) {a b : ℝ}
    (bounds : ∀ i, (0 ≤ f i ∧ f i ≤ a) ∧ (0 ≤ l i ∧ l i ≤ b))
    (normalized : ∀ i, f i = 0 ∨ l i = 0)
    (fa : ∃ i, f i = a) (lb : ∃ i, l i = b)
    (y : ℝ) (hy : 0 ≤ y) (hy' : y ≤ 1) :
    ∃ k, ∀ i, loss f l (share a b) i ≤ loss f l y k := by
  obtain ⟨j, hj⟩ := fa
  obtain ⟨k, hk⟩ := lb
  have ha := (bounds j).1.1.trans_eq hj
  have hb := (bounds k).2.1.trans_eq hk
  obtain ⟨hx, hx', equal⟩ := balance ha hb
  have cap : ∀ i, loss f l (share a b) i ≤ share a b * a := by
    intro i
    unfold loss
    rcases normalized i with h | h
    · rw [h, mul_zero, zero_add, equal]
      exact mul_le_mul_of_nonneg_left (bounds i).2.2 (sub_nonneg.mpr hx')
    · rw [h, mul_zero, add_zero]
      exact mul_le_mul_of_nonneg_left (bounds i).1.2 hx
  rcases le_total (share a b) y with h | h
  · refine ⟨j, fun i => (cap i).trans ?_⟩
    unfold loss
    rw [hj]
    exact (mul_le_mul_of_nonneg_right h ha).trans
      (le_add_of_nonneg_right (mul_nonneg (sub_nonneg.mpr hy') (bounds j).2.1))
  · refine ⟨k, fun i => (cap i).trans ?_⟩
    unfold loss
    rw [hk, equal]
    exact (mul_le_mul_of_nonneg_right (sub_le_sub_left h 1) hb).trans
      (le_add_of_nonneg_left (mul_nonneg hy (bounds k).1.1))

end SearchBudget

#print axioms SearchBudget.balance
#print axioms SearchBudget.minimax
