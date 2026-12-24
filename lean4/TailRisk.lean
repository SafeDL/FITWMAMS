/- POT levels and matched changes of an admitted testing distribution.
   Fixed fitted parameters, real arithmetic, no assumption about ADS failures. -/
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace TailRisk

open Real

noncomputable def level (u β ξ r p : ℝ) : ℝ :=
  u + β * (if ξ = 0 then log (r / p) else (exp (ξ * log (r / p)) - 1) / ξ)

noncomputable def survival (u β ξ r x : ℝ) : ℝ :=
  r / exp (if ξ = 0 then (x - u) / β else log (1 + ξ * ((x - u) / β)) / ξ)

variable {u β ξ r p q m : ℝ}

/-- Smaller positive exceedance probability means strictly greater modeled risk.
    The formula is used on 0 < p < q ≤ r in POT. -/
theorem levelOrder (u ξ : ℝ) (hb : 0 < β) (hr : 0 < r) (hp : 0 < p) (hpq : p < q) :
    level u β ξ r q < level u β ξ r p := by
  have h := log_lt_log (div_pos hr (hp.trans hpq)) (div_lt_div_of_pos_left hr hp hpq)
  unfold level
  apply add_lt_add_right
  apply mul_lt_mul_of_pos_left _ hb
  split
  · exact h
  · rename_i hn
    rcases lt_or_gt_of_ne hn with neg | pos
    · exact div_lt_div_of_neg_of_lt neg
        (sub_lt_sub_right (exp_lt_exp.mpr (mul_lt_mul_of_neg_left h neg)) 1)
    · exact div_lt_div_of_pos_right
        (sub_lt_sub_right (exp_lt_exp.mpr (mul_lt_mul_of_pos_left h pos)) 1) pos

private theorem levelFactor (u ξ r p : ℝ) (hb : 0 < β) :
    1 + ξ * ((level u β ξ r p - u) / β) = exp (ξ * log (r / p)) := by
  unfold level
  by_cases hz : ξ = 0
  · simp [hz]
  rw [ite_eq_right hz]
  field_simp
  ring

/-- Inside the tail the inverse is exact, including ξ = 0. -/
theorem calibrates (u ξ : ℝ) (hb : 0 < β) (hr : 0 < r) (hp : 0 < p) (ht : p ≤ r) :
    u ≤ level u β ξ r p ∧ 0 < 1 + ξ * ((level u β ξ r p - u) / β) ∧
    survival u β ξ r (level u β ξ r p) = p := by
  have base : level u β ξ r r = u := by
    simp [level, div_self hr.ne']
  have lower : u ≤ level u β ξ r p := by
    rcases ht.eq_or_lt with eq | lt
    · rw [eq, base]
    · have h := levelOrder u ξ hb hr hp lt
      rw [base] at h
      exact h.le
  refine ⟨lower, ?_, ?_⟩
  · rw [levelFactor u ξ r p hb]
    exact exp_pos _
  · have inv : r / exp (log (r / p)) = p := by
      rw [exp_log (div_pos hr hp)]
      field_simp
    unfold survival
    split
    · rename_i hz
      simpa [level, hz, hb.ne'] using inv
    · rename_i hn
      rw [levelFactor u ξ r p hb, log_exp, mul_div_cancel_left₀ _ hn]
      exact inv

/-- A bounded tail never reaches its endpoint at any positive level. -/
theorem belowEndpoint (u r p : ℝ) (hb : 0 < β) (hx : ξ < 0) :
    level u β ξ r p < u - β / ξ := by
  have h := exp_pos (ξ * log (r / p))
  rw [← levelFactor u ξ r p hb] at h
  have hs : 0 < β + ξ * (level u β ξ r p - u) := by
    field_simp at h
    linarith
  rw [lt_sub_iff_add_lt, ← lt_sub_iff_add_lt', div_lt_iff_of_neg hx]
  linarith

/-- Model extrapolation beyond a specified observed maximum m is equivalent
    to requesting a smaller exceedance probability than the fitted one at m.
    The maximum must lie in the tail support. -/
theorem beyondMaximum (hb : 0 < β) (hr : 0 < r) (hp : 0 < p)
    (_hm : u ≤ m) (hs : 0 < 1 + ξ * ((m - u) / β)) :
    m < level u β ξ r p ↔ p < survival u β ξ r m := by
  have pos : 0 < survival u β ξ r m := div_pos hr (exp_pos _)
  have inv : level u β ξ r (survival u β ξ r m) = m := by
    unfold level survival
    rw [div_div_cancel₀ hr.ne', log_exp]
    split
    · field_simp
      ring
    · rename_i hn
      rw [mul_div_cancel₀ _ hn, exp_log hs]
      field_simp
      ring
  constructor
  · intro h
    rcases lt_trichotomy p (survival u β ξ r m) with lt | eq | gt
    · exact lt
    · rw [eq, inv] at h
      exact (lt_irrefl m h).elim
    · have rev := levelOrder u ξ hb hr pos gt
      rw [inv] at rev
      exact (lt_asymm h rev).elim
  · intro h
    have step := levelOrder u ξ hb hr hp h
    rwa [inv] at step

/-- Largest common integer block for the profiles (3,2,1), (2,2,2), (1,2,3).
    Each profile reuses a pool without replacement within that profile. -/
def capacity (a b c : ℕ) := min (a / 3) (min (b / 2) (c / 3))

theorem quotaFeasible (a b c k : ℕ) :
    k ≤ capacity a b c ↔
    (3*k ≤ a ∧ 2*k ≤ b ∧ k ≤ c) ∧
    (2*k ≤ a ∧ 2*k ≤ b ∧ 2*k ≤ c) ∧
    (k ≤ a ∧ 2*k ≤ b ∧ 3*k ≤ c) := by
  unfold capacity
  omega

/-- A profile change keeps shared roots and replaces each removed light root
    by one deep root in the same stratum. The bound is on input risk sums. -/
theorem matchedShift (u ξ : ℝ) (hb : 0 < β) (hr : 0 < r) (hp : 0 < p)
    (hpq : p < q) (_hq : q ≤ r) (shared : ℝ) (pairs : List (ℝ × ℝ))
    (supported : ∀ pair ∈ pairs, pair.1 ≤ level u β ξ r q ∧
      level u β ξ r p ≤ pair.2) :
    0 < level u β ξ r p - level u β ξ r q ∧
    (pairs.length : ℝ) * (level u β ξ r p - level u β ξ r q) ≤
      (shared + (pairs.map Prod.snd).sum) - (shared + (pairs.map Prod.fst).sum) := by
  refine ⟨sub_pos.mpr (levelOrder u ξ hb hr hp hpq), ?_⟩
  induction pairs with
  | nil => simp
  | cons a rest ih =>
    have ha := supported a (by simp)
    have step := ih (fun x hx => supported x (List.mem_cons_of_mem a hx))
    simp only [List.length_cons, Nat.cast_add, Nat.cast_one, List.map_cons, List.sum_cons]
    rw [add_mul, one_mul]
    linarith [ha.1, ha.2]

end TailRisk

#print axioms TailRisk.levelOrder
#print axioms TailRisk.calibrates
#print axioms TailRisk.belowEndpoint
#print axioms TailRisk.beyondMaximum
#print axioms TailRisk.quotaFeasible
#print axioms TailRisk.matchedShift
