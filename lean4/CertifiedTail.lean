/- Lean 4.36.0, Std only. Mathematical specification over exact rationals.
   Each index denotes a supported site × stratum. Admission is diagonal here.
   No assumption links the risk score to a policy's probability of failure. -/
import Std

namespace TailAudit

variable {ι : Type}

def total (cells : List ι) (f : ι → Rat) := (cells.map f).sum

private theorem scaleTotal (cells : List ι) (f g : ι → Rat) (z : Rat)
    (scale : ∀ i, f i = g i / z) : total cells f = total cells g / z := by
  induction cells with
  | nil => simp [total] <;> grind
  | cons i rest ih =>
    change f i + total rest f = (g i + total rest g) / z
    rw [ih, scale]
    grind

def proposal (cells : List ι) (target admit : ι → Rat) (i : ι) : Rat :=
  (target i / admit i) / total cells (fun j => target j / admit j)

/-- Normalisation and posterior shares for a known, positive acceptance model.
    With band migration, rejection or a new transition model is required. -/
theorem exactAdmission (cells : List ι) (target admit : ι → Rat)
    (unitMass : total cells target = 1) (supported : ∀ i, 0 < admit i)
    (positive : 0 < total cells (fun j => target j / admit j)) :
    let q := proposal cells target admit
    total cells q = 1 ∧
    ∀ i, (q i * admit i) / total cells (fun j => q j * admit j) = target i := by
  let z := total cells (fun j => target j / admit j)
  have hz : 0 < z := positive
  let q := proposal cells target admit
  have accepted : ∀ i, q i * admit i = target i / z := by
    intro i
    have ha := supported i
    change (target i / admit i / z) * admit i = _
    grind
  have rate := scaleTotal cells (fun i => q i * admit i) target z accepted
  rw [unitMass] at rate
  constructor
  · have norm := scaleTotal cells q (fun i => target i / admit i) z (fun _ => rfl)
    change total cells q = z / z at norm
    grind
  · intro i
    change q i * admit i / total cells (fun j => q j * admit j) = _
    rw [accepted, rate]
    grind

/-- Shifting mass changes a mean only according to the *endpoint's* ordering. -/
theorem transfer (l h d x y : Rat) (amount : 0 ≤ d) (ordered : x ≤ y) :
    l * x + h * y ≤ (l - d) * x + (h + d) * y := by
  have hxy := Rat.mul_le_mul_of_nonneg_left ordered amount
  have eq : (l - d) * x + (h + d) * y = l * x + h * y + (d * y - d * x) := by grind
  rw [eq]
  grind

variable {α : Type}

def observed (x : Nat → α) (t s : Nat) := if s ≤ t then some (x s) else none

/-- One continuously active NPC. The gate and frozen reference are held fixed. -/
def handedOver (gate : Nat → (Nat → Option α) → Bool) (x : Nat → α) : Nat → Bool
  | 0 => gate 0 (observed x 0)
  | t+1 => handedOver gate x t || gate (t+1) (observed x (t+1))

theorem prefixInvariant (gate : Nat → (Nat → Option α) → Bool) (x y : Nat → α)
    (t : Nat) (same : ∀ s ≤ t, x s = y s) :
    handedOver gate x t = handedOver gate y t := by
  induction t with
  | zero =>
    have h : observed x 0 = observed y 0 := by
      funext s
      unfold observed
      split
      · rw [same s (by omega)]
      · rfl
    simp [handedOver, h]
  | succ t ih =>
    have h : observed x (t+1) = observed y (t+1) := by
      funext s
      unfold observed
      split
      · rw [same s (by omega)]
      · rfl
    simp [handedOver, h, ih (fun s hs => same s (by omega))]

/-- Each vote carries an exact nonnegative numerator over a common denominator. -/
def hits (xs : List (Nat × Bool)) := (xs.map (fun v => if v.2 then v.1 else 0)).sum
def mass (xs : List (Nat × Bool)) := (xs.map Prod.fst).sum

private theorem hitsBound (xs : List (Nat × Bool)) : hits xs ≤ mass xs := by
  induction xs with
  | nil => simp [hits, mass]
  | cons v vs ih =>
    change (if v.2 then v.1 else 0) + hits vs ≤ v.1 + mass vs
    split <;> omega

def decideEarly (score remaining cutoff : Nat) : Option Bool :=
  if score ≥ cutoff then some true else
  if score + remaining < cutoff then some false else none

/-- Unresolved votes can be skipped exactly when the remaining mass cannot flip the test. -/
theorem earlySound (seen unseen : List (Nat × Bool)) (cutoff : Nat) (b : Bool)
    (stop : decideEarly (hits seen) (mass unseen) cutoff = some b) :
    decide (hits (seen ++ unseen) ≥ cutoff) = b := by
  have add : hits (seen ++ unseen) = hits seen + hits unseen := by simp [hits]
  have bound := hitsBound unseen
  rw [add]
  unfold decideEarly at stop
  split at stop
  · simp at stop
    simp [← stop, show cutoff ≤ hits seen + hits unseen by omega]
  · split at stop
    · simp at stop
      simp [← stop, show ¬cutoff ≤ hits seen + hits unseen by omega]
    · contradiction

/-- The integer cutoff used in the highD grid, including exact equality. -/
theorem oneSixteenth (seen unseen : List (Nat × Bool)) (b : Bool)
    (stop : decideEarly (hits seen) (mass unseen) ((mass (seen ++ unseen) + 15) / 16) = some b) :
    decide (16 * hits (seen ++ unseen) ≥ mass (seen ++ unseen)) = b := by
  have sound := earlySound _ _ _ _ stop
  have eq : (16 * hits (seen ++ unseen) ≥ mass (seen ++ unseen)) ↔
      (hits (seen ++ unseen) ≥ (mass (seen ++ unseen) + 15) / 16) := by omega
  simpa only [eq] using sound

def count (f : Bool → Bool → Bool) (xs : List (Bool × Bool)) :=
  (xs.filter fun v => f v.1 v.2).length

/-- A binary outcome is the union of collision and departure for one arm of a pair. -/
theorem pairedNet (xs : List (Bool × Bool)) :
    count (fun a _ => a) xs + count (fun a b => !a && b) xs =
    count (fun _ b => b) xs + count (fun a b => a && !b) xs := by
  unfold count
  induction xs with
  | nil => rfl
  | cons v vs ih =>
    obtain ⟨a,b⟩ := v
    simp only at ih
    cases a <;> cases b <;> simp [List.filter] <;> omega

/-- While the set of controls is fixed, recording the first blocked frame
    suffices to integrate all subsequent lost opportunities. A control whose
    first contact is outside the window contributes zero. Frame indices start
    at zero, and integer weights may share a common positive denominator. -/
def lostMargin (actions : List ι) (weight first : ι → Nat) (horizon : Nat) :=
  (actions.map (fun a => weight a * (horizon - first a))).sum

/-- Earlier blocking cannot decrease the integrated loss. This orders input
    scores only. No statement about the behaviour of an ADS is implied. -/
theorem marginOrder (actions : List ι) (weight earlier later : ι → Nat) (horizon : Nat)
    (ordered : ∀ a, earlier a ≤ later a) :
    lostMargin actions weight later horizon ≤ lostMargin actions weight earlier horizon ∧
    lostMargin actions weight earlier horizon ≤ (actions.map weight).sum * horizon := by
  induction actions with
  | nil => simp [lostMargin]
  | cons a rest ih =>
    have step := Nat.mul_le_mul_left (weight a) (Nat.sub_le_sub_left (ordered a) horizon)
    have cap := Nat.mul_le_mul_left (weight a) (Nat.sub_le horizon (earlier a))
    simp only [lostMargin, List.map_cons, List.sum_cons, Nat.add_mul] at *
    constructor
    · exact Nat.add_le_add step ih.1
    · exact Nat.add_le_add cap ih.2

end TailAudit

#print axioms TailAudit.exactAdmission
#print axioms TailAudit.transfer
#print axioms TailAudit.prefixInvariant
#print axioms TailAudit.earlySound
#print axioms TailAudit.oneSixteenth
#print axioms TailAudit.pairedNet
#print axioms TailAudit.marginOrder
