# Spec Delta

## MODIFIED Requirements

### Requirement: Shared-term supervised contrastive loss

The losses package SHALL provide a supervised contrastive loss over per-example
representation vectors in which two examples are positives when their
term-identifier sets share at least one term, using cosine similarity scaled by
a temperature, excluding each example from its own negatives, and averaging the
per-anchor loss over anchors that have at least one positive partner. The loss
SHALL support a configurable positive-matching mode: the default mode treats
two examples as positives when they share at least one term regardless of
position in the term-identifier sequence, and a same-position mode treats two
examples as positives only when they share at least one term at the same
column index of the term-identifier sequence. Both modes use the same InfoNCE
form, temperature scaling, self-exclusion, and averaging over anchors with
positive partners.

#### Scenario: Examples sharing a term are positives
- **WHEN** two examples' term-identifier sets overlap
- **THEN** each counts as a positive partner of the other

#### Scenario: Same-position mode restricts positives to matching columns
- **WHEN** the same-position mode is selected and two examples share a term only at different column indices
- **THEN** they are not positive partners of each other

#### Scenario: Same-position mode keeps same-column overlaps as positives
- **WHEN** the same-position mode is selected and two examples share a term at the same column index
- **THEN** they are positive partners of each other

#### Scenario: The default mode is unchanged
- **WHEN** the loss is used without selecting a positive-matching mode
- **THEN** positives are exactly the pairs sharing at least one term at any position, as before this option existed

#### Scenario: The example itself is excluded from its negatives
- **WHEN** the contrastive loss for an example is computed
- **THEN** the example's similarity to itself is removed from the normalization denominator

#### Scenario: Anchors without positives do not contribute
- **WHEN** every example's term set is pairwise disjoint
- **THEN** the loss is finite and equals zero, and it remains differentiable

#### Scenario: Temperature scales the similarity
- **WHEN** the temperature changes while the representations are held fixed
- **THEN** the computed loss changes accordingly

### Requirement: Positive-partner accounting

The losses package SHALL expose each example's positive-partner count as a
separately usable value, computed consistently with the selected
positive-matching mode.

#### Scenario: Counts match the positive mask
- **WHEN** positive partners are computed for a batch of term-identifier sets
- **THEN** each example's count equals the number of other examples that are positive partners of it under the selected positive-matching mode
