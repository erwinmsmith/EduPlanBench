# Design checks before a new paper-wide rollout

Exploratory analysis of existing releases. The outcomes of the old main runs are known.
The tests below evaluate whether the proposed inputs support the next decision.
These are screening tests, not new agent scores. Retain all held-out examples,
including ties and failed comparisons.

1. Track 1. Test whether a normal-form graph order with population modes for
   hidden marks can substitute for planning. Compare a fixed order, one
   update, repeated updates and no prior flags. Separately count adaptive
   successes that both latest-return planning and one revision lose in the
   same review. Check exactly what historical summary determines the policy tree.
2. Track 2. Run type-only enumeration through the original engine. Link the
   300 cases to their native sessions and count omitted exchanges and outcomes.
   Measure the opportunity for same-question contrasts without selecting on
   marks. Fit next teacher move classes outside the 300 question groups and
   evaluate complete original exchanges in the 300. Use known teacher context,
   add the latest student reply, then earlier replies. Use identical examples,
   per-question mean log loss and accuracy. Compare natural replies with a
   rotation within question, original work, turn number and teacher move where
   multiple sessions permit this. This does not identify an optimal intervention.
3. Track 3. Reorder completed traces as a structural check. Compare a readout
   of the rounded interface and a latest-error rule to the original controllers.
   On the original future-response panel compare a calibrated item and independent
   KT forecast with the same model given the observed spacing since that skill,
   the intervening item count, then performance on other skills. Calibrate on
   fold 3 only. Score future interactions on the existing fold 4 students and
   report paired Brier differences by learner. Prediction does not establish a
   treatment effect. No fitted coefficient is to be used as a causal reward.

Use a single default regularized logistic model in each comparison, with no
search over weights or over benchmark difficulty. The largest feature set is
not selected by the score. Report every comparison. Do not add model-generated
scores to the original paper tables.
