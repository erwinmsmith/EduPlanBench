# Choosing an instructional response and checking both skills at course exit

This pilot extends [teaching materials and shared practice](instruction.md) on the same MathDial and XES3G5M releases. It has no live API dependency. The policies are computational controls for task development. The published tasks, leaderboard and paper tables remain unchanged.

## Reproduce from replay

Use the existing private inputs, training fit and Python environment described in [the preceding pilot](instruction.md).

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m unittest -q test_choices test_instruction
python -m teaching_pilot.claim_study "$T2" "$MATH" "$OUT/claims"
python -m teaching_pilot.capstone_study "$CACHE" "$PROD" "$XES_RAW" \
  "$OUT/expanded/T3_fit.json" "$OUT/course" --reps 512
python -m teaching_pilot.capstone_check "$CACHE" "$PROD" "$XES_RAW" \
  "$OUT/expanded/T3_fit.json" "$OUT/observations"
```

The repetitions control numerical precision. Keep raw dialogue, student records and private caches local. Each command writes aggregate or locally indexed records. Shared indices across different models refer to the same learner within a roster.

## Track 2. What should the learner revisit?

The instructor sees a common reference graph and starting worksheet. Each student submission is split at sentence-final punctuation followed by whitespace. Retain sentences with an explicit digit and keep all turns, including those with no numerical sentence. This is a restricted view of the learner's work. Non-numeric explanations and discourse outside those sentences are not parsed.

The file `claim_labels.json` is provisional AI-authored project annotation of 533 sentences in the existing 20 problems and 46 dialogues. It was fixed before fitting the sentence readers. Each row records a digest of the ordered source sentences with turn indices, and one label per sentence. These labels have not had independent educator review. They are separate from the MathDial annotations and earlier revision labels. The intended reading is the focal quantitative conclusion, generally the last asserted result in a sentence. Mark the step the learner is trying to establish even if the amount is wrong. Skip background facts, analogies, unrelated intermediate quantities and statements without a focal claim in the graph. The original worksheet supplies the interpretation of ambiguous exercises. A single label cannot represent every proposition in a compound sentence.

| Code following the zero-based step | Interpretation | Teacher response |
|---|---|---|
| c | A supported correct relation or derivation | Reuse the learner's explanation |
| v | A correct value without a supporting derivation | Request justification unless already established |
| w | An unsupported incorrect result | Elicit the calculation |
| m | Misidentified quantity, operation or inputs, including propagated mistakes | Rebuild the relationship before calculating |
| a | Correct setup with an arithmetic error | Recompute using the same setup |
| A standalone dash | No in-scope conclusion | Leave the record unchanged |

On each new turn, maintain the most recent state of every quantity. A contradiction reopens a previously supported step. Retain earlier valid work as a possible comparison. Follow graph dependencies to issue corrections for the first unresolved step on each open branch. A returned assignment names the quantity, the intended intervention, the student quotation or draft to revisit, and a prior demonstrated solution for comparison when applicable. A new answer cannot be consulted before its turn. The archive is fixed, so the issued assignment cannot establish how the student would have responded.

Grade a complete assignment as valid if every action and source is admissible. Any quotation in the uninterrupted run supporting the current correction and any earlier qualifying demonstration of the same step are acceptable. Strict equality with the latest references, actions without quotations, claim-level classifications and repair counts are reported separately. One policy freezes its first assignment. Two online policies refresh once, on the first change to any card or to the activity list. A hindsight control may choose the most favorable switch to a prefix-computed proposal. Two still stronger bounds choose the best fixed assignment or one switch from all admissible assignments with the entire transcript available.

- The claims condition uses the learner's quantitative statements. It measures evidence of reasoning without attributing independent discovery. The given and relation conditions additionally supply the existing log of prior teacher disclosures to all readers. They require a transfer check when a correct claim first follows provision of the answer or, in the latter case, the method. Prior independent evidence survives a later demonstration.
- The marked condition additionally exposes the earlier arithmetic marking service at each submission. Both marked and unmarked sentence readers hold out the entire problem, including all its other dialogues. A multinomial logistic model scores candidate steps against no claim. The highest class odds above the no-claim class determine the assigned step and type.
- Digits uses the reference numbers, operands, prior draft, graph position, equality and arithmetic features. Form adds symbols, punctuation cues, length and opening word. Words adds lexical and relational features. Latest rebuilds from the initial worksheet and the latest turn. Hybrid uses the current complete reading and retains earlier numerical readings. None receives the new gold claim labels as input.
- `T2_claim_conflicts.csv` measures minimum sentence-label errors from identical digit sequences within a problem when no speaker, turn order or context is available. It is a statement-level information bound only. `T2_claim_bounds.csv` and `T2_claim_sessions.csv` retain all 271 turns. `T2_claim_effects.csv` reports words minus each control, averaging within session and then problem, in percentage points. These are exploratory intervals across 20 problems.

## Track 3. Can the learner complete both parts?

Retain the original knowledge-tracing prefix, full joint states within connected components, eligibility by training support, posterior updates and learned practice transitions. A course goal is a distinct pair of skills in that learner's post-entry integrated assessment schedule. For each skill reserve one unseen single-skill item using an item-only hash ordering. Exclude every item in that learner's log before the split. The held-out item cannot be practiced. A combination requires a reserved item for both skills. Where combinations overlap, the same check counts toward each goal using that skill.

The primary endpoint is the expected fraction of combinations where the learner answers both reserved checks correctly. Responses to the two different items are conditionally independent given the joint latent state. Integrate the product of the two conditional success probabilities over that joint distribution. The policy uses the public training-pool mean for each skill. The evaluator uses the locked forms. The simultaneous checks occur only after the final teaching decision. They measure component readiness. A single integrated problem may require additional abilities.

- Matched retains the preceding parallel-form timetable exactly. Course takes one appointment per component and timestamp with a logged solo attempt on any assessed skill. These schedules differ in length. Keep the original appointment when its own component has no eligible goal, so another component can use the time. No mark from the current batch is available at assignment.
- Every dated integrated item is a diagnostic. Its simulated mark can redirect later practice. Real post-entry responses are never supplied to a controller. Scores on these same dated items are also integrated separately, using only the actions strictly before each assessment.
- The same simulated actions are evaluated on reserved solo items, both latent skills mastered, and a uniformly integrated unseen same-pair test wherever the training bank supports one. No re-optimization takes place for these secondary outcomes. Their denominators can differ. Combining two solo checks changes the outcome definition and is not equivalent to taking an integrated exam.
- Rolling maximizes expected marginal progress on the joint endpoint. Separate uses the sum of the component probabilities with identical skill multiplicities, the same beliefs and a common joint evaluator. No-history keeps the initial ability group but drops the remaining individual prefix. Recent keeps the full prefix and actions but only the latest batch of subsequent feedback. The two feedback ablations hide either post-entry integrated marks or practice feedback. Fixed is greedy without new evidence. The blind and single-review bounds follow the preceding pilot. The latter covers a common default plan and a specific greedy suffix planner, with an optimistic date choice. It does not cover all possible one-review policies.
- `T3_capstone_students.csv` retains every roster entry. Missing policy scores indicate no feasible opportunity or no applicable endpoint. The start columns give expected performance without practice. The remaining policy scores are gains over no practice in percentage points. `T3_capstone.csv` reports within-student contrasts and Monte Carlo standard errors.

The separate `T3_capstone_observed.csv` check uses actual first attempts. At the first or last integrated assessment of a given pair, forecast whether both skills' next solo responses will be correct. Each target must occur strictly later. Integrate uniformly over ties in each skill. Update through the diagnostic timestamp only. Compare Brier losses with post-entry paired marks omitted, all new evidence omitted, or the two posterior marginals multiplied without their covariance. First and last windows overlap. Prediction on these logged questions cannot identify what another teaching plan would have caused.

Both student rosters have been used in design work. The paired t intervals are descriptive, conditional on the fitted model and unadjusted for multiple comparisons.
