# Reusing teaching materials and scheduling practice across goals

These optional pilots extend [teaching during revision](reconstruction.md). The released games, action scores and manuscript tables stay unchanged. The MathDial and XES3G5M data, partitions, graph annotations, calibration and two learner rosters are the ones used in previous pilots. These experiments are exploratory. Neither roster is a fresh confirmatory sample.

## Reproduction

Run under the same environment and private data releases as the previous pilot. T2 is the 300-problem bank file. MATH is the corresponding compressed case archive. The optional extra block consists of the next 20 problems in bank order. The simulation uses 512 common tapes per learner, a numerical integration setting. Running the following commands needs no API.

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m unittest -q test_instruction
python -m teaching_pilot.packet_study "$T2" "$MATH" "$OUT/materials"
python -m teaching_pilot.material_roles "$T2" "$MATH" "$OUT/materials" --extra 20
python -m teaching_pilot.shared_study "$CACHE" "$PROD" "$XES_RAW" \
  "$OUT/expanded/T3_fit.json" "$OUT/course" --reps 512
python -m teaching_pilot.observed_links "$CACHE" "$PROD" "$XES_RAW" \
  "$OUT/expanded/T3_fit.json" "$OUT/observed"
```

The optional Flash variant exports only a teacher note (in words or as digits), the common question, quantities and reference derivation. The worker reads its credential from standard input. Use a private directory on the execution host and supply the number of unique requests printed by the exporter. Only the worker makes paid calls. A fresh call may differ. The two analysis commands verify the exact request set and model name and reuse the same archive. Keep raw records, requests and receipts private.

```bash
umask 077
CODE="$PWD/teaching_pilot"
python -m teaching_pilot.note_reader "$T2" "$MATH" "$PRIVATE"
(cd "$PRIVATE" && python3 "$CODE/flash_worker.py" "$REQUEST_COUNT")
python -m teaching_pilot.packet_study "$T2" "$MATH" "$OUT/materials" --archive "$PRIVATE/answers.jsonl"
python -m teaching_pilot.material_roles "$T2" "$MATH" "$OUT/materials" --extra 20 --archive "$PRIVATE/answers.jsonl"
```

## Track 2. Choose a usable explanation for the next correction

Each prefix of a marked session defines a new preparation task. The materials are intact teacher turns from other sessions on this same problem. Teachers may inspect them for use in a lesson. No response from the other session appears on a card. No reply is attributed to the recipient of a different intervention. The task checks the scope and timing of material, leaving discourse fit and subsequent learning unmeasured.

1. Maintain the existing worksheet record of revisions, provenance, contradictory claims and independent evidence. The marked variants receive a common arithmetic sheet after each turn. The provided variant gets the reference state for a diagnostic comparison. The full, latest, numbers, hybrid and sheet filters use the views in `marked.py`. Hybrid sees the latest full exchange and retains teacher language and student numbers for past exchanges.
2. A step becomes ready after all its input checks. A previously supported method can be reused. Otherwise one independent check is required for that step. Checks on independent branches can occur together. An instructor note may be released as soon as all steps it supplies have been checked. Stage zero is immediately available. A step giving both a quantity and its downstream total waits for the later check.
3. The main rubric counts correct answers or a supplied method. The value variant counts answers alone. These are existing project annotations with no new independent adjudication. The release-time target assumes correct completion of the proposed checks. Plans are refreshed from the actual archive prefix on each new turn.
4. For every problem on the current correction frontier, reserve a note covering this step after its check, with no solution to a later check. Decline when none fits. The example policy approximates the chance a note is suitable by multiplying the probability of covering this step by the probability of omitting each later step. It compares the best choice with the estimated probability that none fit. The exact score requires the entire frontier, activity types and all example choices or abstentions to be correct. It integrates uniform choices among tied notes. This decision is evaluated separately from filing every note.
5. A separate retrieval test asks for the first usable example of each of the four native MathDial moves. Multiple teacher messages leading to one reply retain their set of purposes. Tags are stripped before text features are formed. The classifier is trained outside the entire bank, excluding identical held-out quotes, on purpose sets. It compares digits, punctuation with length, those features with the first word, and all those features with word indicators. For requests with several earliest candidates, integrate a uniform selection. Native move labels describe the teacher's purpose. They provide no guarantee of mathematical correctness or successful learning.

The quantities and marked-state readers train a separate logistic model with each evaluation problem held out. The hidden student revision and teacher demonstration annotations are training or scoring targets. A direct Flash result with invalid indices counts as invalid. The calibrated readers use a separate invalidity feature. Digits and text get the same reference information. The two approximate product models can misrepresent dependent events.

- `T2_packet_bounds.csv` includes single-session problems with zero candidate notes. For each learner and time, identical digit tuples must receive one answer in a digit-only note reader. Count inevitable errors even allowing the best in-sample answer per tuple. This bound assumes no donor identity, order or side channel. The static control fixes one release date per note within a session. Changes from the draft and later revisions have separate denominators.
- `T2_packet.csv` reports release timing, early disclosures, delays, invalid requests, full sets and combined worksheet decisions. A successful revision must be correct on both sides of an actual timing change. `T2_packet_contrasts.csv` averages rates within sessions, then within problems, with paired t intervals across problems. Its units are fractions.
- `T2_examples.csv` reports worked-example reservations. `T2_roles.csv` includes the unmarked extension for native purpose alone. `T2_retrieval.csv` applies both purpose and timing on the marked archive only. Its hits and correct abstentions are separate. All evaluation aggregates reuse records within a problem. Counts of note presentations must never be interpreted as independent sample sizes.

## Track 3. Competing instructional priorities

Each learner keeps their original dated practice appointments for a given design. The shared controller may choose any knowledge point assessed strictly later, subject to unused training-supported exercises. All of the learner's recorded items are excluded from the practice pool. Preserve enough inventory at every future date to finish the schedule. Eligibility sets shrink over time, so these suffix capacity checks suffice. The local comparison restricts each appointment to its original component and original dated menu, with a feasibility search over its remaining items. Both controllers use the same greedy planning rule, prefix, dates, simulated random streams, scored assessments and practice count.

| Design | Scored work and appointments |
|---|---|
| original | Existing active components and their logged paired tests |
| all_pairs | Same appointments as original with all paired tests for learners with an appointment, including components without their own slot |
| recorded | Active components in the previous logged exit design with the final eligible solo attempts retained as assessments |
| alternate | Previous parallel form design with an integrated unseen same-pair item at the end of the learner's calendar |

The alternate form averages all eligible items equally. It never generates a mark for a later decision. A recorded date or target specifies a timetable. All controller outcomes, even in the recorded design, are generated under the previously fitted model. Actual future answer flags are ignored by the controller. Only the separate predictive audit uses the actual outcomes.

Joint beliefs preserve dependencies inside each connected component. Components share time and keep distinct latent states. Each decision maximizes the expected marginal effect of one practice on all pending targets given the current public belief. The controller recomputes after every release. Tied assignments project transitions for choosing the remaining simultaneous actions. All marks in that batch precede every actual transition. There is no within-batch peek. The evaluator maintains its own conditional belief under hidden item likelihoods. Score increments are the differences in expected final scores with and without each practice followed by no further practice. Summing them telescopes in expectation. Report gain over no practice in percentage points, averaging assessments within each student, then students with scheduled practice equally.

- The fixed greedy plan ignores feedback. The blind upper bound allows knowledge of hidden item likelihoods, fractional assignment of appointment counts, and separate distributions over practice counts at each target tied only by their means. Every fixed plan is feasible in this relaxation.
- The single-review bound fixes the same initial greedy schedule and the same public greedy procedure for replacing a suffix. At every possible review date, compute the exact conditional gain of the revised fixed suffix over the old suffix by propagating centered one-bit and two-bit moments. Take the largest conditional gain or zero on each default trajectory. This optimistic comparator can see future review values. Its scope is the specified default and replanner. A global optimizer over all possible one-review policies could do better.
- The recent controller keeps the prefix and past actions and uses only the latest released timestamp for new evidence. The without-pairs controller retains solo checks and practice marks. The without-practice controller keeps assessment marks. Returned makes the measurement model of each test available after its mark. Only the rolling reference matches the single-review controller's observation rules.
- `T3_shared_students.csv` includes inactive roster entries with blank control scores. The `cross_slots` column counts initial cross-component menus before consumption. The different columns record the proportion of tapes with any changed action. `T3_shared.csv` gives paired student intervals and Monte Carlo standard errors. The comparison of shared and local pair effects subtracts the two matched feedback ablations. No transition, objective weight or difficulty threshold was adjusted to favor replanning.
- `T3_observed.csv` forecasts actual first attempts separately. For a prior A+B assessment, practice of A and a later A+C assessment, A must be the shared skill, with a strictly intervening logged solo attempt after the most recent A+B. A return to A+B may practice either member. Each later question counts once in the union. Both filters use the same initial state and all solo observations. Only one assimilates paired marks after entry. Report the reduction in student-averaged Brier loss. This check measures predictive association and cannot identify the effect of assigning different instruction.

For both tracks report negative and inconclusive contrasts alongside positive findings. The intervals are descriptive and unadjusted for multiple comparisons.
