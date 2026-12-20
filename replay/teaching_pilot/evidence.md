# Course evidence, tutorial decisions and joint assessment

These are three offline design experiments. None of the commands contacts an LLM or changes the released task bank. The student records and private sources stay local. All learner cohorts have been used for exploratory development. The authored teaching objectives and dialogue annotations need independent checks before evaluation on a new sample.

## Running

Use the data paths, shell array of seven panels and Python dependencies in the [pilot guide](README.md). XES_RAW is the original xes_sequences.jsonl.gz export before the repeat flags were filtered. Run from replay with Python 3.13, assertions enabled.

```bash
set -eu
python -m unittest -q test_evidence
python -m teaching_pilot.strand_review "$TRANSFER" "$OLD" "$OUT/strand" "${panels[@]}"
python -m teaching_pilot.strand_review "$TRANSFER" "$OLD" "$OUT/narrow" --drop-widest "${panels[@]}"
python -m teaching_pilot.branch_tutor "$T2" "$MATH" "$OUT/math"
python -m teaching_pilot.joint_kt "$CACHE" "$PROD" "$XES_RAW" "$OUT/joint" --reps 8
```

## Track 1

Keep the previous student-course enrollment, form reconstruction, submission windows and stem-family deduplication. The one-based IDs in strands.json refer to the integrated course catalog. A strand is a proposed operation to teach, such as tracing the effect of an insertion on a heap. Several operations can apply to the same case. The sensitivity run removes the largest strand in each course, including ties. This tests dependence on broad transfer assumptions.

A teacher proposes Review(error, example, check, objective). All three cases must support the same objective. The earlier error and successful demonstration must come from separate returns. The next check must be in the still sealed batch. A controller can use Seminar.material to inspect the contrast. The public calendar includes item identities but never future marks. Proposals commit together. A check is single use and a given error can receive one check per batch. Failed checks may be followed up again. A correct check with truthful evidence closes one error. A student completing that check in an archive does not show the proposed lesson changed the student's ability.

The fixed controls sort by course index or by fewest possible later checks. Both can skip conflicts and refresh the evidence for an error. Local matching maximizes the sum of training success probabilities in this batch. The opportunity heuristic multiplies each probability by the estimated chance that all later suitable checks fail, assuming independence and no collisions. This can leave a free check idle when a future probability is one. The revised retry rule maximizes the number of current matches first and breaks ties with this same opportunity score. The constant in the assignment matrix exceeds the largest possible tie-break sum by one. It implements that ordering exactly and never enters grading. The hindsight ceiling matches errors to distinct successful checks given all future marks.

T1_review counts proposals, supported proposals, distinct closed errors and closures where even the more recent example or error predates the latest return. T1_paired compares retry_all against each reference after summing courses per student. Compare hits within a design. The denominator changes when strands are removed. Avoid using any_success alone as a primary objective.

All restricted views also have the old seminar roots, latest batch and closure ledger. The bit budget is incremental. The retry_N view irreversibly evicts grades using public addresses ranked by remaining shared objectives times training minority probability. Missing grades take the training majority. Errors_N retains up to N error identifiers, and last_error retains the most recent one per objective. Both take unlisted grades as successes. Identifiers cost more than one bit. Sparse_B instead limits the entire unordered error directory to B bits. Among n live public addresses it can store arbitrary error sets of size up to the largest k satisfying sum of binomial(n,j) over j from 0 to k at most 2^B. Evicted errors cannot be recovered. These are concrete encoders, with no universal lower bound. A sufficiently large set of failed item IDs still reconstructs all binary evidence.

## Track 2

Each bank problem is joined to all source sessions with the exact question and initial student work. Consecutive teacher messages preceding a reply are kept together. A single consistently named speaker is allowed. Sessions with ambiguous speaker changes or a reply lacking a prompt are excluded and counted. A final teacher statement without a learner reply supplies no transition.

Exact replay merges only identical prefixes of cleaned prompt/reply pairs. Unannotated sessions allow a support audit only. The first ten problems have separate, session-checked worksheet updates in branches.json and worksheets.json. The aligned simulation shares a decision point only at the specified turns, after verifying the complete sequence of annotated mathematical states and disclosure flags. This condition does not certify equivalence of all the dialogue context. The intent condition also groups opening paraphrases and removes several forms of address. For repeated actions we average uniformly over their recorded outgoing edges. Cross-session changes are tracked. Neither path recombination nor a distribution of possible replies should be described as a single student's observed counterfactual.

At each turn Tutor.observe returns prior exchanges and only the current prompt menu. Give the agent the public problem and original work alongside that view. The evaluator calls Tutor.step with a prompt or None to finish and draws a recorded reply with an evaluator-side sampler. A wrong choice has no retry oracle. Only the final worksheet is scored. All required mathematical claims must hold and the teacher must not have disclosed the final answer. This checks the annotated terminal draft, with no guarantee of later retention. The three problem interpretation caveats remain visible in results.

The controls choose shortest, longest or uniform actions and continue to the end. Number_stop takes the shortest prompt and stops if the target value appears. Never_stop_upper and hindsight are path feasibility bounds with and without compulsory continuation. They see the reference graph. Report the number of genuine decisions before interpreting performance. Identical greetings can give spurious choices.

## Track 3

Restore item tags from adjacent repeat rows without duplicating answers. Require prefix compatibility across fragments. Fit on folds 0 to 2. Validate only on fold 3. The production roster belongs to fold 4. Training-supported questions with exactly two distinct calibrated skills define the joint probes. Other calendar measurements use the original primary-skill model. Practice uses unused, strictly single-tag exercises. No action is assumed to train its neighbors.

The original KT prefix and solo transitions stay fixed. A dual assessment has four response probabilities conditional on latent mastery states 00, 10, 01 and 11. Use a training item log-odds offset, prefix accuracy and ordered state effects. Fit the mixture likelihood on prior KT beliefs, freezing tied timestamps. The primary restriction ignores the second state, the additive restriction uses separate main effects on log odds, and both permits an interaction. The shuffled check averages squared loss over same-item reassignments of the secondary belief. Validation uses observed outcomes. Prediction improvements do not identify instructional spillover.

T3_simulation is a diagnostic on dual outcomes only. It returns practice feedback and hides exam feedback. The full calendar in T3_full_* preserves all benchmark students and returns graded measurements. For skills participating in dual probes it maintains their joint latent distribution after the original prefix, initially independent. A dual mark conditions both skills. A practice observation can update beliefs about other skills through that dependence, while its teaching transition affects only the practiced skill. All other skills are scalar. Equal splits the expected discrimination of a dual question equally. Hide_dual withholds only dual outcomes. Static plans before seeing feedback. All three adaptive arms preserve the static timetable, including rest days. The planner sees aggregate training slopes and assessment skill counts. Scoring uses held-out question parameters. Simulated observations share random draws by student, repeat, skill and practice depth or test identity.

At each practice compute the conditional expected change of all remaining assessment probabilities due to the practice transition, including joint-state dependence. The sum estimates the expected difference from no practice. Measurement alone has zero expected change by conditioning. Outputs are percentage points. Average repetitions per learner first. Full-calendar deltas subtract the row from the joint policy. The reported paired intervals are exploratory, conditional on the fitted model. The secondary and additive fits, zero-practice cases, equal allocation and hidden dual feedback are all retained.
