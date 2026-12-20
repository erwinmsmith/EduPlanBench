# Dependent worksheets and continuous knowledge tracing

These are design pilots on the same MathDial and XES3G5M releases as [the previous study](pathways.md). They leave the released games and paper tables unchanged. Use the existing environment from replay. Both rosters and the tutoring problems have been used for design work.

## Reproduction

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m unittest -q test_continuity test_pathways
python -m teaching_pilot.lesson_edit "$T2" "$MATH" "$OUT/offline"
python -m teaching_pilot.course_study "$CACHE" "$PROD" "$XES_RAW" \
  "$OUT/expanded/T3_fit.json" "$OUT/course" --reps 512 --leaves 1000000
```

Use the private inputs and training-only expanded fit from [the previous study](pathways.md). The repeat count controls Monte Carlo precision. The leaf budget is a computational limit on the separate exhaustive comparison. It never changes student membership, calendar lengths, policies, rewards or simulation. Set it to zero to run only the trajectory experiment and disregard exact columns. The optional --solo-prefix reconstructs the earlier single-skill initialization and groups only future skills. It can change the components themselves. Within-calendar comparisons use identical units.

### Optional Flash replay

The export contains classroom text. Keep it and the responses private. For an authorized live run on the provider, put the worker scripts on the execution host and supply the credential on standard input in the private export directory. Identical requests reuse the first saved response. Request digests are computed over the exact JSON payload. An interrupted run resumes from its saved responses. Fresh model calls may vary.

```bash
umask 077
CODE="$PWD/teaching_pilot"
python -m teaching_pilot.lesson_edit "$T2" "$MATH" "$PRIVATE" --export
# Only this command contacts the API, with the credential on stdin
(cd "$PRIVATE" && python3 "$CODE/lesson_worker.py")
# Local scoring from matching responses
python -m teaching_pilot.lesson_edit "$T2" "$MATH" "$OUT/lesson" \
  --archive "$PRIVATE/responses.jsonl"
```

## Track 2. What work can the next exercise use?

Keep every session from the twenty previously annotated problems. The agenda includes all disputed quantities in the original draft. The role-play dialogue is already complete. An educator reviews earlier work and commits one activity at a time in dependency order. The graph and reference values are shared. The worker receives no learner labels, session identifiers, disclosure annotations or grading responses.

A reused learner example can supply a parent method. A replacement activity supplies a new symbolic problem. Changes propagate across intermediate quantities, including initially correct ones. A subsequent exercise can ask the learner to apply their own earlier reasoning to revised inputs. Downstream calls receive the activity, the applicable exercise and any visible cited work. Guessing a hidden source never reveals its text during selection. The separate condition omits all handoffs. After submission the evaluator renders the dependency tree, resolves the cited records and checks consistency. The system evaluates assignments and evidence. The student does not respond to newly authored materials.

* Full, latest, numbers, hybrid and index respectively expose the entire dialogue, last exchange, speaker-ordered number lists, earlier student numbers with full teacher text and last reply, or only the teacher text and last reply. Match uses the first speaker to mention the value. Constant policies always request transfer or always reuse the latest reply. Check policies use the previous study's verifier with one problem held out at a time, optionally including current Flash decisions.
* Active searches share all opened replies for that lesson. Strict retains the first index protocol. Active adds the available dates and accepts a redundant JSON type field. Illegal or repeated requests end that step's search with an error. Search instead asks for the wording of a teacher question or an empty string to stop. It retrieves an unopened reply by Jaccard overlap with visible teacher text, breaking ties by recency. No hidden reply features enter the ranking. Each variant has newest and oldest controls with exactly its read count on each step. Topic uses the graph quantity as a fixed search query at the search variant's read counts. Equal reads do not imply equal inference cost.
* T2_steps includes activity correctness, source agreement, readiness of the entire path and unsupported citations propagated to later work. T2_lessons counts correct actions, complete worksheets and the correct set of next repairs. A step needs its own valid activity, any required source and all its disputed ancestors to be ready. Invalid citations block execution on that path. Next repair compares the first outstanding activities on every branch without requiring a citation. Reads count additional interactive requests. Prior_text includes preloaded older learner text. T2_differences averages within session and then within problem, with descriptive paired 95% t intervals across problems.
* Relation treats both worked methods and supplied results as help. Value counts supplied results alone. The same Flash answers are rescored and the classifiers are refit. The model prompt describes the relation rule. Neither rule has independent adjudication. T2_quotes checks whether an actual explanation for a prerequisite also demonstrates the next quantity. Number occurrence is an explicit control.
* T2_order is a separate intervention on access to teaching materials. For every pair of earlier exchanges place one worked card and one inquiry for each disputed operation in either order. The path condition includes the disputed prerequisite operations on both versions. Only the worked card supplies methods. Hold all archived submissions, words in aggregate, chronological numbers and final exchange fixed. Enumerate the full Cartesian product, retaining unchanged cases. Unavoidable counts errors even with the best single response across all indistinguishable orientations. For an information bound, a reader knows the partition into valid repairs, can inspect one operation's order at a time and has to identify the repair set exactly. Dynamic programming minimizes the total reads over all assignments. Compare the best fixed order with early stopping and a fixed order that can skip uninfluential inspections. These counts concern constructed histories on the same sources. They cannot identify how a learner would have responded to an earlier worked example.

## Track 3. A student's course as one decision process

Keep the original 40-answer stratum and 150-answer entry boundaries with ties. Rebuild the joint posterior from the intervening observed assessments and solo work. Use connected components of a student's training-supported two-skill items after the stratum boundary. Each integrated item occurs once. Component membership and the submitted calendar are known in advance. The future outcomes are sealed. Independent components factor conditional on the original entry stratum. The joint state retains all correlations within a component.

An observed single-skill practice timestamp creates one appointment in its component if the practiced skill has a later integrated assessment. The candidate focus skills are the two members of its next relevant assessment, taking the union for tied targets and multiple practiced topics. Separate components at the same time proceed in parallel. Select one unused solo item in training-support order for the chosen skill. Exclude the learner's recorded items. There is no invented practice between tests. Simultaneous measurements precede any transition. Tests are passive. Each practice moves only its own skill. Exhausted inventories cannot supply an action. The run fails if the calendar has no complete legal schedule.

### What the comparisons mean

T3_students reports coverage for the entire rosters. Real-data Brier losses use all eligible integrated items after the prefix. Entry holds the solo starting state fixed, solo follows only solo answers, past starts jointly but ignores later test results, and joint uses every relevant past result. Predictions precede all same-time updates. These logs never supply policy grades.

Policy gains use all integrated items in components with a teaching opportunity. Every item has equal weight within student. Average students equally. T3_course reports percentage-point gains over no teaching. Delta is rolling minus the row policy on hidden test forms. Each policy sees public pair means for future assessments. Returned uses actual item likelihoods only after their reports. T3_returned reports its paired gains over two controls. The descriptive 95% t intervals pair learners. The Monte Carlo standard error uses replicate-level paired means.

* Locked selects the best fixed schedule. Rolling repeatedly optimizes a fixed suffix. Once spends one revision in each component at the first strict improvement. Course_once spends one revision across the whole course at the earliest such timestamp, including simultaneous changes. These stopping rules are executable heuristics. Recent retains entry beliefs, exercise counts and the latest date's signals in each component. No_tests discards all integrated score evidence including the prefix. Past_only ignores post-entry test results. Both retain practice feedback.
* Blind suffix values are vectors over joint mastery. Counts on each skill commute between tests. This permits exact deduplication for blind schedules. A contingent default must retain order. The trajectory estimator starts from the hidden expected value of the original fixed plan. On each revision add the difference between conditional hidden expectations of the new and old suffixes. Conditional expectation telescopes to the expected score. Identical random tapes are shared across policies. Extra credit for switching is zero.
* Exact_delta compares optimal contingent control against an optimized optional revision per component, choosing the default and the stopping rule on public forms and integrating the selected policies on sealed forms. Test_hidden compares the same contingent planner to one without later assessment feedback. Test_public uses the planning objective. Units exceeding the enumeration budget contribute zero to these differences, with the same denominator. Thus these are contributions of enumerated units. They do not bound hidden performance on the remaining units.
* The separate bound gives both optimizers the same form information, either public means or full foreknowledge of test forms. Split components into chains with nonoverlapping observation and decision intervals. Allow one revision per chain, which relaxes the one-revision course policy. Within a chain work backwards. Preserve a default order while waiting, stop on any returned evidence to select a new locked suffix, or save the revision for later independent units. The incremental future value of keeping the revision is the continuation credit. The optimal unrestricted value minus this relaxed optimum is a lower bound on the course-wide optimality gap under the specified model. Ignoring unenumerated independent units in the gap is conservative. Local_gap grants a separate revision to every component. Neither comparison is the observed effect on human learning.
