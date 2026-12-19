# Track 1 · Active review and teaching materials

This opt-in MOOCCubeX pilot extends [longitudinal review](../longitudinal/README.md). The original bank, score definitions, paper tables and runners stay intact. The [protocol](protocol.md) records what was designed before and after inspecting the new cohorts.

## Reproduce locally

Use CPython 3.13 in replay/ with the verified bank, [course pilot inputs](../curriculum/README.md) and [assignment inputs](../offering/README.md), including the enrollment file. Follow the source data terms. Keep the caches, reports and playback records private.

```sh
python3 -W error -m unittest -q test_conference
python3 -m eduplan_v3.transfer.source /local/MOOCCubeX /local/transfer
python3 -m eduplan_v3.conference.source /local/MOOCCubeX /local/transfer /local/returns
python3 -m eduplan_v3.conference.audit /local/transfer /local/returns /local/reports
```

The last step uses the catalog, slots, ten sampled cohorts and their relative cue playback caches. No model service is required. Source construction verifies samples, enrollment, answer receipts, disjoint students and curriculum links. Direct and extended overlap. The latter includes uniquely placed equivalent complete assignments and cannot verify a particular semester. The labels spring and autumn identify file samples, not seasons. Train on the original eight cohorts, evaluating each new cohort separately. For exploratory checks within the original eight, leave the entire target cohort out of training and the reference bank.

## A teaching task with two stages of evidence

1. Receive the learner's complete earlier work in chronological batches, one at a time. Only at review time does a menu identify which cases to revisit. A review concerns one curricular topic shared by an earlier assignment and a newly submitted one. Each eligible old case must have a different stem and come from the same or an earlier syllabus chapter. Every relevant question has topic-aligned video material. An error requires an aligned lecture, a success calls for explanation, and a positive example comes first in a contrast. Topic co-occurrence alone does not establish transfer of an identical operation.
2. Before seeing the whole new grade vector, choose one item at a time to inspect. For each earlier error seek a successful comparison. For an earlier success seek a failure to examine. Reuse a witness across relevant cases. Without contrasting work, inspect all available cases to establish absence, then conduct a joint correction or compare successes. A single opening discloses only the selected real result. The teacher cannot query a case twice. A learner-specific notebook supplies earlier marks. No fixed budget, discount, simulated marks or artificial success probabilities are used.

Two separate applications of this task follow.

* **Personal replay** uses only the target's own records. Use core.generate and core.play with a fresh teacher per conference. The teacher receives prior returns, the menu and the inspection transcript. Evaluator records including elapsed times and hidden grades remain private. Different conferences are independent replays. Do not carry an answer learned in one conference into a parallel question about the same assignment.
* **Reference preparation** uses another cohort's anonymous work to prepare a case discussion. The recipient has already submitted the corresponding questions. Their grades stay sealed until preparation finishes. The reference is one actual intact vector on the same course, topic and ordered question menu. All eligible reference vectors receive their original multiplicity. For each recipient, enumerate the complete matching bank without identifying the selected record to the teacher. The teacher knows the bank distribution. After preparation, open the recipient's actual marks, keep the selected material and update its teaching role for that learner. The closing lesson is scored against that learner's own responses. Use archive.teach. This is an explicitly constructed instructional activity. No peer grade becomes a recipient outcome. It does not imply that students met, saw one another's answers or experienced the proposed instruction.

## Which shortcuts survive?

Validity and inspection counts are separate. All reference controllers can finish. A mixed past and at least three current cases are necessary for branching after one answer. A delayed branch has an intervening real batch after the most recent relevant old case. Report all episodes, branching episodes and delayed branches separately.

Orders are learned per course, topic and current question menu from training marks. A fixed priority can use both types of earlier evidence to select its order and stop whenever the proof is complete. The adaptive teacher uses the exact same empirical objective. The first binary mark leaves at most one type of evidence missing. Until it appears, all continuing responses are identical. Thus a first choice followed by one permutation per binary result is sufficient for an exact adaptive optimum. A subset recurrence minimizes the sum of inspections for a common fixed permutation. Equal-cost plans keep the fixed order. Unknown menus default to course-local case order.

The stronger skip bound enumerates every fixed permutation when necessary. At each position the teacher may abandon a still useful item, using the observed transcript and the entire empirical support. A skipped item cannot be recalled in that pass. Unproved absences are invalid. Each recipient may have a different optimal strategy. If the optimal adaptive cost is lower even here, no single-pass deletion rule attains the same efficiency. Arbitrary repeated scanning with arbitrary state-dependent filtering can always admit just the next action of a replanner. The rescan implementation demonstrates this equivalence. Enumeration is intended for small menus.

The memory control retains every submitted item identity and every assignment boundary. For each visible suffix, find the most common earlier grade vector within identical observations. This is an empirical ceiling on correct historical role assignment before opening an item. In the reference task the selected vector conveys no identifying information about the recipient. The peek control additionally gives the teacher the entire new recipient paper. Do not interpret pre-inspection bounds as bounds after inspecting the target's own answers.

The most stringent first-choice check matches two recipients with identical rosters and most recent graded work. For each possible first inspection, optimize subsequent choices. The two sets of minimum-cost first actions must be disjoint, and at least one recipient must have a strict improvement over the one-pass skip bound. These are structural witnesses, not a prevalence estimate for other courses.

## Logged playback

Use the first subsequent batch with a relevant distinct question for each historical error. Average tied outcomes within the batch. Require an entire matching timed subtitle cue on an aligned video strictly between the old batch closing and the next opening. Use the logged speed and the assignment source's local clock convention. Missing playback means no qualifying cue was logged. A cue cannot establish attention. Match by course, missed case and complete follow-up item set, first by topic and separately by reviewed operation. The past controls also match every earlier graded paper through the error. Standardize observed rates to the common distribution of strata with both exposure states.

For binary logged exposure and an outcome in [0,1], even assuming consistency, fill each unobserved potential outcome with either endpoint to obtain worst-case bounds. The lower bound sums observed exposed outcomes minus one for each exposed row and subtracts observed unexposed outcomes, then divides by the overlap row count. The upper bound adds one. This is an identification interval, not a confidence interval. It pertains only to logged viewing in this selected overlap sample. Neither viewing nor the proposed agent was randomly assigned. Unobserved engagement, enrollment, prior knowledge and return selection can confound any association.

## Outputs

* coverage.csv, policies.csv and bounds.csv cover personal replay. The latter grants hindsight by menu, topic history or every earlier paper. Report student-level gains and losses separately from episode counts.
* memory.csv and curves.csv give pre-inspection consistency ceilings. archive.csv gives matching coverage, inspection totals, changed material choices and strict witnesses. Changed corrections count pairings where at least one selected old-to-current link involving a current error changed.
* alignment.csv and aligned_replay.csv restrict old links while retaining the whole current menu. Chapter requires one shared chapter. Operation requires an existing reviewed operation link to every candidate. examples.json contains private witnesses. Cases are one-based, indices into orders and trees are zero-based, and elapsed gaps are in seconds. First-choice witnesses can overlap other counts. Multiple topics, recipients, marks, and reference pairings reuse records.
* exposure.csv covers playback, overlap, associations and bounds. Empty estimates mean no overlap.
