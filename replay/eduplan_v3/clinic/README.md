# Track 1 · Can a teacher still ask the intended question?

An optional MOOCCubeX review task, using the same eight integrated agendas as [the seminar](../seminar) and [the delivery-time pilot](../goals). The bank, default environment and earlier scores remain unchanged. All schedules give the same number of explanations. A lesson can still lose an opportunity for an unprompted diagnosis, a supported reconstruction or a transfer question. The metric counts whether the plan supplies the right context when the question is first asked. It has no deadline, assigned budget, response-time component, or estimated change to the student's ability.

## Design history and independent test

The [first protocol](protocol.md) used panel E. With just diagnosis and transfer the adaptive teacher completed 298 of 443 reviews, versus 286 with optimal FIFO. Allowing last-in-first-out (LIFO) deferral also completed **298**. A reverse topological scan can ask the failed cases first and recover the skipped cases in forward order. E informed the revision. Its results cannot confirm the new rubric.

The [follow-up protocol](repair_protocol.md) was committed before scoring F. When an answer is right but its supporting work contains mistakes, the teacher should correct the failed prerequisite examples first and preserve the student's successful examples for independent reconstruction. Only the earlier errors explicitly cited by this target call for a short historical review. A fresh question put to a student after showing the relevant solution cannot be called an unaided explanation.

For example, a student got array reversal wrong, capacity growth right and amortized costs right. In the integrated assignment the amortized-cost question can follow the repair of array reversal. Working the student's successful capacity comparison first gives away an intended part of the derivation. The teacher still discusses all three cases. A different profile of submitted marks calls for a different order.

The rule is authored for a mock oral review. The original grades do not show why an answer was correct. An error on another problem is evidence for planning a check, never proof of a misconception. Including every approach in a multi-method review is a curriculum decision. Individual courses need not require every alternative route. Worked materials in [examples.json](examples.json) are authored examples for these cues, not original answer keys or observed interventions.

## API and verifier

Keep the answer-bearing task in [core.replay](core.py). A fresh teacher receives previous returns through receive and the grade-free request and evidence map through open. Calling choose commits one previously unworked case. The teacher gets the visible packet through question, before providing the worked explanation through solution. All earlier marks are recorded, and packets repeat no marks. The teacher can always discuss any remaining case. The evaluator validates the question, historical review, named cases, worked text, correction prompts and lecture handles. It independently compares the required set of already worked sources with the actual set. There is no grade imputation in replay. Materials are shared by all policies. They choose the order, with deterministic production of teaching materials.

Three roles define which current source cases should have been worked at that point.

| Evidence | Required earlier worked sources |
|---|---|
| Current answer wrong | None. Ask for the student's reasoning first. |
| Current correct, any current source wrong or a directly cited older answer wrong | Exactly the incorrect current sources. Repair those and revisit the cited older errors, then ask for a reconstruction. |
| Current correct, no such errors | Every current source. Ask for transfer. |

These constraints are jointly feasible on a DAG. Issue incorrect cases in reverse topological order, then correct cases with gaps in reverse topological order, then transfers in topological order. A transfer cannot have an incorrect ancestor. A correct case with gaps has seen the incorrect sources, and any correct upstream case is still reserved. The audit checks this construction on each actual paper with all grades revealed. A teacher cannot generally know these groups in advance.

## Comparison

The original 22 reference cohorts estimate per-item probabilities among learners submitting the entire menu, falling back to the previous estimator if necessary. The model assumes conditional independence. Every policy sees the same evidence. In F, opening a case gives the scores on the case, its direct comparisons, its upstream methods, and the submissions traced to an explicitly cited historical item. The narrow condition removes the last file expansion.

[search.cpp](search.cpp) uses integer probability masses. A full-success branch that misses any question is worth zero. The solver retains previously seen failures still relevant to any pending target. The fixed-order optimizer enumerates prefixes with an upper bound from compatible complete papers. The adaptive optimizer branches on newly visible marks only. Immediate-first breaks ties by optimal continuation.

Each constrained teacher fits its own permutation and can skip items for free during the first pass. The second pass consumes the skipped list in its original or reverse order. Projecting a complete feasible order onto any subset preserves the pass discipline. The projected loss bounds the cost of any priority extension. When all marks are visible the remaining problem is a precedence check. Tests independently enumerate literal skip and teach actions. Python re-evaluates the exported trees, including zero-mass branches. The selector chooses the larger fitted success probability before the first action, favoring FIFO on ties. A separate post-hoc control optimizes the first case and one fixed remaining order per possible first packet. These are specific policy classes. Arbitrary rescanning and branching can express an adaptive policy.

## Results on F

The 512 new complete-run windows supplied 2,433 sampled learners. Among 944 with matched coursework, 143 contributed 425 reviews with 3,641 current case appearances. All eight agendas contributed. Direct ID matching yielded no eligible meetings. Enrollment and equivalent forms link the submissions, leaving exact offering identity uncertain. The groups share the same courses. They do not establish cross-course generalization.

| Group | Reviews | Optimized FIFO | Optimized LIFO | Fitted selector | Adaptive |
|---|---:|---:|---:|---:|---:|
| chestnut | 107 | 49 | 46 | 50 | 60 |
| mahogany | 95 | 50 | 43 | 51 | 54 |
| sequoia | 125 | 60 | 59 | 61 | 70 |
| acacia | 98 | 48 | 43 | 47 | 56 |
| **All** | **425** | **207** | **191** | **209** | **240** |

The primary four-group test passed. Full success was 56.47% versus 49.18%, a 7.29 percentage point difference. Relative to the selector, 32 reviews gained, 392 tied and one lost. Aggregating first by learner gives 27 gains, 116 ties and no losses. Leaving out any single learner preserves at least 29 additional successes. The paired two-sided descriptive sign test gives p = 1.49e−8. Six episodes included an outcome with zero fitted probability. The other 419 account for 28 of the 31 gains. Two agendas tied on totals. Even taking the better of the two realized deferral outcomes on each paper in hindsight gives 232 successes. This last check is an oracle over two fitted policies.

Fully fixed, immediate-first and one revision completed 122, 210 and 221 reviews. Planning with only the latest return or without historical grades completed 192 or 193 reviews. Both still retrieved evidence at delivery. These memory controls assume that omitted prior marks pose no known risk.

The adaptive and selector policies completed 3,079 and 2,872 first-use objectives, respectively. These are secondary results for GSR-optimized policies. After a miss, the remaining actions can tie at zero expected full success. F did not independently optimize partial credit. All plans delivered every ordinary explanation.

The default packet exposed all marks on the adaptive opening for 296 reviews. Every F menu allowed some such opening. With smaller packets that happened in 32 reviews. Smaller-packet full success was 181 versus 165 for the selector. Three groups improved and one tied, so this condition missed the four-positive criterion. The results support a conditional distinction for the defined teaching task. They cannot show that learning improved or that every lesson requires reordering.

## Reproduce

Use the local MOOCCubeX release and transfer catalogue and 22 reference cohorts described in [seminar](../seminar). Require Python 3.11+ and a C++17 compiler with unsigned 128-bit integers. Keep input data, derived records, policy trees and outputs private. The two source commands require the licensed raw data. With prepared inputs run from replay as follows.

```sh
python3 -m eduplan_v3.clinic.source RAW TRANSFER E
python3 -m eduplan_v3.clinic.replication RAW TRANSFER F
python3 -W error -m unittest -q test_clinic
python3 -m eduplan_v3.clinic.audit TRANSFER REFERENCE E results/E --panel E --study first --jobs 3
python3 -m eduplan_v3.clinic.audit TRANSFER REFERENCE F results/F --panel F --study repair --jobs 3
```

Append `--cache PRIVATE_DIRECTORY` for restartable searches. The first study runs two objectives and three information settings. The follow-up runs the GSR objective with two packet types. In summary.csv filter on cohort and ALL for pooled values. The fields gsr and pr are full reviews per review and successful objectives per case appearance. The selector comparison in the follow-up is the row with bridge, gsr, cohort, ALL, selector. Examples include failures. They are for inspection after scoring only.

## Feedback scope and Flash deployment

The [locked protocol](scope_protocol.md) and [replication report](scope.md)
cover three feedback interfaces, the previously unused submission windows
and a separate nine-controller experiment. The 2,674 reviews are an
offline sensitivity census. Only panel G was unseen for that replication.
The Flash run uses all 425 F reviews in each view. Keep the two experiments
and the older fixed-horizon environment separate.
