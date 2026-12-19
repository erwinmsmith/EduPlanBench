# Track 1 · Review across assignments and chapters

An opt-in pilot on MOOCCubeX. It keeps the original 300-task bank, runners, paper tables and earlier study definitions. See [the protocol](protocol.md) for the two stages and [the conference task](../conference/README.md) for validation and optimization.

## Reproduction

Use CPython 3.13 from replay/ and verified local inputs for [transfer](../transfer/README.md) and [assignment recovery](../offering/README.md). Use different folders for transfer, returns, reports and prior studies. This requires the original data and enrollment sources. Keep all generated files private.

```sh
python3 -W error -m unittest -q test_unitreview test_conference
python3 -m eduplan_v3.transfer.source /local/MOOCCubeX /local/transfer
python3 -m eduplan_v3.unitreview.source /local/MOOCCubeX /local/transfer /local/units
python3 -m eduplan_v3.unitreview.audit /local/transfer /local/units /local/reports
```

The last step uses only the derived catalog and derived caches. No paid API, simulated student or model fit on the new outcomes. The source checks disjoint learners, block hashes, answer receipts and enrollment. The ten prior groups supply the empirical policies. North and south form the first pilot. East and west test the chapter and rolling designs separately. Labels are arbitrary file samples.

## What a teacher can do

Receive real marked submissions over time. At a review, the teacher knows the case identities and earlier targets. Select a returned question to inspect, observe its actual binary result, then choose again or deliver a discussion plan. An earlier error calls for a successful comparison. An earlier success calls for a contrasting error. One inspected example may serve several links. Without the contrasting outcome, inspect every candidate and compare like results. A valid pair begins with an explanation if possible and a correction includes the designated lecture. There is no imposed budget. This is a selective discussion, so a valid lesson can leave other mistakes unaddressed.

* core.recover uses the assignment slot after the existing enrollment match. Reverse only complete-form ordinals built from title, location and the fingerprint of content, options and key. Check chapter and preserve earlier unique assignments on incomplete forms. Ignore grade conflicts and retire stems on first exposure. Never infer events from order in the catalog. Direct uses original exercise identifiers. Extended also accepts a unique enrolled complete-form match, without resolving the semester.
* rubric.json identifies questions asking for asymptotic runtime in two data structures courses. A narrow operation is a manually reviewed family, such as binary search tree search or string matching. Broader transfer concerns runtime analysis across algorithms. Related subquestions use their parent context. Exclude ambiguous repeated heap subquestions in the upper course. The lower course has separate items for incremental and bottom-up construction. The labels and follow-up prompts are design annotations without independent expert validation.
* lectures.json maps every item to an official course lesson and a concrete follow-up. materials.resolve verifies each course code resolves to one physical video. materials.explain renders the steps into activities. This additional content mapping was made after inspecting the policy results. It leaves all case menus, grades, costs and policy choices unchanged. An instructor can ask the student to derive the cost of repeated copying for vector growth and distinguish it from a single deletion. The logs do not contain the student's response to that prompt.
* course_replay runs a persistent teacher over the rolling stream. The next batch stays sealed until reached. Only after the lesson closes does the entire current batch become available as history. The runner checks aggregate equivalence to independent replay. The other panels are independent review requests with a fresh notebook per task. Never leak answers across related tasks.
* Personal replay uses the student's own history and work. Anonymous archive preparation instead takes every intact matching response vector from earlier groups, at most once per donor, allowing extra items. Only selected examples and their roles carry into the recipient's final discussion. No donor mark is credited to the recipient. The archive is a constructed, known distribution. It is separate from held-out personal evaluation.

## Panels

| Name | History | Sealed material |
|---|---|---|
| cumulative | All earlier lower chapters before the first relevant return in this chapter | Once per student and chapter, all submitted runtime problems in it, reviewed after the last |
| chapter_pair | Each prior chapter separately | Same as cumulative |
| rolling | All earlier work up to the earliest current curricular rank | Current return only |
| rolling_pair | One such prior chapter at a time | Current return only |
| transfer | One earlier return at a time | Current return only |
| operation | One earlier return on a narrow operation | Same operation in current return |
| portfolio | One earlier return on a narrow operation | Completed work on that operation from split to end, sealed for retrospective review |
| transfer_triples and operation_triples | Same as corresponding single-return task | Exhaustive three-item subsets, the minimum size for a second choice |

Return intervals never overlap the history. Portfolio and chapter reviews freeze the background before opening the assessment window. No decisions are backdated. The precise lag measures previous returns before that window. Paired requests, triples, chapters and panels reuse grades. Count students separately.

## Interpreting outputs

* coverage.csv includes original versus recovered responses and the old narrow-link control. personal.csv reports valid policy inspections, wins and losses aggregated by task and learner. Chronological means course-local catalog order. Fixed and adaptive use the same reference distribution and historical directions. Ties favor the fixed sequence. Both can stop after finding all requested evidence. Complete repeated scanning with state-dependent filtering can implement the adaptive teacher exactly.
* memory.csv reports empirical ceilings for recovering each earlier role, and separately the smaller set of needed directions. Identical observations include old roster shapes, the last k graded batches, menu and current shape. The peek control grants the entire current return. Depth is the first suffix with no observed collisions. It measures batches in this sample, not days or a required architecture.
* archive.csv reports exact optimal counts on the known reference set, including a one-pass order with arbitrary conditional deletion. A strict witness requires an improvement over even that filter. A root pair also requires disjoint optimal first choices between matched histories. examples.json contains these diagnostic cases with one-based item numbers. bound.csv gives separate hindsight bounds on the actual personal records, including conditioning on full history. Empirical policies cannot claim a population advantage from these bounds.
* instruction.csv deploys a fitted conditional deletion rule on unseen personal records. It can fail to certify missing evidence on a previously unseen pattern. Report invalid tasks alongside total inspections. filter_missing counts unopened items on invalid records. For a fixed first binary outcome every unfinished transcript repeats that outcome, so one subsequence per outcome is sufficient. The fitted optimum is checked against a separate exhaustive deletion search. Among tied optima, unseen behavior can differ. Counts of distinct current errors selected for correction are per review. replaced counts changes in those sets. lessons.json has private rolling traces when the order or evidence differs, using zero-based case indices.
* playback.csv separates full timed topic cues from any positive recorded segment of the designated lecture entirely between two submissions. Use the first subsequent eligible return after each mistake and average ties. Match course, error and follow-up items, additionally matching all earlier work for the past control. As in the conference pilot these are observed associations and consistency-only bounds for playback. Unobserved attention, enrollment and practice selection remain. The teacher was never assigned to these students. Causal learning gains from its advice are unobserved.

## Small-sample outcome

The two confirmation groups yielded 90 and 23 cumulative reviews. Adaptive versus fixed inspections were 231 vs 239 and 62 vs 62. The primary replication criterion was missed. In the secondary rolling study, adaptive versus fitted one-pass deletion used 369 vs 373 and 146 vs 148 inspections. Both completed every rolling review and course order alone used 145 in the second group. Adaptive and fixed selected the same number of distinct current errors for correction in both groups. All confirmation tasks relied on the extended roster. Claims of better teaching or a universal need for replanning would exceed these observations.
