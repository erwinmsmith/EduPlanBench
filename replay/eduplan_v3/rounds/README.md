# Track 1 · Live comparisons across a complete assignment

An optional diagnostic using the existing [MOOCCubeX review data](../unitreview/README.md). The [protocol](protocol.md) separates exploratory work, first evaluation and replication. No change to the 300 tasks, paper tables or previous runners.

## Run

From replay/ with CPython 3.13, the verified transfer catalog and original data described in the [assignment pilot](../offering/README.md), use private empty cache and report folders.

```sh
python3 -W error -m unittest -q test_rounds test_unitreview
python3 -m eduplan_v3.transfer.source /local/MOOCCubeX /local/transfer
python3 -m eduplan_v3.rounds.source /local/MOOCCubeX /local/transfer /local/rounds
python3 -m eduplan_v3.rounds.audit /local/transfer /local/rounds /local/reports
```

The audit needs the derived catalog, placements, lecture mapping and 18 derived cohort files. Source reconstruction checks file ranges, receipts, registration, disjoint learners and complete assignment coordinates. Keep local records and reports private. No model service or synthetic grade generation. The first 14 groups provide the reference data. Alpha and beta were evaluated before specifying the independent-pair check. Gamma and delta were reserved for replication. Every model in both phases uses only the same first 14 groups.

## Active teaching

Retain every learner-chapter in unitreview.core.chapters' cumulative panel. Prior lower chapters close before this chapter's first relevant return. The review takes place after the student has already submitted the chapter. No previously hidden answer is assumed to have occurred because of the teacher. The 77 reviewed questions concern running time. The two courses, 44 lecture mappings, course-local handles, duplicate controls and eligibility rules are unchanged. Direct requires exact exercise ownership, while extended also permits a unique enrolled match on the complete form. The extended sample cannot verify the semester.

Each earlier case can be the requested starting point. Reveal that identity only after streaming the history. Run each request independently and average within the learner-chapter, including singletons, ties and uninformative outcomes. Totals can be fractional. A live step commits the next case and prompt before reading the result. A success can be explained and an error gets its designated correction. A transition from an error to a success also returns the original question for explanation using the new example. Equal grades allow joint correction or comparing methods. Every policy handles every current item. core.replay verifies the requested question, context, teaching mode and lecture IDs. Feedback consists of logged marks and proposed activities. The data do not supply student responses to the prompts.

## What can a fixed plan do?

1. Count consecutive changes of grade starting from the requested case. A case between two opposite grades can participate twice. A fixed order may depend on the starting grade. Even a filter that knows all answers cannot increase this count by deleting cases. Every surviving change needs at least one original change in the intervening interval. Those intervals do not share an edge.
2. For independent pairs retire both members after a contrast. After like results, keep the newer case available. The earliest eligible transition ends no later than the first pair in any disjoint ordered solution. Repeating this exchange gives the maximum disjoint count. A deleted subsequence's disjoint pairs occupy disjoint intervals in the original order, each containing an adjacent change. Deleting items cannot improve this count either. Each member remains fully graded.
3. A second pass can reorder cases. Defer optimizes the entire initial permutation and the choice to review now or postpone each item. After one pass every postponed case is handled in its original relative order. Arbitrary repeated scanning with stateful filters can emulate any adaptive policy. The rescan check verifies identical traces. A teacher free to read all results and pair retrospectively has no need to solve the same online problem.

## Policies

For each menu, every prior learner with the whole menu contributes one intact vector. Fixed and adaptive use the same item frequencies. Their expected values assume independent marks for planning only. The actual marks are never resampled. With N observations and c correct for an item, the controller branches with integer weights c and N minus c, adding the immediate comparison and the optimal continuation. Fixed maximizes the expected sum over permutations by a subset recurrence on the last item and remaining items. Defer additionally tracks its outstanding queue. Pairs retains an empty state when a comparison closes. Pair fixed enumerates all permutations and propagates the probabilities of an open error, open success or empty state. All optimizations use exact integers. Ties prefer the earliest case in the ordered menu, or immediate service for a defer decision. Without support fall back to catalog order.

Greedy opens the item most likely to contrast with the current grade. In pair mode, when no case is open, use easiest, hardest, closest to equal odds, or catalog-first. Joint policies use the prior empirical distribution without independence. Joint adaptive conditions on all observed answers, falling back to catalog order on unseen branches. Support certificates maximize future contrasts over the prior vectors. Myopic bounds permit optimal tie-breaking at every locally optimal move. They describe the known prior library, not an advantage on unseen students.

## Reports

* coverage.csv gives learners, requests, distinct chapter reviews, items, errors and support. policies.csv reports live links, both directions, distinct current errors with a successful neighbor, availability anywhere, subsequent successes, all assigned corrections, total earlier inspections per error and the anchor-free check. For the pair policies read only pairs, repaired and matched_operation. The last field counts comparisons with the same nonempty reviewed operation. No broader transfer qualifies.
* paired.csv aggregates signed differences by learner within each sample, with wins, ties, losses, worst leave-one-learner-out change and a descriptive two-sided sign test. Students share fitted policies and curricula. Do not count anchor requests as independent observations.
* evidence.csv matches old rosters, last full grades, current shape and requested identities. A strict pair hides different earlier grades, has disjoint optimal first choices and gains over every fixed order on the prior archive for at least one history. Depth measures the shared suffix. The exact-history check separately matches all prior grades on new students. examples.json includes private certificate summaries and the most delayed winning and losing request per group. Item indices are zero-based. Examples and first-choice witnesses reuse records.
* Secondary checks in refit.csv leave each original group out. conditional.csv fits both marginal planners only to students matching the requested mark where available. hindsight.csv uses the target outcomes to choose among tied training optima or all possible common orders for each menu and anchor grade. These are diagnostic ceilings within those groups, never deployable policies. support.csv gives independent results by prior menu and initial mark.
* After examining the independent-pair results, strands.csv tests whether general comparisons crowd out matching procedures. Keep one pending case per narrower operation, initialized from the most recent eligible mark with ties broken by course order. Also keep the general request. Each new grade updates the general discussion and only its own applicable operation. Optimize independent pairs within procedures first, then across the whole chapter on exact ties. Report these ledgers separately because they can reuse evidence. Myopic chooses the best immediate pair in this priority order with globally optimal tie resolution. This is exploratory.

## Outcome

Across 106 learners with 484 chapters in four new groups, the two fitted marginal policies gave 514.07 fixed and 541.37 adaptive live contrasts. The greedy feedback rule tied the full planner in each group. The independent-pair check in gamma and delta produced 206.18 fixed and 209.90 adaptive, with only three learners gaining. The extended roster supplied all cases. The direct panel produced none. These results support responsiveness in this protocol. Completion alone, general planning superiority and student learning gains remain unestablished.

See also the [cross-assignment prerequisite exam](../derivation/README.md) for a separate test of contingent lesson design.
