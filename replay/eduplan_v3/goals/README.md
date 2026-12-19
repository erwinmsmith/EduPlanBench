# Track 1 · Which instructional need gets addressed next?

This optional MOOCCubeX experiment keeps the eight integrated [seminar](../seminar) agendas. It changes what gets measured. The earlier [handoff](../handoff) test counts supported links. This experiment measures time to deliver specific instruction during review of submitted work. The paper tables, default evaluator and earlier experiments remain unchanged. See the [protocol](protocol.md) committed before evaluating D.

## What a decision changes

Each case can serve multiple goals. A goal needs a particular set of current examples, the cited historical answers, and the corresponding instructional prompts. For example, the dynamic programming Fibonacci case is used in a comparison against its recursion tree and in a generalization to a two-dimensional LCS table. A teacher who discusses Fibonacci can use either connection. The next discussion determines which comparison is ready, which diagnoses are exposed, and which unresolved needs must wait. An early mistake on loop bounds can require a revisit even when both current answers are correct.

The teacher sees only previous submissions and the request. At each turn it chooses one undiscussed case. In the primary interface that opens the student's existing grades on that case and its direct co-examples. Only grades not already exposed are returned. The single-answer check limits access to the chosen case. This interface is designed for the benchmark. The original logs supply grades and chronology. They do not record these hypothetical discussions, new post-intervention answers or gains in ability.

Use a new teacher per episode. It receives earlier blocks via `receive`, a grade-free request via `open`, chooses a number via `choose`, then emits all newly due lessons via `respond(case, feedback)`. See [core.py](core.py). A lesson names the current and earlier examples, correct anchors, and the cue, lecture, resource handle and corrective question for every mistake. A missing or unsupported lesson invalidates the trajectory. The packaged strategies share a deterministic lesson builder. Their decision is which case to teach next. Generating novel explanations and estimating mastery are outside this pilot.

The unit of service is a distinct set of current examples. Merge overlapping copies before examining grades and retain all prompts and prior evidence. Count a need when a cited earlier or current mark is wrong. Deliver it when the last current example has been discussed and the instruction is validated. A fully correct set gets consolidation. One error can affect multiple distinct relationships. The score is total one-based delivery time across needs. Each unresolved need contributes one unit per discussion including its delivery turn. All schedules have the same number of turns. There is no deadline, fitted weight, early stop or penalty for using a fixed plan. All valid schedules tie on final coverage.

## Search and validation

Empirical per-item probabilities come from reference learners who submitted the whole menu, with the previous frequency fallback. The reference model assumes independent marks. Shared evidence creates dependence across goals. Test actions only expose the actual student's recorded answers. The objective for a fixed assignment equals (number of cases + 1) times its number of needs minus the area under the cumulative count delivered after each turn. Search maximizes expected area with integer arithmetic.

- Adaptive search memoizes the discussed set and revealed failures. The revealed set is determined by the discussed set. Myopic maximizes immediate expected closures with optimal continuation among ties.
- Fixed search optimizes over all permutations using subset dynamic programming, given the relevant earlier grades. It can still personalize its teaching.
- Deferral optimizes the initial permutation and all conditional pass/teach choices. Skips cost no turns. Skipped cases must be discussed after the main pass, in skip order. Search inserts one priority item at a time. Dropping all uninserted items from any valid FIFO order leaves a valid restricted order. Free scheduling of those items thus provides an admissible lower bound on loss. Search prunes only when this bound rules out improvement. Unlimited rescanning with free skips can implement arbitrary reordering and is outside this class.
- Remaining ties favor smaller case indices in subset search. Deferral tries the unrestricted choice first and keeps the first optimal priority, starting with the optimal fixed sequence. Unseen packets with zero reference mass can fall back to the next legal priority. Report these episodes.
- Python checks every returned tree, its full probability mass, value and FIFO feasibility. Small-menu tests implement literal skip and teach actions and enumerate every priority independently. A cached policy is a replay certificate. Recompute without a cache to repeat the optimizer.
- The separate retrospective program groups D by identical agenda, available cases and relevant historical grades. It replaces the product model with the empirical distribution of complete answers in each group. Both policy classes can fit that distribution exactly. They must still act identically on identical visible prefixes. This is an in-sample comparison of the two policy classes. Per-student hindsight, in contrast, has all the marks before the first choice.

## Replay

Run from replay with Python 3.11+ and a C++17 compiler supporting unsigned 128-bit integers. Use the previous seminar and handoff data preparation for A, B, C, the integrated transfer catalogue and the 22 reference cohorts. D uses the same registered, equivalent-form matching rule. Verify complete-run receipts against a local licensed MOOCCubeX copy. Keep all derived records and policy caches private.

```sh
python3 -m eduplan_v3.goals.source RAW TRANSFER D
python3 -W error -m unittest -q test_goals
python3 -m eduplan_v3.goals.audit TRANSFER REFERENCE results --A A --B B --C C --D D --jobs 4
python3 -m eduplan_v3.goals.structural TRANSFER REFERENCE D results/structural.csv --jobs 4
```

The first audit also accepts only `--D D`. Use `--cache PRIVATE_DIR` for restartable search. The 11-item exact search can take several minutes. Reports include enrollment flow, paired per-learner and per-task costs, prefix trajectories, branch points, matched paper pairs, and examples. Do not add pooled rows to component groups. A learner may contribute to several agendas. All evidence below is offline.

## Pilot

A, B and C were used for development. The fourth panel has 116 learners and 437 seminars from 1,909 sampled records. Direct ID matching still yielded zero eligible seminars. Offering identity is unresolved. The equivalent-form analysis retains all 97 seminars with no active need.

| D group | Learners | Seminars | FIFO wait | Adaptive wait | Faster / tied / slower learners |
|---|---:|---:|---:|---:|---:|
| alder | 30 | 112 | 2,558 | 2,517 | 17 / 12 / 1 |
| spruce | 16 | 47 | 1,327 | 1,312 | 7 / 9 / 0 |
| rowan | 40 | 146 | 3,676 | 3,619 | 20 / 20 / 0 |
| yew | 30 | 132 | 3,833 | 3,761 | 17 / 11 / 2 |
| Total | 116 | 437 | 11,394 | 11,209 | 61 / 52 / 3 |

The prespecified four-group criterion passed. The reduction was 1.62% or 0.074 turns per active goal. Removing any one learner leaves at least 163 turns of total reduction. The descriptive paired two-sided sign test gives 4.74e-15. Tasks split 107 / 322 / 8. The fixed, myopic and all-marks hindsight totals were 12,529, 11,383 and 11,031. With only the selected mark visible the gap shrinks to 30 turns (12,124 versus 12,094, 26 / 75 / 15 learners, sign p = .117). Interpretation depends on the information interface.

Additional diagnostics after scoring D follow.

- The retrospective audit found strict gaps in 15 of 81 groups, 42 of which had more than one distinct paper. Totals were 11,225 for FIFO and 11,163 for adaptive. The remaining 66 groups admit a tie. Four deployment episodes contained marks with zero fitted probability. The other 433 account for 160 of the 185 turns.
- Planning from only the last return cost 11,644. Using no prior notes for planning cost 11,649. These controls assume no proactive revisit for missing history and retrieve notes at delivery. Relative to the latter, full history saves 691 turns on prior-only goals and 20 on mixed goals but costs 271 on current-only goals. First correction of each distinct current error also takes longer with history (2,893 versus 2,749). The usefulness of memory depends on which instruction we value.
- Across 965 pairs of papers differing in exactly one current mark and matching on all relevant history, adaptive changed order in 912 and FIFO in 870. These overlapping pairs are descriptive. The differences do not establish a causal effect of instruction.
