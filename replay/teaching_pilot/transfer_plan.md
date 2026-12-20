# Responding to new reasoning and planning for application

This opt-in study follows [Choosing an instructional response and checking both skills](choices.md). It keeps the same MathDial exercises, provisional annotations, XES3G5M first attempts, KT fit, learner lists, exercise bank and original appointment budget. It does not change any released game or leaderboard. All controllers run offline.

## Reproduction

Use the environment and private inputs described in [the preceding study](choices.md). Run from the replay directory.

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m unittest -q test_transfer_plan test_choices
python -m teaching_pilot.conference_study "$T2" "$MATH" "$OUT/conference"
for task in exam_study exam_check
do
  python -m "teaching_pilot.$task" "$CACHE" "$PROD" "$XES_RAW" \
    "$OUT/expanded/T3_fit.json" "$OUT/$task" --reps 512
done
```

Both KT commands accept `--limit 30` to use the first 30 learners of each existing list. Repetitions control Monte Carlo precision. Start with 128 for a quick check. Neither argument changes a teaching threshold, KT parameter or score. Source dialogues and learner data stay local. Indices identify rows within a list. Each measurement model reuses the same individuals.

## Track 2. Respond now and prepare the next lesson

When a student explains a calculation downstream of a disputed quantity, an instructor needs to respond to the explanation and still repair its inputs. The handout has the following obligations.

* Carry forward the earliest unresolved step on each dependency path. A newly submitted argument gets feedback even if it deals with a later quantity. Its card names all unresolved prerequisites that need attention first. Do not duplicate an active card.
* Ask for the setup, revisit the relationship, check arithmetic or request a justification according to the state of that quantity. On regression, retrieve an earlier independent demonstration where available.
* A newly discussed step with a sufficient derivation can be used on the existing transfer probe. If a misconception was previously expressed, compare that claim and the correction. A step does not keep requesting a fresh probe on turns that do not discuss it. The assisted condition tracks when a teacher supplied a value or method and requests transfer before crediting a dependent answer.
* Quote only current or earlier statements. Any equivalent source during the same unresolved state is acceptable. A comparison can use any qualifying older example. Repeating an established quantity without a derivation does not revoke earlier evidence. There is no reward for making changes or citing the most recent line.

The hypotheses concern lesson preparation on fixed logged replies. Each session is independent. Learner replies in MathDial are role-play. The 533 quantitative sentence labels are provisional project annotations without independent educator validation. The original action labels and segmentation are documented in [the previous study](choices.md). The reference process is one proposed instructional rubric. It does not determine the effect of sending the cards to a person.

`T2_conference.csv` reports complete handouts (`valid`) and decisions without line identifiers (`activities`). The latter checks quantities, activities and prerequisite lists. All 271 turns count. `stages` and `comparisons` count turns with at least one deferred or contrasting item. `changes` counts transitions with a different agenda. `claims` omits the teacher assistance log. `relation` gives the same assistance records to every controller. The sentence reader is unchanged. The exchange reader uses the preceding teacher question and a single softmax over all step and conclusion combinations plus one abstention. It uses a unit quadratic penalty without tuning. Each test problem and every associated dialogue are excluded from fitting.

| Field | Information or decision restriction |
|---|---|
| words, digits, form | Retain all quantitative sentences, their numerical content, or numerical and surface features |
| latest, previous, hybrid | Current exchange only, last two exchanges, or current text with earlier numbers |
| static, once | Keep the first predicted plan, or switch once to a new prefix prediction at the best retrospective time |
| reactive | Read the latest submission every turn with the first learner snapshot |
| first_change, learned | Refresh that snapshot once on the first activity change, or choose an absolute turn or that trigger using reference readings of other problems |
| reactive_once | Best retrospective time for a single snapshot replacement with current responses always enabled |
| oracle_static, oracle_once | Best constant or two consecutive plans with answer keys and hindsight |
| perfect_reactive_once | Retrospective snapshot timing with the correct local interpretation of every sentence |

A replacement snapshot contains the entire visible prefix through the chosen turn. Subsequent replies can be handled immediately but do not enter the stored file. Retrospective times are selected per dialogue and metric. They are diagnostic bounds for these controller families. For learned timing, only the training problems' reference readings enter schedule selection. This prevents indirect reuse of the test labels through other folds' predictions. `T2_conference_effects.csv` averages paired differences first within a session, then within a problem and finally across problems.

`T2_depth.csv` replays the sentence reader without the assistance log for every contiguous suffix length up to the longest dialogue. The draft and graph remain visible. `truncated` counts prefixes longer than the window. The two perfect columns replay the same state update with reference readings. Within the same starting problem, group identical observed suffixes of quantitative student sentences or teacher questions paired with those sentences. Sum group size minus the most frequent required activity list. The resulting `student_min` and `exchange_min` are finite-sample error lower bounds only for deterministic functions of those inputs without session IDs or a clock. Errors from reconstructing state with a window alone do not establish such a bound.

## Track 3. Check components and application on the same path

A pair with both reserved component checks retains them. If its tag combination also has a joint item absent from the learner's entire record, the proposed assessment asks for all three. The hidden joint check averages over all unused alternatives of that pair. Without a spare joint form the original two checks remain. Each pair contributes one pass indicator. Conditional on the same latent state, the simulator assumes independent response draws for different exit items. The public forecast of the extra check uses training calibration on the learner's scheduled item identities for that pair, excluding the unused alternatives. No response from the evaluation period enters this forecast. Ordinary component and diagnostic profiles retain the catalogue means used in the earlier study. Those means can include items in the exit pool. This is a test of unseen items for a learner, not generalization to an uncalibrated item bank.

The controller can schedule a practice item for any live skill with stock. All simultaneous assignments precede all marks at that time. The joint KT state and the exercise transition law are unchanged. For each sampled action path, the grader accumulates conditional increments in each pass probability against no practice. Expectations telescope because conditioning on a diagnostic mark leaves the unconditional expected score unchanged. A negative gain is possible. Read gain columns in percentage points. Add the corresponding `start_*` mean on the same learners to obtain the expected level.

| Endpoint | Denominator within a learner |
|---|---|
| exit | All scorable pairs, requiring all available checks |
| components | The two reserved checks on every scorable pair |
| integrated, matched, triple | The same pairs with an alternate form, scored by the new item alone, both components, or all three |
| fallback | The components for pairs with no alternate form |
| dated | Originally scheduled joint quizzes, with only strictly earlier practice credited |

`T3_exam_students.csv` includes everyone, even when an outcome is undefined. `T3_exam_effects.csv` compares paired learner means and reports a separate paired simulation standard error. The same learner seed and draw order apply to all policies. Report both lists separately.

* `full` optimizes the announced all-available pass probability one practice at a time. `fixed`, `recent` and `without_pairs` alter feedback access as in the earlier study. `frozen_partner` averages the other skill over the entry distribution when computing a practice gain. `blind_bound` relaxes fixed schedules using sealed parameters. `review_bound` covers a single greedy revision of the public default with optimistic timing. Both bounds refer only to the new exit objective.
* `separate` and `double` reproduce the earlier component sum and component conjunction. `sum` adds the joint item as an additional expected correct response. `switch` substitutes a single joint check where possible. The `focus_*` controls restrict public priorities to pairs with an alternate form. The same scorer and action menu still apply.
* At each appointment, use the marginal recommendation at the current public belief as a reference. Consider only alternatives whose predicted one-step effects on both component conjunctions and alternate tests are at least as high. `protect_transfer` prefers component gain among these, `protect_components` prefers alternate gain. The other objective and then the marginal gain break ties. `protect_groups` additionally compares component gains separately on pairs with and without an alternate form. `protect_static` uses the same constraints but averages partners at entry. These local comparisons cannot guarantee any terminal gain.

**Allocation check.** In `T3_allocation.csv` first compute a fixed marginal schedule before seeing any marks. Retain every assignment to a skill touching any fallback pair, including the date, exercise order and topic. Only other slots can move, and only among the remaining skills. Every policy receives exactly this restriction. Check these identities on every path. No fallback practice exposure can change. Small differences in its estimated gain are sampling noise from conditional scoring. With this restriction both component constraints coincide on the eligible actions. The matched control for a frozen partner is therefore `protect_static`. Show the unrestricted experiment alongside this diagnostic.

**Logged check.** In `T3_later.csv` predict every original post-entry first attempt at another joint item on a previously assessed pair, before receiving any same-date answers. Report Brier losses for all marks, removing post-entry joint marks, or replacing the joint posterior by its two marginals only at prediction. Each item appears in the union and in one disjoint stratum according to whether zero, one or two of its skills received single-skill practice strictly between those assessment dates. These checks assess prediction on observed schedules. They cannot identify human outcomes of alternative interventions.

All intervals are descriptive paired 95% Student t intervals without multiplicity correction. The same samples have been used for development. No results in this study replace a model-driven leaderboard.
