# Who supplied a solution, and when to prepare a later skill

These are optional, small design studies. They do not overwrite the released tasks or the tables. Use the same Python environment and private releases as the [earlier handoff experiments](bridges.md). The local tests use synthetic records.

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m unittest -q test_reasoning test_bridges
python -m teaching_pilot.fading "$T2" "$MATH" "$OUT/follow"
python -m teaching_pilot.preparation "$CACHE" "$PROD" "$XES_RAW" "$OUT/expanded/T3_fit.json" "$OUT/prep"
```

The expanded fit comes from the earlier crossover command with --expanded. The preparation run repeats estimation on the training folds and checks the entire calibration against it. Use the original roster and the matching cache.

## Track 2. A worksheet that can change after each reply

Use every session of the original first twenty MathDial problems with step annotations, including ambiguous problems. Keep the assumption flag. Sessions are role-play dialogues. They cannot establish human learning. Each new teacher message and learner reply arrives once. The agent keeps its own notes. The reference graph, initial work, assessed draft and exercise bank are common to all views. Hidden revisions, grades and source identifiers stay in the evaluator.

The educator prepares the next worksheet. Rebuild a faulty relationship, verify a calculation, ask for missing justification, request an independent transfer exercise after support or move on. FollowUp.show returns the current exchange and shared inputs. FollowUp.submit replaces the entire plan and returns the selected instructions. Grading starts after the last submission. Exact measures agreement on all currently actionable branches. Valid accepts a nonempty subset of the correct actions. Unsafe counts releasing a learner with at least one outstanding need. The evaluator does not reward length, turn count, citing the archive or choosing a particular learner.

The draft supplies a state for each quantity. Existing learner annotations replace only revised claims. A withdrawn step loses credit. An earlier demonstration matters when the learner subsequently supplies a correct step without having established it independently. A teacher restating an already established result does not remove credit. A corrected step after disclosure prompts a new independent exercise, even if the learner repeated it multiple times. The rule conservatively treats the same item as exposed throughout. An unresolved prerequisite blocks work on its descendants. No outcome on a proposed new exercise is simulated.

The new fading.json contains symbolic follow-up exercises and teacher annotations. Each given or worked entry contains session index, exchange index and one or more step indices, all zero based. Given marks supplied results. Worked marks explicit methods rather than a generic question or restatement of the problem. Relation uses both sets. Value uses only supplied results for sensitivity. The default is a proposed rubric, without independent adjudication. The same Flash outputs are rescored under the two rubrics.

OfficeHours.observe exposes one exchange, a possible material and whether the record is exhausted. Calling act without a plan consumes the next available exchange. Calling act with a plan closes the record irrevocably and returns the actual activity text. The early handoff policy releases once its estimated claims are all correct, including those needing a fresh transfer exercise. The wait control reads to exhaustion. Resolved counts correct plans at a point where every relationship is correct. Referral counts exact repair plans at exhaustion when work is still incorrect. Premature counts stopping early with incorrect work. Report turns used and unsafe releases separately. The policy changes the evidence collected and the follow-up assignment. The archived replies do not change in response to new actions.

### Shortcut measurements

* T2_moves reports all prefixes and final decisions by session. Logistic policies leave the entire problem out of fitting. The direct classifier estimates each node. The second family estimates demonstration and learner change separately, propagates their distribution in time and uses the most probable status per node. Now restarts from the opening, trace retains history. Digit uses number matches, quantity structure and the common draft. Text adds lexical evidence. Semantic methods use evaluator annotations to check information loss. Semantic_history is an identity check.
* T2_lookup groups prefixes within a problem. Repeated counts input groups of size at least two. Disjoint means some pair within a group has no common acceptable next action. Exact and single misses are unavoidable errors for a best in-sample lookup with the indicated information. A unique last exchange gives no collision evidence. T2_examples pairs repeated worksheet edits within a session, which need not have identical wording.
* T2_access is a controlled evidence test. For each computed step at every exchange, compare asking for the operation with supplying it before the teacher message. The numerical operands match and upstream results stay symbolic. Keep every submitted document fixed, including contributions already supported. Before_last excludes the final material slot. With_action gives the reader the card type and timing. Ignore and always assume neither or both variants are demonstrations. Paired requires both plans exactly right.
* T2_order uses schedules(k, left, right) in OfficeHours to specify two cards for the same quantity. Exchange their order at every pair of slots strictly before the final exchange. This preserves all dialogue, the last full observation, every digit, the bag of words and the cumulative help set. The batch scorer integrates these alternatives directly from the same event sequence. Both requires two exact plans. Rank treats the first-position demonstration as immediately available at opening, the second-position demonstration as arriving after the record. Both readers know the template action. Rank_pair_misses is a stronger in-sample bound for an observer who knows the original transcript, step and card order but loses their positions relative to student work. Rank_move_misses allows one correct action per side.
* Neither card audit creates an observed learner response to an alternative intervention. Different assignments follow from the proposed evidence rule. Pair counts reuse sessions and are neither independent students nor a natural prevalence estimate. A correct finite notebook can be sufficient. No task requires a verbatim transcript.

### Optional model check

These commands export inputs locally. Sending them to an external service requires permission to use the source material there. Keep the request files, responses and credentials private. A live run uses the same Flash settings as the earlier runs. The worker takes the credential from standard input and a maximum request count as its argument. Run it inside each export directory with a trusted secret provider. It resumes by input digest. Do not mix the directories.

```bash
umask 077
python -m teaching_pilot.fading_flash "$T2" "$MATH" "$OUT/direct" --export
python -m teaching_pilot.exchange_flash "$T2" "$MATH" "$OUT/exchange" --export
# After each matching answers.jsonl has been collected
python -m teaching_pilot.fading_flash "$T2" "$MATH" "$OUT/direct"
python -m teaching_pilot.exchange_flash "$T2" "$MATH" "$OUT/exchange"
```

T2_flash directly requests a final plan under four views. Latest includes both members of the last exchange. Teacher_latest retains earlier teacher messages. Numbers keeps the numerical dialogue sequence in speaker order. Empty or malformed plans fail. T2_exchanges instead queries each distinct single exchange once per view as an event reader. Only this pair and the common opening material are sent. A parser failure supplies no new event and is counted. The same estimates serve all memory policies. Teacher_latest retains the teacher evidence and resets learner claims. Ignore_teacher drops all teacher events. Count extraction hits once per view using one rubric and one memory policy. T2_consult reuses the reads in the binding handoff protocol. Never read future answers at decision time. Grades require an exact match to the input digest set and declared model.

## Track 3. Preparing for A+B and A+C

Keep the original 150-response boundary, simultaneous dates, solo knowledge filter, entry strata and transitions. Take consecutive integrated tests sharing A and changing partner from B to C. Tied conflicting partners break the chain. The early decision can now teach A, B or C. C consumes an unused C exercise and its response updates C only. Its immediate A+B effect is zero. A+B observations jointly inform A, then practice on A or C continues before the second test. Both assessments are passive. Objective weights follow the number of items. There is no transfer bonus, new gain coefficient or optimized score cutoff.

Use the last preceding solo opportunity for A, B or C and the intervening solo dates for A or C. Retain one appointment per timestamp. Original requires A or B on the preceding solo date. Solo also admits C first. Mixed is a separate design sensitivity. If a phase has no relevant solo date, it may use relevant multi-tag practice dates as appointment times for solo teaching. Never count their marks as solo outcomes. Keep the original timetable for phases that already have solo dates. Added excludes original, union combines all eligible cases. Subsets overlap at learner level. All policies face the same number of practice slots in a window. Exclude previously rostered items across the entire session, using the known submitted calendar without future grades.

The two training-derived measurement models and the exact planning controls are described in [the prior experiment](bridges.md). Ab_only restricts the opening choice to A or B. Preview always starts with C. Next_only may select any opening action. Locked optimizes a feedback-blind schedule. Update_once replans after the first test, then commits. Ignore_first discards the first exercise and test signals, keeping later practice feedback. The controller selects using public pair means. The separate evaluation column integrates the hidden items. T3_scope records eligibility and unused supply failures. T3_topics reports ordered combinations. T3_plans reports percentage-point differences from no practice, with paired differences relative to both_goals computed as both_goals minus the listed policy. Average windows within learner first. Intervals use descriptive 95% paired t intervals.

The original roster and equal-size hash-ordered development subset were used in earlier exploration. This is a coverage study under a fitted simulator. It is neither a fresh validation cohort nor a causal estimate.
