# Planning from archived work and choosing when to revise

These small design experiments extend [evidence order and early preparation](reasoning.md). They keep the original releases, the same previously examined cohorts and the original score tables separate. The study concerns evidence use and planning under a fitted model. It cannot identify an effect of new teaching on real students.

## Running the pilots

From replay, use the environment and private inputs in [the previous study](reasoning.md). The fit is the one from [crossover with --expanded](bridges.md). The timeline command refits the training folds and checks all calibration entries. Synthetic tests require no private records.

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m unittest -q test_pathways test_reasoning test_bridges
python -m teaching_pilot.review_lesson "$T2" "$MATH" "$OUT/review_offline"
python -m teaching_pilot.timeline "$CACHE" "$PROD" "$XES_RAW" "$OUT/expanded/T3_fit.json" "$OUT/kt"
```

### Optional Flash runs

Use a separate private directory. Only the workers contact the provider. Keep all payloads, responses and credentials private. For an authorized live run, run the two workers from the export directory, providing a credential on standard input to each. CODE is the absolute path to replay/teaching_pilot. The second worker uses the first worker's answers. Identical payloads share a response across conditions. The study verifies the model and the complete set of request digests when replaying. Model settings are inherited from fading_flash.body. A fresh API run can vary.

```bash
umask 077
CODE="$PWD/teaching_pilot"
python -m teaching_pilot.portfolio_flash "$T2" "$MATH" "$PRIVATE"
# With a trusted credential provider on stdin for each worker
(cd "$PRIVATE" && python "$CODE/flash_worker.py" "$(wc -l < requests.jsonl)")
(cd "$PRIVATE" && python "$CODE/archive_worker.py")
# Replay from saved responses without contacting the API
python -m teaching_pilot.review_lesson "$T2" "$MATH" "$OUT/review" \
    --archive "$PRIVATE/answers.jsonl" --lookups "$PRIVATE/lookups.jsonl"
```

## Track 2. What can the next lesson build on?

Use all sessions of the first twenty annotated MathDial problems. Their learners are role-play participants. Fix the agenda to every disputed quantity in the initial draft before reading the tutoring log. Everyone gets the same reference graph and initial assessment. The evaluator follows the earlier revision and disclosure annotations. In explanations.json, each row gives a zero-based session, exchange and one or more graph step indices. These authored annotations identify a local explanation of a correct step, including restatements. A bare answer by itself is insufficient. Other parts of the same message can contain errors. The labels have yet to undergo independent adjudication.

* For each step, process the teacher before the learner. Under relation, giving the answer or explicitly working the relationship exposes that step. Under value, only giving the answer does. An independent explanation must precede disclosure. It survives later teacher repetition, but a contrary revision invalidates its use as current evidence.
* Choose reuse with a supporting learner exchange for work that is still independently established. Choose contrast with earlier evidence for a subsequent unresolved relationship or arithmetic error. Transfer requests a new independent exercise for correct work after help without a surviving independent example. Justify asks for missing reasoning. Check requests a recalculation. Model asks the learner to build the relationship.
* CaseFile initially shows the teacher questions and last learner response. read opens one earlier response. assign commits one activity when its nearest disputed prerequisites are complete. A reuse decision inserts the selected reply into the next dependent exercise. Otherwise the learner first reconstructs that input on a fresh task. Citations may be guessed. The worksheet and grades appear only after commitment. The archive contains observed exchanges only. Actions change the available evidence and the resulting assignment. No new student response to that assignment is observed.
* Flash chooses one activity per agenda step independently. A replay assembles the decisions in graph order. The model does not see its preceding assignments in these calls. This isolates the value of each observation view. It leaves joint optimization of the whole worksheet open.

T2_evidence lists the agenda and support counts under both rubrics. T2_lesson reports correct activity alone, grounded activity including any required source, carried links with a supported reusable prerequisite and a supported child, and stale links where an unsupported example was passed on. Opportunities count only links whose prerequisite can be reused. Also check all steps within a session for a complete worksheet. Invalid actions remain in the decision diagnostics. An invalid citation prevents execution even when the activity name matches. No points are awarded for the number of reads or references.

### Competing explanations

* Latest exposes the last exchange. Teacher_latest keeps all teacher messages. Numbers keeps the sequence of speaker numbers. Numeric_history retains teacher text, earlier learner numbers and the latest full reply. Full keeps every exchange. Match finds who first mentioned the reference value, giving teacher priority on a tie. With no such learner reply it keeps the initial diagnosis.
* Search interleaves lookup and submission in the same call. Staged lets the reader request another reply or stop, then uses a separate final decision call. Newest controls open exactly as many earlier replies on that step in reverse chronological order. Malformed staged reads stop the search and are flagged. Reads for a Flash search count older replies separately per step. Numeric_history opens no older text. The full numbers view counts the older records in its numeric representation.
* T2_search evaluates all feasible read counts per session with a shared notebook. Logistic models hold out every session of the current problem. Each step has total training weight one across suffixes. Fixed ranks replies using teacher prompts and the latest reply. Adaptive revises estimated coverage as replies arrive. Newest uses recency. Last omits earlier teacher messages. Index retains the teacher prompts with zero extra reads. All uses the entire archive.
* The exploratory check policies were added after inspecting pilot behavior. They use a leave-one-problem-out classifier on first mention, prior teaching, local evidence, later revisions and optionally the corresponding Flash proposal. Compare numeric and lexical variants. T2_contrasts pairs averages by question with descriptive 95% t intervals. These comparisons are exploratory. The same Flash responses are rescored under both rubrics. Learned policies refit for each rubric.

## Track 3. Can a single well-timed revision suffice?

Use the original XES3G5M prefix, tied timestamps, training-only transitions and consecutive integrated tests on A+B and A+C. A is shared. Teach A, B or C before the first test, then A or C between tests. Start from the posterior immediately before the first retained practice opportunity. A practice response and transition affect the chosen skill. Passive tests produce no teaching transition. The first test's total can inform A for later decisions. The controller uses public mean emissions for both planning and filtering. The evaluator integrates the actual hidden forms separately. Future logged answers never serve as simulated practice or test responses.

* Last uses one preceding appointment and all intervening appointments. Whole restores all preceding dates involving these skills after the prefix. Each appointment allows one exercise. Packet restores the count of relevant single-skill exercises per date. Assign one focus to the entire timestamp, even if the recorded exercises covered several skills. Use successive unused training-supported items in training-frequency order, excluding the learner's recorded items. Jointly integrate every transition and the total score, with no feedback until the packet closes. The appointments are observed. Their content under the policy is counterfactual.
* If an entire phase lacks relevant single-skill dates, use the relevant mixed dates as single-exercise times. Report these windows separately. No multi-skill response is converted into a solo mark. Solo and mixed panels can share learners. Keep all eligible roster windows. In the previously used development cohort report windows up to the longest roster horizon and count longer cases in outside. A window can overlap another. The cohorts are exploratory.
* Optimize expected total correct across the two forms. Every item has equal weight. Compare policies within a calendar, since start states and exposure counts differ across calendars. No reward for switching is used. Public objective dominance is checked numerically. Hidden-form scores can reverse public rankings.
* Locked commits at entry. Rolling takes the first action of the best currently fixed suffix and solves again each time. Latest uses the same rule with the starting prior, exposure counts and only the newest date's signals. After_test permits one optimized revision after the first test. Best_once optimizes its date at entry. Trigger_once chooses a default order at entry, then after each observation decides whether to spend its single revision on the best locked suffix. Waiting keeps the default action and the option to revise later. Adaptive plans over all possible future reports at every date.

T3_calendar reports windows, opportunities, exercise counts and both-phase depth. T3_decisions uses local learner groups for aggregation without source IDs. Before and after count appointments. T3_review averages windows within learner, then learners equally. Early, late and total are expected percentage-point gains over no practice on the sealed forms. Delta is adaptive minus the listed policy with descriptive paired 95% t intervals. Public_gap measures the corresponding difference on the planning objective. Feedback and repeat are the probabilities of reaching one or at least two decision points where changing the last report could change the next action. A policy deciding when to use its single revision may encounter several such points. These columns alone cannot establish the value of revising multiple times.
