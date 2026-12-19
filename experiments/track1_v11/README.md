# Track 1 V11 · Can an earlier learning experience change the next teaching decision?

This is an offline design pilot. Its decisions use interventions that students actually encountered. Its outcome data come from the public records. It cannot tell us how an individual would have responded to a different message. No LLM, key, recruitment, code execution on student programs or simulator is involved. The pilot is separate from the main leaderboard.

Read the [protocol and audit trail](protocol.md) before interpreting the tables.

## Sources and scope

* [Heickal and Lan, ProgFeed](https://proceedings.mlr.press/v339/heickal26a.html) and the [public release](https://github.com/umass-ml4ed/progFeed-dataset-public/tree/e020c7c013187dba7b4130991eadc539d115526a). Use the assigned group in the first randomized lab. Separate this from delivery, which requires a nonempty feedback field. Earlier common labs offer test cases in 02 and written explanations in 03. This makes the modality inseparable from the earlier topic and date.
* [Vanacore et al., ASSISTments study](https://files.eric.ed.gov/fulltext/ED636054.pdf) and the [public release](https://github.com/kirkvanacore/Non-Cognitive-Interventions_ASSSITments/tree/2708d9d1622a2cb36ad531eaf73c7dec77dd4c97). Use the v1 Discount and Sales Tax lesson only. The Embracing Mistakes study compares ordinary practice, a graphic with text and a video. The intervention concerns attitudes toward mistakes. It offers no new worked solutions. The release records page visits. Recovery of the original assignment for a student who left before the branch is impossible.

## Reproduction

Use Python 3.13 in this directory. Review the source terms before downloading. The script checks the commit recorded in each ZIP and the SHA-256 of each input CSV. ZIP compression may differ between downloads. It reads only the needed columns, keeps learner-level records in memory and writes aggregate CSVs. Keep the ZIPs and generated tables local.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest -q test_pilot
.venv/bin/python run.py --download
```

For offline use put the pinned archives at `runs/pilot/db.zip` and `runs/pilot/assist.zip` and run without `--download`. Use `--output DIR` to choose another dedicated directory. Runs replace tables of the same name. Synthetic unit tests need no archives.

## Decisions and measurements

* `programming.py` compares ordinary grading, a test case and a prose hint after an initial failure. The grade checks whether **all initially failed tests pass on the next submission**. A missing test is unresolved. Report retest coverage, conditional outcomes and missing bounds. The separate lab06 measure checks the next lab's first submission.
* `curriculum.py` compares three assignment sequences across labs 05, 06, 07 and 09, indexed by the first randomized arm. It checks every observed later assignment against the rotation before computing any follow-up results. Each decision chooses a complete existing schedule before lab05. It cannot support a different branch midway. The two follow-ups count first-submission passes divided by all tests in lab10 or lab11. Both labs have zero recorded AI messages. They cover different topics. Outside assistance is unknown.
* `last` in the programming tables remembers only lab03. `both` searches 03 and 02 for the latest delivered hint followed by passing all hinted failures at the next submission. If none qualifies the policy starts with grading. `note` updates one field after each earlier lab. This compressed control is decision-equivalent to retrieval by construction.
* `math_trial.py` reconstructs the first path after the common check within each learner's first assignment. Earlier assignments must end before that assignment starts. It uses check duration as the only varying current signal. The target is the proportion of the two posttest items independently correct on their first record. A recorded full score, a single attempt, first action answering and zero hints are required. `full_credit` relaxes the last three conditions. `conditional` uses only students who reached both items.
* Math policies fit separate ordinary least squares models by branch on earlier school years. They choose the maximum estimated success, with action order breaking ties. `current` uses log-transformed check duration. `last` and `pool` add independent accuracy, hint rate and log exercise count from the latest or all earlier assignments. `compact` combines both. `transitions` adds counts of earlier assignments and within-assignment error, recovery and regression transitions. Consecutive items can differ in content. These are activity summaries, not proof that a misconception was corrected. `learned_fixed` chooses the best mean from training. The `_truncated` variants keep trained weights and erase all but the latest prior assignment at inference time.
* `math_all` describes observed test-year paths. `math_history` requires at least one prior assignment. `math_multiple` requires at least two. `_forecast` compares arm-blind forecast loss. Lower mean squared error indicates better prediction only. The primary decision comparisons are in `_deltas`.

## Reading the output

For each period and policy, `evaluate.py` gives a matching record weight inverse to its arm frequency, a nonmatch weight of zero, then normalizes within period. Periods are averaged by their eligible counts. `mix` assigns the same frequencies as the detailed policy independently of identity within period. `pool_mix` does likewise for the pooled math policy. The mixture uses empirical arm means. Arm tables show unadjusted averages. Policy tables standardize over periods, so the two can differ.

* `offer_*`, `matched_*`, `changed`, `match_new` and `match_reference` show support. The last two count matches among changed decisions only. `effective_n` is the inverse sum of squared normalized weights. Full sample size can overstate support for a contrast.
* `estimate` is a proportion or difference on the 0–1 scale, except in the forecast tables. `low` and `high` are approximate pointwise 95% intervals using paired influence functions, empirical arm rates and teacher or student clusters. They condition on the fitted models. They do not correct selection, account for refitting, or adjust for multiple comparisons. Single matches, few teachers and low coverage preclude strong inferences.
* `missing_low` and `missing_high` are paired worst/best bounds with fixed weights. Each missing grade is allowed the same unknown value in both policies. These bounds quantify missing outcomes only. They omit selection before assignment recovery and sampling uncertainty.
* A valid causal interpretation needs random assignment, overlap, comparable outcome measurement and no selective disappearance before observation. Treat math comparisons as descriptive. In programming, assignment effects include undelivered feedback. An observed repair does not identify a personal treatment effect. The records cannot evaluate generated messages or simulate new student reactions.
