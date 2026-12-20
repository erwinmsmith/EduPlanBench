# Tutoring decisions and teaching across combinations of skills

These offline experiments keep the source releases. Scores, time units and cohorts differ from the paper tasks. Treat all results as exploratory. No student utterances, identifiers or source records need to leave the input machine.

## Reproduction

Use the [replay inputs](README.md), the unfiltered XES export with repeated tags and the [earlier measurement fit](evidence.md). Run from replay with assertions on. Tested on Python 3.13, NumPy 2.2.6, SciPy 1.16.3, scikit-learn 1.8.0 and Numba 0.63.1.

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m unittest -q test_bridges
python -m teaching_pilot.handoff "$T2" "$MATH" "$OUT/math"
python -m teaching_pilot.release "$T2" "$MATH" "$OUT/math"
python -m teaching_pilot.crossover "$CACHE" "$PROD" "$XES_RAW" "$OUT/joint/T3_fit.json" "$OUT/kt"
python -m teaching_pilot.crossover "$CACHE" "$PROD" "$XES_RAW" "$OUT/joint/T3_fit.json" "$OUT/expanded" --expanded
```

## Track 2

### Allocate the next turn

Keep each MathDial question, common initial draft and reference number together. A group contains the recorded sessions for that initial problem. The simulated learners share a tutoring budget. This is a constructed group, with no claim that those sessions formed a real class. A turn is an original teacher prompt together with its student reply. Each session opens with one charged turn. A selected open session alone receives its next turn. Consecutive teacher messages are grouped. Unanswered closing statements are outside the replay. Sessions cannot exchange utterances.

Seminar.observe exposes the shared problem and prefixes, including which sessions have ended. Seminar.advance selects an open case. At a recorded end, Seminar.assign must choose independent work, a new transfer check after disclosure, or additional guided repair. These terminal decisions are irreversible. The evaluator withholds scores until the end. It compares the action against the teacher's self-correctness rating, mapping Yes, Yes with disclosure and No respectively. This proxy cannot certify actual mastery or the effect of a follow-up. T2_labels checks it against the earlier annotated worksheets on the first twenty questions. T2_lessons counts how many sessions per problem an in-sample constant recommendation could cover.

Only non-bank questions train the duration regression and terminal classifier. All prefixes are transformed using training-only vocabularies. Ridge estimates remaining turns for unfinished work and logistic regression predicts the final disposition. The shortest estimated remaining case goes next. The time control sees turn count, teacher adds context and tutor text, numbers adds indicators of the answer number in replies, latest adds the latest reply to the teacher inputs, full uses all features. Serial, round-robin and the opening-only ranking use the same full terminal classifier. Each starting position is tried by cyclic rotation. No original session index or outcome is a feature.

T2_plans averages fractions within question, then across questions. Completed counts finished sessions, correct counts finished and correctly assigned sessions, and same_router applies the same full terminal classifier to each scheduling policy. The latter isolates scheduling. Area averages uniformly over every possible end time from the opening cost through exhaustion for that group. Switches counts changes away from an unfinished case over the entire trajectory. Intervals pair full minus reference by question. All budgets use the same trajectory, including those large enough to exhaust every session.

### Decide when to stop

The release study uses the first twenty problems with existing worksheet changes and disclosure flags. Each session is separate. Consultation.act can request another logged exchange, release the learner or move to an independent transfer check. Continuing at exhaustion hands the case to further repair. Once stopped, no more observations or retries are available. A release requires supported reasoning on all dependencies without teacher disclosure. A transfer check requires the same state after disclosure. Report false releases separately. No forecast of what the student would have done after a different prompt is supplied.

Leave one problem out at a time, including every session and prefix of that problem. Train the three-action classifiers on the remaining annotated problems. Number_stop ends on seeing the target value and checks whether it appeared in teacher prompts. Worksheet and end_only are reference-label oracles. The former stops on the first supported conclusion, the latter reads the final state after following the entire record. Their correct counts are by construction. The independent completions, premature releases and turns used are informative. The small worksheet sample has not been independently adjudicated.

## Track 3

### A+B then A+C

Keep original learner folds and timestamp ties. Within each learner find successive integrated assessments involving A, with different partner skills B and C. A repeat resets the previous partner. Ambiguous multi-partner timestamps break the chain. Use only strictly intervening timestamps with observed solo work on A or C. Give one choice at each such time. Require supply for both choices initially and enough total unused solo exercises. The bank order follows training support, then exercise ID. Exclude the entire submitted item roster. This conditions on an observed calendar, without using future correctness for planning.

The original calibration uses the earlier 67-skill bank and prior filter. Expanded uses every tagged skill with a training-supported solo exercise. Folds 0–2 supply the item rates with the earlier Jeffreys correction. Hold entry mastery strata and practice transition fixed. Estimate a shared solo log-odds offset and an ordered mastery effect by the forward likelihood of the single-skill training streams. Estimate both ordered dual emission models on training probes with solo-only opening beliefs. The new filter applies only solo observations before each window. The two calibrations therefore differ in both coverage and estimation. They are separate sensitivity analyses. Sparse items have limited individual support.

Diagnostic evidence marginalizes the same latent B once across the entire opening batch. A and C then have a separable prior, allowing an exact dynamic program over the ordered responses on each skill. Only the exercised skill transitions. Integrated tests are passive. Control plans use the training-bank mean for the target pair, while a second column evaluates the hidden items. T3_control gives the expected percentage-point change over no practice. Changes counts learners whose optimal first action varies with the opening response. No_partner_history substitutes B's entry belief only for decision making. T3_prediction compares Brier losses on actual observations including intervening solo work. The observed path never supplies a simulated reward. Remaining excludes the most common unordered triple in the development fold at prefix 40. Subsets and prefixes overlap.

### Choosing what to teach before both assessments

T3_relay uses the expanded bank at the original 150-answer prefix. Require the last preceding solo date for the three skills to include A or B after the prefix. Restore its pre-practice beliefs. Require distinct available tools for both possible phases. Replace that date with one choice between A and B, then observe the simulated exercise and A+B assessment. Choose between A and C in the original intermediate opportunities before A+C. A used exercise is unavailable later. The opening decision uses public mean assessment tables and known counts. Integrate actual assessment likelihoods only in evaluation and after the corresponding observations. The total gives every assessed item equal weight within each window.

Shared always opens with A, partner always opens with B, next_only optimizes only the first assessment. These controls all replan for the second goal. Both_goals considers both assessments. Locked precommits both phases without feedback. Ignore_first shares the both_goals opening and skips its exercise and assessment marks, retaining subsequent practice feedback. Update_once shares the opening, observes the first phase and commits the remaining sequence. Changed counts windows with a different opening from both_goals. Compare learner averages after averaging each learner's windows. Intervals are descriptive 95% paired t intervals. Model-based improvements cannot identify a causal treatment benefit in the source population.
