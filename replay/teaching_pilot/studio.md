# Active teaching with learner work and integrated practice

These executable design pilots change the teacher's options, subsequent feedback and the material that can be assigned. Run them separately from the released games. The source inputs and calibration paths are defined in [the earlier pilot](choices.md).

## MathDial worked example and follow-up exercise

Use `guided_work.Workshop`. Each original submission gives the instructor a single reply. An instructor may request an explanation, cite a stated derivation, write a worked example, or turn a submitted difficulty into a new exercise. The type of question determines what the student must supply.

| Evidence | Action | What the learner does next |
|---|---|---|
| Wrong relationship or inputs | rebuild | Choose the relationship and compute using the named quantities |
| Wrong value with no derivation | elicit | Supply inputs, operation and value |
| Correct setup with a computation error | calculate | Retain the setup and complete the calculation on the follow-up |
| Correct value without a reason | relate | Use the supplied operation and explain the inputs of the calculation |
| Demonstrated relationship | cite | Reuse the method on the application question |
| A missing step | ask or work | Leave it open for the learner or use a teacher-supplied value downstream |

A prompt can be filled from a later submission only if the teacher locates the relevant independent explanation. The instructor files at most one batch of answers per submission through `attach`. A mistaken citation can have an advance fallback for the same step. Only one message is delivered. An unsupported citation never enters the workbook. Supplied answers stop independent credit. A learner retraction can reopen a quantity and suspend its dependents. A later teacher response may replace a worked constant with a question built around a previously submitted misconception. This does not retroactively turn a worked answer into an independent proof.

`handout()` is a teacher copy with solution expressions. `ExerciseBook` presents learner questions and accepts actual answers, including operation and input checks on the corresponding questions. `literals` accepts new task inputs by step name and operand position. Linked inputs are bound by the preceding learner answer, and worked constants cannot be overwritten. Fixed templates check the reference computation, with operand permutations for addition and multiplication. Mathematically equivalent alternative derivations are outside this checker.

`guided_study` uses all 46 dialogues of the annotated 20-problem set. The reader holds out the entire problem. Full and numerical policies use prior submissions, the current policy retains the public workbook but forgets earlier quoted evidence. The instructor prioritizes steps with more dependents. A remaining appointment for every missing page permits waiting for a learner derivation. The exercise is a constructed learning resource. Original MathDial role-play turns remain fixed, so changes in the resource cannot be interpreted as measured student improvement.

`complete` counts a deliverable workbook including worked examples. `editable` counts originally disputed steps left as practice, `personalized` counts those with a targeted repair, and `corrected` counts those with a learner derivation. `live_repair` means a disputed step is used in the final question, possibly the final step itself. `linked_repair` requires a disputed earlier quantity that feeds the final question through editable steps. `final_chain` also admits paths starting at initially correct steps. The pilot measures available exercises. It does not simulate a human taking the follow-up.

## XES3G5M joint practice

`practice_fit` estimates separate transitions for single and paired practice from training students only. Each practice exposure is linked to the next untied single-skill response on that skill. A different intervening exposure ends the link. The pre-practice estimate uses the existing ability prior and prior solo KT updates. Condition it on the practice response using the calibrated observation model. Fit the probability of each post-practice mastery state by the likelihood of the next single-skill mark. Retention must be at least acquisition for the same partner state. There is no fixed transfer bonus. Estimates at the probability boundaries are retained.

For a joint exercise, both transitions depend on the same pre-exercise state and its observed mark. Post-exercise skills are conditionally independent given these inputs. `Move` integrates the resulting kernel over the full component belief, preserving links to other topics. Later assignments can use the new evidence about either component. This is an observationally calibrated simulation. The fitted probabilities can reflect selection and unobserved differences in learners.

Each connected module reserves the last recorded form or tied forms of each pair for the end of the module. All other dates with relevant practice become one editable appointment per module and date. The catalogue offers one unused exercise per topic or pair in training-frequency order. It excludes entry-history and exam items. Catalogue means for the public objective include the training calibration of forms in the bank. Hidden grading uses the reserved forms. The instructor never receives post-entry logged answers. The schedule and assessment differ from the earlier capstone, so compare policies within this task only.

Use `practice_class.Classroom.observe()` to see topics, the public belief and available exercise IDs. `assign(item)` gives the simulated mark, consumes the exercise and changes the next belief. After the final assignment, `finish()` returns the cumulative conditional gain and the final expected correct count. The batched pilot chooses the largest predicted one-exercise improvement across all course goals. The scheduled planner integrates outcomes without adapting. The solo-first planner uses joint questions only after running out of single-skill exercises. Scores in `T3_practice.csv` are gains in percentage points against entry, averaged over goals within each learner. Counts of joint assignments and changed actions are averages over repeated runs.

## Small run

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m unittest -q test_teaching_studio
python -m teaching_pilot.guided_study "$T2" "$MATH" "$OUT/workshop"
python -m teaching_pilot.practice_study "$CACHE" "$PROD" "$XES_RAW" \
  "$OUT/expanded/T3_fit.json" "$OUT/practice" --limit 30 --reps 128
```

The learner limit and repetition count are pilot settings. No public release of student data or full model-driven run is required.
