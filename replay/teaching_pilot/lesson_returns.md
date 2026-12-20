# Revising a solution and planning the next practice assignment

These opt-in studies extend the [automatic MathDial exercises](automatic.md) and [integrated XES practice](studio.md). They use the existing reference solutions, teacher questions, student utterances, item tags and first attempts. They require no additional human or model annotations. Keep outputs separate from released games and model receipts.

## Reproduction

Run from `replay` with the existing private source and calibration paths. The small commands use the first 30 distinct problems or first 30 learners from each roster. Omit the limit for the full local sources. The replication count controls simulation precision.

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m unittest -q test_lesson_returns test_automatic_practice
python -m teaching_pilot.return_study "$MATH" "$OUT/returns" --bank "$T2" --limit 30 --export
python -m teaching_pilot.solution_conference "$MATH" "$OUT/returns" --bank "$T2" --limit 30
python -m teaching_pilot.course_practice_study "$CACHE" "$PROD" "$XES_RAW" \
  "$OUT/expanded/T3_fit.json" "$OUT/term" --reps 128 --limit 30
```

For batch construction alone, run `return_study` with `--build-only`. The reference bank is optional. It marks the original question and draft subset. The discussion study groups independent sessions by normalized question and requires matching original text, solution and draft. It retains each question with at least one eligible session, including those with no opportunity for a shared example. The individual study streams the file and retains exclusion reasons. Keep the two exported text files local.

## Individual work

The teacher sees the draft and reference. Each time a new exchange arrives, the original teacher's question belongs to the recorded context. It is distinct from the policy's new exercise. Preserve all earlier candidate amounts. For instance, after a correction, a new calculation can still use the original wrong value. Bind a carried amount to an earlier attempt only when the best matching calculation is unambiguous.

An explicit equation can support a setup, recomputation or input repair. A unique content word from the reference or a question about an identifiable calculation can locate a single stated amount. An alternative expression needs a distinctive term and identifiable reference inputs. Word-level matches are hypotheses. A claimed value or one repeated from a question requires a setup before it can fill a new exercise. An explicit denial can withdraw a uniquely identified old value. The reader does not resolve arbitrary prose or all alternative methods. Tracking a number mentioned by the immediately preceding teacher does not exclude assistance elsewhere.

Each teacher action can assign a question, demonstrate a value, wait, or compare a previous claim with the current calculation. The teacher identifies quantities, amounts and instructional actions. Any supporting pair of occurrences is admissible. A comparison can address a correction, regression, use of an old input, application or missing explanation. A later correctly derived submission can complete an open exercise only when all live prerequisite questions are solved. A contradicted answer reopens affected work. There is no credit for a submission made before the exercise was available.

```python
from pathlib import Path
from teaching_pilot.return_study import stream_tasks
from teaching_pilot.lesson_return import ReturnTutor

for header, room in stream_tasks(Path("path/to/returns")):
    teacher = ReturnTutor(room.lesson, header["question"], header["draft"], "history")
    while (view := room.receive()) is not None:
        room.teach(teacher.choose(view))
    open_questions = room.continuation().questions()
    new_copy = room.worksheet()
    outcomes = room.score()
```

Only the environment reads `T2_exchanges.jsonl.gz`. Pass the instructor header and the current view to an external actor. Do not pass the private archive or outcome rows.

In `T2_returns.csv`, `chain` and `changed_final` retain the automatic exercise definitions. `return_path` counts surviving comparisons on final-answer paths. `consequence` also requires a different final result when reusing the earlier amount. `submitted_fix` tracks an actual later derivation for a previously assigned different value. `submitted_path` records two dependent open steps filled by submissions in different rounds. These two measures are historical, even if work later reopens. `retracted` signals a recognized denial. The fixed path cannot add comparisons. Policy results are blank for unavailable tasks.

The history instructor retains all recognized work. The current instructor keeps the draft, visible exercises, their comparisons and the newest exchange. The numbers instructor receives recognized span positions, operands and stated values. It infers arithmetic from the numbers and reference. The fixed instructor prepares one path on the first reply. All controls are symbolic and share part of the matching machinery with the evaluator.

## Same-question discussion

`Conference` synchronizes the first replies of independent role-play sessions, then the second replies, and so on. This is a constructed lesson. There is no assumption that the recordings were contemporaneous or that a single learner experienced all of them. Never attach one session's response to a different learner's history.

At each round the instructor can discuss one worked example. A case with a correct submitted calculation can explain an input in a different case's dependent calculation. The common draft alone cannot supply either. The recipient must still be participating. An example from a finished case can remain available. The public timetable gives the number of remaining replies. A teacher can use the pair as a general example or identify an earlier claim made by the recipient. A supported claim changes the exercise into a check of the original result, a request for justification, or further application. Unsupported claims fall back to the general example. The same recipient and directed dependency are discussed once.

`Conference.workbook(case)` merges that case's comparisons into one runnable worksheet. Shared intermediate calculations are solved once. `Example.exercise(lesson)` gives an isolated copy. Both support the answer and revisit interfaces of [the original workbook](automatic.md). See [synthetic examples](../test_lesson_returns.py).

In `T2_conference.csv`, opportunities count distinct recipient and dependency combinations ever available while the recipient was present. A limited number of simultaneous discussions can make the full set infeasible. `discussions` counts delivered exercises, `cases` counts distinct recipients, `specific` requires a supported claim after the initial draft and `linked` counts discussions whose output is explicitly reused by a later discussion in the same case. The history instructor prioritizes cases leaving soon, error propagation and unmet explanation needs. The ordered instructor uses a fixed topological priority among currently feasible pairs with full history. The current instructor retains all published examples and the common draft. The numbers instructor uses the same span information as in the individual study.

The logs remain fixed across actions. None of these measures establishes a causal effect on students. A new comparison should not be confused with an observed change of mind. Scores reflect how much supported practice an instructor could construct under each task.

## One XES practice calendar per learner

Combine the [existing practice modules](studio.md) without splitting any shared skill across components. Take the union of practice times. A learner gets one recommendation per distinct time even if several modules contributed a slot. Any component can use the appointment. Initial beliefs, training estimates, queue order, unavailability of used and reserved items, and the end assessment remain as in integrated practice. The last logged assessment items are reserved for the common end of the term. Their original dates do not impose interim grading deadlines.

`Term.classroom(seed)` exposes `observe()`, `assign(item)` and `finish()`. An assignment consumes an item, returns the simulated mark and updates the full joint belief of its component. All other beliefs are retained. A shared skill can thereby affect a later integrated exercise with a different partner. The instructor sees catalogue forecasts. Held-back item profiles contribute only to grading.

| Policy | Decision |
|---|---|
| respond | Consider both possible marks and the best next assignment for each, then replan on the actual simulated mark |
| plan | Integrate marks before choosing the follow-up and never use realized feedback |
| adaptive | Use the largest immediate expected improvement and update after each response |
| scheduled | Use immediate expected improvement with a fixed plan that integrates marks |
| solo_first | Prioritize remaining single-skill options while updating from feedback |

The first two planners consider the current exercise and its immediate follow-up when another appointment exists. They do not solve the full horizon exactly. A consumed item exposes its successor in both branches. Batched conditional gains use unnormalized joint probabilities so that each response branch is weighted once. Fixed schedules use exact expectation. There is no manual score bonus for joint work, feedback or switching topics.

`T3_term.csv` records one learner per row. Gains are expected percentage-point changes relative to entry, averaged over all that learner's assessed pairs. Average these rows within each roster, leaving out only undefined gains when no goal exists. `changed_plan` counts changed exercise identities and `respond_bridge` counts integrated exercises sharing a skill with an earlier different pair. Neither is a reward. The new calendar changes opportunities, so compare policies within the same run. Observationally fitted KT transitions may include selection effects and boundary estimates.
