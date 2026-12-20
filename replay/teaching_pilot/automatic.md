# Building follow-up exercises from MathDial calculations

The generator reads the question, reference solution, initial draft and recorded dialogue. It needs no per-question worksheet specification, project misconception labels, annotated spans, teacher action labels or model calls. The exercise is an opt-in pilot. Keep its results separate from the released games and paper tables.

## Generate tasks

Run from `replay` in the repository Python environment. Input is JSON Lines, optionally gzipped. Use either the fields `question`, `ground_truth`, `student_incorrect_solution` and `conversation`, or their local equivalents `problem_text`, `correct_answer`, `student_answer` and `remediation_reference`. The dialogue uses speaker prefixes and `|EOM|` boundaries. A ground truth must include the worked solution and a final numeric line. The optional bank identifies records belonging to an existing roster by normalized question ID, exact question and exact draft. It does not supply the solution or teaching decisions.

```bash
python -m unittest -q test_automatic_practice
python -m teaching_pilot.automatic_study "$MATH" "$OUT/tasks" --build-only
python -m teaching_pilot.automatic_study "$MATH" "$OUT/small" --bank "$T2" --limit 30
python -m teaching_pilot.automatic_study "$MATH" "$OUT/study" --bank "$T2" --export
```

The input is streamed. Only the question index, optional bank keys, a bounded compilation cache and the current session need to be retained. A limit selects distinct questions in file order and retains their matching dialogues anywhere in the input. Without a limit, every source row receives a line in `T2_automatic.csv`. Build-only mode skips all policies. Both export modes write the following local files.

* `T2_instructor.jsonl.gz` contains the instructor's question, draft, reference, dependency graph and number of appointments. Graph labels are one-based for display. Code uses zero-based indices. The solution is for the instructor only.
* `T2_submissions.jsonl.gz` contains the recorded learner replies in order. Keep this file on the environment side. These exports contain source material and should remain private.

The environment can replay a task as follows. Give an external policy only the instructor material and the current view. Do not give it the room, private submission file or coverage row. The learner sees the problem and the open questions.

```python
from pathlib import Path
from teaching_pilot.automatic_study import tasks
from teaching_pilot.automatic_tutor import Tutor

for header, room in tasks(Path("path/to/tasks")):
    teacher = Tutor(room.lesson, header["draft"], "history")
    while (view := room.receive()) is not None:
        room.teach(teacher.choose(view))
    worksheet = room.worksheet()
    open_questions = worksheet.questions()
    outcomes = room.score()
```

## From an early calculation to a later decision

Parse explicit equalities with exact rational arithmetic. Each reference step must evaluate to its stated result. Link an operand to an earlier result only when there is one earlier producer, one occurrence in that expression and no matching numeric given in the problem. The final verified equality must match the reference answer. When matching a submitted calculation, use either the reference value of each prerequisite or the latest observed value for it. Prefer a structural match, preserving the order of subtraction and division. Skip tied best matches. A change of method is inferred from a different setup over the same operands. An equivalent alternative derivation can therefore prompt an unnecessary comparison. Numeric agreement alone cannot verify that two quantities have the same educational meaning. Unparsed prose and implicit steps remain unresolved.

For each reply the teacher can issue one action. Cite a calculation, ask to rebuild the setup, ask to recompute a value, revisit a supplied input, create an application of an earlier exercise, show a value or wait. A comparison can join two revisions of the same step or two directly linked calculations. One member must come from the current submission. Repeated identical comparisons do not create new practice. When an incompatible mistake arrives, a prior template can be withdrawn. Dependent applications wait until the prerequisite returns. Providing a worked value makes it a constant. The original role-play replies are fixed, so teaching changes the subsequent workbook and its questions, with no claim that it caused those replies.

For example, an initial draft says `12 - 3 = 9` for a class receiving three more pens. A later response says `9 - 5 = 4`. The second operation correctly uses the learner's earlier amount. The teacher can keep subtraction and help the learner rebuild the first relationship. After `worksheet.answer(0, 15, setup="12+3")`, the next problem uses 15. After `worksheet.answer(1, 10)`, `worksheet.revisit(0)` creates a separate exercise using the originally submitted 9. The learner recomputes the affected steps, reaching 4. Worked values stay fixed. This contrast uses an observed input. The follow-up itself is generated. See the runnable example in [the tests](../test_automatic_practice.py).

## Reading the outputs

Keep all eligible sessions including those without a matching earlier calculation. Rows with no parsed dialogue, no verified final answer or no dependency have blank policy fields. `anchored` means a submission matches an upstream step of the final question. `cross_turn` requires a prerequisite in an earlier submission and a dependent calculation in a later one. The draft counts as time zero. `carried` identifies a correct calculation on a matched non-reference input. Some erroneous calculations can combine several difficulties and fall outside this count.

The history planner uses all submitted equations. The current planner keeps the draft, current reply, assigned pages and duplicate-comparison bookkeeping. The numbers planner keeps ordered operands and results, inferring methods from arithmetic or the reference. The fixed planner prepares its path on the first reply and cannot add new comparisons. Counts of comparison actions therefore have no fixed-plan counterpart. The symbolic planners share extraction rules with the evaluator. These are mechanism checks rather than estimates of general language-model performance.

| Output | Interpretation per dialogue |
|---|---|
| `chain` | A live path runs from a submitted intermediate calculation to the final exercise |
| `repair_chain` | At least one such intermediate calculation calls for a repair under the matching rules |
| `changed_final` | Reusing one of those recorded values changes the final result when the remaining live steps are recomputed, excluding undefined calculations |
| `later_pair` | The teacher linked two distinct post-draft submissions through a comparison |
| `paired_issue` | Count of comparisons beyond straightforward reinforcement |
| `invalid` | Count of proposed activities without the required support |

These measure features of the produced practice material. An assigned exercise is not evidence of learning. Group repeated sessions by question for any question-level analysis. See [the joint KT practice design](studio.md) for the companion Track 3 simulation. Omit its learner limit to run both rosters.
