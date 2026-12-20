# Choosing the next question and following up on a prior attempt

This Track 2 pilot uses the original MathDial bank. The task is to build guided practice out of recorded tutoring exchanges. The instructor must commit to a mathematical target before seeing the next response. The instructor can also use a past question and a worked method to prepare a new exercise. Keep the study separate from released scores and LLM receipts.

## Running the pilot

Run from `replay` with the [audit dependencies](../construct_audit/README.md) and private source files. The script accepts the original JSONL or the local normalized JSONL, optionally gzip compressed. No new annotation file, language model or API key is needed.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m unittest -q test_active_questions
python -m teaching_pilot.question_study "$MATH" "$T2" "$OUT/small" --limit 30
python -m teaching_pilot.question_study "$MATH" "$T2" "$OUT/all" --export
```

The limit takes the first matching questions in source order before filtering. The entire bank stays out of model fitting. Matching uses normalized problem identity and requires the exact original question and draft. All sessions for a question share the same solution and initial draft. Their later student work stays separate. The [arithmetic compiler](calculations.py) requires a verified dependency leading to the final answer. If there is no such dependency or no readable dialogue, the problem stays in the CSV with its reason and blank scores. A playable problem with no successful exercise has zero scores.

## The teaching decision

A problem forms one seminar. Several independent role-play cases can illustrate the same problem. They proceed in parallel in recorded order. The longest case sets the number of rounds. Only one activity can be presented each round. The teacher sees the problem, draft, worked reference, current teacher prompts, remaining appointments and public progress. Only the environment has access to future replies, original teacher move tags and the private evidence ledger.

* `Ask(case, step, follow)` selects a live prompt and its intended quantity. The original reply becomes visible after the decision. A selected exchange can disclose several results. A disclosed answer cannot subsequently be elicited as a new question. A method can close an already open question.
* `Publish(case, turn, step)` displays a previously verified calculation. The teacher can use a method from a different case for the same problem.
* `Prepare(case, turn, proof, follow)` pairs a past prompt with such a calculation. A mismatched prompt leaves only the worked calculation. A question about a result already shown cannot be prepared again.
* `None` leaves the round unused. All current exchanges become available to the teacher in private after each decision. They do not all enter the shared lesson.

Problem and step numbering starts at zero in code. Turn numbers start at one. The initial draft has time zero. An external policy should receive only `room.observe()` and the feedback returned by `room.present(action)`. The policy can compile the reference with `compile_lesson`. Never pass the private topic, room, practice export or answer keys to an actor.

The existing focus and probing tags can support a question. Stacked telling, a disclosed answer or a reply unrelated to the selected quantity rules it out. Explicit teacher or student calculations can still supply a method. A numerical claim alone can locate a quantity and cannot supply a method. The parser uses exact arithmetic, named quantities and recognized questions. Different methods and unconstrained prose can be missed. The numeric disclosure check cannot recognize every paraphrase. A hint is a quotation from the original discussion. The application flags mentions of a documented previous mistake and carries forward the verified input even if the original tutor used a different one.

## Personal follow-up

An optional `FollowUp` identifies an input of the next calculation, the student's prior amount and a teaching action. A wrong calculation calls for correction, an unsupported or prompted amount calls for an explanation, and a verified calculation can be used again. The evaluator looks up the latest recognized, unretracted claim in that case **before the original prompt**. A claim from another case cannot stand in for it. Unsupported requests leave the general exercise available.

For example, suppose a student wrote `12 + 3 = 16` and is later asked about selling five pens. The teacher can ask for a correction of the earlier shipment amount. The learner must provide both a valid setup and the value 15 before the sale calculation opens. The second question receives that result. After solving the application the learner may replay the sale with 16 to compare 11 and 10. A teacher can also refer to a documented older wrong value after the student has corrected it. Such a comparison requires a different downstream result and a defined calculation. No fabricated distractor is used.

```python
# On the environment side, after the lesson
pages = room.worksheet()
practice = pages[step].begin()
question = practice.question()
# Optional support is available from practice.hint() and practice.explain().
accepted = practice.answer(setup, value)
next_question = practice.question()
# Once complete, practice.revisit() returns an optional separate comparison.
```

A practice question displays inputs and distinctive reference terms. The student must reconstruct a matching arithmetic expression. Operand swaps within commutative operations are accepted. Other algebraically equivalent methods may fail. An explanation supplies the answer and is recorded separately from unaided completion. The study replays every generated exercise with the reference answer, a missing setup and a second copy using hints and explanations. These are software checks. No student performance is inferred from them.

## Policies and outputs

The training set consists of eligible questions outside the entire bank. A logistic classifier forecasts whether a live question can elicit an answer and supply a derivation. A second classifier estimates prompt suitability after the response for the private archive. The training targets use existing tags and the same extraction rules as the environment. Both use scikit-learn's default regularization. The iteration cap controls numerical convergence. No score threshold or fitted teaching bonus is used.

All policies choose the most likely available target per live prompt and consider archived work. The history planner ranks actions by expected exercises with a dependency, then expected exercises overall, then immediate completion. Its dynamic program considers the current archive and remaining rounds. It replans on new evidence. It approximates future live conversations and incidental disclosures.

| CSV prefix | Decision rule |
|---|---|
| history | Use earlier exchanges and prepared materials with the planner |
| ordered | Rank the same candidates by fixed reference step order, then completion probability |
| immediate | Maximize immediate completion, then prefer a dependency |
| linked | Prefer an available dependency, then immediate completion |
| numbers | Use the planner with numerical exchange features and inferred arithmetic, retaining reference structure, timing and verified example references |
| current | Retain the common draft, public display, most recent exchange per active case and newest batch of examples and prompts |

The ordered policy still filters candidates with full history. Fixed priorities do not guarantee an optimal schedule. The current policy can reuse the draft and may recover an older claim from a repeated amount. The numeric reader shares arithmetic segmentation with the evaluator. The detailed instructor and evaluator share extraction code, which can favor the complete instructor. A correct choice alone cannot prove which information a policy used.

`T2_questions.csv` has one row per bank problem. `T2_summary.json` contains population counts and totals. The optional `T2_lessons.jsonl.gz` contains private actions, student work, questions, hints, solutions and comparisons. Store all outputs locally.

| Field | Unit and interpretation |
|---|---|
| ready, coverage | Distinct exercises with a qualifying question and worked method, and problems with at least one such exercise |
| personal, personal_questions, personal_final | Two-step exercises grounded in the same case, problems with at least one, and problems with one targeting the final step |
| correct, explain, apply | Personal exercises by teaching action |
| post_draft, intervening | Personal exercises based on a reply after the draft, and the subset with an intervening exchange before the original question |
| consequence | Personal exercises with a runnable comparison that changes the downstream result |
| chained, fresh | Exercises preceded by a public worked input, and those with an input demonstrated after the draft |
| dependencies | Union of personal and chained exercises, each counted once |
| live_ready, live_personal, archived | Exercises opened live, corresponding personal exercises and exercises assembled from the archive |
| same_turn | Publicly linked exercises with a recognized derivation without an identified prior disclosure in the selected reply |
| calculations | Required calculations across the generated exercises, including optional comparisons |

The original sessions are fixed. The teacher changes public disclosures and the runnable practice, while the recorded learners follow their original transcripts. A difference in exercise counts cannot establish learning gains or a causal effect of tutoring. Paired comparisons should retain all eligible questions, including ties. This pilot addresses a different task from the earlier count of shared examples.
