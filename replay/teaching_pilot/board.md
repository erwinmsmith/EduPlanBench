# Planning a lesson from a learner's work

This Track 2 development task reuses the original MathDial bank, role plays and [workshop marking rules](workshop.md). The teacher writes a graph of named quantities and chooses a learning objective before the calculator builds the exercise. It can refer back to this learner's own work. There are no new labels, reward weights, synthetic responses or changes to paper scores.

## What the model sees and decides

1. **Plan the lesson.** Flash sees the word problem alone. It names intermediate quantities, writes their formulas and connects them to the final quantity. The compiler accepts a restricted arithmetic syntax, inlines literals and aliases, and checks dependencies with exact rational arithmetic. One retry can correct compiler errors. A wrong but executable plan remains in the experiment. After two invalid drafts the class stays in the denominator with an empty plan.
2. **Read a submission.** When the reply contains a calculation, a fresh request shows the problem, initial attempt, dialogue prefix, submitted sentences and the teacher's quantity names in alphabetical order. It masks decimal digits and common arithmetic expressions in all these texts. Distinct names that become identical after masking are omitted. IDs identify the displayed entries. The model chooses a calculation, the quantity it believes the learner attempted, and a different next objective. It may pass. The request contains no selectable edges, formulas from the lesson plan, reference solution or later turns. Each request is constructed from its own prefix, even when batched.
3. **Build a personal exercise.** A checked result x must enter a connected calculation. The compiler supports forward and inverse uses, revisions, and in the notebook modes a subtotal factored out of a larger expression. New work can replace a previous claim. Explicit withdrawals retire matching evidence. Equal operands with a different operation are insufficient to identify a quantity. To attribute a changed method, the language choice must identify this calculation and this source in the same submission. For example, a multiplication yielding weeks can use the same two numbers as a division yielding units per week. Naming one does not license reinterpreting the other.
4. **Allocate time.** Stable policy rules assign at most one worksheet per synchronous round. Pending exercises can outlive their original turn while the learner is present. Already issued targets cannot be issued again for that learner. The earliest departure has priority, followed by evidence time, case and plan order. A failed issue consumes a slot. The simulation cannot change archived replies.
5. **Mark privately.** Apply the existing checks for a live personal citation, diagnosis, checked setup, grounded inputs, genuine dependence on x, result and uniqueness of the learner and goal. The grader never helps the actor pick a better option. The worksheet and any observed later derivation are saved separately. Marks assess mathematical and temporal compatibility. They do not certify natural-language fidelity or causal learning gains.

## Comparisons

All primary modes share the same model-written plan and language decisions. Within each comparison, they share the allocation rule. The planner has a record of completed and issued objectives. The personal retrieval comparison changes which work the builder can cite.

| Mode | Decision |
|---|---|
| goals | Commit to the exact quotation, proposed source and requested target. Leave an unavailable target unfilled. |
| ordered | Keep the quotation and proposed source. Take the first feasible target in the teacher's plan when creating the offer. |
| notebook | Commit to the requested target. Retrieve the newest usable calculation from that learner's notebook, with submission order breaking ties. This may be a different starting quantity. |
| snapshot | Use the same objective but allow citations only from the current turn. The model still read the dialogue prefix and the planner still tracks solved goals. |
| curriculum | Give the same notebook and class slots to a fixed priority over targets. Select the first currently feasible target for the learner. |

Each notebook mode starts or revises an objective when a new language decision arrives. A pass cancels it. Issuing an exercise closes it. A fresh submission can reopen planning. The fixed-priority policy also uses the model's plan, participation decision and any role needed for disambiguation. It can revisit a point. It is a strong online control, distinct from a frozen schedule and from the private hindsight capacity.

The optional `--include-prototype` flag also replays the earlier arithmetic-first coordinator and its controls. They allow a method change based on the same operands, which can confuse quantities with different units. They are retained for diagnosis and excluded from the default protocol. In that prototype, a separate short-context reading may agree or disagree with the arithmetic match. Agreement between model calls is no independent semantic label. Requests for a verbal justification or a repair never count as applications.

## Reproduce

Run in the replay directory with the [replay environment](../construct_audit/README.md), Python 3.13, the original bank T2 and the local MathDial JSONL MATH. OUT must be private. The example uses the first 30 questions in the original evaluation order. Use 5 throughout for a smoke test. The coverage command counts all original questions. It never filters what the teacher receives.

```bash
set -eu
umask 077
mkdir -p "$OUT"
python -m unittest -q test_board test_workshop
python -m teaching_pilot.board_routes "$MATH" "$T2" "$OUT/coverage.json"
python -m teaching_pilot.workshop_public "$MATH" "$T2" "$OUT/public.json" --limit 30
```

Only the next command can incur model charges. CALLS bounds new requests for that invocation. Keep the API key off disk. A STOP file in the actor output directory pauses new requests between batches. Use one writer at a time. Supplying no call limit replays saved responses offline. Run the worker with the public input and the teaching_pilot package modules __init__, calculations, inquiry_work, flash_worker, workshop_math, workshop_actor, board_actor, board_plan, board_language, board_goals and board_notebook. The simulation bundle contains future rows. Only serialized decision requests may go to the model.

```bash
printf '%s\n' "$DEEPSEEK_API_KEY" | python -m teaching_pilot.board_actor "$OUT/public.json" "$OUT/actor" --calls "$CALLS"
```

On the private grading host, the following command reconstructs the decisions offline. Each request must match a saved response and the expected model. To include the old coordinator, specify the prototype flag on both the worker and the scoring command.

```bash
python -m teaching_pilot.board_study "$MATH" "$T2" "$OUT/results" "$OUT/actor/answers.jsonl" --limit 30
```

T2_board.json summarizes a prefix, T2_board.csv retains each question and T2_board.jsonl.gz stores decisions, outcomes by issue round and verified worksheets. Positions in the lesson graph and case IDs are zero-based. Turns start at one. The paired triple counts question-level wins, ties and losses for the named reference against that mode. The optional appointments file freezes notebook applications for a separate [example adaptation](workshop.md) task.

* Count all issued applications, failures and idle rounds. The number accepted per question can exceed one. The hindsight capacity is computed over the original private opportunities.
* Historical counts an earlier citation. Recovered requires the cited work to predate the model's objective. Several sources counts different citations available to the public builder, which may be mathematically equivalent. An offer with multiple public targets is no guarantee that even one target will pass.
* The separate coverage report counts live choices per question and round. It distinguishes several targets for one calculation, several targets across a learner's calculations, and several functions of x for the same learner and target. Algebraically equivalent functions count once. These are private opportunities before any policy spends its slots.
* Masking removes written digits from the language decision. Number words, unit cues, role names, ordering of statements and structural clues may remain. The author and calculator use numbers. A successful exercise alone does not establish that language understanding, a long memory or dynamic sequencing is indispensable.
