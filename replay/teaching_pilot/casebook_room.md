# Track 2 · Returning to an earlier claim

This optional MathDial study builds on [individual feedback](clinic_room.md). The original bank fixes the questions, learner groups, order and time available in each classroom. The teacher has one action per period. The longest retained conversation for the problem determines the number of periods. There is no reward for elapsed time or citation age.

## A decision across visits

A learner says there should be eight novels left. The shared draft also says eight. This gives a teacher a question to investigate. It supplies no valid calculation. The teacher could ask for the stock after a delivery, ask for the final calculation, or spend the next period helping someone else.

Several visits later the same learner calculates that twelve novels plus three gives fifteen. A teacher can now revisit the claim, cite both visits, and show that lending five leaves ten. The calculation belongs to the learner. The final correction belongs to the teacher. A peer who also computed fifteen cannot supply the learner's personal contribution.

* A proposal requires an attributable assertion about the requested quantity and agreement with the explicit wrong answer in the draft. The draft alone cannot establish authorship. A proposal alone cannot supply a worked example, justify reconstruction of an arbitrary step, or finish a lesson.
* A question about an input can carry the disputed claim with that assignment. Both history conditions keep such a record. A competing assertion about the same target can cancel it, as can a withdrawal. Retracting a cited input invalidates a dependent handout.
* A `reconcile` action needs a later, still available calculation by that learner. Its operands must be justified. The teacher expands the reference solution around this input and checks the substitution with exact arithmetic. `connect` explains an already stated result using the learner's own verified step. A disclosed result remains guided. The usual route for a valid direct solution stays available.
* Spoken arithmetic must specify the operation, inputs and result. A method has to match a curriculum quantity. The reader checks explicit incompatible rates and treats an unrecognized expression as missing evidence. These are conservative text rules with possible attribution errors. A narrowly defined `source_conflict` flag records a reversed count ratio for inspection. It never changes a grade or drops a problem.

## Interpretation

The seven rules and two Flash configurations use the same classroom. The latest-reply versions keep each participant's last exchange, posted work and pending assignments. A question about one input preserves the earlier claim for that input. Full access also permits retrieval of other live private work. This comparison measures access to recorded history through the interface, including the available actions.

Report supported handouts (`complete`), learner-supplied conclusions (`student`), and proofs made entirely from learner calculations (`independent`) separately. `reconciled` counts final handouts using a teacher reconstruction and `revisits` counts attempted corrections. The learner receives no credit for supplying a reconstructed conclusion. Analyze differences by original problem to account for shared classroom work.

The optional trace replays each selected correction up to its decision point. For each surviving reconstruction it gives the personal visit numbers, classroom period, whether the earlier claim was attached to the corresponding assignment, whether the latest-reply menu offers that action, and whether any action there previews an immediate handout to that learner. This local comparison leaves earlier choices unchanged. A different teaching plan may still reach the goal. The next archived reply is unavailable when these fields are computed.

The classroom and parallel work schedule are constructed. The teacher can change the tasks, timing, shared proof and feedback delivered. Recorded role plays cannot establish how a real learner would react or whether mastery increased. These configurations are developmental comparisons, separate from the nine controllers in the paper.

## Reproduction

Run from `replay` in the [audit environment](../construct_audit/README.md) with private inputs and output paths. The legacy study is available by omitting `--casebook`. Use one writer per ledger. Omit the two paid commands to work offline with an existing ledger.

```bash
set -eu
umask 077
python -m unittest -q test_casebook_room test_clinic_room test_solution_board
study=(python -m teaching_pilot.clinic_study "$MATH" "$T2")
"${study[@]}" "$OUT/rules" --casebook --limit 30
printf '%s\n' "$DEEPSEEK_API_KEY" | "${study[@]}" "$OUT/pilot" --casebook --limit 30 --ledger "$LEDGER" --calls "$PILOT_CALLS" --workers "$WORKERS"
printf '%s\n' "$DEEPSEEK_API_KEY" | "${study[@]}" "$OUT/full" --casebook --ledger "$LEDGER" --calls "$MAX_CALLS" --workers "$WORKERS"
"${study[@]}" "$OUT/replay" --casebook --ledger "$LEDGER"
python -m teaching_pilot.casebook_trace "$MATH" "$T2" "$OUT/replay/lessons.jsonl.gz" > "$OUT/provenance.jsonl"
```

Identical requests reuse cached receipts. A ledger without a positive call budget permits only offline decisions. Keep source text, traces, receipts and model credentials private.
