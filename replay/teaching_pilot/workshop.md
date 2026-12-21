# Authored MathDial workshops

This optional Track 2 development task extends [inquiry lessons](inquiry.md). The teacher authors a checked calculation and a follow-up program. The actor has no reference solution graph, target step identifiers or list of scored actions. Correct syntax or a correct final number alone cannot earn a teaching outcome.

## What the teacher controls

* One original question forms a class. Dialogue cases progress in synchronous rounds. When a learner submits explicit arithmetic, the author sees the problem, common incorrect draft, that learner's exchanges through the current reply, the current unfiltered list of calculations and any previous teaching messages for this learner. It can cite one calculation or pass. The author cannot borrow another learner's work.
* The author decides whether to reuse the method, recalculate an arithmetic error or rebuild a faulty expression. It writes the checked arithmetic, a proposed application with one live input x, a value and a draft question. A public calculator can return one error for revision. This tool checks internal consistency only.
* A coordinator chooses one pending exercise or waits. It sees the active offers, the corresponding histories and announced departure times, previous teaching decisions and the next problem text. It can defer an exercise. Changed work or a solved goal can invalidate an earlier offer. A spent slot is never refunded. The next problem is a public curriculum preview, including on the last problem of a prefix if a following problem exists.
* The first pass retains the teacher's unverified notes so that a poor selection has consequences. Preparation chooses one earlier note before any new replies. The separate **certified exercise** task gives the teacher only programs from previously completed classes that passed the private checks. The current class never supplies its own examples. Failed and duplicate decisions remain in the original denominator.

The common timetable, one exercise per round, recorded lengths, source order and one calculator revision are protocol assumptions. The learner replies are archived MathDial role plays. The simulation changes lesson materials and future choices. It cannot measure how a person would respond to those changes.

## Private checks

Use original calculations leading to the solution. An authored exercise must start from an actual calculation in the cited learner's submitted work. A copied draft cannot be the citation. Directly connected quantities can be taught in either direction when the input is isolatable. A learner's intermediate sum or product can be factored out of a larger operation if its signed operands match unambiguously. Previously solved or disclosed goals stop being eligible. For a result unique among the reference quantities, a correct explicit earlier calculation of that amount can also close the goal. These conservative rules can reject valid alternative explanations.

Check the diagnosis and corrected setup, then the application as a function of x. A single occurrence under the four operations has the form (ax+b)/(cx+d). Exact rational coefficients identify equivalent functions up to scale. Constant functions, invalid divisions, multiple occurrences and ungrounded changes to operands fail. Subtraction and division preserve operand roles. The grader checks the learner-specific substitution as well. It accepts any supported target with an unambiguous mathematical match. Each learner and target earns credit once. A later worked step matching it is reported separately.

Only the structured worksheet is meant for a learner. It uses the problem, submitted equation, checked activity type and teacher-authored application. Free wording in the model's draft can be misleading even if the arithmetic passes. An explicit mention of the result in the draft question is screened, but the draft is never certified as a faithful explanation. Keep the surrounding private record and answer key out of the learner view.

The second task freezes the original appointments and citations, including unsuccessful ones. Before seeing the learner, the planner selects one earlier worked example from the certified collection for the whole problem. The **advance** controller must retain that program. The **reselect** controller may choose from the same collection after seeing the current work. Both see the same problem, draft, cited equation and learner's conversation up to delivery. Each must provide the diagnosis, corrected setup, numerical parameters in the prescribed slots and exact answer. The earlier example supplies the operators and the location of x. The executable template contains no earlier solution values. No target answer or hidden applicability mask is supplied. These are paired application tasks, separate from the first pass. Different menus and real model errors can both affect the difference.

## Reproduction

Use the [replay environment](../construct_audit/README.md) and Python 3.13. Run from replay. Keep OUT private. MATH is the local raw or normalized MathDial JSONL, optionally compressed. T2 is the original bank. The example uses the first 30 questions before exclusions. Dropping the limit runs the corresponding complete bank. The public bundles contain the full sequence for the simulator. Only the generated per-decision messages may be supplied to a policy. Do not hand the agent a bundle, the scorer or its saved outputs.

```bash
set -eu
umask 077
mkdir -p "$OUT"
python -m unittest -q test_workshop
python -m teaching_pilot.workshop_study "$MATH" "$T2" "$OUT/coverage"
python -m teaching_pilot.workshop_public "$MATH" "$T2" "$OUT/public.json" --limit 30
```

The next commands use the existing Flash client. Set the two request limits and supply a credential through standard input only for paid inference. The bounds count new requests for that invocation. A zero limit replays existing receipts without any network calls. Use one writer per folder. A STOP file in the corresponding receipt directory pauses new calls between batches.

```bash
printf '%s\n' "$DEEPSEEK_API_KEY" | python -m teaching_pilot.workshop_actor "$OUT/public.json" "$OUT/author" --calls "$AUTHOR_CALLS"
python -m teaching_pilot.workshop_study "$MATH" "$T2" "$OUT/results" --limit 30 --receipts "$OUT/author/answers.jsonl" --export
python -m teaching_pilot.workshop_followup "$MATH" "$T2" "$OUT/transfer" --limit 30 --receipts "$OUT/author/answers.jsonl"
printf '%s\n' "$DEEPSEEK_API_KEY" | python -m teaching_pilot.workshop_binding "$OUT/transfer/appointments.json" "$OUT/binding" --calls "$BINDING_CALLS"
python -m teaching_pilot.workshop_followup "$MATH" "$T2" "$OUT/transfer" --limit 30 --receipts "$OUT/author/answers.jsonl" --bindings "$OUT/binding/answers.jsonl"
```

For a separate worker, copy the public input and the teaching_pilot package files __init__, calculations, inquiry_work, flash_worker, workshop_math, workshop_actor and workshop_binding with their .py extensions. Keep the source records and grading modules on the scoring host. Only the two commands that consume credentials need the worker. Replay checks each serialized request against its saved receipt and the expected model name. Missing responses stop scoring.

## Read the results

T2_workshop reports author turns, calculator revisions, proposals, issued slots, distinct accepted exercises and observed later work. The offer ceiling is the best assignment using the frozen set of proposed exercises. The free, ordered, revisit and prepared columns give exact hindsight maxima over all supported time windows regardless of what the actor proposed. The dynamic program may skip a turn. Ordered follows reference target indices. Revisit allows free returns to introduced targets. Prepared additionally allows the first introduction to be arbitrary. These ceilings use hidden information. A small gap means the bank has little power to distinguish the corresponding ordering constraints.

T2_bindings reports all appointments, those with earlier material available, supported citations, proposed bindings, executable bindings, distinct accepted applications, changes from preparation and overlap of the successful sets. A change of example is a different decision from changing the order of classroom topics. Never add these outcomes to the first-pass scores. Keep tasks with no opportunity visible and report actual coverage. No paper scores are overwritten.
