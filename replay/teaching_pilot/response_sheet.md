# Following up on an unfinished calculation

This Track 2 pilot uses the same MathDial questions and [shuffled classrooms](consultation.md) as the [appointment pilot](appointments.md). A teacher can leave a calculation open, ask about one of its parts and return to the original calculation when the learner has supplied a useful result. Only a recorded contribution can complete an objective.

## A lesson across several visits

Consider a teacher who asks how many pens two stores have left if each started with 12 pens, received 3 more and sold 5. The first question might leave the answer to `2 × ((12 + 3) − 5)` blank. A learner who works out `12 + 3 = 15` makes a shorter question possible. The teacher can ask what remains in one store, invite the learner to try again after an error, or go straight to `2 × (15 − 5)`. If the learner finds 10 for one store, the original question can become `2 × 10`. Both revisions refer to one original goal. A learner can also solve the problem directly.

The teacher sees the original tutor's next prompt before the learner replies. Each period the teacher can address one learner, listen, or wait for work in progress. A teacher may ask a question on the first visit. A worksheet includes a quantity, its calculation with a blank result and any citations to earlier work. The model chooses among proposals compiled from its own problem-only outline. It sees the problem, draft, dialogue, open questions, operations and tentative interpretations with arithmetic amounts masked. The environment retains the amounts for execution. The private solution and future replies stay outside the policy.

At the end of a period, the selected learner and everyone already working advance by one recorded exchange each. A learner with outstanding work continues until a calculation, recognized contribution or withdrawal, request for help, or departure. The teacher can use this time to visit another learner. The longest recorded dialogue across the course determines the number of periods. The roster and horizon are common to all policies.

The record is a MathDial role play. A decision changes whose work becomes available and what the teacher can build on. The wording of the recorded exchanges stays fixed. This task measures how well an instruction fits subsequent student work. It cannot estimate the effect of a new question on a person's learning.

## What counts

* The actor reads a separate notebook for each learner. A demonstrated calculation can provide an input directly. A verbal result or an operand used correctly in a later equation can supply an input when it fills a previously assigned blank. A complete fresh calculation stays available for a new goal.
* A revision must use newly available work on a prerequisite and reduce the number of operands in the open calculation. It takes a period and keeps the original question's identity. Withdrawn or contradicted evidence invalidates the corresponding answer and any still-open question that cites it.
* After the session a second notebook processes the same timeline using the reference graph. It checks the target, citations, the expanded arithmetic relationship and exact result before processing each reply. The existing [equivalence checker](appointments.md) accepts supported rearrangements and alternate groupings. It also recognizes an explicit unit rate with denominator one. A matching number alone cannot identify a mathematical role.
* A correct contribution from the same learner during or after the visit that posed the question can close it. The verifier distinguishes calculations, verbal answers anchored by a quantity or the original tutor question, and operands used in a verified later calculation. For the latter it checks that the input is unambiguous and excludes givens and amounts in the current tutor prompt. An answer disclosed in that prompt receives no credit. Other sentences in the reply can still contain mistakes.

Report completed objectives and the subset reaching the final quantity separately. Count each learner and objective once per section. There are no rewards for a particular order, number of revisions or use of history. A section can reuse a dialogue from another section.

## Reading the logs

Each output contains `summary.json` and `sessions.jsonl.gz`. The latter logs assignments, automatic exchanges, public interpretations and offline grades. Personal visit numbers index evidence. Calendar periods index the whole class.

| Field | Meaning |
| --- | --- |
| `issued`, `complete`, `final` | New assignments including repair attempts, credited objectives and credited final quantities |
| `revisions`, `status_reduced`, `revised_complete` | Attempted revisions, verified revisions and completed original goals with a verified revision |
| `applications`, `after_return` | Verified questions or revisions using previous work, and the subset citing a response to a previous assignment |
| `linked_complete` | Completed goals citing a response to an earlier assignment, either directly or during a verified revision |
| `delayed`, `words`, `operand` | Completions on a later visit, completions attributed to a verbal response and completions by correct use in another calculation |

The order rule prefers a question over listening, then roster and outline order. The final rule prioritizes the tentative final quantity, then less-visited learners. The respond rule matches words from the current tutor prompt to quantities, then favors repairs, prior work and fewer visits. Latest applies that same rule but limits new citations and explicit repairs to the last personal exchange. It retains open work and completed objectives. Flash chooses an action when there is a choice. An unambiguous single option is executed locally.

## Run from the replay directory

Use Python 3.13, the [audit environment](../construct_audit/README.md), the MathDial source MATH, the released T2 question bank and the private [problem outline receipts](board.md) PREP. Start with N set to 5. Give each question prefix its own OUT directory. Reuse the same rooms file for both settings. Leave off the ledger argument for the four rule policies alone. With a saved ledger these commands replay offline.

```bash
set -eu
umask 077
mkdir -p "$OUT"
python -m unittest -q test_response_sheet
run=(python -m teaching_pilot.response_study "$MATH" "$T2" "$PREP")
common=(--limit "$N" --rooms "$OUT/rooms.json" --ledger "$LEDGER")
"${run[@]}" "$OUT/revision" "${common[@]}"
"${run[@]}" "$OUT/fixed" "${common[@]}" --fixed-pages
```

The fixed-pages setting keeps an open calculation unchanged. Both settings allow new questions and adaptive scheduling. The optional serial flag advances only the booked learner. The no-handoff flag removes inputs supported only by a previous worksheet while preserving independent calculations.

To collect new DeepSeek Flash decisions, install the same code on the worker and keep each ledger private with a single writer. The credential travels over standard input. MAX_CALLS limits new requests for that invocation. Use the same worker arguments after the fixed-pages flag for the second run.

```bash
printf '%s\n' "$DEEPSEEK_API_KEY" | "${run[@]}" "$OUT/revision" "${common[@]}" --worker ssh -T "$HOST" "cd '$REMOTE_REPLAY' && python3 -u -m teaching_pilot.consult_actor '$REMOTE_LEDGER' --role response_sheet --calls '$MAX_CALLS'"
```
