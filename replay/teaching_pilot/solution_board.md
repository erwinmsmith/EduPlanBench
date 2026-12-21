# From several MathDial attempts to a worked correction for each learner

This Track 2 study extends the [unfinished worksheet](response_sheet.md). Each question in the original bank defines one class. Its members attempted the same problem from the same incorrect draft. The role plays keep their own transcripts. The class is a constructed teaching exercise.

## The educational decision

A teacher can use one learner's work to help others justify an intermediate result. Each person's last step must come from their own work or a correction addressed to their own specific mistake. A shared example can therefore help several learners finish different explanations.

For example, one learner worked out 12 + 3 = 15. Two classmates each wrote 15 − 5 = 10. The teacher can first present the two conclusions and later explain where 15 came from. Alternatively, the teacher can show the first learner's calculation and ask the second learner to work out what remains. Both paths can complete a correction. A learner who writes 12 + 3 − 5 = 10 has already supplied the entire calculation. They need no separate subtotal. The third learner still needs an individual endpoint.

One teacher move takes a class period.

* **Ask** one learner for a quantity, optionally using a connected set of examples taken from the current notes. A follow-up can ask for a correction or use a newly available subtotal to shorten an open question. The result stays blank.
* **Present** a calculation from an earlier submission. Its author, personal visit and position in the original reply stay attached to it. A shortened calculation can expose a new gap.
* **Explain** a quantity that a learner stated in words, used implicitly in a correct calculation or attempted incorrectly. The teacher supplies a worked relation. This is a teacher contribution. It can never count as independent student work.
* **Listen** to a paused learner or **wait** for ongoing work.

The first archived exchange from each member opens at the start. Thereafter, each person working independently advances one exchange per period. A recognized error, a withdrawal or a question pauses their tutorial. The next action addressing that learner can resume it. The upcoming original tutor prompt is visible before the learner's reply. An outstanding assignment can receive an answer later. The longest recorded tutorial in the class defines the default period budget. A departure prevents new questions but preserves documented examples. A retraction can invalidate an earlier contribution and leave dependent work unexplained.

The teacher chooses where to spend time, whose tutorial to resume and how to use earlier work. The original words in a transcript remain fixed. Completion measures a mathematically supported explanation for the learner, including teacher assistance. Learning gains would require other evidence.

## Two preparation settings

The default teacher asks DeepSeek Flash for a problem-only solution outline before seeing the class. The outline can be wrong or empty. An empty outline keeps the question and students in the denominator. In the curriculum setting the calculator receives the textbook relationships in advance. It constructs an exercise catalog from the original worked solution alone, with arithmetic amounts masked in the labels. The model chooses whom to address and what to do. This setting isolates planning with a supplied curriculum. Its scores should be reported separately from planning with a model-written outline.

The curriculum compiler first reads explicit equations. For unparsed endpoints it normalizes common notation and checks recorded rate, fractional and unit identities using exact rational arithmetic. It uses no learner replies in this step. Unresolved sources and missing conversations are reported. A single-step question or a single-member room remains eligible. No outcome is used to choose questions.

The model receives masked teacher captions, the original problem and draft, the current board, participant histories, pending work, candidate actions and estimated gaps. The masked text can retain number words, mathematical vocabulary and identifiers. The private verifier reads the original reference calculations and the actual exchanges at the same addresses. It never provides its marks to the teacher. Every proposed contribution is checked against the reference role and a still-active source. A student equation may omit an input's derivation. Credit then waits for a supported explanation of that input, which can be supplied later by another class member. Equal numerical answers alone cannot prove a path.

## Outcomes and policies

The primary count, `complete`, is the number of personal endpoints backed by a closed derivation through the class board. Divide by `eligible_records` for a descriptive rate. The question is the shared unit for paired comparisons. `groups_solved` counts questions with any complete explanation and `all_solved` counts those with explanations for every member. These outcomes measure different things.

* `student` requires the endpoint to have a learner-supplied result. `independent` requires all selected evidence to be explicit student calculations. `assisted` counts explanations using a teacher demonstration. `elicited` indicates a contribution in response to a pending question.
* `mixed` counts explanations with several contributing learners. `multistage` uses contributions posted in separate periods. `earlier` uses a note first posted after at least one intervening period. These diagnostics use one valid derivation per learner and can overlap. They add no points.
* Order and final use fixed priorities over the changing action menu. Both have access to the full archive. Cue matches vocabulary in the next tutor prompt. Plan considers how many learners can complete an explanation and which inputs are missing. Latest runs that planner with only the latest classroom batch available for new citations.
* Reserve computes how many endpoints could be closed by presenting known work in the remaining periods. It enumerates possible shared quantities, then budgets individual presentations. It considers an answer to the proposed question separately from work already available. Reserve latest expires private notes after each classroom period. This is a planning heuristic with an exact presentation subproblem.
* Flash uses the full record. Flash last retains the most recent exchange of **each learner**, posted evidence, current progress and open assignments. That is a different restriction from the latest classroom batch. Both models use the same prompt and problem materials. Only a genuine choice makes a model request.

These are seven executable rules and two model memory settings. They are a separate developmental experiment from the nine controllers in the paper.

## Run in the replay directory

Use the [audit environment](../construct_audit/README.md) and a private output directory. MATH and T2 name the MathDial records and original T2 bank. PREP contains the [problem-only outline receipts](board.md). Question order follows first appearance in the source. The limit is an inclusive index in that order. Leave it unset for the full bank.

```bash
set -eu
umask 077
python -m unittest -q test_solution_board
study=(python -m teaching_pilot.solution_study "$MATH" "$T2")
"${study[@]}" "$PREP" "$OUT/rules" --limit 30
"${study[@]}" "$PREP" "$OUT/authored" --paired --ledger "$LEDGER"
"${study[@]}" - "$OUT/guide" --curriculum --paired --ledger "$GUIDE_LEDGER"
"${study[@]}" "$PREP" "$OUT/identities" --scales --paired --ledger "$LEDGER"
```

The optional scales pass changes only the verifier. It checks additional identities for percentage changes, neutral factors, doubling and reciprocal rates. Keep its results separate when comparing to a frozen run. The no-share flag limits new worksheet examples to the learner or already published work. Class discussion can still share an example. Fixed pages disables shortening an existing question. No explanations disables teacher demonstrations.

For a new paid collection on a private host use the same inputs with a fresh single-writer decision ledger. Run with a small prefix first. The worker processes questions concurrently, keeps each class in chronological order, deduplicates identical requests, then replays from disk. The call limit is per invocation. A STOP file beside the ledger pauses new calls. Restarting reuses completed decisions. Omit the curriculum flag and supply PREP for model-written outlines.

```bash
printf '%s\n' "$DEEPSEEK_API_KEY" | python -m teaching_pilot.solution_worker "$MATH" "$T2" - "$GUIDE_LEDGER" "$OUT/guide" --curriculum --paired --limit 30 --calls "$MAX_CALLS" --workers "$WORKERS"
```

Each result has a summary and a compressed record of classroom moves, addressed learners, board changes and private grades. Keep all source text, prompts, credentials, receipts and logs outside the public repository.
