# Track 2 · Individual feedback in a MathDial class

A teacher has several attempts at the same draft. Who should receive help next, and which earlier calculation makes that help useful? This study uses the [original classroom bank](solution_board.md), its ordering and the textbook curriculum setting. The group, the teaching actions and the parallel work schedule are benchmark constructions. MathDial supplies the recorded role plays.

## One learner's explanation

Suppose Ari wrote 15 − 5 = 10 and nobody has justified 15. The teacher can reconstruct 12 + 3 = 15 in response to Ari's calculation and give Ari the full explanation. Alternatively the teacher can invite Bo to work out 12 + 3. If Bo succeeds, the class can now use that calculation. Ari still needs the completed explanation returned. Another learner can give a direct calculation such as 12 − (5 − 3) = 10 and bypass the subtotal entirely.

A forward demonstration starts from a learner's supported work. For a problem about two stores, Ari may already have written 12 + 3 = 15. The teacher can show 15 − 5 = 10, then ask Ari to find the total for the two stores. A demonstration of this kind can supply only an intermediate quantity. No forecast assumes that Ari's next reply will answer the new question.

Each delivered explanation contains one learner-specific endpoint and enough cited steps to justify it. A student equation, an attributed statement or a teacher correction of that person's own mistake can supply the endpoint. A disclosed answer restated with a meaningful attribution requires a teacher explanation and is marked guided. Another person's answer cannot supply the endpoint. A role can be ambiguous, and unsupported or unparsed work can remain uncredited.

## Repeated quantities in the textbook

The curriculum starts with the original arithmetic graph. A computed value can coincide with a given. If two runners move at 18 and 9 units per second, their relative speed is also 9. Using the literal 9 in a final division can inadvertently bypass the subtraction. The curriculum pass looks for worked results with no outgoing link and one possible later consuming operation. Equal producers require separate input positions. Repeated positions must be interchangeable in the same signed sum or product. Percentage units require evidence in the source line and an exact conversion. The pass checks that all evaluated quantities and existing dependencies are preserved. It sees no student responses.

This is an inference about the intended reference solution. A unique use is not a guarantee of semantic identity. The run records changed operations in `reconnected` and remaining steps outside the final derivation in `outside_path`. An extra step can be a worked aside or an unresolved dependency. The question stays in the study in either case.

## How a class runs

1. Open the first exchange from each nonempty tutorial. Each question receives as many teacher periods as its longest recorded tutorial has exchanges. Keep the original questions and record counts, including singletons.
2. The teacher sees masked problem text, the draft, textbook step labels and their links, available work, open assignments, previously shared work and the next recorded tutor prompt for each active conversation. It chooses one action before any new replies are revealed.
3. **Ask** for a calculation with a blank, **present** a submission or **explain** a specific error, assertion, implicit input or grouping. **Derive** reconstructs one missing input cited by the learner. **Extend** demonstrates an intermediate application of an already supported student result. A newly worked quantity can open a follow-up problem for that learner. At a fork the teacher chooses the application. A review can cite connected earlier calculations in the same handout. It cannot import an unrelated solution.
4. **Listen** opens one exchange. **Wait** lets assigned work continue. The addressed conversation advances if another exchange is available. Students with outstanding work may continue in parallel until they need help, withdraw a claim, make a recognized mistake or finish their assignments. Each conversation advances at most once per period. The transcript order is fixed.
5. A closed explanation reaches the addressed learner through a relevant new contribution or an answer to assigned work. If later work by another learner supplies the missing proof, **return** explicitly sends the supported explanation back. A personal handout records its sources and delivery period. Withdrawal of a cited source invalidates the handout. A finished transcript can still receive written feedback.

The calculator checks rational arithmetic and input-preserving transformations, including equivalent direct calculations and a single regrouping of signed terms or factors. For example, 50 − 31 can use 50 − 3 − 21 − 7 when the teacher explains 3 + 21 + 7 = 31. Matching the answer 19 with 42 − 23 fails. An equation or a role attributed through a subject, question or context can prompt feedback. The role and language matchers are heuristic. The model receives masked text, which can retain number words. It has no access to future replies. The provided curriculum and calculation checks make this a planning task with a supplied subject model.

## Interpretation

The primary outcome is the number of learners who have a live, delivered, mathematically supported explanation when the class ends. Every learner counts at most once. No points are assigned for extra turns, citations, difficulty or the choice of strategy. Report the participant denominator and paired differences by original question. The diagnostic fields can overlap.

* `student` indicates an endpoint supplied by the learner. `independent` requires student calculations for the whole selected path. `guided` reports a path using a tutor-disclosed quantity. `assisted` includes teacher demonstrations, such as an explicitly reconstructed input or forward example (`bridge`).
* `earlier` marks reuse after at least one intervening period. `mixed` records different contributors. `multistage` records several posting periods. These describe the selected proof and do not by themselves show a need for memory.
* `order` and `final` are fixed priorities over legal actions with full history. Both can skip completed steps and combine linked work. `cue` uses prompt vocabulary. `plan` recalculates which handouts can be delivered, which inputs they need and which stalled learner can resume. `reserve` also estimates how many handouts could still be completed with known work and the remaining periods. This estimate is a heuristic.
* Flash chooses an action id after a worksheet tool previews immediate changes to the board and active assignments. The preview uses only eligible notes. It supplies no ranking, future responses or expected learning gains. A single legal action executes automatically. An invalid response consumes the period with no teacher action.
* `latest`, `reserve_latest` and `flash_last` keep each learner's latest exchange for new private citations, along with public work and pending assignments. Their partners have the full private record. This changes both reading and retrieval. It is a comparison of access to history. The policies are developmental comparisons, separate from the controllers in the original manuscript.

Success means delivery of a supported explanation in this constructed interaction. The recorded replies cannot establish a causal effect on mastery. Report these outcomes separately from the earlier shared-board results because the interaction and the definition of delivery changed.

## Reproduction

From the replay directory, with the [audit environment](../construct_audit/README.md), use private paths for the source, the original question bank, the decision ledger and the output. Omit the ledger for rules alone. Providing a ledger without a positive call budget replays saved decisions offline.

```bash
set -eu
umask 077
python -m unittest -q test_clinic_room test_solution_board
study=(python -m teaching_pilot.clinic_study "$MATH" "$T2")
"${study[@]}" "$OUT/rules30" --limit 30
printf '%s\n' "$DEEPSEEK_API_KEY" | "${study[@]}" "$OUT/paired30" --limit 30 --ledger "$LEDGER" --calls "$PILOT_CALLS" --workers "$WORKERS"
printf '%s\n' "$DEEPSEEK_API_KEY" | "${study[@]}" "$OUT/paired" --ledger "$LEDGER" --calls "$MAX_CALLS" --workers "$WORKERS"
"${study[@]}" "$OUT/replay" --ledger "$LEDGER"
```

The worker uses DeepSeek Flash. Each invocation caps new requests. Identical requests share a receipt. A STOP file next to the ledger pauses new work. Reuse the ledger to resume, with only one writer at a time. The worker replays all policies locally after collecting the decisions. The output contains a JSON summary and compressed JSON Lines with choice ids, citations, handouts, newly opened exchanges and outcomes. Keep receipts, raw text, logs and credentials private.
