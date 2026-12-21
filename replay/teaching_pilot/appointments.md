# Personal tutoring decisions across MathDial visits

This Track 2 pilot uses the [consultation](consultation.md) problem split and shuffled sections. Use the choices flag for the joint instructional task. The separate appointment mode isolates scheduling with an automatic worksheet selector. The archived conversations, previous pilots and released paper results stay intact.

## Decisions and feedback

Each student has one original conversation about one problem. Each section has as many periods as the longest recorded conversation across the problems in its course. The actor is told the number of remaining periods. It cannot read a student's record length, dialogue index, reference graph, unobserved exchanges, grades or other sections. A recorded dialogue is a role play, and a section may share records with other sections.

At the beginning of each period, the instructor books a student and either listens or assigns one exercise. The first visit must listen. Subsequent choices can cite an active earlier calculation, verify or repair it and teach a particular dependent quantity. They can also use the result of an earlier worksheet. An assignment spends that proposed objective for that learner, including failed assignments. At the end of the period only the booked student's next archived exchange opens. Departure is then observable. Others stay where they were. An invalid response consumes the period without opening a reply. A new response can introduce a method, retract earlier evidence or close a goal.

A problem-only Flash outline supplies tentative named quantities. A public arithmetic compiler constructs offers from prior work. The joint Flash instructor receives the redacted problem and dialogue, previous assignments, candidate diagnoses, quantities and operator patterns, with placeholders for arithmetic inputs. The compiler still handles amounts. Numbers in identifiers and visit indices remain visible. A subsequent worksheet may use y, the output of a particular earlier assignment. The verifier checks the original citation, the identity of the earlier worksheet, exact substitution and evaluation through the chain. An earlier assignment is a teaching resource. It is not a claim that the student answered it. The choice changes what can be assigned later and which recorded feedback becomes available. The text of the next recorded reply is fixed regardless of the exercise.

## Credit and alternative solutions

For each learner count each accepted reference objective once. Also report how many were final quantities. Scores have no bonuses for listening, history use, changing plans, longer derivations or using an earlier worksheet. Each submission needs a live citation, an appropriate diagnosis, a checked calculation, a verifiable application to one unambiguous outstanding objective, the correct exact value and no answer disclosed in the question. Arithmetic verification does not grade free-form pedagogy or establish human learning gains.

The composed verifier recognizes an equivalent student setup as well as an equivalent teacher application. It expands prerequisites through the solution graph and can pass through several nodes. Signed sums of products preserve the checked variable and input factors. This supports reassociation, distribution, exact reciprocal scales, and alternative groupings of a demonstrated subtotal. A prior independent operand can be unfolded when its derivation is identifiable. For example, from x equal to the verified 12 + 3, both (x − 5) × 2 and 2 × x − 5 × 2 prove the same endpoint. Asking for an intermediate result on one visit and doubling it on a later visit can also reach that endpoint. Neither an unrelated formula giving 20 nor a pair of invented cancelling constants proves the route. A composed application earns its explicit target only. The verifier is conservative for unmodeled equivalent forms, ambiguity between roles with equal amounts and non-arithmetic reasoning.

The log distinguishes the first appearance of a learner and goal, a source citation, and a route. A route uses the learner, source, proposed target, quotation address and earlier worksheet if present. Keeping the same menu open for another turn creates no new route. A section with repeated opportunities can still have no accepted exercises. Check the issued, accepted and final counts separately.

## Comparisons

* Order stays with the first available student. Rotation first serves the least visited student. Both prefer an exercise for their chosen student.
* Ready prefers a student with an exercise, then fewer visits and roster order. Latest uses this rule and only permits citations from the last personal exchange. It still remembers issued work and maintains the public record. Forward prefers a forward application to an inverse. Final prioritizes an exercise for the final quantity in the teacher's tentative plan.
* Disabling handoffs still permits a fresh direct derivation from earlier student work. This tests the value of the worksheet itself. Removing the old student citation is a different restriction.
* Without the choices flag a deterministic instructor previews a single offer. Continue then prioritizes offers which can use an earlier worksheet. These scheduling runs have different prompts and action spaces.

For exact scheduling, freeze a local instructor so that each student's prospective sequence depends solely on their own prefix. The default uses the single-offer instructor. Combining the independent and choices flags uses recognition of equivalent public methods and the first forward offer when available. These scheduling values do not optimize all actions of the joint Flash instructor. The separate curriculum variant provides a verified reuse or recalculation exercise on arrival, choosing the first unresolved goal in reference order. It exposes only redacted dialogue and departures to the scheduler, with no preview. Keep this diagnostic separate from public results.

The exact solver uses a uniform independent draw from each problem's recorded alternatives. It groups identical visible histories. A hidden grade cannot split a group. It computes total accepted objectives across the Cartesian product using exact integer arithmetic, then reports expected objectives per section. These are in-archive optima for the specified information and scheduling policies. The products are possible assignments of recorded dialogues, not additional independent observations.

A fixed calendar prebooks every appointment. The skip variant may have reserve bookings and pass over departed students at no cost. In the once variants the scheduler may choose when to replace the remaining calendar after any observed prefix, with a different suffix for each branch. The unrestricted scheduler can decide anew each period. For a partial default calendar, unrestricted decisions at its end bound every completion. For a fixed calendar with skips, the marginal value of the next booking is the pupil's expected gain times the probability that other pupils leave room for it. Independence makes that probability computable from booking counts. The exact solver is designed for small courses. Its state count can grow rapidly. A gap measures a benefit of scheduling with repeated observations within those policy classes. It gives no out-of-sample guarantee and no lower bound on a model's memory size.

## Reproduce from the replay directory

Use Python 3.13 and the [audit environment](../construct_audit/README.md). The private variables MATH, T2 and PREP point to MathDial, the original T2 bank and the problem-only [outline receipts](board.md). Use a separate output directory and manifest for each prefix N. Keep the original manifest for replay. Only the first online command needs a matching instructor ledger. Omit the ledger to run rules only.

```bash
set -eu
umask 077
mkdir -p "$OUT"
python -m unittest -q test_appointments
run=(python -m teaching_pilot.appointment_study "$MATH" "$T2" "$PREP")
"${run[@]}" "$OUT/clinic" --limit "$N" --choices --rooms "$OUT/rooms.json" --ledger "$CLINIC"
"${run[@]}" "$OUT/direct" --limit "$N" --choices --no-handoff --rooms "$OUT/rooms.json"
"${run[@]}" "$OUT/schedule" --limit "$N" --independent --choices
"${run[@]}" "$OUT/curriculum" --limit "$N" --independent --curriculum
"${run[@]}" "$OUT/regrade" --limit "$N" --regrade "$OLD_CONSULTATION_OUTPUT"
```

The last command validates the archived consultation log with its original grader, then rechecks the same actions with the composed verifier. It does not launch a new simulation. The exact and regrading modes leave the preparation argument unread when using the private curriculum or an old log. For a paid online pilot, keep each ledger single-writer. Send the credential on standard input to a worker running the same code. Only the public observation is sent for each decision. For the single-offer mode omit the choices flag, use a separate ledger and change the worker role to appointment.

```bash
printf '%s\n' "$DEEPSEEK_API_KEY" | "${run[@]}" "$OUT/clinic" --limit "$N" --choices --rooms "$OUT/rooms.json" --ledger "$CLINIC" --worker ssh -T "$HOST" "cd '$REMOTE_REPLAY' && python3 -u -m teaching_pilot.consult_actor '$REMOTE_LEDGER' --role clinic --calls '$MAX_CALLS'"
```

Keep classroom manifests, compressed transcripts, API receipts, logs and analysis outputs private.
