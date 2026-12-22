# Educational decisions across returns, drafts and assessments

Run the [nine paper baselines](named_agents.md) for the attributed comparison. The [earlier joint study](paper.md) documents preparation of the private bank and model-free controls.

These opt-in pilots use the existing MOOCCubeX, MathDial and XES3G5M sources. They leave the released games, prompts, model receipts and paper tables intact. They evaluate mechanisms with rules and optimization. They cannot establish that teaching caused a human learner to improve.

See the [extended three-track design](evidence.md) for course-wide objectives, observed tutoring branches and joint knowledge tracing.

The [follow-up experiments](cycles.md) test verified cross-unit transfer, reply-dependent diagnoses and paired integrated retests.

See [tutoring handoffs and cross-combination teaching](bridges.md) for the 300-problem allocation study, the annotated release task and the two-assessment KT experiment.

See [evidence order and early preparation](reasoning.md) for the worksheet, binding consultation, optional Flash checks and expanded two-assessment design.

See [planning from archived work and choosing when to revise](pathways.md) for the source-dependent lesson, matched archive searches and optimal single-revision controls.

See [dependent worksheets and continuous KT](continuity.md) for shared retrieval, dated teaching materials, full learner calendars and bounds on a single revision.

See [teaching during revision and following up after assessment](reconstruction.md) for maintained worksheets, controlled solution release and recorded or parallel exit checks.

See [reusing materials and sharing practice time](instruction.md) for worked-example selection, archived teaching moves, matched scheduling controls and observed transfer checks.

See [responding to student reasoning and checking both skills](choices.md) for quotation-based correction, matched course appointments, dual exit checks and observed validation.

See [responding to new reasoning and planning for application](transfer_plan.md) for one-update learner files, memory windows, matched exit checks and controlled practice allocations.

See [active teaching with learner work and integrated practice](studio.md) for executable follow-up exercises and practice actions that update both skills.

See [building follow-up exercises automatically](automatic.md) to generate Track 2 tasks from MathDial records without project labels.

See [revising submitted work and planning the next practice assignment](lesson_returns.md) for individual and same-question MathDial lessons and the learner-wide XES calendar.

See [choosing the next question and following up on a prior attempt](active_questions.md) for Track 2 decisions before the reply, two-step applications and replay of a documented mistake.

See [individual feedback and shared worked examples](tutorial_class.md) for the Track 2 classroom timetable, private and group tutoring decisions and executable case workbooks.

See [planning from claims about quantities](reasoning_class.md) for Track 2 preparation from incorrect drafts, sentence-level teaching decisions and linked exercises across later responses.

See [planning from individual work and teaching a related problem](inquiry.md) for prospective Track 2 decisions, updated personal work, native teacher questions and executable examples across different problems.

See [authored MathDial workshops](workshop.md) for model-written calculations, delayed teaching decisions and adaptation of verified earlier examples without a target reference in the actor.

See [planning a lesson from a learner's work](board.md) for model-written solution graphs, masked objective choices and retrieval of earlier learner calculations.

See [choosing a method across classes and problems](routes.md) for personal citations, a worked-example library, mixed seminars, and exact fixed-agenda comparisons.

See [choosing which work to inspect](consultation.md) for independently shuffled MathDial classes, reviewed citations, and shared materials under identical feedback.

See [personal tutoring visits and equivalent solution paths](appointments.md) for joint student and exercise choices, linked worksheets and exact scheduling with a conditional revision.

See [following up on an unfinished calculation](response_sheet.md) for questions that stay open across visits, student contributions and alternative ways to finish the same problem.

See [building a worked correction across a class](solution_board.md) for sharing cited subtotals, closing personal explanations and planning with a supplied curriculum.

See [individual feedback in a MathDial class](clinic_room.md) for forward demonstrations, personal handouts and the paired history study.

See [returning to an earlier claim](casebook_room.md) for learner-specific follow-up questions, checked corrections and visit-level history traces.

## Replay

Run from the repository's replay directory. Use the [cross-track audit](../construct_audit/README.md) environment. The quantity workshops also use NLTK 3.9.2. Use Python 3.13 with assertions enabled. Run synthetic tests without any records using `python3 -m unittest test_teaching_pilot`. All other commands require the matching private input releases. Keep them local.

```bash
set -eu
panels=("A=$A" "B=$B" "C=$C" "D=$D" "E=$E" "F=$F" "G=$G")
python3 -m teaching_pilot.portfolio "$TRANSFER" "$OLD" "$OUT/links" "${panels[@]}" --both
python3 -m teaching_pilot.portfolio "$TRANSFER" "$OLD" "$OUT/operations" "${panels[@]}" --both --operation
python3 -m teaching_pilot.portfolio "$TRANSFER" "$OLD" "$OUT/triangle" "${panels[@]}" --both --operation --triangle
python3 -m teaching_pilot.booking "$TRANSFER" "$OLD" "$OUT/booking" "${panels[@]}" --both
python3 -m teaching_pilot.worksheet "$T2" "$MATH" "$OUT/math"
python3 -m teaching_pilot.calendar_kt "$CACHE" "$PROD" "$OUT/returned" --reps 8 --returns
python3 -m teaching_pilot.calendar_kt "$CACHE" "$PROD" "$OUT/passive" --reps 8
```

TRANSFER is the integrated course catalog folder. OLD contains the earlier item placements and the 22 reference groups. A through G are the original return folders for the corresponding [clinical panels](../eduplan_v3/clinic/scope.md). T2, MATH, CACHE and PROD are documented in the cross-track audit. Fixed sample sizes and cohort membership come from those releases. The number of simulation tapes controls numerical precision.

## T1. A case conference throughout a course

The unit is a learner in one course. Keep everyone with an eligible original integrated seminar and join their overlapping reviews. Use intact, ordered, non-overlapping assignment returns and each stem family only once. Empty batches stay on the calendar. The schedule is public, including the submitted roster. This is retrospective course planning. It assumes knowledge of what will be returned, with no future grades.

Before the next assignment opens, the teacher can address a prior error using a successful example from a different return. The learner's own example provides the comparison. After a new failure, an earlier success can also supply an analogy with `--both`. The teacher chooses both items and a still-sealed check. Material includes the named concepts and the course's comparison prompt. Only single-premise course links and existing contrasts qualify. No conjunctive proof is split. In the base design a check is linked to either member of the pair. The operation sensitivity also allows pairs with the same nonempty operation label. The triangle sensitivity additionally requires all three links.

A check can serve only one need. Each need receives at most one independent check in a simultaneous return. After all choices, reveal the entire batch. A valid contrast followed by a correct recorded check closes that earlier error for the rest of the course. An unsuccessful check leaves it open. Every new example changes the available evidence. Count distinct errors followed by a successful supported check. Report unsupported proposals, total prior and current errors, all rosters and the hindsight matching ceiling separately. This measures the construction of a supported review, with no simulated score change. It does not diagnose why the learner erred.

* Fixed priorities include reference support and a version ordering by structural scarcity. Both skip conflicts with the visible history. A reactive rule counts only remaining eligible slots. The matching control recomputes maximum coverage. The retry planner uses backward induction over currently supported contrasts and future check dates. It integrates possible successes and failures using independent item frequencies from earlier cohorts. Each new batch refreshes the planning problem. It cannot forecast the arrival of all new analogies.
* The streaming ablations keep the latest batch, earlier grades on the union of the original seminar roots and the public closure ledger. The limited memory is additional to those shared inputs. Store 1, 2, 4, 8 or 16 older grades. Public addresses use either remaining route counts or counts times the reference probability of a majority prediction error. Evictions are irreversible. Unknown grades are imputed by reference majorities for planning only. The evaluator always uses actual marks. Also run a latest-only control, a latest relevant batch control and a lossless per-item error set. No result requires verbatim transcript memory.
* A cold-start diagnostic groups histories by the entire ordered schedule, original root results, latest return and check identity. It excludes policy-specific prior reservations. For a given check, each history permits a set of fully supported actions. Disjoint sets certify that no single action works in both histories. The extra-bit bound allows a fresh encoder with access to all prior records after seeing the query. It is an optimistic lookup bound. An actual streaming planner lacks that access. Full-menu reconstruction and finding one good action are separate measures.
* In the two-way graph every prior comparison edge is absent for equal grades, otherwise directed from the error to the success. With fixed visible vertices, one known grade determines the others along all edges of a connected component given this directed cut. With no known grade only the two constant assignments coincide. Thus a component with n hidden vertices has 2^n possible menus if any vertex is known, and 2^n minus one otherwise. The product over components gives the count before any reservations. The rounded-up log base two is a worst-case capacity over possible binary histories. It is neither observed entropy nor a lower bound for one successful decision.
* The booking variant makes the teacher reserve a later check as soon as the second comparison item arrives. It tests whether early commitment alone creates valuable planning opportunities. It does not modify the main task.

## T2. Supporting a learner's mathematical reasoning

Rejoin all 300 bank items to their complete matching exchanges, including turns omitted from V3. The small hand-coded pilot uses the first ten bank items in file order. The annotation file includes authored dependency graphs and changes in mathematical claims. A number means that the relation was formed and the stated result should be checked. An exclamation prefix indicates a contextual or relation error, a question prefix indicates insufficient reasoning, and null means an unresolved step. Multiple accessible repairs are accepted. Fraction arithmetic checks reference values. Three questions have explicit interpretation caveats.

A draft can target a quantity, request recomputation, request an explanation, close a justified solution or require independent transfer after disclosure. Each reply permits one draft. The agent receives no validity signal until all drafts are submitted. A proof notebook can carry citations to the initial work or learner turns. Revised claims invalidate superseded proof and unsupported dependencies cannot support a handoff. The proof control uses annotation oracles for hints and citations to measure information availability only. It is separate from the rule baselines. The constant initial diagnosis also uses an oracle. The number baselines know the reference value, but have no hidden claim annotations.

The original teacher and learner exchanges are exogenous. Only the proposed feedback artifact changes. A recommendation is never passed off as the cause of an observed reply. Independent annotation and an interaction model with supported branches would be needed to treat this as an online tutoring benchmark.

## T3. Knowledge tracing on assessment calendars

Use the original 300 learners, calibrated pooled emissions and transitions and the original initial strata. Compare the first post-stratification session to the original 150-interaction prefix, completing tied timestamps in each. The public calendar lists future skill counts. The exercise pool contains training-supported items outside the learner's sequence. Each gap gives one opportunity to recommend a practice item or rest. The timetable and the action capacity are benchmark choices. Assessment dates and question identities come from the logs. Hidden response draws for practice and optionally assessments come from the original KT model. Real future marks are never used to update counterfactual states.

The public open-loop planner matches geometric marginal mastery changes to remaining test opportunities using the training-item mean discrimination per skill. The assignment solves the static public proxy. It does not see individual future emissions. Adaptive planning repeats this optimization with the current posterior. Measurements at one timestamp are scored together before any signals return. A returned assessment updates the posterior without an instructional transition. The exercise updates both. Matched-dose variants use the static plan's exact appointment positions. A suffix capacity test ensures every remaining appointment can precede a relevant assessment. A reversed priority schedule preserves the per-skill counts, exercise identities and appointment slots while respecting those windows.

The primary estimated gain sums conditional expected changes in mastery after each practice times the total hidden discrimination of subsequent tests on that skill. Conditional expectation telescopes in expectation under the pooled affine transition and passive Bayesian measurements. The direct estimate instead scores each pre-assessment posterior relative to its starting value. Both are reported in percentage points. Differences use common random streams, averaging repetitions within learner before paired t intervals. Comparisons are exploratory. The calendar, model and exercise supply limit generalization.
