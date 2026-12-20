# Teaching across units, dialogue revisions and integrated retests

These are offline design studies on the three original replay sources. Controls use rules or optimization. They do not replace the main agents, data bank or published table definitions. The samples and semantic labels are exploratory.

## Reproduction

From replay, use the input definitions and seven-panel shell array in [the pilot guide](README.md). Reproduce the [joint measurement fits](evidence.md) before the retest experiment. These commands require the local source files, including the original multi-tag XES export. Use Python 3.13 with assertions enabled and a SciPy build supporting MILP.

```bash
set -eu
python -m unittest -q test_cycles
python -m teaching_pilot.transfer_cycle "$TRANSFER" "$OLD" "$OUT/route" "${panels[@]}"
python -m teaching_pilot.transfer_cycle "$TRANSFER" "$OLD" "$OUT/strict" --one-chapter "${panels[@]}"
python -m teaching_pilot.revision_tutor "$T2" "$MATH" "$OUT/math"
python -m teaching_pilot.retest "$CACHE" "$PROD" "$XES_RAW" "$OUT/joint/T3_fit.json" "$OUT/kt"
```

## T1. What does the next lesson use?

transfer_goals.json defines a teaching comparison, its source items and an explicit later application set. Item positions are one-based in the integrated catalog. These are authored pedagogical hypotheses. Review them independently. No learner-specific outcome selects an objective. Use the previously enrolled cohorts, including students with no usable chain.

A teacher chooses an error, an independently successful comparison from another earlier return, an objective and a sealed check. The first check must cover the same source objective. A supported, correct check makes that submitted solution available as evidence for a subsequent assessment of the selected objective in a strictly later curriculum unit. Failed checks leave the earlier error open for a new choice of objective. Failed applications can be tried on remaining applicable items. Commit each batch before any marks return. A check cannot fill two assessment roles. Success counts distinct initial errors with both stages complete. Prior grades are replayed, with no imputed treatment effect. The one-chapter sensitivity requires the first three cases to originate in the same catalog unit.

The fixed controls have access to complete historical filtering. Fixed and scarce use ordinal and opportunity priorities. Schedule sorts candidate assignments by a precomputable chance of success now and failure of later options within the same objective. Structural also splits future capacity across potential demands under the public timetable. Local prioritizes transfers within the current batch. Horizon matches using future opportunities but treats options as uncontested. Shared counts distinct currently eligible errors competing for each future slot and values it under a uniform tie. It estimates completion chances and recomputes a maximum-weight matching. These probability products are approximate planning heuristics. No such estimate changes grading. Reuse relaxes the commitment by allowing application to any objective supported by the original three pieces of work. It retains the same comparison selection rule. None of these policies proves a bound on all fixed rules.

T1_conflicts uses the full shared controller. Count a probe once when the same prior error can be checked on that probe under two goals with different or disjoint future application sets. This measures structural options before the result arrives. The hindsight bound packs actual successful chains subject to one use of each assessment slot and one completion per error. T1_students pairs the default shared controller with each row, aggregating within student. Shared_N uses [the earlier rolling memory control](evidence.md), retaining roots, latest batch, the verified check records and closures in addition to N old grades.

T1_collisions audits what old flags can actually reconstruct. At each probe under the full shared run, collect all error IDs that could be addressed by a supported choice with an available subsequent application, or by an available transfer. Include only queries with some such choice. Match on course, projected timetable, return, old lesson citation map, most recent projected batch, successful check records, completed errors and probe. Pool panels. Legacy adds the original OR over the already observed part of each earlier citation set. Roots instead supplies all returned original root grades, including ones outside the projected lesson. Roots_goal_flags additionally supplies an OR per new source objective. No future mark enters the key.

Repeated counts keys shared by at least two observations. Different counts keys with different sets of actionable errors. Disjoint requires a pair of observations with no common eligible error. Min_missed sums unavoidable mistakes by an optimal retrospective lookup that must name one eligible error per query. It ignores simultaneous reservations, so it favors the lookup. It does not bound the score of a planner that skips an opportunity, changes past choices or stores a different summary. Do not count multiple probes from the same return as independent students.

## T2. What if the student responds differently?

Use the first 20 bank problems in order. Keep the first ten cases unchanged and report the next ten separately. The graph retains earlier [branch alignment checks](evidence.md). continued_cases.json uses patch annotations on a mathematical dependency graph. Percentages are rational literals. The assumptions field identifies cases depending on a reference interpretation. The expanded labels have no independent annotator validation.

The exact graph retains observed paths. The intent setting shares reviewed states and normalizes openings. The goal setting groups alternative realizations at reviewed decision points according to tutorial_goals.json. Conditional replies are sampled from records of the same action. These are simulations across recorded sessions. A switch of session is not evidence of a response by the same individual. A shared objective may include variations in scaffolding. No new student utterance is synthesized.

Revision.ask returns a reply. The controller submits its next instructional diagnosis with diagnose before inspecting the next menu. Incorrect diagnoses unlock the same observation as correct ones. There is no live grade. Report diagnosis accuracy and final solution support separately. T2_diagnosis includes the initial-frontier oracle and two number heuristics on shorter and longer question paths. T2_replay compares stopping and question selection, including feasibility oracles. T2_coverage evaluates all recorded replies. For each group sharing a teacher-only input, the best in-sample lookup can select the diagnosis supported by the most responses. Sum these counts by problem. Compare the complete teacher prefix, goal prefix, opening plus turn and a constant action. A lookup can memorize rare histories and provides no generalization estimate.

## T3. From an integrated assessment to a new one

Use the saved ordered two-skill emission tables with unchanged solo KT dynamics. Start at the end of tied timestamps after 40 or 150 responses. Subsequent opening beliefs include all observed earlier KT updates. Form windows between successive distinct dates assessing the same unordered pair, grouping simultaneous tests. Require a strictly intermediate date with an actual single-tag exercise on either component. Keep one recommendation per such date. Both components are available if unused training-supported single-tag exercises exist. Never reuse a student's submitted item. The comparison is conditional on the observed timetable.

Use the public training-bank average for the pair as a planning objective. The actual terminal question parameters are evaluation only. Enumerate all joint diagnostic results and each contingent practice outcome exactly under the model. Report expected change from no practice in percentage points. Static fixes the sequence before the diagnostic. Once updates after diagnosis and then commits. No_diagnosis uses practice feedback only. Greedy optimizes one step. Equal solves for the sum of the component mastery probabilities. Joint solves the finite-horizon decision tree. All use identical slot counts and the same item order per skill. The observation model assumes a diagnostic supplies information without training the learner.

T3_validation instead uses actual diagnostic, practice and new test answers in a separate prediction check. It compares Brier loss with the first assessment visible or masked. A model-based policy effect cannot establish a causal benefit for people. Average windows within each learner before comparing learners. Intervals are descriptive paired t intervals. Roster is the original 300. Other is the rest of fold 4. Development is fold 3. The dominant pair is selected by support on the earlier development prefix alone. The remaining-pair sensitivity and the multiple-appointment subset overlap the main report. Cohorts and prefixes must not be pooled as independent replicates.
