# EduPlanBench joint study

For the nine cited methods use the [named-agent runner](named_agents.md). This guide also documents the earlier controller experiment and its separate outputs.

Use the track numbers of the paper. T1 evaluates transfer across MOOCCubeX chapters, T2 evaluates supported MathDial handouts, and T3 evaluates closed-loop XES3G5M practice. The original simulator directories used the opposite order for the first two datasets.

## Prepare a private bank

Run from the replay directory. The [input guide](README.md) identifies source exports and panels. Use a private folder for the bank, traces and model ledger. The paper evaluation uses the complete A through G panels, the 300-question MathDial roster and the original 300-learner practice roster. The practice file may also include a development split. The loader selects only the roster.

```bash
set -eu
umask 077
mkdir -p "$BANK"
cp "$MATH" "$BANK/source.jsonl.gz"
cp "$T2" "$BANK/T2.jsonl"
panels=("A=$A" "B=$B" "C=$C" "D=$D" "E=$E" "F=$F" "G=$G")
python -m teaching_pilot.paper_sources "$BANK" --review "$TRANSFER" "$OLD" "${panels[@]}" --kt "$CACHE" "$PROD" "$XES_RAW" "$JOINT_FIT"
```

Use the joint measurement fit with the both condition from the [KT study](evidence.md). Course objectives and later application sets are specified in transfer_goals.json. The full course denominator solves a disjoint-route packing problem over the recorded marks. Model requests contain the public view. The separate evaluator reads private grades.

## Reproduce decisions offline

The tested local setup uses Python 3.13.9, NumPy 2.2.6, SciPy 1.16.3 and Matplotlib 3.10.8. The construction stage needs the rest of the [audit environment](../construct_audit/README.md). Keep Python assertions enabled. A missing model response aborts a replay. For a full replay, point BANK at bank and LEDGER at receipts.jsonl in the private experiment archive. Use an empty OUT directory. The four runs announce deadlines before planning. Each practice learner has two shared random response streams.

```bash
set -eu
umask 077
python -m unittest -q test_paper_run test_casebook_room test_lesson_returns
python -m teaching_pilot.paper_run "$BANK" "$OUT/flash" "$LEDGER" --quarters 1 2 3 4
python -m teaching_pilot.paper_run "$BANK" "$OUT/rules" "$OUT/unused" --rules --quarters 1 2 3 4
python -m teaching_pilot.paper_tables "$OUT/flash" "$OUT/tables" --rules "$OUT/rules"
python -m teaching_pilot.paper_paths "$OUT/flash" "$OUT/rules" "$OUT/tables"
python -m teaching_pilot.paper_replicates "$BANK" "$OUT/tables" --reps 128
python -m teaching_pilot.paper_kdd "$OUT/tables" "$OUT/KDD_tables" "$OUT/latex"
```

A new live experiment requires a positive call allowance and an API key on standard input. Pass --limit 30 for the pilot. Use only one writing process per ledger and wait for its completion before continuing. Identical serialized requests reuse their first matching response. Omit the limit flag for production. The call allowance includes retries. A file named STOP next to the ledger pauses new requests.

```bash
printf '%s\n' "$DEEPSEEK_API_KEY" | python -m teaching_pilot.paper_run "$BANK" "$OUT/flash" "$LEDGER" --limit 30 --calls "$CALLS" --workers "$WORKERS" --quarters 1 2 3 4
```

## Interpret the output

Agenda, Rotate, Retry, Repair, Focus and Horizon execute algorithms using an initial Flash priority list. The first six do not make a model call at every step. Live and Recent ask the model to choose when distinct options exist. Recent restricts the evidence and its corresponding menu. Switch asks the model to arbitrate distinct local and horizon-aware proposals. The four controls on each track use no model. The controller definitions are also emitted as a table.

* T1 End pools transfers over full-calendar hindsight capacity. Any uses all courses. T2 End and Own divide supported handouts and learner-supplied conclusions by all eligible learner records. AUP averages within each calendar before pooling with the same denominator.
* T3 Gain is the signed sum of conditional expected changes in reserved-item accuracy, in percentage points. AUG averages the running gain over dates. Each learner and stream has equal weight. A learner with targets and no practice gets zero. A learner without a target stays in the roster and has no score. Pos is the share of positive stream outcomes.
* The full budget lives under full and shorter calendars under Q1, Q2 and Q3. The endpoint grid, stage counts, agenda completeness and all paired comparisons are available separately. Paired intervals cluster by learner or problem. Holm adjustment is per track and budget across all included pairs.
* The three paths files count shared and distinct completed errors or recipients, as well as disagreements between exercise sequences. More A and More B count units with strictly higher completion counts. The number of exercise differences includes consequences of earlier choices.
* The high-replication exercise reference runs two feedback policies with 128 streams and evaluates fixed plans by exact response marginalization. Earlier exploratory batched simulators could advance a row twice as it moved between queue positions during one date. The corrected versions freeze the queue positions at the beginning of each assignment. The main study assigns one exercise per date through the single-trajectory classroom.
* paper_tables uses the source numbering of the main text and supplement. paper_kdd joins the case identifiers and counts, adds the model-free comparisons, and emits Tables 1 through 13.

## Rebuild the manuscript figure

Keep the two original conceptual illustrations in the manuscript as figure1.png and figure2.png. Copy the generated LaTeX fragments and figure3.png into the KDD project. The original three-panel layout uses the full-budget controller order from Table 2 and the diagnostics in Tables 9, 10 and 11. The script also accepts the original TableS2 through TableS4 filenames.

To build just Figure 3 from the aggregate files, run this in replay.

~~~bash
python -m teaching_pilot.paper_figure "$OUT/KDD_tables" "$OUT/figures"
~~~

The directory contains the 600 dpi PNG, vector PDF and SVG, and figure3_values.csv with units and marker types for all 135 plotted values. A star identifies a maximum of the bar series within its panel. The released chart uses the original axis limits. The plotting routine reports an error if a future run would clip any value.

Keep all learner-level data, private source files, responses, model credentials and correspondence tables outside public version control.
