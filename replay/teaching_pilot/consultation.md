# Choosing which student work to inspect

This Track 2 pilot uses the original MathDial bank and the [worked example](routes.md) grader. The instructor has to collect evidence before teaching. A check and a connected application make up one demonstration. A decision changes the exercises the teacher can build later. The recorded student's subsequent replies are fixed. Successful exercises measure coverage of outstanding objectives. They cannot establish learning gains.

## Classroom and feedback

Group questions with at least two recorded dialogues by the outer operation of the reference's final calculation. This is a curriculum grouping. Each parallel section has the same list of problems and one dialogue per problem. Each learner stays as long as their own record. A period corresponds to one exchange. The longest record determines the available periods.

For each problem the default generator independently shuffles all its dialogue indices. It deals them without replacement, shuffling a new cycle only when that list is exhausted. Stop after one pass through the longest list in the course. This includes every original case. Short lists repeat, so section totals count replay opportunities. Keep the private classroom manifest for exact replication. Policy comparisons use the same manifest. The teacher never receives its indices. Do not treat repeated cases as independent learners.

The optional synchronized construction takes all breakpoints of the common rank percentile across lists of varying lengths. It lets a given record rank predict the ranks for other questions. Use this as a finite family for checking shared scripts only. Totals give one vote to each distinct section. The additional class averages use percentile widths for this construction and equal section weights for shuffled cycles.

* **Review** chooses one arithmetic operation. It opens all pending calculations using that outer operation for students still available after the period. It earns no credit. A new calculation requires another review. Unopened equations cannot support a worksheet. Where a sentence contains several calculations, its masked wording can give context about other work.
* **Teach** uses an earlier reviewed calculation for a live learner. For example, verify a product x and subtract it from a total, or verify a sum x and then divide x by a quantity. The source and directed application together specify the method. Commutative swaps are permitted. Each learner binds both lines with their own inputs. The worksheet must pass the existing diagnosis, live citation, dependency, grounding, answer and nondisclosure checks. Attempts spend the proposed objective even on failure. Each learner can receive at most one exercise in a period and earn each private objective once.
* **Wait** uses the period. There are no rewards for waiting, reviewing, remembering or changing the lesson.

The public controller uses Flash's problem-only solution graph, reviewed work and public withdrawals. It can also substitute x through a sequence of named quantities if the downstream calculation contains a single effective x. Only a uniquely identified correct calculation in the draft, teacher's work or inspected student work closes a goal in the added disclosure check. A bare matching answer cannot do this. The private grader can reject a derivation the teacher finds plausible. The direct-only variant disables the extra disclosure and path expansion together.

The scheduler sees masked statements and amounts, previous assignments, departure times, operation requests, and named proposed exercises. The public compiler needs numbers to build and check formulas. There is no claim that all numeric cues are removed. A shared method uses the most recent compatible submission per learner, with ties resolved by goal and submission index. The order rule prefers teaching, then the first sorted option. Size prefers teaching and then the largest audience. Due first considers final-period participants. Recent uses size but admits only work opened in the immediately preceding period for a citation. All keep the public record of issued tasks. Flash can instead request more evidence before teaching.

## What the reference search certifies

The separate reference experiment uses canonical exercises from the private graph and only reuse or arithmetic correction. It never scores a public policy by filtering its candidate exercises through the solution key. Do not treat a search value as an end-to-end model score.

1. Free chooses any schedule in each class with hindsight. Prepared shares a multiset of at most as many pages as the longest class has periods. A review page can inspect any operation. A teaching page specifies both symbolic calculations. Material may be repeated by preparing more copies. Sections can independently reorder, omit, delay and choose recipients. This includes any same-length fixed sequence with skips and postponement. It says nothing about an unlimited, freely reusable template library.
2. Match minimizes common pages subject to attaining every free optimum. A time-limited optimization stores a feasible solution and an objective bound. Small disjoint blocks may each prepare their own inventory to tighten an upper bound. Every common inventory is feasible in all such blocks. The solver time limit affects proof strength only.
3. Feedback fits one decision tree for the archive. Before a chosen review returns different information, the action, recipients, citation addresses, templates and objectives must agree. Only masked newly submitted work for the requested operation can distinguish paths. A request without matching work consumes a period. Earlier inspected work remains available for application. The tree can use a symbolic worksheet binder for the selected objective. Assigned worksheets must be valid in every still indistinguishable scenario. Prepared feedback applies the same information and feasibility constraints plus the common material budget. This matched comparison runs on the shuffled sections.
4. The lookup tree can be replayed with a callback that exposes only the selected review result. The tree was fitted to these sections, including their outcomes. An unseen response history raises an error. A single revealing review can identify an entire finite scenario. A gap here does not demonstrate repeated replanning, new-student generalization, or the need for a language model.

## Reproduce

Use Python 3.13 in the replay directory with the [audit environment](../construct_audit/README.md). Install OR-Tools 9.14.6206 for the optional optimizer. The tests use synthetic data. MATH is the MathDial JSONL or gzip, T2 is the original bank and PREP is the problem-only preparation ledger from the [notebook study](board.md). Keep the ledgers, schedules and results private. Use separate output paths and manifests for different prefixes.

```bash
set -eu
umask 077
mkdir -p "$OUT"
python -m unittest -q test_consult
python -m teaching_pilot.consult_study "$MATH" "$T2" "$PREP" "$OUT/online" --limit "$N" --rooms "$OUT/rooms.json" --ledger "$LEDGER"
python -m teaching_pilot.consult_study "$MATH" "$T2" "$PREP" "$OUT/reference" --limit "$N" --rooms "$OUT/rooms.json" --bounds --workers "$WORKERS"
```

Omit the ledger for rule policies only. The bounds command does not read the preparation ledger. Use the seconds option to set a per-solve time budget if necessary. The synchronized option replaces the rooms argument for a separate comparison. Without the worker flag all calls require cached receipts. An example paid worker command follows. Run the worker on the same code revision. Pass only the credential on the first line over standard input. The controller sends each public observation after that. Keep a single writer for each ledger.

```bash
printf '%s\n' "$DEEPSEEK_API_KEY" | python -m teaching_pilot.consult_study "$MATH" "$T2" "$PREP" "$OUT/online" --limit "$N" --rooms "$OUT/rooms.json" --ledger "$LEDGER" --worker ssh -T "$HOST" "cd '$REMOTE_REPLAY' && python3 -u -m teaching_pilot.consult_actor '$REMOTE_LEDGER' --calls '$MAX_CALLS'"
```

The local summary records attempts, successes, retained citations, failure reasons and per-section scores. Compressed actions contain the original addresses, instantiated worksheets and outcomes. The optimizer saves paths, inventory, lower and upper bounds and per-section scores. Preserve these alongside the classroom manifest. No released game or paper table is changed.
