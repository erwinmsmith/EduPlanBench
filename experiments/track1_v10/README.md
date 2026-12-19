# Track 1 V10 · Contrast lessons and longitudinal feedback

V10 contains two independent pilots. The first uses completed exercise records
to evaluate the order in which a tutor inspects evidence. The second is a local
SQL exercise in which real participants can receive a prompt, revise an answer
and try new examples. The two populations, tasks and outcomes must remain
separate. Neither pilot replaces the benchmark tables.

## Reproduce the archived study

Use CPython 3.13. From this directory run

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run.py --download
```

Review the original data terms before downloading. The trial archive is about
546 MiB. The runner verifies its SHA-256 digest, reads CSV members directly and
writes derived data under `runs/pilot/` by default. Use `--output DIR` for a
dedicated run directory. To rerun offline place the original archive at
`DIR/swift.tar.gz` and omit `--download`. Generated files are overwritten.
Keep learner data, answer codes, browser exports and decision traces local.
No API key is used.

### Scope and interpretation

- The [study authors' repository](https://github.com/Human-Centric-Machine-Learning/spaced-selection)
  links the [Swift trial archive](https://owncloud.mpi-sws.org/index.php/s/Pgn3Q9N592Z8MgZ).
  The [paper](https://arxiv.org/abs/2010.04430) describes random assignment to
  a selection algorithm at installation. A log entry does not randomize a new
  tutor's decision. The recorded algorithm can change after reinstallation.
- See [the original pilot specification](protocol.md) and the
  [secondary analysis specification](followup_spec.md). Restrict to set B.
  Use `learn=0` as the evaluation stream and `learn=1` as practice. Group by
  learner, logged test identifier and the first two components of a question ID.
  The reply field is opaque. Identical item/code pairs can have different marks.
  Never translate these codes into student-selected option text.
- Only records before February enter training. One group of training learners
  supplies empirical item means. A disjoint group fits logistic models for the
  comparison views. Held-out learners must first appear after training and have
  an installation date in the first full Monday–Sunday week of February or March
  2020. The release has no files from February 14 through 29. Keep the truncated
  February observation window separate. Include people without evaluation sets
  in cohort flow, and only score sets actually observed.
- A policy knows the item inventory of a completed section. It inspects one mark
  at a time. A missed example and a solved example permit a contrast lesson.
  Otherwise the instructor must inspect every item before assigning a one-sided
  lesson. No unobserved mark is simulated. This measures inspection effort.
  It cannot estimate how changing the order of actual practice affects learning.
- The fixed policy may optimize a separate permutation given exactly the same
  past evidence. Before seeing both outcomes, permanently skipping any unchecked
  item could invalidate a one-sided conclusion. Under the shared independent
  planning prior, the chance of needing another check after a nonempty prefix
  equals the product of pass probabilities plus the product of fail probabilities.
  Subset DP minimizes this expectation. The conditional policy enumerates the
  first question. After the first mark, the only continuing branch repeats it,
  so the most likely opposite mark comes next. The expectation uses a model.
  The reported cost replays actual marks. No universal optimality is claimed.
- History features are nested. The previous-set view includes the item prior.
  The latest-per-item cache also sees the last result and elapsed time per item.
  Counts add aggregate exposures. History adds recency by outcome, changes and
  the number of distinct prior failed reply codes. The last feature describes
  codes only. The models never use answers from the current set.
- The new-item check scores all eligible unseen questions in shared sections of
  the next assessment. The future inventory is used to score a ranking, not as
  observed evidence at the previous cutoff. The sum of error positions and
  squared error are separate diagnostics. It does not score a delivered lesson.

### Outputs

| Files | Meaning |
|---|---|
| `*_comparisons.csv`, `*_stress.csv` | Total checks and paired learner comparisons, including ties, repeated items and elapsed-week controls |
| `*_routes.csv`, `*_ambiguity.csv` | Prior recovery patterns and in-sample lower bounds on reproducing the defined feedback routing from restricted record views |
| `*_arms.csv` | Counts by first observed study arm, with switches and missing assessment participation |
| `*_prospective.csv` | Subsequent new-item diagnostics |
| `*_decisions.jsonl.gz` | Local per-section action paths and observed responses |

`checks.py` and `robustness.py` verify the cohort split, actual observed
responses, stop conditions and feedback state. `planner.py` includes small
exhaustive tests. The ambiguity calculation grants the best action per group
of identical visible fields on the same evaluation data. It is a diagnostic
of the routing definition, not a measure of teaching quality.

## Local SQL exercise

Open [studio.html](studio.html) in a browser. It works offline. The interface
is in Chinese. It records a voluntary start, assigned condition, exact prompts,
choices, feedback, retry, new-context assessment and timestamps on the device.
One browser profile and file location hold one participant. Separate profiles
are necessary for separate participants. Clearing local storage discards the
session. Treat exported JSON as private research data.

The eight truth-table rows represent the parts of an SQL filter. The first
pass uses all eight in shuffled order. The contrast phase uses the observed
correct fraction per row in earlier visits to plan actions. Its four conditions
cross the last response or accumulated responses with a fixed or adaptive
order. The first pass and the transfer assessment collect all initial answers
before showing any feedback. Transfer changes the records, context and form
of the comparison. It measures near transfer. Immediate retries do not count
as independent transfer. No minimum delay is imposed. Real elapsed time is
recorded. A participant may return for another cycle.

Verify exports locally with

```sh
.venv/bin/python receipt.py /path/to/participant.json > local_summary.csv
```

Arm 0 uses the latest response and a fixed order, arm 1 uses history and a
fixed order, arm 2 uses the latest response and conditional order, and arm 3
uses history and conditional order. Do not pool repeated cycles as independent
people. The file is a research prototype with local storage and no identity
or tamper protection. Real recruitment and the collection of identifiable
records are outside the supplied workflow.

`smoke_studio.py` is an optional Playwright browser check. Install Playwright
and Chromium or use the macOS Chrome installation. It tests all four arms,
including reload and export. Its scripted choices are never study observations.
