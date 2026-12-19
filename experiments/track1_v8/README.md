# Track 1 V8 · Planning a review after a student revision

A tutor has a student's earlier submission and feedback. Which example should
the tutor check first on the revised work? After each check the tutor sees the
recorded outcome for just that example and can choose what to check next.

This is an offline development pilot. The original class supplied both the
feedback and the next submission. The replay can measure how efficiently a
policy uncovers evidence of a repair, a persistent error or a regression.
It cannot establish how a student would have responded to a different
intervention. These results are separate from the main benchmark tables.

## Reproduce from source

Run from this directory with CPython 3.13. The pilot uses no model API.
Review the terms of both data sources before downloading them.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run.py --download
```

The first run fetches the two pinned GitHub archives, verifies their ZIP commit
comments and builds every intermediate file locally. Subsequent runs can use
`.venv/bin/python run.py` offline. No precomputed solver certificates are required.
The runner uses a separate Python process for each stage and stops on a failed
check. The final status line starts with `Verified pilot results`.

The default working directory is `runs/pilot/`. Use `--output DIR` to select a
different dedicated directory. A rerun overwrites generated files there. For a
fully offline start, place both original commit archives there as `db.zip` and
`sql.zip`. Keep the archives, student-level traces, derived records and logs
local. The repository contains only the implementation and instructions.

## Reading the results

| File | Question |
|---|---|
| `feedback_summary.csv`, `first_summary.csv` | How often did students return or change their work? Function-level follow-ups and whole-lab resubmissions have separate denominators. |
| `checked_feedback.csv` | Does the expected output in a test-case hint agree with the reference implementation? Free-text advice is outside this check. |
| `clocked_summary.csv`, `clocked_paths.jsonl.gz` | How many examples were inspected by the time every observed type of change had appeared? What did the policy see at each step? |
| `conferences.jsonl.gz` | Which feedback needs review, and what follow-up activities can be grounded in a recorded revision? |
| `teaching_summary.csv` | How do results change with a course-wide peer bank or a separate category for recurring errors? This is a sensitivity analysis. |
| `future_summary.csv` | On a later SQL submission, what does adding the last attempt or the whole personal history contribute beyond the peer bank? |
| `paired_summary.csv`, `order_test.csv`, `certified.csv` | Can a fixed order with skips match the optimal conditional plans on these particular exercise banks? |

### Time-ordered revision replay

`clocked.py` builds the candidate set for each decision from the current work,
the all-pass reference and strictly earlier work from the opposite student fold.
The `own` condition adds the student's earlier versions of the same function.
Both `own` and `current` see the current submission. The next submission is
reserved for revealing outcomes and evaluating the path. Incomplete follow-ups
remain in `feedback_events.csv` and are excluded from the paired comparison.

`teaching.py` compares the instructor's order, an optimized fixed order that
can skip redundant checks, and a conditional plan. The last two use the same
candidate set. The reported coverage position is computed retrospectively.
A policy does not know in advance that it has found the last type of change.
The pilot retains cases where fixed planning ties or wins.

### Checking for a fixed-order shortcut

`interactive.py` computes optimal conditional decisions. `panel.py` searches
for a shared fixed order across histories while allowing feedback-dependent
skips. If integer solving is inconclusive, it retries with finite ranks.
This changes the solver representation only. The order constraints stay the same.

In `certified.csv`, `personal` uses personal attempts and a reference, while
`transfer` uses a peer bank and personal prefixes. `distinct=1` counts unique
behaviors once and `distinct=0` preserves frequencies. A zero in `shared_order`
rules out a common optimal order **for that panel and objective only**.
`verify_constraints.py` independently checks proposed orders and re-solves
conflicting subsets. Different valid witnesses can have different sizes, so
compare `shared_order` and the panel definitions across runs. The
`proof_profiles` column reports the size of the particular witness found.

`audit.py` checks source counts, replay paths, shared orders and paired
portfolios. It also compares both solver encodings with exhaustive enumeration
on a three-question example. Its regression values are used only after scoring.

## Sources

- [ProgFeed](https://github.com/umass-ml4ed/progFeed-dataset-public/tree/e020c7c013187dba7b4130991eadc539d115526a)
  by Hasnain Heickal and Andrew Lan, [study](https://proceedings.mlr.press/v339/heickal26a.html),
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  The scripts derive version fingerprints, test outcomes and feedback checks
  from labs 03, 05, 06 and 07.
- [SQLRepair](https://github.com/kpresler/SQLRepair/tree/1566aea64f695213538f210405effbf198a1b10e)
  by Kai Presler-Marshall, Sarah Heckman and Kathryn Stolee.
  The scripts parse the 2020 exercise logs and derive row-level comparisons
  for supported queries. Unsupported queries remain marked in the records.

The extraction code reads the archives without importing student programs or
executing submitted SQL against a database. Source data remains subject to
its original terms.
