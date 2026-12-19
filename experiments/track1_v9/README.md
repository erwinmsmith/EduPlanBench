# Track 1 V9 · Teaching from a student's revision history

This development experiment asks which example a tutor should demonstrate next.
One input runs against two versions of a student's program and the same two
stages of a classmate's program. The tutor sees four recorded pass/fail marks
and chooses whether to revisit an error, explain a repair or examine a regression.

The program pairs are classroom records. The pairing and the workshop are
constructed offline. No student received these new lessons. The experiment
measures planning and evidence collection, without estimating learning gains.
It does not replace the main benchmark or alter its other tracks.

## Reproduce

Use CPython 3.13, a C++17 compiler named `c++` (Clang or GCC), and both sibling
directories from this repository. Run the following commands in `experiments/track1_v9`.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r ../track1_v8/requirements.txt
.venv/bin/python run.py --download
```

Review the source terms first. Only the pinned ProgFeed ZIP is downloaded.
No LLM API, API key or student program execution is involved. To run offline,
place that ZIP in `runs/pilot/db.zip` and omit `--download`. Use `--output DIR`
to change the dedicated working directory. A rerun replaces generated files.
Keep course data, local reports and logs outside Git.

After validation, open `runs/pilot/review.html` in a browser. The Chinese demo
uses a real incorrect hint about primality to illustrate an instructor check.
The demonstration is selected by hint content. The analysis uses every eligible
pair, including ties and cases with no delivered hint.

## Protocol

1. Reuse the V8 extraction, instructor test validation and hint audit. In labs
   03, 05, 06 and 07, take each failed function submission with code and all ten
   instructor outcomes, followed by the next recorded version of that function.
   Require code and ten outcomes on the return. Keep unchanged drafts and
   no-hint cases. Log absent and incomplete follow-ups in `missing.csv`.
2. In the end-of-course workshop, use the two existing student folds. For each
   learner and function, pair each of their revisions with every eligible
   revision of the same function from the other fold. The roles are directed.
   Pairs reuse the same people and submissions, so they are not independent
   observations. Each panel is a finite exercise collection.
3. The policy knows the allowed collection but not which exercise is active.
   Asking for an input returns the before/after marks for each side. A lesson
   finishes when one distinct behavior pattern remains and each side has shown
   an actual example of each change type present on that side. Repeated identical
   patterns count at their observed frequency. One input can serve both sides.
   The score is total instructor examples across the collection. There is no
   artificial deadline, forgetting curve, intervention multiplier or memory bonus.
4. `session.Review` provides an observation and a step interface. Only expose
   the returned observations to a policy. The harness holds the selected case.
   `advice.jsonl.gz` retains hint checks for follow-up. Free-text hints have no
   automated truth label. The archive contains recorded test results, not
   verbatim answers to newly posed tutor questions.

## Reading the controls

| Output | Interpretation |
|---|---|
| `notebook_summary.csv` | Compare a histogram of individual revisions, on-demand rereading, a last-lab cache, the last pair, and the first and last pairs. Short caches use an anonymous pool of omitted records for coverage. These policies are specific implementations. |
| `view_summary.csv` | Optimistic finite-sample comparison. Each visible record is granted the exact conditional distribution in the same evaluation bank. Raw code can uniquely index a student's record. This is a lookup control, with no claim about new students. |
| `paired_lab.csv`, `joint.csv` | Compare a conditional plan with a separate optimal fixed permutation per learner and function. The fixed plan can skip any remaining item after feedback, including informative items. Both see the same personal history. |
| `open_reports.csv` | If all grades are visible in advance, find the minimum set of worked examples directly. Reading a grading report and querying a black box are different tasks. |
| `clinic_summary.csv`, `transfer_control.csv` | Chronological replay on actual next submissions. Unobserved checks remain unconstrained. The independent failure-search control has no history-defined target. |
| `portfolio.csv`, `information.csv` | Earlier design check for a static handover worksheet. Verify whether a fixed order with pruning is already sufficient. |
| `exact.csv`, `retention_summary.csv`, `pooled_summary.csv` | Single-sided class and personal exercises. These isolate the effects of changing the exercise collection. |

A compressed histogram can replace the original sequence in the paired workshop.
A free archive can reconstruct it exactly. This tests access to past evidence.
It does not establish a need for long model contexts or ordered episodic memory.
A fixed plan can always run all ten checks. Any strict advantage concerns
efficiency and is conditional on the specified observation interface.

## Verification

`workshop.py` solves a decision tree over the remaining patterns and demonstrated
changes. `order.cpp` searches fixed permutations. A partial permutation allows
free adaptive choice after its prefix, giving a lower bound for branch and bound.
`ordering.py` replays the returned permutation with optimal conditional skips.
`verify.py` checks each trace against the source vectors, checks the claimed
strict conflicts independently with a Z3 rank recurrence and compares the
search with exhaustive permutations on a small test. `exact.py` supplies a
separate slack-based solver for the single-sided exercises.

The standalone chronological control uses a different fixed-order class. Its
prefix DP skips only checks that can no longer add evidence. Its counts must
not be read as the arbitrary-skip optimum for the paired workshop.

## Source

[ProgFeed](https://github.com/umass-ml4ed/progFeed-dataset-public/tree/e020c7c013187dba7b4130991eadc539d115526a)
by Hasnain Heickal and Andrew Lan, [classroom study](https://proceedings.mlr.press/v339/heickal26a.html),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Derived records include instructor-test outcomes, version fingerprints, hint
checks and relative timing. The paired exercises are derived from this corpus.
