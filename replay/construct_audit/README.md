# What do the three tasks measure?

These offline checks test whether the information given to a controller can change a decision and whether the outcome captures that change. They keep every available task in each comparison. They never send model requests, modify the original banks or replace an agent result with an offline control.

## Data and reproduction

Run from the repository's `replay` directory with Python 3.13, NumPy 2.2.6, SciPy 1.16.3 and scikit-learn 1.8.0. Keep assertions enabled. The small synthetic tests run without private data.

```sh
python3 -m unittest test_construct_audit
```

For a full audit, point these variables at matching releases you have permission to use. The underlying records, server ledger, response tapes and learner identifiers are excluded from Git.

| Name | Inputs |
| --- | --- |
| BANK | Minimized clinical review banks A.gz through G.gz |
| PANELS | Checked offline solver outputs with a tasks.csv for each panel |
| FLASH | Verified F-panel scope run, including its version file and episode tree |
| V3 | Original compressed V3 episode JSONL with all five T2 horizons |
| T2 | V3 MathDial task JSONL |
| MATH | Original compressed MathDial cases |
| PROD | V4 KT release with art/{T3,items,action,pooled}.json and main/episodes.jsonl.gz |
| V4 | Compressed V4 JSONL including H20 and the four secondary horizons |
| CACHE | Chronological cleaned XES learner sequences in the project's built-ins-only cache format |
| XES | Source compressed XES sequences with question annotations |
| EXCLUDE | Original T3 exclusion JSONL |
| OUT | Private output directory |

```sh
set -eu
mkdir -p "$OUT"
PAIR="$OUT/paired.csv.gz"
python3 -m construct_audit.extract "$BANK" "$FLASH" "$PAIR"
python3 -m construct_audit.discrimination "$PAIR" "$V3" "$PROD/main/episodes.jsonl.gz" "$OUT"
python3 -m construct_audit.horizons "$V3" "$V4" "$OUT"
python3 -m construct_audit.review "$BANK" "$PANELS" "$OUT"
python3 -m construct_audit.priority "$BANK" "$PAIR" "$OUT" --panels "$PANELS"
python3 -m construct_audit.opportunity "$BANK" "$PAIR" "$OUT"
python3 -m construct_audit.dialogue "$T2" "$V3" "$MATH" "$OUT"
python3 -m construct_audit.kt_control "$PROD" "$OUT"
python3 -m construct_audit.coverage "$CACHE" "$XES" "$PROD" "$OUT"
python3 -m construct_audit.windows "$CACHE" "$PROD" "$EXCLUDE" "$OUT"
python3 -m construct_audit.signals "$T2" "$MATH" "$CACHE" "$PROD" "$OUT"
python3 -m construct_audit.milestones "$CACHE" "$PROD" "$OUT"
```

Run the extraction step on the trusted server after verifying the original run. The compressed paired records remain private. The rest of the steps can run without live services.

## Interpretation

* Each main table has nine controller rows. The clinical review uses the same 425 lessons in three information conditions. The dialogue task uses 300 question groups at H12. KT uses two shared tapes per learner at H20 and one per learner elsewhere. Track-specific adaptations, budgets and score units differ. Treat the rows as controller families. No cross-track composite is defined.
* A paired difference is first minus second. Wins, ties and losses count episodes. Intervals are unadjusted 95% t intervals around the episode-weighted difference with cluster-robust standard errors and a G/(G−1) correction. Clusters are learners in T1 and T3 and questions in T2. Holm correction covers the 36 two-sided tests within a metric, view and budget. The four-decimal count is descriptive. Identical means can conceal different successful tasks. These are exploratory checks conditional on the cached requests. Sparse discordances deserve particular caution.
* T1 uses the existing teaching composer. An intervention changes which case the planner commits to. It does not change recorded marks. The priority control first reconstructs every logged Repair action using the logged Open rank. Then it substitutes catalogue order or a fixed rank based on historical risk and majority outcomes. The original conflict check is unchanged. Five comparisons per view share a Holm correction. The direct online vs fixed-plus-filter contrast also reports exact two-sided sign tests on net student changes across three views. The early veto uses only the common, untouched actor prefix, then a deterministic policy. It measures an opportunity to intervene before failure. The offline solver and the nine Flash runs are separate.
* T2 simulates type-only enumeration against the original engine. With d diagnoses and n moves, attempts are bounded by d + n(n+1)/2. The original teacher sequence is one observed path. A teacher's own report and held-out teacher-act prediction measure different things from independent student mastery.
* T3 groups valid actions by skill, keeps invalid slots in place and checks all terminal outcomes and per-skill transitions exactly. This uses the realized action counts retrospectively. The visible-minimum policy sees only the rounded table. The simulator reproduces the release's original summation order for exact replay.
* The milestone pilot admits the earliest eligible calendar per learner after the stratification prefix. It reserves logged question identities and uses other practice items. A passive assessment of A falls between two decisions, with later assessments of A and B. Future grades never select a calendar or reach the planner. The four static sequences and eight response-dependent policies use expected public mastery at the deadlines. Scoring uses the hidden assessment items under the original KT model. A simulated gain here cannot establish a causal benefit for real students.

[Evidence checks](evidence.md) describes the exploratory screens. It is not a preregistration of the logged experiments.
