# Track 1 · MOOCCubeX SQL coursework repair

This opt-in check returns to the MOOCCubeX course, questions and student split used by the V7 teaching pilot. It uses the existing Track 1 engine, with an additional teaching-material check before accepting a project stage. It leaves the V3 bank, published runs, provider configuration and other tracks untouched. The global T1 bank and the V7 course have different task units and must be reported separately.

## Reproduce from the replay directory

Use Python 3.13 and the standard library. The input is the existing local V7 archive containing `catalog.json` and `sql_cases.json`, or its extracted directory. Keep these learner records local. The optional `--bank` reads the existing V3 T1 bank and its manifest for a separate baseline audit. Omit this flag if only the V7 archive is available.

```sh
python3 -m unittest -q test_coursework test_replay
python3 -m eduplan_v3.coursework.plan --v7 /path/to/v7.zip --output pilot-coursework --bank bank
```

The program uses no model API and never evaluates SQL supplied by a controller or a student. [MOOCCubeX](https://github.com/THU-KEG/MOOCCubeX) provides the original courses and [behavior records](https://github.com/THU-KEG/MOOCCubeX/blob/main/docs/user-en.md). This repository contains teaching code and author-written analogous exercises. It does not redistribute the student sample.

## What changes

* The existing SQL project produces the roster, grade report and missing-score list. The eight stages use the actual table references in the V7 queries as dependencies. One stage can use any compatible set of demonstration tables. Tests check the project output and whether a lesson can show the difference between two fixed programs. The agent supplies example IDs. The evaluator executes the programs. A missing contrast returns a topic for revision before the ordinary T1 step can advance.
* The 37 course issues have executable **analogues** in SQLite. The contrasts, small input tables and examples are teaching material. They are not reconstructions of a learner's selected answer. Dialect-specific questions are practiced via related operations where exact Access semantics cannot be reproduced. The seven original option-based branch programs remain separate in V7. Passing a check demonstrates that two programs return different results on the example, with no inference that the student made that particular error.
* The retrospective teacher's brief is to prepare a demonstration for each documented error. A single input can serve multiple compatible prompts. Consequently an old error matters by definition for this brief. Do not use coverage of this checklist to infer a learning effect or a need for a long context window.
* The final timestamp for a skill with multiple timestamps stays hidden as in V7. For every reserved question the independent readiness check sees only strictly earlier visible items. It asks whether the proposed input tables would distinguish the held-out contrast. It cannot score a new instructional effect. Equal-time observations are never ordered by the grade.
* The streaming check processes real visible batches in order. At each batch, reuse previously prepared tables when possible. Count issued inputs, repeats and distinct designs separately. The fixed library can skip anything unnecessary. No grade change, forgetting rate, artificial event deadline, success bonus or policy-specific reward is added.

## Tables and controls

* `audit.csv` separates original option-based coverage from the new analogue coverage. `materials.csv` lists prompts, examples, queries, observed outputs and feedback. The original course video references point to general review topics. Example tables use T(x), T(a,b) or T(a,b,c) as specified in the source. The join exercise also creates E(sid,subject).
* `plans.csv` counts valid first drafts, unsupported obligations, teacher revisions and examples before and after repair. All methods can repair an incomplete plan. `ready_incorrect` and `ready_correct` are reported together to expose indiscriminate recommendations. Coarse stage availability and actual SQL distinctions are separate.
* `all` uses every distinct table. `fixed` precomputes a smallest universal set per stage. `fixed_skip` removes examples from that set after consulting the documented needs. `current` uses the latest observed assignment, including ties. `latest_skill` retains only the most recent group per skill. `summary` retains the deduplicated sets of usable demonstration IDs for past errors. `history` computes the smallest set for the complete error log. `history_skip` prunes the fixed template using the latest per-skill observations. The summary is a sufficient statistic for this specific objective. The skill mapping is author-supplied to all policies, so this diagnostic isolates planning from language understanding.
* `stream.csv` compares fresh preparation, reuse from an inventory and selection from the fixed library with reuse. `legacy.csv` audits the unchanged V3 T1 tasks at the configured main budget. It uses a fixed depth-first prerequisite order computed from the public catalog, skipping covered and unavailable actions. It may revisit a revoked prerequisite.
* This is a design audit with rule controllers. It does not rerun the nine model-driven systems, replace a paper table or imply that a student experienced the new exercises.
