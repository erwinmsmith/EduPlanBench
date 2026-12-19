# Track 1 · Personal review and transfer portfolios

An optional small-sample task builder and rule-based audit for the original MOOCCubeX goals. The base T1 bank, the nine-controller runner, its scores and the other tracks are unchanged. See [the order of experiments](protocol.md) for what was learned on each slice. This is a development audit. No live model or simulated student is required.

## Local reproduction

Start in `replay/` with the original verified `bank/T1.jsonl` from [the replay instructions](../../README.md). Use CPython 3.13. The graph compatibility check uses SciPy (tested with 1.16.3 and NumPy 2.2.6). The default source builder uses jieba 0.42.1 with its original dictionary and HMM disabled. The cached-bank integrated audit uses the standard library.

```sh
python3 -m unittest -q test_portfolio test_bridge test_coursework test_replay
python3 -m eduplan_v3.portfolio.source /local/MOOCCubeX pilot-portfolio
python3 -m eduplan_v3.portfolio.audit pilot-portfolio
python3 -m eduplan_v3.portfolio.integrated pilot-portfolio
```

Use uncompressed files from [MOOCCubeX](https://github.com/THU-KEG/MOOCCubeX) under its source terms. The builder checks hashes of entities/course.json, entities/video.json and the five relations concept-video.txt, video_id-ccid.txt, concept-problem.txt, exercise-problem.txt and the sampled byte ranges of user-video.json. Reproduce the earlier substring audit with `--literal` on the source command and a separate output directory. Keep all derived banks, traces and examples local.

## Task and observation

1. Preserve the original goal ID, subject, catalog and prerequisite edges. Each teacher first prepares the prerequisite lessons through the original T1 engine. No artificial deadline, shock, probability of forgetting or mastery threshold is used.
2. A transfer proposal names a topic, a played lecture A and a new lecture B. A and B have distinct content IDs and occur in a common recorded course. Both have the same subject-qualified topic in the concept-video relation and a timed subtitle. B must also meet both requirements for the T1 goal. Exclude topics that contain the goal or are substrings of it. The assessed catalog requires the same course to contain an exercise linked to a question tagged with this topic. The tagged sensitivity run drops this last condition. The learner need not have taken the exercise. These are references for preparing a comparison. A tag and a word in a transcript can be incidental.
3. A positive segment containing a whole topic subtitle supplies a recall cue. Any positive segment excludes that CCID from new cases. Matching by CCID can link different offerings. An episode is one source row and one goal. Include all observed days touching the corresponding catalog in Asia/Shanghai. Days without options have no success credit. A row can support many goals. Never expose a learner ID, episode number, row grouping, future observation, eventual roster or the evaluation ledger to a policy.
4. The teacher sees the public task and static materials, then each current delta of touched videos and confirmed cue positions. Storing prior exposure and cue sets suffices to reconstruct all legal actions. Drafting does not cause playback. Updating invalidates stale choices and reopens only the final lesson. Issuing removes a video from future first-use options without creating knowledge, grades or new evidence. All later playback is historical and exogenous.

## Objectives and controls

The **independent exercise** asks for distinct contexts with different first-use cases. A partial assignment earns its verified count. The graph's progress flag only checks the prerequisite path and a legal submission. It is never the experimental coverage measure. Maximum bipartite matching gives the ceiling. Static orders can read the full accumulated evidence and skip unusable pairs. `scarcity` fixes priorities by catalog degrees. `current_degree` uses the live graph. `retain` carries every surviving assignment and optimally fills open places. `repair` starts each comparison from the preceding unrestricted optimum. A binary feasibility check asks whether *any* series of cardinality optima can retain every surviving edge, allowing ties. Under issuance, `offline_issue` matches dated topics to distinct cases with hindsight. Only this diagnostic sees future options.

The **integrated lesson** allows multiple topics per new case. Cover every supported topic, then minimize total new playback. Every chosen excerpt must contain a complete goal cue and a complete topic cue. Repeated or overlapping portions of the same lecture are merged. Whole-lecture sensitivity charges the span between the first and last subtitle of a selected lecture. It cannot recover opening or closing material without subtitles. Neither audit measures time needed for teaching or comprehension.

* For exact editing, trim a useful interval to subtitle boundaries and keep the least cost per lecture and covered set. Overlapping clips can always be merged. The dynamic program chooses a still-uncovered topic and recurses over all clips containing it. It unions the choices from tied shortest solutions. The search is exponential in simultaneous topics and intended for the pilot.
* `nearest` fixes the shortest case independently for each topic and then optimally re-cuts within these assignments. `retain` keeps legal topic-to-case assignments and re-optimizes all other choices and timings. `greedy` selects by playback per additional topic and exactly refits the selected lectures. It is an adaptive baseline. A fixed inventory with unrestricted joint subset optimization can implement the exact plan.
* A switch certificate requires **identical legal anchor/case pairs for a topic** on consecutive supported dates of the same episode and disjoint sets of optimal cases. For every reported switch, independently constrain the solver to each case and verify the tie sets. This is a sufficient test for the need to reconsider that topic at minimum time. A teacher who only needs coverage may keep the old choice.

## Outputs

`all.csv` contains both independent-exercise variants. `integrated.csv` and `whole.csv` contain separate time audits. Folders contain per-goal rows including all unsupported goals, dated traces and switch or repair examples. Milliseconds are integer source times. Aggregate costs count repeated drafts. The last-day fields count each episode at most once. Every table is descriptive.

* `active` is supported learner-goal-days. `returning` requires an earlier observation, `adjacent` an immediately preceding supported observation. `switch_dates` is counted once per update. `same_dates` has at least one unchanged local option set. `no_common_case` counts repeated topic option sets with no common optimal lecture, possibly across people.
* In the integrated audits `current` uses today's cues and grants complete exposure history. `older` counts dates on which that loses at least one topic. `recall_days` is the maximum across topics of days since the latest still-useful cue, the minimum lookback needed to supply all topics if the exposure set is known. This does not require a verbatim log. `incompatible_today` counts repeated observable deltas among supported dates with no single valid complete assignment. It uses the same topic, anchor and case claims across all occurrences.
* `active_records`, `recall_records` and `switch_records` count source rows once per slice. `top_record_recall` measures repeated contributions by the most frequent such row. These are not independent statistical trials. The file slices, tasks and course offerings can share content. Do not generalize this pilot to all 300 targets or causal effects of instruction.
