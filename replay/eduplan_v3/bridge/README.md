# Track 1 · From a prerequisite path to a review and transfer lesson

This opt-in builder uses the unchanged MOOCCubeX T1 bank as its source. It retains the original goal ID, upstream graph and catalog. The ordinary engine still validates each prerequisite. It removes the synthetic clock events from this run. The final action now includes a shared teaching sequence and the positions each supported learner should use for recall and for comparison. The pilot compares planning algorithms. It does not send user histories to a model or modify the published run.

## Reproduce locally

Use CPython 3.13 from `replay/`. Only the standard library is needed. Rebuild the original T1 bank as described in [the replay guide](../../README.md) if absent. Obtain the original [MOOCCubeX files](https://github.com/THU-KEG/MOOCCubeX) under their source terms. Use the uncompressed directory structure with `entities/course.json`, `entities/video.json`, `relations/video_id-ccid.txt`, `relations/concept-video.txt` and `relations/user-video.json`. The builder verifies the four metadata files, the original T1 bank and the selected byte ranges of the viewing file. Keep originals and derived banks local.

```sh
python3 -m unittest -q test_bridge test_coursework test_replay
python3 -m eduplan_v3.bridge.source /local/MOOCCubeX pilot-bridge
python3 -m eduplan_v3.bridge.audit pilot-bridge
```

The last command can also run directly on an existing local pilot bank. See [protocol.md](protocol.md) for the order of the analyses, including exploratory extensions. This is a small-sample feasibility test. It is separate from the nine-controller leaderboard.

## Generator

* `source.py` uses the subject-qualified goal and the concept-video relation. It requires the goal text in a timed subtitle. It groups resources by **one recorded course chapter**, merges duplicate video IDs by the original content ID (CCID), and merges identical goal and content sets across offerings. Matching can cross course editions. Literal matching can include incidental mentions. Titles, tags and timestamps alone cannot establish transfer quality.
* Each independent file slice excludes its boundary records. The three 64 MiB samples have disjoint byte ranges. The slots are a sampling design, not task difficulty controls. Source rows, goals, workshop instances, dates and learner assignments have different denominators.
* Any positive playback interval removes a video from the unplayed pool. Eligibility for recall requires a recorded segment containing a complete target-bearing subtitle. A partial view can therefore qualify for neither role. The broader sensitivity run counts any playback for both purposes. No estimated mastery or grading parameters are used.
* Evidence arrives in calendar-day batches in Asia/Shanghai. Each workshop is a constructed audience of learners whose logs intersect this material. The logs are authentic. These cohorts, the teacher's brief and the simulated proposals are authored for this task. No learner is assumed to have followed the proposed plan. All available days are retained. A date with no supported comparison receives no completion credit and is counted separately.
* The private JSON banks contain linked learner handles for analysis. Never expose the series, ledger, future roster or evaluator to a controller. `audit.py` remaps IDs in first appearance order. A policy can use the public graph, material catalog and past or current observation deltas only.

## Transitions and checks

`Workshop.prepare` advances a legal prerequisite. A plain click on the goal is insufficient. `Workshop.reveal` merges the new evidence and revalidates an existing draft. A broken assignment reopens the goal only. `Workshop.submit` checks the ordered presentation and a map from each eligible learner to two positions. The first position uses previously evidenced material. The second uses another video with no recorded exposure for that learner. Multiple learners can share positions. A learner is assigned a subsequence and does not automatically watch every other position. A draft can repeat resources. No score bonus is given for memory or speed.

`sequence.py` runs a separate, action-dependent test. An issued application cannot be issued again as new to that individual. Assignment never creates playback or mastery. The offline maximum is a matching between dated requests and distinct available applications. Only the retrospective diagnostics see later availability. `on_path_sensitive` compares future matching capacities for alternative actions at the history actually reached by the priority rule. `choice_sensitive` starts those comparisons without past issuance.

## Interpreting the CSVs

* `summary` and `goals` report support, renewals, conflicts and invalidations. `active` counts dated drafts with at least one eligible learner. `assignments` counts learner-draft opportunities. `single_impossible` means even an optimally chosen single permutation cannot serve every assigned pair on that date. `no_common_permutation` is a separate across-date test. The solver enumerates feasible state transitions. It is for the small pilot, not a claim of scalable exact optimization.
* `policies` reports full draft validity and individual hits. Presentation counts and shortest-length hits include only valid drafts. Compare presentation totals only at equal coverage. Fixed policies receive the current assignment requirements and skip freely. `syllabus_skip` can use each item once. `frozen_first` keeps the first optimized sequence but can reassign positions. `double_first_fit` concatenates the syllabus twice, takes each person's first valid pair, and keeps the union of positions. `double_skip` instead solves a new shortest-subsequence problem with the entire class history. `hindsight_skip` even sees all dates to plan one template, then optimally deletes items. `today` and `last_visit` limit available evidence. `persistent` stores two sets per learner and optimizes the shared sequence. `full_log` recomputes those sets from scratch.
* Two passes can **always** serve every eligible person when position selection can read the full evidence. No empirical claim that all fixed scripts fail is warranted. Presentation counts, simultaneous position selection and changing assignments must be evaluated separately. A compact state is sufficient. Full chronological recall is not required.
* `conflicts` gives direct opposing orders. `partners` is a separate paired teaching exercise. It reports disjoint choices for the same learner with the same history summary under different available partners. It does not imply those people met. `no_static_pair_lookup` allows every distinct information state a fixed pair and then gives an oracle the freedom to order the whole class. A zero is evidence against requiring joint pair changes for minimum length on that sample.
* `lags` documents elapsed days for returning observations. `sequence` measures issuance. The `_broad` files use the less specific exposure criterion. No row estimates a causal effect or an independent student gain.
