# EduPlanBench replay experiments

The [nine paper baselines](teaching_pilot/named_agents.md) run on the three frozen education tracks and generate the attributed KDD tables.

The [teaching pilots](teaching_pilot/README.md) test cross-assignment evidence, mathematical feedback and knowledge tracing with cumulative assessments on the existing data sources.

The [cross-track design audit](construct_audit/README.md) checks paired scores, teaching shortcuts and the value of student feedback. It keeps the clinical review, native dialogue and hidden-state KT protocols separate.

The [Track 1 sequential comparison pilot](eduplan_v3/rounds/README.md) tests whole-chapter teaching with conditional skipping, deferral, greedy feedback, independent pairs and fitted planning on four held-out MOOCCubeX groups.

The [Track 1 chapter and rolling review pilot](eduplan_v3/unitreview/README.md) recovers repeated MOOCCubeX assignment placements and tests long-term memory, one-pass deletion, adaptive review and lecture-specific follow-up in two data structures courses.

The [Track 1 active review pilot](eduplan_v3/conference/README.md) tests whether earlier work changes the first teaching decision and whether new evidence changes subsequent choices. It includes exact one-pass deletion controls and a separate audit of logged MOOCCubeX playback.

The [longitudinal Track 1 pilot](eduplan_v3/longitudinal/README.md) constructs matched reviews from actual MOOCCubeX assignments. It tests which past results a teacher must retain, whether a fixed lesson catalog suffices and whether changing the order of evidence requests saves work.

The [Track 1 assignment-history pilot](eduplan_v3/offering/README.md) checks MOOCCubeX course enrollment, separates exact IDs from equivalent complete assignments, and tests history use and prospective replanning across independent assessment batches.

The [Track 1 teaching and assessment pilot](eduplan_v3/transfer/README.md) separates worked examples from independent follow-up evidence in MOOCCubeX. It audits irrevocable decisions, alternative real feedback, whole-course history and the strongest compatible fixed priorities. The original task bank remains unchanged.

The [course-graph Track 1 pilot](eduplan_v3/curriculum/README.md) builds alternative review paths from MOOCCubeX chapters, assignments and timed lectures. It replays real submissions, checks when prior teaching decisions must change, and tests fixed orders with full history and repeated passes. The original 300-target panel and new course destinations are reported separately.

The [full-path Track 1 pilot](eduplan_v3/pathway/README.md) joins individual MOOCCubeX exercise responses and playback, validates each prerequisite, and audits feedback order, fixed repertoires and online revisions. It leaves the original 300-task bank unchanged.

The [personalized Track 1 portfolio pilot](eduplan_v3/portfolio/README.md) checks individual history, use of same-course assessment topics and changes to still-legal teaching plans. It includes competing fixed priorities, exact replay checks and integrated lessons that can reuse material.

The [MOOCCubeX Track 1 planning pilot](eduplan_v3/bridge/README.md) adds a generator for dated playback evidence and a final lesson that must remain usable after new observations. It includes fixed schedules, memory ablations and exact checks for scheduling conflicts. The archived runner and bank stay reproducible.

For the original MOOCCubeX course and task bank, see the [Track 1 coursework repair](eduplan_v3/coursework/README.md). It checks executable review materials against V7 student work and audits the unchanged T1 bank with a fixed prerequisite plan. This diagnostic is separate from the published scores.

This directory contains a standalone experiment entry point. Run commands from `replay/`. The legacy simulator and its CLI remain available one level up. The two editions use different tasks, track numbering and scores. Never pool results across editions.

## Reproduction

The runner and tests use the Python standard library. CPython 3.9.6 was used to run and replay episodes, CPython 3.13.9 to build the tasks. Use the same runtime for exact floating-point and random sampling behavior. The reporting scripts additionally need NumPy and Matplotlib.

1. Prepare `source/` using the exact paths in [sources.sha256.json](sources.sha256.json). Download the two processed gzip files from the [pinned data revision](https://huggingface.co/datasets/erwinmsmith/EduPlanBench-data/tree/62aa26c72f8dea53713f32b90c6e10be0333e2b2/processed). Obtain [math](https://lfs.aminer.cn/misc/moocdata/data/mooccube2/prerequisites/math.json), [cs](https://lfs.aminer.cn/misc/moocdata/data/mooccube2/prerequisites/cs.json) and [psy](https://lfs.aminer.cn/misc/moocdata/data/mooccube2/prerequisites/psy.json) under `source/prerequisites/`. Review the upstream dataset terms before use. No raw records or answer keys are committed.
2. Run `python3 reconstruct.py` in a clean checkout. It verifies every source file, builds the frozen task banks and compares all three digests with [expected.sha256.json](expected.sha256.json). The XES builder groups the full sequence dataset in memory.
3. Run the offline tests before invoking a model. Run without Python's optimization flag so verification assertions remain active.

```sh
python3 -m unittest test_replay
python3 -m eduplan_v3.jobs --mode rules
```

Only explicit live mode sends requests to DeepSeek and incurs charges. It reads a key from standard input. For example, use this in Bash with a terminal. The pilot output lives in a separate directory.

```bash
read -rs -p "DeepSeek API key " api_key
printf '%s\n' "$api_key" | python3 -u -m eduplan_v3.jobs --mode live --limit 1 --out pilot
unset api_key
```

For a full run, remove `--limit 1 --out pilot` and use the same run directory as the rules. Use `--workers` for concurrency and optionally `--detach` on POSIX. Standard direct HTTPS is the default. An optional `--relay PORT` can route the TLS connection through a loopback TCP forward with the same authenticated API hostname. Never disable certificate verification. Live mode sends public task text, action choices and permitted history. Do not run it on private learner records without proper authorization.

The default [design](design.json) includes a conservative cost stop based on the [provider's Flash price schedule](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/). Review current pricing and set your own limit **before** launching. This estimate excludes unacknowledged responses and is not a provider-side spending cap. File `run/STOP` pauses new API work. Remove it and invoke the identical command to resume after the process has exited. Use only one writer per output directory. Completed episode files are written atomically. Changes to the agent, evaluator, runner, bank manifests or design require a fresh output directory. The request ledger deduplicates byte-identical bodies across episodes. Different budgets are executed separately and may have identical histories.

Once all episodes are complete, package the private ledger and check every model input, action, observation, branch and score offline.

```sh
python3 -m eduplan_v3.archive --pack
python3 -m eduplan_v3.archive
python3 results.py
python3 extra.py
python3 draw.py
python3 fragments.py
```

For an existing compact archive start at the second command. Keep the answer keys, prompts, raw replies and run logs private. The digest checks are integrity tests for the expected data and code. They do not authenticate the provider or recover a lost ledger.

## Experiment matrix

- The primary budgets for T1, T2 and T3 are 30, 12 and 20. The horizon grid is 10, 30, 50 and 100. All cells use the same 300 tasks per track. Seed 42 is used throughout, with task-specific offsets for random policies and rollouts. T1 at 30 is one shared cell. Each agent executes 4,200 distinct task-budget pairs. There are 37,800 model-driven and 16,800 rule episodes. The older 10k and 35k releases are separate simulator banks.
- T1 uses positive prerequisite edges from [MOOCCubeX](https://github.com/THU-KEG/MOOCCubeX), with 60 goals per scenario. The unit is a subject and goal. A completed prerequisite can be revoked by a scheduled recall event. T2 uses a single [MathDial](https://huggingface.co/datasets/eth-nlped/mathdial) question group per task with 100 cases per dialogue length band. An accepted move unlocks the corresponding student reply. The exact recorded order is a reference, and alternative valid teaching actions can be rejected.
- T3 uses [XES3G5M](https://github.com/ai4ed/XES3G5M) timelines. Item error rates are smoothed on separate students. Prefix mistakes select two knowledge components subject to future item availability. Future correctness stays hidden. The task measures collection of recorded evidence. Task completion does not establish instructional effectiveness.
- The evaluator sees private references. Controllers see a public action catalogue, context, feedback where enabled and the next decision window of at most four actions. The global deadline is enforced by the environment. An invalid action costs a step. JSON contract violations receive one format retry. There is no teacher fallback. The planner refresh interval, three-step search depth, breadth, memory and simulation counts are explicit choices in the design, held fixed for this comparison.
- Overall averages completed subgoal fractions across the nominal budget, carrying forward terminal progress. PR is final progress. GSR means full completion. FirstPass requires a T2 completion in the fewest possible steps. Recovery averages the within-episode fraction of nonprogress steps immediately followed by progress when there is an opportunity. See [engine.py](eduplan_v3/engine.py).
- `tables/coverage.csv` checks task alignment. `paired_95.csv` gives exploratory paired task bootstrap intervals conditional on one cached realization. `interactions.csv` reports logical calls, token usage before deduplication and expansions. A matched action budget does not equalize compute. `case_selection.json` links examples to real traces. `fragments/` contains LaTeX tables for the main and supplementary materials, requiring booktabs, tabularx, array and graphicx.

## Executable agents

[Policy](eduplan_v3/policy.py) implements Open (fixed cycle), Blind (no outcome feedback), PlanExec (four-action plans), Event (replan after interruption) and Repair (public constraints applied to the same initial ordering as Open). Random, Repeat, Fixed and Greedy use no model. Blind and PlanExec share a cadence and expose different observation fields.

The following are task-specific implementations informed by the linked reference repositories. This code runs the educational environment directly. It does not import upstream notebooks, pretrained agents or prompts.

| Policy | Reference revision | Mechanism and adaptation |
| --- | --- | --- |
| ReAct | [Yao et al.](https://github.com/ysymyth/ReAct/tree/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9) | One short intent and action, real observation, and a rolling history of six steps. |
| Reflexion | [Shinn et al.](https://github.com/noahshinn/reflexion/tree/218cf0ef1df84b05ce379dd4a8e47f17766733a0) | A failed step triggers a separate verbal correction call. Keep the latest three corrections inside the current episode. No free environment resets or cross-task memory. |
| ToT | [Yao et al.](https://github.com/princeton-nlp/tree-of-thought-llm/tree/8050e67d0e3a0fddc424d7fa5801538722a4c4cc) | Generate alternative next IDs and separately evaluate prefixes, retaining a beam of two across at most three levels. |
| LATS | [Zhou et al.](https://github.com/andyz245/LanguageAgentTreeSearch/tree/853d81614607dd27433faf17c7b0a7d660f95d22) | UCT selection, model proposals and values, 24 visits, public-model rollouts, backup, most-visited path and reflection after observed failure. No hypothetical access to private feedback. |

[Search](eduplan_v3/search.py) uses [public transitions](eduplan_v3/world.py). A forced branch needs no proposal call. An event or rejection invalidates the planned suffix. T1 checks prerequisite feasibility, T2 uses a hypothetical successful prefix with a language-model value, and T3 uses a marginal probability of filling a quota from historical rates. Shortcuts and saturation should be checked with the rule baselines and reachability report. These variants are educational adaptations and the results are specific to one model alias.
