# EduPlanBench · nine paper baselines

Run the attributed methods through [named_job.py](named_job.py). Use [paper.md](paper.md) to build the private bank and the model-free controls. The earlier controller study has separate method IDs and receipt files. The publication exporter checks method IDs before generating a table.

## Implementations and primary sources

All nine use the same three educational action spaces, private grading code and Flash endpoint. This package implements their inference procedures for EduPlanBench. Upstream web, QA and robotics environments, fine-tuned policy weights and external episode libraries are outside this experiment. The source links below identify the exact code consulted. Fast Downward also runs as a compiled external dependency.

| Table 2 | Procedure in this implementation | Source |
|---|---|---|
| Brown et al. · One-shot Planner | One demonstration and one calendar call at reset. Bind the remaining target order to feasible objectives, learners or queues at each period. The order cycles around the initial calendar. | [Brown et al.](https://arxiv.org/abs/2005.14165) |
| Wei et al. · CoT Planner | Two worked instructional examples per track. Each choice returns a short evidence-based justification and action in one call. | [Wei et al.](https://arxiv.org/abs/2201.11903) |
| Kojima et al. · Step-by-step Planner | First solve a decision zero-shot. A second call receives that solution and extracts the legal action IDs. | [Paper](https://arxiv.org/abs/2205.11916) and [main.py](https://github.com/kojima-takeshi188/zero_shot_cot/blob/5ef330fcdeec0cd26aee27943504f91f8ec1c33c/main.py) |
| Yao et al. · ReAct-style Planner | Interleave a teaching intent, a real action and the environment response. Retain failed actions and explanatory rejection feedback in the next trajectory. | [Paper](https://arxiv.org/abs/2210.03629) and [HotpotQA loop](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/hotpotqa.ipynb) |
| Liu et al. · LLM+P-style | Translate the public goal to a constrained PDDL problem, check syntax and predicates, solve in Fast Downward and map operator names to live actions. Rebuild the domain on a new observation. | [Paper](https://arxiv.org/abs/2304.11477), [planning call](https://github.com/Cranial-XIX/llm-pddl/blob/f5f897ccabfb19d5158e5a7ac4cb36517cd4c2e0/main.py) and [planner](https://github.com/aibasel/downward/tree/456245aa4df67d644256e0cd7d9bd7197881107b) |
| Zhou et al. · LATS-style | UCT selection, model proposal and value calls, branch simulation, backups, root commitment and reflection after failure. | [Paper](https://proceedings.mlr.press/v235/zhou24r.html) and [lats.py](https://github.com/andyz245/LanguageAgentTreeSearch/blob/853d81614607dd27433faf17c7b0a7d660f95d22/hotpot/lats.py) |
| Erdogan et al. · Plan-and-Act-style | Separate planner and executor contexts. The planner receives the initial and latest plan, previous actions, their outcomes and the current state. It revises the plan before subsequent choices. | [Paper](https://proceedings.mlr.press/v267/erdogan25a.html) and [replanning loop](https://github.com/SqueezeAILab/plan-and-act/blob/534ed56f0d75e3059e54907859b89c901094f293/run_plan_and_act_with_replanning.py) |
| Choi et al. · ReAcTree-style | Expand agent nodes, maintain local histories and shared working memory, propagate child success and failure under sequence, fallback and parallel control. Retrieve a successful in-episode node by token overlap, seeded by a worked example. | [Tree definitions](https://github.com/Choi-JaeWoo/ReAcTree/blob/88b737f1eb8f2b68d3b01bdb7ad46e4c00b3ff3b/src/reactree.py) and [ALFRED execution](https://github.com/Choi-JaeWoo/ReAcTree/blob/88b737f1eb8f2b68d3b01bdb7ad46e4c00b3ff3b/src/alfred/alfred_reactree.py) |
| Hu et al. · HiAgent-style | Track an active subgoal. Store a completed segment, summarize it with a separate call and expose its summary. A retrieval action can bring the original observations back by segment ID. | [Paper](https://aclanthology.org/2025.acl-long.1575/), [controller](https://github.com/HiAgent2024/HiAgent/blob/cebdd8e4eacec1a532ce2c0041db8902217b90ba/agentboard/agents/cme_final.py) and [summarizer](https://github.com/HiAgent2024/HiAgent/blob/cebdd8e4eacec1a532ce2c0041db8902217b90ba/agentboard/agents/summarize.py) |

### Task adaptations

* [Policies](named_policy.py) use the examples and triggers for the first three methods. The other six maintain their own control flow. All examples are instructional miniatures. Each episode starts without state from another evaluation unit. Flash performs all model roles with temperature 0, thinking disabled, JSON output and a 1,024-token output limit per request.
* [Episodes](named_episodes.py) execute the frozen environments. Track 1 allows compatible batches with disjoint errors and probes. Tracks 2 and 3 execute the first admissible action in a ranked list. A single available move is automatic. Invalid choices use the period. Compulsory practice assigns the first exercise after a rejected action. The invalid event remains in the trace. Model calls and classroom time have separate counts.
* [LLM+P](named_pddl.py) uses a resource domain for the public state. Course checks enable later applications. Shared quantities can support a learner's preparation. The practice projection uses skill and skill-pair coverage as symbolic subgoals with public forecasts. The model specifies predicates. Fast Downward solves with seq-opt-fdss-1 and a 30-second search cap. A failed translation or infeasible plan gets at most two corrections. Only the current batch or first teaching action executes. Optimality of a symbolic subproblem does not imply optimality on the stochastic course.
* [LATS](named_search.py) requests up to five distinct candidates together. An independent value call scores the projected branches. Rollouts follow the best scored continuation. For b root options and d remaining steps capped at four, search uses up to b+d iterations. UCT visits select descendants. Each backup propagates the path mean and the most visited root edge wins, with mean and local value as tie breakers. The [branch environment](named_world.py) samples course marks from reference rates, stops tutoring branches before unseen responses, and updates a copy of practice beliefs from predicted responses. The chosen action is then evaluated by the live environment.
* ReAcTree enumerates all parallel children over available periods, stops a sequence on failure and stops a fallback on success. It has a depth cap of four and a limit of twelve internal decisions before a leaf action. Similarity retrieval uses in-episode tokens in place of a cross-task embedding database. The working memory index can retrieve a prior step. HiAgent can recall an archived segment. Retrieval frequency is measured from actual events.
* ReAct, Plan-and-Act and HiAgent retain different histories. ReAct carries the full executed trajectory, Plan-and-Act also carries the plan versions, and HiAgent moves completed segments out of its active context. The common educational state still exposes the learner's current work.

## Reproduce

Work from the replay directory. Use a private run directory for student files, receipts and traces. Python, NumPy, SciPy and Matplotlib are required. The production runner used Python 3.14, NumPy 2.5.5, SciPy 1.18.1 and Matplotlib 3.10.8 in the plotting environment. A C++ compiler, CMake and make are needed for the planner. The local smoke suite also ran under Python 3.13.

```bash
umask 077
git clone https://github.com/aibasel/downward.git fd
git -C fd checkout 456245aa4df67d644256e0cd7d9bd7197881107b
python fd/build.py release -j3
export EDUPLAN_DOWNWARD="$PWD/fd/fast-downward.py"
python -m unittest -q test_named test_named_paths
```

Prepare the private bank as described in [the bank guide](paper.md#prepare-a-private-bank) and set BANK to its path. Any legacy files already present under replay/bank serve a different experiment. The named run uses reviews.jsonl.gz, T2.jsonl, source.jsonl.gz, courses.jsonl.gz and transitions.json. Build the twelve deterministic controls once from the same bank. The full job expects a rules directory under its working directory. An existing matching set can be linked there.

```bash
python -m teaching_pilot.paper_run "$BANK" rules unused --rules --quarters 1 2 3 4
```

The following command starts paid inference. The allowance caps new API attempts in this process, including retries. It is neither a currency limit nor a target. Read the key from a hidden terminal prompt. The runner first replays 72 trajectories offline, then completes 100%, 25%, 50% and 75% budgets. Identical serialized requests share a response. A change in the prompt, state or model creates a new request.

```bash
python -c 'import getpass; print(getpass.getpass("Flash key "))' | \
  python -m teaching_pilot.named_job "$BANK" main --workers 64 --calls 2600000
```

To pause, create main/STOP. Remove that marker and restart the same command with the remaining allowance to resume. Use a separate run directory for each protocol revision. Keep the bank, code and planner revision fixed for exact replay. No key is required for the following commands.

```bash
python report_named.py main --matched
python -m teaching_pilot.named_run "$BANK" main --verify --workers 6 --quarters 1 --limit 2
python -m teaching_pilot.named_run "$BANK" main --verify --workers 6
python -m teaching_pilot.named_export main rules publication
```

The first command reports events on matched units. The second verifies the initial shard. The last two are full-grid commands. The background job calls the exporter automatically. The run includes 971 course records, 300 tutoring rooms and 300 practice learners on two streams per budget. That gives 67,356 method trajectories over four budgets. The paired controls add 29,936 trajectories. See [the audit](named_audit.py) for solver bindings, UCT visit counts, role order and executed actions.

### Publication files

Use the files after publication/READY appears. KDD_tables holds Tables 1 through 13. The latex directory contains the matching fragments, Figure 3 and its 135 source values. The exported main table uses the original author, method and citation keys. Figure 3 follows the manuscript's plotting order and looks up values by method ID. Keep Figures 1 and 2 from the original source. The tables directory includes counts, paired tests, paths, coverage, execution events and request-cache usage. A cache can contain receipts from interrupted attempts. The execution file counts invocations in the accepted trajectories including cache hits. Do not publish the bank, per-learner logs, API keys or the receipt database.
