# Track 1 · Choosing an example and preserving an independent check

This MOOCCubeX experiment adds a private chronological evaluator to the [course graph](../curriculum/README.md). The [protocol](protocol.md) distinguishes the first holdout from the later whole-course extension. The new task is opt-in. It leaves the 300 target IDs, archived evaluator, scores and other tracks intact.

## Run locally

Use CPython 3.13, the verified bank/T1.jsonl and the [uncompressed source files](../pathway/README.md#reproduction). Building the catalog uses jieba 0.42.1. From replay/ run

```sh
python3 -m unittest -q test_transfer
python3 -m eduplan_v3.transfer.source /local/MOOCCubeX /local/transfer
python3 -m eduplan_v3.transfer.audit /local/transfer
```

With an existing local cache skip the source command. No model or service is needed. Keep all logs, derived banks and audit trails local. Generating the sample checks the file versions, sampled ranges and submission-page receipts. The reviewed operation labels from the earlier pilot are fixed. They cover a small subset of the course catalog. Unlabelled cases have no paired transitions. A raw question, option list, answer key or student ID is never needed in the public repository.

## What the teacher can do

* An observed wrong attempt opens a lesson. Choose a topic, assessed operation and same or later chapter. The source lecture must contain a timed cue for the topic. The action selects the first catalog video for that topic deterministically. A linked comparison case may be drawn from the same or an earlier chapter. A prior mistake cannot serve as a successful demonstration. A direct explanation is available without a comparison case.
* Giving away a worked example retires its normalized stem family for assessment. An already successful example saves a new case. The requested route must retain a possible unexposed test in the catalog. No evidence of a future submission is needed to offer an action.
* Feedback is the earliest later first attempt recorded for that learner on the route. Withhold repeats, off-route observations and copies of a demonstration. Never skip past an eligible failure. A tied first response is ambiguous. No match is censored. Neither case creates a fictitious grade. Replanning moves forward in time. Failure opens repair of the new mistake. Success outside the destination permits using that new example to revisit a linked earlier error or moving on. Stop on a correct target, exhausted catalog or absent observation.
* Only the syllabus, current visible history, demonstrations and action menu go to a controller. The evaluator keeps timestamps, identifiers, results and the full trajectory. Each root starts clean with all earlier submitted cases in its graph. As a separate exercise the spanning ledger keeps disclosures across all errors. A demonstrated solution cannot later yield credit or reopen a mistake. The denominator includes those mistakes. Other coursework arrives chronologically. Wrong answers can open a lesson even while an earlier request is pending. The first independent result can satisfy several requests but counts once. A tied trajectory is reported separately for this sequential exercise.

An evaluator can invoke a controller with `env.play(state, choose)` for a root or `Course(env).play(choose)` for a ledger. The callback `choose(book, context, menu)` returns one of the offered actions. Never pass a private environment, traces, evaluator keys or future records into an agent.

## Measures and controls

The original panel retains all 300 IDs in goals.csv. The course panel addresses an assessed chapter. The same event may appear in multiple graphs. In summary.csv a root is a learner, graph and observed mistake. Unique fields merge the same source row, item fingerprint and time if any graph witnesses the event. Overlapping panels cannot be summed. Report opportunity counts alongside the number of errors, including those without legal actions.

* A check is independent evidence even when the student was wrong. The primary paired endpoint requires examples through the **first** independent destination attempt. Target attempts with direct explanations, correct attempts and lecture playback are separate. A paired count measures evidence for a specific lesson design. It cannot be used to discount valid direct explanations. A playback match requires a complete timed cue between the decision and the check, based on segment position and speed.
* In summary.csv, different requires two observed next questions. demo_different changes only the example on a fixed route. Loss compares a check with missing evidence. changed_next requires two distinct nonempty subsequent menus. matched_live compares distinct students with identical visible prefixes, actions and test items but opposite actual results. These are configurations, often overlapping. forced_target and forced_pair require one first choice to destroy reachability even after enumerating every legal continuation. Missing evidence counts as unavailable in the archive.
* policies.csv and sessions.csv compare direct, course order, destination first, largest remaining test pool, prior success, development case lookup, history lookup and fixed development priorities. The learned and conditional rankings use history for ties. Frozen acts by an immutable ranking per case and filters only unavailable actions. The spanning ledger also evaluates a development-fitted contingent tree with the frozen order as fallback.
* The linked extension merges all assessment chapters once within course and subject. linked.csv reports distinct paired checks across a learner's course. linked_policies.csv reports deployed agents. A common priority or conditional plan is fitted on development only. Unseen actions fall back to paired examples in course order. Each split's retrospective ceilings are computed separately and never loaded as deployment policies.
* To test the strongest case-specific fixed schedule, enumerate optimal paths and require each choice to precede every available alternative. Branch on violated cycles until a single acyclic ranking works for all students or impossibility is proved. Replay witnesses. If feasible, its total equals the individual maximum. Otherwise the upper bound drops by at least one. Relax a record's constraints to find a witness and score it on **all** records. When lower and upper differ, report the interval. The linked menu control allows any function of the current case and exact menu. Previous adds one earlier visible attempt. Items adds ordered case identities and demonstrations without explicit earlier grades. These controls can still infer information through the menu. Full jointly optimizes on identical revealed histories, allowing decisions to diverge only after visible evidence differs. For residual conflicts, suffix_sufficient explores how much recent history reproduces the maximum.
* Per-split roots.csv, forks.json, contrasts.json and orders.json are private audit artifacts. The linked files give graph-level certificates. Exact search targets small pilots and can grow exponentially.

## Interpretation

The logs fix actual answers. Actions change which independent evidence can be used, which example is available and which follow-up is offered. The logs cannot establish that a teacher delivered a hypothetical lesson, that the learner changed an answer because of it, or that a strategy improved learning. Direct ID agreement is reported separately. Other links require the same normalized content, labelled options, answer and assignment title, plus earlier playback of course material on a prior date. Such links do not prove enrollment in a particular edition. Direct playback evidence is sparse.

A filter allowed to compute arbitrary functions of the complete history can implement an adaptive policy by retaining just its chosen action. No finite experiment can distinguish those descriptions by behavior alone. The fixed-order comparison isolates the narrower claim that rejecting infeasible actions suffices. A retrospective gap on one sample does not establish generalization or a need for long-term memory.
