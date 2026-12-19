# Track 1 · Longitudinal review on MOOCCubeX

An opt-in data construction and replay experiment for Track 1. Retain the original bank and its scores separately. The [protocol](protocol.md) records the order of exploration. The [assignment source](../offering/README.md) describes the data, enrollment checks and equivalence rule. Keep the derived files private.

## Run

Use CPython 3.13 from replay/ with the verified bank, original MOOCCubeX files and prerequisites listed in the assignment source. The source pass checks overlap of both byte ranges and student IDs across all cohorts, validates receipts and drops identifiers. The final command only needs the transfer catalog, slots and eight compressed cohorts. No online model is required.

```sh
python3 -m unittest -q test_longitudinal
python3 -m eduplan_v3.transfer.source /local/MOOCCubeX /local/transfer
python3 -m eduplan_v3.longitudinal.source /local/MOOCCubeX /local/transfer /local/returns
python3 -m eduplan_v3.longitudinal.audit /local/transfer /local/returns /local/reports
```

The first six samples form the exploratory pool. Evaluate release and repeat independently. Fit neither sample to the other. Direct IDs and the panel including complete equivalent assignments overlap. Equivalent assignments require a unique registered placement and do not identify a semester. Do not sum these panels. Only operation-labelled links with timed course material can generate a review. Never treat absent marks as failures.

## Teacher and lesson

A stream belongs to one learner in one course. Merge touching or overlapping assessment intervals. At every return, ask for a review of every earlier distinct case linked to a new case by the existing operation, topic and course progression constraints. The initial observation carries no alert about which prior work will matter. The syllabus contains no student history. The agent receives one new batch at a time, including marks outside the labelled graph, plus the requests due now. Its own notes persist until the end of that course.

A lesson must identify a shared operation and topic. Ask the learner to explain a correct example and attach an actual aligned video to every guided correction. If one case succeeded, discuss that example before the error. If both results agree, allow either order. These are instructional requirements designed for this probe. A correct answer supplies an example, without certifying mastery. Success means a valid lesson outline. This test cannot estimate learning gains.

Use core.play(course_key, book, stream, teacher) with a fresh teacher per course stream. The teacher implements respond(batch, goals) and returns a mapping from Goal to Lesson. The generator yields a private test record and a Boolean for each due review. Only the evaluator sees this output. Use core.evaluate_pair to score a marked edge independently using an agent factory. Do not expose cohort, learner handle, absolute time, match status, future assignments, filenames, matched-group membership or evaluation results to the agent.

* Ledger keeps individual grades for all cases with possible future links. RecentOperation retains only the most recent batch for each operation and backs off to its majority if the requested case is absent. Ties go to zero. A fixed catalog contains both orders, all roles and every aligned clip. Its controller may delete incompatible plans using all revealed marks. Both catalog and ledger are executed and checked on every pair. Arbitrary filtering has enough information to implement a conditional policy.
* A separate previous-sample controller estimates the earlier result from the most frequent grade for the pair and new result. It falls back to the previous case and then the global majority. Its previous-batch variant overrides the guess when the old grade is visible. Scores count exact supportable lessons under the same material rule.
* The flexible control requests just one illustration per new case. Accept any truthful earlier example, including a different example from the one a reference teacher chose. In each indistinguishable group count the most widely usable common answer, with each case contributing once to each valid choice.

## Testing whether memory is needed

Each grade determines which activity is justified. No lesson can be valid for two different grade pairs on the same goal. Conversely, one common plan exists for every identical pair. Consequently, the exact empirical ceiling for a given observation is the largest grade-pair count among matching observations. Sum those counts for every observation at each history length. This is a hindsight bound under a specified interface. A short suffix can identify people by unrelated performance and thereby permit perfect memorization on a finite sample.

Retain the entire ordered roster of assignment slots and submitted item positions. With depth k disclose the current paper plus the k preceding batches in full. Course includes the roster back to the beginning. Interval starts at the old assignment, removing earlier roster clues. Without_new gives the complete graded past and current item identities but no current grades. Depth is the first k that permits perfect consistency. A gap of many batches need not imply a long calendar interval. The elapsed-day control uses the actual gap between the old batch closing and the new batch opening. Timing is reserved for audits.

For an exact four-way check, regard each observed trajectory as an edge between its complete graded past and its complete current work. Find two pasts with different old marks that were each followed by both of the same two current papers with opposite new marks. Require identical ordered item rosters. All four edges must exist independently. No edges are spliced or resampled. The resulting rectangles test the joint need for historical and current evidence. They can overlap and are a diagnostic separate from the natural sample. Roster-only and equal-middle templates are weaker checks. Neither establishes this property by itself.

## Active review

In a separate archive task, start from each assessed case and group its later linked cases by operation. Require ordered distinct batches and an explicit link between consecutive cases. After the starting mark, inspect any one later result at a time. A verified adjacent reversal supplies an example and a correction. With no reversal, exhaust the sequence to justify treating it as a consistent set. The order changes which evidence is obtained and how many inspections are necessary. It cannot change historical answers. This is a different observation protocol from the streaming lesson.

Search counts one inspection per returned item. The runner applies no inspection budget or penalty. Exact enumeration permits immediate stopping in every fixed permutation. Initial permits a different permutation for each starting result. Adaptive minimizes total inspections by branching over actual replies. Menu groups by course, operation and ordered cases. Roster adds interval item identities. History additionally grants the graded prefix through the start. Use the latter to check whether a menu-only difference survives extra information. Enumeration is intended for short pilot series. Held-out comparisons train by menu on the original six cohorts and fall back to chronological order on unseen branches.

## Files

* coverage.csv includes sample totals, aligned submissions, labelled marks, contributors, unique new cases, pair counts, cross-date pairs, recent-operation successes and series exclusions. Returns counts batches in indexed courses.
* memory.csv and curve.csv give bounds, stream controls and all depths. flexible.csv counts new cases once. subsets.csv checks calendar dates, a full elapsed day and currently failed cases separately.
* matched.csv distinguishes fully observed rectangles from weaker templates. Witnesses in witnesses.json are private. Display question numbers are one-based. Lesson step case handles and search query positions are zero-based.
* search.csv gives inspection counts and the number of groups requiring a different order after feedback. held_out.json reports previous-sample policies without fitting to the two new cohorts. Cases, series and matched sets share students. These are descriptive counts.
