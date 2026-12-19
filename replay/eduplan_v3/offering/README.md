# Track 1 · Assignment histories from MOOCCubeX

This opt-in audit rebuilds the relationship between submissions, exercises, dated enrollments and course materials. It extends the [worked-example pilot](../transfer/README.md) and leaves the original 300 targets and scores unchanged. Read [the protocol](protocol.md) for the order of exploration.

## Reproduction

From replay/ use CPython 3.13, the verified bank/T1.jsonl and the same uncompressed files and tokenizer as the [course pilot](../curriculum/README.md). Include entities/user.json from [MOOCCubeX](https://github.com/THU-KEG/MOOCCubeX). The origin metadata is described by the [course schema](https://github.com/THU-KEG/MOOCCubeX/blob/main/docs/course-en.md) and the [student schema](https://github.com/THU-KEG/MOOCCubeX/blob/main/docs/user-en.md). Use the upstream data terms. All code runs locally.

```sh
python3 -m unittest -q test_offering
python3 -m eduplan_v3.transfer.source /local/MOOCCubeX /local/transfer
python3 -m eduplan_v3.offering.source /local/MOOCCubeX /local/transfer /local/offering
python3 -m eduplan_v3.offering.audit /local/transfer /local/offering
```

With a local cache the last command requires only the transfer catalog, slots, section index and anonymized cohorts. The source pass checks file digests, byte ranges and answer-page receipts. It checks student separation before discarding identifiers. Do not publish profiles, derived caches or traces. Only local handles, relative chronology, marks and syllabus metadata are needed for replay. No model service is involved.

## Assignment recovery

* A direct link requires a unique problem to exercise relation, a listed exercise resource and exactly one eligible course placement registered by that learner no later than its first observed submission. Multiple registrations for the same course, missing enrollment dates and ambiguous assignments do not qualify. A listed assignment cannot be reassigned via a content match. Direct counts come from an independent pass over the original log.
* The extended panel additionally permits an unlisted exercise when both complete membership inventories are available and the multisets of title, location, stem, labelled options and answer match. Only one registered placement can qualify. The first accepted form occupies that slot. Later copies are counted separately. The enrollment proves a course registration. Content agreement cannot identify a specific semester or prove exposure to a particular offering.
* For each learner and course, merge overlapping or touching submission intervals into one returned batch, transitively. Multiple questions in one assignment are never separate follow-ups. Use every available assignment to define the chronology, including work outside the labelled graph. Dashboard counts distinguish learners, learner-course trajectories, assignments, nonoverlapping batches and operations. Two distinct batches need not be consecutive in the official syllabus. Missing logs remain unknown.
* The direct section diagnostic separately requires the same named chapter and subsection, a shared in-course video leaf in context_id and distinct stems. It does not establish identical cognitive operations and is never pooled with the reviewed operation panel.

## What is tested

1. **Factual review material.** For a newly failed case find earlier work on an operation and topic linked by the frozen graph. Use an actual prior success for contrast or correct two errors jointly. Every citation names the case, operation, topic and lecture. A direct introduction remains possible when no evidence is present. Only errors with earlier evidence enter the citation endpoint. All other errors and unlabelled submissions remain in the coverage tables. A prior incorrect response does not reveal the learner's precise misconception.
2. **Memory controls.** A fixed catalog scan enumerates all cases and roles and filters them against actual past submissions. The latest-batch scan discards older records. A grade-blind controller sees earlier item identities and uses development frequencies to choose a role. An additional hindsight test groups identical current observations and computes the most supportable common citation, allowing any valid answer for each row. Repeat with increasingly long suffixes until the full ceiling is attained. The all_items controls include unlabelled returned answers and slot identities. The shorter graph-only representation can overstate the necessary history. Times and student identifiers are never available to the policy.
3. **Prospective replanning.** On each assignment release the teacher chooses worked material and a chapter, topic and operation for a later check. Opening a solution retires that stem. No same-batch evidence is available as a retest. The first subsequent eligible batch supplies all its independent marks on the requested route, including failures. Multiple requests cannot multiply one result. A successful check can illustrate an earlier error. A failed check calls for correcting both. Separate fresh-error inspections from the term ledger that remembers all disclosures. The simultaneous planner searches the current errors over catalog options only. The fixed-order comparator can reject any infeasible action on every pass.
4. **Retrospective bounds.** Exhaust all choices for individual trajectories. Pool identical revealed states to compute an optimistic common-history ceiling. Apply the earlier cycle solver to find and replay an immutable priority per current case across students. Report intervals when the fixed-priority bounds do not meet. These are hindsight diagnostics. The archive cannot establish actual treatment effects or show that a hypothetical teacher altered a mark.

## Files in reports/

* provenance.csv accounts for every submitted grade in the extended pass. The separate strict pass can recover a listed form that an earlier equivalent form displaced in the extended pass.
* summary.csv gives coverage, citation controls and prospective ceilings. Read direct and extended separately. Section has no prospective arm. Columns for unavailable controls in that panel are placeholders. The all_items_depth column is the shortest sufficient lookback for hindsight citation consistency in that sample. It does not describe the distance to the cited example or indicate that grades alone explain the gap.
* policies.csv reports distinct independent observations, paired observations, hidden marks and unanswered request groups. An unanswered request is censored. The prospective score counts evidence, not correctness or learning gain.
* goals.csv retains all original target IDs, including unsupported entries. Each private split and panel trace records actual prior-work options, selected reviews, same-route checks after direct explanation and course-level priority witnesses. Counts across these files may overlap.

A history filter implementing arbitrary decisions can express a replanner. The empirical question is whether a simple fixed order with legal filtering loses opportunities. Treat any equality as a failure to establish the need for reordering.
