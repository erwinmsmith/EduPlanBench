# Track 1 · Integrated personal seminars

An offline extension to the [derivation task](../derivation/README.md). The original bank, published tables and other tracks stay unchanged. See the [study protocol](protocol.md) for the two freezes, exploratory work and decision rule.

## Student work and teaching actions

Keep the two MOOCCubeX data structures courses. The student supplies the entire history and the later submitted questions. Sample submissions independently of video use, remove all students in the earlier 22 cohorts and use those cohorts only for fitting. Require enrollment, the existing course resolution checks, an earlier anchor and current submissions from multiple returns. The extended match uses an equivalent complete exercise form. The semester is unknown. Keep the direct ID funnel in frame.csv even when it yields no student.

[The eight lessons](seminars.json) have two subject areas with private and shared cases. For example, counting copies during array growth and during recursive merging both involve stages, yet their per-stage costs accumulate differently. A shared question can be opened only once. Keep a partial syllabus only when both areas remain linked through a shared case by intact rules supported by the submitted items. A rule can require several premises. Only an observed success can supply a positive premise. Alternative rules are independent. Project by identity and chronology before using any grade. Keep repeated cases across seminars in the task count and also report de-duplicated items within a learner and course.

An agent receives the earlier returns in order, then the review request. In this retrospective conference it may choose the order of discussing submitted answers across returns. It must issue a valid question before seeing each mark. A correct case can support an application. After an error the teacher may revisit an unopened prerequisite or ask an explicit [comparison question](repairs.json), for example contrasting recursion depth with number of branches. These annotations are authored teaching hypotheses without external validation. They cannot establish eligibility, change a grade or replace an AND premise. The evaluator always delivers the correction for a failed case. One supported example means a valid pre-issued link followed by a correct recorded answer. The count measures teaching opportunities. It does not measure causal learning.

Use seminar.core.agendas and project to build tasks and derivation.session.replay to evaluate a teacher implementing receive, open, propose and observe. Keep the Task and answer key inside the evaluator. In the primary task the current discussion must use the most recently opened case, with older successes allowed as additional premises. The free_links sensitivity lets teachers resume any older thread.

## Reproduce locally

Use Python 3.11+ and a C++17 compiler supporting unsigned 128-bit integers. The evaluation requires no model API. From replay/ prepare a verified MOOCCubeX directory as in derivation/README.md. Source construction has the same dependencies as that module. Keep all caches and outputs private.

```sh
python3 -m eduplan_v3.transfer.source /local/MOOCCubeX /local/transfer
python3 -m eduplan_v3.derivation.source /local/MOOCCubeX /local/transfer /local/old --linked
python3 -m eduplan_v3.seminar.source /local/MOOCCubeX /local/transfer /local/A
python3 -m eduplan_v3.seminar.source /local/MOOCCubeX /local/transfer /local/B --replication
python3 -m unittest -q test_seminar test_derivation
python3 -m eduplan_v3.seminar.audit /local/transfer /local/old /local/A /local/first
python3 -m eduplan_v3.seminar.audit /local/transfer /local/old /local/A /local/exploratory --matched
python3 -m eduplan_v3.seminar.audit /local/transfer /local/old /local/B /local/control --replication
python3 -m eduplan_v3.seminar.audit /local/transfer /local/old /local/B /local/second --replication --matched
python3 -m eduplan_v3.seminar.ceiling /local/transfer /local/old /local/A /local/A.csv
python3 -m eduplan_v3.seminar.ceiling /local/transfer /local/old /local/B /local/B.csv --replication
```

All deployable policies share the old course marginals, with --matched restricting donors to those with the current question set. Conditional on the menu, planning treats the marks as independent. Each test episode reveals only the actual student's answers. The solver enumerates reachable states and evaluates conditional policies with integer arithmetic. It searches priorities by exact lower bounds on loss under projected orders. One FIFO deferral pass may use all previous outcomes. Arbitrarily many passes with an adaptive skip rule can implement any reorder. Python independently verifies every returned policy tree including zero-probability branches. The small tests compare values with full permutation enumeration.

## How to read the pilot

* On A the earlier complete agendas covered 58 learners and 106 tasks. Expansion covered 121 and 428. The original estimator gave 2,198 supported examples versus 2,188 for optimal FIFO, with one negative panel. The subsequent matched fit on A is exploratory.
* On B coverage grew from 41 learners and 71 tasks to 98 and 310. The matched estimator gave 1,580 versus 1,567 for FIFO and 1,536 for the best-tied immediate policy. The four FIFO differences were −2, +5, +10 and 0. At learner level there were 14 wins, 76 ties and 8 losses. The unchanged estimator gave +1, +5, +5 and +1. The primary replication missed the four-positive-panels rule. No stable advantage over FIFO is established.
* coverage.csv reports strict gaps in fitted expectations. paired.csv reports realized student totals. The recent_order control chooses the order from just the latest return but may cite all earlier results in its prompts. memory.csv counts pairs with identical public requests, history length and most recent return, and different earlier evidence. Disjoint means no shared optimal opening under the fitted model. Joint additionally requires a strict gap to both strong alternatives for at least one history. Students can participate in many pairs.
* Post hoc checks on B gave 1,466 for recent_order, 1,491 versus 1,488 with comparisons removed, and 1,964 versus 1,962 under unrestricted linking. Compare policies within each rule. The free variant also tied the best immediate policy. The extra ordering benefit depends on the dialogue convention.
* The separate ceiling command groups actual papers by public request and relevant prior marks. Both optimizers know the entire empirical distribution for that group in hindsight. On B four of 80 groups had a strict gap to FIFO, three also to the best immediate policy. Only 33 groups contained more than one outcome pattern. These are structural examples within that information set. Never use the ceiling papers in deployment or report their scores as generalization.
