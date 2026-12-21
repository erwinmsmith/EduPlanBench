# Choosing a teaching method across problems

An optional Track 2 experiment built on the [personal notebook](board.md). It reuses the original MathDial questions, unedited role-play histories and an existing teacher preparation ledger. The experiments below have different student groups, action spaces and denominators. Keep them separate. None changes a recorded learner reply or measures causal learning gain.

## From an individual solution to a reusable example

* A teacher first writes a graph from the problem alone. Its language decisions can identify the submitter's intended quantity when an operator is wrong or the attribution is ambiguous. The public planner keeps earlier personal calculations, retracts denied work, and identifies explicit subtotals. A numeral in a question alone cannot mark a method as worked. The private grader may still withhold an already disclosed result.
* A teacher chooses an actual quotation, a diagnosis and a related calculation from its **own** unverified proposals. The model sees masked learner histories and named quantities. Roles, rather than the numerical constants, identify the form of an exercise. Other students can join a session only through their own matching work. The classroom shares a checked setup, objective and application. Participants never copy one another's citation. At most one workshop runs per round. An issued personal objective is spent even on failure.
* Only after a problem ends, the first privately verified application of each new directed operation pattern enters that policy's example library. Each later application can use an earlier demonstration with the same operation tree, permitting commutative swaps. The teacher can also create a new exercise without an example. The private workshop checks still require the live personal source, diagnosis, operands, functional dependence on x and exact result. No new points are awarded for a pattern match.
* The guided count measures compatibility with existing material. The **separate example exercise** freezes all Flash contacts, including errors. The selector receives an alphabetic list of quantities, masked problem and old programs. Objective uses only the intended target. Pair also has the teacher's source name. Dialogue additionally sees the individual's masked history and citation. Identical pre-lesson inputs share a cached selection. The second call sees the actual calculation, provisional lesson and only the chosen program. It must supply the diagnosis, check, ordered numerical parameters and answer. All private checks must pass for the same goal and function. New constants are recorded separately. This exercise tests implementation of a lesson with the instructor's prior materials. It does not identify a change in the pupil.

### Policies for the original classroom

Ordered prioritizes the teacher's earliest available target. First method additionally prioritizes its earliest source. Reach prefers the most possible learners. Recent uses reach with only current citations. Last work gives the latest citation priority. Remaining ties use projected reach, existing material, departures, target position, recency and case order. All share the teacher's unverified plan and attribution decisions. Flash picks the focal route itself. Templates for other eligible participants are bound deterministically. Numeric masking leaves number words and context clues.

The optional bounds allow arbitrary waiting and full knowledge of future replies. Written follows the teacher's target order. Priority chooses the best fixed total priority for each class. Free can change it. When a target is selected it must precede all other currently available targets for a fixed priority to be possible. Maintaining a transitively closed acyclic relation tests exactly this property. Within-target methods remain free. The search tracks both spent public objectives and earned private outcomes.

## Mixed seminars

Partition questions by the outermost operation of the original terminal expression. This is a curriculum grouping, not a validated taxonomy of misconceptions. Preserve all alternate cases as separate learners. Synchronize the first exchanges, then the second, and so on up to the longest record. In each round the teacher demonstrates one **directed operation pattern**. Each participant works with their own checked input and problem constants. For example A divided by x and x divided by A are different lessons. No one receives two exercises at once or earns the same objective twice.

1. **Public proposals** use the teacher's own plan and student evidence. The shared method determines participating learners, using the newest compatible citation per learner and breaking ties by objective and submission order. There is no private validity mask in the model input. The order control uses a stable lexical priority over operation trees. Size chooses the most prospective recipients. Due prioritizes recipients in their final turn. Recent uses size without earlier citations. Flash chooses after seeing the problem statements, citations, named goals, histories and issued objectives. With bounds enabled, exact search includes all invalid proposals, mandatory deliveries, consumed opportunities and private deduplication. It compares arbitrary fixed priority with free choice on the same inputs. Run this search on small seminars as its state space can grow rapidly.
2. **Reference opportunities** use the private graph to ask what the records can support. We replay proposed calculations through both calculators. Only uses of an existing method and arithmetic corrections are included, since a public learner-role decision would be required to reinterpret a method. Each row in the scheduling problem represents a live personal exercise. This gives a planning-only task with known valid options. A mixed-integer program maximizes distinct learner and goal pairs, constraining workshops, personal availability and repeat attempts. The fixed version chooses the best total priority in hindsight, may wait through any round and can choose recipients. When teaching, it must use the highest active method. Its rank constraints use the number of methods as the exact bound on a rank difference. The unrestricted version can switch priorities. A replay checker verifies each schedule. Size and recent have only the current opportunity list, with or without historical submissions.
3. **Parallel sections** test a different fixed plan that can include repeated methods. For each final operation, group problems with the same number of role plays. Keep problems with at least two cases. Section i takes case i from every problem in that group. This creates identical problem lists with different dialogue histories. All cases occur once. A shared timetable chooses one common method per round across sections. A flexible script contains at most one slide per period of the longest section. Every section may skip slides and defer teaching independently while retaining slide order. The solver optimizes the script and all section decisions with hindsight. If the common timetable and separate optima coincide, they also certify the flexible optimum. The online rule has only the current valid submissions. This scenario has more teaching sessions than the pooled seminar. Do not compare raw totals across constructions.

A timetable is not a static priority list. A prewritten sequence can revisit an earlier topic even while higher ranked topics are live. If the flexible bound ties the free optimum, ordering alone does not require dynamic planning on those sections.

## Reproduce

Use the replay directory, Python 3.13 and the [audit environment](../construct_audit/README.md), including SciPy with HiGHS. Keep OUT private. MATH is the MathDial JSONL or gzip and T2 is the original bank. PREP is the preparation receipt ledger from the [notebook run](board.md) on the same prefix. Start with N=5, then use a fresh result directory for N=30. Reuse the same receipt files for exact replay. Matching responses are never charged again by the runner. Omit the calls argument for offline replay. Only pass the credential through standard input to a paid worker. Use one writer per ledger.

```bash
set -eu
umask 077
mkdir -p "$OUT"
python -m unittest -q test_routes
python -m teaching_pilot.route_seminar "$MATH" "$T2" "$OUT/opportunities.json"
python -m teaching_pilot.route_sections "$MATH" "$T2" "$OUT/sections.json"
python -m teaching_pilot.route_study "$MATH" "$T2" "$PREP" "$OUT/classes" --limit "$N" --bounds --receipts "$INSTRUCTOR"
python -m teaching_pilot.route_transfer "$MATH" "$T2" "$OUT/classes/routes.jsonl.gz" "$OUT/examples"
python -m teaching_pilot.route_class_study "$MATH" "$T2" "$PREP" "$OUT/mixed" --limit "$N" --bounds
```

For a new instructor ledger, append `--calls "$LIMIT"` to route_study and pipe the credential into it. A separate route_actor worker accepts its credential first, then one serialized public route message per line and returns each receipt. The controller can grade completed classes locally. Do not supply the worker with the hidden grading state. The following commands run the other two workers from exported public inputs, then reconstruct their outcomes from local records.

```bash
printf '%s\n' "$DEEPSEEK_API_KEY" | python -m teaching_pilot.route_examples "$OUT/examples/examples.json" "$EXAMPLES" "$OUT/example_actions.json" --calls "$EXAMPLE_LIMIT"
printf '%s\n' "$DEEPSEEK_API_KEY" | python -m teaching_pilot.route_class "$OUT/mixed/public.json" "$MIXED" "$OUT/mixed_actions.json" --calls "$MIXED_LIMIT"
python -m teaching_pilot.route_transfer "$MATH" "$T2" "$OUT/classes/routes.jsonl.gz" "$OUT/examples" --ledger "$EXAMPLES"
python -m teaching_pilot.route_class_study "$MATH" "$T2" "$PREP" "$OUT/mixed" --limit "$N" --bounds --ledger "$MIXED"
```

Input bundles contain complete simulations. Only per-decision messages go to the LLM. The public actor modules have no access to the private matching code. Outputs include raw failures and unmatched cases. A missing optional count in an example summary means zero. No original paper table is overwritten.
