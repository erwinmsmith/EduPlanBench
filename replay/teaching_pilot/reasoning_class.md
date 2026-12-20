# Planning from claims about quantities

This optional Track 2 task uses the same MathDial questions, incorrect drafts and role-play dialogues as the [tutorial study](tutorial_class.md). The tutor picks a quantity, a sentence of learner work and a way to use that sentence. A later contribution can turn the discussion into a connected exercise. The released episodes, scoring code and LLM results stay separate.

## Reproduce the offline study

Use the [replay environment](../construct_audit/README.md) with NLTK 3.9.2. Only its English stemmers are used. They require no corpus download. Run from `replay` with a local MathDial JSONL file (raw or normalized, optionally gzip compressed), the original Track 2 question bank and a private output directory.

```sh
python -m unittest -q test_reasoning_class
python -m teaching_pilot.reasoning_study "$MATH" "$T2" "$OUT/pilot" --draft --limit 30
python -m teaching_pilot.reasoning_study "$MATH" "$T2" "$OUT/preparation" --draft --export
python -m teaching_pilot.reasoning_study "$MATH" "$T2" "$OUT/dialogue" --export
```

The prefix is in source question order before exclusions. It reappears in the complete run. The CSV keeps unplayable rows with blank policy results, including questions without a verified dependency feeding the final answer. Eligible questions with no possible connection remain in the evaluation and score zero. No paid inference, additional annotations, invented student responses or external model weights are required.

## What the teacher does

For an example, suppose a learner writes a calculation of revenue and later explains what remains after a fee. A teacher can start with the revenue and ask how it enters the net amount. If the learner starts by discussing the net amount, the teacher can instead ask what input must first be reconstructed. In either case the eventual workbook requires the revenue calculation before it accepts the net amount. The order of diagnosis is distinct from the arithmetic prerequisites.

Each role play is a separate case within its original question. Replies arrive in chronological batches. The tutor has one workshop per batch, including the last exchange before a case leaves. With `--draft` the common incorrect draft also supplies one planning turn before individual replies. This changes the available evidence and time budget. Compare policies within a protocol. The optional draft, individual turns and case-specific quotations are tracked separately.

```python
from teaching_pilot.reasoning_class import Clinic, Workshop

room = Clinic(topic, draft=True)
view = room.receive()
# Discuss step 0 using the first sentence of case 0's draft.
accepted = room.teach(Workshop(0, ((0, (0, 0, "audit")),)))
```

Steps, cases and sentence indices start at zero. Dialogue turns start at one. In draft mode turn zero uses the problem as prompt. The observation includes current utterances, calendar, original problem and draft, already opened case quantities and completed dependencies. The teacher also has the checked solution graph. A policy may wait or use one focus with a different citation and activity for each participant. A missing or incompatible resource cannot open a page. The teacher sees which cases were accepted and may retry. An accepted case can retain its first page for that quantity throughout the session.

| Activity | Required resource | Follow-up material |
| --- | --- | --- |
| Interpret | A distinctive quantity cue shared by the learner sentence, its prompt, the problem and one reference line | Compare the descriptions, including candidate changes of scope or referent when present |
| Reconstruct | A verbal amount attributed to the quantity and corroborated by a cue in the prompt or sentence | Reconstruct the missing calculation and check that stated amount |
| Audit | An aligned learner calculation or a named alternative setup with a matching claim | Check the submitted method against its inputs and quantity |

Several activities can be backed by one sentence. The rule checks the availability of the requested teaching material. It does not decide which acceptable pedagogy is best. Names and short relational phrases come from this problem's reference lines. For example, “before tax” and “after tax” have a shared noun but distinct roles. Phrase differences generate comparison questions only. They do not certify a misconception. Arithmetic matching still works for statements without lexical cues.

A page on a quantity supports discussion of any directly connected input or use. The teacher must cite a subsequent learner statement on the other endpoint, issued strictly after the first workshop and before departure. Backdating two old statements, copying work across cases and repeating one connection cannot produce a new link. The second endpoint can supply the first page for a later discussion. Different cases may need opposite orders for the very same computation. These decisions change the available exercises. The archived replies remain fixed, so the task measures opportunities for teaching and provides no causal evidence of improved learning.

Each completed link has an opening, a later review and a workbook. The workbook checks an expression and its result, using live earlier answers wherever the corresponding quantity is included. For two unambiguous sentences, `role_question` asks which describes the input. `check_role` checks the position only. Free-text explanations receive no automatic mark. Where a cited incorrect input changes a later answer, `alternate` makes a separate exercise to trace that value. The replay executes the keys, rejects missing methods and checks every live dependency. These are software tests, separate from observed student work.

## Policies and generalization

The reader trains only on non-bank problems. It additionally removes every training problem with the same final computational structure as any eligible bank question, even for a prefix run. The signature expands dependencies and retains operations and references. It abstracts away values, words and operand order within a commutative operation. Shared subexpressions can remain. All sessions for a problem stay together.

One-vs-rest logistic models estimate whether each activity has supporting evidence. A separate logistic model estimates whether the quantity will appear at each remaining turn. Both use standard regularization and a fixed solver seed. The time horizon is the observed conversation length. The actor receives no future replies. The scorer and training targets use the same automatic resource tests. Stem overlap in particular can approximate some of these tests. Separation from a numerical controller alone cannot establish semantic understanding.

For each step and case the planner chooses a quotation by expected number of ready connections, then evidence probability and recency. It considers calendars with at most one visit per quantity per forecast, including gaps and skipped quantities. A future window uses a product approximation for missing all relevant turns. Forecasts prioritize expected connected case dependencies, then those entering the final step, then fewer appointments. Only the first decision is executed. All subsequent observations can trigger replanning and repeat visits. This is an approximate online policy.

| Policy | Information and restrictions |
| --- | --- |
| full | Number and method features, vocabulary, normalized words, phrases, character overlap, local number–noun bindings and relation–object changes |
| numbers | Positions, dependencies, calendar, amounts, input matches, operators and canonical calculations including commutative swaps |
| bag | Numbers plus unordered word overlap with the prompt, problem, reference, other steps and learner |
| stems | Bag features plus normalized referents and their overlap across the problem, prompt and reply |
| ordered, reverse | Keep successful workshop steps monotone in reference or reverse order across the whole class. Skips, repeats of the current focus and timing choices remain available |
| revisit | Introduce new quantities in reference order. Freely revisit any previously opened focus, including for other cases |
| rolling | Each forecast follows reference order. The order constraint resets after every observation so the actual lesson may return to earlier steps |
| prepared, preparedlex | In draft mode start with the exact same free preparation as full or stems. Apply the reference order only to new classroom topics. Keep previously opened topics available for unrestricted review |
| current | Keep public progress and only the latest exchange for quotation selection |
| recent | In draft mode retain both the original draft and the latest exchange, plus the same public progress |

The CSV and JSON report `links` once per case and dependency, `served` once per case reached, `final` for any link entering the goal and `complete` for cases covering every reference dependency. A multi-input goal may have a final link while missing another input. Pairwise counts are full-policy wins, ties and losses by question. The field `possible` counts case dependencies with at least one pair of statements in different turns. It ignores resource conflicts between workshops and can exceed what a teacher could actually schedule. `opposed` counts reference edges where two different cases require opposite directions.

`from_draft` counts links using the original submission, `early_plan` counts those started at round zero and `within_dialogue` counts those whose two citations came from subsequent exchanges. `specific` counts unambiguous role exercises. `recorded` counts links whose later quotation includes a matching derivation with no recognized disclosure in its immediate prompt. `continued` counts links starting from a quantity first opened during another review. Activity totals and citation ages count endpoint uses, so the same earlier page can contribute to several links.

Keep `T2_materials.jsonl.gz` local. It includes quotations, actions and answer keys. This is an offline development bank with repeated design iterations. Use a separate untouched sample for confirmatory claims.
