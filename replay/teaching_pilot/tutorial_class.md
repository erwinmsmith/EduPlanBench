# Scheduling individual feedback and shared worked examples

This opt-in Track 2 task follows the [question selection study](active_questions.md). It treats each MathDial conversation for the same problem as a separate case. The teacher manages practice assignments while case notes arrive. A policy determines which exercises are still possible, which examples become public and how earlier work feeds later questions. The original role-play replies are fixed. They cannot identify a causal effect of the new teaching decisions on a learner.

## Run locally

Use the [replay environment](../construct_audit/README.md). Run from `replay`. Set `MATH` to the local raw or normalized MathDial JSONL, optionally compressed with gzip, and `T2` to the original question bank. This pilot requires no API calls, model fitting or new annotations.

```bash
python -m unittest -q test_tutorial_class
python -m teaching_pilot.tutorial_study "$MATH" "$T2" "$OUT/pilot" --limit 30
python -m teaching_pilot.tutorial_study "$MATH" "$T2" "$OUT/complete" --export
```

The first command with data takes the first 30 matching problem groups before any eligibility check. The second includes them again. Eligibility requires a verified dependency leading to the reference result and a readable dialogue. A source mismatch in a question or shared draft stops the run. The CSV retains excluded questions with a reason and blank scores. Keep all exports local, particularly the compressed file containing private examples, workbooks and keys.

## A teaching round

Each class starts with one shared incorrect draft. The first recorded prompt and submission arrive from each case, then the second, and so on. There is one teaching action after each batch. Each case can still participate on its last recorded turn. No action can reach a departed case. The longest conversation supplies the horizon. The synchrony, timetable and single tutor are constructed scheduling assumptions. No learning rates, score weights or separation thresholds are estimated or chosen for this task.

```python
from teaching_pilot.tutorial_class import TutorialClass
from teaching_pilot.tutorial_plan import Instructor

room = TutorialClass(topic)
teacher = Instructor(room.lesson, "history")
while (view := room.receive()) is not None:
    action = teacher.choose(view)
    teacher.feedback(action, room.teach(action))
scores = room.score()
book = room.workbook(0)
available = book.questions()
```

The actor gets the reference, draft, current exchanges, remaining turns and the public record of available methods, disclosed results and assignments for the class. Only the environment should hold the topic, the full log, internal ledgers and workbooks. Cases and calculation steps use zero-based indices. Round zero denotes the shared draft.

* `Coach(cases, step, parent, source)` issues one application to named cases. A common template can reach several people in the same round. A follow-up names a previous input, amount and teaching move. It asks the recipient to repair a calculation, justify an amount or reconstruct a method, then use it in the next calculation. Each case is checked separately. A claim can never be copied from a peer. With a worked input, a general application remains possible even when the diagnosis fails. Without a required input the assignment fails for that recipient.
* `Explain(step, case, source)` shows a checked calculation to one case. With `case=None` the same worked line goes to everyone present. The line supplies a method for that step, reveals its result and input amounts and checks pending applications of that step. A previously disclosed target can no longer be assigned as a fresh calculation. A shared explanation can cover multiple submissions but can also remove another case's opportunity to try. A diagnosis supplied at this point may connect a formerly generic assignment to a personal claim or respond to a new mistake on its input.
* `None` waits for new case notes. A later recorded derivation matching the assigned step can check a pending application before that round's teaching action. The parser excludes a recognized disclosure in the immediately preceding teacher prompt. This check can miss paraphrases and does not establish independent learning. Merely stating a number cannot check an exercise.

To reconstruct a parent and apply it, the other inputs and the parent's own computed inputs must have established methods. A previously returned application can itself serve as the next input. A pending application cannot be used as a returned result. The workbook merges shared inputs. Its next question remains closed until the learner submits each live prerequisite with an accepted arithmetic expression and result. Other worked inputs can be printed as constants. Where an actual earlier wrong value changes the immediate downstream result, `revisit(step)` permits a separate comparison after completion, holding other inputs fixed. The study checks the executable keys and dependency order. These software checks are separate from recorded replies.

## Policies

The planner holds visible evidence fixed for one planning pass, enumerates eligible templates, preparatory examples and feedback, and uses dynamic programming over the remaining calendar. It maximizes the tuple of personal final applications, all final applications, personal applications and all applications, in that order. A planned explanation can wait if the same tuple remains achievable after one fewer appointment. The next observation triggers a new pass. The planner assumes no new replies during its forecast, groups all eligible recipients for a common template and restricts demonstrations to pending or needed steps. It is a reference policy with no claim of global optimality.

| Prefix | What can change |
|---|---|
| history | Choose the calculation, recipients, timing, and public or individual feedback after every batch |
| sequence | Always prioritize the earliest currently assignable reference step when setting practice. Reoptimize timing, recipients and explanations every round |
| script | Plan dates, activity types, steps and application dependencies once after the first batch. Filter unavailable actions. Reassign a slot to the compatible audience and diagnosis with the most personal applications, then the greatest coverage. Preserve the original audience on ties |
| ordered | Use a fixed reference priority with history filtering and last-chance feedback |
| goal | Give the final step priority and avoid missing the last chance for feedback |
| deadline | Prefer the least remaining time after accounting for assignment and feedback |
| immediate | Prioritize applications checked this round |
| private | Replan with individual assignments and explanations only |
| current | Replan from the common draft, the latest exchange per case and the same public progress record |
| numbers | Replan from numeric claims and inferred arithmetic with access to the recognized span locations. A language-aware segmenter supplies locations without giving step identities or move labels |

The full instructor and evaluator share an arithmetic and language parser. The numeric control receives segmentation assistance. The most recent reply can repeat an earlier claim. None of these comparisons alone establishes that a particular model reasons semantically or uses an irreducibly long memory.

## Reading the exports

`T2_tutorials.csv` has one row per problem and `T2_tutorials.json` gives totals. The optional `T2_tutorials.jsonl.gz` has actions, receipts and workbooks for every playable problem and policy. Group comparisons by original question. Several cases may share a question and initial draft.

| Field | Unit |
|---|---|
| final | Cases with a checked application on the final step |
| personal_final | Subset connected to a post-draft claim directly or through a returned application |
| revised_final | Subset with evidence absent from the common draft, or a changed expression, amount or teaching move. A repeated claim can contribute to personal_final without meeting this stronger condition |
| served, returned, expired | Cases served, checked case-step applications, and applications left unchecked at departure |
| recorded, private, public | Mutually exclusive routes by which an application was checked |
| continued_final | Cases whose final application used a previously checked exercise |
| post_draft, prior_round, intervening | Direct post-draft links, those referring to earlier rounds, and those with at least one intervening exchange at the time of diagnosis |
| contrast | Runnable comparisons using a documented wrong input |
| on_return, revised_while_open | Diagnoses attached during feedback, and the subset using an input submitted after assignment |
| shared, group_prompts | Explanations checking several cases and templates sent to several cases |
| invalid | Recipient-level attempts missing an eligible source or input, or already unavailable |
| calculations | Replayed workbook calculations including optional comparisons |

The earlier question study counted distinct materials per problem. Here an application is counted once per recipient and target only when feedback is available before departure. Counts across the two tasks are not directly comparable. These policies are offline development tools and do not replace the nine-method LLM tables.
