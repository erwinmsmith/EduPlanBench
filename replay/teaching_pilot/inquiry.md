# Planning from individual work and teaching a related problem

This optional Track 2 study uses the [MathDial lesson groups](reasoning_class.md). Retain the problem, shared incorrect draft, checked reference, teacher prompts and role-play responses. Begin with the first individual prompt. The teacher must now commit to a focus **before** seeing each batch of answers. Two personal contributions at distinct times are needed for any scored product. A second activity uses a worked example that the policy created in another lesson.

## Reproduce

Use the [replay environment](../construct_audit/README.md), Python 3.13 and NLTK 3.9.2. Run from the replay folder with the local raw or normalized MathDial JSONL in MATH, the original Track 2 JSONL in T2 and a private folder in OUT. No API key or new annotations are needed.

```bash
set -eu
python -m unittest -q test_inquiry
run_inquiry() {
    local folder="$1"
    shift
    for task in inquiry_study inquiry_roles inquiry_questions inquiry_transfer
    do
        python -m "teaching_pilot.$task" "$MATH" "$T2" "$folder" --export "$@"
    done
}
run_inquiry "$OUT/pilot" --limit 30
run_inquiry "$OUT/bank"
```

The final command in each loop reads the first command's export. Keep all compressed logs private. They contain dialogue, decisions and answer keys. The prefix is taken in source problem order before exclusions and occurs again in the full development bank. Do not combine the runs. CSV rows with no readable case or verified dependency have blank policy results. Eligible lessons with zero opportunities remain in the classroom scores.

## Decisions in a class

```python
from teaching_pilot.inquiry import Inquiry
from teaching_pilot.inquiry_plan import Planner

room = Inquiry(topic)
teacher = Planner(topic.lesson, models["full"])
while (view := room.observe()) is not None:
    k = teacher.choose(view)
    batch = room.commit(k)
    offer = teacher.respond(view, k, batch)
    teacher.feedback(offer, room.teach(offer))
results = room.score()
```

The calendar and lengths are public. Synchronous classroom turns, one common focus per round and one activity per present case are constructed teaching constraints. A tutor can wait. Each contribution must identify a case, turn, sentence and activity. A teacher can interpret an aligned method, audit a different calculation, reconstruct a verbal claim or locate a quantity from distinctive wording in the problem, reference, prompt and response. Location alone requires an existing focus or probing tag without telling. It cannot finish an application. The original draft can be discussed as a contrast. It cannot open a personal page.

* A **link** joins two adjacent quantities for the same case. Opening requires the current exchange. A later personal assertion must follow that workshop. A teacher can return to such an assertion until the case leaves. A new opening cannot be backdated. Score a case and dependency once.
* A **revision** records new arithmetic, a changed amount or method, or a method supplied after an earlier discussion. Equivalent reordered work and a repeated result do not qualify. A later documented change updates an opened page automatically. It need not be correct. Score each case and quantity once. Only updates before the second quotation can affect a worked link.
* Each directed exercise uses the checked input to compute the result, or the result to reconstruct a missing input. Inversion requires a single isolatable occurrence and successful substitution. Ambiguous cases get no inverse. An answer must include a verified setup and exact result. A separate exercise can propagate a recorded incorrect input. These calculations check the material produced by the software.

In T2_inquiry, links and revisions overlap and are reported separately. Covered counts cases with either, goal counts cases with any link into the final step and complete requires every dependency. Productive counts distinct quantities in at least one individually possible link or revision, ignoring contention. The count is computed after the replay. With only two relevant quantities, a free opening can leave no ordering choice over remaining introductions. More quantities alone do not guarantee a choice. Paired triples are adaptive wins, ties and losses per eligible problem.

## Policies

All policies fit on non-bank problems after excluding complete operation structures found in any eligible bank problem, including for a prefix run. Standard logistic models estimate evidence for each activity, present and future replies separately, conditional opportunities for a connected response and later changes to an opened page. The planner compares approximate calendars by expected count of distinct links and revisions, then links to the final step, then fewer visits. Each forecast considers at most one visit per quantity. Replanning allows additional visits. Equal counting is a planning convention. There is no weighted composite outcome or fitted success cutoff.

| Policy | Decision rule |
| --- | --- |
| adaptive | Replan from the current prompts and stored work. Compare requested quantities and conditions separately, including word roles and quantities with units |
| ordered | Successful workshops follow reference order, allowing skips, delays and repetition |
| revisit | Introduce quantities in order with unrestricted returns to previously introduced quantities |
| prepared | Choose the first successful quantity freely, then order new introductions with unrestricted returns |
| rolling | Plan in reference order afresh at each turn |
| current | Retain progress and the previous exchange for forecasting. Cite only the current answer |
| numbers | Use arithmetic, operand and method matches, reference position and the calendar |
| stems | Add word overlap and normalized referents to numbers |
| stem_order | Use the stems reader under the prepared scheduling rule |

The supplied controls are online heuristics. They give no upper bound on a fixed agenda. The full reader uses local text features. It is possible for normalized words to approximate some automatic evidence rules.

## Separate tasks for generalization

**T2_roles** uses all eligible unambiguous sentence pairs from one dialogue, regardless of the scheduled trajectory. A stated second quantity and an invertible direct relation are required. Two directions and two clause orders preserve the words, numbers and original statements. Count a set only if all four assignments pass. All variants share a controlled instruction reader and arithmetic engine. The learned component maps sentences to steps. These prompts test binding in a fixed grammar.

**T2_questions** uses original focus and probing turns without telling and with one independently identifiable worked step in the reply. Existing disclosure checks remove steps already given in the prompt when recognized. A reader sees the teacher question, previous response, calendar, problem and reference. It ranks all relevant quantities before the current reply is available. The hidden derivation supplies a proxy for the focus, which may differ from teacher intent. For every invertible dependency, pair all distinct eligible probes about its two ends within a problem, possibly across role plays. Both independent guesses must be correct. Reused prompts make pairs dependent. Macro scores average within-problem rates over covered problems.

**T2_transfer** processes the same classes in source order, a constructed curriculum. Every policy starts with an empty collection. Only its own completed directed exercises from earlier problems can supply a worked example. The source must have a different complete calculation structure. Match the local operation tree, input position and direction, allowing commutative swaps. Rebind all constants, then execute and verify the new calculation. For example, an input divided by a rate can be used with new terms and values. Dividing a known amount by the missing input calls for a different example.

The reader proposes a transfer for each prompt before scoring. General chooses the highest ranked target with a compatible example. Personal also requires the starting quantity to have been discussed with this case before this prompt. The most recently indexed compatible example is used. The solver knows the current reference and uses a checked value for the starting quantity. It never copies another case's answer. Only the same native probes as in T2_questions count. A hit requires the proposed target to match the observed worked quantity and successful execution. Report proposals and hits over all probes, including cold starts. No example from the current class becomes available until its lesson ends. The classroom planner does not optimize future library coverage. Source order and the automatic mapping rules can affect results.

All four studies use repeated development data. The constructed schedule changes teaching materials and future choices. Archived learner responses remain fixed. Neither alignment with a response nor a verified calculation establishes a causal learning gain. Keep these outcomes separate from the released episodes and LLM paper tables.
