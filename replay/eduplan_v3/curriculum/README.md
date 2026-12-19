# Track 1 · Replanning from coursework

An opt-in replacement graph and replay engine for MOOCCubeX. Keep [the earlier prerequisite replay](../pathway/README.md) as a comparator. The archived scores and other tracks do not use this graph. See [protocol and order of exploration](protocol.md).

## Reproduce

Run from replay/ with CPython 3.13. Source building uses jieba 0.42.1 with its original dictionary. The optional continuity audit and the full synthetic tests were run with NumPy 2.2.6 and SciPy 1.16.3. Other cached audits use the standard library. Rebuild the verified bank/T1.jsonl as described in the [replay guide](../../README.md). Use the same uncompressed [MOOCCubeX files](../pathway/README.md#reproduction) as the earlier pilot. Keep the banks and reports local under the data terms.

```sh
python3 -m unittest -q test_curriculum
python3 -m eduplan_v3.curriculum.source /local/MOOCCubeX /local/graph
python3 -m eduplan_v3.curriculum.source /local/MOOCCubeX /local/stem --stem-only
python3 -m eduplan_v3.curriculum.qualify /local/graph /local/operation
for folder in /local/graph /local/stem /local/operation
do
  python3 -m eduplan_v3.curriculum.audit "$folder"
  python3 -m eduplan_v3.curriculum.revision "$folder"
  python3 -m eduplan_v3.curriculum.inquiry "$folder"
  python3 -m eduplan_v3.curriculum.strands "$folder"
done
```

### Task construction

* Start from the verified original target IDs, disciplines and course sampling frame. Follow the first occurrence of each chapter title in the ordered course resource list. One node is a distinct assessed problem in one chapter. A video must have an official same-discipline tag and a complete timed subtitle mention with token boundaries. A problem in that chapter must reference the term in the stem or official tags. The stem-only run removes the tag-only route. Options alone do not provide a stem match.
* Retain terms from the original target vocabulary or matching a whole chapter or lecture heading component in that course with video evidence. For a topic shared by two questions, allow the earlier example to support the later one. Same-chapter comparisons work both ways. A problem touching two concepts can bridge successive topics. Take reverse reachability from the destination, then recompute reachability on actual submitted items at every reveal. A missing bridge cannot silently connect two observations. Co-assessment is a candidate review opportunity. It does not establish a necessary cognitive prerequisite.
* The **original** panel requires a question directly anchored to a T1 goal. Its terminal material must include that exact goal. Keep all 300 IDs in goals.csv. The **course** panel sets the destination to the assessed topics of a chapter in a course within the frame. It covers each observed terminal item and its eligible terms. These are different tasks with overlapping observations. The two panels cannot be pooled.
* The optional **operation** audit also requires both questions to share a specific operation from skills.json. Keys are digests of normalized stems without answers. No user, event, score, time or raw question is in this file. Unlabelled questions can be taught directly but cannot support an operation transfer. The qualification command retains the same episodes and destination items, recomputing available branches. Use this as a sensitivity check on the small annotated slice. Other course items would need their own review.
* Split geometry and source receipts are in the prior ranges.json and fresh.json. A different source version fails validation. IDs are joined in memory. Cross-edition transfers require identical normalized stem, labeled options, answer and assignment title with earlier playback of course material on a strictly prior date. Equal content does not identify enrollment. An identical item in multiple chapters of one course is excluded. Collapse matching active graphs from editions for the same row with identical visible ranks, terms, destination and dated results. Some questions can still occur in multiple course tasks. Distinguish observations, unique learner/item/day triples and source rows. Different versions of the same course can produce distinct graphs.

### Delivery and controllers

The evaluator keeps private records. In a live implementation replace content fingerprints with local opaque handles and keep the key mapping private. A controller sees a public graph, problem text, available lectures and the latest delta only. Never send private banks, future outcomes or the hidden inbox to a model. In the opt-in inspection exercise the controller initially sees only the names of available submissions and previously disclosed evidence.

```python
env = Classroom(graph)
memory = {}
for day, batch in episode["series"]:
    delta = env.reveal(day, {h: y for h, (y, _) in batch.items()})
    memory.update(delta)
    active = graph.active(memory)
    if active.keys() & delta.keys():
        plan = Review(graph, active).plan()
        metrics = env.submit(plan)
```

Every unresolved incorrect item needs a worked correction. Each correct destination item needs retrieval. A step names a real lecture, topic, submitted case and any previous example in this draft that supports the explanation. Application material must cover the destination. An error can be explained directly or by linking to a previous example. A worked correction can bridge to a subsequent problem without becoming a correct student answer. Delivery never modifies the grade ledger. A subsequent grade replaces only the outcome for that item. Simultaneous contradictory observations are withheld. A new observation invalidates the draft, while existing work is retained in the controller memory. No model of gains, deadlines or reward coefficients is fitted.

A case is **grounded** if a chain of transfers starts at a real successful response. Breadth-first traversal finds every reachable error and its shortest chain. The remaining errors in a chapter form connected groups. Each such group without any incoming example needs one new lecture start. A single introduction is sufficient there because the within-chapter links work in both directions. Propagation then covers the other groups. These counts concern review preparation. They cannot measure learning or the effect of a lesson.

### Reading the outputs

* summary.csv compares a chapter and problem-ID order, positive examples followed by errors, repeated sweeps and dynamic plans. fixed_pass and two_phase_starts count plans with the minimum number of lecture starts. fixed_ground and two_ground count states with all attainable student anchors after one or two scans. A plan can finish even if it uses additional introductions. Repeating a complete catalog enough times with arbitrary filtering can encode every finite schedule. A completion rate alone cannot establish a need for replanning.
* proof.py tests whether any single permutation for a graph works with hindsight for all its histories. For each reachable error require **one** predecessor from all valid grounded neighbours. Peel currently free cases. A blocked set certifies that any first member would violate a clause. Minimum lecture starts are checked separately, allowing a free first case in each unsupported source group. Search branches only on the choice of such a first case. Conflicts across students differ from within-learner incompatibility. conflicts.json indexes the zero-based trace rows.
* unique_memory counts new errors losing grounded support after removing only older successful evidence. unique_earlier_chapter removes old successes from other chapters. unique_older retains today and yesterday. These are matched comparisons on the same new errors with no cost for forgetting earlier obligations. The unique columns deduplicate across tasks when any applicable task supplies such a witness.
* revision.csv and the edit JSON files give a lower bound on edits to already active corrections at minimum starts. Allow every new case for free. Enumerate feasible parents of each existing error after excluding self-support. Disjoint parent sets require a change. A previous source group entirely retained with no legal remaining introduction also needs a change. Do not count such a group twice. This certificate concerns a committed explanation, which is stronger than committing only to an order. Replay by date and by recorded submission timestamp separately.
* inquiry.csv reports how many currently uninspected submissions have to be opened to find both outcomes per topic or exhaust its items. All work is used for final planning. The fixed and adaptive policies use development error frequencies and skip resolved topics. An independent one-topic retrospective dynamic program compares optimal fixed and contingent inspection orders for identical menus without prior same-topic evidence. Development performance is in-sample.
* strands.csv counts runs of adjacent, concept-linked corrections, as a separate diagnostic. A mixed integer program maximizes selected links subject to in/out degree and acyclic position constraints. It also tests the best subsequence of two copies of the same fixed case order and checks adjacent-date compatibility. These run counts are separate from lecture starts and successful anchors. Statistics are descriptive. No claim is made that fewer runs improve student outcomes.
