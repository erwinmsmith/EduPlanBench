# Can a student review be planned with less feedback?

## Intervention and information

The teacher commits one case before any new grades are released. The verifier
asks the same question and supplies the same worked material for the same
case, evidence and prefix in every interface. All views include the chosen
case and its complete upstream evidence. Bridge and narrow retain their
original packets. Return replaces the lateral lookup with other cases in
the same returned work. A return joins overlapping assignment intervals
from this learner, transitively. Packets depend only on the submission
roster and those interval groups. The controller can inspect its packet map
before committing. No dates or hidden grades appear in the map. Information
is free once revealed. Only explanations count as worked cases.

A narrow feedback tie on F motivated this [replication](scope_protocol.md).
In the tied group, 70 of 95 orders differed. In 45 of those 70 both policies
missed at least one objective. The full-success totals were 39 and 39.
The adaptive policy preserved 33 additional individual objectives in this
group. These are secondary outcomes of policies optimized for full success.

## Held-out G

Use all 129 intervals left after subtracting A–F from the same sorted
MOOCCubeX submission file. The first and last visible student runs in each
interval are dropped. The original reference exclusion and enrollment and
equivalent-form checks remain in force. There were 1,362 sampled learners,
496 with matched coursework and 86 with eligible reviews. Direct ID matches
alone yielded zero eligible reviews. This is an independent learner panel
within the two courses, with the same uncertainty about exact offerings.

| Packet | Adaptive | FIFO | LIFO | Selector | One revision | Latest | No history | All marks at adaptive opening | Strict groups |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Bridge | 187 | 154 | 145 | 155 | 172 | 154 | 153 | 219 | 4/4 |
| Narrow | 132 | 111 | 111 | 110 | 122 | 118 | 118 | 21 | 4/4 |
| Return | 127 | 106 | 115 | 105 | 119 | 116 | 116 | 19 | 3/4 |

Each row uses the same 324 reviews. A strict group beats FIFO, LIFO and
their prospective selector individually. In G/hazel the return interface
gave 27 adaptive completions, 28 LIFO and 23 selector. Versus the selector,
the three views had 28/57/1, 19/67/0 and 19/67/0 learner wins/ties/losses.
Removing any one learner leaves gains of at least 29, 19 and 19 reviews.
The one-revision and recent-history policies tied adaptive in G/alder on
narrow and return. The deployment criterion passed. Universal dominance
and real learning gains remain unsupported.

## Offline census

A–F were used in development. All seven panels together contain 811
learners, 2,674 reviews and 23,243 case appearances per view. Treat
repeated seminars by the same learner as clustered and keep the panel ID
in every learner key. The interfaces are paired. The following are counts
of successful reviews from exact policy trees under fitted independent
reference marginals, evaluated on submitted marks. No row uses an LLM.

| Packet | Adaptive | Selector | One revision | Latest | No history | All marks at adaptive opening | Strict groups |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bridge | 1536 | 1361 | 1440 | 1269 | 1264 | 1838 | 25/28 |
| Narrow | 1200 | 1080 | 1079 | 1036 | 1031 | 192 | 25/28 |
| Return | 1133 | 1029 | 1039 | 986 | 982 | 180 | 24/28 |

Every panel total favored adaptive over the selector in all three views.
Each view had 25 group wins and three ties against that selector. A fitted
individual delay policy could sometimes do better. All 22 reviews with a
zero-frequency outcome stay in each analysis. The rubric measures retained
opportunities for a teaching intervention. Earlier work is observational,
so the replay cannot identify effects on student ability.

## Model run, separate from the census

Use the unchanged F roster, all three views and all nine controllers.
This is a descriptive comparison on a previously inspected roster. The
model receives course cues, earlier cited marks, legal cases, the disclosure
map, reference counts and permitted observations. A shared evidence panel
expresses each unresolved order as an estimated direction and confidence.
For a source j of target i, its probability of having to come first is

    p(i correct) * (p(j wrong) + I(no cited historical error) * product of p(correct) over sources of i)

The alternatives are disjoint. Opened grades replace reference probabilities.
Blind receives no current grades, including through this calculation.
Display precision does not change the rubric. The model still chooses from
all unused cases. No order is enforced. The last remaining case is forced.

| Controller | Ordering decisions |
|---|---|
| Open | One whole-review ranking. |
| Blind | Refresh a block of up to four actions on schedule, withholding live marks and outcomes. |
| PlanExec | Same cadence with live evidence. |
| Event | Also discard a block after a miss or a known conflict at its head. |
| ReAct | Select a case and state the teaching intent after each observation. |
| Reflexion | Retain corrections generated after missed objectives for future decisions. |
| Repair | Use Open's initial ranking, passing over known contradictions when a compatible choice exists. |
| ToT | Generate and score alternative prefixes with beam search. Reopen on a miss or conflict. |
| LATS | Use UCT selection, model proposals and evaluations, public-model rollouts, backup and failure reflection. |

Window, memory and tree settings are inherited from the [replay design](../../design.json).
The controller writes the order. A shared writer and independent verifier
handle the oral question and worked explanation. Only available IDs pass
validation. A malformed decision receives one format retry, then ends a
failed episode with the completed prefix retained. No grade is imputed.
Repeated identical request bodies share a cached reply within the run.

The initial format check had 2 failed decisions in 54 episodes. Disjoint
prior IDs and an explicit legal list fixed that sample. A 10-review pilot
across eight agendas had few full completions. The evidence panel was
introduced after that pilot. With it, the 270 deployment episodes replayed
exactly. Only Repair had any full completions there (4/10, 2/10, 0/10).
These ten reviews came from just three learners. A separate engineering
screen used one additional learner per group and agenda for seven
non-search methods. It retained two invalid Reflexion decisions in 672
episodes. The screen has its own ledger. Only the final 270 deployment
episodes are resumed in the 11,475-episode run. Do not append the screen.
Report full results only after offline replay.

GSR is the fraction of reviews with every objective met. PR in the paper
table averages within-review fractions equally. The micro PR column divides
all hits by all cases. Overall follows the earlier area convention, averaging
cumulative progress divided by the menu size over all menu positions.
After an aborted plan hold the last progress. Its attainable maximum is
(n+1)/(2n) for n cases. This differs from the older fixed-horizon setting.
Keep the three view tables separate. The old budget sweep cannot be directly
populated from short one-use reviews.

## Commands

Run from replay/ on a Unix host, using private folders and the same prepared
reference and transfer inputs as in the [original instructions](README.md).
The seven prepared panel folders below are A through G. Only the generation
command reads the licensed source. Keep banks, ledgers and per-episode logs
out of version control.

```sh
umask 077
python3 -m eduplan_v3.clinic.remaining RAW TRANSFER G
mkdir -p bank
for p in A B C D E F G; do
  python3 -m eduplan_v3.clinic.bank TRANSFER REFERENCE "$p" "bank/$p.gz" "$p"
done
python3 -m eduplan_v3.clinic.census bank full --jobs 4
python3 scope_results.py full tables
python3 -W error -m unittest -q test_clinic test_scope
```

The online commands below read one credential from standard input. Use a
secret manager or a private pipe. Use a fresh output directory per version,
one writer per folder. Live calls are billable. A file named STOP in the
run directory pauses new calls. Check the configured cost guard, which
is an estimate. The optional separate screen runs with
`python3 scope_preflight.py bank screen --live`. Omit --live for cached verification.

```sh
python3 -m eduplan_v3.clinic.flash bank flashScope --mode live --pilot 10 --workers 48
python3 -m eduplan_v3.clinic.flash bank flashScope --mode verify --pilot 10
python3 -m eduplan_v3.clinic.flash bank flashScope --mode live --audit full --detach --workers 48
python3 -m eduplan_v3.clinic.flash bank flashScope --mode status
sh scope_finish.sh full bank flashScope tables
```

The last command waits for the detached worker, checks the recorded
episodes against the cache without a key and exports tables only on success.
Use the same live command for a restart. Status alone gives a partial count.
