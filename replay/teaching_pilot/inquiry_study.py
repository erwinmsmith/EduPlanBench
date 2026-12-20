"""Run the personal inquiry task using original MathDial dialogues and the Track 2 bank."""

import argparse
import csv
import gzip
import json
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

from .active_questions import topics
from .inquiry import Inquiry, change
from .inquiry_plan import Planner, fit, fit_followup
from .inquiry_work import exercise, role_pair
from .reasoning_plan import split, structure

POLICIES = (
    "adaptive",
    "prepared",
    "revisit",
    "ordered",
    "rolling",
    "current",
    "numbers",
    "stems",
    "stem_order",
)


def replay(topic, models, policy):
    if policy not in POLICIES:
        raise ValueError("Unknown policy")
    mode = (
        "stems"
        if policy == "stem_order"
        else policy
        if policy in ("numbers", "stems")
        else "full"
    )
    order = "prepared" if policy == "stem_order" else policy
    room = Inquiry(topic)
    planner = Planner(room.lesson, models[mode], mode, order)
    while (view := room.observe()) is not None:
        focus = planner.choose(view)
        batch = room.commit(focus)
        action = planner.respond(view, focus, batch)
        planner.feedback(action, room.teach(action))
    return room


def opportunities(room):
    """Individual reachability before scheduling constraints, computed after the run."""
    if room.time != max(room.ends) or room._due:
        raise RuntimeError("No lookahead")
    records = {}
    for (i, t, j, k), c in room._entries.items():
        if t:
            records.setdefault((i, k), []).append((t, c))
    links = solo = both = opposed = 0
    covered = set()
    productive = set()
    for (i, step), items in records.items():
        if any(s < t and change(a, b) for s, a in items for t, b in items):
            productive.add(step)
            solo += 1
            covered.add(i)
    for p, k in room.edges:
        required = set()
        for i in range(len(room.ends)):
            ways = {
                a
                for a, b in ((p, k), (k, p))
                if any(
                    s < t and bclaim.entry is not None
                    for s, _ in records.get((i, a), ())
                    for t, bclaim in records.get((i, b), ())
                )
            }
            if ways:
                productive.update((p, k))
                links += 1
                covered.add(i)
                if len(ways) == 1:
                    required.update(ways)
                else:
                    both += 1
        opposed += len(required) == 2
    return {
        "steps": len(room.steps),
        "productive": len(productive),
        "link_opportunities": links,
        "revision_opportunities": solo,
        "either_order": both,
        "opposing": opposed,
        "potential_cases": len(covered),
    }


def materials(room):
    score = room.score()
    revisions = []
    for i, k in room.revisions:
        revisions.append(
            {**room.revision(i, k), "exercise": room.verify_revision(i, k)}
        )
    links = []
    books = [room.verify(i) for i in range(len(room.ends))]
    original = inverse = paired = 0
    for i, p, k in room.connected:
        lesson = room.review(i, p, k)
        start, _ = room.replies[i, p, k]
        task = exercise(room.lesson, p, k, start)
        if task:
            lesson["directed"] = task.verify()
            inverse += int(start == k)
        branch = room.alternate(i, p, k)
        if branch:
            setup, value = branch._key
            lesson["prior_input"] = {
                "question": branch.question(),
                "setup": setup,
                "answer": str(value),
            }
            if branch.answer("", value) or not branch.answer(setup, value):
                raise AssertionError("Invalid alternate")
            original += 1
        pair = role_pair(room, i, p, k)
        if pair:
            paired += 1
            lesson["requests"] = []
            for request in pair:
                x = request._exercise
                key = x.verify()
                if not request.submit(x.source, x.target, key["setup"], key["value"]):
                    raise AssertionError("Inconsistent answer key")
                if request.submit(x.target, x.source, key["setup"], key["value"]):
                    raise AssertionError("Reversed roles accepted")
                lesson["requests"].append({"task": request.public(), "key": key})
        links.append(lesson)
    score.update(
        inverse=inverse,
        paired=paired,
        alternate=original,
        calculations=sum(map(len, books)),
    )
    actions = [
        {"topic": k, "action": asdict(a) if a else None, "accepted": cases}
        for k, (a, cases) in zip(room.agenda, room.history, strict=True)
    ]
    return score, {
        "workbooks": books,
        "links": links,
        "revisions": revisions,
        "actions": actions,
    }


def summarize(rows, train, blocked):
    included = [r for r in rows if r["eligible"]]
    summary = {
        "bank": len(rows),
        "eligible": len(included),
        "productive_counts": dict(
            sorted(Counter(r["productive"] for r in included).items())
        ),
        "training_questions": len(train),
        "training_structures": len({structure(t.lesson) for t in train}),
        "excluded_structures": len(blocked),
        "with_links": sum(bool(r["link_opportunities"]) for r in included),
        "with_revisions": sum(bool(r["revision_opportunities"]) for r in included),
        "with_either": sum(bool(r["potential_cases"]) for r in included),
    }
    for field in (
        "records",
        "cases",
        "link_opportunities",
        "revision_opportunities",
        "either_order",
        "opposing",
        "potential_cases",
    ):
        summary[field] = sum(r.get(field, 0) for r in rows)
    for policy in POLICIES:
        results = Counter()
        for row in included:
            results.update(
                {
                    k.removeprefix(policy + "_"): v
                    for k, v in row.items()
                    if k.startswith(policy + "_")
                }
            )
        summary[policy] = dict(results)
        for metric in ("links", "covered", "revisions", "goal", "complete"):
            delta = [
                r["adaptive_" + metric] - r[policy + "_" + metric] for r in included
            ]
            summary[policy][metric + "_paired"] = [
                sum(x > 0 for x in delta),
                delta.count(0),
                sum(x < 0 for x in delta),
            ]
    return summary


def run(source, bank, out, limit=None, export=False):
    if limit is not None and limit <= 0:
        raise ValueError("Expected a positive prefix")
    train, test = split(topics(source, bank))
    blocked = {structure(t.lesson) for t in test if t.cases}
    if any(t.bank or structure(t.lesson) in blocked for t in train):
        raise ValueError("Overlapping training bank")
    transition = fit_followup(train)
    models = {m: (*fit(train, m), transition) for m in ("full", "stems", "numbers")}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with (
        gzip.open(out / "T2_inquiry.jsonl.gz", "wt", encoding="utf-8")
        if export
        else nullcontext()
    ) as f:
        for topic in test[:limit]:
            row = {
                "unit": topic.unit,
                "records": topic.records,
                "cases": len(topic.cases),
                "eligible": int(bool(topic.cases)),
            }
            rows.append(row)
            if not topic.cases:
                row.update(
                    reason="no linked solution"
                    if not topic.lesson.linked
                    else "no readable case"
                )
                continue
            row.update(reason="", structure=str(structure(topic.lesson)))
            for policy in POLICIES:
                room = replay(topic, models, policy)
                if policy == "adaptive":
                    row.update(opportunities(room))
                score, work = materials(room)
                if (
                    score["links"] > row["link_opportunities"]
                    or score["revisions"] > row["revision_opportunities"]
                ):
                    raise AssertionError("Impossible classroom result")
                row.update({policy + "_" + name: x for name, x in score.items()})
                if f:
                    f.write(
                        json.dumps({"unit": topic.unit, "policy": policy, **work})
                        + "\n"
                    )
            if len(rows) % 50 == 0:
                print("Processed", len(rows), flush=True)
    summary = summarize(rows, train, blocked)
    with (out / "T2_inquiry.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        writer.writeheader()
        writer.writerows(rows)
    (out / "T2_inquiry.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "bank", "out"):
        parser.add_argument(field)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--export",
        action="store_true",
        help="Private case files, including answer keys",
    )
    totals = run(**vars(parser.parse_args()))
    for policy in POLICIES:
        print(policy, totals[policy].get("links"), totals[policy].get("revisions"))
