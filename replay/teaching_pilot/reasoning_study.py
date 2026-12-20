"""Question-disjoint and computation-disjoint MathDial classroom replay."""

import argparse
import csv
import gzip
import json
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

from .active_questions import topics
from .reasoning_class import Clinic
from .reasoning_plan import Reader, schedule, split, structure, train_on

READERS = ("full", "numbers", "bag", "stems")
POLICIES = (*READERS, "ordered", "reverse", "revisit", "rolling", "current")


def policies(draft):
    return (*POLICIES, "recent", "prepared", "preparedlex") if draft else POLICIES


def coverage(room):
    """Post-episode only. Count feasible pairs ignoring conflicts between workshops."""
    if room.time != max(room.ends) or room._due:
        raise RuntimeError("No lookahead")
    available = {}
    for (i, (t, _)), steps in room._evidence.items():
        for k in steps:
            available.setdefault((i, k), set()).add(t)
    eligible = forward = backward = either = opposite = 0
    possible_cases = set()
    for p, k in room.edges:
        directions = set()
        for i in range(len(room.ends)):
            x, y = available.get((i, p)), available.get((i, k))
            if not x or not y:
                continue
            f = min(x) < max(y)
            b = min(y) < max(x)
            if f or b:
                eligible += 1
                possible_cases.add(i)
            if f and b:
                either += 1
            elif f:
                forward += 1
                directions.add(p)
            elif b:
                backward += 1
                directions.add(k)
        opposite += len(directions) == 2
    return {
        "possible": eligible,
        "possible_cases": len(possible_cases),
        "forward_only": forward,
        "backward_only": backward,
        "either": either,
        "opposed": opposite,
    }


def replay(topic, policy, models, draft=False):
    if policy not in policies(draft):
        raise ValueError("Unknown policy")
    room = Clinic(topic, draft=draft)
    channel = policy if policy in READERS else "full"
    if policy == "preparedlex":
        channel = "stems"
    preparation = policy in ("prepared", "preparedlex")
    reader = Reader(
        room.lesson,
        models[channel],
        channel,
        policy in ("current", "recent"),
        keep_draft=policy == "recent",
    )
    order = (
        room.steps
        if preparation or policy in ("ordered", "revisit", "rolling")
        else None
    )
    if policy == "reverse":
        order = room.steps[::-1]
    last = -1
    while (view := room.receive()) is not None:
        reader.update(view)
        # With separate preparation the initial decision is identical to the
        # corresponding free-order planner. It does not advance the class order.
        current_order = None if preparation and view["time"] == 0 else order
        action = schedule(
            room.lesson,
            view,
            reader.offers(view),
            current_order,
            last,
            policy == "revisit" or preparation,
        )
        accepted = room.teach(action)
        prepared_topics = (
            {j for (_, j), issued in view["pages"].items() if issued == 0}
            if preparation
            else set()
        )
        if (
            accepted
            and current_order
            and policy != "rolling"
            and action.step not in prepared_topics
        ):
            last = max(last, current_order.index(action.step))
        reader.feedback(action, accepted)
    return room


def verify(room):
    """Keep worked examples out of the policy. Test every alternate branch separately."""
    books = [room.verify(i) for i in range(len(room.ends))]
    work = []
    comparisons = 0
    for i, p, k in room.connected:
        review = room.review(i, p, k)
        if review["turn"] <= review["opening"]["issued"]:
            raise AssertionError("The new explanation predates the workshop")
        for page in (review["opening"], review):
            if not any(page["focus"]["resource"].values()):
                raise AssertionError("Missing teaching material")
            comparisons += bool(page["focus"]["resource"].get("conditions"))
        question = room.role_question(i, p, k)
        if question:
            answers = [a for a in (1, 2) if room.check_role(i, p, k, a)]
            if len(answers) != 1:
                raise AssertionError("Invalid source roles")
            review["role"] = {"question": question, "key": answers[0]}
        branch = room.alternate(i, p, k)
        if branch:
            setup, value = branch._key
            review["alternative"] = {
                "question": branch.question(),
                "setup": setup,
                "value": str(value),
            }
            if branch.answer("", value) or not branch.answer(setup, value):
                raise AssertionError("Unusable comparison")
        work.append({"case": i, "input": p, "application": k, **review})
    return books, work, comparisons


def summary(rows, training, held, draft=False):
    good = [r for r in rows if r["eligible"]]
    if not good:
        raise ValueError("No eligible class in this prefix")
    fields = (
        "records",
        "cases",
        "possible",
        "possible_cases",
        "forward_only",
        "backward_only",
        "either",
        "opposed",
    )
    out = {
        "bank": len(rows),
        "eligible": len(good),
        "train": len(training),
        "train_structures": len({structure(t.lesson) for t in training}),
        "excluded_structures": len(held),
        "structures": len({r["structure"] for r in good}),
        "no_pair": sum(not r["possible"] for r in good),
        **{field: sum(r[field] for r in rows) for field in fields},
    }
    for policy in policies(draft):
        out[policy] = {
            f.removeprefix(policy + "_"): sum(row[f] for row in good)
            for f in good[0]
            if f.startswith(policy + "_")
        }
        for metric in ("links", "final", "complete"):
            diff = [row["full_" + metric] - row[policy + "_" + metric] for row in good]
            out[policy][metric + "_paired"] = [
                sum(d > 0 for d in diff),
                diff.count(0),
                sum(d < 0 for d in diff),
            ]
    return out


def run(source, bank, out, limit=None, export=False, draft=False):
    train, test = split(topics(source, bank))
    blocked = {structure(t.lesson) for t in test if t.cases}
    if blocked.intersection(structure(t.lesson) for t in train):
        raise ValueError("A bank calculation structure entered training")
    if limit is not None and limit <= 0:
        raise ValueError("Expected a positive prefix")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    models = {name: train_on(train, name, draft) for name in READERS}
    rows = []
    with (
        gzip.open(out / "T2_materials.jsonl.gz", "wt", encoding="utf8")
        if export
        else nullcontext()
    ) as trace:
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
                    else "no readable case",
                    **dict.fromkeys(
                        (
                            "possible",
                            "possible_cases",
                            "forward_only",
                            "backward_only",
                            "either",
                            "opposed",
                        ),
                        0,
                    ),
                )
                continue
            row.update(reason="", structure=str(structure(topic.lesson)))
            for policy in policies(draft):
                room = replay(topic, policy, models, draft)
                if policy == "full":
                    row.update(coverage(room))
                score = room.score()
                if score["links"] > row["possible"]:
                    raise AssertionError("Infeasible coverage")
                books, work, comparisons = verify(room)
                score.update(calculations=sum(map(len, books)), comparisons=comparisons)
                row.update(
                    {policy + "_" + name: value for name, value in score.items()}
                )
                if trace:
                    history = [(asdict(a) if a else None, r) for a, r in room.history]
                    trace.write(
                        json.dumps(
                            {
                                "unit": topic.unit,
                                "policy": policy,
                                "actions": history,
                                "workbooks": books,
                                "reviews": work,
                            }
                        )
                        + "\n"
                    )
            if len(rows) % 50 == 0:
                print("Processed", len(rows), flush=True)
    totals = summary(rows, train, blocked, draft)
    totals["draft"] = draft
    with (out / "T2_workshops.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
        )
        writer.writeheader()
        writer.writerows(rows)
    (out / "T2_workshops.json").write_text(json.dumps(totals, indent=2) + "\n")
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("bank")
    parser.add_argument("out")
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--draft",
        action="store_true",
        help="One planning decision on the common initial draft",
    )
    parser.add_argument("--export", action="store_true", help="Private logs and keys")
    results = run(**vars(parser.parse_args()))
    for policy in policies(results["draft"]):
        print(policy, results[policy]["links"], results[policy]["final"])
