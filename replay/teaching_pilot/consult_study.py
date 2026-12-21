"""Replay alternative MathDial classes with a single common problem list."""

import argparse
import gzip
import hashlib
import itertools
import json
import os
import secrets
from collections import Counter, defaultdict
from fractions import Fraction
from math import lcm
from pathlib import Path

from .board_plan import drafting
from .consult_actor import apply, blank, form, remote_run, teach
from .workshop_actor import Receipts, dump
from .workshop_math import expression
from .workshop_public import groups, visible
from .workshop_records import check, product, timeline

CONTROLS = ("order", "recent", "size", "due")


def rosters(counts):
    """One case per problem. Sweep all changes of the common rank percentile."""
    if not counts or min(counts) < 2:
        raise ValueError("Parallel instruction needs alternate histories")
    cuts = sorted(
        {Fraction(i, n) for n in set(counts) for i in range(n)} | {Fraction(1)}
    )
    unit = lcm(*counts)
    return [
        ([int(lo * n) for n in counts], int((hi - lo) * unit))
        for lo, hi in itertools.pairwise(cuts)
    ]


def courses(topics):
    cohorts = defaultdict(list)
    for j, t in enumerate(topics):
        if len(t.cases) > 1:
            cohorts[t.lesson.nodes[t.lesson.final].tree[0]].append(j)
    for op, ids in sorted(cohorts.items()):
        yield op, ids, rosters([len(topics[j].cases) for j in ids])


def draw(counts, random):
    """Independent shuffled cycles. One pass through the longest question list."""
    columns = []
    for n in counts:
        pool = []
        while len(pool) < max(counts):
            cycle = list(range(n))
            random.shuffle(cycle)
            pool.extend(cycle)
        columns.append(pool[: max(counts)])
    return [list(row) for row in zip(*columns, strict=True)]


def schedule(topics, path):
    """Draw once before teaching. The same manifest is used for all policies."""
    catalog = list(courses(topics))
    if path is None:
        return catalog
    source = hashlib.sha256(
        dump([[t.question, [c.record.turns for c in t.cases]] for t in topics]).encode()
    ).hexdigest()
    if not path.exists():
        rng = secrets.SystemRandom()
        rows = {
            op: draw([len(topics[j].cases) for j in ids], rng) for op, ids, _ in catalog
        }
        with path.open("x", encoding="utf-8") as f:
            print(dump({"source": source, "classes": rows}), file=f)
    data = json.loads(path.read_text())
    if data["source"] != source:
        raise ValueError("Different question or case order")
    result = []
    for op, ids, _ in catalog:
        rows = data["classes"][op]
        counts = [len(topics[j].cases) for j in ids]
        if len(rows) != max(counts) or any(len(r) != len(ids) for r in rows):
            raise ValueError("Wrong class size")
        for pos, n in enumerate(counts):
            for start in range(0, len(rows), n):
                values = [r[pos] for r in rows[start : start + n]]
                if len(set(values)) != len(values) or any(
                    type(i) is not int or not 0 <= i < n for i in values
                ):
                    raise ValueError("Not a shuffled cycle")
        result.append((op, ids, [(r, 1) for r in rows]))
    return result


def grade(topics, ids, roster, frames, log, *, composed=False):
    stats = Counter(
        rounds=len(log),
        reviews=0,
        teaching=0,
        issued=0,
        accepted=0,
        retained=0,
        shared=0,
        later=0,
    )
    opened = {}
    spent = set()
    done = set()
    for t, event in enumerate(log, 1):
        if event["opened"] and event["issued"]:
            raise ValueError("Simultaneous review and delivery")
        stats["reviews"] += bool(event["opened"])
        stats["teaching"] += bool(event["issued"])
        stats["shared"] += len(event["issued"]) > 1
        recipients = [x["learner"] for x in event["issued"]]
        if len(recipients) != len(set(recipients)):
            raise ValueError("Multiple worksheets for a learner in one period")
        for j, u, w in event["opened"]:
            turns = topics[ids[j]].cases[roster[j]].record.turns
            if not 1 <= u <= t < len(turns) or (j, u, w) in opened or w < 0:
                raise ValueError("Invalid review")
            calc = visible(turns[u - 1][1])[w]["calculation"]
            if event["action"] != expression(calc)[0]:
                raise ValueError("Reviewed a different method")
            opened[j, u, w] = t
        event["outcomes"] = []
        for x in event["issued"]:
            j = x["learner"]
            a, i = ids[j], roster[j]
            c = x["claim"]
            card = x["material"]
            if card["id"] != c["index"] or blank(form(card)) != event["action"]:
                raise ValueError("Inconsistent citation or template")
            if apply(event["issued"][0]["material"], card) != x["bound"]:
                raise ValueError("Incorrect personal binding")
            if opened[j, c["turn"], c["index"]] != x["reviewed"] or x["reviewed"] >= t:
                raise ValueError("Absent review")
            if (j, x["target"]) in spent:
                raise ValueError("Repeat issue")
            spent.add((j, x["target"]))
            stats["issued"] += 1
            hit, reason = check(
                topics[a],
                frames[a].get(t, ()),
                {"case": i, "turn": c["turn"], "card": x["material"]},
                composed=composed,
            )
            if hit and (a, hit.edge) in done:
                hit, reason = None, "duplicate"
            record = {"status": reason}
            if hit:
                done.add((a, hit.edge))
                item = product(topics[a], hit, t, x["material"])
                record["work"] = item
                stats["accepted"] += 1
                stats["retained"] += x["reviewed"] < t - 1
                stats["later"] += item["later_work"] is not None
            else:
                stats["failed_" + reason] += 1
            event["outcomes"].append(record)
    return stats


def run(topics, views, prep, api, out, modes=CONTROLS, *, paths=True, rooms=None):
    out.mkdir(parents=True, exist_ok=True)
    cohort_list = schedule(topics, rooms)
    plans = [v[0] for v in drafting(views, prep)]
    frames = {j: timeline(t) for j, t in enumerate(topics) if len(t.cases) > 1}
    summary = {
        "paths": paths,
        "grouping": "cycles" if rooms is not None else "rank",
        "bank": len(topics),
        "eligible": len(frames),
        "cases": sum(len(topics[j].cases) for j in frames),
        "courses": {},
    }
    totals = defaultdict(Counter)
    balanced = defaultdict(Counter)
    with gzip.open(out / "actions.jsonl.gz", "wt", encoding="utf-8") as stream:
        for op, ids, scenarios in cohort_list:
            weights = sum(w for _, w in scenarios)
            v, p = [views[j] for j in ids], [plans[j] for j in ids]
            cohort = {
                "problems": ids,
                "scenarios": len(scenarios),
                "mass": weights,
                "accepted": defaultdict(list),
            }
            for roster, w in scenarios:
                for mode in modes:
                    log = teach(v, p, roster, mode, api, paths=paths)
                    data = grade(topics, ids, roster, frames, log)
                    totals[mode].update(data)
                    for k, n in data.items():
                        balanced[mode][k] += n * w / weights
                    cohort["accepted"][mode].append(data["accepted"])
                    print(
                        dump(
                            {
                                "topic": op,
                                "roster": roster,
                                "weight": w,
                                "mode": mode,
                                "stats": data,
                                "log": log,
                            }
                        ),
                        file=stream,
                    )
            summary["courses"][op] = cohort
    summary.update(totals=totals, expected_per_four_classes=balanced)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("bank")
    parser.add_argument("preparation", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--ledger", type=Path)
    sampler = parser.add_mutually_exclusive_group()
    sampler.add_argument(
        "--rooms",
        type=Path,
        help="Create once, or reuse frozen independently shuffled classes",
    )
    sampler.add_argument(
        "--synchronized",
        action="store_true",
        help="Replay only the common-rank construction",
    )
    parser.add_argument(
        "--bounds",
        action="store_true",
        help="Reference study on the same schedule",
    )
    parser.add_argument("--direct-only", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--seconds", type=float, help="Optional solver time per shared material problem"
    )
    parser.add_argument(
        "--worker",
        nargs=argparse.REMAINDER,
        help="External worker command, including its --calls limit. Must come last.",
    )
    a = parser.parse_args()
    if a.worker is not None and (not a.worker or not a.ledger or a.bounds):
        parser.error("An external worker needs --ledger and an online replay")
    topics, views = groups(a.source, a.bank, a.limit)
    a.out.mkdir(parents=True, exist_ok=True)
    rooms = None if a.synchronized else (a.rooms or a.out / "classrooms.json")
    if a.bounds:
        from .consult_bounds import study

        study(topics, a.out, a.workers, a.seconds, rooms=rooms)
    else:

        def evaluate(api):
            return run(
                topics,
                views,
                Receipts(a.preparation),
                api,
                a.out,
                (*CONTROLS, "flash") if api else CONTROLS,
                paths=not a.direct_only,
                rooms=rooms,
            )

        if a.worker:
            report = remote_run(a.worker, a.ledger, evaluate)
        else:
            report = evaluate(Receipts(a.ledger) if a.ledger else None)
        print(dump(report["totals"]))
