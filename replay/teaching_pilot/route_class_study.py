"""Construct seminar inputs before any private verification of proposals."""

import argparse
import json
import os
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path

from .board_goals import propose
from .board_language import redact
from .board_plan import drafting
from .route_actor import offers, shape
from .route_bounds import precede
from .route_class import audience, teach
from .route_study import prepare
from .workshop_actor import Receipts, dump
from .workshop_public import groups
from .workshop_records import check, product, timeline


def classrooms(topics, views, prep):
    cohorts = defaultdict(list)
    plans = drafting(views, prep)
    for j, t in enumerate(topics):
        if t.cases:
            cohorts[t.lesson.nodes[t.lesson.final].tree[0]].append(j)
    rooms = {}
    for op, indices in sorted(cohorts.items()):
        n = max(len(views[j]["rounds"]) for j in indices)
        room = {
            "lessons": {},
            "public": [[] for _ in range(n)],
            "pools": [[] for _ in range(n)],
        }
        for j in indices:
            view = views[j]
            plan = plans[j][0]
            prepare(view)
            room["lessons"][str(j)] = {
                "problem": redact(view["problem"]),
                "names": [redact(x.line) for x in plan.nodes],
            }
            decisions = propose(view, plan, prep)
            for t, items in enumerate(offers(plan, view, decisions)):
                room["pools"][t].extend({"lesson": j, **item} for item in items)
                for r in view["rounds"][t]:
                    room["public"][t].append(
                        {
                            "lesson": j,
                            "learner": r["case"],
                            "leaves": r["end"],
                            "dialogue": [
                                [redact(p), redact(q)] for p, q in r["history"]
                            ],
                        }
                    )
        rooms[op] = room
    return rooms


def check_item(topics, frames, t, x):
    j = x["lesson"]
    return check(
        topics[j],
        frames[j].get(t, ()),
        {"case": x["case"], "turn": x["claim"]["turn"], "card": x["material"]},
    )


def exact(room, topics, frames):
    """The same unverified offers and deterministic recipients, including failed issues."""
    pools = room["pools"]
    ids = {
        m: i for i, m in enumerate(sorted({shape(x) for batch in pools for x in batch}))
    }
    valid = {}
    for t, batch in enumerate(pools, 1):
        for x in batch:
            hit, _ = check_item(topics, frames, t, x)
            if hit:
                valid[t, id(x)] = (x["lesson"], *hit.edge)

    # An expired delivery cannot block any future offer. Project the state
    # and the transitive order onto the remaining workload before caching.
    future = []
    for t in range(len(pools) + 1):
        past = t
        remaining = [x for row in pools[t:] for x in row]
        active = {(x["lesson"], x["case"], x["target"]) for x in remaining}
        goals = {edge for (u, _), edge in valid.items() if u > past}
        rules = {ids[shape(x)] for x in remaining}
        future.append((active, goals, rules))

    @cache
    def options(t, spent):
        result = []
        for batch in audience(pools[t], spent, t + 1):
            used = frozenset((x["lesson"], x["case"], x["target"]) for x in batch)
            accepted = frozenset(
                valid[t + 1, id(x)] for x in batch if (t + 1, id(x)) in valid
            )
            result.append((ids[shape(batch[0])], used, accepted))
        return result

    def solve(fixed):
        @cache
        def search(t, spent, earned, order):
            if t == len(pools):
                return 0
            choices = options(t, spent)
            available = {k for k, _, _ in choices}
            active, goals, rules = future[t + 1]

            def remaining(taken, credited, rank):
                keep = tuple(
                    (k, tuple(x for x in vs if x in rules))
                    for k, vs in rank
                    if k in rules and rules.intersection(vs)
                )
                return search(
                    t + 1,
                    taken.intersection(active),
                    credited.intersection(goals),
                    keep,
                )

            best = remaining(spent, earned, order)
            for k, take, hits in choices:
                rank = precede(order, k, available) if fixed else ()
                if rank is not None:
                    best = max(
                        best,
                        len(hits - earned)
                        + remaining(spent | take, earned | hits, rank),
                    )
            return best

        result = search(0, frozenset(), frozenset(), ())
        search.cache_clear()
        return result

    bounds = {"fixed": solve(True), "free": solve(False)}
    options.cache_clear()
    return bounds


def grade(log, topics, frames):
    c = Counter(
        rounds=len(log),
        sessions=0,
        issued=0,
        accepted=0,
        history=0,
        several_questions=0,
    )
    done = set()
    pages = []
    for t, e in enumerate(log, 1):
        seen = set()
        batch = e["selected"]
        c["sessions"] += int(bool(batch))
        c["several_questions"] += int(len({x["lesson"] for x in batch}) > 1)
        for x in batch:
            j = x["lesson"]
            if shape(x) != shape(batch[0]) or (j, x["case"]) in seen:
                raise ValueError("Not a single common method")
            seen.add((j, x["case"]))
            c["issued"] += 1
            hit, status = check_item(topics, frames, t, x)
            if not hit:
                c["failed_" + status] += 1
            elif (j, *hit.edge) in done:
                c["duplicate"] += 1
            else:
                done.add((j, *hit.edge))
                c["accepted"] += 1
                c["history"] += int(hit.turn < t)
                pages.append({"lesson": j, **product(topics[j], hit, t, x["material"])})
    return dict(c), pages


def assess(rooms, topics, api, with_bounds=True):
    frames = [timeline(t) for t in topics]
    results = {}
    report = {}
    keys = set()
    modes = ("order", "size", "due", "recent") + (("flash",) if api else ())
    for op, room in rooms.items():
        results[op] = {}
        if with_bounds:
            results[op]["bounds"] = exact(room, topics, frames)
        report[op] = {}
        for mode in modes:
            log = teach(room, mode, api)
            counts, pages = grade(log, topics, frames)
            if with_bounds and counts["accepted"] > results[op]["bounds"]["free"]:
                raise AssertionError("Exceeded calendar bound")
            keys.update(x["key"] for x in log if x["key"])
            results[op][mode] = counts
            report[op][mode] = {"log": log, "pages": pages}
    summary = {"questions": len(topics), "groups": results, "total": {}}
    for key in (*modes, *(("bounds",) if with_bounds else ())):
        totals = Counter()
        for op in results:
            totals.update(results[op][key])
        summary["total"][key] = dict(totals)
    if keys:
        summary["api"] = {
            "requests": len(keys),
            **{
                k: sum(api.cache[h]["usage"][k] for h in keys)
                for k in ("prompt_tokens", "completion_tokens")
            },
        }
    return summary, report


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("bank")
    p.add_argument("prep", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--limit", type=int)
    p.add_argument("--ledger", type=Path)
    p.add_argument("--bounds", action="store_true")
    args = p.parse_args()
    topics, views = groups(args.source, args.bank, args.limit)
    rooms = classrooms(topics, views, Receipts(args.prep))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "public.json").write_text(dump(rooms) + "\n")
    results, report = assess(
        rooms, topics, Receipts(args.ledger) if args.ledger else None, args.bounds
    )
    (args.out / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    (args.out / "lessons.json").write_text(dump(report) + "\n")
    print(results["total"])
