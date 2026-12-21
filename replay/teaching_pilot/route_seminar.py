"""Concurrent MathDial practice on a common operation, with exact agenda bounds."""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

from .calculations import render
from .workshop_actor import inspect_card
from .workshop_math import full_setup, transfer_shape
from .workshop_public import groups, visible
from .workshop_records import check, timeline


def catalogue(topic, recent=False):
    """Exact reference opportunities. Only quote a method the learner actually used."""
    frames = timeline(topic)
    slots = [set() for _ in range(max((len(c.steps) for c in topic.cases), default=0))]
    for t, events in frames.items():
        for o in events:
            if o.move == "rebuild" or (recent and o.turn < t):
                continue
            setup = o.partial or full_setup(topic.lesson, o.start)
            card = {
                "id": o.index,
                "move": o.move,
                "check": render(setup),
                "next": render(o.program).replace("[1]", "x"),
                "ask": "Apply your checked calculation.",
                "value": str(topic.lesson.nodes[o.target].stated),
            }
            text = topic.cases[o.case].record.turns[o.turn - 1][1]
            if inspect_card(card, visible(text)) != "ready":
                continue
            match, _ = check(
                topic, events, {"case": o.case, "turn": o.turn, "card": card}
            )
            if match and match.edge == o.edge:
                slots[t - 1].add((transfer_shape(o.program), o.edge))
    return slots


def online(rows):
    """Only the current live practice list, with canonical method order breaking ties."""
    result = {"schedule": [], "priority": [], "count": 0}
    done = set()
    for t, row in enumerate(rows, 1):
        groups = defaultdict(dict)
        for m, e in sorted(row):
            if e not in done:
                groups[m].setdefault(e[:2], e)
        if groups:
            m = max(groups, key=lambda k: len(groups[k]))
            targets = list(groups[m].values())
            result["schedule"].append({"turn": t, "method": m, "recipients": targets})
            done.update(targets)
    result["count"] = len(done)
    verify(rows, result)
    return result


def join(classes):
    """A lesson uses one directed worked example and private applications of that rule."""
    rows = [set() for _ in range(max(map(len, classes), default=0))]
    for j, session in enumerate(classes):
        for t, batch in enumerate(session):
            for rule, (i, b) in batch:
                rows[t].add((rule, (j, i, b)))
    return rows


def solve(rows, priority=False):
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    addresses = [(t, m, e) for t, batch in enumerate(rows) for m, e in sorted(batch)]
    if not addresses:
        return {"count": 0, "schedule": [], "priority": []}
    rules = sorted({m for _, m, _ in addresses})
    cost = []
    upper = []
    integer = []

    def var(weight=0, ub=1, binary=True):
        cost.append(weight)
        upper.append(ub)
        integer.append(int(binary))
        return len(cost) - 1

    entries = []
    rhs = []

    def le(terms, bound):
        entries.extend((len(rhs), k, coef) for k, coef in terms)
        rhs.append(bound)

    def once(vs):
        le([(i, 1) for i in vs], 1)

    choices = [{m: var() for m in sorted({m for m, e in batch})} for batch in rows]
    for row in choices:
        if row:
            once(row.values())
    edge = defaultdict(list)
    person = defaultdict(list)
    rule = defaultdict(list)
    hits = {}
    for t, m, e in addresses:
        x = hits[t, m, e] = var(-1)
        edge[e].append((t, x))
        person[t, e[:2]].append(x)
        rule[t, m].append(x)
        le([(x, 1), (choices[t][m], -1)], 0)
    for slots in edge.values():
        once([x for _, x in slots])
    for xs in person.values():
        once(xs)
    for (t, m), xs in rule.items():
        le([(choices[t][m], 1)] + [(x, -1) for x in xs], 0)
    rank = {}
    if priority:
        n = len(rules)
        rank = {m: var(0, n - 1, False) for m in rules}
        for t, possible in enumerate(choices):
            for other in possible:
                alive = var()
                for m, e in rows[t]:
                    if m == other:
                        le([(alive, -1)] + [(x, -1) for u, x in edge[e] if u < t], -1)
                for m, y in possible.items():
                    if m != other:
                        # A selected rule outranks every different still-open one.
                        # The number of rules is an exact bound on the rank difference.
                        le(
                            [(rank[m], 1), (rank[other], -1), (y, n), (alive, n)],
                            2 * n - 1,
                        )
    r, c, v = zip(*entries, strict=True)
    matrix = coo_matrix((v, (r, c)), shape=(len(rhs), len(cost))).tocsc()
    result = milp(
        np.array(cost, float),
        integrality=integer,
        bounds=Bounds(0, upper),
        constraints=LinearConstraint(matrix, -np.inf, rhs),
        options={"mip_rel_gap": 0.0},
    )
    if not result.success:
        raise RuntimeError(result.message)
    answer = {
        "count": round(-result.fun),
        "priority": sorted(rank, key=lambda k: result.x[rank[k]]),
        "schedule": [],
    }
    for t, possible in enumerate(choices):
        for m, y in possible.items():
            if result.x[y] > 0.5:
                answer["schedule"].append(
                    {
                        "turn": t + 1,
                        "method": m,
                        "recipients": [
                            e
                            for u, k, e in addresses
                            if t == u and k == m and result.x[hits[u, k, e]] > 0.5
                        ],
                    }
                )
    verify(rows, answer)
    return answer


def verify(rows, answer):
    """Independently replay a certificate using only live educational opportunities."""
    spent = set()
    priorities = answer["priority"]
    previous = 0
    for event in answer["schedule"]:
        t = event["turn"]
        if not previous < t <= len(rows):
            raise ValueError("Two workshops or invalid time")
        previous = t
        m = event["method"]
        available = [k for k, e in rows[t - 1] if e not in spent]
        if priorities and min(available, key=priorities.index) != m:
            raise ValueError("Out of priority order")
        learners = set()
        for e in event["recipients"]:
            if e[:2] in learners or e in spent or (m, e) not in rows[t - 1]:
                raise ValueError("Missing, duplicate, or incompatible work")
            learners.add(e[:2])
            spent.add(e)
    if len(spent) != answer["count"]:
        raise ValueError("Count differs from schedule")


def study(topics):
    cohorts = defaultdict(list)
    sessions = [catalogue(t) for t in topics]
    recent = [catalogue(t, True) for t in topics]
    for j, t in enumerate(topics):
        if t.cases:
            cohorts[t.lesson.nodes[t.lesson.final].tree[0]].append(j)
    summary = {
        "questions": len(topics),
        "unused": [j for j, t in enumerate(topics) if not t.cases],
        "groups": {},
    }
    for op, indices in sorted(cohorts.items()):
        slots = join([sessions[j] for j in indices])
        entry = {
            "lessons": indices,
            "rounds": len(slots),
            "methods": len({k for row in slots for k, _ in row}),
        }
        entry["size"] = online(slots)
        entry["recent"] = online(join([recent[j] for j in indices]))
        summary["groups"][op] = entry
        for mode in ("free", "fixed"):
            entry[mode] = solve(slots, mode == "fixed")
            print(op, mode, entry[mode]["count"], flush=True)
        if entry["free"]["count"] < max(
            entry[m]["count"] for m in ("fixed", "size", "recent")
        ):
            raise AssertionError("Unreachable count")
    summary["totals"] = {
        m: sum(e[m]["count"] for e in summary["groups"].values())
        for m in ("free", "fixed", "size", "recent")
    }
    return summary


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("bank")
    p.add_argument("out", type=Path)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    topics, _ = groups(args.source, args.bank, args.limit)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(study(topics), indent=2) + "\n")
