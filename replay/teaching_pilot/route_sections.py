"""Can one prewritten sequence teach the same problems to different sections?"""

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from .route_seminar import catalogue, join, online, solve, verify
from .workshop_public import groups


def script(sections):
    """One sequence as long as the longest section. Arbitrary pauses and skips."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    horizon = max(map(len, sections), default=0)
    rules = sorted({m for slots in sections for row in slots for m, e in row})
    if not rules:
        return 0, []
    cost = []
    ub = []
    integer = []
    entries = []
    rhs = []

    def var(top=1, weight=0, binary=True):
        cost.append(weight)
        ub.append(top)
        integer.append(int(binary))
        return len(ub) - 1

    def le(terms, b):
        entries.extend((len(rhs), j, c) for j, c in terms)
        rhs.append(b)

    def once(xs):
        if xs:
            le([(i, 1) for i in xs], 1)

    agenda = {(k, m): var() for k in range(horizon) for m in rules}
    for k in range(horizon):
        once([agenda[k, m] for m in rules])
        if k:
            le(
                [(agenda[k, m], 1) for m in rules]
                + [(agenda[k - 1, m], -1) for m in rules],
                0,
            )
    choices = {}
    awards = {}
    for j, slots in enumerate(sections):
        prev = var(0, binary=False)
        assigned = defaultdict(list)
        for t, row in enumerate(slots):
            p = var(horizon, binary=False)
            le([(prev, 1), (p, -1)], 0)
            applications = defaultdict(list)
            learners = defaultdict(list)
            for m, e in sorted(row):
                x = var(weight=-1)
                awards[j, t, m, e] = x
                applications[m].append(x)
                learners[e[:2]].append(x)
                assigned[e].append(x)
            for vs in learners.values():
                once(vs)
            step = []
            for m, xs in applications.items():
                bind = []
                for k in range(horizon):
                    w = var()
                    choices[j, t, k, m] = w
                    step.append(w)
                    bind.append(w)
                    le([(w, 1), (agenda[k, m], -1)], 0)
                    le([(w, horizon), (prev, 1)], k + horizon)
                    le([(w, k + 1), (p, -1)], 0)
                # The method must be taught in the current section for this award.
                le([(x, 1) for x in xs] + [(w, -len(xs)) for w in bind], 0)
                le([(w, 1) for w in bind] + [(x, -1) for x in xs], 0)
            once(step)
            prev = p
        for vs in assigned.values():
            once(vs)
    r, c, v = zip(*entries, strict=True)
    a = coo_matrix((v, (r, c)), shape=(len(rhs), len(cost))).tocsc()
    result = milp(
        cost,
        integrality=integer,
        bounds=Bounds(0, ub),
        constraints=LinearConstraint(a, -float("inf"), rhs),
        options={"mip_rel_gap": 0.0},
    )
    if not result.success:
        raise RuntimeError(result.message)
    fixed = [m for (k, m), v in agenda.items() if result.x[v] > 0.5]
    total = 0
    for j, slots in enumerate(sections):
        last = -1
        log = []
        for (i, t, k, m), x in choices.items():
            if j != i or result.x[x] <= 0.5:
                continue
            if k <= last or fixed[k] != m:
                raise AssertionError("Reordered lesson")
            last = k
            log.append(
                {
                    "turn": t + 1,
                    "method": m,
                    "recipients": [
                        e
                        for (s, u, kind, e), z in awards.items()
                        if (s, u, kind) == (j, t, m) and result.x[z] > 0.5
                    ],
                }
            )
        count = sum(len(x["recipients"]) for x in log)
        verify(slots, {"priority": [], "schedule": log, "count": count})
        total += count
    if total != round(-result.fun):
        raise AssertionError("Inconsistent script")
    return total, fixed


def study(topics):
    groups_by_size = defaultdict(list)
    for j, t in enumerate(topics):
        if len(t.cases) > 1:
            groups_by_size[t.lesson.nodes[t.lesson.final].tree[0], len(t.cases)].append(
                j
            )
    summary = {"bank": len(topics), "groups": []}
    totals = Counter()
    for (op, m), ids in sorted(groups_by_size.items()):
        courses = [catalogue(topics[j]) for j in ids]
        slots = join(courses)
        alternatives = [
            [{(k, e) for k, e in row if e[1] == i} for row in slots] for i in range(m)
        ]
        common = solve(slots)["count"]
        free = sum(solve(rows)["count"] for rows in alternatives)
        live = sum(online(rows)["count"] for rows in alternatives)
        if free == common:
            # Identical-clock feasibility is a lower bound and separate optima are an upper bound.
            flexible, agenda = free, None
        else:
            flexible, agenda = script(alternatives)
        if not common <= flexible <= free or live > free:
            raise AssertionError("Bad upper bound")
        counts = {
            "questions": len(ids),
            "learners": m * len(ids),
            "timetable": common,
            "deferrable": flexible,
            "online": live,
            "free": free,
        }
        print(op, m, counts, flush=True)
        summary["groups"].append(
            {"operation": op, "sections": m, "lessons": ids, "script": agenda, **counts}
        )
        totals.update(counts)
    return {**summary, "total": dict(totals)}


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("bank")
    parser.add_argument("out", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    topics, _ = groups(args.source, args.bank, args.limit)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(study(topics), indent=2) + "\n")
