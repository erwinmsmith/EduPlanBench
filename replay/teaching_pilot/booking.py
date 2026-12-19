"""Discuss a later success in light of a past error and reserve an independent follow-up."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from construct_audit.dialogue import save

from .portfolio import eligible, records


def allocate(available, mode, rates):
    """All options are structural. The caller restricts eligibility by its own memory."""
    picked = []
    by = defaultdict(set)
    for r in available:
        by[r.problem].add(r.check)
    if mode in ("matching", "coverage"):
        if not available:
            return []
        needs = sorted(by)
        slots = list(dict.fromkeys(r.check for r in available))
        grid = {(r.problem, r.check): r for r in available}
        scores = np.zeros((len(needs), len(slots)))
        for i, e in enumerate(needs):
            for j, q in enumerate(slots):
                if (e, q) in grid:
                    scores[i, j] = rates[q, 1] if mode == "matching" else 1
        row, col = linear_sum_assignment(scores, maximize=True)
        return [
            grid[needs[i], slots[j]]
            for i, j in zip(row, col, strict=True)
            if (needs[i], slots[j]) in grid
        ]
    if mode == "scarce":
        available = sorted(
            available, key=lambda r: (len(by[r.problem]), -rates[r.check, 1])
        )
    for r in available:
        if all(r.problem != u.problem and r.check != u.check for u in picked):
            picked.append(r)
    return picked


def run(c, history, mode, rates, memory="full", log=False):
    """A student's new example opens a comparison. Reservations are irreversible."""
    if c.calendar != tuple(tuple(i for i, _ in b) for b in history):
        raise ValueError("Unexpected roster")
    when = {i: w for w, b in enumerate(c.calendar) for i in b}

    def priority(r):
        order = (when[r.check], r.check, r.problem, r.example)
        if mode == "earliest":
            return order
        return (-rates[r.check, 1], *order)

    ordered = sorted(c.routes, key=priority)
    closed = set()
    active = {}
    seen = {}
    prior = {}
    booked = []
    reports = []
    for w, b in enumerate(history):
        current = dict(b)
        for q, mark in b:
            if q in active:
                r = active.pop(q)
                valid = eligible(r, seen)
                reports.append((r, valid, mark))
                if valid and mark:
                    closed.add(r.problem)
        seen.update(current)
        # The next action can use the current return. No future probe grade or target validity signal.
        if memory == "full":
            evidence = dict(seen)
        else:
            evidence = {i: y for i, y in seen.items() if i in c.landmarks}
            evidence.update(prior)
            evidence.update(current)
            for i in seen:
                evidence.setdefault(i, int(rates[i, 1] > rates[i, 0]))
        prior = current
        live = closed | {r.problem for r in active.values()}
        candidate = [
            r
            for r in ordered
            if (r.example in current or r.problem in current)
            and r.problem not in live
            and r.check not in active
            and eligible(r, evidence)
        ]
        for r in allocate(candidate, mode, rates):
            assert (
                max(when[r.problem], when[r.example]) == w < when[r.check]
                and r.check not in active
                and r.problem not in live
            )
            if log:
                booked.append((w, r, c.material(r)))
            live.add(r.problem)
            active[r.check] = r
    assert not active
    if log:
        return booked, reports
    return Counter(
        attempts=len(reports),
        supported=sum(ok for _, ok, _ in reports),
        completed=len(closed),
        failed_checks=sum(ok and not y for _, ok, y in reports),
        retry=len(reports) - len({r.problem for r, _, _ in reports}),
    )


def conflicts(c, history):
    """Same roster, same known roots, same last two returns. Inspect live teaching options before any booking."""
    past = {}
    prior = {}
    for w, b in enumerate(history):
        today = dict(b)
        possible = [
            r
            for r in c.routes
            if (today.get(r.example)) or (r.problem in today and not today[r.problem])
        ]
        visible = tuple((k, past[k]) for k in c.landmarks if k in past)
        key = (c.calendar, w, visible, tuple(prior.items()), b)
        if possible:
            options = frozenset(r for r in possible if eligible(r, past | today))
            yield key, options
        prior = today
        past.update(b)


def bound(rows):
    shared = shared_active = incompatible = pairs = max_distinct = collisions = 0
    largest = 0
    for options in rows.values():
        shared += len(options)
        unique = len(set(options))
        max_distinct = max(max_distinct, unique)
        if unique > 1:
            collisions += len(options)
        nonempty = [s for s in options if s]
        if len(nonempty) > 1:
            shared_active += len(nonempty)
            incompatible += len(nonempty) - max(
                Counter(r for s in nonempty for r in s).values()
            )
            pairs += sum(
                not x.intersection(y)
                for i, x in enumerate(nonempty)
                for y in nonempty[i + 1 :]
            )
            used = set()
            n = 0
            for s in sorted(nonempty, key=len):
                if not used.intersection(s):
                    used.update(s)
                    n += 1
            largest = max(largest, n)
    return {
        "turns": shared,
        "different_feasible_set": collisions,
        "shared_active": shared_active,
        "disjoint_pairs": pairs,
        "max_distinct": max_distinct,
        "observed_disjoint_sets": largest,
        "unavoidable_misses": incompatible,
    }


def study(base, old, paths, out, both=False, operation=False):
    totals = defaultdict(Counter)
    paired = defaultdict(Counter)
    counts = defaultdict(Counter)
    for _, g, _, _, _, history in records(base, old, {}, ["ref"], True):
        for b in history:
            counts[g].update(b)
    rates = {
        g: Counter({(i, y): v / (ct[i, 0] + ct[i, 1]) for (i, y), v in ct.items()})
        for g, ct in counts.items()
    }
    states = defaultdict(list)
    for panel, g, uid, lessons, c, h in records(
        base, old, paths, paths, both=both, operation=operation
    ):
        for key, options in conflicts(c, h):
            states[g, key].append(options)
        scores = {}
        for name in (
            "recent_roots",
            "earliest",
            "rates",
            "scarce",
            "coverage",
            "matching",
        ):
            result = run(
                c,
                h,
                "matching" if name == "recent_roots" else name,
                rates[g],
                "limited" if name == "recent_roots" else "full",
            )
            scores[name] = result["completed"]
            for group in (panel, "ALL"):
                totals[group, name].update(courses=1, lessons=lessons, **result)
        for k, v in scores.items():
            paired[k][uid] += scores["matching"] - v
    out.mkdir(parents=True, exist_ok=True)
    save(
        out / "T1_booking.csv",
        [dict(panel=p, method=k, **v) for (p, k), v in totals.items()],
    )
    save(
        out / "T1_booking_pairs.csv",
        [
            {
                "comparator": k,
                "students": len(d),
                "wins": sum(x > 0 for x in d.values()),
                "losses": sum(x < 0 for x in d.values()),
                "ties": sum(x == 0 for x in d.values()),
                "difference": sum(d.values()),
            }
            for k, d in paired.items()
        ],
    )
    save(out / "T1_booking_memory.csv", [bound(states)])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("base", "old", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("sources", nargs="+", help="Panel=folder")
    p.add_argument("--both", action="store_true")
    p.add_argument("--operation", action="store_true")
    args = p.parse_args()
    paths = {k: Path(v) for k, v in (s.split("=", 1) for s in args.sources)}
    study(args.base, args.old, paths, args.out, args.both, args.operation)
