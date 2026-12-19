"""Two practice choices, an intermediate probe and two deferred transfer probes.

Exploratory support test on a natural calendar. No test response is observed.
The controller sees which skills are assessed, never their probe parameters.
"""

import argparse
import json
from collections import defaultdict
from itertools import groupby, product
from pathlib import Path
from statistics import fmean

from .dialogue import save
from .signals import Plain, boundary, sha


def emission(model, i, p):
    a, b = model["E"][i]
    return a + (b - a) * p


def update(model, i, p, y=None):
    if y is not None:
        a, b = model["E"][i]
        if not y:
            a, b = 1 - a, 1 - b
        p = p * b / ((1 - p) * a + p * b)
    a, b = model["T"][model["B"][i]]
    return a + (b - a) * p


def rollout(model, start, practice):
    """Yield public mastery trajectories only. Passive assessments do not train the student."""
    for first, wrong, right in product(range(2), repeat=3):
        q = practice[first][0]
        prob = emission(model, q, start[first])
        outcomes = []
        for y, second in enumerate((wrong, right)):
            p = list(start)
            p[first] = update(model, q, p[first], y)
            early = p[0]
            item = practice[second][int(first == second)]
            p[second] = update(model, item, p[second])
            outcomes.append([early, *p])
        yield (
            (first, wrong, right),
            tuple((1 - prob) * x + prob * y for x, y in zip(*outcomes, strict=True)),
        )


def evaluate(model, start, practice, probes):
    trajectories = dict(rollout(model, start, practice))
    fixed = [s for s in trajectories if s[1] == s[2]]

    def choose(options):
        return max(options, key=lambda z: (sum(trajectories[z]), z in fixed))

    best = choose(trajectories)
    static = choose(fixed)
    base = [start[0], *start]

    def gain(z):
        return 100 * fmean(
            emission(model, q, p) - emission(model, q, p0)
            for q, p, p0 in zip(probes, trajectories[z], base, strict=True)
        )

    early = (0, 1, 1)
    late = (1, 0, 0)
    assert all(
        abs(x - y) < 1e-12
        for x, y in zip(trajectories[early][1:], trajectories[late][1:], strict=True)
    )
    return {
        "early": gain(early),
        "late": gain(late),
        "static": gain(static),
        "adaptive": gain(best),
        "switch": int(best[1] != best[2]),
        "first_diff": int(best[0] != static[0]),
    }


def first_calendar(seq, index, practice):
    # One earliest qualifying opportunity per learner. No grade filters.
    waves = [list(rows) for _, rows in groupby(seq, key=lambda x: x[0])]
    schedule = defaultdict(list)
    for w, events in enumerate(waves):
        for _, q, k, _ in events:
            if (k, q) in index and k in practice:
                schedule[k].append((w, index[k, q]))
    past = defaultdict(list)
    for w, events in enumerate(waves):
        for _, q, k, y in events:
            if k in schedule and (k, q) in index:
                past[k].append((index[k, q], y))
        future = {}
        for k in past:
            # Only one probe per timestamp and skill. Do not order simultaneous marks.
            slots = {}
            for step, i in schedule[k]:
                if step > w:
                    slots[step] = min(i, slots.get(step, i))
            if slots:
                future[k] = sorted(slots.items())
        active = sorted(future, key=lambda k: (future[k][0][0], k))
        for a in active:
            if len(future[a]) < 2:
                continue
            for b in active:
                if future[b][0][0] > future[a][0][0]:
                    return (
                        (a, b),
                        past,
                        (future[a][0][1], future[a][1][1], future[b][0][1]),
                    )


def study(cache, production, out):
    files = production / "art"
    items = json.loads((files / "items.json").read_text())
    model = json.loads((files / "pooled.json").read_text())
    bank = {t["key"]: t for t in json.loads((files / "T3.json").read_text())}
    index = {tuple(x): i for i, x in enumerate(items["items"])}
    inventory = defaultdict(list)
    for (k, q), i in index.items():
        inventory[k].append(i)
    for pool in inventory.values():
        pool.sort(key=lambda i: (-items["n"][i], i))
    with cache.open("rb") as f:
        db = Plain(f).load()
    results = []
    for u, seq in db.items():
        key = sha("kt4-student|" + u)
        if key not in bank:
            continue
        # Reserve genuine observed exercise identities for the assessment calendar.
        # Use the two highest training-support unused items per skill for practice.
        used = {q for _, q, _, _ in seq}
        practice = {
            k: [i for i in pool if items["items"][i][1] not in used][:2]
            for k, pool in inventory.items()
        }
        practice = {k: v for k, v in practice.items() if len(v) == 2}
        case = first_calendar(seq[boundary(seq, 40) :], index, practice)
        if case is None:
            continue
        ab, past, probes = case
        start = []
        for k in ab:
            p = model["pi"][bank[key]["group"]]
            for i, y in past[k]:
                p = update(model, i, p, y)
            start.append(p)
        results.append(evaluate(model, start, [practice[k] for k in ab], probes))
    out.mkdir(parents=True, exist_ok=True)
    save(
        out / "T3_milestones.csv",
        [
            dict(
                panel=len(bank),
                eligible=len(results),
                switches=sum(r["switch"] for r in results),
                adaptive_first_changed=sum(r["first_diff"] for r in results),
                early_wins=sum(r["early"] > r["late"] for r in results),
                early_losses=sum(r["early"] < r["late"] for r in results),
                adaptive_wins=sum(r["adaptive"] > r["static"] for r in results),
                adaptive_losses=sum(r["adaptive"] < r["static"] for r in results),
                **{
                    k: fmean(r[k] for r in results)
                    for k in ("early", "late", "static", "adaptive")
                },
            )
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("cache", "production", "out"):
        p.add_argument(k, type=Path)
    study(**vars(p.parse_args()))
