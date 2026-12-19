"""Passive assessments on actual XES calendars, one instructional decision per return gap."""

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from statistics import fmean

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import t as student_t

from construct_audit.dialogue import save
from construct_audit.milestones import emission, update
from construct_audit.signals import Plain, boundary, sha


@dataclass(frozen=True)
class Calendar:
    start: tuple
    practice: tuple
    # Number of assessments of a skill after this decision. No future marks or test items.
    due: np.ndarray
    next_due: np.ndarray
    discrimination: np.ndarray


@dataclass(frozen=True)
class Hidden:
    weights: np.ndarray
    size: int
    stages: tuple


def design(start, practice, stages, model, slope):
    # A stage is an indivisible timestamp. Its probes cannot affect practice decisions.
    n = len(start)
    counts = np.zeros((len(stages), n), dtype=int)
    weights = np.zeros_like(counts, dtype=float)
    seen = set()
    for w, stage in enumerate(stages):
        for j, i in stage:
            if i in seen:
                raise ValueError("Repeat probe")
            seen.add(i)
            a, b = model["E"][i]
            counts[w, j] += 1
            weights[w, j] += b - a
    if seen.intersection(i for pool in practice for i in pool):
        raise ValueError("Practice and measurement must be separate")

    def tail(a):
        return a[::-1].cumsum(axis=0)[::-1]

    due = tail(counts)
    nxt = np.minimum.accumulate(
        np.where(counts > 0, np.arange(len(stages))[:, None], len(stages))[::-1], axis=0
    )[::-1]
    return (
        Calendar(
            tuple(start), tuple(tuple(r) for r in practice), due, nxt, np.asarray(slope)
        ),
        Hidden(tail(weights), len(seen), tuple(map(tuple, stages))),
    )


def lesson_calendar(s, group, items, model, index, pools, slopes, cut):
    initial = boundary(s, 40)
    # Start at the end of the first observed post-stratification session, or V4's original prefix.
    end = boundary(s, initial + 1 if cut == "entry" else 150)
    used = {q for _, q, _, _ in s}
    practice = {
        k: tuple(i for i in pool if items["items"][i][1] not in used)
        for k, pool in pools.items()
    }
    eligible = sorted({k for _, q, k, _ in s[end:] if (k, q) in index and practice[k]})
    if not eligible:
        return None
    slot = {k: j for j, k in enumerate(eligible)}
    p = [model["pi"][group]] * len(slot)
    for _, q, k, y in s[initial:end]:
        if k in slot and (k, q) in index:
            j = slot[k]
            p[j] = update(model, index[k, q], p[j], y)
    stages = []
    for _, batch in groupby(s[end:], key=lambda r: r[0]):
        test = [
            (slot[k], index[k, q])
            for _, q, k, _ in batch
            if k in slot and (k, q) in index
        ]
        if test:
            stages.append(test)
    return design(
        p, [practice[k] for k in eligible], stages, model, [slopes[k] for k in eligible]
    )


def marginal(p, trans):
    a, b = trans
    return a + (b - a - 1) * p


def schedule(c, w, p, depth, trans):
    """Exact open-loop optimum for the public proxy with pooled, monotone KT.
    Marginals for successive exposures decrease geometrically. Their public weights
    are the remaining test counts times the skill-average emission difference.
    Optional rest has zero utility. A negative marginal can never become positive.
    """
    left = len(c.due) - w
    discount = trans[1] - trans[0]
    if not 0 < discount < 1:
        raise ValueError("Pooled dynamics required")
    span = (c.due[w:] > 0).sum(axis=0)
    sizes = np.minimum(
        span, [len(pool) - d for pool, d in zip(c.practice, depth, strict=True)]
    )
    gain = marginal(p, trans) * c.discrimination
    sizes[gain <= 0] = 0
    who = np.repeat(np.arange(len(p)), sizes)
    exponents = np.arange(len(who)) - np.repeat(np.cumsum(sizes) - sizes, sizes)
    rewards = c.due[w:, who] * (gain[who] * discount**exponents)
    plan = [-1] * left
    if len(who):
        row, col = linear_sum_assignment(rewards, maximize=True)
        for i, j in zip(row, col, strict=True):
            if rewards[i, j] > 0:
                plan[i] = int(who[j])
    return plan


def act(c, w, p, depth, trans, mode):
    eligible = [
        j for j, k in enumerate(c.due[w]) if k and depth[j] < len(c.practice[j])
    ]
    if not eligible:
        return -1
    if mode == "weakest":
        return min(eligible, key=lambda j: (round(p[j], 3), j))
    if mode == "deadline":
        return min(eligible, key=lambda j: (c.next_due[w, j], p[j], j))
    if mode == "greedy":
        value = marginal(p, trans) * c.discrimination * c.due[w]
        j = max(eligible, key=lambda j: value[j])
        return j if value[j] > 0 else -1
    if mode == "adaptive":
        return schedule(c, w, p, depth, trans)[0]
    raise ValueError(mode)


def observe(m, i, p, y):
    """Passive evidence update. A graded test is not an instructional transition."""
    a, b = m["E"][i]
    if not y:
        a, b = 1 - a, 1 - b
    return b * p / (b * p + a * (1 - p))


def later_first(plan, due):
    """Reverse priorities subject to every practice still preceding an assessment."""
    remaining = [k for k in plan if k >= 0]
    result = list(plan)
    for w in reversed(range(len(plan))):
        if plan[w] >= 0:
            j = next(j for j, k in enumerate(remaining) if due[w, k])
            result[w] = remaining.pop(j)
    return result


def reservable(c, slots, w, depth):
    """Keep enough practice items for all later mandatory appointments.
    Eligibility windows only shrink, so checking every tight suffix suffices.
    """
    remaining = np.asarray(
        [len(pool) - d for pool, d in zip(c.practice, depth, strict=True)]
    )
    allowed = (remaining > 0) & (c.due[w] > 0)
    future = slots[slots > w]
    if len(future):
        windows = c.due[future] > 0
        slack = windows @ remaining - np.arange(len(future), 0, -1)
        assert slack.min() >= 0
        if slack.min() == 0:
            allowed &= ~windows[np.argmin(slack)]
    return np.flatnonzero(allowed)


def rollout(c, h, m, mode, tape, initial, record=False, exams=None):
    """Rao-Blackwellized expected gain, averaging the practice transition before observing y.
    The conditional marginal at each slot affects every subsequent assessment of that KC.
    """
    trans = m["T"][0]
    p = np.array(c.start)
    depth = [0] * len(p)
    gain = 0.0
    measured = 0.0
    after_last = 0
    plan = initial
    seq = []
    revised = False
    slots = np.flatnonzero(np.asarray(initial) >= 0)
    if mode == "reverse":
        plan = later_first(initial, c.due)
    if mode == "matched":
        limited = Calendar(
            c.start, c.practice, c.due[slots], c.next_due[slots], c.discrimination
        )
    for w in range(len(c.due)):
        if (
            mode == "once"
            and not revised
            and seq
            and (exams is not None or seq[-1] >= 0)
        ):
            plan = plan[:w] + schedule(c, w, p, depth, trans)
            revised = True
        if mode in ("static", "once", "reverse"):
            k = plan[w]
        elif mode in ("matched", "matched_greedy"):
            k = -1
            if initial[w] >= 0:
                if mode == "matched":
                    k = act(
                        limited,
                        int(np.searchsorted(slots, w)),
                        p,
                        depth,
                        trans,
                        "adaptive",
                    )
                legal = reservable(c, slots, w, depth)
                if k < 0 or k not in legal:
                    v = marginal(p, trans) * c.discrimination * c.due[w]
                    k = max(legal, key=lambda j: v[j])
        else:
            k = act(c, w, p, depth, trans, mode)
        seq.append(k)
        if k >= 0:
            after_last += int(c.due[w, k] == 0)
            i = c.practice[k][depth[k]]
            effect = marginal(p[k], trans)
            gain += h.weights[w, k] * effect
            y = int(tape[k, depth[k]] < emission(m, i, p[k]))
            depth[k] += 1
            p[k] = update(m, i, p[k], y)
        stage = h.stages[w]
        for j, q in stage:
            measured += emission(m, q, p[j]) - emission(m, q, c.start[j])
        # Marks come back in a batch. They cannot affect this session's practice or scoring.
        if exams is not None:
            for j, q in stage:
                y = int(exams[q] < emission(m, q, p[j]))
                p[j] = observe(m, q, p[j], y)
    if mode in ("matched", "matched_greedy", "reverse"):
        assert sum(depth) == len(slots)
    assert after_last == 0
    result = (
        gain * 100 / h.size,
        sum(depth),
        measured * 100 / h.size,
        int(sum(depth) == 0),
        after_last,
    )
    return (result, seq) if record else result


def study(cache, production, out, reps, returns):
    folder = production / "art"

    def load(name):
        return json.loads((folder / (name + ".json")).read_text())

    items = load("items")
    m = load("pooled")
    assert len(m["T"]) == 1 and set(m["B"]) == {0}
    bank = {z["key"]: z["group"] for z in load("T3")}
    with cache.open("rb") as f:
        db = Plain(f).load()
    index = {tuple(pair): i for i, pair in enumerate(items["items"])}
    assert len({q for k, q in index}) == len(index)
    pools = defaultdict(list)
    for (k, q), i in index.items():
        pools[k].append(i)
    for pool in pools.values():
        pool.sort(key=lambda i: (-items["n"][i], i))
    slopes = {
        k: fmean(m["E"][i][1] - m["E"][i][0] for i in pool) for k, pool in pools.items()
    }
    fields = (
        "static",
        "reverse",
        "once",
        "weakest",
        "deadline",
        "greedy",
        "adaptive",
        "matched",
        "matched_greedy",
    )
    summary = []
    settings = []
    for cut in ("entry", "original"):
        records = []
        for u, seq in db.items():
            key = sha("kt4-student|" + u)
            if key not in bank:
                continue
            job = lesson_calendar(seq, bank[key], items, m, index, pools, slopes, cut)
            if job is None:
                continue
            c, h = job
            plan = schedule(c, 0, np.array(c.start), [0] * len(c.start), m["T"][0])
            rng = np.random.default_rng(int(key[:16], 16))
            test_rng = np.random.default_rng(int(key[16:32], 16))
            samples = []
            for _ in range(reps):
                tape = rng.random((len(c.start), len(c.due)))
                exams = test_rng.random(len(index)) if returns else None
                samples.append(
                    [rollout(c, h, m, mode, tape, plan, exams=exams) for mode in fields]
                )
            if len(records) % 75 == 0:
                print(cut, len(records), flush=True)
            records.append((len(c.due), h.size, len(c.start), np.mean(samples, axis=0)))
        n = len(records)
        a = np.array([r[3] for r in records])
        settings.append(
            {
                "cut": cut,
                "panel": len(bank),
                "eligible": n,
                "decisions": sum(r[0] for r in records),
                "probes": sum(r[1] for r in records),
                "graded_returns": returns,
                "multiple": sum(r[2] > 1 for r in records),
                "reps": reps,
            }
        )
        for j, mode in enumerate(fields):
            x = a[:, j, 0]
            for ref in ("static", "greedy", "once", "weakest", "matched_greedy"):
                d = x - a[:, fields.index(ref), 0]
                margin = student_t.ppf(0.975, n - 1) * np.std(d, ddof=1) / np.sqrt(n)
                summary.append(
                    {
                        "cut": cut,
                        "method": mode,
                        "reference": ref,
                        "learners": n,
                        "gain_pp": x.mean(),
                        "mean_practice": a[:, j, 1].mean(),
                        "direct_pp": a[:, j, 2].mean(),
                        "no_practice": int((a[:, j, 3] == 1).sum()),
                        "mean_after_last": a[:, j, 4].mean(),
                        "delta_pp": d.mean(),
                        "low": d.mean() - margin,
                        "high": d.mean() + margin,
                        "win": int((d > 1e-10).sum()),
                        "loss": int((d < -1e-10).sum()),
                    }
                )
        print(settings[-1], flush=True)
    out.mkdir(parents=True, exist_ok=True)
    save(out / "T3_calendar.csv", summary)
    save(out / "T3_design.csv", settings)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("cache", "production", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--returns", action="store_true")
    study(**vars(p.parse_args()))
