"""Exact two-skill teaching policies between distinct recorded integrated assessments."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import groupby, product
from pathlib import Path

import numpy as np

from construct_audit.dialogue import save
from construct_audit.milestones import update
from construct_audit.signals import Plain, boundary, sha

from .joint_kt import annotation, paired, prefix, table, weights


@dataclass(frozen=True)
class Interval:
    start: tuple
    skill: tuple
    diagnostic: tuple
    appointments: tuple
    final: tuple
    ability: float


def intervals(s, first, index, m, items, pairs, single):
    """Sample on dates and question identities only. All later marks are audit-only."""
    p, avg, initial = prefix(s, m, items)
    start = boundary(s, first)
    pending = {}
    for _, chunk in groupby(s[initial:], lambda r: r[0]):
        rows = list(chunk)
        probes = defaultdict(list)
        for ts, q, k, y in rows:
            if q in pairs:
                probes[tuple(sorted(pairs[q]))].append((q, y))
        if initial >= start:
            for key, problems in probes.items():
                if key in pending:
                    priors, diag, practice = pending[key]
                    yield Interval(
                        priors, key, diag, tuple(practice), tuple(problems), avg
                    )
                pending[key] = (tuple(p[k] for k in key), tuple(problems), [])
            for key, (_, _, practice) in pending.items():
                if key in probes:
                    continue
                slot = tuple(
                    (index[q], key.index(k), y)
                    for ts, q, k, y in rows
                    if q in single and k in key
                )
                if slot:
                    practice.append(slot)
        for ts, q, k, y in rows:
            if q in index:
                p[k] = update(m, index[q], p[k], y)
        initial += len(rows)


def matrices(trans):
    a, b = trans
    t = np.array([[1 - a, a], [1 - b, b]])
    return [np.kron(np.eye(2), t), np.kron(t, np.eye(2))]


def lik(e, k):
    return np.asarray(e)[(np.arange(4) >> k) & 1]


def posterior(prior, signal):
    p = prior * signal
    return p / p.sum()


def policy(belief, exams, tools, transition, mode, steps, depth=(0, 0)):
    """Return expected terminal scores for each of four initial latent states.
    The policy uses the public target only. The remaining columns do passive evaluation.
    """
    if steps == 0:
        return exams, ()
    choices = []
    for k, T in enumerate(transition):
        if depth[k] >= len(tools[k]):
            continue
        now = depth[k]
        new = list(depth)
        new[k] += 1
        forecast = belief @ T
        if mode == "static" or steps == 1:
            value, path = policy(
                forecast, exams, tools, transition, mode, steps - 1, tuple(new)
            )
            alpha = T @ value
            paths = (path,)
        else:
            e = tools[k][now]
            alpha = np.zeros_like(exams)
            paths = []
            for signal in (1 - e, e):
                after = posterior(belief, signal) @ T
                value, path = policy(
                    after, exams, tools, transition, mode, steps - 1, tuple(new)
                )
                alpha += signal[:, None] * (T @ value)
                paths.append(path)
        objective = (forecast if mode == "greedy" else belief) @ (
            exams[:, 0] if mode == "greedy" else alpha[:, 0]
        )
        choices.append((objective, alpha, (k, *paths)))
    if not choices:
        raise ValueError("Insufficient practice supply")
    _, alpha, tree = max(choices, key=lambda v: v[0])
    return alpha, tree


def integrate_diagnostic(belief, diagnoses, objectives, tools, T, h):
    """Average exactly over all diagnostic marks and each contingent practice result."""
    before = objectives[:, 1]
    results = {}
    for method, name in [("static", "static"), ("joint", "no_diagnosis")]:
        alpha, _ = policy(belief, objectives, tools, T, method, h)
        results[name] = belief @ (alpha[:, 1] - before)
    equal = objectives.copy()
    equal[:, 0] = [0, 1, 1, 2]
    total = 0.0
    responsive = set()
    for signals in product(*[(1 - e, e) for e in diagnoses]):
        joint = belief * np.prod(signals, axis=0)
        mass = joint.sum()
        total += mass
        if not mass:
            continue
        state = joint / mass
        for key, method in [
            ("once", "static"),
            ("greedy", "greedy"),
            ("equal", "joint"),
            ("joint", "joint"),
        ]:
            alpha, tree = policy(
                state, equal if key == "equal" else objectives, tools, T, method, h
            )
            results[key] = results.get(key, 0.0) + joint @ (alpha[:, 1] - before)
            if key == "joint":
                responsive.add(tree[0])
    if not np.isclose(total, 1):
        raise RuntimeError("Incomplete outcomes")
    return {k: 100 * v for k, v in results.items()}, int(len(responsive) > 1)


def probe(key, q, pairs, items, index, params, ability):
    e = table(params, items["rate"][index[q]], ability)
    if pairs[q] != key:
        e = e[[0, 2, 1, 3]]
    return e


def validate(case, p, diag, T, m, terminal):
    """One-step-ahead audit on observed work, never passed to the controller."""
    informed = p.copy()
    for e, (_, y) in zip(diag, case.diagnostic, strict=True):
        informed = posterior(informed, e if y else 1 - e)
    states = [p.copy(), informed]
    for batch in case.appointments:
        for i, k, y in batch:
            e = lik(m["E"][i], k)
            states = [posterior(s, e if y else 1 - e) @ T[k] for s in states]
    return np.mean(
        [
            [(s @ e - y) ** 2 for s in states]
            for e, (_, y) in zip(terminal, case.final, strict=True)
        ],
        axis=0,
    )


def study(cache, production, raw, fit, out):
    def load(name):
        return json.loads((production / "art" / f"{name}.json").read_text())

    items, m = load("items"), load("pooled")
    models = json.loads(fit.read_text())
    bank = {r["key"] for r in load("T3")}
    T = matrices(m["T"][0])
    index = {q: i for i, (k, q) in enumerate(items["items"])}
    with gzip.open(raw) as f:
        tags = annotation(map(json.loads, f))
    pairs = {}
    pool = defaultdict(list)
    single = set()
    rate = defaultdict(list)
    for q in index:
        ks = tags[q]
        if len(ks) == 2 and len(set(ks)) == 2 and set(ks) <= set(items["kc"]):
            pairs[q] = ks
            rate[tuple(sorted(ks))].append(q)
        if len(ks) == 1:
            single.add(q)
            pool[ks[0]].append(q)
    for v in pool.values():
        v.sort(key=lambda q: (-items["n"][index[q]], q))
    with cache.open("rb") as f:
        db = Plain(f).load()
    counts = defaultdict(Counter)
    topics = Counter()
    by_pair = defaultdict(lambda: defaultdict(list))
    scores = defaultdict(lambda: defaultdict(list))
    validation = defaultdict(lambda: defaultdict(list))
    for uid, s in db.items():
        fold = int(sha("v2-raw-locked|" + uid)[:16], 16) % 5
        if fold < 3:
            continue
        name = (
            "roster"
            if sha("kt4-student|" + uid) in bank
            else "development"
            if fold == 3
            else "other"
        )
        used = {q for ts, q, k, y in s}
        for first in (40, 150):
            c = counts[name, first]
            c["students"] += 1
            eligible = multiple = 0
            for case in intervals(s, first, index, m, items, pairs, single):
                c["windows"] += 1
                h = len(case.appointments)
                if not h:
                    continue
                c["nonempty"] += 1
                key = case.skill
                tools = [
                    [lik(m["E"][index[q]], j) for q in pool[k] if q not in used][:h]
                    for j, k in enumerate(key)
                ]
                if sum(map(len, tools)) < h:
                    continue
                c.update(
                    eligible=1,
                    slots=h,
                    multiple=int(h >= 2),
                    both_available=int(all(tools)),
                )
                eligible += 1
                multiple += int(h >= 2)
                topics[name, first, key] += 1
                for model in ("additive", "both"):
                    params = np.array(models[model])

                    def item(q, params=params, case=case, key=key):
                        return probe(key, q, pairs, items, index, params, case.ability)

                    diag = [item(q) for q, _ in case.diagnostic]
                    end = [item(q) for q, _ in case.final]
                    prior = weights(*case.start)
                    # All dual items with this pair contribute to the public
                    # training-bank mean. Sealed retest IDs are not features.
                    target = np.stack(
                        [
                            np.mean([item(q) for q in rate[key]], axis=0),
                            np.mean(end, axis=0),
                        ],
                        axis=1,
                    )
                    result, response = integrate_diagnostic(
                        prior, diag, target, tools, T, h
                    )
                    row = [*result.values(), response]
                    by_pair[name, first, model, key][uid].append(row)
                    for subset in ["all", "multiple"] if h >= 2 else ["all"]:
                        scores[name, first, model, subset][uid].append(row)
                    validation[name, first, model][uid].append(
                        validate(case, prior, diag, T, m, end)
                    )
            c.update(learners=int(eligible > 0), repeated=int(multiple > 0))
    out.mkdir(parents=True, exist_ok=True)
    save(
        out / "T3_windows.csv",
        [
            dict(
                sample=n,
                prefix=b,
                **{
                    k: c[k]
                    for k in (
                        "students",
                        "windows",
                        "nonempty",
                        "eligible",
                        "learners",
                        "slots",
                        "multiple",
                        "repeated",
                        "both_available",
                    )
                },
            )
            for (n, b), c in counts.items()
        ],
    )
    save(
        out / "T3_pairs.csv",
        [
            {"sample": n, "prefix": b, "left": a, "right": d, "count": v}
            for (n, b, (a, d)), v in topics.items()
        ],
    )
    # Use the most frequent development pair, not policy scores, to define
    # the sensitivity partition. Never change enrollment in the main panel.
    dominant = max(
        {key for n, b, key in topics if n == "development" and b == 40},
        key=lambda key: topics["development", 40, key],
    )
    for (n, b, mname, key), group in by_pair.items():
        category = "dominant" if key == dominant else "remaining"
        for uid, entries in group.items():
            scores[n, b, mname, category][uid].extend(entries)
    values = []
    for (n, b, mname, subset), groups in scores.items():
        if len(groups) < 2:
            continue
        x = np.array([np.mean(v, axis=0) for v in groups.values()])
        for j, method in enumerate(result):
            values.append(
                dict(
                    sample=n,
                    prefix=b,
                    model=mname,
                    subset=subset,
                    method=method,
                    n=len(groups),
                    gain=x[:, j].mean(),
                    first_changes=sum(any(r[-1] for r in v) for v in groups.values()),
                    **paired(x[:, -2], x[:, j]),
                )
            )
    save(out / "T3_exact.csv", values)
    valid = []
    for (n, b, mname), groups in validation.items():
        x = np.array([np.mean(v, axis=0) for v in groups.values()])
        valid.append(
            dict(
                sample=n,
                prefix=b,
                model=mname,
                n=len(groups),
                masked=x[:, 0].mean(),
                informed=x[:, 1].mean(),
                **paired(x[:, 1], x[:, 0]),
            )
        )
    save(out / "T3_validation.csv", valid)
    print(counts, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("cache", "production", "raw", "fit", "out"):
        p.add_argument(k, type=Path)
    study(**vars(p.parse_args()))
