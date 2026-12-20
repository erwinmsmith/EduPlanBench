"""XES: carry evidence on A from A+B into teaching for A+C, using the recorded dates."""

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
from .pooled_skills import fit_sparse, lattice
from .relay import observe_before, relay
from .retest import lik, matrices, posterior


@dataclass(frozen=True)
class Crossing:
    skills: tuple  # A (shared), B (old partner), C (new partner)
    prior: tuple
    entry_b: float
    ability: float
    diagnostic: tuple
    practice: tuple
    final: tuple
    early: tuple | None = None


def windows(s, first, index, model, items, pairs, singles, solo_only=False):
    """Adjacent assessments per pivot. No skipping a repeat or an ambiguous date."""
    p, avg, initial = prefix(s, model, items)
    start = boundary(s, first)
    entry = dict(p)
    batches = []
    previous = {}
    last = {}
    for _, chunk in groupby(s[initial:], lambda r: r[0]):
        batch = tuple(chunk)
        dates = defaultdict(lambda: defaultdict(list))
        if initial >= start:
            for _, q, _, y in batch:
                if q in pairs:
                    a, b = pairs[q]
                    dates[a][b].append((q, y))
                    dates[b][a].append((q, y))
        for a, mapping in dates.items():
            prev = previous.pop(a, None)
            if len(mapping) != 1:
                continue
            c, end = next(iter(mapping.items()))
            if prev is not None:
                j, b, old, diag, prior_dates = prev
                if b != c:
                    stages = []
                    for day in batches[j + 1 :]:
                        solo = tuple(
                            (index[q], int(k == c), y)
                            for _, q, k, y in day
                            if q in singles and k in (a, c)
                        )
                        if solo:
                            stages.append(solo)
                    yield Crossing(
                        (a, b, c),
                        (old[a], old[b], old[c]),
                        entry[b],
                        avg,
                        diag,
                        tuple(stages),
                        tuple(end),
                        observe_before(old, prior_dates, (a, b, c))
                        if solo_only
                        else None,
                    )
            previous[a] = (len(batches), c, p.copy(), tuple(end), last.copy())
        if solo_only and initial >= start:
            for t, q, k, _ in batch:
                if q in singles:
                    last[k] = (t, p[k])
        batches.append(batch)
        for _, q, k, y in batch:
            if q in index and (not solo_only or q in singles):
                p[k] = update(model, index[q], p[k], y)
        initial += len(batch)


def oriented(tags, key, e):
    if tags == key:
        return np.asarray(e)
    if tags == key[::-1]:
        return np.asarray(e)[[0, 2, 1, 3]]
    raise ValueError("Tag mismatch")


def evidence(signals, b):
    """Integrate one common B after multiplying all same-date likelihoods.
    Return a likelihood indexed 00,10,01,11 in (A,C) order.
    """
    u = np.prod(signals, axis=0)
    f = (1 - b) * u[:2] + b * u[2:]
    return np.tile(f, 2)


def scenario(prior, b, entry, diagnostic, public, sealed, tools, trans, h):
    """Integrate true probabilities even when the policy ignores B's history."""
    objectives = np.column_stack((public, sealed))
    total = Counter()
    switches = set()
    for name, method in (("static", "static"), ("no_diagnosis", "joint")):
        alpha, _ = lattice(prior, objectives, tools, trans, method, h)
        total[name] = prior @ (alpha[:, 1] - sealed)
    mass = 0.0
    for signals in product(*[(1 - e, e) for e in diagnostic]):
        actual = prior * evidence(signals, b)
        mass += actual.sum()
        if not actual.sum():
            continue
        post = actual / actual.sum()
        reduced = posterior(prior, evidence(signals, entry))
        for name, method, state in (
            ("once", "static", post),
            ("greedy", "greedy", post),
            ("no_partner_history", "joint", reduced),
            ("joint", "joint", post),
        ):
            alpha, path = lattice(state, objectives, tools, trans, method, h)
            total[name] += actual @ (alpha[:, 1] - sealed)
            if name == "joint":
                switches.add(path[0])
    if not np.isclose(mass, 1):
        raise ValueError("Missing diagnostic branch")
    return {k: float(100 * v) for k, v in total.items()}, len(switches) > 1


def prediction(case, prior, diagnostic, terminal, m, trans):
    """Prediction check on observed work. No outcome is sent to scenario()."""
    signals = [
        e if y else 1 - e for e, (_, y) in zip(diagnostic, case.diagnostic, strict=True)
    ]
    states = [
        prior,
        posterior(prior, evidence(signals, case.entry_b)),
        posterior(prior, evidence(signals, case.prior[1])),
    ]
    for day in case.practice:
        # Batch conditions on all contemporaneous marks before applying practice.
        signals = [lik(m["E"][i], k) if y else 1 - lik(m["E"][i], k) for i, k, y in day]
        states = [posterior(u, np.prod(signals, axis=0)) for u in states]
        for _, k, _ in day:
            states = [u @ trans[k] for u in states]
    return np.mean(
        [
            [(s @ e - y) ** 2 for s in states]
            for e, (_, y) in zip(terminal, case.final, strict=True)
        ],
        axis=0,
    )


def study(cache, production, raw, fit, out, expanded=False):
    def load(name):
        return json.loads((production / "art" / (name + ".json")).read_text())

    items, m = load("items"), load("pooled")
    if set(m["B"]) != {0}:
        raise ValueError("Expected original pooled transitions")
    pars = json.loads(fit.read_text())
    bank = {r["key"] for r in load("T3")}
    with gzip.open(raw) as f:
        tags = annotation(map(json.loads, f))
    with cache.open("rb") as f:
        db = Plain(f).load()
    if expanded:
        items, m, pars = fit_sparse(db, tags, items, m)
        out.mkdir(parents=True, exist_ok=True)
        (out / "T3_fit.json").write_text(json.dumps(pars, indent=2) + "\n")
        print(pars, flush=True)
    index = {q: i for i, (_, q) in enumerate(items["items"])}
    pairs = {}
    solo = set()
    pool = defaultdict(list)
    targets = defaultdict(list)
    for q in index:
        ks = tags[q]
        if len(ks) == 2 and ks[0] != ks[1] and set(ks) <= set(items["kc"]):
            pairs[q] = ks
            targets[tuple(sorted(ks))].append(q)
        if len(ks) == 1:
            solo.add(q)
            pool[ks[0]].append(q)
    for v in pool.values():
        v.sort(key=lambda q: (-items["n"][index[q]], q))
    trans = matrices(m["T"][0])
    counts = defaultdict(Counter)
    topics = Counter()
    results = []
    relays = defaultdict(lambda: defaultdict(list))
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
        used = {q for _, q, _, _ in s}
        for first in (40, 150):
            cnt = counts[name, first]
            cnt["students"] += 1
            seen = set()
            for case in windows(s, first, index, m, items, pairs, solo, expanded):
                cnt["switches"] += 1
                h = len(case.practice)
                if not h:
                    continue
                cnt["with_practice"] += 1
                a, b, c = case.skills
                tools = [
                    [lik(m["E"][index[q]], j) for q in pool[k] if q not in used][:h]
                    for j, k in enumerate((a, c))
                ]
                if sum(map(len, tools)) < h:
                    continue
                cnt["supply"] += 1
                if not all(tools):
                    continue
                cnt["windows"] += 1
                cnt["slots"] += h
                cnt["both"] += int(all(tools))
                cnt["multiple"] += int(h > 1)
                cnt["max_slots"] = max(cnt["max_slots"], h)
                seen.add(h > 1)
                topics[name, first, case.skills] += 1
                prior = weights(case.prior[0], case.prior[2])
                for model in ("additive", "both"):
                    params = np.asarray(pars[model])

                    def emit(q, key, params=params, ability=case.ability):
                        return oriented(
                            pairs[q],
                            key,
                            table(params, items["rate"][index[q]], ability),
                        )

                    diag = [emit(q, (a, b)) for q, _ in case.diagnostic]
                    end = [emit(q, (a, c)) for q, _ in case.final]
                    target = np.mean(
                        [emit(q, (a, c)) for q in targets[tuple(sorted((a, c)))]],
                        axis=0,
                    )
                    if first == 150 and case.early is not None:
                        abc = tuple(
                            [
                                lik(m["E"][index[q]], j)
                                for q in pool[x]
                                if q not in used
                            ][: h + 1]
                            for x, j in ((a, 0), (b, 1), (c, 1))
                        )
                        if (
                            len(abc[0]) >= 2
                            and abc[1]
                            and len(abc[0]) + len(abc[2]) > h
                        ):
                            intro = np.mean(
                                [
                                    emit(q, (a, b))
                                    for q in targets[tuple(sorted((a, b)))]
                                ],
                                axis=0,
                            )
                            plans = relay(
                                case.early, (intro, target), (diag, end), abc, trans, h
                            )
                            relays[name, model][uid].append(plans)
                    values, changed = scenario(
                        prior,
                        case.prior[1],
                        case.entry_b,
                        diag,
                        target,
                        np.mean(end, axis=0),
                        tools,
                        trans,
                        h,
                    )
                    loss = prediction(case, prior, diag, end, m, trans)
                    results.append(
                        (
                            name,
                            first,
                            model,
                            uid,
                            case.skills,
                            h,
                            dict(
                                **values,
                                changed=int(changed),
                                masked=loss[0],
                                entry=loss[1],
                                informed=loss[2],
                            ),
                        )
                    )
            cnt["learners"] += int(bool(seen))
            cnt["multi_learners"] += int(True in seen)
    out.mkdir(parents=True, exist_ok=True)
    columns = (
        "students",
        "switches",
        "with_practice",
        "supply",
        "windows",
        "learners",
        "slots",
        "both",
        "max_slots",
        "multiple",
        "multi_learners",
    )
    save(
        out / "T3_crossings.csv",
        [
            dict(sample=n, prefix=b, **{k: c[k] for k in columns})
            for (n, b), c in counts.items()
        ],
    )
    save(
        out / "T3_combinations.csv",
        [
            {
                "sample": n,
                "prefix": f,
                "shared": a,
                "before": b,
                "after": c,
                "windows": v,
            }
            for (n, f, (a, b, c)), v in sorted(topics.items())
        ],
    )
    # Group the two directions together for the leave-one-family-out check.
    freq = Counter()
    for (n, f, (a, b, c)), num in topics.items():
        if n == "development" and f == 40:
            freq[tuple(sorted((a, b, c)))] += num
    common = freq.most_common(1)[0][0]
    groups = defaultdict(lambda: defaultdict(list))
    for n, f, model, uid, triple, h, row in results:
        parts = ["all", "dominant" if tuple(sorted(triple)) == common else "remaining"]
        if h > 1:
            parts.append("multiple")
        for tag in parts:
            groups[n, f, model, tag][uid].append(row)
    scores = []
    checks = []
    for (n, f, model, tag), learners in groups.items():
        if len(learners) < 2:
            continue
        info = {
            "sample": n,
            "prefix": f,
            "model": model,
            "subset": tag,
            "learners": len(learners),
        }
        avg = {
            k: np.array([np.mean([r[k] for r in seq]) for seq in learners.values()])
            for k in results[0][-1]
        }
        for k in (
            "static",
            "once",
            "greedy",
            "no_diagnosis",
            "no_partner_history",
            "joint",
        ):
            scores.append(
                dict(
                    **info,
                    method=k,
                    gain=avg[k].mean(),
                    changes=np.count_nonzero(avg["changed"]),
                    **paired(avg["joint"], avg[k]),
                )
            )
        for k in ("masked", "entry"):
            checks.append(
                dict(
                    **info,
                    reference=k,
                    brier=avg["informed"].mean(),
                    baseline=avg[k].mean(),
                    **paired(avg["informed"], avg[k]),
                )
            )
    save(out / "T3_control.csv", scores)
    save(out / "T3_prediction.csv", checks)
    relay_rows = []
    for (n, method), students in relays.items():
        if len(students) < 2:
            continue
        summary = {
            k: np.array(
                [np.mean([r[k] for r in seq], axis=0) for seq in students.values()]
            )
            for k in (
                "shared",
                "partner",
                "next_only",
                "locked",
                "ignore_first",
                "update_once",
                "both_goals",
            )
        }
        for k, records in summary.items():
            relay_rows.append(
                dict(
                    sample=n,
                    prefix=150,
                    model=method,
                    strategy=k,
                    learners=len(students),
                    windows=sum(map(len, students.values())),
                    shared_choices=sum(
                        r[k][0] for seq in students.values() for r in seq
                    ),
                    changed=sum(
                        r[k][0] != r["both_goals"][0]
                        for seq in students.values()
                        for r in seq
                    ),
                    early=records[:, 1].mean(),
                    late=records[:, 2].mean(),
                    total=records[:, 3].mean(),
                    **paired(summary["both_goals"][:, 3], records[:, 3]),
                )
            )
    if relay_rows:
        save(out / "T3_relay.csv", relay_rows)
    print("Development family", common, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("cache", "production", "raw", "fit", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--expanded", action="store_true")
    study(**vars(parser.parse_args()))
